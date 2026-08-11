"""
Video / Webcam / RTSP Inference Pipeline for P2PNet.

Runs real-time crowd localization and analytics on video streams.

Usage:
    # Video file
    python run_video.py --weight_path ./ckpt/best_mae.pth --source video.mp4

    # Webcam
    python run_video.py --weight_path ./ckpt/best_mae.pth --source 0

    # RTSP stream
    python run_video.py --weight_path ./ckpt/best_mae.pth --source rtsp://...

    # With analytics zones
    python run_video.py --weight_path ./ckpt/best_mae.pth --source video.mp4 --zones_config zones.json

    # Save output video + CSV analytics
    python run_video.py --weight_path ./ckpt/best_mae.pth --source video.mp4 --save_video out.mp4 --save_csv analytics.csv
"""

import argparse
import os
import time
import json
import csv

import torch
import torchvision.transforms as standard_transforms
import numpy as np
import cv2
from PIL import Image

from models import build_model
from analytics.crowd_analytics import CrowdAnalytics
from analytics.temporal import TemporalSmoother
from analytics.visualizer import CrowdVisualizer

import warnings
warnings.filterwarnings('ignore')

from dotenv import load_dotenv
load_dotenv()


def get_args():
    parser = argparse.ArgumentParser('P2PNet Video Inference')
    
    # Model
    parser.add_argument('--backbone', default='vgg16_bn', type=str)
    parser.add_argument('--fpn_type', default='fpn', choices=['fpn', 'bifpn'])
    parser.add_argument('--use_multi_scale', action='store_true')
    parser.add_argument('--row', default=2, type=int)
    parser.add_argument('--line', default=2, type=int)
    parser.add_argument('--weight_path', required=True, help='Path to trained weights')
    
    # Input
    parser.add_argument('--source', default='0',
                        help='Video file path, webcam ID (0,1,...), or RTSP URL')
    parser.add_argument('--input_size', nargs=2, type=int, default=None,
                        help='Resize input to H W (default: auto from video)')
    
    # Inference
    parser.add_argument('--threshold', default=0.5, type=float,
                        help='Confidence threshold for point predictions')
    parser.add_argument('--amp', action='store_true', help='FP16 inference')
    parser.add_argument('--gpu_id', default=0, type=int)
    
    # Analytics
    parser.add_argument('--zones_config', default=None,
                        help='JSON file with analytics zone definitions')
    parser.add_argument('--temporal_smoothing', action='store_true', default=True,
                        help='Enable temporal smoothing for video')
    parser.add_argument('--smoothing_alpha', default=0.4, type=float,
                        help='Temporal smoothing factor (0=max smooth, 1=none)')
    
    # Visualization
    parser.add_argument('--show_heatmap', action='store_true', default=True)
    parser.add_argument('--show_points', action='store_true', default=True)
    parser.add_argument('--show_dashboard', action='store_true', default=True)
    parser.add_argument('--no_display', action='store_true',
                        help='Disable window display (for headless servers)')
    
    # Output
    parser.add_argument('--save_video', default=None, help='Save output video path')
    parser.add_argument('--save_csv', default=None, help='Save frame-by-frame analytics CSV')
    
    return parser.parse_args()


def select_polygon_roi(window_name, img):
    """Interactive tool to let user click points to draw a polygon ROI."""
    points = []
    
    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            if len(points) > 0:
                points.pop()
    
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    
    print("\n--- Polygon ROI Selection ---")
    print(" - LEFT CLICK: Add point")
    print(" - RIGHT CLICK: Remove last point")
    print(" - SPACE / ENTER: Confirm polygon (needs at least 3 points)")
    print(" - C / ESC: Cancel (process full frame)")
    
    while True:
        display_img = img.copy()
        
        # Draw current points and lines
        if len(points) > 0:
            cv2.polylines(display_img, [np.array(points, dtype=np.int32)], isClosed=False, color=(0, 255, 0), thickness=2)
            for p in points:
                cv2.circle(display_img, p, 4, (0, 0, 255), -1)
                
            # If >2 points, show the closing line preview
            if len(points) > 2:
                cv2.polylines(display_img, [np.array(points, dtype=np.int32)], isClosed=True, color=(100, 255, 100), thickness=1)
                
        # Instructions overlay
        cv2.putText(display_img, "Click to draw polygon. Press ENTER to confirm, C to cancel.", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow(window_name, display_img)
        
        key = cv2.waitKey(20) & 0xFF
        if key == 13 or key == 32:  # ENTER or SPACE
            if len(points) >= 3:
                break
            else:
                print("Need at least 3 points to form a polygon!")
        elif key == ord('c') or key == 27:  # c or ESC
            points = []
            break
            
    cv2.destroyWindow(window_name)
    return np.array(points, dtype=np.int32) if len(points) >= 3 else None


def main():
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # ====== Build Model ======
    is_onnx = args.weight_path.endswith('.onnx')
    ort_session = None
    model = None
    
    if is_onnx:
        print(f"Loading ONNX model: {args.weight_path}")
        import onnxruntime as ort
        providers = ['CUDAExecutionProvider'] if torch.cuda.is_available() else ['CPUExecutionProvider']
        ort_session = ort.InferenceSession(args.weight_path, providers=providers)
        
        # Check if the ONNX model expects float16
        input_type = ort_session.get_inputs()[0].type
        ort_fp16 = 'float16' in input_type
        print(f"ONNX model loaded successfully (FP16: {ort_fp16}).")
    else:
        print(f"Loading model: backbone={args.backbone}, fpn={args.fpn_type}")
        from types import SimpleNamespace
        model_args = SimpleNamespace(
            backbone=args.backbone,
            fpn_type=args.fpn_type,
            use_multi_scale=args.use_multi_scale,
            use_density=False,
            row=args.row,
            line=args.line,
            pretrained_backbone=False,  # Skip download — loading full checkpoint
        )
        model = build_model(model_args, training=False)
        
        # Load weights
        checkpoint = torch.load(args.weight_path, map_location='cpu', weights_only=False)
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
        
        model.to(device)
        model.eval()
        print("Model loaded successfully.")
    
    # ====== Open Video Source ======
    source = args.source
    if source.isdigit():
        source = int(source)
    elif isinstance(source, str) and not os.path.isabs(source) and not source.startswith('rtsp://') and not source.startswith('http'):
        data_dir = os.getenv('P2PNET_DATA_DIR', '')
        if data_dir:
            source = os.path.join(data_dir, source)
    
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video source: {args.source}")
        return
    
    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Source: {args.source} ({vid_w}x{vid_h} @ {vid_fps:.1f} FPS, {total_frames} frames)")
    
    # ====== Handle .env Start Second and ROI ======
    start_sec = float(os.getenv('P2PNET_START_SECOND', '0'))
    select_roi = os.getenv('P2PNET_SELECT_ROI', 'false').lower() == 'true'
    roi_polygon = None
    roi = None  # Bounding rect (x, y, w, h)
    
    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
        print(f"Skipped to start second: {start_sec}s")
        
    if select_roi:
        # Read the first frame to let user select ROI
        ret, first_frame = cap.read()
        if ret:
            roi_polygon = select_polygon_roi('Select Polygon ROI', first_frame)
            if roi_polygon is not None:
                # Calculate the tight bounding rectangle for cropping
                rx, ry, rw, rh = cv2.boundingRect(roi_polygon)
                roi = (rx, ry, rw, rh)
                print(f"Polygon ROI selected with {len(roi_polygon)} points.")
                print(f"Bounding box: x={rx}, y={ry}, w={rw}, h={rh}")
            else:
                print("No valid polygon selected, processing full frame.")
                
            # Reset cap back to start_sec to process this frame again
            if start_sec > 0:
                cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
    # Determine processing size (must be divisible by 128)
    if args.input_size:
        proc_h, proc_w = args.input_size
    else:
        if roi:
            proc_h = (roi[3] // 128) * 128 or 128
            proc_w = (roi[2] // 128) * 128 or 128
        else:
            proc_h = (vid_h // 128) * 128 or 128
            proc_w = (vid_w // 128) * 128 or 128
    print(f"Processing size: {proc_w}x{proc_h}")
    
    # ====== Preprocessing Transform ======
    transform = standard_transforms.Compose([
        standard_transforms.ToTensor(),
        standard_transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225]),
    ])
    
    # ====== Initialize Analytics ======
    analytics = CrowdAnalytics(image_shape=(vid_h, vid_w))
    visualizer = CrowdVisualizer(image_shape=(vid_h, vid_w))
    smoother = TemporalSmoother(alpha=args.smoothing_alpha) if args.temporal_smoothing else None
    
    # Load zones
    if args.zones_config and os.path.exists(args.zones_config):
        analytics.load_zones_from_config(args.zones_config)
        print(f"Loaded {len(analytics.zones)} analytics zones")
    
    # ====== Output Setup ======
    out_dir = os.getenv('P2PNET_OUTPUT_DIR', '')
    
    if args.save_video:
        if out_dir and not os.path.isabs(args.save_video):
            args.save_video = os.path.join(out_dir, args.save_video)
        visualizer.start_recording(args.save_video, fps=vid_fps)
    
    csv_writer = None
    csv_file = None
    if args.save_csv:
        if out_dir and not os.path.isabs(args.save_csv):
            args.save_csv = os.path.join(out_dir, args.save_csv)
        csv_file = open(args.save_csv, 'w', newline='')
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(['frame', 'timestamp', 'count', 'congestion_level',
                            'count_trend', 'fps'])
    
    # ====== Inference Loop ======
    frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) if cap.isOpened() else 0
    fps_counter = 0
    fps_timer = time.time()
    current_fps = 0.0
    
    print("\nStarting inference... (Press 'q' to quit)")
    start_time_total = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            t_start = time.perf_counter()
            
            # Preprocess
            if roi:
                rx, ry, rw, rh = roi
                frame_crop = frame[ry:ry+rh, rx:rx+rw]
                img_pil = Image.fromarray(cv2.cvtColor(frame_crop, cv2.COLOR_BGR2RGB))
            else:
                img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            
            img_resized = img_pil.resize((proc_w, proc_h), Image.BILINEAR)
            img_tensor = transform(img_resized).unsqueeze(0).to(device, non_blocking=True)
            
            # Inference
            if is_onnx:
                input_np = img_tensor.cpu().numpy()
                if ort_fp16:
                    input_np = input_np.astype(np.float16)
                
                ort_outs = ort_session.run(None, {'input': input_np})
                
                # ort_outs[0] is pred_logits, ort_outs[1] is pred_points
                logits = ort_outs[0][0]  # [N, 2]
                pred_points = ort_outs[1][0]  # [N, 2]
                
                # Numpy softmax for background vs person class
                exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                scores = (exp_logits / np.sum(exp_logits, axis=-1, keepdims=True))[:, 1]
                
                mask = scores > args.threshold
                points = pred_points[mask]
                confs = scores[mask]
            else:
                with torch.no_grad():
                    if args.amp and device.type == 'cuda':
                        with torch.cuda.amp.autocast():
                            outputs = model(img_tensor)
                    else:
                        outputs = model(img_tensor)
                
                # Post-process: extract points above threshold
                scores = torch.nn.functional.softmax(outputs['pred_logits'], -1)[0, :, 1]
                pred_points = outputs['pred_points'][0]
                
                mask = scores > args.threshold
                points = pred_points[mask].detach().cpu().numpy()
                confs = scores[mask].detach().cpu().numpy()
            
            # Scale points from processing size to original frame size
            if roi:
                rx, ry, rw, rh = roi
                scale_x = rw / proc_w
                scale_y = rh / proc_h
                
                if len(points) > 0:
                    points[:, 0] = points[:, 0] * scale_x + rx
                    points[:, 1] = points[:, 1] * scale_y + ry
                    
                # Filter points strictly inside the polygon
                if roi_polygon is not None and len(points) > 0:
                    inside_mask = []
                    for pt in points:
                        # pointPolygonTest returns >0 if inside, 0 if on edge, <0 if outside
                        dist = cv2.pointPolygonTest(roi_polygon, (float(pt[0]), float(pt[1])), measureDist=False)
                        inside_mask.append(dist >= 0)
                    
                    inside_mask = np.array(inside_mask, dtype=bool)
                    points = points[inside_mask]
                    confs = confs[inside_mask]
            else:
                scale_x = vid_w / proc_w
                scale_y = vid_h / proc_h
                if len(points) > 0:
                    points[:, 0] *= scale_x
                    points[:, 1] *= scale_y
            
            # Temporal smoothing
            if smoother is not None and len(points) > 0:
                points, confs, _ = smoother.update(points, confs)
            
            # Run analytics
            analytics_results = analytics.analyze(points, confs)
            
            # Render visualization
            rendered = visualizer.render(
                frame, points, confs, analytics_results,
                zones=analytics.zones,
                show_points=args.show_points,
                show_heatmap=args.show_heatmap,
                show_dashboard=args.show_dashboard,
                fps=current_fps,
            )
            
            # Dim the outside of the polygon for better visibility
            if roi_polygon is not None:
                mask = np.zeros((vid_h, vid_w), dtype=np.uint8)
                cv2.fillPoly(mask, [roi_polygon], 255)
                mask_inv = cv2.bitwise_not(mask)
                
                # Darken the outside area by 50%
                outside_dim = cv2.bitwise_and(rendered, rendered, mask=mask_inv)
                outside_dim = (outside_dim * 0.5).astype(np.uint8)
                
                inside = cv2.bitwise_and(rendered, rendered, mask=mask)
                rendered = cv2.add(inside, outside_dim)
                
                # Draw the polygon boundary
                cv2.polylines(rendered, [roi_polygon], True, (0, 255, 0), 2)
            
            # Save outputs
            if args.save_video:
                visualizer.write_frame(rendered)
            
            if csv_writer:
                csv_writer.writerow([
                    frame_idx,
                    f"{frame_idx / vid_fps:.3f}",
                    analytics_results['total_count'],
                    analytics_results.get('congestion_level', 'N/A'),
                    analytics_results.get('temporal', {}).get('count_trend', 'N/A'),
                    f"{current_fps:.1f}",
                ])
            
            # Display
            if not args.no_display:
                cv2.namedWindow('P2PNet Crowd Analytics', cv2.WINDOW_NORMAL)
                cv2.imshow('P2PNet Crowd Analytics', rendered)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # q or ESC
                    break
            
            # FPS calculation
            fps_counter += 1
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                current_fps = fps_counter / elapsed
                fps_counter = 0
                fps_timer = time.time()
            
            t_end = time.perf_counter()
            frame_idx += 1
            
            # Progress update
            elapsed_total = int(time.time() - start_time_total)
            m, s = divmod(elapsed_total, 60)
            h, m = divmod(m, 60)
            elapsed_str = f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"
            
            if total_frames > 0:
                progress = frame_idx / total_frames * 100
                print(f"\r  [{progress:.1f}%] Frame {frame_idx}/{total_frames} | "
                      f"Count: {analytics_results['total_count']} | FPS: {current_fps:.1f} | "
                      f"Elapsed: {elapsed_str}   ", end='', flush=True)
            else:
                print(f"\r  Frame {frame_idx} | Count: {analytics_results['total_count']} | "
                      f"FPS: {current_fps:.1f} | Elapsed: {elapsed_str}   ", end='', flush=True)
    
    finally:
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if args.save_video:
            visualizer.stop_recording()
        if csv_file:
            csv_file.close()
            print(f"Analytics saved to {args.save_csv}")
    
    print(f"\nProcessed {frame_idx} frames.")


if __name__ == '__main__':
    main()
