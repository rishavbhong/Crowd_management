"""
ONNX Export for P2PNet models.

Exports the trained P2PNet model to ONNX format for deployment.
Supports dynamic batch size and spatial dimensions.

Usage:
    python export_onnx.py --weight_path ./ckpt/best_mae.pth --backbone vgg16_bn --output model.onnx
    python export_onnx.py --weight_path ./ckpt/best_mae.pth --backbone convnext_tiny --fp16
"""

import argparse
import os
import time

import torch
import numpy as np


def get_args():
    parser = argparse.ArgumentParser('P2PNet ONNX Export')
    parser.add_argument('--backbone', default='vgg16_bn', type=str)
    parser.add_argument('--fpn_type', default='fpn', choices=['fpn', 'bifpn'])
    parser.add_argument('--use_multi_scale', action='store_true')
    parser.add_argument('--row', default=2, type=int)
    parser.add_argument('--line', default=2, type=int)
    parser.add_argument('--weight_path', required=True, help='Path to trained weights (.pth)')
    parser.add_argument('--output', default='p2pnet.onnx', help='Output ONNX file path')
    parser.add_argument('--input_size', nargs=2, type=int, default=[512, 768],
                        help='Example input size as H W')
    parser.add_argument('--fp16', action='store_true', help='Export in FP16')
    parser.add_argument('--opset', default=14, type=int, help='ONNX opset version')
    parser.add_argument('--dynamic', action='store_true', default=True,
                        help='Use dynamic axes for batch and spatial dims')
    parser.add_argument('--validate', action='store_true', default=True,
                        help='Validate ONNX model against PyTorch output')
    parser.add_argument('--gpu_id', default=0, type=int)
    return parser.parse_args()


def main():
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Build model
    print(f"Building model: backbone={args.backbone}, fpn={args.fpn_type}")
    from types import SimpleNamespace
    model_args = SimpleNamespace(
        backbone=args.backbone,
        fpn_type=args.fpn_type,
        use_multi_scale=args.use_multi_scale,
        use_density=False,
        row=args.row,
        line=args.line,
    )
    
    from models import build_model
    model = build_model(model_args, training=False)
    
    # Load weights
    if args.weight_path and os.path.exists(args.weight_path):
        print(f"Loading weights from {args.weight_path}")
        checkpoint = torch.load(args.weight_path, map_location='cpu')
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print("[WARN] No weights loaded — exporting with random weights")
    
    model.to(device)
    model.eval()
    
    # Create dummy input
    H, W = args.input_size
    dummy_input = torch.randn(1, 3, H, W, device=device)
    
    if args.fp16 and device.type == 'cuda':
        model = model.half()
        dummy_input = dummy_input.half()
        print("Exporting in FP16 mode")
    
    # Get PyTorch output for validation
    with torch.no_grad():
        pt_output = model(dummy_input)
    
    # Define dynamic axes
    dynamic_axes = None
    if args.dynamic:
        dynamic_axes = {
            'input': {0: 'batch_size', 2: 'height', 3: 'width'},
            'pred_logits': {0: 'batch_size', 1: 'num_points'},
            'pred_points': {0: 'batch_size', 1: 'num_points'},
        }
    
    # Export to ONNX
    print(f"\nExporting to ONNX (opset={args.opset})...")
    t0 = time.time()
    
    torch.onnx.export(
        model,
        dummy_input,
        args.output,
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['pred_logits', 'pred_points'],
        dynamic_axes=dynamic_axes,
    )
    
    t1 = time.time()
    file_size = os.path.getsize(args.output) / (1024 * 1024)
    print(f"  Export completed in {t1-t0:.1f}s")
    print(f"  Output: {args.output} ({file_size:.1f} MB)")
    
    # Validate ONNX model
    if args.validate:
        print("\nValidating ONNX model...")
        try:
            import onnx
            onnx_model = onnx.load(args.output)
            onnx.checker.check_model(onnx_model)
            print("  ONNX model structure: VALID")
        except ImportError:
            print("  [WARN] onnx package not installed, skipping structure check")
        except Exception as e:
            print(f"  [WARN] ONNX validation failed: {e}")
        
        # Numerical validation with ONNX Runtime
        try:
            import onnxruntime as ort
            
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            sess = ort.InferenceSession(args.output, providers=providers)
            
            # Run ONNX inference
            input_np = dummy_input.cpu().float().numpy()
            ort_outputs = sess.run(None, {'input': input_np})
            
            # Compare outputs
            pt_logits = pt_output['pred_logits'].cpu().float().numpy()
            pt_points = pt_output['pred_points'].cpu().float().numpy()
            
            logits_diff = np.abs(ort_outputs[0] - pt_logits).max()
            points_diff = np.abs(ort_outputs[1] - pt_points).max()
            
            print(f"  Max logits difference: {logits_diff:.6f}")
            print(f"  Max points difference: {points_diff:.6f}")
            
            if logits_diff < 0.01 and points_diff < 1.0:
                print("  Numerical validation: PASSED ✓")
            else:
                print("  Numerical validation: WARNING — differences detected")
                print("  (Small differences are expected with FP16 or dynamic shapes)")
                
        except ImportError:
            print("  [WARN] onnxruntime not installed, skipping numerical validation")
            print("  Install with: pip install onnxruntime-gpu")
    
    print("\n" + "="*50)
    print("Export Summary")
    print("="*50)
    print(f"  Model:     {args.backbone} + {args.fpn_type}")
    print(f"  Input:     [1, 3, {H}, {W}]")
    print(f"  Output:    pred_logits [{pt_output['pred_logits'].shape}]")
    print(f"             pred_points [{pt_output['pred_points'].shape}]")
    print(f"  File:      {args.output} ({file_size:.1f} MB)")
    print(f"  Precision: {'FP16' if args.fp16 else 'FP32'}")
    print(f"  Dynamic:   {args.dynamic}")


if __name__ == '__main__':
    main()
