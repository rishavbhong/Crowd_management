"""
Create a test video from the congested crowd images for demo purposes.
Pans across each image to simulate camera motion.
"""
import cv2
import numpy as np
import glob
import os
from dotenv import load_dotenv

load_dotenv()
data_dir = os.getenv('P2PNET_DATA_DIR', '.')

def create_test_video(output_path=os.path.join(data_dir, "test_crowd_video.mp4"), fps=24, duration_per_image=4):
    """Create a panning test video from congested images."""
    
    # Collect all test images
    image_paths = sorted(glob.glob("./vis/congested*.png")) + ["./vis/demo1.jpg"]
    print(f"Found {len(image_paths)} images: {[os.path.basename(p) for p in image_paths]}")
    
    if not image_paths:
        print("ERROR: No images found!")
        return
    
    # Output video settings
    out_w, out_h = 1280, 720  # HD output
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))
    
    total_frames = 0
    
    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            print(f"  Skipping {img_path} (failed to load)")
            continue
        
        h, w = img.shape[:2]
        print(f"  Processing {os.path.basename(img_path)}: {w}x{h}")
        
        # Scale image to be taller than output
        scale = max(out_h / h, out_w / w) * 1.3
        new_w = int(w * scale)
        new_h = int(h * scale)
        img_scaled = cv2.resize(img, (new_w, new_h))
        
        # Pan across the image
        frames = fps * duration_per_image
        max_dx = max(0, new_w - out_w)
        max_dy = max(0, new_h - out_h)
        
        for i in range(frames):
            t = i / frames
            # Smooth pan (ease in/out)
            t_smooth = 0.5 * (1 - np.cos(np.pi * t))
            
            x = int(t_smooth * max_dx)
            y = int(t_smooth * max_dy * 0.3)  # Less vertical movement
            
            crop = img_scaled[y:y+out_h, x:x+out_w]
            
            # Pad if needed
            if crop.shape[0] < out_h or crop.shape[1] < out_w:
                padded = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                padded[:crop.shape[0], :crop.shape[1]] = crop
                crop = padded
            
            writer.write(crop)
            total_frames += 1
    
    writer.release()
    print(f"\nVideo saved: {output_path}")
    print(f"  {total_frames} frames @ {fps} FPS = {total_frames/fps:.1f}s")

if __name__ == "__main__":
    create_test_video()
