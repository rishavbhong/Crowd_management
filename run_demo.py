"""
Quick demo inference script for P2PNet.
Runs on CPU or GPU with the pre-trained SHTechA weights.
"""
import os
import sys
import time
import argparse

import torch
import torchvision.transforms as standard_transforms
import numpy as np
import cv2
from PIL import Image

from models import build_model


def main():
    parser = argparse.ArgumentParser("P2PNet Demo Inference")
    parser.add_argument("--img", default="./vis/demo1.jpg", help="Input image path")
    parser.add_argument("--weight_path", default="./weights/SHTechA.pth", help="Model weights")
    parser.add_argument("--backbone", default="vgg16_bn", type=str)
    parser.add_argument("--fpn_type", default="fpn", choices=["fpn", "bifpn"])
    parser.add_argument("--row", default=2, type=int)
    parser.add_argument("--line", default=2, type=int)
    parser.add_argument("--threshold", default=0.5, type=float)
    parser.add_argument("--output", default="./output_demo.jpg", help="Output image path")
    args = parser.parse_args()

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Build model
    from types import SimpleNamespace
    model_args = SimpleNamespace(
        backbone=args.backbone,
        fpn_type=args.fpn_type,
        use_multi_scale=False,
        use_density=False,
        row=args.row,
        line=args.line,
        pretrained_backbone=False,  # Skip download — we load full checkpoint next
    )
    print(f"Building model: backbone={args.backbone}, fpn={args.fpn_type}")
    
    # Temporarily disable pretrained backbone download —
    # we'll load the full checkpoint (including backbone weights) next.
    model = build_model(model_args, training=False)

    # Load weights
    print(f"Loading weights: {args.weight_path}")
    checkpoint = torch.load(args.weight_path, map_location="cpu")
    if "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    print("Model loaded.")

    # Preprocessing
    transform = standard_transforms.Compose([
        standard_transforms.ToTensor(),
        standard_transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                      std=[0.229, 0.224, 0.225]),
    ])

    # Load and resize image (must be divisible by 128)
    img_raw = Image.open(args.img).convert("RGB")
    w, h = img_raw.size
    new_w = (w // 128) * 128
    new_h = (h // 128) * 128
    img_raw = img_raw.resize((new_w, new_h), Image.LANCZOS)
    print(f"Input: {args.img} ({w}x{h}) -> resized to ({new_w}x{new_h})")

    # Run inference
    img_tensor = transform(img_raw).unsqueeze(0).to(device)
    
    print("Running inference...")
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model(img_tensor)
    t1 = time.perf_counter()

    # Post-process
    scores = torch.nn.functional.softmax(outputs["pred_logits"], -1)[0, :, 1]
    points = outputs["pred_points"][0]
    mask = scores > args.threshold
    pred_points = points[mask].detach().cpu().numpy()
    pred_count = len(pred_points)

    print(f"Inference time: {(t1 - t0) * 1000:.1f} ms")
    print(f"Predicted count: {pred_count} people (threshold={args.threshold})")

    # Visualize
    img_vis = cv2.cvtColor(np.array(img_raw), cv2.COLOR_RGB2BGR)
    for p in pred_points:
        cv2.circle(img_vis, (int(p[0]), int(p[1])), 2, (0, 0, 255), -1)

    # Add count label
    label = f"Count: {pred_count}"
    cv2.rectangle(img_vis, (5, 5), (200, 40), (0, 0, 0), -1)
    cv2.putText(img_vis, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imwrite(args.output, img_vis)
    print(f"Output saved to: {args.output}")


if __name__ == "__main__":
    main()
