"""
P2PNet single-image test / evaluation script.

Supports all model configurations including BiFPN, ConvNeXt backbones,
multi-scale prediction, and density head.

Usage:
    # Standard VGG16-BN
    python run_test.py --weight_path weights/SHTechA.pth --output_dir ./out

    # BiFPN + ConvNeXt (must match training config)
    python run_test.py --weight_path ckpt/best.pth --backbone convnext_tiny --fpn_type bifpn --output_dir ./out

    # With density head
    python run_test.py --weight_path ckpt/best.pth --use_density --output_dir ./out
"""
import argparse
import os
import time

import torch
import torchvision.transforms as standard_transforms
import numpy as np

from PIL import Image
import cv2
from models import build_model
import warnings
warnings.filterwarnings('ignore')


def get_args_parser():
    parser = argparse.ArgumentParser('Set parameters for P2PNet evaluation', add_help=False)

    # * Backbone
    parser.add_argument('--backbone', default='vgg16_bn', type=str,
                        help="Name of the convolutional backbone to use. "
                             "Must match the backbone used during training.")

    # * FPN type — must match training config
    parser.add_argument('--fpn_type', default='fpn', type=str, choices=['fpn', 'bifpn'],
                        help="Feature pyramid type: 'fpn' (original) or 'bifpn'. "
                             "Must match training configuration.")

    # * Multi-scale — must match training config
    parser.add_argument('--use_multi_scale', action='store_true',
                        help="Use multi-scale prediction. Must match training configuration.")

    # * Density head — must match training config
    parser.add_argument('--use_density', action='store_true',
                        help="Enable density head. Must match training configuration.")

    parser.add_argument('--row', default=2, type=int,
                        help="row number of anchor points")
    parser.add_argument('--line', default=2, type=int,
                        help="line number of anchor points")

    parser.add_argument('--output_dir', default='',
                        help='path where to save output images')
    parser.add_argument('--weight_path', default='',
                        help='path where the trained weights are saved')
    parser.add_argument('--threshold', default=0.5, type=float,
                        help='confidence threshold for counting predictions (default: 0.5)')

    parser.add_argument('--gpu_id', default=0, type=int, help='the gpu used for evaluation')

    return parser


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = '{}'.format(args.gpu_id)

    print(args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Build model using SimpleNamespace to avoid requiring a full args object
    from types import SimpleNamespace
    model_args = SimpleNamespace(
        backbone=args.backbone,
        fpn_type=args.fpn_type,
        use_multi_scale=args.use_multi_scale,
        use_density=args.use_density,
        row=args.row,
        line=args.line,
        pretrained_backbone=False,  # skip pretrained download — load from checkpoint below
    )

    model = build_model(model_args, training=False)

    # Load weights — supports both old (raw state_dict) and new (with 'model' key) checkpoints
    if args.weight_path:
        print(f"Loading weights: {args.weight_path}")
        checkpoint = torch.load(args.weight_path, map_location='cpu')
        if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
            # Print arch metadata if available (Task 5)
            if 'arch' in checkpoint:
                saved_arch = checkpoint['arch']
                print(f"Checkpoint arch: {saved_arch}")
                _check_arch_compat(args, saved_arch)
        else:
            model.load_state_dict(checkpoint)
    else:
        print("[WARN] No weight_path provided — running with random weights")

    model.to(device)
    model.eval()

    # Preprocessing transform
    transform = standard_transforms.Compose([
        standard_transforms.ToTensor(),
        standard_transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # set your image path here
    img_path = "./vis/demo1.jpg"
    # load the images
    img_raw = Image.open(img_path).convert('RGB')
    # round the size to be divisible by 128
    width, height = img_raw.size
    new_width = width // 128 * 128
    new_height = height // 128 * 128
    img_raw = img_raw.resize((new_width, new_height), Image.LANCZOS)

    # pre-processing
    img = transform(img_raw)

    samples = torch.Tensor(img).unsqueeze(0)
    samples = samples.to(device)

    # run inference
    t0 = time.perf_counter()
    with torch.no_grad():
        outputs = model(samples)
    t1 = time.perf_counter()

    outputs_scores = torch.nn.functional.softmax(outputs['pred_logits'], -1)[:, :, 1][0]
    outputs_points = outputs['pred_points'][0]

    threshold = args.threshold
    # filter the predictions
    points = outputs_points[outputs_scores > threshold].detach().cpu().numpy().tolist()
    predict_cnt = int((outputs_scores > threshold).sum())

    print(f"Inference time: {(t1 - t0) * 1000:.1f} ms")
    print(f"Predicted count: {predict_cnt} people (threshold={threshold})")

    # draw the predictions
    size = 2
    img_to_draw = cv2.cvtColor(np.array(img_raw), cv2.COLOR_RGB2BGR)
    for p in points:
        img_to_draw = cv2.circle(img_to_draw, (int(p[0]), int(p[1])), size, (0, 0, 255), -1)

    # add count label
    label = f"Count: {predict_cnt}"
    cv2.rectangle(img_to_draw, (5, 5), (220, 40), (0, 0, 0), -1)
    cv2.putText(img_to_draw, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # save the visualized image
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        out_path = os.path.join(args.output_dir, f'pred{predict_cnt}.jpg')
    else:
        out_path = f'pred{predict_cnt}.jpg'
    cv2.imwrite(out_path, img_to_draw)
    print(f"Output saved to: {out_path}")


def _check_arch_compat(args, saved_arch):
    """Warn if loaded checkpoint architecture doesn't match current args."""
    mismatches = []
    checks = [
        ('backbone', args.backbone),
        ('fpn_type', getattr(args, 'fpn_type', 'fpn')),
        ('use_density', getattr(args, 'use_density', False)),
        ('use_multi_scale', getattr(args, 'use_multi_scale', False)),
        ('row', args.row),
        ('line', args.line),
    ]
    for key, current_val in checks:
        if key in saved_arch and saved_arch[key] != current_val:
            mismatches.append(
                f"  {key}: checkpoint={saved_arch[key]!r}, current={current_val!r}"
            )
    if mismatches:
        raise RuntimeError(
            "Architecture mismatch between checkpoint and current args:\n"
            + "\n".join(mismatches)
            + "\n\nFix: update your --backbone, --fpn_type, --use_density, --use_multi_scale "
              "--row, --line args to match the checkpoint."
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser('P2PNet evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)