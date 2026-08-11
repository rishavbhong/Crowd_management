"""
Comprehensive Evaluation System for P2PNet.

Metrics:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- Localization Precision/Recall at distance thresholds (σ=4,8,16 px)
- FPS and latency
- FLOPs and parameter count
- Per-image analysis with worst-case identification

Usage:
    python evaluate.py --weight_path ./ckpt/best_mae.pth --data_root ./data --dataset_file SHHA
    python evaluate.py --weight_path ./ckpt/best_mae.pth --data_root ./data --backbone convnext_tiny --report
"""

import argparse
import os
import time
import json
import datetime

import torch
import torchvision.transforms as standard_transforms
import numpy as np
from torch.utils.data import DataLoader

from models import build_model
from crowd_datasets import build_dataset
import util.misc as utils

import warnings
warnings.filterwarnings('ignore')


def get_args():
    parser = argparse.ArgumentParser('P2PNet Evaluation')
    
    # Model
    parser.add_argument('--backbone', default='vgg16_bn', type=str)
    parser.add_argument('--fpn_type', default='fpn', choices=['fpn', 'bifpn'])
    parser.add_argument('--use_multi_scale', action='store_true')
    parser.add_argument('--row', default=2, type=int)
    parser.add_argument('--line', default=2, type=int)
    parser.add_argument('--weight_path', required=True)
    
    # Data
    parser.add_argument('--dataset_file', default='SHHA')
    parser.add_argument('--data_root', required=True)
    parser.add_argument('--num_workers', default=4, type=int)
    
    # Eval settings
    parser.add_argument('--threshold', default=0.5, type=float)
    parser.add_argument('--loc_thresholds', nargs='+', type=float, default=[4, 8, 16],
                        help='Distance thresholds for localization precision/recall (pixels)')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--gpu_id', default=0, type=int)
    
    # Output
    parser.add_argument('--report', action='store_true', default=True,
                        help='Generate evaluation report')
    parser.add_argument('--output_dir', default='./eval_results')
    
    return parser.parse_args()


def compute_localization_metrics(pred_points, gt_points, distance_threshold):
    """
    Compute localization precision and recall at a given distance threshold.
    
    A predicted point is a true positive if it is within `distance_threshold`
    pixels of a ground truth point (1-to-1 matching via greedy nearest neighbor).
    
    Args:
        pred_points: np.array [M, 2] predicted points
        gt_points: np.array [N, 2] ground truth points
        distance_threshold: maximum distance for a match (pixels)
    
    Returns:
        precision, recall, f1, tp, fp, fn
    """
    if len(pred_points) == 0 and len(gt_points) == 0:
        return 1.0, 1.0, 1.0, 0, 0, 0
    if len(pred_points) == 0:
        return 0.0, 0.0, 0.0, 0, 0, len(gt_points)
    if len(gt_points) == 0:
        return 0.0, 0.0, 0.0, 0, len(pred_points), 0
    
    # Distance matrix [M, N]
    dists = np.linalg.norm(
        pred_points[:, None, :] - gt_points[None, :, :], axis=2
    )
    
    # Greedy matching
    tp = 0
    used_gt = set()
    used_pred = set()
    
    flat_indices = np.argsort(dists.ravel())
    for flat_idx in flat_indices:
        p_idx = flat_idx // len(gt_points)
        g_idx = flat_idx % len(gt_points)
        
        if p_idx in used_pred or g_idx in used_gt:
            continue
        if dists[p_idx, g_idx] > distance_threshold:
            break
        
        tp += 1
        used_pred.add(p_idx)
        used_gt.add(g_idx)
    
    fp = len(pred_points) - tp
    fn = len(gt_points) - tp
    
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    
    return precision, recall, f1, tp, fp, fn


@torch.no_grad()
def evaluate(model, data_loader, device, threshold=0.5, loc_thresholds=[4, 8, 16],
             use_amp=False):
    """
    Run comprehensive evaluation.
    
    Returns:
        results: dict with all metrics
        per_image: list of per-image results
    """
    model.eval()
    
    maes = []
    mses = []
    per_image = []
    loc_metrics = {t: {'precisions': [], 'recalls': [], 'f1s': []} for t in loc_thresholds}
    
    latencies = []
    
    for samples, targets in data_loader:
        samples = samples.to(device, non_blocking=True)
        
        # Measure inference time
        torch.cuda.synchronize() if device.type == 'cuda' else None
        t0 = time.perf_counter()
        
        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(samples)
        else:
            outputs = model(samples)
        
        torch.cuda.synchronize() if device.type == 'cuda' else None
        t1 = time.perf_counter()
        latencies.append((t1 - t0) * 1000)
        
        # Extract predictions
        scores = torch.nn.functional.softmax(outputs['pred_logits'], -1)[:, :, 1][0]
        pred_points = outputs['pred_points'][0]
        
        gt_points = targets[0]['point'].numpy()
        gt_cnt = len(gt_points)
        
        # Filter by threshold
        mask = scores > threshold
        points = pred_points[mask].detach().cpu().numpy()
        pred_cnt = len(points)
        
        # MAE / MSE
        mae = abs(pred_cnt - gt_cnt)
        mse = (pred_cnt - gt_cnt) ** 2
        maes.append(float(mae))
        mses.append(float(mse))
        
        # Localization metrics at each threshold
        for t in loc_thresholds:
            if len(gt_points) > 0:
                p, r, f1, _, _, _ = compute_localization_metrics(points, gt_points, t)
            else:
                p, r, f1 = (1.0, 1.0, 1.0) if len(points) == 0 else (0.0, 0.0, 0.0)
            loc_metrics[t]['precisions'].append(p)
            loc_metrics[t]['recalls'].append(r)
            loc_metrics[t]['f1s'].append(f1)
        
        # Per-image record
        image_id = targets[0].get('image_id', torch.tensor([-1]))
        per_image.append({
            'image_id': int(image_id.item()) if hasattr(image_id, 'item') else int(image_id),
            'gt_count': gt_cnt,
            'pred_count': pred_cnt,
            'mae': float(mae),
            'latency_ms': latencies[-1],
        })
    
    # Aggregate metrics
    results = {
        'mae': float(np.mean(maes)),
        'rmse': float(np.sqrt(np.mean(mses))),
        'mae_std': float(np.std(maes)),
        'total_images': len(maes),
        'avg_latency_ms': float(np.mean(latencies)),
        'median_latency_ms': float(np.median(latencies)),
        'fps': float(1000.0 / np.mean(latencies)) if latencies else 0,
    }
    
    # Localization metrics
    for t in loc_thresholds:
        results[f'precision@{t}px'] = float(np.mean(loc_metrics[t]['precisions']))
        results[f'recall@{t}px'] = float(np.mean(loc_metrics[t]['recalls']))
        results[f'f1@{t}px'] = float(np.mean(loc_metrics[t]['f1s']))
    
    # Worst cases
    sorted_by_mae = sorted(per_image, key=lambda x: x['mae'], reverse=True)
    results['worst_5'] = sorted_by_mae[:5]
    
    return results, per_image


def count_parameters(model):
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def generate_report(results, per_image, args, total_params, trainable_params):
    """Generate markdown evaluation report."""
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    report = f"""# P2PNet Evaluation Report

**Generated**: {timestamp}

## Configuration
| Setting | Value |
|---------|-------|
| Backbone | {args.backbone} |
| FPN Type | {args.fpn_type} |
| Multi-scale | {args.use_multi_scale} |
| Dataset | {args.dataset_file} |
| Threshold | {args.threshold} |
| Weights | {args.weight_path} |
| AMP | {args.amp} |

## Model Info
| Metric | Value |
|--------|-------|
| Total Parameters | {total_params:,} ({total_params/1e6:.1f}M) |
| Trainable Parameters | {trainable_params:,} ({trainable_params/1e6:.1f}M) |

## Counting Metrics
| Metric | Value |
|--------|-------|
| **MAE** | **{results['mae']:.2f}** |
| **RMSE** | **{results['rmse']:.2f}** |
| MAE Std | {results['mae_std']:.2f} |
| Total Images | {results['total_images']} |

## Localization Metrics
| Threshold | Precision | Recall | F1 |
|-----------|-----------|--------|-----|
"""
    for t in args.loc_thresholds:
        p = results.get(f'precision@{t}px', 0)
        r = results.get(f'recall@{t}px', 0)
        f1 = results.get(f'f1@{t}px', 0)
        report += f"| {t}px | {p:.4f} | {r:.4f} | {f1:.4f} |\n"
    
    report += f"""
## Performance
| Metric | Value |
|--------|-------|
| Avg Latency | {results['avg_latency_ms']:.2f} ms |
| Median Latency | {results['median_latency_ms']:.2f} ms |
| FPS | {results['fps']:.1f} |

## Worst Cases (by MAE)
| Image ID | GT Count | Pred Count | MAE |
|----------|----------|------------|-----|
"""
    for w in results.get('worst_5', []):
        report += f"| {w['image_id']} | {w['gt_count']} | {w['pred_count']} | {w['mae']:.0f} |\n"
    
    return report


def main():
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Build model
    print(f"Building model: {args.backbone} + {args.fpn_type}")
    from types import SimpleNamespace
    model_args = SimpleNamespace(
        backbone=args.backbone,
        fpn_type=args.fpn_type,
        use_multi_scale=args.use_multi_scale,
        use_density=False,
        row=args.row,
        line=args.line,
        dataset_file=args.dataset_file,
    )
    
    model = build_model(model_args, training=False)
    
    # Load weights
    print(f"Loading weights: {args.weight_path}")
    checkpoint = torch.load(args.weight_path, map_location='cpu')
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    
    total_params, trainable_params = count_parameters(model)
    print(f"Parameters: {total_params/1e6:.1f}M total, {trainable_params/1e6:.1f}M trainable")
    
    # Build dataset
    loading_data = build_dataset(args=SimpleNamespace(dataset_file=args.dataset_file))
    _, val_set = loading_data(args.data_root)
    
    data_loader_val = DataLoader(
        val_set, batch_size=1,
        sampler=torch.utils.data.SequentialSampler(val_set),
        drop_last=False, collate_fn=utils.collate_fn_crowd,
        num_workers=args.num_workers, pin_memory=True,
    )
    print(f"Validation set: {len(val_set)} images")
    
    # Run evaluation
    print("\nRunning evaluation...")
    results, per_image = evaluate(
        model, data_loader_val, device,
        threshold=args.threshold,
        loc_thresholds=args.loc_thresholds,
        use_amp=args.amp,
    )
    
    # Print results
    print(f"\n{'='*50}")
    print("EVALUATION RESULTS")
    print(f"{'='*50}")
    print(f"  MAE:            {results['mae']:.2f}")
    print(f"  RMSE:           {results['rmse']:.2f}")
    print(f"  FPS:            {results['fps']:.1f}")
    print(f"  Avg Latency:    {results['avg_latency_ms']:.2f} ms")
    
    for t in args.loc_thresholds:
        p = results.get(f'precision@{t}px', 0)
        r = results.get(f'recall@{t}px', 0)
        f1 = results.get(f'f1@{t}px', 0)
        print(f"  P/R/F1 @{t}px:  {p:.4f} / {r:.4f} / {f1:.4f}")
    
    # Save results
    results_path = os.path.join(args.output_dir, 'eval_results.json')
    with open(results_path, 'w') as f:
        # Remove non-serializable items
        save_results = {k: v for k, v in results.items()}
        json.dump(save_results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")
    
    # Per-image results
    per_image_path = os.path.join(args.output_dir, 'per_image_results.json')
    with open(per_image_path, 'w') as f:
        json.dump(per_image, f, indent=2)
    
    # Generate report
    if args.report:
        report = generate_report(results, per_image, args, total_params, trainable_params)
        report_path = os.path.join(args.output_dir, 'eval_report.md')
        with open(report_path, 'w') as f:
            f.write(report)
        print(f"Report saved to {report_path}")


if __name__ == '__main__':
    main()
