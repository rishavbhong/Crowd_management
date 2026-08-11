"""
Benchmark script for P2PNet model performance profiling.

Measures:
- FPS (frames per second)
- Latency (ms per frame)
- VRAM usage (peak GPU memory)
- FLOPs and parameter count
- Throughput at different input resolutions

Usage:
    python benchmark.py --backbone convnext_tiny --fpn_type bifpn --input_size 512 768
    python benchmark.py --backbone vgg16_bn --amp
"""

import argparse
import time
import json
import os

import torch
import numpy as np


def get_args():
    parser = argparse.ArgumentParser('P2PNet Benchmark', add_help=False)
    parser.add_argument('--backbone', default='vgg16_bn', type=str)
    parser.add_argument('--fpn_type', default='fpn', choices=['fpn', 'bifpn'])
    parser.add_argument('--use_multi_scale', action='store_true')
    parser.add_argument('--row', default=2, type=int)
    parser.add_argument('--line', default=2, type=int)
    parser.add_argument('--input_size', nargs=2, type=int, default=[512, 768],
                        help='Input size as H W')
    parser.add_argument('--batch_size', default=1, type=int)
    parser.add_argument('--amp', action='store_true', help='Use FP16 inference')
    parser.add_argument('--warmup_iters', default=50, type=int)
    parser.add_argument('--bench_iters', default=200, type=int)
    parser.add_argument('--gpu_id', default=0, type=int)
    parser.add_argument('--output', default='./benchmark_results.json',
                        help='Path to save results')
    return parser.parse_args()


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_flops(model, input_tensor):
    """Estimate FLOPs using fvcore if available, otherwise skip."""
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, input_tensor)
        return flops.total()
    except ImportError:
        print("[WARN] fvcore not installed, skipping FLOPs estimation. "
              "Install with: pip install fvcore")
        return None
    except Exception as e:
        print(f"[WARN] FLOPs estimation failed: {e}")
        return None


def benchmark_inference(model, input_tensor, warmup_iters, bench_iters, use_amp=False):
    """Run inference benchmark and measure latency/FPS."""
    model.eval()
    device = input_tensor.device
    
    # Warmup — let CUDA kernels compile and stabilize
    print(f"  Warming up ({warmup_iters} iterations)...")
    with torch.no_grad():
        for _ in range(warmup_iters):
            if use_amp:
                with torch.cuda.amp.autocast():
                    _ = model(input_tensor)
            else:
                _ = model(input_tensor)
    
    torch.cuda.synchronize()
    
    # Benchmark
    print(f"  Benchmarking ({bench_iters} iterations)...")
    torch.cuda.reset_peak_memory_stats()
    
    latencies = []
    with torch.no_grad():
        for _ in range(bench_iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            
            if use_amp:
                with torch.cuda.amp.autocast():
                    outputs = model(input_tensor)
            else:
                outputs = model(input_tensor)
            
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            latencies.append((t1 - t0) * 1000)  # ms
    
    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
    
    latencies = np.array(latencies)
    return {
        'mean_latency_ms': float(np.mean(latencies)),
        'median_latency_ms': float(np.median(latencies)),
        'std_latency_ms': float(np.std(latencies)),
        'p95_latency_ms': float(np.percentile(latencies, 95)),
        'p99_latency_ms': float(np.percentile(latencies, 99)),
        'fps': float(1000.0 / np.mean(latencies)) * input_tensor.shape[0],
        'peak_vram_mb': float(peak_vram),
        'num_predictions': int(outputs['pred_logits'].shape[1]),
    }


def main():
    args = get_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA: {torch.version.cuda}")
    
    # Build model
    print(f"\nBuilding model: backbone={args.backbone}, fpn={args.fpn_type}")
    
    # Create a minimal args namespace for build_model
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
    model.to(device)
    model.eval()
    
    # Count parameters
    total_params, trainable_params = count_parameters(model)
    print(f"Parameters: {total_params:,} total, {trainable_params:,} trainable")
    print(f"  = {total_params / 1e6:.1f}M total, {trainable_params / 1e6:.1f}M trainable")
    
    # Create dummy input
    H, W = args.input_size
    input_tensor = torch.randn(args.batch_size, 3, H, W, device=device)
    print(f"\nInput: batch_size={args.batch_size}, size={H}x{W}")
    
    # FLOPs estimation
    print("\nEstimating FLOPs...")
    flops = estimate_flops(model, input_tensor)
    if flops is not None:
        print(f"  FLOPs: {flops / 1e9:.2f} GFLOPs")
    
    # FP32 benchmark
    print(f"\n{'='*50}")
    print("FP32 Inference Benchmark")
    print(f"{'='*50}")
    fp32_results = benchmark_inference(
        model, input_tensor, args.warmup_iters, args.bench_iters, use_amp=False
    )
    
    print(f"  Mean latency:  {fp32_results['mean_latency_ms']:.2f} ms")
    print(f"  Median latency: {fp32_results['median_latency_ms']:.2f} ms")
    print(f"  P95 latency:   {fp32_results['p95_latency_ms']:.2f} ms")
    print(f"  FPS:           {fp32_results['fps']:.1f}")
    print(f"  Peak VRAM:     {fp32_results['peak_vram_mb']:.1f} MB")
    print(f"  Predictions:   {fp32_results['num_predictions']}")
    
    # FP16 benchmark (if requested)
    fp16_results = None
    if args.amp and device.type == 'cuda':
        print(f"\n{'='*50}")
        print("FP16 (AMP) Inference Benchmark")
        print(f"{'='*50}")
        fp16_results = benchmark_inference(
            model, input_tensor, args.warmup_iters, args.bench_iters, use_amp=True
        )
        print(f"  Mean latency:  {fp16_results['mean_latency_ms']:.2f} ms")
        print(f"  Median latency: {fp16_results['median_latency_ms']:.2f} ms")
        print(f"  P95 latency:   {fp16_results['p95_latency_ms']:.2f} ms")
        print(f"  FPS:           {fp16_results['fps']:.1f}")
        print(f"  Peak VRAM:     {fp16_results['peak_vram_mb']:.1f} MB")
        
        speedup = fp32_results['mean_latency_ms'] / fp16_results['mean_latency_ms']
        print(f"\n  FP16 speedup: {speedup:.2f}x")
    
    # Save results
    results = {
        'config': {
            'backbone': args.backbone,
            'fpn_type': args.fpn_type,
            'use_multi_scale': args.use_multi_scale,
            'input_size': args.input_size,
            'batch_size': args.batch_size,
        },
        'model': {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'flops': flops,
        },
        'fp32': fp32_results,
    }
    if fp16_results:
        results['fp16'] = fp16_results
    
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
