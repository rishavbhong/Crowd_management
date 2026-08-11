import argparse
import datetime
import random
import time
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader, DistributedSampler

from crowd_datasets import build_dataset
from engine import *
from models import build_model
from models.backbone_registry import list_backbones
import os
from tensorboardX import SummaryWriter
import warnings
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def get_args_parser():
    parser = argparse.ArgumentParser('Set parameters for training P2PNet', add_help=False)
    parser.add_argument('--lr', default=1e-4, type=float)
    parser.add_argument('--lr_backbone', default=1e-5, type=float)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--weight_decay', default=1e-4, type=float)
    parser.add_argument('--epochs', default=3500, type=int)
    parser.add_argument('--lr_drop', default=3500, type=int)
    parser.add_argument('--clip_max_norm', default=0.1, type=float,
                        help='gradient clipping max norm')

    # Model parameters
    parser.add_argument('--frozen_weights', type=str, default=None,
                        help="Path to the pretrained model. If set, only the mask head will be trained")

    # * Backbone — supports registry backbones
    parser.add_argument('--backbone', default='vgg16_bn', type=str,
                        help="Name of the convolutional backbone to use. "
                             "Options: vgg16_bn, vgg16, convnext_tiny, resnet18, "
                             "resnet50, mobilenetv3_large, efficientnet_b0")

    # * FPN type
    parser.add_argument('--fpn_type', default='fpn', type=str, choices=['fpn', 'bifpn'],
                        help="Feature pyramid type: 'fpn' (original) or 'bifpn' (bidirectional)")

    # * Multi-scale prediction
    parser.add_argument('--use_multi_scale', action='store_true',
                        help="Use multi-scale prediction from all FPN levels (P3+P4+P5)")

    # * Optional density head
    parser.add_argument('--use_density', action='store_true',
                        help="Enable optional density estimation auxiliary head with supervision")

    # * Matcher
    parser.add_argument('--set_cost_class', default=1, type=float,
                        help="Class coefficient in the matching cost")
    parser.add_argument('--set_cost_point', default=0.05, type=float,
                        help="L1 point coefficient in the matching cost")
    parser.add_argument('--match_distance_threshold', default=0.0, type=float,
                        help="Distance threshold (pixels) for Hungarian matcher pre-filtering. "
                             "0 = disabled (default). Speeds up matching for very dense scenes.")

    # * Loss coefficients
    parser.add_argument('--point_loss_coef', default=0.0002, type=float)
    parser.add_argument('--eos_coef', default=0.5, type=float,
                        help="Relative classification weight of the no-object class")

    # * Modular loss options (Task 1)
    parser.add_argument('--use_focal_loss', action='store_true',
                        help="Use Focal Cross-Entropy instead of standard cross-entropy for "
                             "classification. Better for dense crowd scenes with class imbalance.")
    parser.add_argument('--use_smooth_l1', action='store_true',
                        help="Use SmoothL1 instead of MSE for point regression. "
                             "More robust to annotation noise.")
    parser.add_argument('--density_weight', default=1.0, type=float,
                        help="Weight for the density supervision loss term (requires --use_density). "
                             "Higher values increase spatial regularization. Default: 1.0")

    parser.add_argument('--row', default=2, type=int,
                        help="row number of anchor points")
    parser.add_argument('--line', default=2, type=int,
                        help="line number of anchor points")

    # dataset parameters
    parser.add_argument('--dataset_file', default='SHHA',
                        help="Dataset to use: SHHA, SHHB, UCF_QNRF, NWPU, JHU")
    parser.add_argument('--data_root', default='./new_public_density_data',
                        help='path where the dataset is')

    parser.add_argument('--output_dir', default='./log',
                        help='path where to save, empty for no saving')
    parser.add_argument('--checkpoints_dir', default='./ckpt',
                        help='path where to save checkpoints, empty for no saving')
    parser.add_argument('--tensorboard_dir', default='./runs',
                        help='path where to save TensorBoard logs')

    # Reproducibility (Task 7)
    parser.add_argument('--seed', default=42, type=int,
                        help="Random seed for reproducibility. Default: 42")
    parser.add_argument('--deterministic', action='store_true',
                        help="Enable fully deterministic training (slower but reproducible). "
                             "Sets torch.use_deterministic_algorithms(True).")

    parser.add_argument('--resume', default='', help='resume from checkpoint')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--eval_freq', default=5, type=int,
                        help='frequency of evaluation, default: every 5 epochs')
    parser.add_argument('--gpu_id', default=0, type=int, help='the gpu used for training')

    # ====== GPU & Training Optimization Args ======
    parser.add_argument('--amp', action='store_true',
                        help='Enable AMP (Automatic Mixed Precision) training for GPU acceleration')
    parser.add_argument('--grad_accum_steps', default=1, type=int,
                        help='Gradient accumulation steps for effective larger batch size')
    parser.add_argument('--lr_scheduler', default='step', type=str,
                        choices=['step', 'cosine', 'warmup_cosine'],
                        help='Learning rate scheduler type')
    parser.add_argument('--warmup_epochs', default=5, type=int,
                        help='Number of warmup epochs for warmup_cosine scheduler')
    parser.add_argument('--save_every', default=50, type=int,
                        help='Save checkpoint every N epochs (0 = disable periodic saves)')
    parser.add_argument('--pin_memory', action='store_true', default=True,
                        help='Pin memory in dataloaders for faster GPU transfer')

    return parser


# ---------------------------------------------------------------------------
# Config validation (Task 9)
# ---------------------------------------------------------------------------

def validate_args(args):
    """Validate CLI arguments before training starts. Raises ValueError on invalid config."""
    errors = []

    # Backbone check
    valid_backbones = list_backbones() + ['vgg16_bn', 'vgg16']
    if args.backbone not in valid_backbones:
        errors.append(
            f"Unknown backbone '{args.backbone}'. "
            f"Valid options: {valid_backbones}"
        )

    # Dataset check
    valid_datasets = ['SHHA', 'SHHB', 'UCF_QNRF', 'NWPU', 'JHU']
    if args.dataset_file not in valid_datasets:
        errors.append(
            f"Unknown dataset '{args.dataset_file}'. "
            f"Valid options: {valid_datasets}"
        )

    # LR scheduler check
    valid_schedulers = ['step', 'cosine', 'warmup_cosine']
    if args.lr_scheduler not in valid_schedulers:
        errors.append(
            f"Unknown lr_scheduler '{args.lr_scheduler}'. "
            f"Valid options: {valid_schedulers}"
        )

    # Loss weight checks
    if args.density_weight < 0:
        errors.append(f"density_weight must be >= 0, got {args.density_weight}")

    if args.point_loss_coef < 0:
        errors.append(f"point_loss_coef must be >= 0, got {args.point_loss_coef}")

    if args.eos_coef <= 0:
        errors.append(f"eos_coef must be > 0, got {args.eos_coef}")

    # Density head consistency check
    if args.use_density and args.density_weight == 0:
        print("[WARN] --use_density is set but --density_weight=0. "
              "The density head will be trained with zero loss weight — "
              "this means no gradient from density supervision. "
              "Set --density_weight > 0 for proper supervision.")

    # AMP + deterministic warning
    if args.amp and args.deterministic:
        print("[WARN] AMP and --deterministic may conflict on some hardware. "
              "Training will proceed but full determinism is not guaranteed with AMP.")

    if args.grad_accum_steps < 1:
        errors.append(f"grad_accum_steps must be >= 1, got {args.grad_accum_steps}")

    if errors:
        raise ValueError("Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors))


# ---------------------------------------------------------------------------
# Learning rate scheduler
# ---------------------------------------------------------------------------

def build_lr_scheduler(optimizer, args):
    """Build learning rate scheduler based on args."""
    if args.lr_scheduler == 'step':
        return torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)
    elif args.lr_scheduler == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-7
        )
    elif args.lr_scheduler == 'warmup_cosine':
        def warmup_cosine_lambda(epoch):
            if epoch < args.warmup_epochs:
                return float(epoch + 1) / float(args.warmup_epochs)
            else:
                import math
                progress = float(epoch - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
                return 0.5 * (1.0 + math.cos(math.pi * progress))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=warmup_cosine_lambda)
    else:
        return torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)


# ---------------------------------------------------------------------------
# Checkpoint helpers (Task 5)
# ---------------------------------------------------------------------------

def build_arch_metadata(args):
    """Build architecture metadata dict to save inside checkpoints."""
    return {
        'backbone': args.backbone,
        'fpn_type': getattr(args, 'fpn_type', 'fpn'),
        'use_density': getattr(args, 'use_density', False),
        'use_multi_scale': getattr(args, 'use_multi_scale', False),
        'row': args.row,
        'line': args.line,
        'num_classes': 1,
    }


def save_checkpoint(path, model, optimizer, lr_scheduler, epoch, args, scaler=None):
    """Save a full training checkpoint including architecture metadata."""
    save_dict = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'lr_scheduler': lr_scheduler.state_dict(),
        'epoch': epoch,
        'args': vars(args),
        'arch': build_arch_metadata(args),
    }
    if scaler is not None:
        save_dict['scaler'] = scaler.state_dict()
    torch.save(save_dict, path)


# ---------------------------------------------------------------------------
# Seed / Reproducibility (Task 7)
# ---------------------------------------------------------------------------

def set_seed(seed, deterministic=False):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        # Fully deterministic algorithms (may be slower)
        torch.use_deterministic_algorithms(True)
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        print("[SEED] Deterministic mode ENABLED (slower but reproducible)")
    print(f"[SEED] Random seed set to {seed}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = '{}'.format(args.gpu_id)

    # Validate configuration before doing anything (Task 9)
    validate_args(args)

    # ====== GPU Optimizations ======
    torch.backends.cudnn.benchmark = not args.deterministic  # disable for determinism
    torch.backends.cuda.matmul.allow_tf32 = True  # TF32 for Ampere GPUs
    torch.backends.cudnn.allow_tf32 = True

    # Set seeds for reproducibility (Task 7)
    set_seed(args.seed, deterministic=args.deterministic)

    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoints_dir, exist_ok=True)
    os.makedirs(args.tensorboard_dir, exist_ok=True)

    # create the logging file
    run_log_name = os.path.join(args.output_dir, 'run_log.txt')
    with open(run_log_name, "w") as log_file:
        log_file.write('Eval Log %s\n' % time.strftime("%c"))

    if args.frozen_weights is not None:
        assert args.masks, "Frozen training is meant for segmentation only"

    # backup the arguments
    print(args)
    with open(run_log_name, "a") as log_file:
        log_file.write("{}\n".format(args))

    device = torch.device('cuda')

    # get the P2PNet model
    model, criterion = build_model(args, training=True)
    # move to GPU
    model.to(device)
    criterion.to(device)

    model_without_ddp = model

    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('number of params:', n_parameters)
    print(f'backbone: {args.backbone}, fpn: {args.fpn_type}, '
          f'multi_scale: {args.use_multi_scale}, amp: {args.amp}')
    print(f'loss: focal={args.use_focal_loss}, smooth_l1={args.use_smooth_l1}, '
          f'density={args.use_density} (weight={args.density_weight})')

    # use different optimization params for different parts of the model
    param_dicts = [
        {"params": [p for n, p in model_without_ddp.named_parameters() if "backbone" not in n and p.requires_grad]},
        {
            "params": [p for n, p in model_without_ddp.named_parameters() if "backbone" in n and p.requires_grad],
            "lr": args.lr_backbone,
        },
    ]
    # Adam is used by default
    optimizer = torch.optim.Adam(param_dicts, lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = build_lr_scheduler(optimizer, args)

    # ====== AMP GradScaler ======
    scaler = torch.cuda.amp.GradScaler() if args.amp else None
    if args.amp:
        print("[AMP] Mixed precision training ENABLED")

    # create the dataset
    loading_data = build_dataset(args=args)
    # create the training and validation set
    train_set, val_set = loading_data(args.data_root)
    # create the sampler used during training
    sampler_train = torch.utils.data.RandomSampler(train_set)
    sampler_val = torch.utils.data.SequentialSampler(val_set)

    batch_sampler_train = torch.utils.data.BatchSampler(
        sampler_train, args.batch_size, drop_last=True)

    # the dataloader for training — with pin_memory for faster GPU transfer
    data_loader_train = DataLoader(train_set, batch_sampler=batch_sampler_train,
                                   collate_fn=utils.collate_fn_crowd,
                                   num_workers=args.num_workers,
                                   pin_memory=args.pin_memory,
                                   persistent_workers=True if args.num_workers > 0 else False)

    data_loader_val = DataLoader(val_set, 1, sampler=sampler_val,
                                    drop_last=False, collate_fn=utils.collate_fn_crowd,
                                    num_workers=args.num_workers,
                                    pin_memory=args.pin_memory)

    if args.frozen_weights is not None:
        checkpoint = torch.load(args.frozen_weights, map_location='cpu')
        model_without_ddp.detr.load_state_dict(checkpoint['model'])

    # resume the weights and training state if exists
    if args.resume:
        print(f"[RESUME] Loading checkpoint from {args.resume}")
        checkpoint = torch.load(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'])
        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1
            # Resume AMP scaler state if available
            if scaler is not None and 'scaler' in checkpoint:
                scaler.load_state_dict(checkpoint['scaler'])
        print(f"[RESUME] Resuming from epoch {args.start_epoch}")

    print("Start training")
    start_time = time.time()
    # save the performance during the training
    mae = []
    mse = []
    # the logger writer
    writer = SummaryWriter(args.tensorboard_dir)

    step = 0
    # training starts here
    for epoch in range(args.start_epoch, args.epochs):
        t1 = time.time()
        stat = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch,
            args.clip_max_norm, scaler=scaler, grad_accum_steps=args.grad_accum_steps)

        t2 = time.time()
        epoch_time = t2 - t1

        # record the training states after every epoch (Task 8 — auto-log all stat keys)
        if writer is not None:
            with open(run_log_name, "a") as log_file:
                for k, v in stat.items():
                    log_file.write(f"{k}@{epoch}: {v}\n")
                log_file.write(f"epoch_time@{epoch}: {epoch_time:.2f}s\n")

            # Auto-log all loss/metric keys to TensorBoard
            for k, v in stat.items():
                writer.add_scalar(f'train/{k}', v, epoch)

            # Log epoch time and learning rate
            writer.add_scalar('train/epoch_time_s', epoch_time, epoch)
            writer.add_scalar('train/lr', optimizer.param_groups[0]['lr'], epoch)

            # Log AMP scaler scale factor if using AMP
            if scaler is not None:
                writer.add_scalar('train/amp_scale', scaler.get_scale(), epoch)

            # Log GPU memory usage
            if torch.cuda.is_available():
                vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                torch.cuda.reset_peak_memory_stats()
                writer.add_scalar('train/peak_vram_mb', vram_mb, epoch)
                with open(run_log_name, "a") as log_file:
                    log_file.write(f"peak_vram_mb@{epoch}: {vram_mb:.1f}\n")

        print('[ep %d][lr %.7f][%.2fs]' %
              (epoch, optimizer.param_groups[0]['lr'], epoch_time))
        with open(run_log_name, "a") as log_file:
            log_file.write('[ep %d][lr %.7f][%.2fs]\n' % (epoch, optimizer.param_groups[0]['lr'], epoch_time))

        # change lr according to the scheduler
        lr_scheduler.step()

        # Save latest weights every epoch (with full state for resuming)
        checkpoint_latest_path = os.path.join(args.checkpoints_dir, 'latest.pth')
        save_checkpoint(checkpoint_latest_path, model_without_ddp, optimizer,
                        lr_scheduler, epoch, args, scaler=scaler)

        # Periodic checkpoint save
        if args.save_every > 0 and epoch % args.save_every == 0 and epoch != 0:
            periodic_path = os.path.join(args.checkpoints_dir, f'epoch_{epoch}.pth')
            save_checkpoint(periodic_path, model_without_ddp, optimizer,
                            lr_scheduler, epoch, args, scaler=scaler)

        # run evaluation
        if epoch % args.eval_freq == 0 and epoch != 0:
            t1 = time.time()
            result = evaluate_crowd_no_overlap(model, data_loader_val, device)
            t2 = time.time()

            mae.append(result[0])
            mse.append(result[1])
            # print the evaluation results
            print('=======================================test=======================================')
            print("mae:", result[0], "mse:", result[1], "time:", t2 - t1, "best mae:", np.min(mae))
            with open(run_log_name, "a") as log_file:
                log_file.write("mae:{}, mse:{}, time:{}, best mae:{}\n".format(
                    result[0], result[1], t2 - t1, np.min(mae)))
            print('=======================================test=======================================')
            # record the evaluation results
            if writer is not None:
                with open(run_log_name, "a") as log_file:
                    log_file.write("metric/mae@{}: {}\n".format(step, result[0]))
                    log_file.write("metric/mse@{}: {}\n".format(step, result[1]))
                writer.add_scalar('metric/mae', result[0], step)
                writer.add_scalar('metric/mse', result[1], step)
                step += 1

            # save the best model since beginning
            if abs(np.min(mae) - result[0]) < 0.01:
                checkpoint_best_path = os.path.join(args.checkpoints_dir, 'best_mae.pth')
                save_checkpoint(checkpoint_best_path, model_without_ddp, optimizer,
                                lr_scheduler, epoch, args, scaler=scaler)

    # total time for training
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('P2PNet training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)