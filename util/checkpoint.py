"""
Checkpoint utilities for P2PNet.

Provides:
  - save_checkpoint(): saves model state + architecture metadata
  - load_checkpoint(): loads and optionally validates architecture compatibility
  - validate_arch_compat(): raises RuntimeError if arch doesn't match

Architecture metadata fields saved in every checkpoint:
    arch = {
        'backbone': str,
        'fpn_type': str,
        'use_density': bool,
        'use_multi_scale': bool,
        'row': int,
        'line': int,
        'num_classes': int,
    }
"""

import torch


# Keys used for architecture compatibility checks
_ARCH_KEYS = ['backbone', 'fpn_type', 'use_density', 'use_multi_scale', 'row', 'line', 'num_classes']


def build_arch_metadata(args, num_classes=1):
    """Build architecture metadata dict from args namespace."""
    return {
        'backbone': args.backbone,
        'fpn_type': getattr(args, 'fpn_type', 'fpn'),
        'use_density': getattr(args, 'use_density', False),
        'use_multi_scale': getattr(args, 'use_multi_scale', False),
        'row': args.row,
        'line': args.line,
        'num_classes': num_classes,
    }


def save_checkpoint(path, model, optimizer=None, lr_scheduler=None,
                    epoch=None, args=None, scaler=None, num_classes=1):
    """
    Save a full training checkpoint including architecture metadata.

    Args:
        path: output file path (.pth)
        model: the P2PNet model (state_dict will be saved)
        optimizer: optional optimizer state
        lr_scheduler: optional scheduler state
        epoch: current epoch number
        args: argument namespace (used to build arch metadata)
        scaler: optional AMP GradScaler
        num_classes: number of foreground classes (default 1)
    """
    save_dict = {'model': model.state_dict()}

    if optimizer is not None:
        save_dict['optimizer'] = optimizer.state_dict()
    if lr_scheduler is not None:
        save_dict['lr_scheduler'] = lr_scheduler.state_dict()
    if epoch is not None:
        save_dict['epoch'] = epoch
    if args is not None:
        save_dict['args'] = vars(args) if not isinstance(args, dict) else args
        save_dict['arch'] = build_arch_metadata(args, num_classes=num_classes)
    if scaler is not None:
        save_dict['scaler'] = scaler.state_dict()

    torch.save(save_dict, path)


def load_checkpoint(path, model, map_location='cpu', strict=True,
                    model_args=None, validate_arch=True):
    """
    Load a P2PNet checkpoint.

    Supports:
      - Old format: raw state_dict (no 'model' key)
      - New format: dict with 'model' key + optional 'arch' metadata

    Args:
        path: checkpoint file path
        model: the P2PNet model instance
        map_location: torch device map location
        strict: passed to load_state_dict
        model_args: optional namespace — if provided and validate_arch=True,
                    architecture metadata will be validated against it
        validate_arch: whether to run arch compatibility check

    Returns:
        checkpoint dict (for caller to extract epoch, optimizer state, etc.)

    Raises:
        RuntimeError: if architecture metadata is incompatible with model_args
    """
    checkpoint = torch.load(path, map_location=map_location)

    if isinstance(checkpoint, dict) and 'model' in checkpoint:
        state_dict = checkpoint['model']
        # Optionally validate arch metadata
        if validate_arch and model_args is not None and 'arch' in checkpoint:
            validate_arch_compat(checkpoint['arch'], model_args)
    else:
        # Old-format checkpoint: the file IS the state_dict
        state_dict = checkpoint
        checkpoint = {'model': state_dict}  # normalize

    model.load_state_dict(state_dict, strict=strict)
    return checkpoint


def validate_arch_compat(saved_arch, model_args):
    """
    Validate that saved architecture metadata matches the current model configuration.

    Args:
        saved_arch: dict loaded from checkpoint['arch']
        model_args: argument namespace (or SimpleNamespace) with current config

    Raises:
        RuntimeError: lists every mismatched field with expected vs found values.
    """
    mismatches = []

    current = {
        'backbone':       getattr(model_args, 'backbone', 'vgg16_bn'),
        'fpn_type':       getattr(model_args, 'fpn_type', 'fpn'),
        'use_density':    getattr(model_args, 'use_density', False),
        'use_multi_scale':getattr(model_args, 'use_multi_scale', False),
        'row':            getattr(model_args, 'row', 2),
        'line':           getattr(model_args, 'line', 2),
        'num_classes':    getattr(model_args, 'num_classes', 1),
    }

    for key in _ARCH_KEYS:
        if key not in saved_arch:
            continue  # skip fields not present in older checkpoints
        if saved_arch[key] != current[key]:
            mismatches.append(
                f"  {key}:\n"
                f"    Expected (checkpoint): {saved_arch[key]!r}\n"
                f"    Found    (current):    {current[key]!r}"
            )

    if mismatches:
        raise RuntimeError(
            "Architecture mismatch between checkpoint and current model args:\n\n"
            + "\n".join(mismatches)
            + "\n\nFix: update your CLI arguments (--backbone, --fpn_type, --use_density, "
              "--use_multi_scale, --row, --line) to match the checkpoint's architecture."
        )
