# P2PNet Enhanced — Upgrade & Migration Guide

This document covers all new features, CLI arguments, migration notes, and example commands added in the refactoring.

---

## New CLI Arguments

### Loss Configuration

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--use_focal_loss` | flag | False | Use Focal Cross-Entropy instead of standard CE for classification. Better for very dense crowds where background anchors dominate. |
| `--use_smooth_l1` | flag | False | Use SmoothL1 instead of MSE for point regression. More robust to annotation noise and outliers. |
| `--density_weight` | float | 1.0 | Weight for density supervision loss (only used when `--use_density` is also set). |

### Reproducibility

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--seed` | int | 42 | Random seed for `random`, `numpy`, `torch`, and CUDA. |
| `--deterministic` | flag | False | Enable fully deterministic training via `torch.use_deterministic_algorithms(True)`. Slower but reproducible. Disables `cudnn.benchmark`. |

### Matching

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--match_distance_threshold` | float | 0.0 | Pre-filter distant prediction-target pairs before Hungarian assignment. 0 = disabled (original behavior). Useful for very dense scenes (>1000 points). |

### Inference (`run_test.py`)

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--fpn_type` | str | `fpn` | Must match training config. |
| `--use_multi_scale` | flag | False | Must match training config. |
| `--use_density` | flag | False | Must match training config. |
| `--threshold` | float | 0.5 | Confidence threshold for counting. |

---

## Example Commands

### Standard training (unchanged)
```bash
python train.py \
    --data_root ./data \
    --backbone vgg16_bn \
    --dataset_file SHHA
```

### Training with focal loss + smooth L1
```bash
python train.py \
    --data_root ./data \
    --backbone convnext_tiny \
    --fpn_type bifpn \
    --use_focal_loss \
    --use_smooth_l1 \
    --amp
```

### Training with density supervision
```bash
python train.py \
    --data_root ./data \
    --backbone convnext_tiny \
    --use_density \
    --density_weight 0.5 \
    --amp
```

### Full-featured training
```bash
python train.py \
    --data_root ./data \
    --backbone convnext_tiny \
    --fpn_type bifpn \
    --use_multi_scale \
    --use_density \
    --density_weight 0.5 \
    --use_focal_loss \
    --use_smooth_l1 \
    --amp \
    --grad_accum_steps 4 \
    --lr_scheduler warmup_cosine \
    --seed 42 \
    --dataset_file SHHA
```

### Reproducible deterministic training
```bash
python train.py \
    --data_root ./data \
    --backbone vgg16_bn \
    --seed 1234 \
    --deterministic
```

### Inference on BiFPN checkpoint
```bash
python run_test.py \
    --weight_path ./ckpt/best_mae.pth \
    --backbone convnext_tiny \
    --fpn_type bifpn \
    --output_dir ./out
```

### Inference with density head checkpoint
```bash
python run_test.py \
    --weight_path ./ckpt/best_mae.pth \
    --use_density \
    --output_dir ./out
```

---

## Architecture Diagram

```
Input Image [B, 3, H, W]
      │
      ▼
  Backbone ── vgg16_bn / convnext_tiny / resnet18 / resnet50
      │       mobilenetv3_large / efficientnet_b0
      │  [C3: H/4, C4: H/8, C5: H/16]
      ▼
  FPN / BiFPN ── Decoder (original) or BiFPN (bidirectional)
      │  [P3: H/4, P4: H/8, P5: H/16] all at 256 channels
      ▼
  ┌─────────────────────────────────────────────┐
  │  Regression Head  ── point coordinates      │
  │  Classification Head ── person/background   │
  │  Density Head (optional) ── density map     │
  └─────────────────────────────────────────────┘
      │
      ▼
  SetCriterion_Crowd
      ├── loss_labels: FocalCELoss | F.cross_entropy
      ├── loss_points: SmoothL1PointLoss | F.mse_loss
      └── loss_density: DensityLoss (if --use_density)
```

---

## Checkpoint Compatibility

### Old checkpoints (before refactoring)
Old checkpoints are raw state dicts or dicts with only a `model` key. They load correctly:
```python
# All inference scripts handle both formats:
checkpoint = torch.load('old_checkpoint.pth')
if 'model' in checkpoint:
    model.load_state_dict(checkpoint['model'])
else:
    model.load_state_dict(checkpoint)  # old format
```

No validation is performed for old checkpoints since they have no `arch` metadata.

### New checkpoints
New checkpoints include an `arch` dict with architecture parameters. When loading:
- `run_test.py` will **raise a `RuntimeError`** if your CLI args don't match the checkpoint's architecture
- The error message shows exactly which parameters differ

Example error:
```
RuntimeError: Architecture mismatch between checkpoint and current model args:

  backbone:
    Expected (checkpoint): 'convnext_tiny'
    Found    (current):    'vgg16_bn'

Fix: update your --backbone, --fpn_type, ... args to match the checkpoint.
```

---

## Dataset Setup

Each dataset requires list files at `data_root`. The list file format is:
```
relative/path/to/image.jpg  relative/path/to/gt.txt
```
GT text files contain one point per line: `x y`

| Dataset | Expected list files in `data_root` |
|---------|-----------------------------------|
| SHHA | `shanghai_tech_part_a_train.list`, `shanghai_tech_part_a_test.list` |
| SHHB | `shanghai_tech_part_b_train.list`, `shanghai_tech_part_b_test.list` |
| UCF_QNRF | `ucf_qnrf_train.list`, `ucf_qnrf_test.list` |
| NWPU | `nwpu_train.list`, `nwpu_val.list` |
| JHU | `jhu_train.list`, `jhu_val.list` |

If a list file is missing, a clear `FileNotFoundError` is raised:
```
FileNotFoundError: Dataset list file not found: /data/ucf_qnrf_train.list
Please ensure the dataset is properly set up at: /data
```

---

## Supported Backbones

| Backbone | Params | Speed | Requires |
|----------|--------|-------|---------|
| `vgg16_bn` | 138M | ★★☆☆☆ | torchvision |
| `vgg16` | 138M | ★★☆☆☆ | torchvision |
| `convnext_tiny` | 28M | ★★★★☆ | timm |
| `resnet18` | 11M | ★★★★★ | torchvision |
| `resnet50` | 25M | ★★★☆☆ | torchvision |
| `mobilenetv3_large` | 5.4M | ★★★★★ | torchvision |
| `efficientnet_b0` | 5.3M | ★★★★☆ | timm |

---

## New Loss Options: When to Use Them

### `--use_focal_loss`
Use when:
- Training on very dense scenes where most anchors are background
- Loss is dominated by easy negatives (training plateaus early)
- MAE stops improving after ~500 epochs

### `--use_smooth_l1`
Use when:
- GT annotations have positional noise (manually labeled datasets)
- Training has occasional NaN/Inf loss spikes from extreme outliers

### `--use_density`
Use when:
- Training on very dense crowds (>500 people per image)
- Model has difficulty separating overlapping clusters
- Add `--density_weight 0.1` to 0.5 to start — too high can hurt point accuracy

### `--match_distance_threshold`
Use when:
- Training on extremely dense images (>1000 points) to speed up matching
- Start with values like 64 or 128 (pixels at original resolution)

---

## Known Limitations

1. **SHHB/UCF_QNRF/NWPU/JHU dataset builders** — The loaders are correctly parameterized, but you must prepare the list files yourself (they're not auto-downloaded). The GT format must be `x y` text files.

2. **Density supervision scaling** — `DensityLoss` generates density maps at the FPN P3 resolution (H/4 of input). GT points are assumed to be in the **original image coordinate space** and are used as-is for density map generation at feature resolution. For best results, normalize your point coordinates if using very large/small input images.

3. **Deterministic mode** — `torch.use_deterministic_algorithms(True)` may raise errors for some PyTorch ops (e.g., certain scatter operations) in older PyTorch versions. If you encounter this, upgrade to PyTorch ≥ 2.0.

4. **Checkpoint compatibility across backbones** — You cannot load a VGG16-BN checkpoint into a ConvNeXt model (different architecture). The checkpoint validation will catch this and raise a clear error.

5. **W&B logging** — Not yet implemented. Training uses TensorBoard only. Logs are written to `--tensorboard_dir` (default: `./runs`).
