# P2PNet Integration — Phases

This document divides all 13 tasks into execution phases, tracks status, and records design decisions.

---

## Phase 1: Loss System Integration ✅ COMPLETE
**Tasks: 1, 2**

### What was done
- `models/p2pnet.py` — Imported `FocalCELoss`, `SmoothL1PointLoss`, `DensityLoss` from `models/losses.py`
- `SetCriterion_Crowd.__init__()` — Added `use_focal_loss`, `use_smooth_l1`, `use_density`, `density_weight` params
- `SetCriterion_Crowd.loss_labels()` — Branches on `use_focal_loss`: uses `FocalCELoss` or `F.cross_entropy`
- `SetCriterion_Crowd.loss_points()` — Branches on `use_smooth_l1`: uses `SmoothL1PointLoss` or `F.mse_loss`
- `SetCriterion_Crowd.forward()` — Detects `pred_density` output, computes `DensityLoss`, adds `loss_density` to dict
- `build()` — Passes all new flags from args; updates `weight_dict` with `loss_density`
- `train.py` — Added `--use_focal_loss`, `--use_smooth_l1`, `--density_weight` CLI args

### Backward compatibility
- All 3 new features default to **off** (`False`/`1.0`)
- Default training path is byte-for-byte identical to original
- Old `loss_points` key renamed to match existing key `loss_point` — no breakage

### New CLI args
| Arg | Default | Description |
|-----|---------|-------------|
| `--use_focal_loss` | False | FocalCELoss vs cross_entropy for classification |
| `--use_smooth_l1` | False | SmoothL1PointLoss vs MSE for point regression |
| `--density_weight` | 1.0 | Weight for density loss (requires `--use_density`) |

---

## Phase 2: Dataset Refactor ✅ COMPLETE
**Task: 3**

### What was done
- `crowd_datasets/SHHA/SHHA.py` — Parameterized `train_list` and `eval_list` in `__init__()`. Default values match original hardcoded filenames.
- `crowd_datasets/SHHA/loading_data.py` — `loading_data()` now accepts `train_list`, `eval_list` kwargs
- `crowd_datasets/__init__.py` — Replaced 5 stub builders with a data-driven `_DATASET_LIST_FILES` dict. Each dataset has its own list filenames. `build_dataset()` returns a closure that calls `loading_data()` with the correct files.

### Design decision
All 5 datasets share the same `SHHA` class (same format: list file → image/GT pairs, GT as x y text files). The only difference between datasets is **which list files to use** and **where the data lives**. This approach:
- Avoids code duplication
- Is easy to extend (add new dataset = add entry to `_DATASET_LIST_FILES`)
- Raises a `FileNotFoundError` with a clear message if list files don't exist

### Dataset list file conventions
| Dataset | Train list | Eval list |
|---------|------------|-----------|
| SHHA | `shanghai_tech_part_a_train.list` | `shanghai_tech_part_a_test.list` |
| SHHB | `shanghai_tech_part_b_train.list` | `shanghai_tech_part_b_test.list` |
| UCF_QNRF | `ucf_qnrf_train.list` | `ucf_qnrf_test.list` |
| NWPU | `nwpu_train.list` | `nwpu_val.list` |
| JHU | `jhu_train.list` | `jhu_val.list` |

### Backward compatibility
- `--dataset_file SHHA` works identically to before
- Unknown datasets raise `ValueError` with a clear message

---

## Phase 3: Inference Script Fixes ✅ COMPLETE
**Task: 4**

### What was done
- `run_test.py` — Complete rewrite:
  - Added `--fpn_type`, `--use_multi_scale`, `--use_density`, `--threshold` args
  - Uses `SimpleNamespace` like `run_demo.py` — same pattern
  - Fixed `Image.ANTIALIAS` → `Image.LANCZOS` (Pillow ≥ 10 compatibility)
  - Handles both old (raw state_dict) and new (with `model` key) checkpoints
  - Added architecture compatibility check from checkpoint `arch` metadata
  - Added timing output
  - Adds count label overlay on output image

### Backward compatibility
- Default args (vgg16_bn, fpn, no multi-scale, no density) match original behavior

---

## Phase 4: Checkpoint Validation ✅ COMPLETE
**Task: 5**

### What was done
- `util/checkpoint.py` (NEW) — Centralized checkpoint utilities:
  - `build_arch_metadata(args)` — builds metadata dict
  - `save_checkpoint()` — saves model state + optimizer + arch metadata
  - `load_checkpoint()` — loads checkpoint, optionally validates arch
  - `validate_arch_compat()` — raises `RuntimeError` with clear diff if mismatched
- `train.py` — Uses `save_checkpoint()` for all saves (latest, periodic, best_mae)
- `run_test.py` — Calls `_check_arch_compat()` when loading new-format checkpoints

### Checkpoint format
```python
{
    'model': state_dict,
    'optimizer': optimizer_state,
    'lr_scheduler': scheduler_state,
    'epoch': int,
    'args': dict,               # full training args
    'arch': {                   # NEW: architecture metadata
        'backbone': str,
        'fpn_type': str,
        'use_density': bool,
        'use_multi_scale': bool,
        'row': int,
        'line': int,
        'num_classes': int,
    },
    'scaler': scaler_state,     # optional, only when AMP
}
```

### Backward compatibility
- Old checkpoints (no `arch` key) load without validation — no errors
- `load_checkpoint()` handles both formats transparently

---

## Phase 5: Matcher Cleanup ✅ COMPLETE
**Task: 6**

### What was done
- `models/matcher.py` — Implemented `distance_threshold` pre-filtering in `forward()`:
  - When `distance_threshold > 0`: compute raw L2 distance matrix; add `1e6` to costs where distance > threshold; Hungarian assignment then avoids masked pairs
  - When `distance_threshold == 0` (default): behavior is 100% identical to original

### Design decision
Chose **Option A (implement it)** over Option B (remove it) because:
- It's a useful optimization for extremely dense scenes (>1000 points)
- The implementation is clean and well-documented
- No dead code remains — the parameter is now actually used

### New CLI arg (in train.py)
| Arg | Default | Description |
|-----|---------|-------------|
| `--match_distance_threshold` | 0.0 | Pre-filter distant pairs in matcher (0 = disabled) |

---

## Phase 6: Reproducibility ✅ COMPLETE
**Task: 7**

### What was done
- `train.py` — Added `--seed` (default 42) and `--deterministic` (default False)
- `set_seed()` function: seeds `random`, `numpy`, `torch`, `cuda`
- When `--deterministic`: calls `torch.use_deterministic_algorithms(True)`, sets `CUBLAS_WORKSPACE_CONFIG`, disables `cudnn.benchmark`
- Seed is applied before model construction and dataset loading

### Tradeoffs
- `--deterministic` **disables** `cudnn.benchmark` (cannot auto-tune convolutions)
- Some PyTorch/CUDA ops don't have deterministic implementations — an error will be raised at runtime for those ops (PyTorch ≥ 1.11 handles this gracefully with a warning or error)
- AMP + deterministic may not be fully reproducible on all hardware

---

## Phase 7: Logging ✅ COMPLETE
**Task: 8**

### What was done
- `train.py` — `train_one_epoch` returns all stat keys; epoch loop auto-logs all to TensorBoard with prefix `train/`
- Added logging: `train/epoch_time_s`, `train/lr`, `train/amp_scale`, `train/peak_vram_mb`
- All new losses (`loss_density`, `loss_ce_focal`, `loss_point_smooth`) automatically appear in TensorBoard without code changes
- Log file records all metrics per epoch

---

## Phase 8: Config Validation ✅ COMPLETE
**Task: 9**

### What was done
- `train.py` — `validate_args(args)` runs before training:
  - Backbone must be in `list_backbones() + ['vgg16_bn', 'vgg16']`
  - Dataset must be one of `SHHA, SHHB, UCF_QNRF, NWPU, JHU`
  - Scheduler must be `step, cosine, warmup_cosine`
  - `density_weight >= 0` (warns if 0 with `--use_density`)
  - `point_loss_coef >= 0`
  - `eos_coef > 0`
  - `grad_accum_steps >= 1`
  - AMP + deterministic warning

---

## Phase 9: Code Cleanup ✅ COMPLETE
**Task: 10**

### What was done
- `models/backbone_registry.py` — Removed dangling orphaned docstring block (lines 260-263)
- `models/p2pnet.py` — Fixed `features[0].shape[0]` → `samples.shape[0]` (semantic correctness)
- `models/p2pnet.py` — Fixed typo in comment: "frmaework" → "framework"

---

## Phase 10: Documentation ✅ COMPLETE
**Task: 13**

### What was done
- `UPGRADE.md` (NEW) — Full migration and usage guide

---

## Compatibility Matrix

| Command | Works before? | Works after? |
|---------|:---:|:---:|
| `python train.py --backbone vgg16_bn` | ✅ | ✅ |
| `python train.py --backbone convnext_tiny --fpn_type bifpn` | ✅ | ✅ |
| `python train.py --use_focal_loss --use_smooth_l1` | ❌ | ✅ |
| `python train.py --use_density --density_weight 0.5` | ❌ | ✅ |
| `python train.py --dataset_file SHHB` | ❌ (silent redirect) | ✅ (correct list files) |
| `python run_demo.py` | ✅ | ✅ |
| `python run_test.py --fpn_type bifpn` | ❌ (no such arg) | ✅ |
| `python run_test.py` (old checkpoints) | ✅ | ✅ |
| `python run_video.py` | ✅ | ✅ |
| `python benchmark.py` | ✅ | ✅ |
| `python export_onnx.py` | ✅ | ✅ |
| `python evaluate.py` | ✅ | ✅ |
