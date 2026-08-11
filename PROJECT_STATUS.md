# P2PNet Crowd Analytics — Project Status Report

**Generated**: 2026-05-17  
**Based on**: Implementation Plan (`implementation_plan.md`) + Codebase Walkthrough

---

## Executive Summary

All 5 implementation phases have code files in place. However, several components are **structurally present but functionally disconnected** — meaning the files exist and import cleanly, but are never invoked by the training/inference pipeline. The core inference path (VGG16-BN → FPN → single-image/video) is fully operational. Training with the new modular losses, density head supervision, and multi-dataset support requires additional integration work.

| Phase | Files Complete | Functionally Integrated | Verdict |
|-------|:-:|:-:|---------|
| 1 — Backbone Modularization | ✅ 3/3 | ✅ Fully wired | **DONE** |
| 2 — BiFPN + Head Upgrade | ✅ 4/4 | ⚠️ Partial (losses disconnected) | **NEEDS WORK** |
| 3 — GPU Optimization | ✅ 5/5 | ✅ Fully wired | **DONE** |
| 4 — Analytics + Video | ✅ 5/5 | ✅ Fully wired | **DONE** |
| 5 — Dataset + Evaluation | ✅ 4/4 | ⚠️ Partial (dataset stubs) | **NEEDS WORK** |

---

## Phase 1: Backbone Modularization & Foundation ✅ COMPLETE

### What's Done
- `models/backbone_registry.py` — Decorator-based registry with `BackboneBase` ABC. 5 backbones registered:
  - `convnext_tiny` (via timm)
  - `resnet18` / `resnet50` (via torchvision)
  - `mobilenetv3_large` (via torchvision)
  - `efficientnet_b0` (via timm)
- `models/backbone.py` — `build_backbone(args)` dispatches VGG → original path, others → `RegistryBackboneAdapter` (pads 3-output to 4-element list for Decoder compatibility)
- `models/vgg_.py` — Hardcoded `/apdcephfs/...` paths **fixed** to `torch.hub.load_state_dict_from_url()` URLs
- `train.py` arg `--backbone` extended with all new options

### What Needs No Further Work
Everything in Phase 1 is fully integrated and functional. VGG16-BN backward compatibility is preserved.

---

## Phase 2: Multi-Scale Feature Extraction & Head Upgrade ⚠️ PARTIAL

### What's Done
- `models/bifpn.py` — Full BiFPN with `FastNormalizedFusion`, depthwise separable convolutions, configurable stacked layers
- `models/p2pnet.py` — Supports `fpn_type='bifpn'`, `use_multi_scale`, `use_density` head, dynamic channel detection
- `models/losses.py` — `FocalCELoss`, `SmoothL1PointLoss`, `DensityLoss`, `LossComposer` all implemented
- `models/__init__.py` — Exports `list_backbones`, `print_backbone_info`
- `DensityHead` class is implemented in `p2pnet.py` and produces `pred_density` output when `use_density=True`

### 🔴 Critical: `losses.py` is Entirely Disconnected

**The modular loss system is defined but NEVER USED.**

| Component | Status |
|-----------|--------|
| `FocalCELoss` | Defined in `losses.py`, **never imported** by `train.py`, `engine.py`, or `p2pnet.py` |
| `SmoothL1PointLoss` | Defined in `losses.py`, **never imported** |
| `DensityLoss` | Defined in `losses.py`, **never imported** |
| `LossComposer` | Defined in `losses.py`, **never imported** |

**What actually runs during training:** `SetCriterion_Crowd` (lines 312-406 of `p2pnet.py`) uses:
- `F.cross_entropy()` for classification (hardcoded in `loss_labels`)
- `F.mse_loss()` for point regression (hardcoded in `loss_points`)
- No density loss computation at all

**To fix:** Either:
1. Integrate `FocalCELoss` and `SmoothL1PointLoss` into `SetCriterion_Crowd` as switchable options (controlled by `--use_focal_loss` and `--use_smooth_l1` args), **OR**
2. Create a new `ModularCriterion` class that uses `LossComposer` and replace `SetCriterion_Crowd` in the training path

### 🔴 Critical: `DensityHead` Output is Ignored During Training

When `use_density=True`:
- `P2PNet.forward()` outputs `out['pred_density']` (line 308 of `p2pnet.py`) ✅
- `SetCriterion_Crowd.forward()` **does NOT read `pred_density`** — it only uses `pred_logits` and `pred_points` (line 392) ❌
- The `DensityLoss` class exists in `losses.py` but is never called ❌
- The `--use_density` flag in `train.py` constructs the density head, but the loss is never computed

**To fix:** Add density loss computation to `SetCriterion_Crowd.forward()` when density output is present, using `DensityLoss` from `losses.py`.

### 🟡 Missing `--use_focal_loss` CLI Arg

The implementation plan lists `--use_focal_loss` as a new CLI argument for `train.py` (line 217 of the plan). This arg **does not exist** in `train.py`. Adding it alone won't help until `FocalCELoss` is wired into the criterion.

### 🟡 Missing `--density_weight` CLI Arg

Similarly, `--density_weight` is listed in the plan but not implemented in `train.py`.

---

## Phase 3: Real-Time Optimization & GPU Acceleration ✅ COMPLETE

### What's Done
- `engine.py` — AMP via `scaler`, gradient accumulation via `grad_accum_steps`, `non_blocking=True` transfers, `set_to_none=True`, leftover gradient handling at epoch end
- `train.py` — New args: `--amp`, `--grad_accum_steps`, `--lr_scheduler` (step/cosine/warmup_cosine), `--save_every`, `--pin_memory`. `cudnn.benchmark` and TF32 enabled. Full checkpoint state with scaler.
- `models/matcher.py` — GPU-accelerated cost matrix with `.float()` cast for AMP safety
- `export_onnx.py` — Dynamic axes, FP16 support, ONNX + ORT numerical validation
- `benchmark.py` — FPS/latency/VRAM/FLOPs profiling with warmup, FP32 + FP16 comparison, JSON output

### 🟡 Minor: `matcher.py` — `distance_threshold` is Dead Code

`HungarianMatcher_Crowd.__init__` accepts `distance_threshold` (line 26) and stores it as `self.distance_threshold` (line 39), but `forward()` **never uses it**. The cost matrix is never pre-filtered. This is listed in the plan (line 235: "Pre-filter distant points using distance thresholding to reduce cost matrix size") but was not implemented.

**Impact:** Low. This is an optimization for extremely dense crowds (>1000 points). The current matcher works correctly, just slower than it could be for edge cases.

---

## Phase 4: Analytics, Visualization & Temporal Support ✅ COMPLETE

### What's Done
- `analytics/__init__.py` — Package exports
- `analytics/crowd_analytics.py` — `CrowdAnalytics`: density heatmap, congestion hotspots, polygon zone counting, temporal stats, movement trend
- `analytics/temporal.py` — `TemporalSmoother` (EMA), `CentroidTracker` (greedy matching), ByteTrack-format export
- `analytics/visualizer.py` — Points (confidence-colored), heatmap overlay, zone boundaries, congestion circles, dashboard panel, video recording
- `run_video.py` — Video/webcam/RTSP pipeline with full analytics, CSV export, temporal smoothing

### Verified Working
- `run_video.py` has been tested and produces:
  - `output_crowd_analytics.mp4` (86 MB)
  - `output_test_video.mp4` (216 MB)
  - `test_video_analytics.csv` / `crowd_analytics.csv` with frame-by-frame data
- Output frame JPGs exist: `output_frame_50.jpg`, `output_frame_150.jpg`, `output_frame_250.jpg`, `output_frame_350.jpg`

### What Needs No Further Work
This phase is fully operational end-to-end.

---

## Phase 5: Dataset, Evaluation & Deployment ⚠️ PARTIAL

### What's Done
- `crowd_datasets/__init__.py` — Builders for SHHA, SHHB, UCF_QNRF, NWPU, JHU
- `crowd_datasets/SHHA/augmentations.py` — `CrowdAugmentation` pipeline with color jitter, scale jitter, perspective transforms, `random_crop_enhanced`
- `evaluate.py` — MAE/RMSE, localization P/R/F1 at sigma=4,8,16px, per-image analysis, worst-case ID, markdown report generation
- `requirements.txt` — Added `timm>=0.9.0`, `onnx>=1.14.0`, `onnxruntime-gpu`, `fvcore`

### 🔴 Critical: Dataset Builders are Stubs

**All 5 dataset builders in `crowd_datasets/__init__.py` route to the exact same `SHHA/loading_data.py` loader**, which:
- Hardcodes `shanghai_tech_part_a_train.list` and `shanghai_tech_part_a_test.list` (lines 16-17 of `SHHA.py`)
- Uses the `SHHA` dataset class which expects SHTechA format specifically

**Attempting to use `--dataset_file SHHB` (or UCF_QNRF / NWPU / JHU) will fail** because the list files don't exist for those datasets.

**To fix:** Either:
1. Create separate dataset classes for each dataset, **OR**
2. Make `SHHA.py` parameterizable (accept list file names and data format as arguments), and update `loading_data.py` to pass the correct list file names per dataset

### 🟡 Minor: `requirements.txt` Missing `kornia`

The plan lists `kornia` (GPU augmentations, optional) but it's not in `requirements.txt`. The augmentations module doesn't use it currently, so this is non-blocking.

---

## Cross-Cutting Issues

### 🔴 `run_test.py` Lacks New Architecture Args

`run_test.py` does **not** accept:
- `--fpn_type`
- `--use_multi_scale`
- `--use_density`

It only accepts `--backbone`, `--row`, `--line`, `--weight_path`, `--output_dir`, `--gpu_id`.

**Impact:** If you train a model with `--fpn_type bifpn` or `--use_multi_scale`, you cannot use `run_test.py` to run inference with that checkpoint — the model architecture won't match.

**`run_demo.py` handles this correctly** — it uses `SimpleNamespace` with all the new args. `run_test.py` should be updated similarly.

### 🟡 Deprecated `Image.ANTIALIAS` in `run_test.py`

Line 71 of `run_test.py` uses `Image.ANTIALIAS`, which is deprecated in Pillow >= 10. Should use `Image.LANCZOS`.

**`run_demo.py` already uses `Image.LANCZOS` correctly** (line 75).

### 🟡 `features[0].shape[0]` Semantic Issue in P2PNet

In `P2PNet.forward()` (line 283 of `p2pnet.py`), `batch_size = features[0].shape[0]` works but is semantically misleading when using `RegistryBackboneAdapter`, where `features[0]` is a copy of `C3`. Should use `samples.shape[0]` directly.

### 🟡 Open Questions (Still Unanswered)

| Question | Current State | Decision Needed |
|----------|---------------|-----------------|
| **Q1: Default backbone** | `train.py` defaults to `vgg16_bn` | Should this be changed to `convnext_tiny` now? |
| **Q2: Checkpoint compatibility** | Different backbones produce incompatible checkpoints | Documented but not enforced — no validation at load time |
| **Q3: W&B Logging** | Only TensorBoard via `tensorboardX` | Add Weights & Biases integration? |

---

## Complete File Change Matrix

| # | Action | File | Phase | Code Exists | Functionally Wired | Notes |
|---|--------|------|:-----:|:-----------:|:-------------------:|-------|
| 1 | NEW | `models/backbone_registry.py` | 1 | ✅ | ✅ | 5 backbones registered |
| 2 | MODIFY | `models/backbone.py` | 1 | ✅ | ✅ | Registry dispatch working |
| 3 | MODIFY | `models/vgg_.py` | 1 | ✅ | ✅ | URL weights loading fixed |
| 4 | NEW | `models/bifpn.py` | 2 | ✅ | ✅ | Selectable via `--fpn_type bifpn` |
| 5 | MODIFY | `models/p2pnet.py` | 2 | ✅ | ⚠️ | BiFPN/multi-scale wired, density output unused in training |
| 6 | NEW | `models/losses.py` | 2 | ✅ | ❌ | **Never imported by training pipeline** |
| 7 | MODIFY | `models/matcher.py` | 3 | ✅ | ⚠️ | GPU accel works, `distance_threshold` dead code |
| 8 | MODIFY | `engine.py` | 3 | ✅ | ✅ | AMP + grad accum working |
| 9 | MODIFY | `train.py` | 3 | ✅ | ⚠️ | Missing `--use_focal_loss`, `--density_weight` args |
| 10 | NEW | `export_onnx.py` | 3 | ✅ | ✅ | Standalone tool |
| 11 | NEW | `benchmark.py` | 3 | ✅ | ✅ | Standalone tool |
| 12 | NEW | `analytics/__init__.py` | 4 | ✅ | ✅ | Package exports |
| 13 | NEW | `analytics/crowd_analytics.py` | 4 | ✅ | ✅ | Used by `run_video.py` |
| 14 | NEW | `analytics/temporal.py` | 4 | ✅ | ✅ | Used by `run_video.py` |
| 15 | NEW | `analytics/visualizer.py` | 4 | ✅ | ✅ | Used by `run_video.py` |
| 16 | NEW | `run_video.py` | 4 | ✅ | ✅ | Fully tested, produces output |
| 17 | MODIFY | `crowd_datasets/__init__.py` | 5 | ✅ | ⚠️ | All 5 builders → same stub loader |
| 18 | NEW | `crowd_datasets/SHHA/augmentations.py` | 5 | ✅ | ✅ | Wired into SHHA dataset class |
| 19 | NEW | `evaluate.py` | 5 | ✅ | ✅ | Standalone tool |
| 20 | MODIFY | `requirements.txt` | 5 | ✅ | ✅ | Missing `kornia` (optional) |
| 21 | MODIFY | `models/__init__.py` | 2 | ✅ | ✅ | Exports backbone info |
| 22 | MODIFY | `run_test.py` | 4 | ✅ | ⚠️ | Missing new architecture args |

**Legend:** ✅ = Complete & working | ⚠️ = Partial / has issues | ❌ = Not functional

---

## Priority Action Items

### P0 — Must Fix (breaks intended functionality)

1. **Wire `losses.py` into training pipeline**  
   - Integrate `FocalCELoss` into `SetCriterion_Crowd.loss_labels()` as a switchable option  
   - Integrate `SmoothL1PointLoss` into `SetCriterion_Crowd.loss_points()` as a switchable option  
   - Add `--use_focal_loss` and `--use_smooth_l1` args to `train.py`  
   - Estimated effort: ~50 lines of code

2. **Wire density loss into training pipeline**  
   - Add density loss computation to `SetCriterion_Crowd.forward()` when `pred_density` is present  
   - Add `--density_weight` arg to `train.py`  
   - Estimated effort: ~30 lines of code

3. **Fix dataset builder stubs**  
   - Make `SHHA.py` accept list file names as parameters  
   - Create proper `loading_data.py` functions for SHHB / UCF_QNRF / NWPU / JHU that pass the correct file names  
   - Estimated effort: ~80 lines of code

### P1 — Should Fix (causes user confusion or silent failures)

4. **Update `run_test.py` with new architecture args**  
   - Add `--fpn_type`, `--use_multi_scale`, `--use_density` args  
   - Use `SimpleNamespace` like `run_demo.py` does  
   - Fix `Image.ANTIALIAS` → `Image.LANCZOS`  
   - Estimated effort: ~15 lines of code

5. **Implement `distance_threshold` pre-filtering in `matcher.py`**  
   - Either implement the distance-based pre-filtering, or remove the dead parameter  
   - Estimated effort: ~20 lines of code

### P2 — Nice to Have

6. **Add checkpoint architecture validation** — When loading a checkpoint, verify that the saved `args` match the current model configuration  
7. **Add W&B logging option** alongside TensorBoard  
8. **Add `kornia` to requirements.txt** for GPU-accelerated augmentations  
9. **Fix `features[0].shape[0]`** semantic in `P2PNet.forward()` to use `samples.shape[0]`  
10. **Decide on default backbone** — Switch `train.py` default from `vgg16_bn` to `convnext_tiny`?

---

## Working End-to-End Paths

| Path | Status | Command Example |
|------|:------:|-----------------|
| Single-image inference (VGG16-BN) | ✅ Working | `python run_demo.py --img vis/demo1.jpg --weight_path weights/SHTechA.pth` |
| Video inference with analytics | ✅ Working | `python run_video.py --weight_path weights/SHTechA.pth --source video.mp4 --save_csv out.csv` |
| Training on SHTechA | ✅ Working | `python train.py --data_root ./data --backbone vgg16_bn --amp` |
| Training with BiFPN | ✅ Working | `python train.py --data_root ./data --backbone convnext_tiny --fpn_type bifpn` |
| Training with focal loss | ❌ Not wired | `--use_focal_loss` arg doesn't exist; `losses.py` not integrated |
| Training with density loss | ❌ Not wired | Head produces output, loss never computed |
| Training on SHHB/UCF_QNRF/NWPU/JHU | ❌ Stubs only | All route to SHHA loader with hardcoded list files |
| ONNX export | ✅ Working | `python export_onnx.py --weight_path weights/SHTechA.pth` |
| Benchmarking | ✅ Working | `python benchmark.py --weight_path weights/SHTechA.pth` |
| Full evaluation | ✅ Working | `python evaluate.py --weight_path weights/SHTechA.pth --data_root ./data` |

---

## File Inventory

**23 source files, ~4,438 lines of code**

| File | Lines | Size | Status |
|------|:-----:|:----:|:-:|
| `models/backbone_registry.py` | 263 | 9.6 KB | ✅ |
| `models/backbone.py` | 132 | 5.3 KB | ✅ |
| `models/vgg_.py` | 200 | 8.0 KB | ✅ |
| `models/bifpn.py` | 214 | 7.8 KB | ✅ |
| `models/p2pnet.py` | 434 | 17.1 KB | ⚠️ |
| `models/losses.py` | 245 | 8.9 KB | ❌ |
| `models/matcher.py` | 95 | 4.3 KB | ⚠️ |
| `models/__init__.py` | 7 | 231 B | ✅ |
| `engine.py` | 229 | 8.9 KB | ✅ |
| `train.py` | 312 | 14.7 KB | ⚠️ |
| `run_test.py` | 102 | 3.5 KB | ⚠️ |
| `run_demo.py` | 113 | 3.8 KB | ✅ |
| `run_video.py` | 287 | 10.5 KB | ✅ |
| `benchmark.py` | 222 | 7.8 KB | ✅ |
| `evaluate.py` | 383 | 12.5 KB | ✅ |
| `export_onnx.py` | 177 | 6.5 KB | ✅ |
| `analytics/__init__.py` | 6 | 183 B | ✅ |
| `analytics/crowd_analytics.py` | 312 | 12.2 KB | ✅ |
| `analytics/temporal.py` | 301 | 11.1 KB | ✅ |
| `analytics/visualizer.py` | 325 | 13.0 KB | ✅ |
| `crowd_datasets/__init__.py` | 26 | 989 B | ⚠️ |
| `crowd_datasets/SHHA/augmentations.py` | 197 | 6.9 KB | ✅ |
| `crowd_datasets/SHHA/SHHA.py` | 121 | 4.5 KB | ✅ |
| `crowd_datasets/SHHA/loading_data.py` | 28 | 940 B | ✅ |

**Weights**: `weights/SHTechA.pth` — 82.4 MB (VGG16-BN trained on ShanghaiTech Part A)
