# P2PNet — Extended for Real-Time Video Analytics

> **Based on:** [Rethinking Counting and Localization in Crowds: A Purely Point-Based Framework](https://arxiv.org/abs/2107.12746) (ICCV 2021 Oral)  
> **Original Authors:** Song et al., Tencent Youtu Lab  
> **This Fork:** Extends P2PNet with a modular backbone registry, upgraded training pipeline, ONNX acceleration, interactive polygon ROI, and a full real-time analytics engine.

---

## Table of Contents

- [What is P2PNet?](#what-is-p2pnet)
- [Codebase Structure](#codebase-structure)
- [Changes vs. Original P2PNet](#changes-vs-original-p2pnet)
  - [1. Backbone Registry System (NEW)](#1-backbone-registry-system-new)
  - [2. BiFPN Neck (NEW)](#2-bifpn-neck-new)
  - [3. Modular Loss System (NEW)](#3-modular-loss-system-new)
  - [4. Optional Density Head (NEW)](#4-optional-density-head-new)
  - [5. Multi-Scale Prediction (NEW)](#5-multi-scale-prediction-new)
  - [6. Upgraded Training Pipeline (MODIFIED)](#6-upgraded-training-pipeline-modified)
  - [7. Dynamic Anchor Points — ONNX Fix (MODIFIED)](#7-dynamic-anchor-points--onnx-fix-modified)
  - [8. Real-Time Video Inference Pipeline (NEW)](#8-real-time-video-inference-pipeline-new)
  - [9. ONNX Dual-Backend Engine (NEW)](#9-onnx-dual-backend-engine-new)
  - [10. Interactive Polygon ROI (NEW)](#10-interactive-polygon-roi-new)
  - [11. Real-Time Analytics Engine (NEW)](#11-real-time-analytics-engine-new)
- [Architecture Diagrams](#architecture-diagrams)
- [Performance Results](#performance-results)
  - [Benchmark on Standard Datasets](#benchmark-on-standard-datasets)
  - [Real-Time Inference Speed](#real-time-inference-speed)
- [Training Guide](#training-guide)
  - [Installation](#installation)
  - [Dataset Setup](#dataset-setup)
  - [Training Commands](#training-commands)
  - [Resume & Checkpointing](#resume--checkpointing)
- [Inference Guide](#inference-guide)
  - [Configuration (.env)](#configuration-env)
  - [ONNX Export](#onnx-export)
  - [Run on a Video File](#run-on-a-video-file)
  - [Polygon ROI Selection Controls](#polygon-roi-selection-controls)
  - [CLI Flag Reference](#cli-flag-reference)
- [License](#license)
- [Citation](#citation)

---

## What is P2PNet?

P2PNet is a purely point-based deep learning model for crowd counting and localization. Unlike density map methods (e.g., CSRNet, DM-Count), P2PNet directly regresses **point proposals** for each person alongside a confidence score via a Hungarian-matching loss.

The original model achieved state-of-the-art results on ShanghaiTech, UCF-QNRF, and NWPU-Crowd benchmarks.

---

## Codebase Structure

```
CrowdCounting-P2PNet/
│
├── models/
│   ├── p2pnet.py            # Core model (MODIFIED + EXTENDED)
│   ├── backbone_registry.py # NEW — modular backbone system
│   ├── bifpn.py             # NEW — BiFPN neck alternative
│   ├── losses.py            # NEW — modular loss functions
│   ├── backbone.py          # Original VGG backbone (unchanged)
│   ├── vgg_.py              # Original VGG definition (unchanged)
│   ├── matcher.py           # Original Hungarian matcher (unchanged)
│   └── __init__.py          # MODIFIED — updated build_model
│
├── analytics/               # NEW — complete analytics engine
│   ├── crowd_analytics.py   # Density map, zones, congestion
│   ├── visualizer.py        # Overlay renderer
│   └── temporal.py          # Temporal smoothing & tracking
│
├── run_video.py             # NEW — real-time video inference
├── export_onnx.py           # NEW — ONNX export utility
├── train.py                 # MODIFIED — upgraded training pipeline
├── engine.py                # MODIFIED — AMP + grad accum support
├── evaluate.py              # Unchanged
├── crowd_datasets/          # Unchanged
└── util/                    # Unchanged
```

---

## Changes vs. Original P2PNet

### 1. Backbone Registry System (NEW)
**File:** `models/backbone_registry.py`

The original P2PNet is hard-coded to use VGG16-BN. This fork introduces a **decorator-based registry** that makes backbone swapping trivial.

```python
# Register any new backbone with one decorator:
@register_backbone('my_backbone')
def _build_my_backbone(pretrained=True, **kwargs):
    return MyBackboneClass(pretrained=pretrained)
```

**Available backbones:**

| Backbone | Params | C3/C4/C5 Channels | Speed |
|---|---|---|---|
| `vgg16_bn` (original) | 138M | 256/512/512 | ★★☆☆☆ |
| `vgg16` | 138M | 256/512/512 | ★★☆☆☆ |
| `convnext_tiny` | 28M | 192/384/768 | ★★★★☆ |
| `resnet18` | 11M | 64/128/256 | ★★★★★ |
| `resnet50` | 25M | 256/512/1024 | ★★★☆☆ |
| `mobilenetv3_large` | 5.4M | 24/40/112 | ★★★★★ |
| `efficientnet_b0` | 5.3M | 24/40/112 | ★★★★☆ |

Every backbone must expose `out_channels = (C3_ch, C4_ch, C5_ch)` and output features at H/4, H/8, H/16, making the FPN agnostic to the backbone.

**Training:**
```bash
python train.py --backbone convnext_tiny --fpn_type bifpn ...
python train.py --backbone resnet18 ...
python train.py --backbone mobilenetv3_large ...
```

---

### 2. BiFPN Neck (NEW)
**File:** `models/bifpn.py`

The original uses a simple top-down FPN decoder. This fork adds a **Bidirectional Feature Pyramid Network (BiFPN)** from EfficientDet (CVPR 2020).

```mermaid
flowchart TB
    subgraph Original FPN
    direction TB
    P5o["P5 (H/16)"] --> P4o["P4 (H/8)"] --> P3o["P3 (H/4)"]
    end
    subgraph BiFPN
    direction TB
    P5b["P5 (H/16)"] --> P4td["P4_td"] --> P3b["P3 (H/4)"]
    P3b --> P4out["P4_out (H/8)"] --> P5out["P5_out (H/16)"]
    P4td --> P4out
    end
```

Key improvements over the original FPN:
- **Fast Normalized Fusion**: learned per-input weights (`w_i / Σw_j`) instead of equal summation
- **Depthwise Separable Convolutions**: much cheaper than standard 3×3 conv
- **Swish (SiLU) activation**: smoother gradient flow than ReLU
- **Bidirectional top-down and bottom-up pass** in one layer, stacked N times

**Training:**
```bash
python train.py --fpn_type bifpn ...
```

---

### 3. Modular Loss System (NEW)
**File:** `models/losses.py`

The original has a single, fixed `cross_entropy` + `MSE` loss pair. This fork adds three configurable loss classes:

#### `FocalCELoss`
Focal cross-entropy from RetinaNet. Addresses the extreme class imbalance between crowd point proposals (positive) and background proposals (negative).
```
Loss = -α × (1 - p_t)^γ × log(p_t)
```
- `α=0.25`, `γ=2.0` (defaults) — standard settings from RetinaNet
- Down-weights easy background negatives so the model focuses on hard crowd detections

#### `SmoothL1PointLoss`
Replaces MSE point regression with Huber-like SmoothL1. More robust to outliers caused by noisy crowd annotations.

#### `DensityLoss` (Auxiliary)
When `--use_density` is enabled, a Gaussian KDE density map is generated from GT point annotations and used to supervise the `DensityHead`. This provides **spatial regularization**, helping the model learn where clusters of people are before precisely localizing them.

**Training:**
```bash
# Focal + SmoothL1 + Density supervision
python train.py \
    --use_focal_loss \
    --use_smooth_l1 \
    --use_density \
    --density_weight 0.5 ...
```

---

### 4. Optional Density Head (NEW)
**File:** `models/p2pnet.py` → `DensityHead` class

A lightweight auxiliary head attached to the highest-resolution FPN level (P3, H/4).

```
P3 features → Conv(256→128) → BN → ReLU
           → Conv(128→64)  → BN → ReLU
           → Conv(64→1)    → ReLU (non-negative output)
```

This is enabled with `--use_density` at training time. It provides spatial supervision that is not present in the original model. The head is a training-time regularizer and is detached (not used) during inference.

---

### 5. Multi-Scale Prediction (NEW)
**File:** `models/p2pnet.py` → `P2PNet.forward()`

The original model only predicts from the **P4 level** (8× downsampled). With `--use_multi_scale`, predictions are made from all three FPN levels (P3, P4, P5) and concatenated.

```mermaid
flowchart LR
    subgraph Original
        P4o["P4 only"] --> Head["Reg + Cls Head"] --> Out["N predictions"]
    end
    subgraph Multi-Scale
        P3m["P3 (H/4)"] --> H1["Head"] --> Cat
        P4m["P4 (H/8)"] --> H2["Head"] --> Cat
        P5m["P5 (H/16)"] --> H3["Head"] --> Cat["Concat → N×3 predictions"]
    end
```

Useful for scenes with very mixed crowd densities (some very close, some far away).

**Training:**
```bash
python train.py --use_multi_scale ...
```

---

### 6. Upgraded Training Pipeline (MODIFIED)
**File:** `train.py`, `engine.py`

#### AMP (Automatic Mixed Precision)
```bash
python train.py --amp ...
```
Uses `torch.cuda.amp.GradScaler` + `autocast`. Halves GPU memory, enabling larger batch sizes.

#### Gradient Accumulation
```bash
python train.py --grad_accum_steps 4 ...
```
Accumulates gradients over N steps before updating weights. Simulates an effective batch size of `batch_size × grad_accum_steps` without needing multiple GPUs.

#### LR Schedulers
Three options instead of the original fixed StepLR:
```bash
--lr_scheduler step          # original StepLR (default)
--lr_scheduler cosine        # CosineAnnealingLR
--lr_scheduler warmup_cosine # Linear warmup → cosine decay
```

#### Reproducibility
```bash
python train.py --seed 42 --deterministic ...
```
Sets `torch.manual_seed`, `numpy.random.seed`, and `torch.use_deterministic_algorithms(True)` for fully reproducible runs.

#### Config Validation
`validate_args()` runs before training starts and gives clear, specific error messages for invalid configurations (e.g., unknown backbone, negative loss weights, conflicting flags).

#### Architecture Metadata in Checkpoints
Checkpoints now save the full architecture configuration alongside the weights:
```python
{
    'model': ...,          # state_dict
    'optimizer': ...,
    'lr_scheduler': ...,
    'epoch': ...,
    'arch': {              # NEW — architecture metadata
        'backbone': 'convnext_tiny',
        'fpn_type': 'bifpn',
        'use_density': True,
        'use_multi_scale': False,
        ...
    }
}
```

---

### 7. Dynamic Anchor Points — ONNX Fix (MODIFIED)
**File:** `models/p2pnet.py` → `AnchorPoints` class

This is the most critical bug fix. The original `AnchorPoints.forward()` used **NumPy** inside the PyTorch forward pass:

```python
# ORIGINAL (broken for ONNX):
image_shape = np.array(image.shape[2:])   # <-- numpy
all_anchor_points = np.zeros((0, 2))       # <-- numpy constant
...
return torch.from_numpy(all_anchor_points) # baked as ONNX constant!
```

When exported, the ONNX tracer sees `np.array(image.shape[2:])` as a **fixed Python value** (not a tensor), baking the anchor grid into the graph at export-time resolution. Any other input size fails with a shape mismatch.

**Fix:** Rewrote entirely using `torch.arange` and `torch.meshgrid`:

```python
# THIS FORK (dynamic — works for any input size):
img_h, img_w = image.size(2), image.size(3)  # <-- dynamic tensor ops
...
torch.arange(..., device=device)              # <-- traced as graph nodes
torch.cat(all_anchor_points, dim=0)           # <-- fully dynamic output
```

---

### 8. Real-Time Video Inference Pipeline (NEW)
**File:** `run_video.py`

A complete, production-grade inference script that did not exist in the original repo.

```mermaid
flowchart TD
    ENV["📄 .env Config\nP2PNET_START_SECOND\nP2PNET_SELECT_ROI"] --> INIT

    subgraph INIT["Initialization"]
        A["Load Model (.pth OR .onnx)"] --> B["Open Video / Webcam / RTSP"]
        B --> C["Seek to Start Second"]
        C --> D["Draw Polygon ROI"]
    end

    INIT --> LOOP

    subgraph LOOP["Per-Frame Loop"]
        F1["Read Frame"] --> F2["Crop to ROI bbox"]
        F2 --> F3["Resize to 128× multiple"]
        F3 --> F4{"Backend?"}
        F4 -- ".pth" --> F5A["PyTorch ± AMP"]
        F4 -- ".onnx" --> F5B["ONNX Runtime GPU FP16"]
        F5A --> F6["Softmax → filter by threshold"]
        F5B --> F6
        F6 --> F7["Scale points back + ROI offset"]
        F7 --> F8["cv2.pointPolygonTest filter"]
        F8 --> F9["CrowdAnalytics.analyze"]
        F9 --> F10["TemporalSmoother EWMA"]
        F10 --> F11["CrowdVisualizer.render"]
        F11 --> F12["Dim outside polygon\nDraw polygon border"]
        F12 --> F13["Display / Save / CSV"]
        F13 --> F1
    end
```

---

### 9. ONNX Dual-Backend Engine (NEW)
**File:** `run_video.py`, `export_onnx.py`

The script automatically selects the engine based on file extension:

| Weight Path | Backend | Device |
|---|---|---|
| `weights/SHTechA.pth` | PyTorch | GPU (CUDA) or CPU |
| `weights/SHTechA.onnx` | ONNX Runtime GPU | CUDA Execution Provider |

```bash
# Export to FP16 ONNX (34 MB)
python export_onnx.py --weight_path weights/SHTechA.pth --output weights/SHTechA.onnx --fp16
```

ONNX post-processing uses a NumPy softmax implementation (no PyTorch dependency):
```python
exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
scores = (exp_logits / np.sum(exp_logits, axis=-1, keepdims=True))[:, 1]
```

---

### 10. Interactive Polygon ROI (NEW)
**File:** `run_video.py` → `select_polygon_roi()`

Set `P2PNET_SELECT_ROI=true` in `.env`. A custom `cv2` mouse-callback tool opens on the first frame:

| Control | Action |
|---|---|
| Left Click | Add corner point |
| Right Click | Undo last point |
| SPACE / ENTER | Confirm (min 3 points) |
| C / ESC | Cancel → full frame |

The script then:
1. Computes the tightest **bounding rectangle** around the polygon
2. Crops the frame to that rectangle before GPU inference (major speedup)
3. Scales predicted points back to full-frame coordinates
4. Uses `cv2.pointPolygonTest` to filter points outside the exact polygon
5. Visually dims the area outside the polygon by 50% in the output

---

### 11. Real-Time Analytics Engine (NEW)
**Directory:** `analytics/`

Three modules that run after each inference call:

| Module | What it does |
|---|---|
| `CrowdAnalytics` | Per-frame Gaussian KDE density map, congestion hotspot detection via connected components, zone-wise polygon counting, temporal rolling statistics, movement trend estimation |
| `CrowdVisualizer` | Renders confidence-colored crowd points, heatmap overlay (COLORMAP_JET), zone polygon overlays with count labels, analytics dashboard (count/congestion/FPS/trend) |
| `TemporalSmoother` | Exponential Weighted Moving Average (EWMA) on count and point positions to reduce jitter between frames |

---

## Architecture Diagrams

### End-to-End Model Architecture

```mermaid
flowchart TD
    IMG["Input Frame\n[B, 3, H, W]"]
    IMG --> BB["Backbone\nvgg16_bn / convnext_tiny\nresnet18 / mobilenetv3 / ..."]
    BB --> C3["C3 H/4"]
    BB --> C4["C4 H/8"]
    BB --> C5["C5 H/16"]

    C3 & C4 & C5 --> FPN{"FPN Type"}
    FPN -- fpn --> DEC["Decoder\nTop-down FPN"]
    FPN -- bifpn --> BIFPN["BiFPN\nBidirectional + weighted fusion"]

    DEC & BIFPN --> P3["P3"]
    DEC & BIFPN --> P4["P4"]
    DEC & BIFPN --> P5["P5"]

    P4 --> REG["Regression Head\n→ offsets [N, 2]"]
    P4 --> CLS["Classification Head\n→ logits [N, 2]"]
    P3 -. "if --use_density" .-> DH["Density Head\n[B, 1, H/4, W/4]"]
    P3 & P4 & P5 -. "if --use_multi_scale" .-> MS["Multi-Scale Concat"]

    AP["Anchor Points\nDynamic PyTorch grid"] --> ADD["+ offsets"]
    REG --> ADD
    ADD --> COORD["pred_points [B, N, 2]"]
    CLS --> LOGITS["pred_logits [B, N, 2]"]
```

### Training Loss Composition

```mermaid
flowchart LR
    subgraph Classification
        CLS["pred_logits"] --> FOCAL["FocalCELoss\nOR CrossEntropy"]
    end
    subgraph Regression
        PT["pred_points"] --> SL1["SmoothL1PointLoss\nOR MSE"]
    end
    subgraph Density ["Optional Density"]
        DH["pred_density"] --> DL["DensityLoss\nGaussian KDE MSE"]
    end

    FOCAL --> W1["×weight_ce=1"]
    SL1 --> W2["×point_loss_coef=0.0002"]
    DL --> W3["×density_weight"]
    W1 & W2 & W3 --> TOTAL["Total Loss"]
```

---

## Performance Results

### Benchmark on Standard Datasets

Results from the **original P2PNet paper** (model trained with default VGG16-BN + original FPN):

| Method | Venue | SHTech A MAE/MSE | SHTech B MAE/MSE | UCF_CC_50 MAE/MSE | UCF_QNRF MAE/MSE |
|:---:|:---:|:---:|:---:|:---:|:---:|
| CAN | CVPR'19 | 62.3/100.0 | 7.8/12.2 | 212.2/**243.7** | 107.0/183.0 |
| Bayesian+ | ICCV'19 | 62.8/101.8 | 7.7/12.7 | 229.3/308.2 | 88.7/154.8 |
| DM-Count | NeurIPS'20 | 59.7/95.7 | 7.4/11.8 | 211.0/291.5 | 85.6/**148.3** |
| **P2PNet (original)** | ICCV'21 | **52.74/85.06** | **6.25/9.9** | **172.72**/256.18 | _85.32_/154.5 |

NWPU-Crowd F1 localization performance:

| Method | F1-Measure | Precision | Recall |
|:---:|:---:|:---:|:---:|
| TinyFaces | 0.567 | 0.529 | 0.611 |
| TopoCount | 0.692 | 0.683 | **0.701** |
| **P2PNet (original)** | **0.712** | _0.729_ | _0.695_ |

> **Note:** Benchmark numbers above are from the original paper. Results using the new backbones (ConvNeXt, ResNet18, etc.) or BiFPN are not yet benchmarked — contributions welcome!

### Real-Time Inference Speed

Tested on NVIDIA GPU, 1920×1080 source with polygon ROI:

| Mode | Processing Size | Approx. FPS |
|:---:|:---:|:---:|
| PyTorch `.pth` FP32 | 1280×768 | ~5 FPS |
| PyTorch `.pth` + `--amp` FP16 | 1280×768 | ~7 FPS |
| **ONNX RT GPU `.onnx` FP16** | 1280×768 | **~10–15 FPS** |
| ONNX RT GPU + small polygon ROI | 512×384 | **~25+ FPS** |

---

## Training Guide

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
pip install -r requirements.txt
pip install python-dotenv onnx onnxruntime-gpu
# For ConvNeXt or EfficientNet backbones:
pip install timm
```

### Dataset Setup

```
DATA_ROOT/
  train/
    scene01/img01.jpg  img01.txt
    ...
  test/
    ...
  train.list
  test.list
```

Annotation `.txt` files contain one `x y` point per line.

### Training Commands

**Original configuration (backward compatible):**
```bash
python train.py \
    --data_root ./data \
    --dataset_file SHHA \
    --backbone vgg16_bn \
    --epochs 3500 \
    --lr_drop 3500 \
    --lr 0.0001 \
    --lr_backbone 0.00001 \
    --batch_size 8 \
    --gpu_id 0
```

**Recommended configuration with all improvements:**
```bash
python train.py \
    --data_root ./data \
    --dataset_file SHHA \
    --backbone convnext_tiny \
    --fpn_type bifpn \
    --use_focal_loss \
    --use_smooth_l1 \
    --use_density \
    --density_weight 0.5 \
    --lr_scheduler warmup_cosine \
    --warmup_epochs 10 \
    --amp \
    --batch_size 4 \
    --grad_accum_steps 2 \
    --seed 42 \
    --epochs 3500 \
    --gpu_id 0
```

**Lightweight / fast training (mobile backbone):**
```bash
python train.py \
    --data_root ./data \
    --dataset_file SHHA \
    --backbone mobilenetv3_large \
    --fpn_type bifpn \
    --use_focal_loss \
    --amp \
    --batch_size 16 \
    --epochs 2000 \
    --gpu_id 0
```

### Resume & Checkpointing

```bash
# Resume from checkpoint
python train.py --resume ./ckpt/checkpoint_epoch_100.pth ...

# Save checkpoint every 50 epochs
python train.py --save_every 50 ...
```

---

## Inference Guide

### Configuration (.env)

Create a `.env` file in the project root:

```env
P2PNET_DATA_DIR=data/videos      # base path for --source files
P2PNET_OUTPUT_DIR=outputs         # base path for output files
P2PNET_START_SECOND=10            # skip to this second before processing
P2PNET_SELECT_ROI=true            # show polygon ROI selector
```

### ONNX Export

```bash
python export_onnx.py \
    --weight_path weights/SHTechA.pth \
    --output weights/SHTechA.onnx \
    --fp16
```

### Run on a Video File

```bash
# PyTorch (with AMP)
python run_video.py \
    --weight_path weights/SHTechA.pth \
    --source my_video.mp4 \
    --threshold 0.75 \
    --amp

# ONNX (recommended — faster)
python run_video.py \
    --weight_path weights/SHTechA.onnx \
    --source my_video.mp4 \
    --threshold 0.75
```

### Polygon ROI Selection Controls

| Control | Action |
|---|---|
| Left Click | Add a corner point |
| Right Click | Remove last point |
| SPACE / ENTER | Confirm (min 3 points) |
| C / ESC | Cancel → use full frame |

### CLI Flag Reference

| Flag | Default | Description |
|---|---|---|
| `--weight_path` | required | `.pth` or `.onnx` weights file |
| `--source` | `0` | Video file, webcam index, or RTSP URL |
| `--threshold` | `0.5` | Confidence cutoff (raise to reduce false positives) |
| `--amp` | off | FP16 autocast for PyTorch mode |
| `--no_display` | off | Headless mode — no OpenCV window |
| `--show_heatmap` | on | Overlay Gaussian density heatmap |
| `--show_points` | on | Draw per-person prediction markers |
| `--show_dashboard` | on | Analytics dashboard overlay |
| `--zones_config` | none | JSON file defining named polygon analytics zones |
| `--save_video` | none | Path to save annotated output video |
| `--save_csv` | none | Path to save per-frame analytics CSV |

---

## License

This project is derived from P2PNet and is licensed under its original **non-commercial, academic research-only** license from Tencent.

**Key conditions:**
1. ✅ Use and redistribution (with modifications) is permitted for **academic research only**
2. ✅ Original `LICENSE` file and copyright notices must be retained
3. ❌ **Commercial use is strictly prohibited**
4. ❌ Tencent's name may not be used to endorse derived works

See the full [LICENSE](LICENSE) for details.

---

## Citation

If you use this code, please cite the original P2PNet paper:

```bibtex
@inproceedings{song2021rethinking,
  title={Rethinking Counting and Localization in Crowds: A Purely Point-Based Framework},
  author={Song, Qingyu and Wang, Changan and Jiang, Zhengkai and Wang, Yabiao and Tai, Ying and Wang, Chengjie and Li, Jilin and Huang, Feiyue and Wu, Yang},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
  year={2021}
}
```

---

## Acknowledgements

- Original P2PNet: [TencentYoutuResearch/CrowdCounting-P2PNet](https://github.com/TencentYoutuResearch/CrowdCounting-P2PNet)
- BiFPN: [EfficientDet (Tan et al., CVPR 2020)](https://arxiv.org/abs/1911.09070)
- Focal Loss: [RetinaNet (Lin et al., ICCV 2017)](https://arxiv.org/abs/1708.02002)
- Backbone zoo: [timm](https://github.com/huggingface/pytorch-image-models), [torchvision](https://github.com/pytorch/vision)
- Hungarian matching inspired by [DETR (Carion et al.)](https://github.com/facebookresearch/detr)
