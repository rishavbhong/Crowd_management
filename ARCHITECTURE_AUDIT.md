# Deep Architecture Audit: This Fork vs. Original P2PNet

> Audit performed by reading every file in `models/`. Each change is documented with the exact file, class/function name, and what was added or removed.

---

## Files Audited

| File | Status |
|---|---|
| `models/p2pnet.py` | **MODIFIED** |
| `models/backbone.py` | **MODIFIED** |
| `models/matcher.py` | **MODIFIED** |
| `models/losses.py` | **NEW** |
| `models/bifpn.py` | **NEW** |
| `models/backbone_registry.py` | **NEW** |
| `models/vgg_.py` | Unchanged |
| `models/__init__.py` | Updated to wire new args |

---

## 1. `models/p2pnet.py` — Core Network

### 1.1 `RegressionModel` — **Unchanged**
4× Conv2D + ReLU stack, outputting `[B, N, 2]` point offsets. Identical to original.

### 1.2 `ClassificationModel` — **Unchanged (but note: conv3/conv4 are defined but unused!)**
4× Conv2D are declared in `__init__` but the forward pass only runs `conv1 → act1 → conv2 → output`. `conv3`, `conv4`, `act3`, `act4` exist as dead parameters. This was in the original and is preserved to keep checkpoint compatibility.

### 1.3 `AnchorPoints` — **MODIFIED (Critical)**

**Original:**
```python
def forward(self, image):
    image_shape = np.array(image.shape[2:])   # NumPy — captured as constant!
    image_shapes = [(image_shape + 2**x - 1) // (2**x) for x in self.pyramid_levels]
    all_anchor_points = np.zeros((0, 2))
    for idx, p in enumerate(self.pyramid_levels):
        anchor_points = generate_anchor_points(2**p, ...)   # numpy
        shifted_anchor_points = shift(image_shapes[idx], ...)  # numpy
        all_anchor_points = np.append(all_anchor_points, ...)
    return torch.from_numpy(all_anchor_points)  # numpy→torch: ONNX constant!
```

**This fork:**
```python
def forward(self, image):
    img_h, img_w = image.size(2), image.size(3)  # dynamic torch ops
    all_anchor_points = []
    for idx, p in enumerate(self.pyramid_levels):
        stride = self.strides[idx]
        feat_h = (img_h + stride - 1) // stride   # integer division on tensor
        feat_w = (img_w + stride - 1) // stride
        anchor_points = generate_anchor_points_pt(2**p, device=device)  # pure torch
        shifted = shift_pt((feat_h, feat_w), stride, anchor_points)     # pure torch
        all_anchor_points.append(shifted)
    return torch.cat(all_anchor_points, dim=0).unsqueeze(0)  # fully dynamic
```

**Why this matters:** The original code crashed when using ONNX with any input size other than the export-time size. Every video ROI you draw produces a different crop size. Without this fix, the ONNX model is unusable for video inference.

### 1.4 `DensityHead` — **NEW**

A brand-new auxiliary head class added to this file:

```
P3 features → Conv(256→128,3×3) → BN → ReLU
           → Conv(128→64, 3×3)  → BN → ReLU
           → Conv(64→1,  1×1)   → ReLU (non-negative)
```

This head is attached to the highest-resolution FPN level (P3, H/4 scale). It predicts a soft density map and is supervised during training via `DensityLoss`. It is only instantiated when `use_density=True` and is completely skipped during inference.

**Purpose:** Provides spatial regularization. The model is forced to learn *where* people cluster in addition to exact point locations. This is especially helpful in early training stages to prevent the model from predicting random scatter points.

### 1.5 `P2PNet` (main model class) — **MODIFIED**

**New constructor arguments:**
```python
def __init__(self, backbone, row=2, line=2,
             fpn_type='fpn',        # NEW — 'fpn' or 'bifpn'
             use_multi_scale=False, # NEW — predict from P3+P4+P5
             use_density=False):    # NEW — attach DensityHead
```

**Dynamic backbone channel detection (NEW):**
```python
# Original: hardcoded c3_ch=256, c4_ch=512, c5_ch=512 for VGG
# This fork:
if hasattr(backbone, 'out_channels'):
    c3_ch, c4_ch, c5_ch = backbone.out_channels  # reads from any backbone
else:
    c3_ch, c4_ch, c5_ch = 256, 512, 512           # fallback for VGG
```

This is what makes the backbone registry work — any backbone can plug in as long as it exposes `out_channels`.

**FPN selection (NEW):**
```python
if fpn_type == 'bifpn':
    self.fpn = BiFPN(c3_ch, c4_ch, c5_ch, feature_size=feature_size, num_layers=2)
else:
    self.fpn = Decoder(c3_ch, c4_ch, c5_ch, feature_size=feature_size)  # original
```

**Multi-scale anchor points (NEW):**
```python
if use_multi_scale:
    self.anchor_points = AnchorPoints(pyramid_levels=[3, 4, 5], row=row, line=line)
else:
    self.anchor_points = AnchorPoints(pyramid_levels=[3,], row=row, line=line)  # original
```

**Multi-scale forward pass (NEW):**
```python
if self.use_multi_scale:
    # Predict from P3, P4, P5 and concatenate all predictions
    reg_list, cls_list = [], []
    for fpn_feat in features_fpn:
        reg_list.append(self.regression(fpn_feat))
        cls_list.append(self.classification(fpn_feat))
    regression = torch.cat(reg_list, dim=1) * 100
    classification = torch.cat(cls_list, dim=1)
else:
    # Original: predict only from P4
    regression = self.regression(features_fpn[1]) * 100
    classification = self.classification(features_fpn[1])
```

### 1.6 `SetCriterion_Crowd` (loss criterion) — **MODIFIED**

**New constructor arguments:**
```python
def __init__(self, ...,
             use_focal_loss=False,   # NEW
             use_smooth_l1=False,    # NEW
             use_density=False,      # NEW
             density_weight=1.0):    # NEW
```

**Modular classification loss (NEW):**
```python
if self.use_focal_loss:
    loss_ce = self.focal_ce_loss(src_logits, target_classes, weight=self.empty_weight)
else:
    loss_ce = F.cross_entropy(...)  # original
```

**Modular regression loss (NEW):**
```python
if self.use_smooth_l1:
    loss_point = self.smooth_l1_loss(src_points, target_points, num_points)
else:
    loss_bbox = F.mse_loss(src_points, target_points, reduction='none')  # original
    loss_point = loss_bbox.sum() / num_points
```

**Density supervision (NEW):**
```python
if self.use_density and 'pred_density' in outputs:
    loss_density = self.density_loss_fn(pred_density, target_points_list, feat_h, feat_w)
    losses['loss_density'] = loss_density
```

All three additions are **backwards compatible** — when all flags are `False` (the default), the criterion behaves identically to the original.

---

## 2. `models/backbone.py` — **MODIFIED**

### 2.1 `BackboneBase_VGG` — Unchanged
### 2.2 `Backbone_VGG` — Unchanged

### 2.3 `RegistryBackboneAdapter` — **NEW**

This is the glue class. The original VGG backbone outputs 4 feature maps `[body1, body2, body3, body4]` and the `P2PNet.forward()` uses indices `[1], [2], [3]`. New backbones from the registry output only 3 feature maps `[C3, C4, C5]`.

The adapter pads the list to 4 elements so the indexing stays compatible:
```python
def forward(self, tensor_list):
    features = self.backbone(tensor_list)  # [C3, C4, C5]
    return [features[0], features[0], features[1], features[2]]
    #       ↑ dummy[0]   ↑ C3[1]       ↑ C4[2]      ↑ C5[3]
```
`features[1]`, `features[2]`, `features[3]` are what the FPN reads — exactly matching the VGG convention. No changes needed to `P2PNet.forward()`.

### 2.4 `build_backbone()` — **MODIFIED**

```python
def build_backbone(args):
    if backbone_name in {'vgg16', 'vgg16_bn'}:
        return Backbone_VGG(...)  # original path — 100% unchanged
    else:
        registry_backbone = build_backbone_from_registry(backbone_name, ...)
        return RegistryBackboneAdapter(registry_backbone)  # new path
```

---

## 3. `models/matcher.py` — **MODIFIED**

### 3.1 GPU-safe casting — **NEW**
```python
# Original: operated directly on mixed-precision tensors (could NaN with AMP)
# This fork:
out_prob = outputs["pred_logits"].float().flatten(0, 1).softmax(-1)  # force FP32
out_points = outputs["pred_points"].float().flatten(0, 1)            # force FP32
```

### 3.2 Distance Threshold Pre-filtering — **NEW**

The new `distance_threshold` constructor parameter (default `0.0` = disabled):
```python
if self.distance_threshold > 0:
    raw_dist = torch.cdist(out_points, tgt_points, p=2)
    mask = raw_dist > self.distance_threshold
    C = C + mask.float() * 1e6  # penalize far pairs before Hungarian
```

In very dense scenes with many predictions, the Hungarian solver's cost matrix is `[N_pred × N_gt]`. Pre-filtering distant pairs caps the effective search space, speeding up matching. Default is disabled so behavior is identical to original.

---

## 4. `models/losses.py` — **NEW FILE**

Entirely new module. Does not exist in the original codebase.

### 4.1 `FocalCELoss`
Focal cross-entropy from RetinaNet (Lin et al., ICCV 2017). Down-weights easy background proposals so gradients concentrate on hard positives.

```
Loss = -α × (1 - p_t)^γ × log(p_t)
α = 0.25, γ = 2.0 (standard settings)
```

### 4.2 `SmoothL1PointLoss`
Huber-like regression loss — L2 for small errors, L1 for large errors. More robust to outlier annotations in dense crowd data than pure MSE.

```
loss(x) = 0.5x² / β        if |x| < β
          |x| - 0.5β        otherwise
```

### 4.3 `DensityLoss`
Generates pseudo GT density maps from point annotations on-the-fly:
1. Place unit impulse at each GT point location on a zero grid
2. Convolve with Gaussian kernel (σ=8, pre-computed at init time)
3. Compute MSE between this GT density map and the `DensityHead` prediction

This is entirely computed on GPU inside the `@torch.no_grad()` context for the GT generation step, then MSE is computed with gradients enabled for the prediction.

### 4.4 `LossComposer`
Utility class for combining multiple weighted loss functions via a `ModuleDict`. Not wired into the training pipeline by default but available for custom experiments.

---

## 5. `models/bifpn.py` — **NEW FILE**

Entirely new module. Does not exist in the original codebase.

### 5.1 `DepthwiseSeparableConv`
Replaces the standard 3×3 Conv used in the original FPN Decoder. Splits into:
- **Depthwise conv**: per-channel spatial filtering (cheap)
- **Pointwise conv**: 1×1 channel mixing

Uses **SiLU (Swish)** activation instead of ReLU, giving smoother gradients.

### 5.2 `FastNormalizedFusion`
Learnable weighted feature fusion from EfficientDet:
```
w_i' = ReLU(w_i) / (Σ ReLU(w_j) + ε)
output = Σ w_i' × feature_i
```
Each input feature gets a learned scalar weight, normalized so they sum to 1. Cheaper than softmax and performs comparably.

### 5.3 `BiFPNLayer`
A single bidirectional FPN pass:

```
Top-down pass:
    P5_td = P5_in
    P4_td = Fuse(P4_in, Upsample(P5_td))   → DepthwiseSepConv
    P3_td = Fuse(P3_in, Upsample(P4_td))   → DepthwiseSepConv

Bottom-up pass:
    P3_out = Fuse(P3_in, P3_td)                          → DepthwiseSepConv
    P4_out = Fuse(P4_in, P4_td, Downsample(P3_out))      → DepthwiseSepConv
    P5_out = Fuse(P5_in, Downsample(P4_out))              → DepthwiseSepConv
```

Compared to the original top-down-only `Decoder`:
- Original: P5→P4→P3 (information flows only downward)
- BiFPN: P5→P4→P3→P4→P5 (information flows both ways, twice per layer)

### 5.4 `BiFPN` (full module)
Wraps N stacked `BiFPNLayer`s with 1×1 projection convs to normalize backbone channels to `feature_size=256`:
```
C3 (variable ch) → 1×1 Conv+BN+SiLU → 256ch → BiFPNLayer 1 → BiFPNLayer 2 → P3
C4 (variable ch) → 1×1 Conv+BN+SiLU → 256ch ↗                             → P4
C5 (variable ch) → 1×1 Conv+BN+SiLU → 256ch ↗                             → P5
```

---

## 6. `models/backbone_registry.py` — **NEW FILE**

Entirely new module. Does not exist in the original codebase.

A Python decorator-based registry for backbones:
```python
@register_backbone('convnext_tiny')
def _build_convnext_tiny(pretrained=True, **kwargs):
    return ConvNeXtBackbone('convnext_tiny', pretrained=pretrained)
```

Every registered backbone must:
1. Subclass `BackboneBase`
2. Set `self.out_channels = (C3_ch, C4_ch, C5_ch)`
3. Implement `forward(x) → [C3, C4, C5]` at H/4, H/8, H/16

**Registered backbones:**

| Name | Class | Source | Params | Notes |
|---|---|---|---|---|
| `convnext_tiny` | `ConvNeXtBackbone` | `timm` | 28M | Preferred — strong accuracy/speed |
| `resnet18` | `ResNetBackbone` | torchvision | 11M | Lightweight |
| `resnet50` | `ResNetBackbone` | torchvision | 25M | Stronger accuracy |
| `mobilenetv3_large` | `MobileNetV3Backbone` | torchvision | 5.4M | Ultra-fast / edge |
| `efficientnet_b0` | `EfficientNetBackbone` | `timm` | 5.3M | Efficient scaling |

`vgg16` and `vgg16_bn` are **not** in the registry — they continue to use the original `Backbone_VGG` path with full backward compatibility.

---

## Summary: What Is and Isn't Changed

```
models/
├── p2pnet.py
│   ├── RegressionModel        → UNCHANGED
│   ├── ClassificationModel    → UNCHANGED (dead conv3/conv4 preserved)
│   ├── AnchorPoints           → REWRITTEN (numpy → torch, dynamic ONNX)
│   ├── Decoder (FPN)          → UNCHANGED
│   ├── DensityHead            → NEW CLASS
│   ├── P2PNet                 → MODIFIED (fpn_type, multi_scale, density, dynamic ch)
│   └── SetCriterion_Crowd     → MODIFIED (focal, smooth_l1, density loss)
│
├── backbone.py
│   ├── BackboneBase_VGG       → UNCHANGED
│   ├── Backbone_VGG           → UNCHANGED
│   ├── RegistryBackboneAdapter → NEW CLASS
│   └── build_backbone()       → MODIFIED (routes to registry for non-VGG)
│
├── matcher.py
│   └── HungarianMatcher_Crowd → MODIFIED (FP32 cast + distance threshold)
│
├── losses.py                  → NEW FILE (FocalCE, SmoothL1, Density, Composer)
├── bifpn.py                   → NEW FILE (DepthwiseSepConv, FastFusion, BiFPNLayer, BiFPN)
├── backbone_registry.py       → NEW FILE (decorator registry + 5 backbones)
├── vgg_.py                    → UNCHANGED
└── __init__.py                → MODIFIED (passes new args to build())
```

---

## What This Means Architecturally

The original P2PNet has **one fixed configuration**: VGG16-BN backbone → top-down FPN → single-scale P4 prediction → CE + MSE loss.

This fork turns it into a **modular system**:

```
[Any Backbone] → [FPN or BiFPN] → [P4 or P3+P4+P5] → [CE or Focal] + [MSE or SmoothL1] + [optional Density]
```

All changes are backwards compatible: passing no new flags gives identical behavior to the original.
