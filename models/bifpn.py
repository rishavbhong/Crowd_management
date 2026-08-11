"""
BiFPN — Bidirectional Feature Pyramid Network for P2PNet.

Implements the BiFPN fusion layer from EfficientDet with:
- Fast normalized fusion (weighted feature combination)
- Depthwise separable convolutions for efficiency
- Configurable number of stacked BiFPN layers
- GPU-efficient operations with fused BatchNorm

Architecture (single BiFPN layer):
    P3_in ───→ P3_td ───→ P3_out   (H/4)
                 ↑ ↗         ↑ ↗
    P4_in ───→ P4_td ───→ P4_out   (H/8)
                 ↑ ↗         ↑ ↗
    P5_in ──────→────────→ P5_out   (H/16)

Reference: EfficientDet (Tan et al., CVPR 2020)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class DepthwiseSeparableConv(nn.Module):
    """Depthwise separable convolution — much cheaper than standard conv."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, bias=False):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=bias
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)  # Swish activation

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x


class FastNormalizedFusion(nn.Module):
    """
    Fast normalized feature fusion from EfficientDet.
    
    w_i' = relu(w_i) / (sum(relu(w_j)) + eps)
    output = sum(w_i' * feature_i)
    
    Cheaper than softmax-based fusion while performing nearly as well.
    """
    def __init__(self, num_inputs, eps=1e-4):
        super().__init__()
        self.eps = eps
        # Learnable fusion weights — initialized to 1.0 for equal weighting
        self.weights = nn.Parameter(torch.ones(num_inputs, dtype=torch.float32))

    def forward(self, features):
        """features: list of tensors to fuse, all same spatial size."""
        # ReLU ensures non-negative weights
        w = F.relu(self.weights)
        w_sum = w.sum() + self.eps
        # Weighted sum with normalized weights
        out = sum(w[i] * f for i, f in enumerate(features)) / w_sum
        return out


# ---------------------------------------------------------------------------
# Single BiFPN layer
# ---------------------------------------------------------------------------
class BiFPNLayer(nn.Module):
    """
    A single BiFPN layer performing bidirectional feature fusion.
    
    Top-down pass:
        P5_td = P5_in
        P4_td = Fuse(P4_in, Resize(P5_td))
        P3_td = Fuse(P3_in, Resize(P4_td))
    
    Bottom-up pass:
        P3_out = Fuse(P3_in, P3_td)
        P4_out = Fuse(P4_in, P4_td, Resize(P3_out))
        P5_out = Fuse(P5_in, Resize(P4_out))
    """
    def __init__(self, feature_size=256):
        super().__init__()
        
        # Top-down fusion nodes
        self.p4_td_fusion = FastNormalizedFusion(num_inputs=2)
        self.p3_td_fusion = FastNormalizedFusion(num_inputs=2)
        
        # Bottom-up fusion nodes
        self.p3_out_fusion = FastNormalizedFusion(num_inputs=2)
        self.p4_out_fusion = FastNormalizedFusion(num_inputs=3)
        self.p5_out_fusion = FastNormalizedFusion(num_inputs=2)
        
        # Depthwise separable convs after each fusion
        self.p4_td_conv = DepthwiseSeparableConv(feature_size, feature_size)
        self.p3_td_conv = DepthwiseSeparableConv(feature_size, feature_size)
        self.p3_out_conv = DepthwiseSeparableConv(feature_size, feature_size)
        self.p4_out_conv = DepthwiseSeparableConv(feature_size, feature_size)
        self.p5_out_conv = DepthwiseSeparableConv(feature_size, feature_size)

    def forward(self, features):
        """
        Args:
            features: [P3, P4, P5] — all with feature_size channels
        Returns:
            [P3_out, P4_out, P5_out]
        """
        p3_in, p4_in, p5_in = features
        
        # ---------- Top-down pass ----------
        p5_td = p5_in
        
        # P4_td = Fuse(P4_in, Upsample(P5_td))
        p5_up = F.interpolate(p5_td, size=p4_in.shape[2:], mode='nearest')
        p4_td = self.p4_td_fusion([p4_in, p5_up])
        p4_td = self.p4_td_conv(p4_td)
        
        # P3_td = Fuse(P3_in, Upsample(P4_td))
        p4_up = F.interpolate(p4_td, size=p3_in.shape[2:], mode='nearest')
        p3_td = self.p3_td_fusion([p3_in, p4_up])
        p3_td = self.p3_td_conv(p3_td)
        
        # ---------- Bottom-up pass ----------
        # P3_out = Fuse(P3_in, P3_td)
        p3_out = self.p3_out_fusion([p3_in, p3_td])
        p3_out = self.p3_out_conv(p3_out)
        
        # P4_out = Fuse(P4_in, P4_td, Downsample(P3_out))
        p3_down = F.interpolate(p3_out, size=p4_in.shape[2:], mode='nearest')
        p4_out = self.p4_out_fusion([p4_in, p4_td, p3_down])
        p4_out = self.p4_out_conv(p4_out)
        
        # P5_out = Fuse(P5_in, Downsample(P4_out))
        p4_down = F.interpolate(p4_out, size=p5_in.shape[2:], mode='nearest')
        p5_out = self.p5_out_fusion([p5_in, p4_down])
        p5_out = self.p5_out_conv(p5_out)
        
        return [p3_out, p4_out, p5_out]


# ---------------------------------------------------------------------------
# Full BiFPN module with input projection
# ---------------------------------------------------------------------------
class BiFPN(nn.Module):
    """
    Multi-layer BiFPN with input channel projection.
    
    Projects heterogeneous backbone feature channels (C3, C4, C5) to
    a uniform feature_size, then applies N stacked BiFPN layers.
    
    Args:
        C3_size: input channels for H/4 features
        C4_size: input channels for H/8 features
        C5_size: input channels for H/16 features
        feature_size: unified channel dimension (default: 256)
        num_layers: number of stacked BiFPN layers (default: 2)
    """
    def __init__(self, C3_size, C4_size, C5_size, feature_size=256, num_layers=2):
        super().__init__()
        
        # 1x1 convolutions to project backbone features to uniform channels
        self.p3_proj = nn.Sequential(
            nn.Conv2d(C3_size, feature_size, kernel_size=1),
            nn.BatchNorm2d(feature_size),
            nn.SiLU(inplace=True),
        )
        self.p4_proj = nn.Sequential(
            nn.Conv2d(C4_size, feature_size, kernel_size=1),
            nn.BatchNorm2d(feature_size),
            nn.SiLU(inplace=True),
        )
        self.p5_proj = nn.Sequential(
            nn.Conv2d(C5_size, feature_size, kernel_size=1),
            nn.BatchNorm2d(feature_size),
            nn.SiLU(inplace=True),
        )
        
        # Stacked BiFPN layers
        self.bifpn_layers = nn.ModuleList([
            BiFPNLayer(feature_size) for _ in range(num_layers)
        ])
    
    def forward(self, inputs):
        """
        Args:
            inputs: [C3, C4, C5] raw backbone features
        Returns:
            [P3, P4, P5] fused features, all with feature_size channels
        """
        C3, C4, C5 = inputs
        
        # Project to uniform channel size
        p3 = self.p3_proj(C3)
        p4 = self.p4_proj(C4)
        p5 = self.p5_proj(C5)
        
        # Run through stacked BiFPN layers
        features = [p3, p4, p5]
        for bifpn_layer in self.bifpn_layers:
            features = bifpn_layer(features)
        
        return features  # [P3, P4, P5]
