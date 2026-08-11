"""
Backbone Registry System for P2PNet.

Provides a modular backbone selection mechanism with support for:
- VGG16/VGG16-BN (original, backward compatible)
- ConvNeXt-Tiny (preferred default for accuracy/speed tradeoff)
- ResNet18 (lightweight)
- MobileNetV3-Large (ultra-fast, mobile-ready)
- EfficientNet-B0 (efficient scaling)

Usage:
    backbone = build_backbone_from_registry('convnext_tiny', pretrained=True)
    features = backbone(input_tensor)  # returns [C3, C4, C5] at H/4, H/8, H/16
"""

import torch
import torch.nn as nn
from collections import OrderedDict

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
_BACKBONE_REGISTRY = {}


def register_backbone(name):
    """Decorator to register a backbone builder function."""
    def decorator(fn):
        _BACKBONE_REGISTRY[name] = fn
        return fn
    return decorator


def list_backbones():
    """Return list of all registered backbone names."""
    return list(_BACKBONE_REGISTRY.keys())


def build_backbone_from_registry(name, pretrained=True, **kwargs):
    """Build a backbone by name from the registry."""
    if name not in _BACKBONE_REGISTRY:
        raise ValueError(
            f"Unknown backbone '{name}'. Available: {list_backbones()}"
        )
    return _BACKBONE_REGISTRY[name](pretrained=pretrained, **kwargs)


# ---------------------------------------------------------------------------
# Base class — defines the interface every backbone must follow
# ---------------------------------------------------------------------------
class BackboneBase(nn.Module):
    """
    Abstract base for all backbones.
    
    Every backbone must:
      1. Set self.out_channels = (C3_ch, C4_ch, C5_ch)
      2. Implement forward(x) -> [C3, C4, C5]
         where C3 is H/4, C4 is H/8, C5 is H/16.
    """
    out_channels: tuple  # (C3, C4, C5)

    def forward(self, x):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# ConvNeXt-Tiny  — preferred default backbone
# ---------------------------------------------------------------------------
@register_backbone('convnext_tiny')
def _build_convnext_tiny(pretrained=True, **kwargs):
    try:
        import timm
    except ImportError:
        raise ImportError("timm is required for ConvNeXt backbone: pip install timm")
    return ConvNeXtBackbone('convnext_tiny', pretrained=pretrained)


class ConvNeXtBackbone(BackboneBase):
    """
    ConvNeXt-Tiny backbone (~28M params).
    
    Extracts features at stages 1,2,3 → H/4, H/8, H/16.
    ConvNeXt stages: [stem→H/4, stage1→H/4, stage2→H/8, stage3→H/16, stage4→H/32]
    We use stages 1, 2, 3 for C3(H/4), C4(H/8), C5(H/16).
    """
    def __init__(self, model_name='convnext_tiny', pretrained=True):
        super().__init__()
        import timm
        # Create model with feature extraction at intermediate stages
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3),  # stages 1,2,3 → H/4, H/8, H/16
        )
        # Get channel dimensions from timm
        channels = self.model.feature_info.channels()
        self.out_channels = tuple(channels)  # e.g. (192, 384, 768)

    def forward(self, x):
        features = self.model(x)
        return features  # [C3, C4, C5]


# ---------------------------------------------------------------------------
# ResNet18 — lightweight backbone
# ---------------------------------------------------------------------------
@register_backbone('resnet18')
def _build_resnet18(pretrained=True, **kwargs):
    return ResNetBackbone('resnet18', pretrained=pretrained)


@register_backbone('resnet50')
def _build_resnet50(pretrained=True, **kwargs):
    return ResNetBackbone('resnet50', pretrained=pretrained)


class ResNetBackbone(BackboneBase):
    """
    ResNet backbone using torchvision.
    
    ResNet layers: conv1→H/2, layer1→H/4, layer2→H/8, layer3→H/16, layer4→H/32
    We use layer1, layer2, layer3 for C3(H/4), C4(H/8), C5(H/16).
    """
    # Channel dimensions per variant
    _channels = {
        'resnet18': (64, 128, 256),
        'resnet34': (64, 128, 256),
        'resnet50': (256, 512, 1024),
        'resnet101': (256, 512, 1024),
    }

    def __init__(self, model_name='resnet18', pretrained=True):
        super().__init__()
        import torchvision.models as tv_models
        
        weights = 'DEFAULT' if pretrained else None
        base = getattr(tv_models, model_name)(weights=weights)
        
        # Build sequential stages
        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1  # H/4
        self.layer2 = base.layer2  # H/8
        self.layer3 = base.layer3  # H/16
        
        self.out_channels = self._channels[model_name]

    def forward(self, x):
        x = self.stem(x)
        c3 = self.layer1(x)   # H/4
        c4 = self.layer2(c3)  # H/8
        c5 = self.layer3(c4)  # H/16
        return [c3, c4, c5]


# ---------------------------------------------------------------------------
# MobileNetV3-Large — ultra-fast mobile backbone
# ---------------------------------------------------------------------------
@register_backbone('mobilenetv3_large')
def _build_mobilenetv3(pretrained=True, **kwargs):
    return MobileNetV3Backbone(pretrained=pretrained)


class MobileNetV3Backbone(BackboneBase):
    """
    MobileNetV3-Large backbone (~5.4M params).
    
    Uses torchvision's MobileNetV3 with feature taps at the layers
    producing H/4, H/8, H/16 spatial resolution.
    """
    def __init__(self, pretrained=True):
        super().__init__()
        import torchvision.models as tv_models
        
        weights = 'DEFAULT' if pretrained else None
        base = tv_models.mobilenet_v3_large(weights=weights)
        features = list(base.features.children())
        
        # MobileNetV3-Large feature structure (16 InvertedResidual blocks):
        # blocks 0-1:  H/2, 16ch  → block 1 output
        # blocks 2-3:  H/4, 24ch  → C3
        # blocks 4-6:  H/8, 40ch  → C4  (block 6 outputs 40ch)
        # blocks 7-12: H/16, 80→112ch → at block 12 we get 112ch
        # blocks 13-15: H/16, 160ch → C5
        self.stage1 = nn.Sequential(*features[0:4])    # → H/4
        self.stage2 = nn.Sequential(*features[4:7])    # → H/8
        self.stage3 = nn.Sequential(*features[7:13])   # → H/16
        
        # Determine output channels by running a dummy forward
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 256, 256)
            c3 = self.stage1(dummy)
            c4 = self.stage2(c3)
            c5 = self.stage3(c4)
            self.out_channels = (c3.shape[1], c4.shape[1], c5.shape[1])

    def forward(self, x):
        c3 = self.stage1(x)
        c4 = self.stage2(c3)
        c5 = self.stage3(c4)
        return [c3, c4, c5]


# ---------------------------------------------------------------------------
# EfficientNet-B0 — efficient scaling backbone
# ---------------------------------------------------------------------------
@register_backbone('efficientnet_b0')
def _build_efficientnet_b0(pretrained=True, **kwargs):
    try:
        import timm
    except ImportError:
        raise ImportError("timm is required for EfficientNet backbone: pip install timm")
    return EfficientNetBackbone('efficientnet_b0', pretrained=pretrained)


class EfficientNetBackbone(BackboneBase):
    """
    EfficientNet-B0 backbone (~5.3M params) via timm.
    
    Extracts features at H/4, H/8, H/16 using timm's features_only mode.
    """
    def __init__(self, model_name='efficientnet_b0', pretrained=True):
        super().__init__()
        import timm
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3),  # H/4, H/8, H/16
        )
        channels = self.model.feature_info.channels()
        self.out_channels = tuple(channels)

    def forward(self, x):
        features = self.model(x)
        return features  # [C3, C4, C5]


# ---------------------------------------------------------------------------
# Backbone info utility
# ---------------------------------------------------------------------------
BACKBONE_INFO = {
    'vgg16_bn':         {'params': '138M', 'channels': (256, 512, 512),  'speed': '★★☆☆☆'},
    'vgg16':            {'params': '138M', 'channels': (256, 512, 512),  'speed': '★★☆☆☆'},
    'convnext_tiny':    {'params': '28M',  'channels': (192, 384, 768),  'speed': '★★★★☆'},
    'resnet18':         {'params': '11M',  'channels': (64, 128, 256),   'speed': '★★★★★'},
    'resnet50':         {'params': '25M',  'channels': (256, 512, 1024), 'speed': '★★★☆☆'},
    'mobilenetv3_large':{'params': '5.4M', 'channels': (24, 40, 112),   'speed': '★★★★★'},
    'efficientnet_b0':  {'params': '5.3M', 'channels': (24, 40, 112),   'speed': '★★★★☆'},
}


def print_backbone_info():
    """Print a summary table of available backbones."""
    print(f"{'Backbone':<22} {'Params':<8} {'C3':>5} {'C4':>5} {'C5':>5}  {'Speed'}")
    print("-" * 60)
    for name, info in BACKBONE_INFO.items():
        c3, c4, c5 = info['channels']
        print(f"{name:<22} {info['params']:<8} {c3:>5} {c4:>5} {c5:>5}  {info['speed']}")
