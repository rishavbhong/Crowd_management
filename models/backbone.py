# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Backbone modules.

Supports the original VGG16/VGG16-BN backbones (backward compatible)
and new backbones via the backbone registry system.
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F
import torchvision
from torch import nn

import models.vgg_ as models
from .backbone_registry import build_backbone_from_registry, list_backbones, BackboneBase

# ---------------------------------------------------------------------------
# Original VGG backbone — preserved exactly for backward compatibility
# ---------------------------------------------------------------------------
class BackboneBase_VGG(nn.Module):
    def __init__(self, backbone: nn.Module, num_channels: int, name: str, return_interm_layers: bool):
        super().__init__()
        features = list(backbone.features.children())
        if return_interm_layers:
            if name == 'vgg16_bn':
                self.body1 = nn.Sequential(*features[:13])
                self.body2 = nn.Sequential(*features[13:23])
                self.body3 = nn.Sequential(*features[23:33])
                self.body4 = nn.Sequential(*features[33:43])
            else:
                self.body1 = nn.Sequential(*features[:9])
                self.body2 = nn.Sequential(*features[9:16])
                self.body3 = nn.Sequential(*features[16:23])
                self.body4 = nn.Sequential(*features[23:30])
        else:
            if name == 'vgg16_bn':
                self.body = nn.Sequential(*features[:44])  # 16x down-sample
            elif name == 'vgg16':
                self.body = nn.Sequential(*features[:30])  # 16x down-sample
        self.num_channels = num_channels
        self.return_interm_layers = return_interm_layers

    def forward(self, tensor_list):
        out = []

        if self.return_interm_layers:
            xs = tensor_list
            for _, layer in enumerate([self.body1, self.body2, self.body3, self.body4]):
                xs = layer(xs)
                out.append(xs)

        else:
            xs = self.body(tensor_list)
            out.append(xs)
        return out


class Backbone_VGG(BackboneBase_VGG):
    """VGG backbone with optional pretrained ImageNet weights."""
    def __init__(self, name: str, return_interm_layers: bool, pretrained: bool = True):
        if name == 'vgg16_bn':
            backbone = models.vgg16_bn(pretrained=pretrained)
        elif name == 'vgg16':
            backbone = models.vgg16(pretrained=pretrained)
        num_channels = 256
        super().__init__(backbone, num_channels, name, return_interm_layers)


# ---------------------------------------------------------------------------
# Adapter: wraps registry backbones to match VGG's 4-output interface
# ---------------------------------------------------------------------------
class RegistryBackboneAdapter(nn.Module):
    """
    Wraps a backbone from the registry to match the interface expected by
    the original P2PNet Decoder and P2PNet model.
    
    Registry backbones output [C3, C4, C5] (3 feature maps).
    The original VGG backbone outputs [body1, body2, body3, body4] (4 feature maps).
    
    The Decoder in p2pnet.py uses features[1], features[2], features[3],
    so we pad with a dummy features[0] to keep indices aligned:
        features[0] = batch_size placeholder (not used by Decoder, only for shape)
        features[1] = C3 (H/4)
        features[2] = C4 (H/8)
        features[3] = C5 (H/16)
    """
    def __init__(self, backbone: BackboneBase):
        super().__init__()
        self.backbone = backbone
        self.out_channels = backbone.out_channels  # (C3_ch, C4_ch, C5_ch)
        self.num_channels = backbone.out_channels[0]  # for compatibility

    def forward(self, tensor_list):
        features = self.backbone(tensor_list)  # [C3, C4, C5]
        # Pad to 4 elements: [dummy, C3, C4, C5] so features[1:4] = [C3, C4, C5]
        # The dummy is just features[0] repeated — the Decoder never uses features[0]
        return [features[0], features[0], features[1], features[2]]


# ---------------------------------------------------------------------------
# Unified build function
# ---------------------------------------------------------------------------
_VGG_NAMES = {'vgg16', 'vgg16_bn'}


def build_backbone(args):
    """
    Build a backbone based on args.backbone.
    
    For VGG variants: uses the original Backbone_VGG (full backward compatibility).
    For others: uses the backbone registry with an adapter.
    """
    backbone_name = getattr(args, 'backbone', 'vgg16_bn')
    
    if backbone_name in _VGG_NAMES:
        # Original path — 100% backward compatible
        pretrained = getattr(args, 'pretrained_backbone', True)
        backbone = Backbone_VGG(backbone_name, True, pretrained=pretrained)
        return backbone
    else:
        # New backbone from registry
        pretrained = getattr(args, 'pretrained_backbone', True)
        registry_backbone = build_backbone_from_registry(
            backbone_name, pretrained=pretrained
        )
        adapter = RegistryBackboneAdapter(registry_backbone)
        return adapter


if __name__ == '__main__':
    from .backbone_registry import print_backbone_info
    print_backbone_info()