import torch
import torch.nn.functional as F
from torch import nn

from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized)

from .backbone import build_backbone
from .matcher import build_matcher_crowd
from .losses import FocalCELoss, SmoothL1PointLoss, DensityLoss

import numpy as np
import time


# the network framework of the regression branch
class RegressionModel(nn.Module):
    def __init__(self, num_features_in, num_anchor_points=4, feature_size=256):
        super(RegressionModel, self).__init__()

        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.act1 = nn.ReLU()

        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act2 = nn.ReLU()

        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act3 = nn.ReLU()

        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act4 = nn.ReLU()

        self.output = nn.Conv2d(feature_size, num_anchor_points * 2, kernel_size=3, padding=1)

    # sub-branch forward
    def forward(self, x):
        out = self.conv1(x)
        out = self.act1(out)

        out = self.conv2(out)
        out = self.act2(out)

        out = self.output(out)

        out = out.permute(0, 2, 3, 1)

        return out.contiguous().view(out.shape[0], -1, 2)


# the network framework of the classification branch
class ClassificationModel(nn.Module):
    def __init__(self, num_features_in, num_anchor_points=4, num_classes=80, prior=0.01, feature_size=256):
        super(ClassificationModel, self).__init__()

        self.num_classes = num_classes
        self.num_anchor_points = num_anchor_points

        self.conv1 = nn.Conv2d(num_features_in, feature_size, kernel_size=3, padding=1)
        self.act1 = nn.ReLU()

        self.conv2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act2 = nn.ReLU()

        self.conv3 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act3 = nn.ReLU()

        self.conv4 = nn.Conv2d(feature_size, feature_size, kernel_size=3, padding=1)
        self.act4 = nn.ReLU()

        self.output = nn.Conv2d(feature_size, num_anchor_points * num_classes, kernel_size=3, padding=1)
        self.output_act = nn.Sigmoid()

    # sub-branch forward
    def forward(self, x):
        out = self.conv1(x)
        out = self.act1(out)

        out = self.conv2(out)
        out = self.act2(out)

        out = self.output(out)

        out1 = out.permute(0, 2, 3, 1)

        batch_size, width, height, _ = out1.shape

        out2 = out1.view(batch_size, width, height, self.num_anchor_points, self.num_classes)

        return out2.contiguous().view(x.shape[0], -1, self.num_classes)


# generate the reference points in grid layout using PyTorch
def generate_anchor_points_pt(stride=16, row=3, line=3, device='cpu'):
    row_step = stride / row
    line_step = stride / line

    shift_x = (torch.arange(1, line + 1, dtype=torch.float32, device=device) - 0.5) * line_step - stride / 2
    shift_y = (torch.arange(1, row + 1, dtype=torch.float32, device=device) - 0.5) * row_step - stride / 2

    # Provide indexing='ij' to avoid warnings in newer PyTorch versions
    shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing='ij')

    anchor_points = torch.stack((shift_x.flatten(), shift_y.flatten()), dim=-1)
    return anchor_points


# shift the meta-anchor to get anchor points using PyTorch
def shift_pt(shape, stride, anchor_points):
    device = anchor_points.device
    shift_x = (torch.arange(0, shape[1], dtype=torch.float32, device=device) + 0.5) * stride
    shift_y = (torch.arange(0, shape[0], dtype=torch.float32, device=device) + 0.5) * stride

    shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing='ij')

    shifts = torch.stack((shift_x.flatten(), shift_y.flatten()), dim=-1)

    A = anchor_points.shape[0]
    K = shifts.shape[0]
    all_anchor_points = anchor_points.view(1, A, 2) + shifts.view(K, 1, 2)
    all_anchor_points = all_anchor_points.view(K * A, 2)

    return all_anchor_points


# this class generates all reference points on all pyramid levels
class AnchorPoints(nn.Module):
    def __init__(self, pyramid_levels=None, strides=None, row=3, line=3):
        super(AnchorPoints, self).__init__()

        if pyramid_levels is None:
            self.pyramid_levels = [3, 4, 5, 6, 7]
        else:
            self.pyramid_levels = pyramid_levels

        if strides is None:
            self.strides = [2 ** x for x in self.pyramid_levels]
        else:
            self.strides = [2 ** x for x in self.pyramid_levels]

        self.row = row
        self.line = line

    def forward(self, image):
        device = image.device
        # Use dynamic tensor sizes for ONNX tracing
        img_h, img_w = image.size(2), image.size(3)

        all_anchor_points = []
        for idx, p in enumerate(self.pyramid_levels):
            stride = self.strides[idx]
            # Use floor divide with dynamic sizes
            feat_h = (img_h + stride - 1) // stride
            feat_w = (img_w + stride - 1) // stride
            
            anchor_points = generate_anchor_points_pt(2**p, row=self.row, line=self.line, device=device)
            shifted_anchor_points = shift_pt((feat_h, feat_w), stride, anchor_points)
            all_anchor_points.append(shifted_anchor_points)

        all_anchor_points = torch.cat(all_anchor_points, dim=0).unsqueeze(0)
        return all_anchor_points


class Decoder(nn.Module):
    def __init__(self, C3_size, C4_size, C5_size, feature_size=256):
        super(Decoder, self).__init__()

        # upsample C5 to get P5 from the FPN paper
        self.P5_1 = nn.Conv2d(C5_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P5_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
        self.P5_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

        # add P5 elementwise to C4
        self.P4_1 = nn.Conv2d(C4_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P4_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
        self.P4_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

        # add P4 elementwise to C3
        self.P3_1 = nn.Conv2d(C3_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P3_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
        self.P3_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

    def forward(self, inputs):
        C3, C4, C5 = inputs

        P5_x = self.P5_1(C5)
        P5_upsampled_x = self.P5_upsampled(P5_x)
        P5_x = self.P5_2(P5_x)

        P4_x = self.P4_1(C4)
        P4_x = P5_upsampled_x + P4_x
        P4_upsampled_x = self.P4_upsampled(P4_x)
        P4_x = self.P4_2(P4_x)

        P3_x = self.P3_1(C3)
        P3_x = P3_x + P4_upsampled_x
        P3_x = self.P3_2(P3_x)

        return [P3_x, P4_x, P5_x]


# ---------------------------------------------------------------------------
# Optional lightweight density estimation head
# ---------------------------------------------------------------------------
class DensityHead(nn.Module):
    """
    Lightweight density map prediction head.

    Takes the highest-resolution FPN features (P3) and predicts a
    density map for auxiliary supervision. This stabilizes training
    in dense crowd scenes by providing spatial priors.
    """
    def __init__(self, feature_size=256):
        super().__init__()
        self.conv1 = nn.Conv2d(feature_size, 128, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(128)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.act2 = nn.ReLU(inplace=True)
        self.output = nn.Conv2d(64, 1, kernel_size=1)
        self.output_act = nn.ReLU(inplace=True)  # density is non-negative

    def forward(self, x):
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.act2(self.bn2(self.conv2(out)))
        out = self.output_act(self.output(out))
        return out


# the definition of the P2PNet model
class P2PNet(nn.Module):
    def __init__(self, backbone, row=2, line=2, fpn_type='fpn',
                 use_multi_scale=False, use_density=False):
        """
        P2PNet model with modular backbone and FPN support.

        Args:
            backbone: backbone network
            row: number of anchor point rows per cell
            line: number of anchor point columns per cell
            fpn_type: 'fpn' (original Decoder) or 'bifpn' (BiFPN)
            use_multi_scale: if True, predict from all 3 FPN levels (P3+P4+P5)
            use_density: if True, add density estimation head for auxiliary supervision
        """
        super().__init__()
        self.backbone = backbone
        self.num_classes = 2
        self.use_multi_scale = use_multi_scale
        self.use_density = use_density
        # the number of all anchor points
        num_anchor_points = row * line

        # Dynamically detect backbone channel sizes for decoder
        if hasattr(backbone, 'out_channels'):
            c3_ch, c4_ch, c5_ch = backbone.out_channels
        else:
            # Fallback for original VGG backbone
            c3_ch, c4_ch, c5_ch = 256, 512, 512

        feature_size = 256  # unified FPN output channel size

        self.regression = RegressionModel(num_features_in=feature_size, num_anchor_points=num_anchor_points)
        self.classification = ClassificationModel(num_features_in=feature_size,
                                            num_classes=self.num_classes,
                                            num_anchor_points=num_anchor_points)

        # Select FPN type
        if fpn_type == 'bifpn':
            from .bifpn import BiFPN
            self.fpn = BiFPN(c3_ch, c4_ch, c5_ch, feature_size=feature_size, num_layers=2)
        else:
            self.fpn = Decoder(c3_ch, c4_ch, c5_ch, feature_size=feature_size)

        # Anchor points — multi-scale uses P3+P4+P5, single-scale uses P4 only
        if use_multi_scale:
            self.anchor_points = AnchorPoints(pyramid_levels=[3, 4, 5], row=row, line=line)
        else:
            self.anchor_points = AnchorPoints(pyramid_levels=[3,], row=row, line=line)

        # Optional density estimation head
        if use_density:
            self.density_head = DensityHead(feature_size=feature_size)

    def forward(self, samples):
        # get the backbone features
        features = self.backbone(samples)
        # forward the feature pyramid
        features_fpn = self.fpn([features[1], features[2], features[3]])

        batch_size = samples.shape[0]

        if self.use_multi_scale:
            # Multi-scale prediction: predict from all 3 FPN levels
            reg_list = []
            cls_list = []
            for fpn_feat in features_fpn:
                reg_list.append(self.regression(fpn_feat))
                cls_list.append(self.classification(fpn_feat))
            # Concatenate predictions from all levels
            regression = torch.cat(reg_list, dim=1) * 100
            classification = torch.cat(cls_list, dim=1)
        else:
            # Original single-scale prediction from P4 (8x downsampled)
            regression = self.regression(features_fpn[1]) * 100  # 8x
            classification = self.classification(features_fpn[1])

        anchor_points = self.anchor_points(samples).repeat(batch_size, 1, 1)
        # decode the points as prediction
        output_coord = regression + anchor_points
        output_class = classification
        out = {'pred_logits': output_class, 'pred_points': output_coord}

        # Optional density map prediction from highest-resolution FPN level
        if self.use_density:
            out['pred_density'] = self.density_head(features_fpn[0])

        return out


class SetCriterion_Crowd(nn.Module):

    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses,
                 use_focal_loss=False, use_smooth_l1=False, use_density=False,
                 density_weight=1.0):
        """Create the criterion.

        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied.
            use_focal_loss: if True, use FocalCELoss instead of cross_entropy for classification
            use_smooth_l1: if True, use SmoothL1PointLoss instead of MSE for regression
            use_density: if True, compute DensityLoss on pred_density output
            density_weight: scalar weight for the density loss term
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        self.use_focal_loss = use_focal_loss
        self.use_smooth_l1 = use_smooth_l1
        self.use_density = use_density
        self.density_weight = density_weight

        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[0] = self.eos_coef
        self.register_buffer('empty_weight', empty_weight)

        # Instantiate modular loss objects
        if use_focal_loss:
            self.focal_ce_loss = FocalCELoss(
                alpha=0.25, gamma=2.0, num_classes=num_classes + 1
            )
        if use_smooth_l1:
            self.smooth_l1_loss = SmoothL1PointLoss(beta=1.0)
        if use_density:
            self.density_loss_fn = DensityLoss(sigma=8, reduction='mean')

    def loss_labels(self, outputs, targets, indices, num_points):
        """Classification loss — cross-entropy or focal CE.

        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], 0,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        if self.use_focal_loss:
            loss_ce = self.focal_ce_loss(src_logits, target_classes, weight=self.empty_weight)
        else:
            loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)

        losses = {'loss_ce': loss_ce}
        return losses

    def loss_points(self, outputs, targets, indices, num_points):
        """Regression loss — MSE or SmoothL1."""
        assert 'pred_points' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_points = outputs['pred_points'][idx]
        target_points = torch.cat([t['point'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        if self.use_smooth_l1:
            loss_point = self.smooth_l1_loss(src_points, target_points, num_points)
        else:
            loss_bbox = F.mse_loss(src_points, target_points, reduction='none')
            loss_point = loss_bbox.sum() / num_points

        losses = {'loss_point': loss_point}
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_points, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'points': self.loss_points,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_points, **kwargs)

    def forward(self, outputs, targets):
        """This performs the loss computation.

        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
        """
        output1 = {'pred_logits': outputs['pred_logits'], 'pred_points': outputs['pred_points']}

        indices1 = self.matcher(output1, targets)

        num_points = sum(len(t["labels"]) for t in targets)
        num_points = torch.as_tensor([num_points], dtype=torch.float, device=next(iter(output1.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_points)
        num_boxes = torch.clamp(num_points / get_world_size(), min=1).item()

        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, output1, targets, indices1, num_boxes))

        # --- Density supervision (Task 2) ---
        if self.use_density and 'pred_density' in outputs:
            pred_density = outputs['pred_density']
            feat_h, feat_w = pred_density.shape[2], pred_density.shape[3]
            # Extract GT point lists — scale to feature map resolution
            target_points_list = [t['point'].float() for t in targets]
            # Scale image-space points to feature map resolution
            # The density head operates at H/4 of input — compute scale factor
            # We pass feat_h, feat_w and let DensityLoss handle coordinate scaling
            loss_density = self.density_loss_fn(
                pred_density, target_points_list, feat_h, feat_w
            )
            losses['loss_density'] = loss_density

        return losses


# create the P2PNet model
def build(args, training):
    # treats persons as a single class
    num_classes = 1

    backbone = build_backbone(args)

    # Get FPN type and feature options from args (with backward-compatible defaults)
    fpn_type = getattr(args, 'fpn_type', 'fpn')
    use_multi_scale = getattr(args, 'use_multi_scale', False)
    use_density = getattr(args, 'use_density', False)

    model = P2PNet(backbone, args.row, args.line,
                   fpn_type=fpn_type,
                   use_multi_scale=use_multi_scale,
                   use_density=use_density)
    if not training:
        return model

    # Loss configuration from args (all default to original behavior)
    use_focal_loss = getattr(args, 'use_focal_loss', False)
    use_smooth_l1 = getattr(args, 'use_smooth_l1', False)
    density_weight = getattr(args, 'density_weight', 1.0)

    weight_dict = {'loss_ce': 1, 'loss_point': args.point_loss_coef}
    if use_density:
        weight_dict['loss_density'] = density_weight

    losses = ['labels', 'points']
    matcher = build_matcher_crowd(args)
    criterion = SetCriterion_Crowd(
        num_classes,
        matcher=matcher,
        weight_dict=weight_dict,
        eos_coef=args.eos_coef,
        losses=losses,
        use_focal_loss=use_focal_loss,
        use_smooth_l1=use_smooth_l1,
        use_density=use_density,
        density_weight=density_weight,
    )

    return model, criterion