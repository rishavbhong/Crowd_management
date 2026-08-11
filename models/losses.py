"""
Modular Loss System for P2PNet.

Provides configurable loss functions for crowd localization training:
- FocalCELoss: focal loss variant for classification (better for dense crowds)
- SmoothL1PointLoss: SmoothL1 alternative to MSE for regression
- DensityLoss: optional density map supervision for spatial regularization
- LossComposer: combines multiple losses with configurable weights

Usage:
    losses = LossComposer({
        'focal_ce': (FocalCELoss(alpha=0.25, gamma=2.0), 1.0),
        'point_smooth': (SmoothL1PointLoss(), 0.0002),
        'density': (DensityLoss(sigma=8), 0.001),  # optional
    })
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ---------------------------------------------------------------------------
# Focal Loss for Classification
# ---------------------------------------------------------------------------
class FocalCELoss(nn.Module):
    """
    Focal Cross-Entropy Loss for point classification.
    
    Addresses class imbalance in crowd localization where most proposals
    are background (no-object). Down-weights easy negatives to focus
    learning on hard positives.
    
    Loss = -alpha * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: weighting factor for foreground class (default: 0.25)
        gamma: focusing parameter (default: 2.0)
        num_classes: total classes including background (default: 3 = bg + crowd + unused)
    """
    def __init__(self, alpha=0.25, gamma=2.0, num_classes=3):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.num_classes = num_classes

    def forward(self, pred_logits, target_classes, weight=None):
        """
        Args:
            pred_logits: [B, N, num_classes] raw logits
            target_classes: [B, N] integer class targets
            weight: optional per-class weight tensor
        Returns:
            scalar focal loss
        """
        # Reshape for cross entropy: [B*N, C] and [B*N]
        B, N, C = pred_logits.shape
        pred_flat = pred_logits.reshape(-1, C)
        target_flat = target_classes.reshape(-1)
        
        # Compute softmax probabilities
        p = F.softmax(pred_flat, dim=-1)
        
        # Gather probability of target class
        p_t = p.gather(1, target_flat.unsqueeze(1)).squeeze(1)
        
        # Compute focal weight
        focal_weight = (1.0 - p_t) ** self.gamma
        
        # Compute standard CE
        ce_loss = F.cross_entropy(pred_flat, target_flat, weight=weight, reduction='none')
        
        # Apply focal weighting
        loss = self.alpha * focal_weight * ce_loss
        
        return loss.mean()


# ---------------------------------------------------------------------------
# SmoothL1 Point Loss
# ---------------------------------------------------------------------------
class SmoothL1PointLoss(nn.Module):
    """
    SmoothL1 loss for point regression.
    
    More robust to outliers than MSE, especially useful when ground truth
    annotations have minor positional noise in dense crowd scenes.
    
    Args:
        beta: threshold for switching between L1 and L2 (default: 1.0)
    """
    def __init__(self, beta=1.0):
        super().__init__()
        self.beta = beta

    def forward(self, pred_points, target_points, num_points):
        """
        Args:
            pred_points: [M, 2] matched predicted point coordinates
            target_points: [M, 2] matched ground truth point coordinates
            num_points: total number of points for normalization
        Returns:
            scalar loss
        """
        loss = F.smooth_l1_loss(pred_points, target_points,
                                beta=self.beta, reduction='none')
        return loss.sum() / max(num_points, 1)


# ---------------------------------------------------------------------------
# Density Map Loss (Optional Auxiliary)
# ---------------------------------------------------------------------------
class DensityLoss(nn.Module):
    """
    Optional density map supervision loss.
    
    Generates a pseudo ground-truth density map from point annotations
    using Gaussian kernels, then supervises a density prediction head.
    This provides spatial regularization to stabilize training.
    
    Args:
        sigma: Gaussian kernel sigma for density map generation (default: 8)
        reduction: loss reduction mode ('mean' or 'sum')
    """
    def __init__(self, sigma=8, reduction='mean'):
        super().__init__()
        self.sigma = sigma
        self.reduction = reduction
        # Pre-compute Gaussian kernel
        kernel_size = int(6 * sigma + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.kernel_size = kernel_size
        
    @torch.no_grad()
    def generate_density_map(self, points, h, w, device):
        """
        Generate density map from point annotations.
        
        Args:
            points: [N, 2] point coordinates (x, y)
            h, w: spatial dimensions of the density map
            device: target device
        Returns:
            density_map: [1, 1, h, w] tensor
        """
        density = torch.zeros(1, 1, h, w, device=device)
        
        if len(points) == 0:
            return density
            
        # Place unit impulses at point locations
        for pt in points:
            x, y = int(pt[0].item()), int(pt[1].item())
            if 0 <= x < w and 0 <= y < h:
                density[0, 0, y, x] += 1.0
        
        # Smooth with Gaussian kernel
        if density.sum() > 0:
            # Create Gaussian kernel
            ks = self.kernel_size
            pad = ks // 2
            coords = torch.arange(ks, dtype=torch.float32, device=device) - pad
            g = torch.exp(-coords**2 / (2 * self.sigma**2))
            kernel_2d = g.unsqueeze(0) * g.unsqueeze(1)
            kernel_2d = kernel_2d / kernel_2d.sum()
            kernel_2d = kernel_2d.unsqueeze(0).unsqueeze(0)  # [1,1,ks,ks]
            
            density = F.pad(density, [pad, pad, pad, pad], mode='reflect')
            density = F.conv2d(density, kernel_2d)
        
        return density

    def forward(self, pred_density, target_points_list, feat_h, feat_w):
        """
        Args:
            pred_density: [B, 1, H, W] predicted density map
            target_points_list: list of [N_i, 2] ground truth points per image
            feat_h, feat_w: feature map spatial size for density map generation
        Returns:
            scalar density loss
        """
        device = pred_density.device
        batch_loss = 0.0
        
        for i, points in enumerate(target_points_list):
            # Scale points to feature map resolution
            # Points are in original image coordinates — scale to feat map size
            gt_density = self.generate_density_map(points, feat_h, feat_w, device)
            pred_i = pred_density[i:i+1]
            
            # Resize prediction to match GT density if needed
            if pred_i.shape[2:] != gt_density.shape[2:]:
                pred_i = F.interpolate(pred_i, size=gt_density.shape[2:],
                                       mode='bilinear', align_corners=False)
            
            batch_loss += F.mse_loss(pred_i, gt_density, reduction=self.reduction)
        
        return batch_loss / max(len(target_points_list), 1)


# ---------------------------------------------------------------------------
# Loss Composer — combines multiple losses
# ---------------------------------------------------------------------------
class LossComposer(nn.Module):
    """
    Combines multiple loss functions with configurable weights.
    
    Example:
        composer = LossComposer()
        composer.add_loss('ce', ce_loss_fn, weight=1.0)
        composer.add_loss('point', point_loss_fn, weight=0.0002)
    """
    def __init__(self):
        super().__init__()
        self.loss_fns = nn.ModuleDict()
        self.loss_weights = {}

    def add_loss(self, name, loss_fn, weight=1.0):
        """Register a loss function with its weight."""
        self.loss_fns[name] = loss_fn
        self.loss_weights[name] = weight

    def forward(self, loss_inputs):
        """
        Args:
            loss_inputs: dict mapping loss_name -> (args, kwargs) for each loss fn
        Returns:
            total_loss: weighted sum of all losses
            loss_dict: individual loss values
        """
        loss_dict = {}
        total_loss = 0.0
        
        for name, loss_fn in self.loss_fns.items():
            if name in loss_inputs:
                args, kwargs = loss_inputs[name]
                loss_val = loss_fn(*args, **kwargs)
                loss_dict[name] = loss_val
                total_loss = total_loss + self.loss_weights.get(name, 1.0) * loss_val
        
        loss_dict['total'] = total_loss
        return total_loss, loss_dict
