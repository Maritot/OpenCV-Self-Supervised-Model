"""
Loss functions for off-road semantic segmentation and traversability estimation.
Addresses heavy class imbalance with combined Cross-Entropy and Soft Dice Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Multiclass Soft Dice Loss with ignore index support.
    Smooths gradients and optimizes overlap on rare classes (e.g. mud, puddle, rubble).
    """
    def __init__(self, num_classes: int = 20, smooth: float = 1.0, ignore_index: int = 255):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (B, C, H, W) float tensor
            targets: (B, H, W) int64 tensor
        """
        probs = F.softmax(logits, dim=1)
        valid_mask = targets != self.ignore_index

        # One-hot encode targets
        targets_clamped = targets.clone()
        targets_clamped[~valid_mask] = 0
        targets_onehot = F.one_hot(targets_clamped, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        # Zero out invalid regions in both probs and targets
        valid_mask_exp = valid_mask.unsqueeze(1).expand_as(probs)
        probs_valid = probs * valid_mask_exp
        targets_valid = targets_onehot * valid_mask_exp

        # Compute per-class intersection and union
        dims = (0, 2, 3)
        intersection = torch.sum(probs_valid * targets_valid, dim=dims)
        cardinality = torch.sum(probs_valid + targets_valid, dim=dims)

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - torch.mean(dice_score)


class CombinedSegmentationLoss(nn.Module):
    """
    Hybrid loss: CrossEntropyLoss + lambda_dice * DiceLoss.
    Provides stable cross-entropy gradients early on while penalizing false positives on small objects.
    """
    def __init__(self, num_classes: int = 20, dice_weight: float = 0.5, ignore_index: int = 255):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        loss_ce = self.ce(logits, targets)
        loss_dice = self.dice(logits, targets)
        return loss_ce + self.dice_weight * loss_dice
