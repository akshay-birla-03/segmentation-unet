"""Segmentation losses: soft Dice and a combined BCE + Dice loss.

Soft Dice operates on sigmoid probabilities and is differentiable. Because
Dice is a ratio of overlap to total area, it is largely insensitive to the
large background/foreground class imbalance typical of small defects/lesions,
where a plain pixelwise BCE can be dominated by the easy background.
"""

from __future__ import annotations

import torch
from torch import nn


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice loss = 1 - Dice on sigmoid(logits).

    Args:
        logits: raw model outputs, shape (N, 1, H, W).
        targets: binary ground-truth masks, same shape.
        eps: smoothing constant added to numerator and denominator.

    Returns:
        Scalar tensor in [0, 1].
    """
    probs = torch.sigmoid(logits)
    probs = probs.reshape(probs.shape[0], -1)
    targets = targets.reshape(targets.shape[0], -1)
    intersection = (probs * targets).sum(dim=1)
    denom = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2 * intersection + eps) / (denom + eps)
    return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Weighted sum of BCE-with-logits and soft Dice loss."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce_weight * self.bce(logits, targets) + self.dice_weight * dice_loss(
            logits, targets
        )
