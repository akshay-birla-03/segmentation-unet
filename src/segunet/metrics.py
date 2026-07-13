"""Evaluation metrics for binary segmentation masks.

All metrics operate on hard binary masks. Use ``threshold_logits`` to turn
raw model outputs into a binary prediction first. Inputs may be torch
tensors or numpy arrays; they are handled via torch internally.
"""

from __future__ import annotations

import numpy as np
import torch

ArrayLike = "torch.Tensor | np.ndarray"


def _to_tensor(x) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().float()
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def threshold_logits(logits, threshold: float = 0.5) -> torch.Tensor:
    """Convert raw logits to a binary mask via sigmoid then threshold.

    Returns a float tensor of {0., 1.} with the same shape as ``logits``.
    """
    t = _to_tensor(logits)
    probs = torch.sigmoid(t)
    return (probs >= threshold).float()


def dice_coefficient(pred, target) -> float:
    """Dice = 2|A∩B| / (|A| + |B|) on binary masks.

    If both masks are empty, returns 1.0 (perfect agreement on "no defect").
    """
    p = (_to_tensor(pred) > 0.5).float()
    t = (_to_tensor(target) > 0.5).float()
    inter = (p * t).sum().item()
    denom = p.sum().item() + t.sum().item()
    if denom == 0:
        return 1.0
    return (2.0 * inter) / denom


def iou(pred, target) -> float:
    """Intersection-over-Union (Jaccard) on binary masks.

    If the union is empty (both masks empty), returns 1.0.
    """
    p = (_to_tensor(pred) > 0.5).float()
    t = (_to_tensor(target) > 0.5).float()
    inter = (p * t).sum().item()
    union = p.sum().item() + t.sum().item() - inter
    if union == 0:
        return 1.0
    return inter / union


def pixel_accuracy(pred, target) -> float:
    """Fraction of pixels whose binary prediction matches the target."""
    p = (_to_tensor(pred) > 0.5).float()
    t = (_to_tensor(target) > 0.5).float()
    return (p == t).float().mean().item()
