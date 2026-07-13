"""Intensity-threshold segmentation baseline.

A classic, model-free approach: pick a global intensity threshold and call
every pixel brighter than it a "defect". The threshold is chosen with Otsu's
method (maximising between-class variance of the intensity histogram). This
is the reference the learned U-Net must clearly beat.
"""

from __future__ import annotations

import numpy as np
import torch

from .metrics import dice_coefficient, iou


def otsu_threshold(image: np.ndarray, bins: int = 64) -> float:
    """Compute an Otsu intensity threshold for a single image in [0, 1]."""
    flat = image.reshape(-1)
    hist, edges = np.histogram(flat, bins=bins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.5
    prob = hist / total
    centers = (edges[:-1] + edges[1:]) / 2.0

    omega = np.cumsum(prob)
    mu = np.cumsum(prob * centers)
    mu_t = mu[-1]

    denom = omega * (1.0 - omega)
    # Avoid division by zero at the histogram extremes.
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b2 = (mu_t * omega - mu) ** 2 / denom
    sigma_b2 = np.nan_to_num(sigma_b2, nan=0.0, posinf=0.0, neginf=0.0)
    # A perfectly bimodal histogram has an empty valley where between-class
    # variance is constant; pick the centre of that plateau so the threshold
    # lands between the two modes rather than on the lower one.
    max_val = sigma_b2.max()
    idxs = np.where(sigma_b2 >= max_val - 1e-12)[0]
    idx = int(np.median(idxs))
    return float(centers[idx])


def segment_image(image, threshold: float | None = None) -> np.ndarray:
    """Return a binary mask by thresholding image intensity.

    If ``threshold`` is None, Otsu's threshold is computed per image.
    """
    if isinstance(image, torch.Tensor):
        arr = image.detach().cpu().numpy()
    else:
        arr = np.asarray(image, dtype=np.float32)
    arr = np.squeeze(arr)
    thr = otsu_threshold(arr) if threshold is None else threshold
    return (arr >= thr).astype(np.float32)


def threshold_baseline(dataset, threshold: float | None = None) -> dict[str, float]:
    """Evaluate the intensity-threshold baseline over a dataset.

    Args:
        dataset: iterable/indexable yielding (image, mask) tensor pairs.
        threshold: fixed threshold, or None to use per-image Otsu.

    Returns:
        Dict with mean 'dice' and 'iou' across the dataset.
    """
    dices, ious = [], []
    for i in range(len(dataset)):
        image, mask = dataset[i]
        pred = segment_image(image, threshold=threshold)
        target = np.squeeze(
            mask.detach().cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
        )
        dices.append(dice_coefficient(pred, target))
        ious.append(iou(pred, target))
    return {"dice": float(np.mean(dices)), "iou": float(np.mean(ious))}
