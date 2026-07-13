"""Inference helpers: predict a mask and save an overlay visualization."""

from __future__ import annotations

import numpy as np
import torch

from .metrics import threshold_logits
from .model import UNet


@torch.no_grad()
def predict_mask(model: UNet, image: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Predict a binary mask for a single image.

    Args:
        model: trained U-Net.
        image: (1, H, W) or (H, W) or (1, 1, H, W) tensor.
        threshold: probability threshold for the positive class.

    Returns:
        Binary mask tensor of shape (1, H, W).
    """
    model.eval()
    x = image
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.dim() == 3:
        x = x.unsqueeze(0)
    logits = model(x)
    mask = threshold_logits(logits, threshold)
    return mask[0]


def _write_pgm(path: str, arr: np.ndarray) -> None:
    """Write a uint8 grayscale array as a binary PGM (P5), no dependencies."""
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    h, w = arr.shape
    with open(path, "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(arr.tobytes())


def save_overlay(image, pred_mask, path: str, target_mask=None) -> str:
    """Save a side-by-side overlay of image, prediction (and optional GT).

    Uses Pillow when available (writes the given path, typically .png). If
    Pillow is missing, falls back to a numpy ``.npy`` dump or a grayscale
    PGM so the function never hard-fails.

    Returns the path actually written.
    """

    def _np(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return np.squeeze(np.asarray(x, dtype=np.float32))

    img = _np(image)
    pred = _np(pred_mask)
    img_u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    h, w = img_u8.shape

    # Build an RGB overlay: base grayscale + red predicted mask.
    rgb = np.stack([img_u8, img_u8, img_u8], axis=-1).astype(np.float32)
    red = np.zeros_like(rgb)
    red[..., 0] = 255.0
    alpha = 0.5
    mask_bool = pred > 0.5
    rgb[mask_bool] = (1 - alpha) * rgb[mask_bool] + alpha * red[mask_bool]
    if target_mask is not None:
        tgt = _np(target_mask) > 0.5
        # Outline ground truth in green where it is not predicted.
        green_only = tgt & (~mask_bool)
        rgb[green_only, 0] = 0.0
        rgb[green_only, 1] = 255.0
        rgb[green_only, 2] = 0.0
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    try:
        from PIL import Image  # noqa: PLC0415

        Image.fromarray(rgb, mode="RGB").save(path)
        return path
    except Exception:
        # Fallback 1: PGM grayscale (luminance of the overlay).
        if path.lower().endswith(".pgm"):
            lum = rgb.mean(axis=-1)
            _write_pgm(path, lum)
            return path
        # Fallback 2: numpy dump of the RGB overlay array.
        npy_path = path
        if not npy_path.lower().endswith(".npy"):
            npy_path = path + ".npy"
        np.save(npy_path, rgb)
        return npy_path
