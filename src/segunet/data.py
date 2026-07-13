"""Synthetic image + segmentation mask generator.

Each sample is a single-channel grayscale image (1 x H x W) with a noisy,
gently textured background and 1-3 bright elliptical "defects/lesions" as
the foreground. The exact pixels covered by the drawn ellipses form the
binary ground-truth mask, so tests can verify mask/shape alignment.

Everything is deterministic given a seed and pure numpy/torch (no Pillow).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

# Intensity constants (images normalised to roughly [0, 1]).
# Background sits in the middle; defects are either much brighter OR much
# darker. Because both polarities appear, no single global intensity
# threshold can capture every defect -- which is exactly why the learned
# U-Net (a local contrast detector) beats an Otsu-style baseline.
_BG_LEVEL = 0.5
_FG_BRIGHT = 0.9
_FG_DARK = 0.1


@dataclass
class Sample:
    """A single generated example."""

    image: torch.Tensor  # float32, shape (1, H, W)
    mask: torch.Tensor  # float32 {0., 1.}, shape (1, H, W)


def _textured_background(rng: np.random.Generator, size: int) -> np.ndarray:
    """A smooth low-frequency texture plus fine noise, centred near _BG_LEVEL."""
    # Low-frequency component: sum of a few random sinusoids.
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    ys /= size
    xs /= size
    field = np.zeros((size, size), dtype=np.float64)
    for _ in range(3):
        fx, fy = rng.uniform(1.0, 4.0, size=2)
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.02, 0.06)
        field += amp * np.sin(2 * np.pi * (fx * xs + fy * ys) + phase)
    field += rng.normal(0.0, 0.04, size=(size, size))
    return _BG_LEVEL + field


def _draw_ellipse(
    mask: np.ndarray,
    cy: float,
    cx: float,
    ry: float,
    rx: float,
    angle: float,
) -> None:
    """Set mask pixels inside the rotated ellipse to 1 (in place)."""
    size = mask.shape[0]
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
    dy = ys - cy
    dx = xs - cx
    ct = np.cos(angle)
    st = np.sin(angle)
    # Rotate the coordinate frame into the ellipse's axes.
    u = dx * ct + dy * st
    v = -dx * st + dy * ct
    inside = (u / rx) ** 2 + (v / ry) ** 2 <= 1.0
    mask[inside] = 1.0


def generate_sample(
    seed: int,
    size: int = 64,
    min_blobs: int = 1,
    max_blobs: int = 3,
    noise: float = 0.05,
) -> Sample:
    """Generate one deterministic (image, mask) pair.

    Args:
        seed: RNG seed; identical seeds yield identical samples.
        size: image height and width (square).
        min_blobs / max_blobs: inclusive range for number of ellipses.
        noise: extra gaussian noise std added on top of the texture.

    Returns:
        Sample with image (1, size, size) and binary mask (1, size, size).
    """
    rng = np.random.default_rng(seed)
    img = _textured_background(rng, size)
    mask = np.zeros((size, size), dtype=np.float64)

    n_blobs = int(rng.integers(min_blobs, max_blobs + 1))
    for _ in range(n_blobs):
        cy = rng.uniform(0.25 * size, 0.75 * size)
        cx = rng.uniform(0.25 * size, 0.75 * size)
        ry = rng.uniform(0.08 * size, 0.18 * size)
        rx = rng.uniform(0.08 * size, 0.18 * size)
        angle = rng.uniform(0, np.pi)
        blob = np.zeros_like(mask)
        _draw_ellipse(blob, cy, cx, ry, rx, angle)
        # Random polarity: this defect is either bright or dark.
        level = _FG_BRIGHT if rng.random() < 0.5 else _FG_DARK
        img = np.where(blob > 0.5, level, img)
        mask = np.maximum(mask, blob)
    # Sensor-style noise everywhere (keeps the task non-trivial).
    img = img + rng.normal(0.0, noise, size=(size, size))
    img = np.clip(img, 0.0, 1.0)

    image_t = torch.from_numpy(img.astype(np.float32)).unsqueeze(0)
    mask_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
    return Sample(image=image_t, mask=mask_t)


class SegDataset(Dataset):
    """In-memory dataset of synthetic segmentation samples.

    Samples are generated eagerly from a deterministic seed range so the
    dataset is fully reproducible and cheap to iterate on CPU.
    """

    def __init__(
        self,
        n: int,
        size: int = 64,
        base_seed: int = 0,
        min_blobs: int = 1,
        max_blobs: int = 3,
        noise: float = 0.05,
    ) -> None:
        self.size = size
        self._images: list[torch.Tensor] = []
        self._masks: list[torch.Tensor] = []
        for i in range(n):
            s = generate_sample(
                seed=base_seed + i,
                size=size,
                min_blobs=min_blobs,
                max_blobs=max_blobs,
                noise=noise,
            )
            self._images.append(s.image)
            self._masks.append(s.mask)

    def __len__(self) -> int:
        return len(self._images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._images[idx], self._masks[idx]


def make_datasets(
    n_train: int = 64,
    n_val: int = 24,
    size: int = 64,
    seed: int = 0,
    noise: float = 0.05,
) -> tuple[SegDataset, SegDataset]:
    """Build disjoint train/val datasets with non-overlapping seed ranges."""
    train = SegDataset(
        n=n_train, size=size, base_seed=seed, noise=noise
    )
    val = SegDataset(
        n=n_val, size=size, base_seed=seed + 10_000, noise=noise
    )
    return train, val
