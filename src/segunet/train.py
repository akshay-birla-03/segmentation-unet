"""Deterministic training loop for the compact U-Net."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import make_datasets
from .losses import BCEDiceLoss
from .metrics import dice_coefficient, iou, threshold_logits
from .model import UNet


def seed_everything(seed: int = 0) -> None:
    """Seed python, numpy and torch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TrainResult:
    """Outputs of a training run."""

    model: UNet
    history: dict[str, list[float]] = field(default_factory=dict)
    val_dice: float = 0.0
    val_iou: float = 0.0


@torch.no_grad()
def evaluate(model: UNet, loader: DataLoader) -> tuple[float, float]:
    """Mean Dice and IoU over a loader using a 0.5 probability threshold."""
    model.eval()
    dices, ious = [], []
    for images, masks in loader:
        logits = model(images)
        preds = threshold_logits(logits, 0.5)
        for j in range(preds.shape[0]):
            dices.append(dice_coefficient(preds[j], masks[j]))
            ious.append(iou(preds[j], masks[j]))
    return float(np.mean(dices)), float(np.mean(ious))


def train_model(
    train_ds=None,
    val_ds=None,
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 1e-3,
    base_channels: int = 16,
    depth: int = 2,
    seed: int = 0,
    verbose: bool = False,
) -> TrainResult:
    """Train the U-Net with BCE+Dice loss and return model + metrics.

    If ``train_ds``/``val_ds`` are None, small default synthetic datasets
    are generated. Fully deterministic given ``seed``.
    """
    seed_everything(seed)
    if train_ds is None or val_ds is None:
        train_ds, val_ds = make_datasets()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = UNet(in_channels=1, out_channels=1, base_channels=base_channels, depth=depth)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history: dict[str, list[float]] = {"loss": [], "val_dice": [], "val_iou": []}
    best_state = None
    best_dice = -1.0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        n = 0
        for images, masks in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * images.shape[0]
            n += images.shape[0]
        epoch_loss /= max(n, 1)

        val_dice, val_iou = evaluate(model, val_loader)
        history["loss"].append(epoch_loss)
        history["val_dice"].append(val_dice)
        history["val_iou"].append(val_iou)
        if val_dice > best_dice:
            best_dice = val_dice
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if verbose:
            print(f"epoch {epoch:02d} loss={epoch_loss:.4f} dice={val_dice:.4f} iou={val_iou:.4f}")

    # Restore the best-performing weights (simple early-stopping by selection).
    if best_state is not None:
        model.load_state_dict(best_state)
    final_dice, final_iou = evaluate(model, val_loader)
    return TrainResult(model=model, history=history, val_dice=final_dice, val_iou=final_iou)
