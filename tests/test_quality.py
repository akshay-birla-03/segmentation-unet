"""Real quality bar: the trained U-Net must be genuinely good and clearly
beat the intensity-threshold baseline. This is the headline integration test.
"""

import torch

from segunet.baseline import threshold_baseline
from segunet.data import make_datasets
from segunet.train import train_model


def test_unet_meets_quality_bar_and_beats_baseline():
    torch.set_num_threads(4)
    train, val = make_datasets(n_train=48, n_val=16, size=64, seed=0)

    result = train_model(
        train_ds=train, val_ds=val, epochs=10, base_channels=16, depth=2, seed=0
    )
    base = threshold_baseline(val)

    # Absolute quality bar.
    assert result.val_dice >= 0.75, f"U-Net Dice too low: {result.val_dice:.4f}"
    assert result.val_iou >= 0.60, f"U-Net IoU too low: {result.val_iou:.4f}"

    # Must clearly beat the baseline (dual-polarity defects defeat a single
    # global intensity threshold).
    assert result.val_dice > base["dice"] + 0.20, (
        f"margin too small: unet={result.val_dice:.4f} base={base['dice']:.4f}"
    )
