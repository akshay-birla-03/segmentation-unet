import os
import tempfile

import numpy as np
import torch

from segunet.baseline import otsu_threshold, segment_image, threshold_baseline
from segunet.data import make_datasets
from segunet.infer import predict_mask, save_overlay
from segunet.model import UNet
from segunet.train import train_model


def test_otsu_threshold_bimodal():
    # Clear two-mode distribution: threshold should sit between the modes.
    img = np.concatenate([np.full(500, 0.2), np.full(500, 0.8)]).reshape(-1, 1)
    thr = otsu_threshold(img)
    assert 0.3 < thr < 0.7


def test_segment_image_binary():
    _, val = make_datasets(n_train=2, n_val=2, size=32)
    img, _ = val[0]
    seg = segment_image(img)
    assert set(np.unique(seg).tolist()).issubset({0.0, 1.0})
    assert seg.shape == (32, 32)


def test_baseline_returns_valid_dice_iou():
    _, val = make_datasets(n_train=2, n_val=6, size=32)
    res = threshold_baseline(val)
    assert 0.0 <= res["dice"] <= 1.0
    assert 0.0 <= res["iou"] <= 1.0


def test_predict_mask_shape():
    model = UNet(base_channels=8, depth=2)
    _, val = make_datasets(n_train=2, n_val=2, size=32)
    img, _ = val[0]
    mask = predict_mask(model, img)
    assert mask.shape == (1, 32, 32)
    assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})


def test_save_overlay_does_not_crash():
    _, val = make_datasets(n_train=2, n_val=2, size=32)
    img, gt = val[0]
    model = UNet(base_channels=8, depth=2)
    pred = predict_mask(model, img)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "overlay.png")
        written = save_overlay(img, pred, path, target_mask=gt)
        assert os.path.exists(written)
        assert os.path.getsize(written) > 0


def test_save_overlay_pgm_fallback_path():
    # Requesting a .pgm target exercises the dependency-free writer.
    _, val = make_datasets(n_train=2, n_val=2, size=16)
    img, gt = val[0]
    model = UNet(base_channels=8, depth=2)
    pred = predict_mask(model, img)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "overlay.pgm")
        written = save_overlay(img, pred, path)
        assert os.path.exists(written)
        assert os.path.getsize(written) > 0


def test_training_smoke_history():
    train, val = make_datasets(n_train=8, n_val=4, size=32)
    res = train_model(train_ds=train, val_ds=val, epochs=2, base_channels=8, depth=2)
    assert len(res.history["loss"]) == 2
    assert 0.0 <= res.val_dice <= 1.0
