import numpy as np
import torch

from segunet.data import SegDataset, generate_sample, make_datasets


def test_sample_shapes_and_dtype():
    s = generate_sample(seed=0, size=64)
    assert s.image.shape == (1, 64, 64)
    assert s.mask.shape == (1, 64, 64)
    assert s.image.dtype == torch.float32
    assert s.mask.dtype == torch.float32


def test_mask_is_binary():
    s = generate_sample(seed=3, size=64)
    uniques = torch.unique(s.mask)
    assert set(uniques.tolist()).issubset({0.0, 1.0})


def test_image_in_unit_range():
    s = generate_sample(seed=7, size=64)
    assert float(s.image.min()) >= 0.0
    assert float(s.image.max()) <= 1.0


def test_foreground_fraction_sane():
    # Foreground should exist but not dominate the image.
    fracs = []
    for seed in range(20):
        s = generate_sample(seed=seed, size=64)
        fracs.append(float(s.mask.mean()))
    mean_frac = float(np.mean(fracs))
    assert all(f > 0.0 for f in fracs), "every sample must contain a defect"
    assert 0.01 < mean_frac < 0.5, f"unexpected mean foreground fraction {mean_frac}"


def test_mask_aligns_with_high_contrast_pixels():
    # Defects are painted either much brighter or much darker than the mid-gray
    # background. So mask pixels must have high |intensity - background| contrast.
    for seed in range(10):
        s = generate_sample(seed=seed, size=64, noise=0.0)
        img = s.image.squeeze().numpy()
        m = s.mask.squeeze().numpy() > 0.5
        contrast = np.abs(img[m] - 0.5)
        # The vast majority of defect pixels are far from the background level.
        assert float((contrast > 0.25).mean()) > 0.9


def test_determinism():
    a = generate_sample(seed=42, size=64)
    b = generate_sample(seed=42, size=64)
    assert torch.equal(a.image, b.image)
    assert torch.equal(a.mask, b.mask)


def test_different_seeds_differ():
    a = generate_sample(seed=1, size=64)
    b = generate_sample(seed=2, size=64)
    assert not torch.equal(a.image, b.image)


def test_dataset_len_and_items():
    ds = SegDataset(n=5, size=32)
    assert len(ds) == 5
    img, mask = ds[0]
    assert img.shape == (1, 32, 32)
    assert mask.shape == (1, 32, 32)


def test_make_datasets_disjoint_seeds():
    train, val = make_datasets(n_train=8, n_val=4, size=32)
    assert len(train) == 8
    assert len(val) == 4
    # Train sample 0 and val sample 0 come from different seed ranges.
    assert not torch.equal(train[0][0], val[0][0])
