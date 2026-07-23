# segmentation-unet

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/akshay-birla-03/segmentation-unet/blob/main/notebooks/Run_in_Colab.ipynb)

![U-Net segmentation: input, ground-truth and predicted masks](docs/images/hero.png)

A compact, fully-offline **U-Net** for **semantic segmentation** of defects /
lesions in grayscale imagery, trained and evaluated on **CPU** in seconds.
Given a noisy, textured image, the model predicts a **per-pixel binary mask**
of the defect region — this is genuinely beyond image classification: the
output is a dense mask, not a single label.

The task is deliberately designed so that a naive intensity-threshold baseline
fails: defects appear either **brighter or darker** than the mid-gray
background, so no single global threshold can capture them. The U-Net, which
learns a **local contrast detector** with spatial context, clearly wins.

## Results (measured on this machine)

Default config: 64 train / 24 val images, 64×64, 12 epochs, ~15s on CPU.

| Method                        | Dice   | IoU    |
|-------------------------------|--------|--------|
| Intensity threshold (Otsu)    | 0.287  | 0.247  |
| **Compact U-Net (this repo)** | **0.974** | **0.949** |

The U-Net beats the baseline's Dice by roughly **+0.69**. These numbers are
reproducible via `segunet` (seed 0). The integration test
`tests/test_quality.py` enforces a real bar: U-Net Dice ≥ 0.75 **and** at least
+0.20 Dice over the baseline.

## Why U-Net? Encoder–decoder + skip connections

```
        input 1x64x64
             |
        [DoubleConv]  enc0 -----------------------------+  (skip)
             |                                          |
        [Down] enc1 --------------------------+  (skip) |
             |                                |         |
        [Down] bottleneck                     |         |
             |                                |         |
        [Up] + concat(enc1) <-----------------+         |
             |                                          |
        [Up] + concat(enc0) <---------------------------+
             |
        [1x1 conv] -> logits 1x64x64 -> sigmoid -> mask
```

The **encoder** repeatedly applies `conv-BN-ReLU ×2` then max-pool, halving
spatial resolution while doubling channels. This builds *what* is present but
throws away precise *where* information. The **decoder** upsamples back to full
resolution. On its own, the decoder cannot recover the fine boundaries lost to
pooling — which is exactly what segmentation needs.

**Skip connections** solve this: each decoder stage concatenates the matching
high-resolution encoder feature map before its convolutions. The network thus
combines deep semantic context (from the bottleneck) with crisp spatial detail
(from the skips), giving sharp, well-localised masks. Remove the skips and
boundaries blur badly. This is the core U-Net idea.

## Dice vs IoU, and why Dice *loss*

For binary masks A (prediction) and B (ground truth):

- **Dice** = 2·|A∩B| / (|A| + |B|)
- **IoU (Jaccard)** = |A∩B| / |A∪B|

Both are 1.0 for a perfect match and 0.0 for disjoint masks; they are monotonic
in each other (Dice ≥ IoU always). Dice weights the intersection more, so it is
a slightly more forgiving, commonly-reported segmentation score.

Defects occupy only a small fraction of pixels, so the classes are heavily
imbalanced. A plain pixelwise BCE can be dominated by the easy, abundant
background and happily predict "all background". **Soft Dice loss**
(`1 - Dice` on sigmoid probabilities) is a *ratio* of overlap to area, so it is
largely scale-invariant to how many background pixels exist — it directly
rewards overlapping the defect. We train with a **BCE + Dice** combination:
BCE gives stable per-pixel gradients early on, Dice directly optimises the
overlap metric and handles the imbalance.

## The baseline

`segunet.baseline` implements a model-free **Otsu intensity threshold**: pick
the global intensity threshold that maximises between-class variance, then call
every brighter pixel a defect. This is a legitimate classical segmentation
method and is the reference the U-Net must beat. Because our defects come in
both polarities (bright and dark), a single threshold structurally cannot win —
demonstrating why a learned, context-aware model is needed for real defect /
lesion segmentation.

## Install

```bash
# CPU-only PyTorch (offline-friendly)
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"
```

## Usage

CLI (generate data, train, compare to baseline, save an overlay):

```bash
segunet --epochs 12 --overlay overlay.png
```

Library:

```python
from segunet import make_datasets, train_model, threshold_baseline, predict_mask

train_ds, val_ds = make_datasets(n_train=64, n_val=24, size=64, seed=0)
result = train_model(train_ds=train_ds, val_ds=val_ds, epochs=12, seed=0)
print(result.val_dice, result.val_iou)          # U-Net
print(threshold_baseline(val_ds))                # baseline dict

img, gt = val_ds[0]
mask = predict_mask(result.model, img)           # (1, H, W) binary mask
```

The overlay saver uses Pillow when available (writes a PNG with the predicted
mask in red and missed ground truth outlined in green). If Pillow is absent it
falls back to a dependency-free PGM or a numpy `.npy` dump, so it never
hard-fails. Core dependencies are only `torch` and `numpy`.

## Testing

```bash
python -m pytest -q      # 33 tests, ~25s on CPU
ruff check src tests
```

Tests cover: mask/shape alignment and binary/foreground-fraction sanity,
determinism, U-Net forward shape + differentiability across depths, hand-checked
Dice/IoU values (perfect = 1, disjoint = 0, half-overlap = 0.5 and 1/3),
threshold helper, loss-decreases-over-steps, Otsu + baseline validity, overlay
saving, and the headline quality bar (trained Dice ≥ 0.75 and a clear margin
over the baseline).

## Honesty / scope

The data is **synthetic** — procedurally generated textured backgrounds with
elliptical defects and their exact pixel masks. This keeps the project fully
offline, CPU-fast, and reproducible, and lets tests verify masks against the
drawn shapes. The *pipeline* (Dataset → U-Net → BCE+Dice → Dice/IoU eval →
overlay) is exactly what you would run on real medical-lesion or
industrial-defect imagery; you would swap `segunet.data` for a real image/mask
loader. The reported numbers are real measurements on this synthetic task, not
projections onto real data.

## License

MIT — see [LICENSE](LICENSE). Author: Akshay GC.
