"""Command-line interface for segunet.

Generates synthetic data, trains the compact U-Net, reports validation
Dice/IoU against the intensity-threshold baseline, and saves an overlay.
"""

from __future__ import annotations

import argparse

import torch

from .baseline import threshold_baseline
from .data import make_datasets
from .infer import predict_mask, save_overlay
from .train import train_model


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="segunet", description=__doc__)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--n-train", type=int, default=64)
    p.add_argument("--n-val", type=int, default=24)
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--base-channels", type=int, default=16)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overlay", type=str, default="overlay.png", help="path for the overlay image")
    p.add_argument("--save-model", type=str, default="", help="optional path to save weights (.pt)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    train_ds, val_ds = make_datasets(
        n_train=args.n_train, n_val=args.n_val, size=args.size, seed=args.seed
    )

    print(f"Training U-Net for {args.epochs} epochs on {len(train_ds)} samples...")
    result = train_model(
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=args.epochs,
        base_channels=args.base_channels,
        depth=args.depth,
        lr=args.lr,
        seed=args.seed,
    )

    base = threshold_baseline(val_ds)

    print("\n=== Validation results ===")
    print(f"U-Net    Dice={result.val_dice:.4f}  IoU={result.val_iou:.4f}")
    print(f"Baseline Dice={base['dice']:.4f}  IoU={base['iou']:.4f}  (intensity threshold, Otsu)")
    margin = result.val_dice - base["dice"]
    print(f"U-Net beats baseline Dice by {margin:+.4f}")

    # Save an overlay for the first validation image.
    image, mask = val_ds[0]
    pred = predict_mask(result.model, image)
    written = save_overlay(image, pred, args.overlay, target_mask=mask)
    print(f"Saved overlay to {written}")

    if args.save_model:
        torch.save(result.model.state_dict(), args.save_model)
        print(f"Saved model weights to {args.save_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
