"""segunet — compact U-Net semantic segmentation for defect/lesion masks.

Public API for generating synthetic image+mask data, building a compact
U-Net, training it with a BCE+Dice loss, and evaluating with Dice/IoU
against an intensity-threshold baseline.
"""

from .baseline import threshold_baseline
from .data import SegDataset, generate_sample, make_datasets
from .infer import predict_mask, save_overlay
from .losses import BCEDiceLoss, dice_loss
from .metrics import dice_coefficient, iou, pixel_accuracy, threshold_logits
from .model import UNet
from .train import train_model

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SegDataset",
    "generate_sample",
    "make_datasets",
    "UNet",
    "dice_loss",
    "BCEDiceLoss",
    "dice_coefficient",
    "iou",
    "pixel_accuracy",
    "threshold_logits",
    "train_model",
    "threshold_baseline",
    "predict_mask",
    "save_overlay",
]
