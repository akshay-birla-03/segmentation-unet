"""A compact U-Net for single-channel semantic segmentation.

Encoder-decoder with skip connections. The encoder halves spatial
resolution while doubling channels; the decoder upsamples and concatenates
the matching encoder feature map (the skip connection) so fine spatial
detail lost to pooling is recovered for precise per-pixel localisation.

Channel counts are intentionally small so the network trains quickly on CPU.
"""

from __future__ import annotations

import torch
from torch import nn


class DoubleConv(nn.Module):
    """(conv 3x3 -> BN -> ReLU) x 2, preserving spatial size."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    """Downscale with maxpool then DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    """Upscale, concatenate the skip connection, then DoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Guard against odd sizes: pad to match the skip tensor if needed.
        if x.shape[-2:] != skip.shape[-2:]:
            diff_y = skip.shape[-2] - x.shape[-2]
            diff_x = skip.shape[-1] - x.shape[-1]
            x = nn.functional.pad(
                x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2]
            )
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Compact U-Net.

    Args:
        in_channels: input image channels (1 for grayscale).
        out_channels: output logit channels (1 for binary segmentation).
        base_channels: channel width of the first encoder block.
        depth: number of downsampling stages (2 keeps it shallow/fast).
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 16,
        depth: int = 2,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        self.depth = depth

        self.inc = DoubleConv(in_channels, base_channels)

        self.downs = nn.ModuleList()
        chs = [base_channels]
        for i in range(depth):
            in_ch = base_channels * (2 ** i)
            out_ch = base_channels * (2 ** (i + 1))
            self.downs.append(Down(in_ch, out_ch))
            chs.append(out_ch)

        self.ups = nn.ModuleList()
        for i in range(depth, 0, -1):
            in_ch = base_channels * (2 ** i)
            skip_ch = base_channels * (2 ** (i - 1))
            out_ch = skip_ch
            self.ups.append(Up(in_ch, skip_ch, out_ch))

        self.outc = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        x = self.inc(x)
        skips.append(x)
        for down in self.downs:
            x = down(x)
            skips.append(x)
        # skips[-1] is the bottleneck; iterate the rest in reverse as skips.
        for i, up in enumerate(self.ups):
            skip = skips[-(i + 2)]
            x = up(x, skip)
        return self.outc(x)
