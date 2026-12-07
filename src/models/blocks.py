"""面向教室后排小目标的细粒度特征保留模块（SPD-Conv）。

参考论文:
- No More Strided Convolutions or Pooling: A New CNN Building Block for Low-Resolution Images and Small Objects (ECML-PKDD 2022)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SPDConv(nn.Module):
    """
    空间到深度无损下采样卷积模块（Space-to-Depth Convolution）。
    用空间切片重组替代 stride=2 跨步卷积，避免教室后排小目标细节在下采样中丢失。
    输入: (B, C, H, W) -> 输出: (B, C, H//2, W//2)（保持通道数不变，天然兼容 YOLO parse_model）。
    """

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels=channels * 4,
            out_channels=channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 若输入高或宽为奇数，先进行右下边缘 1 像素复制填充保证切片形状完全对齐
        h, w = x.shape[2], x.shape[3]
        if h % 2 != 0 or w % 2 != 0:
            x = nn.functional.pad(x, (0, w % 2, 0, h % 2), mode="replicate")

        # 无损空间到深度切片拼接: (B, C, H, W) -> (B, 4C, H/2, W/2)
        spd = torch.cat(
            [
                x[..., 0::2, 0::2],
                x[..., 1::2, 0::2],
                x[..., 0::2, 1::2],
                x[..., 1::2, 1::2],
            ],
            dim=1,
        )
        return self.act(self.bn(self.conv(spd)))
