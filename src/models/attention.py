"""面向密集课堂场景的轻量级注意力模块（EMA 与 CBAM）。

参考论文:
- EMA: Efficient Multi-Scale Attention Module with Cross-Spatial Learning (ICASSP 2023)
- CBAM: Convolutional Block Attention Module (ECCV 2018)
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EMA(nn.Module):
    """
    高效多尺度注意力模块（Efficient Multi-Scale Attention）。
    通过分组通道重排与跨空间 1x1 / 3x3 双分支交互，在极低参数开销下增强对后排小目标与局部动作区域的聚焦能力。
    """

    def __init__(self, channels: int, factor: int = 8) -> None:
        super().__init__()
        # 自动保证分组数整除输入通道数，避免特殊尺度下报错
        groups = min(factor, channels)
        while groups > 1 and channels % groups != 0:
            groups -= 1
        self.groups = groups
        self.sub_channels = channels // self.groups

        self.softmax = nn.Softmax(dim=-1)
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(self.sub_channels, self.sub_channels)
        self.conv1x1 = nn.Conv2d(self.sub_channels, self.sub_channels, kernel_size=1, stride=1, padding=0)
        self.conv3x3 = nn.Conv2d(self.sub_channels, self.sub_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        group_x = x.reshape(b * self.groups, self.sub_channels, h, w)

        # 坐标注意力分支（水平与垂直一维池化）
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = self.conv1x1(torch.cat([x_h, x_w], dim=2))
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = self.gn(group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid())

        # 局部 3x3 上下文分支
        x2 = self.conv3x3(group_x)

        # 跨空间交互权重矩阵计算
        x11 = self.softmax(self.agp(x1).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x12 = x2.reshape(b * self.groups, self.sub_channels, -1)
        x21 = self.softmax(self.agp(x2).reshape(b * self.groups, -1, 1).permute(0, 2, 1))
        x22 = x1.reshape(b * self.groups, self.sub_channels, -1)

        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(b * self.groups, 1, h, w)
        out = (group_x * weights.sigmoid()).reshape(b, c, h, w)
        return out


class CBAM(nn.Module):
    """
    卷积块注意力模块（Convolutional Block Attention Module）。
    依次执行通道注意力与空间注意力，作为 EMA 的可选对比模块。
    """

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        mid_channels = max(4, channels // reduction)
        # 通道注意力分支
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False),
        )
        # 空间注意力分支
        padding = kernel_size // 2
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 通道注意力
        avg_pool = x.mean(dim=(2, 3), keepdim=True)
        max_pool = x.amax(dim=(2, 3), keepdim=True)
        ch_att = self.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool))
        x = x * ch_att

        # 空间注意力
        spatial_avg = x.mean(dim=1, keepdim=True)
        spatial_max = x.amax(dim=1, keepdim=True)
        sp_att = self.sigmoid(self.spatial_conv(torch.cat([spatial_avg, spatial_max], dim=1)))
        return x * sp_att
