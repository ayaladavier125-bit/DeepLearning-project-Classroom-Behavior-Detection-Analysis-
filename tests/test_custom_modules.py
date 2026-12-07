"""自定义注意力模块（EMA/CBAM）、小目标下采样模块（SPDConv）与 3 份改进模型 YAML 单元测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from ultralytics import YOLO

from src.models.attention import CBAM, EMA
from src.models.blocks import SPDConv
from src.models.registry import is_registered, register_custom_modules

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("channels", [64, 128, 256])
def test_ema_and_cbam_forward_and_backward(channels: int) -> None:
    """验证 EMA 与 CBAM 前向输出形状保持不变、无 NaN 且梯度可反传。"""
    x = torch.randn(2, channels, 32, 32, requires_grad=True)
    for mod in (EMA(channels, factor=8), CBAM(channels)):
        y = mod(x)
        assert y.shape == x.shape
        assert not torch.isnan(y).any()
        y.sum().backward()


@pytest.mark.parametrize("hw", [(32, 32), (33, 31)])
def test_spdconv_preserves_channels_and_halves_spatial(hw: tuple[int, int]) -> None:
    """验证 SPDConv 在偶数及奇数分辨率下均保持通道不变并实现无损 2 倍下采样。"""
    h, w = hw
    x = torch.randn(2, 128, h, w, requires_grad=True)
    mod = SPDConv(128, kernel_size=3)
    y = mod(x)
    assert y.shape == (2, 128, (h + h % 2) // 2, (w + w % 2) // 2)
    assert not torch.isnan(y).any()
    y.sum().backward()


@pytest.mark.parametrize(
    "yaml_rel",
    [
        "configs/models/yolo11s_ema.yaml",
        "configs/models/yolo11s_p2.yaml",
        "configs/models/yolo11s_scb_final.yaml",
    ],
)
def test_custom_yolo_yaml_models_build_and_forward(yaml_rel: str) -> None:
    """验证全部 3 份方案 A 改进模型 YAML 均可被 Ultralytics 实例化并完成前向传播。"""
    register_custom_modules()
    assert is_registered()

    yaml_path = PROJECT_ROOT / yaml_rel
    assert yaml_path.exists()

    model = YOLO(str(yaml_path))
    model.model.eval()
    dummy = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        out = model.model(dummy)
    assert out is not None
