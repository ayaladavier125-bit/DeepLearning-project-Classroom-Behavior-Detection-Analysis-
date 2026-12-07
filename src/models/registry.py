"""向 Ultralytics 运行时动态注册自定义模块的非侵入式工具。"""

from __future__ import annotations

import ultralytics.nn.modules as ul_modules
import ultralytics.nn.tasks as ul_tasks

from src.models.attention import CBAM, EMA
from src.models.blocks import SPDConv

CUSTOM_MODULES = {
    "EMA": EMA,
    "CBAM": CBAM,
    "SPDConv": SPDConv,
}

_REGISTERED = False


def register_custom_modules() -> None:
    """
    将自定义模块注入 ultralytics.nn.tasks 与 ultralytics.nn.modules 命名空间。
    确保 YAML 模型构建、训练以及 torch.load 加载自定义权重时均能正确解析，无需改动第三方库源码。
    """
    global _REGISTERED
    for name, cls in CUSTOM_MODULES.items():
        setattr(ul_tasks, name, cls)
        setattr(ul_modules, name, cls)
    _REGISTERED = True


def is_registered() -> bool:
    """检查自定义模块是否已完成注册。"""
    return _REGISTERED
