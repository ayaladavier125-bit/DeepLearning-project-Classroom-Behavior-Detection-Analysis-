"""支持 Windows 中文/Unicode 路径的安全图像读写工具（规避 OpenCV 原生路径编码缺陷）。"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def imread_unicode(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> Optional[np.ndarray]:
    """安全读取任意 Unicode/中文路径图像，替代 cv2.imread。"""
    p = Path(path)
    if not p.exists():
        return None
    try:
        data = np.fromfile(str(p), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def imwrite_unicode(path: str | Path, image: np.ndarray) -> bool:
    """安全写入任意 Unicode/中文路径图像，替代 cv2.imwrite。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix if p.suffix else ".jpg"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        return False
    encoded.tofile(str(p))
    return True
