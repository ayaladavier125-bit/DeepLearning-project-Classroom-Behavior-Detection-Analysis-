"""模型 ONNX 导出与本地 Intel CPU 推理加速基准测试模块。"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

from src.models.registry import register_custom_modules


@dataclass
class ExportBenchmarkResult:
    """ONNX 导出及 CPU 加速测速结果。"""

    pt_path: str
    onnx_path: str
    imgsz: int
    pt_avg_ms: float
    pt_fps: float
    onnx_avg_ms: float
    onnx_fps: float
    speedup: float
    onnx_file_mb: float


def export_to_onnx_and_benchmark(
    weights_path: Path,
    output_dir: Optional[Path] = None,
    imgsz: int = 640,
    warmup_runs: int = 3,
    bench_runs: int = 12,
) -> ExportBenchmarkResult:
    """
    将训练好的 PyTorch 权重 (.pt) 导出为 ONNX，并对比本机 CPU 推理速度。
    """
    register_custom_modules()
    weights_path = Path(weights_path).resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"权重文件不存在: {weights_path}")

    pt_model = YOLO(str(weights_path))
    exported_str = pt_model.export(
        format="onnx",
        imgsz=imgsz,
        opset=12,
        simplify=False,
        dynamic=False,
        device="cpu",
    )
    onnx_path = Path(exported_str).resolve()

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        target_onnx = output_dir / onnx_path.name
        if target_onnx.resolve() != onnx_path:
            target_onnx.write_bytes(onnx_path.read_bytes())
            onnx_path = target_onnx.resolve()

    # 构造固定测试输入图像，对比原生 PyTorch CPU 与 ONNXRuntime CPU 推理延迟
    dummy_img = np.random.randint(0, 255, size=(imgsz, imgsz, 3), dtype=np.uint8)

    for _ in range(warmup_runs):
        pt_model.predict(dummy_img, imgsz=imgsz, device="cpu", verbose=False)
    t0 = time.perf_counter()
    for _ in range(bench_runs):
        pt_model.predict(dummy_img, imgsz=imgsz, device="cpu", verbose=False)
    pt_avg_ms = (time.perf_counter() - t0) / bench_runs * 1000.0

    # 使用 ONNXRuntime CPUExecutionProvider 测速（发挥多核 AVX2/VNNI）
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    dummy_tensor = np.random.rand(1, 3, imgsz, imgsz).astype(np.float32)

    for _ in range(warmup_runs):
        session.run(None, {input_name: dummy_tensor})
    t1 = time.perf_counter()
    for _ in range(bench_runs):
        session.run(None, {input_name: dummy_tensor})
    onnx_avg_ms = (time.perf_counter() - t1) / bench_runs * 1000.0

    pt_fps = 1000.0 / max(1e-3, pt_avg_ms)
    onnx_fps = 1000.0 / max(1e-3, onnx_avg_ms)
    speedup = pt_avg_ms / max(1e-3, onnx_avg_ms)
    onnx_mb = onnx_path.stat().st_size / (1024 * 1024)

    return ExportBenchmarkResult(
        pt_path=str(weights_path),
        onnx_path=str(onnx_path),
        imgsz=imgsz,
        pt_avg_ms=round(pt_avg_ms, 2),
        pt_fps=round(pt_fps, 2),
        onnx_avg_ms=round(onnx_avg_ms, 2),
        onnx_fps=round(onnx_fps, 2),
        speedup=round(speedup, 2),
        onnx_file_mb=round(onnx_mb, 2),
    )
