"""
脚本 02：方案 A 完整 6 组基线对比与消融实验统一训练入口。

支持两种运行模式:
  1. 本地 CPU 极速烟雾验证模式（验证全部 6 组模型结构与训练/验证管线零报错）:
     python scripts/02_train_experiment.py --all --smoke-test

  2. 云端 GPU 全量 100 Epochs 正式训练模式（由 scripts/03_remote_ssh_train.py 自动调用）:
     python scripts/02_train_experiment.py --all --epochs 100 --batch 16 --imgsz 640 --device 0 --skip-done
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.registry import register_custom_modules


@dataclass(frozen=True)
class ExperimentSpec:
    """单组消融/基线实验规范定义。"""

    exp_id: str
    display_name: str
    model_cfg: str
    pretrained_weights: str | None
    use_classroom_aug: bool
    has_ema: bool
    has_p2_spd: bool


# 方案 A 完整 6 组对比与消融实验注册表
EXPERIMENT_REGISTRY: Dict[str, ExperimentSpec] = {
    "exp1_yolov8s": ExperimentSpec(
        exp_id="exp1_yolov8s",
        display_name="Exp-1: YOLOv8s (横向基线)",
        model_cfg="yolov8s.yaml",
        pretrained_weights="yolov8s.pt",
        use_classroom_aug=False,
        has_ema=False,
        has_p2_spd=False,
    ),
    "exp2_yolo11s": ExperimentSpec(
        exp_id="exp2_yolo11s",
        display_name="Exp-2: YOLO11s (主基线)",
        model_cfg="yolo11s.yaml",
        pretrained_weights="yolo11s.pt",
        use_classroom_aug=False,
        has_ema=False,
        has_p2_spd=False,
    ),
    "exp3_yolo11s_ema": ExperimentSpec(
        exp_id="exp3_yolo11s_ema",
        display_name="Exp-3: YOLO11s + EMA",
        model_cfg=str(PROJECT_ROOT / "configs/models/yolo11s_ema.yaml"),
        pretrained_weights="yolo11s.pt",
        use_classroom_aug=False,
        has_ema=True,
        has_p2_spd=False,
    ),
    "exp4_yolo11s_p2": ExperimentSpec(
        exp_id="exp4_yolo11s_p2",
        display_name="Exp-4: YOLO11s + P2/SPD",
        model_cfg=str(PROJECT_ROOT / "configs/models/yolo11s_p2.yaml"),
        pretrained_weights="yolo11s.pt",
        use_classroom_aug=False,
        has_ema=False,
        has_p2_spd=True,
    ),
    "exp5_yolo11s_ema_p2": ExperimentSpec(
        exp_id="exp5_yolo11s_ema_p2",
        display_name="Exp-5: YOLO11s + EMA + P2/SPD",
        model_cfg=str(PROJECT_ROOT / "configs/models/yolo11s_scb_final.yaml"),
        pretrained_weights="yolo11s.pt",
        use_classroom_aug=False,
        has_ema=True,
        has_p2_spd=True,
    ),
    "exp6_yolo11s_scb_final": ExperimentSpec(
        exp_id="exp6_yolo11s_scb_final",
        display_name="Exp-6: YOLO11s-SCB (640全改进)",
        model_cfg=str(PROJECT_ROOT / "configs/models/yolo11s_scb_final.yaml"),
        pretrained_weights="yolo11s.pt",
        use_classroom_aug=True,
        has_ema=True,
        has_p2_spd=True,
    ),
    "exp7_yolo11s_ema_hr960": ExperimentSpec(
        exp_id="exp7_yolo11s_ema_hr960",
        display_name="Exp-7: YOLO11s-EMA-HR960 (最终优胜)",
        model_cfg=str(PROJECT_ROOT / "configs/models/yolo11s_ema.yaml"),
        pretrained_weights=str(PROJECT_ROOT / "outputs/runs/exp2_yolo11s/weights/best.pt"),
        use_classroom_aug=True,
        has_ema=True,
        has_p2_spd=False,
    ),
}


def build_model_for_spec(spec: ExperimentSpec, load_pretrained: bool = True) -> YOLO:
    """根据实验定义构建 YOLO 模型，并按需迁移加载匹配层的预训练权重。"""
    register_custom_modules()
    model = YOLO(spec.model_cfg)
    if load_pretrained and spec.pretrained_weights:
        try:
            model.load(spec.pretrained_weights)
        except Exception as exc:
            print(f"[提示] {spec.exp_id} 预训练权重迁移加载失败（将从随机初始化继续）: {exc}")
    return model


def run_single_experiment(
    spec: ExperimentSpec,
    data_yaml: Path,
    project_dir: Path,
    epochs: int,
    batch: int,
    imgsz: int,
    device: str,
    workers: int,
    smoke_test: bool = False,
    skip_done: bool = False,
) -> dict:
    """运行单组实验并提取核心精度与复杂度指标。"""
    run_dir = project_dir / spec.exp_id
    metrics_json = run_dir / "summary_metrics.json"
    if skip_done and metrics_json.exists():
        print(f"[跳过] 已存在完成记录: {spec.exp_id} ({metrics_json})")
        return json.loads(metrics_json.read_text(encoding="utf-8"))

    print("\n" + "=" * 76)
    print(f"  开始训练: {spec.display_name} | epochs={epochs}, imgsz={imgsz}, batch={batch}, device={device}")
    print("=" * 76)

    # 烟雾测试默认跳过大文件外网预训练权重下载，确保离线/纯 CPU 秒级跑通
    model = build_model_for_spec(spec, load_pretrained=(not smoke_test))

    # 统计参数量（M）
    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6

    # 课堂场景先验增强配置：严格禁用 flipud=0.0 保护姿态重力方向
    train_kwargs = {
        "data": str(data_yaml.resolve()),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "workers": workers,
        "project": str(project_dir.resolve()),
        "name": spec.exp_id,
        "exist_ok": True,
        "seed": 42,
        "flipud": 0.0,
        "fliplr": 0.5,
        "cos_lr": True,
        "patience": 25,
        "plots": not smoke_test,
        "verbose": True,
    }

    if spec.use_classroom_aug:
        # Exp-6 课堂先验增强与调优：增强小样本（玩手机）与密集遮挡泛化
        train_kwargs.update(
            {
                "mosaic": 1.0,
                "close_mosaic": min(15, max(1, epochs // 5)),
                "copy_paste": 0.15,
                "mixup": 0.10,
                "hsv_h": 0.015,
                "hsv_s": 0.5,
                "hsv_v": 0.35,
                "lr0": 0.008,
            }
        )
    else:
        train_kwargs.update(
            {
                "mosaic": 0.0 if smoke_test else 1.0,
                "close_mosaic": 0 if smoke_test else 10,
                "copy_paste": 0.0,
                "mixup": 0.0,
            }
        )

    t0 = time.perf_counter()
    results = model.train(**train_kwargs)
    elapsed_sec = time.perf_counter() - t0

    box_metrics = getattr(results, "box", None)
    precision = float(getattr(box_metrics, "mp", 0.0)) if box_metrics is not None else 0.0
    recall = float(getattr(box_metrics, "mr", 0.0)) if box_metrics is not None else 0.0
    map50 = float(getattr(box_metrics, "map50", 0.0)) if box_metrics is not None else 0.0
    map50_95 = float(getattr(box_metrics, "map", 0.0)) if box_metrics is not None else 0.0

    per_class_ap50 = {}
    if box_metrics is not None and hasattr(box_metrics, "ap50"):
        ap50_arr = list(box_metrics.ap50)
        names = getattr(results, "names", {})
        for idx, val in enumerate(ap50_arr):
            cls_name = names.get(idx, str(idx)) if isinstance(names, dict) else str(idx)
            per_class_ap50[cls_name] = round(float(val), 4)

    summary = {
        "exp_id": spec.exp_id,
        "display_name": spec.display_name,
        "has_ema": spec.has_ema,
        "has_p2_spd": spec.has_p2_spd,
        "use_classroom_aug": spec.use_classroom_aug,
        "params_m": round(params_m, 2),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "map50": round(map50, 4),
        "map50_95": round(map50_95, 4),
        "train_time_sec": round(elapsed_sec, 1),
        "best_weights": str((run_dir / "weights" / "best.pt").resolve()),
        "per_class_ap50": per_class_ap50,
        "smoke_test": smoke_test,
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def save_ablation_csv(rows: List[dict], csv_path: Path) -> None:
    """将多组实验结果保存为标准消融对比 CSV 表格。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "exp_id",
        "display_name",
        "has_ema",
        "has_p2_spd",
        "use_classroom_aug",
        "params_m",
        "precision",
        "recall",
        "map50",
        "map50_95",
        "train_time_sec",
        "best_weights",
        "smoke_test",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="方案 A 6 组 YOLO 基线对比与消融实验训练脚本")
    parser.add_argument("--exp", nargs="+", choices=list(EXPERIMENT_REGISTRY.keys()), help="指定运行的实验 ID 列表")
    parser.add_argument("--all", action="store_true", help="依次运行全部 6 组实验")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "configs/scb3u.yaml", help="YOLO 数据集 YAML")
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "outputs/runs", help="训练产物输出目录")
    parser.add_argument("--epochs", type=int, default=100, help="训练轮数（默认 100）")
    parser.add_argument("--batch", type=int, default=16, help="批大小（默认 16）")
    parser.add_argument("--imgsz", type=int, default=640, help="输入分辨率（默认 640）")
    parser.add_argument("--device", type=str, default="auto", help="训练设备（auto / cpu / 0）")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader 进程数")
    parser.add_argument("--smoke-test", action="store_true", help="本地 CPU 极速烟雾验证模式（epochs=1, imgsz=256, batch=4）")
    parser.add_argument("--skip-done", action="store_true", help="跳过已完成（含 summary_metrics.json）的实验")
    args = parser.parse_args()

    selected_ids = list(EXPERIMENT_REGISTRY.keys()) if args.all else (args.exp or ["exp6_yolo11s_scb_final"])

    device = args.device
    if device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"

    epochs = 1 if args.smoke_test else args.epochs
    imgsz = 256 if args.smoke_test else args.imgsz
    batch = 4 if args.smoke_test else args.batch
    workers = 0 if (args.smoke_test or device == "cpu") else args.workers
    project_dir = (PROJECT_ROOT / "outputs/smoke_runs") if args.smoke_test else args.project

    summaries: List[dict] = []
    for exp_id in selected_ids:
        spec = EXPERIMENT_REGISTRY[exp_id]
        summary = run_single_experiment(
            spec=spec,
            data_yaml=args.data,
            project_dir=project_dir,
            epochs=epochs,
            batch=batch,
            imgsz=imgsz,
            device=device,
            workers=workers,
            smoke_test=args.smoke_test,
            skip_done=args.skip_done,
        )
        summaries.append(summary)

    csv_name = "smoke_ablation_summary.csv" if args.smoke_test else "ablation_summary.csv"
    csv_path = PROJECT_ROOT / "outputs/reports" / csv_name
    save_ablation_csv(summaries, csv_path)
    print(f"\n[完成] 全部所选实验已结束，汇总表已保存至: {csv_path}")


if __name__ == "__main__":
    main()
