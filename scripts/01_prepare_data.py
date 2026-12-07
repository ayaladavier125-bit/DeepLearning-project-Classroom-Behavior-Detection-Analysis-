"""
脚本 01：SCB3-U 数据体检清洗、300 DPI 学术 EDA 绘图与防视频帧泄露分层划分入口。

用法:
    python scripts/01_prepare_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.eda import audit_and_clean_dataset
from src.data.split import export_yolo_splits, stratified_group_split


def main() -> None:
    parser = argparse.ArgumentParser(description="SCB3-U 数据清洗、EDA 绘图与防泄露划分")
    parser.add_argument("--normalized-dir", type=Path, default=PROJECT_ROOT / "data/raw/normalized", help="归一化数据目录")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data/processed", help="划分后标准 YOLO 输出目录")
    parser.add_argument("--yaml-path", type=Path, default=PROJECT_ROOT / "configs/scb3u.yaml", help="YOLO 数据集 YAML 输出路径")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "outputs/figures", help="300 DPI EDA 图表输出目录")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "outputs/reports", help="体检与划分报告 JSON 输出目录")
    parser.add_argument("--train-ratio", type=float, default=0.8, help="训练集比例")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例")
    parser.add_argument("--test-ratio", type=float, default=0.1, help="测试集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    images_dir = args.normalized_dir / "images"
    labels_dir = args.normalized_dir / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(
            f"未找到归一化数据目录 ({args.normalized_dir})，请先运行 scripts/00_download_and_ingest.py。"
        )

    print("[步骤 1/2] 正在执行数据体检、异常框清洗并绘制 300 DPI 学术 EDA 图表...")
    valid_records, audit_report = audit_and_clean_dataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        report_path=args.reports_dir / "data_audit.json",
        figures_dir=args.figures_dir,
        clean_in_place=True,
    )
    print(json.dumps(asdict(audit_report), ensure_ascii=False, indent=2))

    print("\n[步骤 2/2] 正在执行防视频帧泄露场景分组分层划分 (train/val/test)...")
    splits = stratified_group_split(
        valid_records,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    split_stats = export_yolo_splits(
        splits=splits,
        processed_dir=args.processed_dir,
        yaml_output_path=args.yaml_path,
        summary_path=args.reports_dir / "split_summary.json",
    )
    print(json.dumps(split_stats, ensure_ascii=False, indent=2))
    print(f"\n[完成] 数据准备完毕！YOLO 配置文件已更新至: {args.yaml_path}")
    print(f"[完成] 300 DPI EDA 图表已导出至: {args.figures_dir}")


if __name__ == "__main__":
    main()
