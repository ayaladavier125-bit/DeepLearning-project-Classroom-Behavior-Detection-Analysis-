"""
脚本 04：方案 A 6 组消融实验汇总与 300 DPI 中文学术对比图表自动导出工具。

功能:
  1. 自动扫描 outputs/runs/*/summary_metrics.json（或 outputs/reports/ablation_summary.csv）。
  2. 导出 300 DPI 学术对比图:
     - ablation_metrics_comparison.png (Precision / Recall / mAP@0.5 / mAP@0.5:0.95 分组对比)
     - per_class_ap50_comparison.png   (主基线 YOLO11s vs 改进 YOLO11s-SCB 的 6 类行为 AP@0.5 细项对比)
     - params_vs_map50_tradeoff.png    (参数量 vs mAP@0.5 效率权衡图)
  3. 生成 Markdown 格式论文实验对比表 outputs/reports/ablation_table.md。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.eda import configure_chinese_font
from src.data.ingest import SCB3U_CLASSES, SCB3U_ZH_NAMES

matplotlib.use("Agg")


def load_experiment_records(runs_dir: Path, fallback_csv: Path | None = None) -> List[dict]:
    """优先从各实验目录读取完整 summary_metrics.json，否则回退读取汇总 CSV。"""
    records: List[dict] = []
    if runs_dir.exists():
        for json_file in sorted(runs_dir.glob("*/summary_metrics.json")):
            try:
                records.append(json.loads(json_file.read_text(encoding="utf-8")))
            except Exception:
                continue

    if not records and fallback_csv is not None and fallback_csv.exists():
        df = pd.read_csv(fallback_csv)
        records = df.to_dict(orient="records")

    return records


def export_markdown_table(records: List[dict], md_path: Path) -> None:
    """导出可直接粘贴至结课论文的 Markdown 消融对比表格（含 val 与独立 test 集指标）。"""
    lines = [
        "# 方案 A：课堂行为检测基线对比与消融实验结果汇总",
        "",
        "| 实验模型 | EMA | P2/SPD | 课堂增强 | Params (M) | Val P | Val R | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in records:
        ema = "✓" if r.get("has_ema") else "—"
        p2 = "✓" if r.get("has_p2_spd") else "—"
        aug = "✓" if r.get("use_classroom_aug") else "—"
        t_m50 = f"{float(r['test_map50']) * 100:.2f}%" if r.get("test_map50") not in (None, "") else "—"
        t_m95 = f"{float(r['test_map50_95']) * 100:.2f}%" if r.get("test_map50_95") not in (None, "") else "—"
        lines.append(
            f"| {r.get('display_name', r.get('exp_id'))} | {ema} | {p2} | {aug} | "
            f"{float(r.get('params_m', 0)):.2f} | "
            f"{float(r.get('precision', 0)) * 100:.2f}% | "
            f"{float(r.get('recall', 0)) * 100:.2f}% | "
            f"{float(r.get('map50', 0)) * 100:.2f}% | "
            f"{float(r.get('map50_95', 0)) * 100:.2f}% | "
            f"{t_m50} | {t_m95} |"
        )
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_ablation_figures(records: List[dict], figures_dir: Path) -> None:
    """生成 300 DPI 中文论文级消融实验可视化图表。"""
    if not records:
        return
    configure_chinese_font()
    figures_dir.mkdir(parents=True, exist_ok=True)

    names = [r.get("display_name", r.get("exp_id", "")).replace("Exp-", "E") for r in records]
    x = np.arange(len(names))
    width = 0.2

    # 1. 四项核心指标分组柱状图
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=300)
    metrics_cfg = [
        ("precision", "Precision (%)", "#38BDF8", -1.5 * width),
        ("recall", "Recall (%)", "#10B981", -0.5 * width),
        ("map50", "mAP@0.5 (%)", "#6366F1", 0.5 * width),
        ("map50_95", "mAP@0.5:0.95 (%)", "#F59E0B", 1.5 * width),
    ]
    for key, label, color, offset in metrics_cfg:
        vals = [float(r.get(key, 0.0)) * 100.0 for r in records]
        bars = ax.bar(x + offset, vals, width=width, label=label, color=color, edgecolor="#1E293B", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9.5)
    ax.set_ylabel("指标百分比 (%)", fontsize=11)
    ax.set_title("方案 A：基线模型对比与消融实验核心检测指标汇总", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylim(0, max(100.0, max([float(r.get("map50", 0)) * 100 for r in records] + [20]) * 1.18))
    ax.legend(frameon=False, ncol=4, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(figures_dir / "ablation_metrics_comparison.png", dpi=300)
    plt.close(fig)

    # 2. 参数量 vs mAP@0.5 权衡散点图
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
    params = [float(r.get("params_m", 0.0)) for r in records]
    map50s = [float(r.get("map50", 0.0)) * 100.0 for r in records]
    base_palette = ["#94A3B8", "#38BDF8", "#06B6D4", "#F59E0B", "#8B5CF6", "#EC4899", "#10B981"]
    colors = [base_palette[i % len(base_palette)] for i in range(len(records))]
    ax.scatter(params, map50s, s=160, c=colors, edgecolors="#0F172A", linewidth=1.2, zorder=3)
    for px, py, nm in zip(params, map50s, names):
        ax.annotate(nm, (px, py), textcoords="offset points", xytext=(6, 6), fontsize=8.5)
    ax.set_xlabel("模型参数量 Params (M)", fontsize=11)
    ax.set_ylabel("mAP@0.5 (%)", fontsize=11)
    ax.set_title("各消融模型参数量与检测精度权衡分析", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(figures_dir / "params_vs_map50_tradeoff.png", dpi=300)
    plt.close(fig)

    # 3. 若存在基线与最终模型的 per_class_ap50，绘制 6 类细项对比图
    by_id: Dict[str, dict] = {r.get("exp_id", ""): r for r in records}
    base_rec = by_id.get("exp1_yolov8s") or by_id.get("exp2_yolo11s")
    final_rec = by_id.get("exp7_yolo11s_ema_hr960") or by_id.get("exp6_yolo11s_scb_final")
    if base_rec and final_rec and base_rec.get("per_class_ap50") and final_rec.get("per_class_ap50"):
        fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
        cx = np.arange(len(SCB3U_CLASSES))
        base_vals = [float(base_rec["per_class_ap50"].get(c, 0.0)) * 100.0 for c in SCB3U_CLASSES]
        final_vals = [float(final_rec["per_class_ap50"].get(c, 0.0)) * 100.0 for c in SCB3U_CLASSES]
        w = 0.34
        ax.bar(cx - w / 2, base_vals, width=w, label=str(base_rec.get("display_name", "基线模型")), color="#64748B")
        ax.bar(cx + w / 2, final_vals, width=w, label=str(final_rec.get("display_name", "最终优胜模型")), color="#10B981")
        ax.set_xticks(cx)
        ax.set_xticklabels([f"{SCB3U_ZH_NAMES[c]}\n({c})" for c in SCB3U_CLASSES], fontsize=9.5)
        ax.set_ylabel("AP@0.5 (%)", fontsize=11)
        ax.set_title("主基线与最终改进模型在 6 类课堂行为上的 AP@0.5 细项对比", fontsize=12.5, fontweight="bold")
        ax.legend(frameon=False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        plt.tight_layout()
        fig.savefig(figures_dir / "per_class_ap50_comparison.png", dpi=300)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成方案 A 消融实验对比表与 300 DPI 学术图表")
    parser.add_argument("--runs-dir", type=Path, default=PROJECT_ROOT / "outputs/runs", help="训练运行目录")
    parser.add_argument("--fallback-csv", type=Path, default=PROJECT_ROOT / "outputs/reports/ablation_summary.csv", help="备选 CSV 路径")
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "outputs/figures", help="图表输出目录")
    parser.add_argument("--table-path", type=Path, default=PROJECT_ROOT / "outputs/reports/ablation_table.md", help="Markdown 表格输出路径")
    args = parser.parse_args()

    records = load_experiment_records(args.runs_dir, args.fallback_csv)
    if not records:
        print(f"[提示] 在 {args.runs_dir} 与 {args.fallback_csv} 中均未检测到实验记录，请先完成训练。")
        return

    export_markdown_table(records, args.table_path)
    plot_ablation_figures(records, args.figures_dir)
    print(f"[完成] 已导出 {len(records)} 组消融实验对比表 -> {args.table_path}")
    print(f"[完成] 已导出 300 DPI 对比图表 -> {args.figures_dir}")


if __name__ == "__main__":
    main()
