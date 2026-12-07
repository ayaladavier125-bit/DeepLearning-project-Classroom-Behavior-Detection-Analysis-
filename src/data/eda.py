"""SCB3-U 数据体检、异常清洗与 300 DPI 学术论文级 EDA 图表生成模块。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from src.data.ingest import IMAGE_EXTENSIONS, SCB3U_CLASSES, SCB3U_ZH_NAMES
from src.utils_io import imread_unicode

# 无头渲染后端，确保本地与无显示器 SSH 云端服务器均可正常出图
matplotlib.use("Agg")


def configure_chinese_font() -> None:
    """配置 Matplotlib 跨平台中文字体，防止中文标题与标签乱码。"""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "WenQuanYi Micro Hei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


@dataclass
class AuditReport:
    """数据体检与清洗报告结构体。"""

    total_images_scanned: int
    valid_samples: int
    corrupted_images: int
    missing_labels: int
    invalid_boxes_removed: int
    empty_label_images: int
    total_valid_boxes: int
    class_counts: Dict[str, int]
    scale_counts: Dict[str, int]
    scale_ratios: Dict[str, float]
    avg_boxes_per_image: float


def audit_and_clean_dataset(
    images_dir: Path,
    labels_dir: Path,
    report_path: Optional[Path] = None,
    figures_dir: Optional[Path] = None,
    clean_in_place: bool = True,
) -> Tuple[List[Tuple[Path, Path, List[int]]], AuditReport]:
    """
    执行数据集全量体检、异常标注清洗，并自动绘制 300 DPI 学术 EDA 图表。

    返回:
        valid_records: 有效样本列表 [(image_path, label_path, [class_ids...]), ...]
        report: 数据体检汇总报告
    """
    images_dir = Path(images_dir)
    labels_dir = Path(labels_dir)
    all_images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)

    corrupted_images = 0
    missing_labels = 0
    invalid_boxes_removed = 0
    empty_label_images = 0
    total_valid_boxes = 0

    class_counts = {name: 0 for name in SCB3U_CLASSES}
    # COCO 尺度统计（按等效 640x640 输入尺寸下的像素面积划分）
    scale_counts = {"small (<32²)": 0, "medium (32²~96²)": 0, "large (>96²)": 0}
    box_widths: List[float] = []
    box_heights: List[float] = []
    box_centers_x: List[float] = []
    box_centers_y: List[float] = []
    valid_records: List[Tuple[Path, Path, List[int]]] = []

    for img_path in all_images:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            missing_labels += 1
            continue

        img = imread_unicode(img_path)
        if img is None or img.size == 0:
            corrupted_images += 1
            continue

        cleaned_lines: List[str] = []
        sample_cids: List[int] = []
        raw_lines = lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines()

        for line in raw_lines:
            parts = line.strip().split()
            if len(parts) != 5:
                if parts:
                    invalid_boxes_removed += 1
                continue
            try:
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
            except ValueError:
                invalid_boxes_removed += 1
                continue

            if not (0 <= cid < len(SCB3U_CLASSES)):
                invalid_boxes_removed += 1
                continue
            if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.002 <= bw <= 1.0 and 0.002 <= bh <= 1.0):
                invalid_boxes_removed += 1
                continue

            cleaned_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            sample_cids.append(cid)
            class_counts[SCB3U_CLASSES[cid]] += 1
            total_valid_boxes += 1

            # 统一换算到 640x640 标准 YOLO 输入尺寸评估小目标占比
            area_640 = (bw * 640.0) * (bh * 640.0)
            if area_640 < 32.0 * 32.0:
                scale_counts["small (<32²)"] += 1
            elif area_640 <= 96.0 * 96.0:
                scale_counts["medium (32²~96²)"] += 1
            else:
                scale_counts["large (>96²)"] += 1

            box_widths.append(bw)
            box_heights.append(bh)
            box_centers_x.append(xc)
            box_centers_y.append(yc)

        if clean_in_place:
            lbl_path.write_text("\n".join(cleaned_lines) + ("\n" if cleaned_lines else ""), encoding="utf-8")

        if not cleaned_lines:
            empty_label_images += 1

        valid_records.append((img_path, lbl_path, sample_cids))

    denom = max(1, total_valid_boxes)
    scale_ratios = {k: round(v / denom * 100.0, 2) for k, v in scale_counts.items()}
    avg_boxes = round(total_valid_boxes / max(1, len(valid_records)), 2)

    report = AuditReport(
        total_images_scanned=len(all_images),
        valid_samples=len(valid_records),
        corrupted_images=corrupted_images,
        missing_labels=missing_labels,
        invalid_boxes_removed=invalid_boxes_removed,
        empty_label_images=empty_label_images,
        total_valid_boxes=total_valid_boxes,
        class_counts=class_counts,
        scale_counts=scale_counts,
        scale_ratios=scale_ratios,
        avg_boxes_per_image=avg_boxes,
    )

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(asdict(report), ensure_ascii=False, indent=2), encoding="utf-8")

    if figures_dir is not None and total_valid_boxes > 0:
        _plot_eda_figures(
            figures_dir=Path(figures_dir),
            class_counts=class_counts,
            scale_counts=scale_counts,
            box_widths=box_widths,
            box_heights=box_heights,
            box_centers_x=box_centers_x,
            box_centers_y=box_centers_y,
        )

    return valid_records, report


def _plot_eda_figures(
    figures_dir: Path,
    class_counts: Dict[str, int],
    scale_counts: Dict[str, int],
    box_widths: List[float],
    box_heights: List[float],
    box_centers_x: List[float],
    box_centers_y: List[float],
) -> None:
    """绘制 3 张 300 DPI 中文学术规范 EDA 图表。"""
    configure_chinese_font()
    figures_dir.mkdir(parents=True, exist_ok=True)

    palette = ["#10B981", "#38BDF8", "#06B6D4", "#EF4444", "#F59E0B", "#F97316"]

    # 图 1：6 类课堂行为标注数量分布柱状图
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    labels_zh = [f"{SCB3U_ZH_NAMES[k]}\n({k})" for k in SCB3U_CLASSES]
    counts = [class_counts.get(k, 0) for k in SCB3U_CLASSES]
    bars = ax.bar(labels_zh, counts, color=palette, width=0.58, edgecolor="#1E293B", linewidth=0.8)
    total = max(1, sum(counts))
    for bar, cnt in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + total * 0.012,
            f"{cnt}\n({cnt / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_title("SCB3-U 课堂行为各类别标注实例分布统计", fontsize=13, fontweight="bold", pad=14)
    ax.set_ylabel("标注框数量 (Instances)", fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_class_distribution.png", dpi=300)
    plt.close(fig)

    # 图 2：目标尺度分布（COCO 标准饼图 + 相对宽高散点图）
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    s_labels = ["小目标 (<32²)", "中目标 (32²~96²)", "大目标 (>96²)"]
    s_values = [
        scale_counts["small (<32²)"],
        scale_counts["medium (32²~96²)"],
        scale_counts["large (>96²)"],
    ]
    ax1.pie(
        s_values,
        labels=s_labels,
        autopct="%1.1f%%",
        startangle=140,
        colors=["#EF4444", "#38BDF8", "#10B981"],
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
        textprops={"fontsize": 10},
    )
    ax1.set_title("目标尺度占比（等效 640×640 像素）", fontsize=12, fontweight="bold")

    ax2.scatter(box_widths, box_heights, alpha=0.35, s=12, c="#2563EB", edgecolors="none")
    ax2.set_title("边界框归一化宽-高分布特征", fontsize=12, fontweight="bold")
    ax2.set_xlabel("归一化宽度 (w / W)", fontsize=10.5)
    ax2.set_ylabel("归一化高度 (h / H)", fontsize=10.5)
    ax2.set_xlim(0, min(1.0, max(box_widths) * 1.15 + 0.05))
    ax2.set_ylim(0, min(1.0, max(box_heights) * 1.15 + 0.05))
    ax2.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_object_scale_distribution.png", dpi=300)
    plt.close(fig)

    # 图 3：教室视角目标中心点空间分布热力图
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=300)
    hist, xedges, yedges = np.histogram2d(box_centers_x, box_centers_y, bins=24, range=[[0, 1], [0, 1]])
    im = ax.imshow(
        hist.T,
        origin="upper",
        extent=[0, 1, 1, 0],
        cmap="YlOrRd",
        aspect="auto",
    )
    plt.colorbar(im, ax=ax, label="目标出现频次")
    ax.set_title("教室监控视角下学生行为目标空间分布热力图", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("图像归一化水平坐标 (x_center)", fontsize=10.5)
    ax.set_ylabel("图像归一化垂直坐标 (y_center，上方对应教室后排)", fontsize=10.5)
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_spatial_heatmap.png", dpi=300)
    plt.close(fig)
