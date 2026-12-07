"""SCB3-U 数据集多格式解压、结构自适配、类别归一化与合成演示集生成模块。"""

from __future__ import annotations

import json
import random
import shutil
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from src.utils_io import imread_unicode, imwrite_unicode

# SCB3-U 官方 6 类标准定义（固定 ID 顺序）
SCB3U_CLASSES: List[str] = [
    "hand-raising",
    "reading",
    "writing",
    "using phone",
    "bowing the head",
    "leaning over the table",
]

SCB3U_ZH_NAMES: Dict[str, str] = {
    "hand-raising": "举手",
    "reading": "阅读",
    "writing": "书写",
    "using phone": "玩手机",
    "bowing the head": "低头",
    "leaning over the table": "趴桌",
}

# 兼容不同版本 SCB 数据集可能出现的同义类别名称
CLASS_ALIAS_MAP: Dict[str, int] = {
    "hand-raising": 0,
    "hand_raising": 0,
    "hand raising": 0,
    "raising hand": 0,
    "raising_hand": 0,
    "raise hand": 0,
    "raise_hand": 0,
    "reading": 1,
    "read": 1,
    "writing": 2,
    "write": 2,
    "using phone": 3,
    "using_phone": 3,
    "using the phone": 3,
    "using a phone": 3,
    "use phone": 3,
    "phone": 3,
    "bowing the head": 4,
    "bowing_the_head": 4,
    "bow head": 4,
    "bow_head": 4,
    "bowing head": 4,
    "bowing_head": 4,
    "leaning over the table": 5,
    "leaning_over_the_table": 5,
    "leaning on the desk": 5,
    "leaning_on_the_desk": 5,
    "lean on desk": 5,
    "sleep": 5,
    "sleeping": 5,
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class IngestSummary:
    """数据接入与归一化结果统计。"""

    source_dir: str
    output_dir: str
    total_images: int
    total_labels: int
    total_boxes: int
    unmatched_images: int
    class_counts: Dict[str, int]
    detected_format: str


def normalize_class_name(raw_name: str) -> Optional[int]:
    """将原始类别名归一化映射到 SCB3-U 标准 ID (0~5)。"""
    cleaned = raw_name.strip().lower().replace("-", " ").replace("_", " ")
    cleaned_single_space = " ".join(cleaned.split())
    if cleaned_single_space in CLASS_ALIAS_MAP:
        return CLASS_ALIAS_MAP[cleaned_single_space]
    if raw_name.strip().lower() in CLASS_ALIAS_MAP:
        return CLASS_ALIAS_MAP[raw_name.strip().lower()]
    return None


def extract_archive(archive_path: Path, dest_dir: Path) -> Path:
    """支持 .zip / .tar.gz / .tgz / .7z 安全解压，并修复 Windows 下中文文件名编码。"""
    archive_path = Path(archive_path)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    suffixes = "".join(archive_path.suffixes).lower()
    if suffixes.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                # 修复中文系统下 zip 默认 CP437 编码导致的乱码
                try:
                    fixed_name = member.filename.encode("cp437").decode("utf-8")
                except (UnicodeEncodeError, UnicodeDecodeError):
                    try:
                        fixed_name = member.filename.encode("cp437").decode("gbk")
                    except (UnicodeEncodeError, UnicodeDecodeError):
                        fixed_name = member.filename

                target_path = (dest_dir / fixed_name).resolve()
                if not str(target_path).startswith(str(dest_dir.resolve())):
                    raise ValueError(f"检测到不安全的压缩包路径越界: {fixed_name}")

                if member.is_dir():
                    target_path.mkdir(parents=True, exist_ok=True)
                else:
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src, open(target_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        return dest_dir

    if suffixes.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(dest_dir, filter="data")
        return dest_dir

    if suffixes.endswith(".7z"):
        try:
            import py7zr  # type: ignore
        except ImportError as exc:
            raise RuntimeError("解压 .7z 文件需要安装 py7zr，请运行: pip install py7zr") from exc
        with py7zr.SevenZipFile(archive_path, mode="r") as z7:
            z7.extractall(path=dest_dir)
        return dest_dir

    if suffixes.endswith(".rar"):
        raise RuntimeError(
            f"检测到 RAR 格式 ({archive_path.name})，建议先使用 WinRAR / 7-Zip 解压到 "
            f"{dest_dir} 后再运行本脚本的 --source-dir 模式。"
        )

    raise ValueError(f"不支持的压缩格式: {archive_path}")


def _detect_source_class_map(source_dir: Path) -> Dict[int, int]:
    """尝试从 data.yaml 或 classes.txt 自动解析原始类别 ID 到 SCB3-U 标准 ID 的映射。"""
    # 1. 查找 yaml 配置文件
    for yaml_file in sorted(source_dir.rglob("*.yaml")):
        try:
            data = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or "names" not in data:
            continue
        names = data["names"]
        raw_map: Dict[int, str] = {}
        if isinstance(names, dict):
            raw_map = {int(k): str(v) for k, v in names.items()}
        elif isinstance(names, list):
            raw_map = {idx: str(v) for idx, v in enumerate(names)}

        id_map: Dict[int, int] = {}
        for orig_id, orig_name in raw_map.items():
            std_id = normalize_class_name(orig_name)
            if std_id is not None:
                id_map[orig_id] = std_id
        if id_map:
            return id_map

    # 2. 查找 classes.txt
    for cls_file in sorted(source_dir.rglob("classes.txt")):
        lines = [line.strip() for line in cls_file.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
        id_map = {}
        for orig_id, orig_name in enumerate(lines):
            std_id = normalize_class_name(orig_name)
            if std_id is not None:
                id_map[orig_id] = std_id
        if id_map:
            return id_map

    # 3. 默认恒等映射（0..5 对应标准 SCB3-U）
    return {i: i for i in range(len(SCB3U_CLASSES))}


def _convert_coco_json_to_yolo(json_files: List[Path], image_index: Dict[str, Path], out_images: Path, out_labels: Path) -> Tuple[int, int, int, Dict[str, int]]:
    """将 COCO JSON 标注转换为标准 YOLO 格式。"""
    class_counts = {name: 0 for name in SCB3U_CLASSES}
    total_images = 0
    total_labels = 0
    total_boxes = 0

    for jf in json_files:
        try:
            coco = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(coco, dict) or "images" not in coco or "annotations" not in coco:
            continue

        cat_to_std: Dict[int, int] = {}
        for cat in coco.get("categories", []):
            std_id = normalize_class_name(str(cat.get("name", "")))
            if std_id is not None:
                cat_to_std[int(cat["id"])] = std_id

        img_info = {int(img["id"]): img for img in coco.get("images", [])}
        anns_by_img: Dict[int, List[dict]] = {}
        for ann in coco.get("annotations", []):
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        for img_id, info in img_info.items():
            file_name = Path(str(info["file_name"])).name
            src_img = image_index.get(file_name)
            if src_img is None or not src_img.exists():
                continue
            w = float(info.get("width", 0))
            h = float(info.get("height", 0))
            if w <= 0 or h <= 0:
                img_mat = imread_unicode(src_img)
                if img_mat is None:
                    continue
                h, w = img_mat.shape[:2]

            yolo_lines: List[str] = []
            for ann in anns_by_img.get(img_id, []):
                cat_id = int(ann["category_id"])
                if cat_id not in cat_to_std:
                    continue
                std_id = cat_to_std[cat_id]
                bx, by, bw, bh = ann["bbox"]
                xc = max(0.0, min(1.0, (bx + bw / 2.0) / w))
                yc = max(0.0, min(1.0, (by + bh / 2.0) / h))
                nw = max(0.0, min(1.0, bw / w))
                nh = max(0.0, min(1.0, bh / h))
                if nw <= 1e-4 or nh <= 1e-4:
                    continue
                yolo_lines.append(f"{std_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
                class_counts[SCB3U_CLASSES[std_id]] += 1
                total_boxes += 1

            dst_img = out_images / src_img.name
            if not dst_img.exists():
                shutil.copy2(src_img, dst_img)
                total_images += 1
            dst_lbl = out_labels / f"{src_img.stem}.txt"
            dst_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
            total_labels += 1

    return total_images, total_labels, total_boxes, class_counts


def discover_and_normalize_dataset(source_dir: Path, output_dir: Path) -> IngestSummary:
    """递归探测原始目录中的图像和标注，归一化为标准 SCB3-U YOLO 目录。"""
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    out_images = output_dir / "images"
    out_labels = output_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    # 收集全部图像与标签文件
    all_images = [p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    all_txt = [p for p in source_dir.rglob("*.txt") if p.name.lower() not in {"classes.txt", "readme.txt", "train.txt", "val.txt", "test.txt"}]
    all_json = list(source_dir.rglob("*.json"))

    if not all_images:
        raise FileNotFoundError(f"在目录 {source_dir} 中未找到任何图像文件。")

    # 优先处理标准 YOLO .txt 标注
    if all_txt:
        id_map = _detect_source_class_map(source_dir)
        label_by_stem: Dict[str, Path] = {}
        for lbl_path in all_txt:
            label_by_stem[lbl_path.stem] = lbl_path

        class_counts = {name: 0 for name in SCB3U_CLASSES}
        total_images = 0
        total_labels = 0
        total_boxes = 0
        unmatched = 0

        for idx, img_path in enumerate(sorted(all_images)):
            # 若文件名冲突则保留父目录前缀以防覆盖
            dst_stem = img_path.stem
            dst_img = out_images / f"{dst_stem}{img_path.suffix.lower()}"
            if dst_img.exists() and dst_img.stat().st_size != img_path.stat().st_size:
                dst_stem = f"{img_path.parent.name}_{img_path.stem}_{idx}"
                dst_img = out_images / f"{dst_stem}{img_path.suffix.lower()}"

            src_lbl = label_by_stem.get(img_path.stem)
            if src_lbl is None:
                unmatched += 1
                continue

            mapped_lines: List[str] = []
            for raw_line in src_lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = raw_line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    raw_cid = int(float(parts[0]))
                    xc, yc, bw, bh = map(float, parts[1:5])
                except ValueError:
                    continue
                if raw_cid not in id_map:
                    continue
                std_cid = id_map[raw_cid]
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    # 对轻微浮点越界做安全裁剪
                    xc = max(0.0, min(1.0, xc))
                    yc = max(0.0, min(1.0, yc))
                    bw = max(0.0, min(1.0, bw))
                    bh = max(0.0, min(1.0, bh))
                    if bw <= 1e-4 or bh <= 1e-4:
                        continue
                mapped_lines.append(f"{std_cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                class_counts[SCB3U_CLASSES[std_cid]] += 1
                total_boxes += 1

            shutil.copy2(img_path, dst_img)
            (out_labels / f"{dst_stem}.txt").write_text(
                "\n".join(mapped_lines) + ("\n" if mapped_lines else ""),
                encoding="utf-8",
            )
            total_images += 1
            total_labels += 1

        return IngestSummary(
            source_dir=str(source_dir),
            output_dir=str(output_dir),
            total_images=total_images,
            total_labels=total_labels,
            total_boxes=total_boxes,
            unmatched_images=unmatched,
            class_counts=class_counts,
            detected_format="YOLO",
        )

    # 兼容 COCO JSON 格式
    if all_json:
        image_index = {p.name: p for p in all_images}
        total_images, total_labels, total_boxes, class_counts = _convert_coco_json_to_yolo(
            all_json, image_index, out_images, out_labels
        )
        return IngestSummary(
            source_dir=str(source_dir),
            output_dir=str(output_dir),
            total_images=total_images,
            total_labels=total_labels,
            total_boxes=total_boxes,
            unmatched_images=max(0, len(all_images) - total_images),
            class_counts=class_counts,
            detected_format="COCO-JSON",
        )

    raise FileNotFoundError(f"目录 {source_dir} 中找到图像，但未检测到 YOLO (.txt) 或 COCO (.json) 标注文件。")


def create_synthetic_scb3u_dataset(
    output_dir: Path,
    num_images: int = 48,
    num_scenes: int = 6,
    img_size: Tuple[int, int] = (640, 480),
    seed: int = 42,
) -> IngestSummary:
    """
    生成结构完全合规的 SCB3-U 微型模拟课堂数据集。
    用于在正式 SCB3-U 网盘数据下载到位前，完成全流程管道、本地 CPU 烟雾训练及 UI 演示联调。
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    output_dir = Path(output_dir)
    out_images = output_dir / "images"
    out_labels = output_dir / "labels"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    w, h = img_size
    # 不同行为使用可区分的视觉特征色块，方便本地烟雾训练快速观察收敛
    class_bgr = [
        (129, 185, 16),   # 0 hand-raising 翠绿
        (248, 189, 56),   # 1 reading 天蓝
        (212, 182, 6),    # 2 writing 亮青
        (68, 68, 239),    # 3 using phone 珊瑚红
        (11, 158, 245),   # 4 bowing the head 琥珀
        (22, 115, 249),   # 5 leaning over the table 亮橙
    ]

    class_counts = {name: 0 for name in SCB3U_CLASSES}
    total_boxes = 0

    for idx in range(num_images):
        scene_id = idx % num_scenes
        frame_id = idx // num_scenes
        stem = f"classroom_s{scene_id:02d}_f{frame_id:04d}"

        # 绘制模拟教室背景（墙壁 + 黑板 + 透视课桌行）
        canvas = np.full((h, w, 3), (235, 238, 242), dtype=np.uint8)
        cv2.rectangle(canvas, (40, 18), (w - 40, 92), (48, 72, 54), -1)
        cv2.rectangle(canvas, (40, 18), (w - 40, 92), (140, 110, 80), 3)

        # 模拟 3 排学生（后排小目标、中排中目标、前排大目标）
        row_configs = [
            (130, 32, 34, 6),   # 后排：小目标（模拟教室后排痛点）
            (220, 54, 62, 5),   # 中排：中等目标
            (340, 82, 92, 4),   # 前排：较大目标
        ]

        yolo_lines: List[str] = []
        for y_center, bw_px, bh_px, cols in row_configs:
            # 绘制课桌横条
            cv2.rectangle(canvas, (20, y_center + bh_px // 4), (w - 20, y_center + bh_px // 2), (180, 155, 125), -1)
            margin_x = 65
            step_x = (w - 2 * margin_x) // max(1, cols - 1) if cols > 1 else 0
            for c_idx in range(cols):
                if rng.random() < 0.15:
                    continue
                cx = margin_x + c_idx * step_x + rng.randint(-12, 12)
                cy = y_center + rng.randint(-8, 8)
                cur_w = max(18, bw_px + rng.randint(-5, 5))
                cur_h = max(20, bh_px + rng.randint(-5, 5))

                # 赋予接近真实 SCB3-U 的不均衡分布
                cid = rng.choices([0, 1, 2, 3, 4, 5], weights=[14, 24, 20, 10, 18, 14], k=1)[0]
                x1 = max(2, cx - cur_w // 2)
                y1 = max(96, cy - cur_h // 2)
                x2 = min(w - 2, cx + cur_w // 2)
                y2 = min(h - 2, cy + cur_h // 2)
                if x2 - x1 < 12 or y2 - y1 < 12:
                    continue

                # 绘制简化人体轮廓与动作特征
                color = class_bgr[cid]
                cv2.rectangle(canvas, (x1, y1 + (y2 - y1) // 3), (x2, y2), color, -1)
                head_r = max(4, (x2 - x1) // 4)
                head_y = y1 + head_r + (4 if cid in (4, 5) else 0)
                cv2.circle(canvas, ((x1 + x2) // 2, head_y), head_r, (195, 210, 235), -1)
                if cid == 0:  # 举手特征线
                    cv2.line(canvas, (x2 - 4, y1 + (y2 - y1) // 2), (x2 - 2, y1), (40, 140, 40), 3)
                elif cid == 3:  # 玩手机矩形高亮
                    cv2.rectangle(canvas, ((x1 + x2) // 2 - 4, y2 - 12), ((x1 + x2) // 2 + 4, y2 - 3), (30, 30, 30), -1)

                xc_norm = ((x1 + x2) / 2.0) / w
                yc_norm = ((y1 + y2) / 2.0) / h
                bw_norm = (x2 - x1) / w
                bh_norm = (y2 - y1) / h
                yolo_lines.append(f"{cid} {xc_norm:.6f} {yc_norm:.6f} {bw_norm:.6f} {bh_norm:.6f}")
                class_counts[SCB3U_CLASSES[cid]] += 1
                total_boxes += 1

        # 叠加轻微真实监控噪声
        noise = np_rng.integers(-6, 7, size=canvas.shape, dtype=np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        imwrite_unicode(out_images / f"{stem}.jpg", canvas)
        (out_labels / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

    return IngestSummary(
        source_dir="synthetic_demo",
        output_dir=str(output_dir),
        total_images=num_images,
        total_labels=num_images,
        total_boxes=total_boxes,
        unmatched_images=0,
        class_counts=class_counts,
        detected_format="SYNTHETIC-YOLO",
    )
