"""防视频帧泄露的场景分组分层数据集划分模块。"""

from __future__ import annotations

import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import yaml

from src.data.ingest import SCB3U_CLASSES


def extract_scene_group(stem: str) -> str:
    """
    从图像文件名中提取课堂视频/场景分组前缀，避免同一视频连续帧跨 train/val/test 泄露。

    示例:
        classroom_s01_f0003 -> classroom_s01
        video12_00452       -> video12
        40010002            -> 4001_blk0000 (SCB3-U 纯数字视频帧号按每 5 帧一个时序块防泄露)
    """
    # 1. 适配 SCB3-U 大学课堂纯数字命名（前 4 位为视频号，后 3~4 位为帧号）
    if stem.isdigit() and len(stem) >= 7:
        video_id = stem[:4]
        frame_num = int(stem[4:])
        block_id = frame_num // 5
        return f"{video_id}_blk{block_id:04d}"

    # 2. 匹配形如 xxx_f0012 / xxx_frame_0012 / xxx_000123 的帧号后缀
    m = re.match(r"^(.+?)[_-](?:f|frame|img)?[_-]?\d{2,}$", stem, flags=re.IGNORECASE)
    if m and len(m.group(1)) >= 2:
        return m.group(1)
    return stem


def stratified_group_split(
    records: Sequence[Tuple[Path, Path, List[int]]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, List[Tuple[Path, Path, List[int]]]]:
    """
    按场景组（Group）进行分层贪心划分，既杜绝视频相邻帧泄露，又尽量均衡各子集类别分布。
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-5:
        raise ValueError("train_ratio + val_ratio + test_ratio 必须等于 1.0")
    if not records:
        raise ValueError("待划分的有效样本列表为空")

    grouped: Dict[str, List[Tuple[Path, Path, List[int]]]] = defaultdict(list)
    for rec in records:
        group_id = extract_scene_group(rec[0].stem)
        grouped[group_id].append(rec)

    # 若检测到的场景组太少（< 3 组），退化为单图分组以保证 train/val/test 均非空
    if len(grouped) < 3 and len(records) >= 3:
        grouped = {rec[0].stem: [rec] for rec in records}

    rng = random.Random(seed)
    group_items = list(grouped.items())
    rng.shuffle(group_items)
    # 优先分配样本数大的场景组，避免末尾大组破坏比例
    group_items.sort(key=lambda kv: len(kv[1]), reverse=True)

    total_n = len(records)
    targets = {
        "train": total_n * train_ratio,
        "val": total_n * val_ratio,
        "test": total_n * test_ratio,
    }
    splits: Dict[str, List[Tuple[Path, Path, List[int]]]] = {"train": [], "val": [], "test": []}
    split_class_counts: Dict[str, Counter] = {"train": Counter(), "val": Counter(), "test": Counter()}

    # 全局类别分布用于衡量类别均衡度
    global_counts = Counter(cid for _, _, cids in records for cid in cids)
    total_boxes = max(1, sum(global_counts.values()))

    for _, group_recs in group_items:
        # 优先保证尚未达到最小非空要求的集合（尤其是 val / test）
        empty_splits = [s for s in ("val", "test", "train") if len(splits[s]) == 0]
        if empty_splits and len(group_items) >= 3:
            chosen = empty_splits[0]
        else:
            best_split = "train"
            best_score = float("-inf")
            group_cids = Counter(cid for _, _, cids in group_recs for cid in cids)
            for s in ("train", "val", "test"):
                # 1. 容量余量得分
                remaining_ratio = (targets[s] - len(splits[s])) / max(1.0, targets[s])
                # 2. 类别欠缺补偿得分（鼓励补充当前子集稀缺的类别）
                rarity_bonus = 0.0
                for cid, cnt in group_cids.items():
                    expected_cid = global_counts[cid] * (targets[s] / total_n)
                    deficit = (expected_cid - split_class_counts[s][cid]) / max(1.0, expected_cid)
                    rarity_bonus += deficit * (cnt / total_boxes)
                score = remaining_ratio + 0.5 * rarity_bonus
                if score > best_score:
                    best_score = score
                    best_split = s
            chosen = best_split

        splits[chosen].extend(group_recs)
        for _, _, cids in group_recs:
            split_class_counts[chosen].update(cids)

    return splits


def export_yolo_splits(
    splits: Dict[str, List[Tuple[Path, Path, List[int]]]],
    processed_dir: Path,
    yaml_output_path: Path,
    summary_path: Path | None = None,
) -> Dict[str, dict]:
    """将划分结果写入标准 YOLO processed 目录并同步更新 scb3u.yaml 配置。"""
    processed_dir = Path(processed_dir)
    if processed_dir.exists():
        shutil.rmtree(processed_dir)

    stats: Dict[str, dict] = {}
    for split_name, items in splits.items():
        img_out = processed_dir / "images" / split_name
        lbl_out = processed_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        class_counter = Counter()
        scene_groups = set()
        for img_path, lbl_path, cids in items:
            shutil.copy2(img_path, img_out / img_path.name)
            shutil.copy2(lbl_path, lbl_out / lbl_path.name)
            class_counter.update(cids)
            scene_groups.add(extract_scene_group(img_path.stem))

        stats[split_name] = {
            "images": len(items),
            "scene_groups": len(scene_groups),
            "boxes": sum(class_counter.values()),
            "class_counts": {SCB3U_CLASSES[i]: class_counter.get(i, 0) for i in range(len(SCB3U_CLASSES))},
        }

    # 写入标准 YOLO YAML 配置（使用相对路径兼容本地 Windows 与云端 Linux）
    yaml_cfg = {
        "path": processed_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(SCB3U_CLASSES),
        "names": {i: name for i, name in enumerate(SCB3U_CLASSES)},
    }
    yaml_output_path = Path(yaml_output_path)
    yaml_output_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_output_path.write_text(
        yaml.safe_dump(yaml_cfg, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    if summary_path is not None:
        summary_path = Path(summary_path)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    return stats
