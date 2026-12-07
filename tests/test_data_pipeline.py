"""数据接入、多格式解压、异常框清洗与防视频帧泄露划分自动化单元测试。"""

from __future__ import annotations

import zipfile
from pathlib import Path

from src.data.eda import audit_and_clean_dataset
from src.data.ingest import (
    SCB3U_CLASSES,
    create_synthetic_scb3u_dataset,
    discover_and_normalize_dataset,
    extract_archive,
    normalize_class_name,
)
from src.data.split import export_yolo_splits, extract_scene_group, stratified_group_split


def test_class_alias_normalization() -> None:
    """验证 SCB3-U 6 类名称及常见同义别名均能准确映射到标准 ID 0~5。"""
    assert normalize_class_name("hand-raising") == 0
    assert normalize_class_name("raising_hand") == 0
    assert normalize_class_name("Read") == 1
    assert normalize_class_name("writing") == 2
    assert normalize_class_name("using the phone") == 3
    assert normalize_class_name("bow_head") == 4
    assert normalize_class_name("leaning on the desk") == 5
    assert normalize_class_name("unknown_action") is None


def test_zip_extract_ingest_eda_and_group_split(tmp_path: Path) -> None:
    """端到端测试：合成数据 -> 打包 zip -> 自动解压归一化 -> 清洗越界框 -> 防泄露分组划分。"""
    raw_src = tmp_path / "raw_src"
    summary = create_synthetic_scb3u_dataset(raw_src, num_images=24, num_scenes=6)
    assert summary.total_images == 24
    assert summary.total_boxes > 0

    # 故意往第一条标注文件写入一条非法越界框与非法类别 ID，验证清洗能力
    first_lbl = sorted((raw_src / "labels").glob("*.txt"))[0]
    with open(first_lbl, "a", encoding="utf-8") as f:
        f.write("99 0.5 0.5 0.2 0.2\n")
        f.write("1 1.5 -0.2 0.0 0.2\n")

    # 打包为 zip 并验证自动解压与目录归一化
    zip_path = tmp_path / "scb3u_test.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for p in raw_src.rglob("*"):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(raw_src))

    extracted = extract_archive(zip_path, tmp_path / "extracted")
    norm_dir = tmp_path / "normalized"
    ingest_res = discover_and_normalize_dataset(extracted, norm_dir)
    assert ingest_res.total_images == 24
    assert ingest_res.detected_format == "YOLO"

    # 运行数据体检清洗与 300 DPI 绘图
    fig_dir = tmp_path / "figures"
    report_json = tmp_path / "audit.json"
    records, report = audit_and_clean_dataset(
        norm_dir / "images",
        norm_dir / "labels",
        report_path=report_json,
        figures_dir=fig_dir,
    )
    assert len(records) == 24
    assert report.corrupted_images == 0
    assert (fig_dir / "eda_class_distribution.png").exists()
    assert (fig_dir / "eda_object_scale_distribution.png").exists()
    assert (fig_dir / "eda_spatial_heatmap.png").exists()

    # 验证场景分组划分零泄露（同一场景组不可跨 train/val/test）
    splits = stratified_group_split(records, 0.7, 0.15, 0.15, seed=42)
    train_groups = {extract_scene_group(r[0].stem) for r in splits["train"]}
    val_groups = {extract_scene_group(r[0].stem) for r in splits["val"]}
    test_groups = {extract_scene_group(r[0].stem) for r in splits["test"]}
    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    # 导出标准 YOLO 结构与 YAML 配置
    processed = tmp_path / "processed"
    yaml_out = tmp_path / "scb3u.yaml"
    stats = export_yolo_splits(splits, processed, yaml_out)
    assert yaml_out.exists()
    assert stats["train"]["images"] + stats["val"]["images"] + stats["test"]["images"] == 24
    assert len(SCB3U_CLASSES) == 6
