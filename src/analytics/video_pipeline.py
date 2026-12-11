"""课堂视频流检测、ByteTrack 多目标跟踪、专注度时序分析与报告导出核心管线。"""

from __future__ import annotations

import csv
import json
import shutil
import tempfile
from pathlib import Path
from typing import Callable, List, Optional

import cv2
from ultralytics import YOLO

from src.analytics.concentration import ConcentrationAnalyzer, DetectionItem
from src.analytics.visualizer import ClassroomVisualizer
from src.data.ingest import SCB3U_CLASSES
from src.models.registry import register_custom_modules
from src.utils_io import imwrite_unicode


def _compute_iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """计算两个 xyxy 边界框的交并比 (IoU)。"""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def apply_class_agnostic_nms(
    detections: List[DetectionItem],
    iou_threshold: float = 0.45,
) -> List[DetectionItem]:
    """
    跨类别非极大值抑制（Class-Agnostic NMS）：
    同一学生在单帧内仅保留置信度最高的主导行为框，消除同一目标上多个不同类别框重叠。
    """
    if len(detections) <= 1:
        return list(detections)

    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: List[DetectionItem] = []
    for cand in ordered:
        is_dup = any(_compute_iou_xyxy(cand.bbox_xyxy, prev.bbox_xyxy) >= iou_threshold for prev in kept)
        if not is_dup:
            kept.append(cand)
    return kept


def filter_podium_roi(
    detections: List[DetectionItem],
    img_shape: tuple[int, int],
    cx_min: float = 0.80,
    cy_min: float = 0.38,
) -> List[DetectionItem]:
    """
    过滤固定监控视角下右下角讲台区域的教师误检框（SCB3-U 不含教师类别）。
    经数据集空间分布核验，最右排真实学生中心坐标均满足 cy <= 0.30，与讲台区完全隔离。
    """
    h, w = img_shape
    if h <= 0 or w <= 0:
        return list(detections)

    kept: List[DetectionItem] = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        cx_norm = ((x1 + x2) * 0.5) / w
        cy_norm = ((y1 + y2) * 0.5) / h
        if cx_norm >= cx_min and cy_norm >= cy_min:
            continue
        kept.append(det)
    return kept


def extract_detections_from_result(
    result,
    class_names: dict | list,
    agnostic_iou: Optional[float] = 0.65,
) -> List[DetectionItem]:
    """将 Ultralytics 预测/跟踪结果对象统一转换为 DetectionItem 列表，并默认执行跨类别去重。"""
    items: List[DetectionItem] = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return items

    xyxy_list = boxes.xyxy.cpu().numpy()
    conf_list = boxes.conf.cpu().numpy()
    cls_list = boxes.cls.cpu().numpy().astype(int)
    ids_tensor = getattr(boxes, "id", None)
    id_list = ids_tensor.int().cpu().numpy() if ids_tensor is not None else [None] * len(cls_list)

    for box, conf, cid, tid in zip(xyxy_list, conf_list, cls_list, id_list):
        if isinstance(class_names, dict):
            cname = str(class_names.get(int(cid), SCB3U_CLASSES[int(cid)] if int(cid) < len(SCB3U_CLASSES) else str(cid)))
        else:
            cname = str(class_names[int(cid)]) if int(cid) < len(class_names) else str(cid)
        items.append(
            DetectionItem(
                class_id=int(cid),
                class_name=cname,
                confidence=float(conf),
                bbox_xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                track_id=int(tid) if tid is not None else None,
            )
        )
    if agnostic_iou is not None and agnostic_iou > 0:
        items = apply_class_agnostic_nms(items, iou_threshold=agnostic_iou)
    return items


def process_video_file(
    weights_path: Path,
    source_video: Path,
    output_dir: Path,
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    frame_stride: int = 1,
    use_tracking: bool = True,
    analyzer: Optional[ConcentrationAnalyzer] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """
    执行完整的课堂视频检测跟踪与专注度分析，导出标注 MP4、逐帧 CSV、摘要 JSON 与预警抓拍图。
    兼容 Windows 中文目录（若 VideoWriter 无法直写中文路径，自动通过英文临时路径安全中转）。
    """
    register_custom_modules()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    alert_frames_dir = output_dir / "alert_snapshots"
    alert_frames_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights_path), task="detect")
    if analyzer is None:
        analyzer = ConcentrationAnalyzer(min_confidence=conf)
    else:
        analyzer.reset()
        analyzer.min_confidence = conf

    visualizer = ClassroomVisualizer(analyzer)

    # 兼容中文输入路径：若 VideoCapture 直开失败则拷贝至英文临时目录读取
    tmp_ctx = tempfile.TemporaryDirectory()
    tmp_dir = Path(tmp_ctx.name)
    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        tmp_src = tmp_dir / f"input{source_video.suffix or '.mp4'}"
        shutil.copy2(source_video, tmp_src)
        cap = cv2.VideoCapture(str(tmp_src))
    if not cap.isOpened():
        tmp_ctx.cleanup()
        raise RuntimeError(f"无法打开输入视频: {source_video}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    out_fps = max(1.0, orig_fps / max(1, frame_stride))

    out_video_path = output_dir / f"{source_video.stem}_analyzed.mp4"
    tmp_out_video = tmp_dir / "analyzed_tmp.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_out_video), fourcc, out_fps, (width, height))

    frame_rows: List[dict] = []
    snapshot_records: List[dict] = []
    frame_idx = 0

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if frame_idx % max(1, frame_stride) != 0:
                frame_idx += 1
                continue

            if use_tracking:
                results = model.track(
                    frame_bgr,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )
            else:
                results = model.predict(
                    frame_bgr,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    verbose=False,
                )

            res0 = results[0]
            dets = extract_detections_from_result(res0, getattr(res0, "names", SCB3U_CLASSES))
            analysis = analyzer.update_frame(frame_idx=frame_idx, fps=orig_fps, detections=dets)
            rendered = visualizer.render_frame(frame_bgr, dets, analysis, show_track_id=use_tracking)
            writer.write(rendered)

            for ev in analysis.new_alerts:
                snap_path = alert_frames_dir / f"alert_f{frame_idx:06d}_id{ev.track_id}.jpg"
                imwrite_unicode(snap_path, rendered)
                snapshot_records.append(
                    {
                        "track_id": ev.track_id,
                        "behavior_zh": ev.behavior_zh,
                        "trigger_sec": ev.trigger_sec,
                        "duration_sec": ev.duration_sec,
                        "snapshot_path": str(snap_path),
                    }
                )

            row = {
                "frame_idx": analysis.frame_idx,
                "timestamp_sec": analysis.timestamp_sec,
                "total_students": analysis.total_students,
                "raw_fci": analysis.raw_fci,
                "smooth_fci": analysis.smooth_fci,
                "engagement_level": analysis.engagement_level,
                "alert_count": len(analysis.alert_track_ids),
            }
            for cname in SCB3U_CLASSES:
                row[cname] = analysis.class_counts.get(cname, 0)
            frame_rows.append(row)

            if progress_callback is not None:
                progress_callback(min(frame_idx + 1, total_frames), total_frames)

            frame_idx += 1
    finally:
        cap.release()
        writer.release()
        if tmp_out_video.exists():
            shutil.copy2(tmp_out_video, out_video_path)
        tmp_ctx.cleanup()

    csv_path = output_dir / f"{source_video.stem}_timeline.csv"
    if frame_rows:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            dw = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
            dw.writeheader()
            dw.writerows(frame_rows)

    summary = analyzer.summarize_session()
    summary["output_video"] = str(out_video_path)
    summary["timeline_csv"] = str(csv_path)
    summary["alert_snapshots"] = snapshot_records

    json_path = output_dir / f"{source_video.stem}_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
