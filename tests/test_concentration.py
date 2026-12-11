"""课堂专注度量化公式（FCI）、EMA 平滑、ByteTrack 持续分心预警与中文渲染器单元测试。"""

from __future__ import annotations

import numpy as np

from src.analytics.concentration import ConcentrationAnalyzer, DetectionItem
from src.analytics.video_pipeline import apply_class_agnostic_nms, filter_podium_roi
from src.analytics.visualizer import ClassroomVisualizer


def _det(cname: str, conf: float = 0.9, tid: int | None = None, cid: int = 0) -> DetectionItem:
    return DetectionItem(
        class_id=cid,
        class_name=cname,
        confidence=conf,
        bbox_xyxy=(40.0, 60.0, 140.0, 180.0),
        track_id=tid,
    )


def test_empty_frame_and_boundary_scores() -> None:
    """验证空帧无除零异常，纯正向行为得分 >= 85，纯分心行为得分 <= 20。"""
    analyzer = ConcentrationAnalyzer()

    # 1. 空画面边界测试
    r0 = analyzer.update_frame(0, fps=25.0, detections=[])
    assert r0.total_students == 0
    assert r0.raw_fci == 0.0
    assert r0.engagement_level == "无目标"

    # 2. 纯正向行为测试
    analyzer.reset()
    r_pos = analyzer.update_frame(
        0,
        fps=25.0,
        detections=[_det("hand-raising", 0.95), _det("writing", 0.90), _det("reading", 0.85)],
    )
    assert r_pos.raw_fci >= 85.0
    assert r_pos.engagement_level == "高度专注"

    # 3. 纯分心行为测试
    analyzer.reset()
    r_neg = analyzer.update_frame(
        0,
        fps=25.0,
        detections=[_det("using phone", 0.92), _det("leaning over the table", 0.88)],
    )
    assert r_neg.raw_fci <= 20.0
    assert r_neg.engagement_level == "低专注"


def test_ema_smoothing_convergence() -> None:
    """验证视频模式下 EMA 平滑能抑制单帧跳变并单调收敛。"""
    analyzer = ConcentrationAnalyzer(ema_alpha=0.2)
    # 初始高专注帧（100 分）
    r1 = analyzer.update_frame(0, fps=10.0, detections=[_det("hand-raising", 0.9)])
    assert r1.smooth_fci == 100.0
    # 突变低专注帧（5 分）：平滑值应缓慢下降而非骤降到 5
    r2 = analyzer.update_frame(1, fps=10.0, detections=[_det("using phone", 0.9)])
    assert 75.0 < r2.smooth_fci < 85.0


def test_continuous_distraction_alert_and_visualizer() -> None:
    """验证 ByteTrack 连续分心超过阈值时精准触发一次预警，且中文渲染器输出合法 BGR 图像。"""
    analyzer = ConcentrationAnalyzer(alert_duration_sec=5.0)
    fps = 2.0  # 每帧 0.5 秒

    triggered_frames = []
    # 连续 14 帧（0.0s ~ 6.5s）玩手机，应在第 10 帧（t=5.0s）精准首次触发预警
    for f_idx in range(14):
        res = analyzer.update_frame(f_idx, fps=fps, detections=[_det("using phone", 0.92, tid=7, cid=3)])
        if res.new_alerts:
            triggered_frames.append(f_idx)

    assert triggered_frames == [10]
    assert len(analyzer.all_alerts) == 1
    assert analyzer.all_alerts[0].track_id == 7

    # 验证总结报表结构
    summary = analyzer.summarize_session()
    assert summary["alert_count"] == 1
    assert summary["total_frames"] == 14

    # 验证中文可视化 HUD 渲染器无异常
    visualizer = ClassroomVisualizer(analyzer)
    dummy_bgr = np.full((480, 640, 3), 210, dtype=np.uint8)
    last_res = analyzer.frame_history[-1]
    rendered = visualizer.render_frame(dummy_bgr, [_det("using phone", 0.92, tid=7, cid=3)], last_res)
    assert rendered.shape == dummy_bgr.shape
    assert rendered.dtype == np.uint8


def test_podium_roi_filter_and_agnostic_nms() -> None:
    """验证讲台教师 ROI 屏蔽与跨类别 NMS 阈值行为准确无误伤。"""
    student_right = DetectionItem(1, "reading", 0.85, (1450.0, 170.0, 1550.0, 260.0))  # 右上排学生 cy=0.20
    teacher_podium = DetectionItem(2, "writing", 0.88, (1610.0, 430.0, 1840.0, 745.0))  # 右下讲台教师 cy=0.54
    filtered = filter_podium_roi([student_right, teacher_podium], img_shape=(1080, 1920))
    assert len(filtered) == 1
    assert filtered[0].class_name == "reading"

    # 同位置高重合跨类别框去重，邻座适度重合框保留
    dup_a = DetectionItem(1, "reading", 0.82, (100.0, 100.0, 200.0, 220.0))
    dup_b = DetectionItem(2, "writing", 0.55, (102.0, 102.0, 202.0, 222.0))
    neighbor = DetectionItem(1, "reading", 0.78, (150.0, 100.0, 250.0, 220.0))  # 与 dup_a IoU=0.33
    kept = apply_class_agnostic_nms([dup_a, dup_b, neighbor], iou_threshold=0.65)
    assert len(kept) == 2
    assert kept[0].confidence == 0.82
    assert kept[1].confidence == 0.78
