"""课堂专注度量化分析引擎（帧级 FCI + EMA 时序平滑 + ByteTrack 个体跟踪与持续分心预警）。"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import yaml

from src.data.ingest import SCB3U_CLASSES, SCB3U_ZH_NAMES


@dataclass
class DetectionItem:
    """单目标检测/跟踪结构体。"""

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    track_id: Optional[int] = None


@dataclass
class AlertEvent:
    """持续分心预警事件记录。"""

    track_id: int
    behavior: str
    behavior_zh: str
    start_sec: float
    trigger_sec: float
    duration_sec: float
    frame_idx: int


@dataclass
class FrameAnalysisResult:
    """单帧课堂行为与专注度分析结果。"""

    frame_idx: int
    timestamp_sec: float
    total_students: int
    class_counts: Dict[str, int]
    polarity_counts: Dict[str, int]
    raw_fci: float
    smooth_fci: float
    engagement_level: str
    alert_track_ids: List[int] = field(default_factory=list)
    new_alerts: List[AlertEvent] = field(default_factory=list)
    diagnosis_text: str = ""


@dataclass
class _TrackState:
    """内部维护的单个学生跟踪状态。"""

    history: Deque[Tuple[float, str, float]] = field(default_factory=deque)
    distracted_start_sec: Optional[float] = None
    last_distracted_sec: Optional[float] = None
    last_distracted_behavior: str = ""
    alerted_in_current_streak: bool = False


class ConcentrationAnalyzer:
    """
    课堂专注度量化分析器。
    支持单帧静态图片评估与视频流 ByteTrack 个体级时序追踪、持续分心预警与全堂课报告汇总。
    """

    def __init__(
        self,
        config_path: Optional[Path] = None,
        behavior_weights_override: Optional[Dict[str, float]] = None,
        ema_alpha: Optional[float] = None,
        alert_duration_sec: Optional[float] = None,
        min_confidence: Optional[float] = None,
    ) -> None:
        if config_path is None:
            config_path = Path(__file__).resolve().parents[2] / "configs/concentration_weights.yaml"
        raw_cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))

        self.ema_alpha: float = float(ema_alpha if ema_alpha is not None else raw_cfg.get("ema_alpha", 0.2))
        self.min_confidence: float = float(min_confidence if min_confidence is not None else raw_cfg.get("min_confidence", 0.25))
        self.sliding_window_sec: float = float(raw_cfg.get("sliding_window_sec", 30.0))
        self.alert_duration_sec: float = float(
            alert_duration_sec if alert_duration_sec is not None else raw_cfg.get("alert_duration_sec", 10.0)
        )
        self.alert_grace_sec: float = float(raw_cfg.get("alert_grace_sec", 1.5))

        levels_cfg = raw_cfg.get("levels", {})
        self.high_min: float = float(levels_cfg.get("high_min", 80.0))
        self.medium_min: float = float(levels_cfg.get("medium_min", 60.0))

        self.behaviors: Dict[str, dict] = raw_cfg.get("behaviors", {})
        if behavior_weights_override:
            for name, score in behavior_weights_override.items():
                if name in self.behaviors:
                    self.behaviors[name]["score"] = float(max(0.0, min(1.0, score)))

        self._prev_smooth_fci: Optional[float] = None
        self._tracks: Dict[int, _TrackState] = {}
        self.frame_history: List[FrameAnalysisResult] = []
        self.all_alerts: List[AlertEvent] = []

    def reset(self) -> None:
        """重置视频流分析状态，便于开始新会话。"""
        self._prev_smooth_fci = None
        self._tracks.clear()
        self.frame_history.clear()
        self.all_alerts.clear()

    def get_behavior_meta(self, class_name: str) -> dict:
        """查询某行为类别的专注度分值、中文名、极性与颜色元数据。"""
        if class_name in self.behaviors:
            return self.behaviors[class_name]
        return {
            "zh_name": SCB3U_ZH_NAMES.get(class_name, class_name),
            "score": 0.5,
            "polarity": "neutral",
            "is_distracted": False,
            "color_hex": "#94A3B8",
        }

    def classify_level(self, fci: float) -> str:
        """根据 FCI 得分划分课堂专注度等级。"""
        if fci >= self.high_min:
            return "高度专注"
        if fci >= self.medium_min:
            return "一般专注"
        return "低专注"

    def _generate_diagnosis(
        self,
        total: int,
        smooth_fci: float,
        class_counts: Dict[str, int],
        polarity_counts: Dict[str, int],
        alert_count: int,
    ) -> str:
        """根据当前帧检测结果自动生成中文课堂专注度诊断评语。"""
        if total == 0:
            return "当前画面未检测到有效学生目标，请检查监控视角或适当调低置信度阈值。"

        pos_ratio = polarity_counts["positive"] / total * 100.0
        phone_cnt = class_counts.get("using phone", 0)
        lean_cnt = class_counts.get("leaning over the table", 0)
        bow_cnt = class_counts.get("bowing the head", 0)

        parts = [f"当前识别到 {total} 名学生，正向专注占比 {pos_ratio:.1f}%，整体处于【{self.classify_level(smooth_fci)}】状态。"]
        if phone_cnt > 0:
            parts.append(f"检测到 {phone_cnt} 名学生疑似玩手机，建议加强前排巡视或互动提问。")
        if lean_cnt > 0:
            parts.append(f"有 {lean_cnt} 名学生趴桌倦怠，可适当调整讲授节奏。")
        if bow_cnt / total >= 0.35:
            parts.append("低头比例较高，需关注是否存在整体走神或集体阅读讲义。")
        if alert_count > 0:
            parts.append(f"触发 {alert_count} 项持续分心预警，已于画面高亮标记。")
        return " ".join(parts)

    def update_frame(
        self,
        frame_idx: int,
        fps: float,
        detections: Sequence[DetectionItem],
    ) -> FrameAnalysisResult:
        """输入单帧检测/跟踪结果，计算帧级 FCI、EMA 平滑值与个体分心预警。"""
        safe_fps = max(1e-3, float(fps))
        timestamp_sec = frame_idx / safe_fps

        valid_dets = [d for d in detections if d.confidence >= self.min_confidence]
        class_counts: Dict[str, int] = {name: 0 for name in SCB3U_CLASSES}
        polarity_counts: Dict[str, int] = {"positive": 0, "neutral": 0, "negative": 0}

        weighted_sum = 0.0
        conf_sum = 0.0
        active_alert_ids: List[int] = []
        new_alerts: List[AlertEvent] = []

        for det in valid_dets:
            meta = self.get_behavior_meta(det.class_name)
            score = float(meta["score"])
            polarity = str(meta.get("polarity", "neutral"))
            is_distracted = bool(meta.get("is_distracted", False))

            if det.class_name in class_counts:
                class_counts[det.class_name] += 1
            else:
                class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1

            polarity_counts[polarity] = polarity_counts.get(polarity, 0) + 1
            weighted_sum += det.confidence * score
            conf_sum += det.confidence

            # 若启用了 ByteTrack（携带 track_id），更新个体时序轨迹与持续分心计时器
            if det.track_id is not None:
                tid = int(det.track_id)
                st = self._tracks.setdefault(tid, _TrackState())
                st.history.append((timestamp_sec, det.class_name, score))
                # 清理滑窗外旧记录
                cutoff = timestamp_sec - self.sliding_window_sec
                while st.history and st.history[0][0] < cutoff:
                    st.history.popleft()

                if is_distracted:
                    if st.distracted_start_sec is None:
                        st.distracted_start_sec = timestamp_sec
                        st.alerted_in_current_streak = False
                    elif st.last_distracted_sec is not None and (timestamp_sec - st.last_distracted_sec) > self.alert_grace_sec:
                        # 超过宽限时间重新开始连续分心计时
                        st.distracted_start_sec = timestamp_sec
                        st.alerted_in_current_streak = False

                    st.last_distracted_sec = timestamp_sec
                    st.last_distracted_behavior = det.class_name
                    streak_sec = timestamp_sec - st.distracted_start_sec

                    if streak_sec >= self.alert_duration_sec:
                        active_alert_ids.append(tid)
                        if not st.alerted_in_current_streak:
                            st.alerted_in_current_streak = True
                            ev = AlertEvent(
                                track_id=tid,
                                behavior=det.class_name,
                                behavior_zh=str(meta.get("zh_name", det.class_name)),
                                start_sec=round(st.distracted_start_sec, 2),
                                trigger_sec=round(timestamp_sec, 2),
                                duration_sec=round(streak_sec, 2),
                                frame_idx=frame_idx,
                            )
                            new_alerts.append(ev)
                            self.all_alerts.append(ev)
                else:
                    # 恢复专注，若超过宽限时长则复位分心状态
                    if st.last_distracted_sec is not None and (timestamp_sec - st.last_distracted_sec) > self.alert_grace_sec:
                        st.distracted_start_sec = None
                        st.alerted_in_current_streak = False

        # 计算帧级原始与平滑专注度指数（无有效目标时避免除零）
        if conf_sum > 0.0:
            raw_fci = (weighted_sum / conf_sum) * 100.0
            if self._prev_smooth_fci is None:
                smooth_fci = raw_fci
            else:
                smooth_fci = self.ema_alpha * raw_fci + (1.0 - self.ema_alpha) * self._prev_smooth_fci
            self._prev_smooth_fci = smooth_fci
        else:
            raw_fci = 0.0
            smooth_fci = self._prev_smooth_fci if self._prev_smooth_fci is not None else 0.0

        raw_fci = round(max(0.0, min(100.0, raw_fci)), 2)
        smooth_fci = round(max(0.0, min(100.0, smooth_fci)), 2)
        level = self.classify_level(smooth_fci) if valid_dets or self._prev_smooth_fci is not None else "无目标"
        diagnosis = self._generate_diagnosis(len(valid_dets), smooth_fci, class_counts, polarity_counts, len(active_alert_ids))

        res = FrameAnalysisResult(
            frame_idx=frame_idx,
            timestamp_sec=round(timestamp_sec, 2),
            total_students=len(valid_dets),
            class_counts=class_counts,
            polarity_counts=polarity_counts,
            raw_fci=raw_fci,
            smooth_fci=smooth_fci,
            engagement_level=level,
            alert_track_ids=sorted(set(active_alert_ids)),
            new_alerts=new_alerts,
            diagnosis_text=diagnosis,
        )
        self.frame_history.append(res)
        return res

    def summarize_session(self) -> dict:
        """汇总整段视频/批量分析的统计报告，便于前端展示与 JSON/CSV 导出。"""
        valid_frames = [f for f in self.frame_history if f.total_students > 0]
        if not valid_frames:
            return {
                "total_frames": len(self.frame_history),
                "avg_fci": 0.0,
                "min_fci": 0.0,
                "max_fci": 0.0,
                "overall_level": "无目标",
                "avg_students_per_frame": 0.0,
                "class_totals": {name: 0 for name in SCB3U_CLASSES},
                "level_ratios": {"高度专注": 0.0, "一般专注": 0.0, "低专注": 0.0},
                "alert_count": 0,
                "alerts": [],
                "student_summaries": [],
            }

        smooth_scores = [f.smooth_fci for f in valid_frames]
        avg_fci = round(sum(smooth_scores) / len(smooth_scores), 2)
        min_fci = round(min(smooth_scores), 2)
        max_fci = round(max(smooth_scores), 2)
        avg_students = round(sum(f.total_students for f in valid_frames) / len(valid_frames), 2)

        class_totals = {name: 0 for name in SCB3U_CLASSES}
        level_counts = {"高度专注": 0, "一般专注": 0, "低专注": 0}
        for f in valid_frames:
            for k, v in f.class_counts.items():
                class_totals[k] = class_totals.get(k, 0) + v
            if f.engagement_level in level_counts:
                level_counts[f.engagement_level] += 1

        n_vf = len(valid_frames)
        level_ratios = {k: round(v / n_vf * 100.0, 1) for k, v in level_counts.items()}

        student_summaries = []
        for tid, st in sorted(self._tracks.items()):
            if not st.history:
                continue
            avg_s = sum(item[2] for item in st.history) / len(st.history) * 100.0
            student_summaries.append(
                {
                    "track_id": tid,
                    "observations": len(st.history),
                    "avg_concentration": round(avg_s, 1),
                    "level": self.classify_level(avg_s),
                }
            )
        student_summaries.sort(key=lambda x: x["avg_concentration"])

        return {
            "total_frames": len(self.frame_history),
            "valid_frames": n_vf,
            "avg_fci": avg_fci,
            "min_fci": min_fci,
            "max_fci": max_fci,
            "overall_level": self.classify_level(avg_fci),
            "avg_students_per_frame": avg_students,
            "class_totals": class_totals,
            "level_ratios": level_ratios,
            "alert_count": len(self.all_alerts),
            "alerts": [asdict(a) for a in self.all_alerts],
            "student_summaries": student_summaries,
        }
