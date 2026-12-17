"""
纯白学术风格 Streamlit 课堂行为检测与专注度智能分析演示平台。

启动命令:
    streamlit run app/dashboard.py
"""

from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.components as _app_components
import app.styles as _app_styles
import src.analytics.video_pipeline as _video_pipeline
import src.analytics.visualizer as _visualizer_mod

# 防止 Streamlit 热重载时子模块残留在 sys.modules 中导致签名或渲染逻辑不同步
importlib.reload(_app_styles)
importlib.reload(_app_components)
importlib.reload(_video_pipeline)
importlib.reload(_visualizer_mod)

from app.components import (
    build_ablation_bar_chart,
    build_ablation_radar_chart,
    build_behavior_bar,
    build_fci_gauge,
    build_polarity_donut,
    render_hero_banner,
    render_kpi_cards,
)
from app.styles import inject_custom_css
from src.analytics.concentration import ConcentrationAnalyzer, DetectionItem
from src.analytics.video_pipeline import extract_detections_from_result, filter_podium_roi
from src.analytics.visualizer import ClassroomVisualizer
from src.data.ingest import IMAGE_EXTENSIONS, SCB3U_CLASSES, SCB3U_ZH_NAMES
from src.models.registry import register_custom_modules
from src.utils_io import imread_unicode

st.set_page_config(
    page_title="课堂行为检测与专注度智能分析平台",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


def discover_available_weights() -> List[Path]:
    """自动发现本地已训练/导出的 .onnx 与 .pt 权重文件。"""
    candidates: List[Path] = []
    search_patterns = [
        ("outputs/weights", "*.onnx"),
        ("outputs/weights", "*.pt"),
        ("outputs/runs", "**/weights/best.onnx"),
        ("outputs/runs", "**/weights/best.pt"),
    ]
    seen = set()
    for rel_dir, pat in search_patterns:
        base = PROJECT_ROOT / rel_dir
        if not base.exists():
            continue
        for p in sorted(base.glob(pat)):
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                candidates.append(rp)
    return candidates


def discover_sample_images() -> List[Path]:
    """
    从测试集中按不同课堂场景（高专注 4003 / 一般专注 4001 / 低专注 4002）均衡抽取典型样例，
    便于直观体验各类专注度等级表现。
    """
    sample_dirs = [
        PROJECT_ROOT / "data/processed/images/test",
        PROJECT_ROOT / "data/processed/images/val",
        PROJECT_ROOT / "data/raw/normalized/images",
        PROJECT_ROOT / "assets/samples/images",
    ]
    all_imgs: List[Path] = []
    for d in sample_dirs:
        if d.exists():
            imgs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
            if imgs:
                all_imgs = imgs
                break
    if not all_imgs:
        return []

    # 优先精选已实测覆盖三类专注度梯度的典型教室样张（若缺失则按教室自动均衡抽样）
    curated_names = [
        "40030205.jpg", "40010035.jpg", "40020099.jpg",
        "40030207.jpg", "40030072.jpg", "40020169.jpg",
        "40030186.jpg", "40010070.jpg", "40020095.jpg",
        "40030034.jpg", "40010015.jpg", "40020179.jpg",
    ]
    by_name = {p.name: p for p in all_imgs}
    curated = [by_name[n] for n in curated_names if n in by_name]
    if len(curated) >= 6:
        return curated[:12]

    by_scene: Dict[str, List[Path]] = {}
    for p in all_imgs:
        key = p.stem[:4] if p.stem[:4].isdigit() else "other"
        by_scene.setdefault(key, []).append(p)

    preferred_order = [k for k in ("4003", "4001", "4002") if k in by_scene]
    for k in sorted(by_scene.keys()):
        if k not in preferred_order:
            preferred_order.append(k)

    balanced: List[Path] = []
    for idx in range(4):
        for sc in preferred_order:
            group = by_scene[sc]
            pick_pos = int(idx * len(group) / 4)
            if pick_pos < len(group) and group[pick_pos] not in balanced:
                balanced.append(group[pick_pos])
    return balanced[:12]


@st.cache_resource(show_spinner="正在加载检测模型权重...")
def load_yolo_model(weights_path_str: str) -> YOLO:
    """缓存加载 YOLO 模型（兼容 .pt 自定义模块与 .onnx 加速后端）。"""
    register_custom_modules()
    return YOLO(weights_path_str, task="detect")


def load_ground_truth_detections_for_demo(image_path: Path, img_shape: Tuple[int, int]) -> List[DetectionItem]:
    """当未加载权重时，读取对应测试集真实标注演示专注度引擎与渲染效果。"""
    h, w = img_shape
    label_candidates = [
        image_path.parents[2] / "labels" / image_path.parent.name / f"{image_path.stem}.txt"
        if len(image_path.parents) >= 3
        else None,
        image_path.parents[1] / "labels" / f"{image_path.stem}.txt" if len(image_path.parents) >= 2 else None,
    ]
    lbl_path = next((p for p in label_candidates if p is not None and p.exists()), None)
    if lbl_path is None:
        return []
    items: List[DetectionItem] = []
    for idx, line in enumerate(lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        x1 = (xc - bw / 2) * w
        y1 = (yc - bh / 2) * h
        x2 = (xc + bw / 2) * w
        y2 = (yc + bh / 2) * h
        cname = SCB3U_CLASSES[cid] if 0 <= cid < len(SCB3U_CLASSES) else str(cid)
        items.append(
            DetectionItem(
                class_id=cid,
                class_name=cname,
                confidence=0.92,
                bbox_xyxy=(x1, y1, x2, y2),
                track_id=idx + 1,
            )
        )
    return items


def init_session_state() -> None:
    """初始化全局状态（推理分辨率、阈值、6 类行为权重与等级阈值）。"""
    default_analyzer = ConcentrationAnalyzer()
    if "conf_thresh" not in st.session_state:
        st.session_state["conf_thresh"] = 0.26
    if "iou_thresh" not in st.session_state:
        st.session_state["iou_thresh"] = 0.60
    if "agnostic_iou" not in st.session_state:
        st.session_state["agnostic_iou"] = 0.65
    if "infer_imgsz" not in st.session_state:
        st.session_state["infer_imgsz"] = 960
    if "filter_podium" not in st.session_state:
        st.session_state["filter_podium"] = True
    if "high_min" not in st.session_state:
        st.session_state["high_min"] = float(default_analyzer.high_min)
    if "medium_min" not in st.session_state:
        st.session_state["medium_min"] = float(default_analyzer.medium_min)
    if "behavior_weights" not in st.session_state:
        st.session_state["behavior_weights"] = {
            c: float(default_analyzer.get_behavior_meta(c)["score"]) for c in SCB3U_CLASSES
        }


def build_analyzer() -> ConcentrationAnalyzer:
    """使用当前配置构建专注度分析器实例。"""
    analyzer = ConcentrationAnalyzer(
        behavior_weights_override=st.session_state["behavior_weights"],
        min_confidence=st.session_state["conf_thresh"],
    )
    analyzer.high_min = float(st.session_state["high_min"])
    analyzer.medium_min = float(st.session_state["medium_min"])
    return analyzer


def render_image_studio(selected_weight: Optional[Path]) -> None:
    """视图 1：单图精析工作台。"""
    st.markdown('<div class="section-heading">📸 课堂单图行为检测与专注度精析</div>', unsafe_allow_html=True)

    c_left, c_right = st.columns([2.2, 1.0])
    with c_left:
        uploaded = st.file_uploader("上传课堂监控截图（JPG / PNG / BMP）", type=["jpg", "jpeg", "png", "bmp"])
    with c_right:
        samples = discover_sample_images()
        sample_labels = ["— 不使用样例 —"] + [
            f"教室 {p.stem[:4]} · {p.name}" if p.stem[:4].isdigit() else p.name for p in samples
        ]
        chosen_idx = st.selectbox("或一键体验测试集课堂样例", range(len(sample_labels)), index=1 if samples else 0, format_func=lambda i: sample_labels[i])

    img_bgr: Optional[np.ndarray] = None
    source_path: Optional[Path] = None

    if uploaded is not None:
        raw_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
        img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    elif chosen_idx > 0:
        source_path = samples[chosen_idx - 1]
        img_bgr = imread_unicode(source_path)

    if img_bgr is None:
        st.info("请上传一张课堂场景图像，或先准备测试集样例。")
        return

    col_opt1, col_opt2, col_opt3, col_opt4, col_opt5 = st.columns(5)
    with col_opt1:
        show_labels = st.toggle("显示行为标签", value=True)
    with col_opt2:
        show_conf = st.toggle("显示置信度", value=False)
    with col_opt3:
        show_hud = st.toggle("右上角 HUD", value=True)
    with col_opt4:
        st.session_state["filter_podium"] = st.toggle("屏蔽讲台教师区", value=st.session_state["filter_podium"])
    with col_opt5:
        use_gt_fallback = st.toggle("无检测回退预览", value=True)

    analyzer = build_analyzer()
    visualizer = ClassroomVisualizer(analyzer)

    t0 = time.perf_counter()
    detections: List[DetectionItem] = []
    infer_note = ""
    if selected_weight is not None:
        model = load_yolo_model(str(selected_weight))
        infer_imgsz = int(st.session_state["infer_imgsz"])
        res = model.predict(
            img_bgr,
            imgsz=infer_imgsz,
            conf=st.session_state["conf_thresh"],
            iou=st.session_state["iou_thresh"],
            agnostic_nms=False,
            verbose=False,
        )[0]
        detections = extract_detections_from_result(
            res,
            getattr(res, "names", SCB3U_CLASSES),
            agnostic_iou=st.session_state["agnostic_iou"],
        )
        if st.session_state["filter_podium"]:
            detections = filter_podium_roi(detections, img_bgr.shape[:2])
        infer_note = f"实测推理 ({selected_weight.name} @ {infer_imgsz})"

    if not detections and use_gt_fallback and source_path is not None:
        detections = load_ground_truth_detections_for_demo(source_path, img_bgr.shape[:2])
        if detections:
            infer_note = "标注演示预览"

    infer_ms = (time.perf_counter() - t0) * 1000.0
    analysis = analyzer.update_frame(frame_idx=0, fps=25.0, detections=detections)
    rendered_bgr = visualizer.render_frame(
        img_bgr,
        detections,
        analysis,
        show_conf=show_conf,
        show_hud=show_hud,
        show_track_id=False,
        show_labels=show_labels,
    )

    pos_ratio = (
        analysis.polarity_counts["positive"] / analysis.total_students * 100.0 if analysis.total_students > 0 else 0.0
    )
    neg_cnt = analysis.polarity_counts["negative"]
    if analysis.smooth_fci >= analyzer.high_min:
        level_color = "#10B981"
    elif analysis.smooth_fci >= analyzer.medium_min:
        level_color = "#F59E0B"
    else:
        level_color = "#EF4444"

    render_kpi_cards(
        [
            ("课堂专注度指数 (FCI)", f"{analysis.smooth_fci:.1f}", f"等级：{analysis.engagement_level}", level_color),
            ("识别学生总数", f"{analysis.total_students} 人", f"正向专注占比 {pos_ratio:.1f}%", "#0284C7"),
            ("负向分心人数", f"{neg_cnt} 人", "含玩手机与趴桌行为", "#EF4444" if neg_cnt > 0 else "#10B981"),
            ("单帧推理耗时", f"{infer_ms:.1f} ms", infer_note or "就绪", "#6366F1"),
        ]
    )

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.caption("原始课堂输入画面")
        st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with img_col2:
        st.caption("YOLO-SCB 行为检测与专注度 HUD 渲染结果")
        st.image(cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    g1, g2, g3 = st.columns([1.0, 1.35, 1.0])
    with g1:
        st.plotly_chart(
            build_fci_gauge(analysis.smooth_fci, analysis.engagement_level, analyzer.high_min, analyzer.medium_min),
            use_container_width=True,
        )
    with g2:
        st.plotly_chart(build_behavior_bar(analysis.class_counts), use_container_width=True)
    with g3:
        st.plotly_chart(build_polarity_donut(analysis.polarity_counts), use_container_width=True)

    st.markdown(f'<div class="diagnosis-card">💡 <b>智能课堂诊断建议：</b>{analysis.diagnosis_text}</div>', unsafe_allow_html=True)


def render_ablation_hub() -> None:
    """视图 2：方案 A 消融实验看板与 300 DPI 学术图表画廊。"""
    st.markdown('<div class="section-heading">📊 方案 A 基线对比与消融实验交互看板</div>', unsafe_allow_html=True)

    full_csv = PROJECT_ROOT / "outputs/reports/ablation_summary.csv"
    smoke_csv = PROJECT_ROOT / "outputs/reports/smoke_ablation_summary.csv"

    if full_csv.exists():
        df = pd.read_csv(full_csv)
    elif smoke_csv.exists():
        df = pd.read_csv(smoke_csv)
    else:
        st.info("尚未检测到实验汇总表，请先运行实验训练脚本。")
        return

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        st.plotly_chart(build_ablation_bar_chart(df), use_container_width=True)
    with c2:
        st.plotly_chart(build_ablation_radar_chart(df), use_container_width=True)

    st.markdown('<div class="section-heading">📋 详细消融指标对比表</div>', unsafe_allow_html=True)
    candidate_cols = [
        "display_name", "has_ema", "has_p2_spd", "use_classroom_aug",
        "params_m", "precision", "recall", "map50", "map50_95",
        "test_precision", "test_map50", "test_map50_95",
    ]
    show_cols = [c for c in candidate_cols if c in df.columns]
    st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

    fig_dir = PROJECT_ROOT / "outputs/figures"
    if fig_dir.exists():
        figs = sorted(fig_dir.glob("*.png"))
        if figs:
            st.markdown('<div class="section-heading">🖼️ 已导出的 300 DPI 学术论文高清图表</div>', unsafe_allow_html=True)
            fcols = st.columns(2)
            for idx, fp in enumerate(figs):
                with fcols[idx % 2]:
                    st.caption(fp.name)
                    st.image(str(fp), use_container_width=True)


def render_weight_lab() -> None:
    """视图 3：专注度模型权重与推理超参实验室。"""
    st.markdown('<div class="section-heading">⚙️ 专注度量化权重与推理超参实验室</div>', unsafe_allow_html=True)
    st.caption("所有修改即时生效于“单图精析”视图，便于答辩现场演示权重灵敏度与分级标准影响。")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="glass-panel"><b>1. YOLO 检测阈值与专注度等级标定</b></div>', unsafe_allow_html=True)
        st.session_state["conf_thresh"] = st.slider("检测置信度阈值 (Confidence)", 0.10, 0.85, st.session_state["conf_thresh"], 0.02)
        st.session_state["iou_thresh"] = st.slider("同类 NMS IoU 阈值", 0.20, 0.85, st.session_state["iou_thresh"], 0.05)
        st.session_state["agnostic_iou"] = st.slider("跨类别去重 IoU 阈值（越高越保留邻座）", 0.30, 0.90, st.session_state["agnostic_iou"], 0.05)
        st.session_state["high_min"] = st.slider("高度专注下限阈值（分）", 65.0, 90.0, float(st.session_state["high_min"]), 1.0)
        st.session_state["medium_min"] = st.slider("一般专注下限阈值（分）", 35.0, min(70.0, float(st.session_state["high_min"]) - 5.0), float(st.session_state["medium_min"]), 1.0)

    with col2:
        st.markdown('<div class="glass-panel"><b>2. SCB3-U 六类行为基础专注度权重 s_c ∈ [0, 1]</b></div>', unsafe_allow_html=True)
        updated_weights: Dict[str, float] = {}
        for cname in SCB3U_CLASSES:
            zh = SCB3U_ZH_NAMES[cname]
            cur_v = st.session_state["behavior_weights"][cname]
            updated_weights[cname] = st.slider(f"{zh} ({cname})", 0.00, 1.00, float(cur_v), 0.05)
        st.session_state["behavior_weights"] = updated_weights

        if st.button("🔄 恢复默认标定参数"):
            default_analyzer = ConcentrationAnalyzer()
            st.session_state["behavior_weights"] = {
                c: float(default_analyzer.get_behavior_meta(c)["score"]) for c in SCB3U_CLASSES
            }
            st.session_state["high_min"] = float(default_analyzer.high_min)
            st.session_state["medium_min"] = float(default_analyzer.medium_min)
            st.rerun()

    st.markdown(
        f"""
        <div class="diagnosis-card">
            <b>📐 帧级课堂专注度量化公式 (FCI)：</b><br/>
            <code>FCI = [ Σ (conf_i × s_{{c_i}}) / Σ conf_i ] × 100</code><br/>
            当前分级标准：🟢 高度专注（≥ {st.session_state['high_min']:.0f} 分）｜🟡 一般专注（{st.session_state['medium_min']:.0f} ~ {st.session_state['high_min'] - 0.1:.1f} 分）｜🔴 低专注（&lt; {st.session_state['medium_min']:.0f} 分）
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    init_session_state()
    inject_custom_css("light")

    with st.sidebar:
        st.markdown("### 🎓 课堂专注度分析系统")

        weights = discover_available_weights()
        weight_labels = [f"{p.parent.parent.name}/{p.name}" for p in weights]
        selected_weight: Optional[Path] = None
        if weights:
            chosen_idx = st.selectbox("推理模型权重", range(len(weights)), format_func=lambda i: weight_labels[i])
            selected_weight = weights[chosen_idx]
        else:
            st.warning("暂未检测到本地权重，将使用标注预览模式")

        selected_page = option_menu(
            menu_title="功能导航",
            options=["单图精析", "消融实验看板", "权重与超参实验室"],
            icons=["camera-fill", "bar-chart-line-fill", "sliders"],
            menu_icon="mortarboard-fill",
            default_index=0,
            styles={
                "container": {"padding": "4px!important", "background-color": "transparent"},
                "icon": {"color": "#0284C7", "font-size": "16px"},
                "nav-link": {
                    "font-size": "14px",
                    "text-align": "left",
                    "margin": "4px 0",
                    "border-radius": "10px",
                    "color": "#1E293B",
                },
                "nav-link-selected": {"background-color": "#0284C7", "color": "#FFFFFF", "font-weight": "700"},
            },
        )

    if selected_weight is not None:
        model_label = selected_weight.name
        backend_label = "ONNXRuntime CPU" if selected_weight.suffix.lower() == ".onnx" else "PyTorch Native"
    else:
        model_label = "标注预览模式"
        backend_label = "演示预览"

    render_hero_banner(model_label=model_label, backend_label=backend_label, device_label="Intel i5-13500H CPU")

    if selected_page == "单图精析":
        render_image_studio(selected_weight)
    elif selected_page == "消融实验看板":
        render_ablation_hub()
    else:
        render_weight_lab()


if __name__ == "__main__":
    main()
