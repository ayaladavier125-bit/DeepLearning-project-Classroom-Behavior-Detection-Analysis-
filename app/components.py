"""可视化演示平台核心图表与 UI 组件库（纯白学术风格，防图例重叠布局）。"""

from __future__ import annotations

import re
from typing import Dict, Sequence, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.styles import get_theme
from src.data.ingest import SCB3U_CLASSES, SCB3U_ZH_NAMES

BEHAVIOR_COLORS: Dict[str, str] = {
    "hand-raising": "#10B981",
    "writing": "#06B6D4",
    "reading": "#38BDF8",
    "bowing the head": "#F59E0B",
    "leaning over the table": "#F97316",
    "using phone": "#EF4444",
}


def render_hero_banner(model_label: str, backend_label: str, device_label: str) -> None:
    """渲染顶部渐变科研风格 Hero Banner。"""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🎓 基于改进 YOLO 的课堂行为检测与专注度智能分析平台</div>
            <div class="hero-subtitle">
                SCB3-U 大学课堂六类行为识别 · EMA 多尺度注意力 &amp; 高分辨率小目标检测 · 课堂专注度量化分析
            </div>
            <div class="badge-row">
                <span class="status-badge blue">🧠 当前模型：{model_label}</span>
                <span class="status-badge green">⚡ 推理引擎：{backend_label}</span>
                <span class="status-badge">💻 运行设备：{device_label}</span>
                <span class="status-badge">📊 数据基准：SCB3-U (6 Classes)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(items: Sequence[Tuple[str, str, str, str]]) -> None:
    """渲染一行 KPI 指标卡片。"""
    cols = st.columns(len(items))
    for col, (label, value, sub, color) in zip(cols, items):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="--accent-color: {color};">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def build_fci_gauge(
    score: float,
    level: str,
    high_min: float = 75.0,
    medium_min: float = 55.0,
) -> go.Figure:
    """绘制课堂专注度环形仪表盘（刻度阈值与标定标准严格同步）。"""
    t = get_theme("light")
    if score >= high_min:
        bar_color = "#10B981"
    elif score >= medium_min:
        bar_color = "#F59E0B"
    else:
        bar_color = "#EF4444"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " 分", "font": {"size": 34, "color": "#0F172A"}},
            title={"text": f"课堂专注度指数 (FCI) · {level}", "font": {"size": 15, "color": "#0F172A"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": t["text_secondary"]},
                "bar": {"color": bar_color, "thickness": 0.72},
                "bgcolor": "rgba(148, 163, 184, 0.12)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, medium_min], "color": "rgba(239, 68, 68, 0.14)"},
                    {"range": [medium_min, high_min], "color": "rgba(245, 158, 11, 0.14)"},
                    {"range": [high_min, 100], "color": "rgba(16, 185, 129, 0.14)"},
                ],
                "threshold": {"line": {"color": "#0F172A", "width": 3}, "thickness": 0.85, "value": score},
            },
        )
    )
    fig.update_layout(
        height=315,
        margin=dict(l=20, r=20, t=54, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=t["font_color"]),
    )
    return fig


def build_behavior_bar(class_counts: Dict[str, int]) -> go.Figure:
    """绘制 6 类课堂行为检测人数横向渐变柱状图。"""
    t = get_theme("light")
    labels = [f"{SCB3U_ZH_NAMES[c]} ({c})" for c in SCB3U_CLASSES]
    values = [int(class_counts.get(c, 0)) for c in SCB3U_CLASSES]
    colors = [BEHAVIOR_COLORS[c] for c in SCB3U_CLASSES]
    total = max(1, sum(values))
    texts = [f"{v} 人 ({v / total * 100:.1f}%)" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=texts,
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        title=dict(text="六类课堂行为分布统计", x=0.5, xanchor="center", font=dict(size=15, color="#0F172A")),
        height=340,
        margin=dict(l=12, r=82, t=52, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0F172A"),
        xaxis=dict(showgrid=True, gridcolor=t["grid_color"], zeroline=False),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def build_polarity_donut(polarity_counts: Dict[str, int]) -> go.Figure:
    """绘制课堂行为极性结构环形图（显式预留底部图例区，彻底杜绝图例与环形图重叠）。"""
    t = get_theme("light")
    short_labels = ["正向专注", "中性偏低", "负向分心"]
    detail_labels = [
        "正向专注（举手/阅读/书写）",
        "中性偏低（低头）",
        "负向分心（玩手机/趴桌）",
    ]
    vals = [
        int(polarity_counts.get("positive", 0)),
        int(polarity_counts.get("neutral", 0)),
        int(polarity_counts.get("negative", 0)),
    ]
    fig = go.Figure(
        go.Pie(
            labels=short_labels,
            customdata=detail_labels,
            values=vals,
            hole=0.58,
            domain=dict(x=[0.05, 0.95], y=[0.22, 0.96]),
            marker=dict(colors=["#10B981", "#F59E0B", "#EF4444"], line=dict(color="#FFFFFF", width=2)),
            textinfo="percent",
            textposition="inside",
            insidetextfont=dict(color="#FFFFFF", size=12),
            hovertemplate="%{customdata}<br>人数: %{value} 人 (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="课堂行为极性结构",
            x=0.5,
            xanchor="center",
            y=0.96,
            font=dict(size=15, color="#0F172A"),
        ),
        height=340,
        margin=dict(l=16, r=16, t=52, b=68),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0F172A"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(size=12, color="#1E293B"),
            itemwidth=40,
        ),
    )
    return fig


def _shorten_exp_name(raw_name: str) -> str:
    """精简实验名称中冗余括号后缀，避免图表坐标轴与图例拥挤重叠。"""
    cleaned = re.sub(r"\s*[\(（][^\)）]*[\)）]", "", str(raw_name)).strip()
    return cleaned or str(raw_name)


def build_ablation_bar_chart(df: pd.DataFrame) -> go.Figure:
    """绘制方案 A 对比与消融实验交互式指标对比柱状图。"""
    t = get_theme("light")
    fig = go.Figure()
    x_labels = [_shorten_exp_name(n) for n in df["display_name"]]
    metrics = [
        ("precision", "Precision", "#38BDF8"),
        ("recall", "Recall", "#10B981"),
        ("map50", "mAP@0.5", "#6366F1"),
        ("map50_95", "mAP@0.5:0.95", "#F59E0B"),
    ]
    for col, label, color in metrics:
        if col in df.columns:
            fig.add_trace(
                go.Bar(
                    name=label,
                    x=x_labels,
                    y=df[col].astype(float) * 100.0,
                    marker_color=color,
                    text=(df[col].astype(float) * 100.0).round(1),
                    textposition="outside",
                    textfont=dict(color="#334155", size=10),
                )
            )
    fig.update_layout(
        barmode="group",
        title=dict(
            text="方案 A 对比与消融实验核心指标（%）",
            x=0.5,
            xanchor="center",
            y=0.97,
            font=dict(size=15, color="#0F172A"),
        ),
        yaxis_title="百分比 (%)",
        yaxis=dict(range=[0, 112], gridcolor=t["grid_color"], tickfont=dict(color="#334155")),
        xaxis=dict(tickangle=-18, tickfont=dict(color="#334155")),
        height=470,
        margin=dict(l=30, r=20, t=88, b=92),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0F172A"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="center",
            x=0.5,
            font=dict(size=12, color="#1E293B"),
        ),
    )
    return fig


def build_ablation_radar_chart(df: pd.DataFrame) -> go.Figure:
    """绘制关键实验模型综合能力多维雷达图（顶部旋转对称布局 + 底部独立图例区，彻底零重叠）。"""
    t = get_theme("light")
    fig = go.Figure()
    categories = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95", "轻量化得分"]
    max_p = max(12.0, float(df["params_m"].max()) if "params_m" in df.columns and len(df) else 12.0)

    pick_indices = list(range(len(df))) if len(df) <= 4 else [0, 1, len(df) - 2, len(df) - 1]
    palette = ["#64748B", "#0284C7", "#F59E0B", "#10B981"]

    for idx_pos, row_idx in enumerate(pick_indices):
        row = df.iloc[row_idx]
        light_score = max(10.0, (1.0 - float(row.get("params_m", 9.0)) / (max_p * 1.4)) * 100.0)
        vals = [
            float(row.get("precision", 0.0)) * 100.0,
            float(row.get("recall", 0.0)) * 100.0,
            float(row.get("map50", 0.0)) * 100.0,
            float(row.get("map50_95", 0.0)) * 100.0,
            light_score,
        ]
        vals.append(vals[0])
        short_name = _shorten_exp_name(str(row.get("display_name", row.get("exp_id"))))
        fig.add_trace(
            go.Scatterpolar(
                r=vals,
                theta=categories + [categories[0]],
                fill="toself",
                name=short_name,
                line=dict(color=palette[idx_pos % len(palette)], width=2.2),
                opacity=0.60,
            )
        )

    fig.update_layout(
        title=dict(
            text="关键实验模型综合能力多维雷达图",
            x=0.5,
            xanchor="center",
            y=0.97,
            font=dict(size=15, color="#0F172A"),
        ),
        polar=dict(
            domain=dict(x=[0.10, 0.90], y=[0.30, 0.90]),
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                gridcolor=t["grid_color"],
                tickfont=dict(size=10, color="#475569"),
            ),
            angularaxis=dict(
                rotation=90,
                direction="clockwise",
                gridcolor=t["grid_color"],
                tickfont=dict(size=12, color="#0F172A"),
            ),
        ),
        height=470,
        margin=dict(l=48, r=48, t=58, b=115),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#0F172A"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.06,
            xanchor="center",
            x=0.5,
            font=dict(size=11.5, color="#1E293B"),
            tracegroupgap=6,
        ),
    )
    return fig
