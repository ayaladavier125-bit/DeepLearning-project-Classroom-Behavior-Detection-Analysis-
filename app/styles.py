"""纯白学术风格界面样式体系与自定义 CSS 注入。"""

from __future__ import annotations

import streamlit as st

LIGHT_THEME = {
    "bg_app": "#F8FAFC",
    "bg_sidebar": "#FFFFFF",
    "bg_card": "#FFFFFF",
    "border_card": "rgba(148, 163, 184, 0.28)",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "accent": "#0284C7",
    "accent_2": "#059669",
    "hero_grad": "linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #0369A1 100%)",
    "plotly_template": "plotly_white",
    "grid_color": "rgba(100, 116, 139, 0.18)",
    "font_color": "#1E293B",
    "shadow": "0 8px 24px rgba(15, 23, 42, 0.06)",
}


def get_theme(_mode: str = "light") -> dict:
    """返回纯白主题设计 Token。"""
    return LIGHT_THEME


def inject_custom_css(_mode: str = "light") -> None:
    """向 Streamlit 页面注入纯白简洁科研风格 CSS。"""
    t = LIGHT_THEME
    st.markdown(
        f"""
        <style>
        html, body, [class*="css"] {{
            font-family: "Microsoft YaHei", "PingFang SC", "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        .stApp {{
            background-color: {t["bg_app"]};
            color: {t["text_primary"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {t["bg_sidebar"]};
            border-right: 1px solid {t["border_card"]};
        }}
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        header[data-testid="stHeader"] {{
            background: transparent;
        }}

        /* 顶部 Hero Banner */
        .hero-banner {{
            background: {t["hero_grad"]};
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 18px;
            padding: 22px 28px;
            margin-bottom: 20px;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.14);
            position: relative;
            overflow: hidden;
        }}
        .hero-banner::after {{
            content: "";
            position: absolute;
            top: -40px;
            right: -40px;
            width: 220px;
            height: 220px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(56, 189, 248, 0.28) 0%, rgba(56, 189, 248, 0) 70%);
            pointer-events: none;
        }}
        .hero-title {{
            font-size: 1.66rem;
            font-weight: 800;
            color: #F8FAFC;
            letter-spacing: 0.4px;
            margin: 0 0 6px 0;
        }}
        .hero-subtitle {{
            font-size: 0.94rem;
            color: #CBD5E1;
            margin: 0 0 14px 0;
        }}
        .badge-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .status-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: rgba(15, 23, 42, 0.45);
            color: #E2E8F0;
            border: 1px solid rgba(148, 163, 184, 0.3);
        }}
        .status-badge.green {{
            border-color: rgba(16, 185, 129, 0.55);
            color: #6EE7B7;
        }}
        .status-badge.blue {{
            border-color: rgba(56, 189, 248, 0.55);
            color: #7DD3FC;
        }}

        /* KPI 指标卡片 */
        .kpi-card {{
            background: {t["bg_card"]};
            border: 1px solid {t["border_card"]};
            border-top: 3px solid var(--accent-color, {t["accent"]});
            border-radius: 14px;
            padding: 16px 18px;
            box-shadow: {t["shadow"]};
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            margin-bottom: 12px;
        }}
        .kpi-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 12px 28px rgba(15, 23, 42, 0.10);
        }}
        .kpi-label {{
            font-size: 0.82rem;
            color: {t["text_secondary"]};
            font-weight: 600;
            margin-bottom: 6px;
        }}
        .kpi-value {{
            font-size: 1.75rem;
            font-weight: 800;
            color: {t["text_primary"]};
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: var(--accent-color, {t["accent"]});
            margin-top: 6px;
            font-weight: 600;
        }}

        /* 通用纯白面板 */
        .glass-panel {{
            background: {t["bg_card"]};
            border: 1px solid {t["border_card"]};
            border-radius: 14px;
            padding: 14px 18px;
            box-shadow: {t["shadow"]};
            margin-bottom: 14px;
        }}
        .section-heading {{
            font-size: 1.06rem;
            font-weight: 700;
            color: {t["text_primary"]};
            margin: 6px 0 12px 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        /* 诊断评语卡片 */
        .diagnosis-card {{
            background: {t["bg_card"]};
            border: 1px solid {t["border_card"]};
            border-left: 4px solid {t["accent"]};
            border-radius: 12px;
            padding: 14px 18px;
            color: {t["text_primary"]};
            font-size: 0.94rem;
            line-height: 1.65;
            box-shadow: {t["shadow"]};
            margin-top: 8px;
        }}

        /* 主按钮样式 */
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #0284C7 0%, #2563EB 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.5rem 1.2rem;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.25);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
