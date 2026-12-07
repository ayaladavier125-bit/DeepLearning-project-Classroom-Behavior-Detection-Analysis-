"""高质感中文课堂行为标注渲染器（双图层绘制 + 智能防碰撞标签避让 + 半透明 HUD 面板）。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.analytics.concentration import ConcentrationAnalyzer, DetectionItem, FrameAnalysisResult

# 跨平台常见中文字体路径优先级列表
FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/msyhbd.ttc"),
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/System/Library/Fonts/PingFang.ttc"),
]


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """将十六进制颜色字符串转换为 RGB 元组。"""
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """加载清晰中文字体，找不到时平滑回退至 PIL 默认字体。"""
    for fp in FONT_CANDIDATES:
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _rect_intersection_area(r1: Tuple[int, int, int, int], r2: Tuple[int, int, int, int]) -> int:
    """计算两个屏幕矩形 (x1, y1, x2, y2) 的重叠像素面积（含 2px 安全间隔）。"""
    pad = 2
    ix1 = max(r1[0] - pad, r2[0] - pad)
    iy1 = max(r1[1] - pad, r2[1] - pad)
    ix2 = min(r1[2] + pad, r2[2] + pad)
    iy2 = min(r1[3] + pad, r2[3] + pad)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0
    return (ix2 - ix1) * (iy2 - iy1)


class ClassroomVisualizer:
    """
    课堂检测与专注度高颜值可视化渲染器。
    采用双图层渲染（底层检测框 -> 顶层防碰撞避让中文标签）彻底解决密集人群下文字重叠看不清的问题。
    """

    def __init__(self, analyzer: ConcentrationAnalyzer) -> None:
        self.analyzer = analyzer
        self._font_cache: Dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def _font(self, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
        if size not in self._font_cache:
            self._font_cache[size] = _load_font(size)
        return self._font_cache[size]

    def _hud_rect(self, width: int) -> Tuple[int, int, int, int]:
        """计算右上角 HUD 面板占位矩形，供标签避让算法规避。"""
        panel_w = max(210, min(285, int(width * 0.34)))
        panel_h = 104
        margin = 14
        x1 = max(margin, width - panel_w - margin)
        return (x1, margin, width - margin, margin + panel_h)

    def _place_label_without_overlap(
        self,
        box: Tuple[int, int, int, int],
        tag_w: int,
        tag_h: int,
        img_w: int,
        img_h: int,
        occupied: List[Tuple[int, int, int, int]],
    ) -> Tuple[Tuple[int, int, int, int], bool]:
        """
        多候选位置防碰撞标签排版器。
        依次尝试框顶左/框顶右/框内顶/框底左/阶梯上移/阶梯下移等候选位置，
        优先选零重叠位置，否则选重叠面积最小位置；若偏离原框则标记需绘制细引导线。
        """
        x1, y1, x2, y2 = box
        cx = (x1 + x2) // 2

        raw_candidates: List[Tuple[int, int, bool]] = [
            (x1, y1 - tag_h - 3, False),                     # 1. 框顶外侧左对齐
            (x2 - tag_w, y1 - tag_h - 3, False),             # 2. 框顶外侧右对齐
            (cx - tag_w // 2, y1 - tag_h - 3, False),        # 3. 框顶外侧居中
            (x1 + 2, y1 + 2, False),                         # 4. 框内左上角
            (x2 - tag_w - 2, y1 + 2, False),                 # 5. 框内右上角
            (x1, y2 + 3, False),                             # 6. 框底外侧左对齐
            (x2 - tag_w, y2 + 3, False),                     # 7. 框底外侧右对齐
            (x1 + 2, y2 - tag_h - 2, False),                 # 8. 框内左下角
            # 阶梯避让（略微上移/下移/左右错开，配极细引导线）
            (x1, y1 - 2 * tag_h - 8, True),
            (x2 - tag_w, y1 - 2 * tag_h - 8, True),
            (x1 - tag_w // 2, y1 - tag_h - 3, True),
            (x2 - tag_w // 2, y1 - tag_h - 3, True),
            (x1, y2 + tag_h + 7, True),
            (cx - tag_w // 2, y1 - 3 * tag_h - 12, True),
        ]

        best_rect = (0, 0, tag_w, tag_h)
        best_needs_leader = False
        best_penalty = float("inf")

        for lx, ly, needs_leader in raw_candidates:
            # 限制在画面可见安全边界内
            clamped_x1 = max(2, min(img_w - tag_w - 2, lx))
            clamped_y1 = max(2, min(img_h - tag_h - 2, ly))
            cand_rect = (clamped_x1, clamped_y1, clamped_x1 + tag_w, clamped_y1 + tag_h)

            overlap_area = sum(_rect_intersection_area(cand_rect, occ) for occ in occupied)
            # 零重叠直接胜出（非阶梯优先）
            if overlap_area == 0 and not needs_leader:
                return cand_rect, False

            # 惩罚项：重叠面积占主导，其次轻微惩罚需要引导线的远距离位置
            leader_penalty = 80 if needs_leader else 0
            dist_penalty = abs(clamped_x1 - x1) * 0.2 + abs(clamped_y1 - (y1 - tag_h)) * 0.3
            total_penalty = overlap_area * 10 + leader_penalty + dist_penalty
            if total_penalty < best_penalty:
                best_penalty = total_penalty
                best_rect = cand_rect
                best_needs_leader = needs_leader

        return best_rect, best_needs_leader

    def render_frame(
        self,
        frame_bgr: np.ndarray,
        detections: Sequence[DetectionItem],
        analysis: FrameAnalysisResult,
        show_conf: bool = True,
        show_hud: bool = True,
        show_track_id: bool = True,
        show_labels: bool = True,
    ) -> np.ndarray:
        """在 BGR 帧上以双图层+防碰撞排版绘制检测框、清晰中文标签与半透明 HUD 面板。"""
        h, w = frame_bgr.shape[:2]
        base_rgba = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        box_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        label_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        box_draw = ImageDraw.Draw(box_layer)
        label_draw = ImageDraw.Draw(label_layer)

        valid_dets = [d for d in detections if d.confidence >= self.analyzer.min_confidence]
        # 密集课堂（> 18 人）自动采用紧凑清晰字号，大幅减少视觉拥挤
        base_font = max(13, min(19, int(w / 72)))
        if len(valid_dets) >= 18:
            font_size = max(12, int(base_font * 0.86))
        else:
            font_size = base_font
        label_font = self._font(font_size)
        alert_set = set(analysis.alert_track_ids)

        # 按“分心优先 -> 置信度高优先 -> 从上到下”排序，优先保障关键目标的标签位置清晰
        def _sort_key(d: DetectionItem) -> Tuple[int, float]:
            meta = self.analyzer.get_behavior_meta(d.class_name)
            priority = 0 if meta.get("polarity") == "negative" else 1
            return (priority, -d.confidence)

        ordered_dets = sorted(valid_dets, key=_sort_key)

        # ========== Layer 1: 统一绘制所有目标边框（先画框，避免框线盖住文字） ==========
        parsed_items: List[Tuple[DetectionItem, Tuple[int, int, int, int], Tuple[int, int, int], str, bool]] = []
        for det in ordered_dets:
            meta = self.analyzer.get_behavior_meta(det.class_name)
            zh_name = str(meta.get("zh_name", det.class_name))
            is_alert = det.track_id is not None and det.track_id in alert_set
            rgb = (239, 68, 68) if is_alert else _hex_to_rgb(str(meta.get("color_hex", "#38BDF8")))

            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            fill_alpha = 46 if is_alert else 20
            border_width = 3 if is_alert else 2
            box_draw.rounded_rectangle(
                [x1, y1, x2, y2],
                radius=5,
                fill=(*rgb, fill_alpha),
                outline=(*rgb, 230),
                width=border_width,
            )

            # 四角加粗 L 型角标
            corner_len = max(7, min(16, (x2 - x1) // 4, (y2 - y1) // 4))
            c_w = 4 if is_alert else 3
            box_draw.line([(x1, y1), (x1 + corner_len, y1)], fill=(*rgb, 255), width=c_w)
            box_draw.line([(x1, y1), (x1, y1 + corner_len)], fill=(*rgb, 255), width=c_w)
            box_draw.line([(x2, y1), (x2 - corner_len, y1)], fill=(*rgb, 255), width=c_w)
            box_draw.line([(x2, y1), (x2, y1 + corner_len)], fill=(*rgb, 255), width=c_w)
            box_draw.line([(x1, y2), (x1 + corner_len, y2)], fill=(*rgb, 255), width=c_w)
            box_draw.line([(x1, y2), (x1, y2 - corner_len)], fill=(*rgb, 255), width=c_w)
            box_draw.line([(x2, y2), (x2 - corner_len, y2)], fill=(*rgb, 255), width=c_w)
            box_draw.line([(x2, y2), (x2, y2 - corner_len)], fill=(*rgb, 255), width=c_w)

            parsed_items.append((det, (x1, y1, x2, y2), rgb, zh_name, is_alert))

        # ========== Layer 2: 顶层防碰撞统一绘制清晰中文标签 ==========
        occupied: List[Tuple[int, int, int, int]] = []
        if show_hud:
            occupied.append(self._hud_rect(w))

        if show_labels:
            pad_x, pad_y = 5, 2
            for det, box, rgb, zh_name, is_alert in parsed_items:
                prefix = f"#{det.track_id} " if (show_track_id and det.track_id is not None) else ""
                suffix = f" {det.confidence * 100:.0f}%" if show_conf else ""
                alert_tag = " !" if is_alert else ""
                tag_text = f"{prefix}{zh_name}{suffix}{alert_tag}"

                bbox_txt = label_draw.textbbox((0, 0), tag_text, font=label_font)
                tw = bbox_txt[2] - bbox_txt[0]
                th = bbox_txt[3] - bbox_txt[1]
                tag_w = tw + pad_x * 2
                tag_h = th + pad_y * 2

                rect, needs_leader = self._place_label_without_overlap(box, tag_w, tag_h, w, h, occupied)
                occupied.append(rect)

                tx1, ty1, tx2, ty2 = rect
                # 若标签经避让偏离原框，绘制极细半透明引导线连接标签与目标框顶边中点
                if needs_leader:
                    anchor_x = (box[0] + box[2]) // 2
                    anchor_y = box[1]
                    lbl_cx = (tx1 + tx2) // 2
                    lbl_cy = ty2 if ty2 < box[1] else ty1
                    label_draw.line([(lbl_cx, lbl_cy), (anchor_x, anchor_y)], fill=(*rgb, 200), width=1)

                # 胶囊标签带 1px 白色微描边，相邻标签清晰可辨不粘连
                label_draw.rounded_rectangle(
                    [tx1, ty1, tx2, ty2],
                    radius=4,
                    fill=(*rgb, 232),
                    outline=(255, 255, 255, 210),
                    width=1,
                )
                label_draw.text((tx1 + pad_x, ty1 + pad_y - 1), tag_text, fill=(255, 255, 255, 255), font=label_font)

        # ========== Layer 3: 右上角半透明 HUD 状态面板 ==========
        if show_hud:
            self._draw_hud_panel(label_draw, w, h, analysis)

        composed = Image.alpha_composite(Image.alpha_composite(base_rgba, box_layer), label_layer).convert("RGB")
        return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)

    def _draw_hud_panel(self, draw: ImageDraw.ImageDraw, width: int, height: int, analysis: FrameAnalysisResult) -> None:
        """在右上角绘制半透明深色实时专注度 HUD 卡片。"""
        x1, y1, x2, y2 = self._hud_rect(width)

        if analysis.smooth_fci >= self.analyzer.high_min:
            accent = (16, 185, 129)    # 翠绿
        elif analysis.smooth_fci >= self.analyzer.medium_min:
            accent = (245, 158, 11)    # 琥珀
        else:
            accent = (239, 68, 68)     # 珊瑚红

        draw.rounded_rectangle(
            [x1, y1, x2, y2],
            radius=12,
            fill=(11, 17, 32, 208),
            outline=(*accent, 220),
            width=2,
        )

        title_font = self._font(13)
        score_font = self._font(28)
        sub_font = self._font(12)

        draw.text((x1 + 14, y1 + 10), "课堂专注度指数 (FCI)", fill=(148, 163, 184, 255), font=title_font)
        draw.text((x1 + 14, y1 + 30), f"{analysis.smooth_fci:.1f}", fill=(*accent, 255), font=score_font)
        draw.text((x1 + 108, y1 + 40), f"/ 100  {analysis.engagement_level}", fill=(241, 245, 249, 255), font=title_font)

        bar_x1, bar_y1, bar_x2, bar_y2 = x1 + 14, y1 + 70, x2 - 14, y1 + 78
        draw.rounded_rectangle([bar_x1, bar_y1, bar_x2, bar_y2], radius=4, fill=(51, 65, 85, 220))
        fill_x2 = bar_x1 + int((bar_x2 - bar_x1) * max(0.0, min(1.0, analysis.smooth_fci / 100.0)))
        if fill_x2 > bar_x1 + 2:
            draw.rounded_rectangle([bar_x1, bar_y1, fill_x2, bar_y2], radius=4, fill=(*accent, 245))

        pos_cnt = analysis.polarity_counts.get("positive", 0)
        neg_cnt = analysis.polarity_counts.get("negative", 0)
        summary_line = f"识别人数: {analysis.total_students}  |  正向: {pos_cnt}  |  分心: {neg_cnt}"
        draw.text((x1 + 14, y1 + 83), summary_line, fill=(203, 213, 225, 255), font=sub_font)
