"""
脚本 05：离线课堂视频检测、ByteTrack 多目标跟踪与专注度时序报表导出命令行入口。

用法示例:
    python scripts/05_infer_video.py --weights outputs/weights/best.onnx --source demo.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics.video_pipeline import process_video_file


def main() -> None:
    parser = argparse.ArgumentParser(description="课堂视频行为检测跟踪与专注度分析脚本")
    parser.add_argument("--weights", type=Path, required=True, help="模型权重路径（.pt 或 .onnx）")
    parser.add_argument("--source", type=Path, required=True, help="输入课堂视频路径")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/videos", help="输出目录")
    parser.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--imgsz", type=int, default=640, help="推理输入分辨率")
    parser.add_argument("--frame-stride", type=int, default=2, help="跳帧步长（纯 CPU 推荐 2~3）")
    parser.add_argument("--no-track", action="store_true", help="关闭 ByteTrack 仅执行逐帧检测")
    args = parser.parse_args()

    summary = process_video_file(
        weights_path=args.weights,
        source_video=args.source,
        output_dir=args.output_dir,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        frame_stride=args.frame_stride,
        use_tracking=not args.no_track,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
