"""
脚本 00：SCB3-U 数据集下载引导、自动多格式解压与标准化接入工具。

典型用法:
  1. 检查本地数据状态并获取官方百度网盘下载指引:
     python scripts/00_download_and_ingest.py

  2. 将下载好的压缩包自动解压并归一化为标准 SCB3-U YOLO 格式:
     python scripts/00_download_and_ingest.py --archive data/raw/SCB3-U.zip

  3. 指向已手动解压好的原始文件夹进行归一化:
     python scripts/00_download_and_ingest.py --source-dir data/raw/SCB3-U

  4. 在等待网盘下载期间，生成合规微型模拟数据集以跑通全套代码与 UI 联调:
     python scripts/00_download_and_ingest.py --init-synthetic-demo --num-images 48
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ingest import (
    create_synthetic_scb3u_dataset,
    discover_and_normalize_dataset,
    extract_archive,
)

OFFICIAL_BAIDU_URL = "https://pan.baidu.com/s/14L87G1ACF--vG7sNjKB77w?pwd=qg8k"
OFFICIAL_EXTRACT_CODE = "qg8k"
SUPPORTED_ARCHIVE_PATTERNS = ("*.zip", "*.tar.gz", "*.tgz", "*.7z", "*.rar")


def print_download_guide(raw_dir: Path) -> None:
    """打印清晰的 SCB3-U 官方下载指引。"""
    print("=" * 72)
    print("  SCB3-U（大学课堂 6 类学生行为数据集）官方获取与接入向导")
    print("=" * 72)
    print(f"  1. 官方仓库地址 : https://github.com/Whiffe/SCB-dataset")
    print(f"  2. 百度网盘直链 : {OFFICIAL_BAIDU_URL}")
    print(f"  3. 提取码       : {OFFICIAL_EXTRACT_CODE}")
    print(f"  4. 建议保存目录 : {raw_dir}")
    print("-" * 72)
    print("  操作步骤：")
    print("   [A] 将下载好的 SCB3-U 压缩包（.zip / .7z）放入上述目录，然后运行：")
    print("       python scripts/00_download_and_ingest.py --auto")
    print("   [B] 若租用 AutoDL，也可在云服务器控制台直接通过百度网盘高速拉取数据。")
    print("   [C] 在下载大压缩包期间，可先运行以下命令生成模拟数据集联调全流程：")
    print("       python scripts/00_download_and_ingest.py --init-synthetic-demo")
    print("=" * 72)


def auto_find_archive(raw_dir: Path) -> Path | None:
    """在 data/raw 目录中自动发现待解压的数据集压缩包。"""
    for pattern in SUPPORTED_ARCHIVE_PATTERNS:
        matches = sorted(raw_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="SCB3-U 数据集下载引导、自动解压与标准化接入")
    parser.add_argument("--archive", type=Path, default=None, help="指定 SCB3-U 压缩包路径（.zip/.tar.gz/.7z）")
    parser.add_argument("--source-dir", type=Path, default=None, help="指定已解压的原始数据目录")
    parser.add_argument("--auto", action="store_true", help="自动扫描 data/raw 下的压缩包并执行解压接入")
    parser.add_argument("--init-synthetic-demo", action="store_true", help="生成微型合规模拟课堂数据集用于本地联调")
    parser.add_argument("--num-images", type=int, default=48, help="模拟数据集图像数量（默认 48）")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/raw/normalized", help="归一化输出目录")
    args = parser.parse_args()

    raw_dir = PROJECT_ROOT / "data/raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.init_synthetic_demo:
        print(f"[信息] 正在生成 SCB3-U 合规模拟课堂数据集 ({args.num_images} 张) -> {args.output_dir}")
        summary = create_synthetic_scb3u_dataset(args.output_dir, num_images=args.num_images)
        print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
        print("\n[完成] 模拟数据集已就绪！下一步请运行: python scripts/01_prepare_data.py")
        return

    archive_path = args.archive
    if args.auto and archive_path is None and args.source_dir is None:
        archive_path = auto_find_archive(raw_dir)

    source_dir = args.source_dir
    if archive_path is not None:
        if not archive_path.exists():
            raise FileNotFoundError(f"指定的压缩包不存在: {archive_path}")
        extract_dir = raw_dir / "extracted"
        print(f"[步骤 1/2] 正在解压 {archive_path} -> {extract_dir} ...")
        source_dir = extract_archive(archive_path, extract_dir)
        print("[完成] 解压完成。")

    if source_dir is None:
        # 检查是否已有解压后的目录
        candidate = raw_dir / "extracted"
        if candidate.exists() and any(candidate.iterdir()):
            source_dir = candidate
        else:
            print_download_guide(raw_dir)
            return

    print(f"[步骤 2/2] 正在递归探测标注并归一化为标准 SCB3-U (6类) 格式 -> {args.output_dir} ...")
    summary = discover_and_normalize_dataset(source_dir, args.output_dir)
    print(json.dumps(asdict(summary), ensure_ascii=False, indent=2))
    print("\n[完成] 数据接入与归一化完成！下一步请运行: python scripts/01_prepare_data.py")


if __name__ == "__main__":
    main()
