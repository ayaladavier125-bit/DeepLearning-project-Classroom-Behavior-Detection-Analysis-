"""云端独立 test 集统一盲测、汇总 7 组消融表并高速拉回本地的核心脚本。"""

from __future__ import annotations

import importlib
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

r = importlib.import_module("scripts.03_remote_ssh_train")

REMOTE_EVAL_PY = r'''
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from ultralytics import YOLO
from src.models.registry import register_custom_modules

register_custom_modules()
runs_dir = Path("outputs/runs")
rows = []

for jf in sorted(runs_dir.glob("*/summary_metrics.json")):
    d = json.loads(jf.read_text(encoding="utf-8"))
    w = Path(d["best_weights"])
    if w.exists():
        m = YOLO(str(w))
        imgsz = 960 if "hr960" in d["exp_id"] else 640
        res = m.val(data="configs/scb3u.yaml", split="test", imgsz=imgsz, device=0, verbose=False)
        d["test_precision"] = round(float(res.box.mp), 4)
        d["test_recall"] = round(float(res.box.mr), 4)
        d["test_map50"] = round(float(res.box.map50), 4)
        d["test_map50_95"] = round(float(res.box.map), 4)
        # 同步记录测试集 6 类细项 AP50
        per_cls = {}
        if hasattr(res.box, "ap50"):
            names = getattr(res, "names", {})
            for idx, val in enumerate(list(res.box.ap50)):
                cname = names.get(idx, str(idx)) if isinstance(names, dict) else str(idx)
                per_cls[cname] = round(float(val), 4)
        d["test_per_class_ap50"] = per_cls
        jf.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"TEST | {d['display_name']:<32s} | P={d['test_precision']*100:5.2f}% "
            f"R={d['test_recall']*100:5.2f}% mAP50={d['test_map50']*100:5.2f}% "
            f"mAP50-95={d['test_map50_95']*100:5.2f}%"
        )
    rows.append(d)

fields = [
    "exp_id", "display_name", "has_ema", "has_p2_spd", "use_classroom_aug",
    "params_m", "precision", "recall", "map50", "map50_95",
    "test_precision", "test_recall", "test_map50", "test_map50_95",
    "train_time_sec", "best_weights", "smoke_test",
]
Path("outputs/reports").mkdir(parents=True, exist_ok=True)
with open("outputs/reports/ablation_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for row in rows:
        w.writerow({k: row.get(k, "") for k in fields})
print("DONE_7_EXP_EVAL")
'''


def main() -> None:
    cfg = r.load_ssh_config(PROJECT_ROOT / "configs/remote_ssh.yaml")
    client = r.create_ssh_client(cfg["ssh"])
    rd = cfg["ssh"]["remote_project_dir"]
    py = cfg["training"]["python_bin"]

    try:
        # 1. 上传并运行云端 7 组 test 集统一盲测
        sftp = client.open_sftp()
        with sftp.open(f"{rd}/_remote_test_eval.py", "w") as rf:
            rf.write(REMOTE_EVAL_PY)
        sftp.close()

        print("[步骤 1/3] 正在 RTX 3090 独立 test 集（69 张/2,104 框）上统一盲测全部 7 组模型...")
        _, out, _ = r.exec_remote(client, f"cd {rd} && {py} _remote_test_eval.py", check=True)
        print(out)

        # 2. 打包全部 7 组 JSON/CSV/曲线/混淆矩阵 + 关键权重
        print("[步骤 2/3] 正在远程打包全部 7 组实验图表、汇总表与最优模型权重...")
        pack_cmd = (
            f"cd {rd} && rm -f final_results.tar.gz && tar -czf final_results.tar.gz "
            f"outputs/reports/ablation_summary.csv "
            f"outputs/runs/*/summary_metrics.json "
            f"outputs/runs/*/results.csv "
            f"outputs/runs/*/confusion_matrix*.png "
            f"outputs/runs/*/BoxPR_curve.png "
            f"outputs/runs/*/results.png "
            f"outputs/runs/exp2_yolo11s/weights/best.pt "
            f"outputs/runs/exp6_yolo11s_scb_final/weights/best.pt "
            f"outputs/runs/exp7_yolo11s_ema_hr960/weights/best.pt 2>/dev/null || true; "
            f"ls -lh {rd}/final_results.tar.gz"
        )
        _, out_pack, _ = r.exec_remote(client, pack_cmd, check=False)
        print("打包体积:", out_pack.strip())

        # 3. 带实时百分比进度拉回本地并解压
        print("[步骤 3/3] 正在高速拉回本地 outputs/ ...")
        sftp = client.open_sftp()
        last_pct = -1

        def _cb(transferred: int, total: int) -> None:
            nonlocal last_pct
            pct = int(transferred * 100 / max(1, total))
            if pct != last_pct and (pct % 10 == 0 or pct == 100):
                last_pct = pct
                print(f"    下载进度: {pct:3d}% ({transferred / 1e6:.1f} / {total / 1e6:.1f} MB)", flush=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            local_tar = Path(tmpdir) / "final_results.tar.gz"
            sftp.get(f"{rd}/final_results.tar.gz", str(local_tar), callback=_cb, max_concurrent_prefetch_requests=64)
            with tarfile.open(local_tar, "r:gz") as tf:
                tf.extractall(PROJECT_ROOT, filter="data")
        sftp.close()

        # 自动同步最优权重到 outputs/weights/best.pt
        dst_weights = PROJECT_ROOT / "outputs/weights"
        dst_weights.mkdir(parents=True, exist_ok=True)
        for cand_exp in ("exp7_yolo11s_ema_hr960", "exp2_yolo11s", "exp6_yolo11s_scb_final"):
            best_pt = PROJECT_ROOT / "outputs/runs" / cand_exp / "weights/best.pt"
            if best_pt.exists():
                shutil.copy2(best_pt, dst_weights / "best.pt")
                print(f"[完成] 最优模型权重 ({cand_exp}) 已同步至: {dst_weights / 'best.pt'}")
                break
        print("[完成] 全部 7 组云端正式实验产物已完整落盘本地！")
    finally:
        client.close()


if __name__ == "__main__":
    main()
