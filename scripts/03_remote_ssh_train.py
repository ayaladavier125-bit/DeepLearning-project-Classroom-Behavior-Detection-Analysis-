"""
脚本 03：SSH 云端 GPU 服务器全自动上传、训练调度、监控与权重拉回脚本。

使用前请先将 configs/remote_ssh.example.yaml 复制为 configs/remote_ssh.yaml 并填写您的 SSH 信息。

支持分步或全自动调用:
  python scripts/03_remote_ssh_train.py --step check     # 检查 SSH 连通性与远程 GPU 状态
  python scripts/03_remote_ssh_train.py --step sync      # 打包并上传代码与清洗后数据集，自动修正 Linux 路径
  python scripts/03_remote_ssh_train.py --step setup     # 远程安装缺失依赖并校验 CUDA
  python scripts/03_remote_ssh_train.py --step train     # 后台启动 6 组方案 A 消融实验（支持断点续训）
  python scripts/03_remote_ssh_train.py --step logs      # 查看远程 GPU 利用率与最新训练日志
  python scripts/03_remote_ssh_train.py --step fetch     # 拉回所有最优权重 best.pt、曲线与消融汇总表
"""

from __future__ import annotations

import argparse
import os
import posixpath
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Tuple

import paramiko
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_ssh_config(config_path: Path) -> dict:
    """加载本地 SSH 配置文件，并支持通过环境变量 SCB_SSH_PASSWORD 覆盖密码。"""
    if not config_path.exists():
        raise FileNotFoundError(
            f"未找到 SSH 配置文件: {config_path}\n"
            f"请先复制 configs/remote_ssh.example.yaml 为 configs/remote_ssh.yaml 并填入真实服务器信息。"
        )
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    env_pwd = os.environ.get("SCB_SSH_PASSWORD")
    if env_pwd:
        cfg["ssh"]["password"] = env_pwd
    return cfg


def create_ssh_client(ssh_cfg: dict) -> paramiko.SSHClient:
    """建立 Paramiko SSH 连接（兼容密码与私钥认证）。"""
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    host = ssh_cfg["host"]
    port = int(ssh_cfg.get("port", 22))
    username = ssh_cfg["username"]
    auth_mode = ssh_cfg.get("auth_mode", "password").lower()

    connect_kwargs = {
        "hostname": host,
        "port": port,
        "username": username,
        "timeout": 20,
    }
    if auth_mode == "key":
        key_path = ssh_cfg.get("key_path", "")
        if not key_path or not Path(key_path).exists():
            raise FileNotFoundError(f"SSH 私钥文件不存在: {key_path}")
        connect_kwargs["key_filename"] = key_path
    else:
        connect_kwargs["password"] = ssh_cfg.get("password", "")

    client.connect(**connect_kwargs)
    return client


def exec_remote(client: paramiko.SSHClient, cmd: str, check: bool = True) -> Tuple[int, str, str]:
    """在远程 Linux 服务器执行 Shell 命令并返回退出码与输出。"""
    _, stdout, stderr = client.exec_command(cmd)
    exit_code = stdout.channel.recv_exit_status()
    out_text = stdout.read().decode("utf-8", errors="ignore")
    err_text = stderr.read().decode("utf-8", errors="ignore")
    if check and exit_code != 0:
        raise RuntimeError(f"远程命令执行失败 (code={exit_code}): {cmd}\nSTDERR:\n{err_text}\nSTDOUT:\n{out_text}")
    return exit_code, out_text, err_text


def _sftp_upload_with_progress(sftp: paramiko.SFTPClient, local_path: Path, remote_path: str) -> None:
    """带百分比进度显示的 SFTP 大文件上传。"""
    file_size = local_path.stat().st_size
    last_pct = -1

    def _callback(transferred: int, total: int) -> None:
        nonlocal last_pct
        pct = int(transferred * 100 / max(1, total))
        if pct != last_pct and (pct % 10 == 0 or pct == 100):
            last_pct = pct
            print(f"    上传进度: {pct:3d}% ({transferred / 1e6:.1f} / {total / 1e6:.1f} MB)")

    print(f"[SFTP] 正在上传 {local_path.name} ({file_size / 1e6:.2f} MB) -> {remote_path}")
    sftp.put(str(local_path), remote_path, callback=_callback)


def build_code_bundle(tar_path: Path) -> None:
    """打包项目核心源码与配置文件（不包含本地大产物与敏感密钥）。"""
    include_items = [
        "src",
        "scripts",
        "configs/models",
        "configs/concentration_weights.yaml",
        "configs/scb3u.yaml",
        "requirements.txt",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for rel in include_items:
            full = PROJECT_ROOT / rel
            if not full.exists():
                continue
            tf.add(
                full,
                arcname=rel,
                filter=lambda ti: None if ("__pycache__" in ti.name or "remote_ssh.yaml" in ti.name) else ti,
            )


def build_dataset_bundle(tar_path: Path) -> None:
    """打包清洗划分后的标准 YOLO 数据集 data/processed。"""
    processed_dir = PROJECT_ROOT / "data/processed"
    if not processed_dir.exists():
        raise FileNotFoundError(f"未找到清洗后的数据集目录: {processed_dir}，请先运行 01_prepare_data.py。")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(processed_dir, arcname="data/processed")


def step_check(client: paramiko.SSHClient, remote_dir: str) -> None:
    """检查远程 GPU、磁盘与 Python 状态。"""
    print("[SSH] 正在检测远程服务器硬件与环境状态...")
    _, out, _ = exec_remote(
        client,
        f"hostname && nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu --format=csv && df -h {posixpath.dirname(remote_dir)} || df -h /",
        check=False,
    )
    print(out)


def step_sync(client: paramiko.SSHClient, remote_dir: str, upload_dataset: bool, python_bin: str = "python3") -> None:
    """同步代码（及可选数据集）到远程目录，并自动修正 Linux 路径版 scb3u.yaml。"""
    exec_remote(client, f"mkdir -p {remote_dir}")
    sftp = client.open_sftp()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            code_tar = Path(tmpdir) / "code_bundle.tar.gz"
            build_code_bundle(code_tar)
            remote_code_tar = posixpath.join(remote_dir, "code_bundle.tar.gz")
            _sftp_upload_with_progress(sftp, code_tar, remote_code_tar)
            exec_remote(client, f"tar -xzf {remote_code_tar} -C {remote_dir} && rm -f {remote_code_tar}")

            if upload_dataset:
                data_tar = Path(tmpdir) / "scb3u_processed.tar.gz"
                print("[打包] 正在压缩 data/processed ...")
                build_dataset_bundle(data_tar)
                remote_data_tar = posixpath.join(remote_dir, "scb3u_processed.tar.gz")
                _sftp_upload_with_progress(sftp, data_tar, remote_data_tar)
                exec_remote(client, f"tar -xzf {remote_data_tar} -C {remote_dir} && rm -f {remote_data_tar}")
    finally:
        sftp.close()

    # 将远程 configs/scb3u.yaml 的 path 修正为远程 Linux 绝对路径
    remote_data_path = posixpath.join(remote_dir, "data/processed")
    fix_yaml_cmd = (
        f"{python_bin} -c \"import yaml; p='{posixpath.join(remote_dir, 'configs/scb3u.yaml')}'; "
        f"d=yaml.safe_load(open(p)); d['path']='{remote_data_path}'; "
        f"yaml.safe_dump(d, open(p,'w'), allow_unicode=True, sort_keys=False); print('Fixed YAML path ->', d['path'])\""
    )
    _, out, _ = exec_remote(client, fix_yaml_cmd)
    print(out.strip())
    print("[完成] 代码与数据同步成功！")


def step_setup(client: paramiko.SSHClient, remote_dir: str, python_bin: str) -> None:
    """远程安装核心训练依赖并验证 CUDA 可用性。"""
    print("[SSH] 正在安装远程依赖并校验 CUDA...")
    cmd = (
        f"bash -lc 'if [ -f /etc/network_turbo ]; then source /etc/network_turbo; fi; "
        f"cd {remote_dir} && {python_bin} -m pip install -q ultralytics pyyaml tqdm seaborn pandas matplotlib && "
        f"{python_bin} -c \"import torch, ultralytics; print(\\\"Torch:\\\", torch.__version__, \\\"CUDA:\\\", torch.cuda.is_available(), \\\"GPU:\\\", torch.cuda.get_device_name(0) if torch.cuda.is_available() else \\\"None\\\")\"'"
    )
    _, out, _ = exec_remote(client, cmd)
    print(out.strip())


def step_train(client: paramiko.SSHClient, remote_dir: str, train_cfg: dict) -> None:
    """在远程后台以 nohup 方式顺序运行方案 A 消融实验（支持断点续训）。"""
    python_bin = train_cfg.get("python_bin", "python")
    epochs = int(train_cfg.get("epochs", 100))
    batch = int(train_cfg.get("batch", 16))
    imgsz = int(train_cfg.get("imgsz", 640))
    device = str(train_cfg.get("device", "0"))
    exps = train_cfg.get("experiments", [])
    exp_arg = f"--exp {' '.join(exps)}" if exps else "--all"

    log_file = posixpath.join(remote_dir, "remote_train.log")
    pid_file = posixpath.join(remote_dir, "remote_train.pid")
    cmd = (
        f"bash -lc 'if [ -f /etc/network_turbo ]; then source /etc/network_turbo; fi; "
        f"cd {remote_dir} && "
        f"setsid {python_bin} -u scripts/02_train_experiment.py {exp_arg} "
        f"--epochs {epochs} --batch {batch} --imgsz {imgsz} --device {device} --skip-done "
        f"> {log_file} 2>&1 < /dev/null & echo $! > {pid_file}; cat {pid_file}' >/tmp/scb_launch.out 2>&1 && cat /tmp/scb_launch.out"
    )
    _, out, _ = exec_remote(client, cmd)
    print(f"[已启动] 远程训练任务已在后台运行，PID = {out.strip()}")
    print(f"可使用以下命令随时查看实时日志：\n  python scripts/03_remote_ssh_train.py --step logs")


def step_status(client: paramiko.SSHClient, remote_dir: str) -> None:
    """汇总展示远程已完成实验的精确指标、活跃进程与当前最新 epoch 进度。"""
    import json

    _, out_files, _ = exec_remote(
        client, f"ls -1 {remote_dir}/outputs/runs/*/summary_metrics.json 2>/dev/null", check=False
    )
    print("=== 已完成消融实验汇总 ===")
    completed = 0
    for fpath in sorted(out_files.splitlines()):
        fpath = fpath.strip()
        if not fpath:
            continue
        _, raw_json, _ = exec_remote(client, f"cat {fpath}", check=False)
        try:
            d = json.loads(raw_json)
            completed += 1
            print(
                f"  [{completed}] {d['display_name']:<32s} | "
                f"Params={d['params_m']:5.2f}M | P={d['precision']*100:5.2f}% | "
                f"R={d['recall']*100:5.2f}% | mAP50={d['map50']*100:5.2f}% | "
                f"mAP50-95={d['map50_95']*100:5.2f}% | {d['train_time_sec']:5.1f}s"
            )
        except Exception:
            pass
    if completed == 0:
        print("  (暂无已完成的实验)")

    print("\n=== 当前进程与 GPU 状态 ===")
    _, out_ps, _ = exec_remote(
        client,
        f"ps aux | grep 02_train_experiment | grep -v grep || echo 'NO_ACTIVE_TRAIN_PROCESS'; "
        f"nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv",
        check=False,
    )
    print(out_ps.strip())

    print("\n=== 最近阶段与训练进度 ===")
    log_file = posixpath.join(remote_dir, "remote_train.log")
    _, out_stage, _ = exec_remote(
        client,
        f"grep -E '开始训练:|全部所选实验已结束|Traceback|Error' {log_file} 2>/dev/null | tail -n 10; "
        f"echo '---'; tr '\\r' '\\n' < {log_file} 2>/dev/null | grep -E '/100 |all ' | tail -n 6",
        check=False,
    )
    print(out_stage.strip())


def step_logs(client: paramiko.SSHClient, remote_dir: str, tail_lines: int = 40) -> None:
    """检查远程训练进程状态、GPU 利用率与最新日志。"""
    pid_file = posixpath.join(remote_dir, "remote_train.pid")
    log_file = posixpath.join(remote_dir, "remote_train.log")
    cmd = (
        f"echo '=== PROCESS ==='; "
        f"if [ -f {pid_file} ]; then PID=$(cat {pid_file}); ps -p $PID -o pid,etime,cmd || echo '进程已结束'; else echo '尚无 PID 记录'; fi; "
        f"echo '=== GPU ==='; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv; "
        f"echo '=== LOG TAIL ==='; tail -n {tail_lines} {log_file} 2>/dev/null || echo '尚无日志文件'"
    )
    _, out, _ = exec_remote(client, cmd, check=False)
    print(out)


def step_fetch(client: paramiko.SSHClient, remote_dir: str) -> None:
    """将远程训练产出的最优权重、指标汇总表与训练曲线打包拉回本地 outputs/。"""
    remote_bundle = posixpath.join(remote_dir, "remote_outputs_bundle.tar.gz")
    pack_cmd = (
        f"cd {remote_dir} && "
        f"tar -czf {remote_bundle} "
        f"outputs/reports/ablation_summary.csv "
        f"outputs/runs/*/weights/best.pt "
        f"outputs/runs/*/summary_metrics.json "
        f"outputs/runs/*/results.csv "
        f"outputs/runs/*/confusion_matrix*.png "
        f"outputs/runs/*/BoxPR_curve.png "
        f"outputs/runs/*/results.png 2>/dev/null || true"
    )
    exec_remote(client, pack_cmd, check=False)

    sftp = client.open_sftp()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            local_bundle = Path(tmpdir) / "remote_outputs_bundle.tar.gz"
            print(f"[SFTP] 正在拉回远程训练产物 -> {PROJECT_ROOT / 'outputs'}")
            sftp.get(remote_bundle, str(local_bundle))
            with tarfile.open(local_bundle, "r:gz") as tf:
                tf.extractall(PROJECT_ROOT, filter="data")
    finally:
        sftp.close()
        exec_remote(client, f"rm -f {remote_bundle}", check=False)

    # 自动把最优最终模型权重复制到 outputs/weights/best.pt 供本地 ONNX 导出与 UI 直接加载
    for cand_exp in ("exp7_yolo11s_ema_hr960", "exp6_yolo11s_scb_final", "exp2_yolo11s"):
        final_best = PROJECT_ROOT / "outputs/runs" / cand_exp / "weights/best.pt"
        if final_best.exists():
            dst_weights = PROJECT_ROOT / "outputs/weights"
            dst_weights.mkdir(parents=True, exist_ok=True)
            shutil.copy2(final_best, dst_weights / "best.pt")
            print(f"[完成] 最优模型权重 ({cand_exp}) 已同步至: {dst_weights / 'best.pt'}")
            break
    print("[完成] 所有远程训练产物已成功拉回本地 outputs/ 目录！")


def main() -> None:
    parser = argparse.ArgumentParser(description="SSH 云端 GPU 服务器全自动训练调度工具")
    parser.add_argument(
        "--step",
        required=True,
        choices=["check", "sync", "setup", "train", "status", "logs", "fetch"],
        help="执行步骤",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/remote_ssh.yaml",
        help="SSH 配置文件路径",
    )
    parser.add_argument("--tail", type=int, default=40, help="logs 步骤显示的日志行数")
    args = parser.parse_args()

    cfg = load_ssh_config(args.config)
    ssh_cfg = cfg["ssh"]
    train_cfg = cfg.get("training", {})
    remote_dir = ssh_cfg["remote_project_dir"]

    client = create_ssh_client(ssh_cfg)
    try:
        if args.step == "check":
            step_check(client, remote_dir)
        elif args.step == "sync":
            step_sync(
                client,
                remote_dir,
                upload_dataset=bool(train_cfg.get("upload_dataset", True)),
                python_bin=train_cfg.get("python_bin", "python3"),
            )
        elif args.step == "setup":
            step_setup(client, remote_dir, python_bin=train_cfg.get("python_bin", "python"))
        elif args.step == "train":
            step_train(client, remote_dir, train_cfg)
        elif args.step == "status":
            step_status(client, remote_dir)
        elif args.step == "logs":
            step_logs(client, remote_dir, tail_lines=args.tail)
        elif args.step == "fetch":
            step_fetch(client, remote_dir)
    finally:
        client.close()


if __name__ == "__main__":
    main()
