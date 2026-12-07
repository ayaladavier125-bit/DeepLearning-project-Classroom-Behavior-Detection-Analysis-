# 基于改进 YOLO 的课堂行为检测与专注度智能分析系统

本项目为深度学习课程结课课题完整工程与实验实现。围绕真实大学教室监控场景中的**后排小目标密集、桌椅人体遮挡、行为类别不均衡、密集框标签遮挡**等痛点，基于开源数据集 [Whiffe/SCB-dataset](https://github.com/Whiffe/SCB-dataset)（**SCB3-U 大学课堂 6 类行为**）构建了**“自动化数据清洗与防泄露划分 → 注意力与高分辨率小目标改进 → SSH 云端 GPU 消融实验 → 可解释课堂专注度量化 → 纯白科研风交互演示平台”**全流程系统。

![课堂行为检测与防碰撞中文 HUD 实测效果](outputs/figures/demo_clean_labels_40030072.jpg)

---

## 核心特性

- **防泄露数据工程与 300 DPI EDA**：支持多格式压缩包自动解压与类别同义词映射，按时序视频块执行分层划分杜绝相邻帧跨集泄露，自动生成类别分布、尺度分布（量化证明 `19.35%` 小目标占比）与空间热力图。
- **非侵入式改进与多组消融实验**：通过运行时动态注册向 Ultralytics 注入 `EMA` 多尺度注意力与 `SPDConv` + `P2` 小目标模块；在云端 RTX 3090 完成 **7 组 × 100 Epochs** 对比与消融实验（覆盖 `YOLOv8s`、`YOLO11s` 及改进变体）并在独立测试集完成盲测。
- **课堂专注度量化模型（FCI）**：融合检测置信度加权与行为极性分值（`举手 1.00 / 书写 0.98 / 阅读 0.95 / 低头 0.55 / 趴桌 0.22 / 玩手机 0.15`），划分高度专注（`≥ 75`）、一般专注（`55 ~ 74.9`）、低专注（`< 55`）三级状态并自动生成诊断建议。
- **高颜值纯白科研演示平台**：基于 Streamlit + Plotly 打造，集成单图精析（跨类别 NMS 去重 + 双图层防碰撞中文标签 + HUD 面板）、消融实验交互看板与权重灵敏度实验室，仓库已预置最优 `best.pt` 与 `best.onnx` 权重，克隆后即可本地直接体验。

---

## 实验结果汇总（SCB3-U 真实数据 · RTX 3090 100 Epochs）

### 1. 数据集体检统计（`0.671k_university_yolo_Dataset`）
- **有效样本**：`671` 张 1920×1080 真实高校教室全景图，共 `19,766` 个有效标注框（场均 `29.46` 名学生）。
- **尺度统计（等效 640×640）**：小目标（`<32²`）`3,825` 个（`19.35%`）、中目标 `15,396` 个（`77.89%`）、大目标 `545` 个（`2.76%`）。
- **防泄露划分**：`train` `533` 张（`15,510` 框）/ `val` `69` 张（`2,152` 框）/ `test` `69` 张（`2,104` 框）。

### 2. 对比与消融实验成绩单

| 实验模型 | EMA | P2/SPD | 课堂增强 | Params (M) | Val P | Val R | Val mAP@0.5 | Val mAP@0.5:0.95 | Test mAP@0.5 | Test mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp-1: `YOLOv8s` (横向基线) | — | — | — | 11.17 | 85.44% | **89.99%** | 90.15% | 71.28% | 90.74% | 72.37% |
| Exp-2: `YOLO11s` (主基线) | — | — | — | **9.46** | 87.25% | 88.82% | **90.85%** | 71.93% | **91.82%** | **73.17%** |
| Exp-3: `YOLO11s + EMA` | ✓ | — | — | 9.48 | 87.23% | 85.66% | 90.20% | 69.81% | 91.08% | 70.75% |
| Exp-4: `YOLO11s + P2/SPD` | — | ✓ | — | 10.02 | 89.50% | 82.93% | 90.23% | 69.01% | 90.58% | 70.34% |
| Exp-5: `YOLO11s + EMA + P2/SPD` | ✓ | ✓ | — | 10.07 | 84.69% | 87.58% | 89.94% | 69.48% | 90.80% | 70.45% |
| Exp-6: `YOLO11s-SCB` (640全改进) | ✓ | ✓ | ✓ | 10.07 | 88.20% | 85.39% | 89.97% | 69.27% | 91.69% | 71.25% |
| **Exp-7: `YOLO11s-EMA-HR960`** | ✓ | — | ✓ | 9.48 | **89.67%** | 86.15% | 90.76% | **71.98%** | 91.50% | 72.99% |

<p align="center">
  <img src="outputs/figures/eda_class_distribution.png" width="48%" alt="课堂行为类别分布" />
  <img src="outputs/figures/ablation_metrics_comparison.png" width="48%" alt="消融实验指标对比" />
</p>

---

## 项目目录结构

```text
├── app/                              # Streamlit 纯白科研风格交互演示平台
│   ├── dashboard.py                  # 主入口（单图精析 / 消融看板 / 权重实验室）
│   ├── components.py                 # Plotly 仪表盘、柱状图、环形图与雷达图组件
│   └── styles.py                     # 界面样式体系与自定义 CSS
├── configs/                          # 数据集、权重标定、模型结构与 SSH 模板配置
│   ├── models/                       # 自定义改进 YOLO 模型结构 YAML（EMA / P2 / 完整版）
│   ├── concentration_weights.yaml    # 6 类行为专注度分值、极性与等级阈值配置
│   ├── remote_ssh.example.yaml       # SSH 云端训练配置模板（真实密钥不入库）
│   └── scb3u.yaml                    # SCB3-U 6 类 YOLO 数据集配置
├── outputs/
│   ├── figures/                      # 300 DPI EDA 图表、消融对比图与实测渲染图
│   ├── reports/                      # 消融汇总 CSV、Markdown 表格与数据审计 JSON
│   ├── runs/                         # 各实验训练曲线 results.csv 与指标 JSON
│   └── weights/                      # 预置最优权重（best.pt / best.onnx）
├── scripts/                          # 全流程命令行脚本（00~06）
├── src/                              # 核心源码包（数据工程 / 自定义网络 / 专注度与渲染）
├── tests/                            # pytest 自动化单元测试（13 项全覆盖）
├── plan.md                           # 课题执行计划文档
└── requirements.txt                  # Python 依赖清单
```

---

## 快速使用指南

### 1. 安装依赖（推荐 Python 3.10–3.12）
```bash
pip install -r requirements.txt
```

### 2. 直接启动可视化演示平台（已内置最优权重 `best.onnx` / `best.pt`）
```bash
streamlit run app/dashboard.py
```
启动后可直接上传任意课堂监控图片，或浏览「消融实验看板」与「权重与超参实验室」。

### 3. 运行自动化单元测试
```bash
pytest tests/ -v
```

### 4. 接入完整 SCB3-U 数据集并本地/云端复现训练
1. 从官方仓库 [Whiffe/SCB-dataset](https://github.com/Whiffe/SCB-dataset) 获取 `0.671k_university_yolo_Dataset.zip` 放入 `data/raw/`：
   ```bash
   python scripts/00_download_and_ingest.py --auto
   python scripts/01_prepare_data.py
   ```
2. 本地 CPU 极速烟雾验证：
   ```bash
   python scripts/02_train_experiment.py --all --smoke-test
   ```
3. 若需使用 SSH GPU 服务器全量复现，复制 `configs/remote_ssh.example.yaml` 为 `configs/remote_ssh.yaml` 填入服务器信息：
   ```bash
   python scripts/03_remote_ssh_train.py --step check
   python scripts/03_remote_ssh_train.py --step sync
   python scripts/03_remote_ssh_train.py --step setup
   python scripts/03_remote_ssh_train.py --step train
   python scripts/06_fetch_final_results.py
   python scripts/04_evaluate_report.py
   ```
