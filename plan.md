# 基于 YOLO 的课堂行为检测与专注度分析 —— 深度学习结课课题执行计划（最终定稿版）

## 1. 课题目标与总体架构（Goal Description）

本课题面向真实大学教室监控场景（存在**后排小目标密集、人体与桌椅严重遮挡、行为类别长尾不均衡、低头与看书语义相近**等核心难点），基于开源课堂行为数据集 [Whiffe/SCB-dataset](https://github.com/Whiffe/SCB-dataset) 的 **SCB3-U（大学课堂 6 类）** 子集，采用**方案 A（论文级完整改进与消融实验）**，构建一套端到端的**“数据自动化接入与清洗 → YOLO 课堂场景定制改进 → SSH 云端 GPU 全自动消融训练 → 多目标时序跟踪 → 课堂/个体专注度量化分析 → 高颜值交互式可视化演示平台”**完整系统。

针对本机**无独立 GPU（纯 CPU：13th Gen Intel Core i5-13500H）**的硬件条件，架构采用**“本地 CPU 全流程开发、单元测试、烟雾验证与 ONNX 加速演示 + SSH 云端 GPU 全自动远程训练与结果回传”**的协同工作流，在前期开发调试阶段零云端费用，待全部代码验证无误后通过 SSH 脚本一键在云端 2–3 小时跑完全部 6 组消融实验并自动拉回本地。

### 系统总体架构图

```mermaid
flowchart LR
    A["SCB3-U 下载与自动解压接入"] --> B["数据体检 (EDA) 与防泄露划分"]
    B --> C["本地 CPU 模块单测与烟雾训练"]
    C --> D["SSH 自动推送代码与数据至云端 GPU"]
    D --> E["云端 GPU 全自动运行 6 组消融实验"]
    E --> F["自动拉回最优权重与消融日志"]
    F --> G["本地 ONNX CPU 加速导出"]
    G --> H["YOLO + ByteTrack 检测跟踪与专注度引擎"]
    F --> I["300 DPI 学术图表与对比报表"]
    H --> J["高颜值 Streamlit 双主题可视化演示平台"]
    I --> J
```

---

## 2. 已确认最终配置与本机环境报告（Finalized Scope & Environment Audit）

> [!NOTE]
> 所有核心技术选型与环境策略均已全部确认定案，审阅无误后即可直接按第 4 节路线图启动实施。

### 2.1 最终确认决策清单
| 决策项 | 最终选定方案 | 工程落地要点 |
| :--- | :--- | :--- |
| **数据集** | **SCB3-U（6 类）** | 提供官方源下载引导 + 全自动多格式解压、结构适配、类别归一化与清洗脚本 `00_download_and_ingest.py` |
| **本地运行环境** | **系统 Python 3.12.6** | 直接复用本机已预装的 `torch 2.11.0`, `ultralytics 8.4.47`, `onnxruntime 1.30.0`, `streamlit 1.58.0`, `plotly 6.8.0` 等核心包，仅轻量补充 `pytest`/`py7zr`/`paramiko` |
| **云端训练方式** | **SSH 云端 GPU 服务器（如 AutoDL）** | 编写 `scripts/03_remote_ssh_train.py`，自动完成上传、远程依赖安装、后台 6 组消融串行训练、日志监控与结果一键拉回 |
| **算法创新路线** | **方案 A（论文级完整方案）** | 横向对比（`YOLOv8s` vs `YOLO11s`）+ `EMA` 注意力 + `P2`/`SPD-Conv` 小目标增强 + 课堂先验增强优化 + 完整 6 组消融实验 |
| **交付形态与 UI** | **高颜值可视化演示平台 + 论文素材** | 深度定制 Streamlit + Plotly（深空科研大屏 / 浅色学术论文双主题、毛玻璃卡片、仪表盘、动态专注度曲线、消融看板与报告导出） |

### 2.2 本机软硬件环境实测清单
| 检查项 | 实测结果 | 适配说明 |
| :--- | :--- | :--- |
| **操作系统** | Windows 11 (`10.0.26300-SP0`) | 全路径兼容 Windows，中文图像标注采用 `Pillow` 避免 OpenCV 乱码 |
| **处理器 (CPU)** | **13th Gen Intel Core i5-13500H**（12 核 16 线程） | 导出 ONNX 并经 `onnxruntime 1.30.0` 加速后，支持流畅的本地实时演示 |
| **内存与磁盘** | 内存 **15.73 GB** / D 盘剩余 **535.97 GB** | 数据集、训练回传权重与视频缓存全部放于 D 盘工作区，空间充裕 |
| **Python 解释器** | `C:\Users\36886\AppData\Local\Programs\Python\Python312\python.exe` (3.12.6) | 核心依赖已就绪，缺失工具仅需数秒补充安装 |

---

## 3. 详细技术方案与模块设计（Proposed Changes）

### 模块一：SCB3-U 数据集下载、解压与自动化接入流程

经实测核查 `Whiffe/SCB-dataset` 官方 README 与 HuggingFace 镜像仓：
- **SCB3-U（大学课堂 6 类数据）官方源**为作者维护的百度网盘直链：`https://pan.baidu.com/s/14L87G1ACF--vG7sNjKB77w?pwd=qg8k`（提取码：`qg8k`）。
- 若后期租用 **AutoDL**，也可利用平台自带的百度网盘高速拉取功能直接在云端拉取，免去本地上传带宽。

#### [NEW] `scripts/00_download_and_ingest.py` & `src/data/ingest.py`
1. **下载引导与样例兜底**：
   - 自动检测 `data/raw/` 下的 SCB3-U 压缩包或已解压目录；若未到位，打印清晰指引并支持 `--init-synthetic-demo` 生成微型合规演示集，确保您在下载网盘压缩包期间即可先行验证全套代码与 UI 界面。
2. **全自动解压与目录归一化**：
   - 支持 `.zip` / `.tar.gz` / `.7z` / `.rar` 一键解压至 `data/raw/extracted/`（自动处理 Windows 中文路径编码）。
   - 递归探测任意目录结构（`images/labels` 嵌套、混合文件夹、`VOC XML` 或 `COCO JSON` 标注），自动转换为标准 YOLO `.txt` 格式，并强制统一 **SCB3-U 6 类 ID 映射**（生成 `configs/scb3u.yaml`）：
     - `0: hand-raising`（举手）
     - `1: reading`（阅读）
     - `2: writing`（书写）
     - `3: using phone`（玩手机）
     - `4: bowing the head`（低头）
     - `5: leaning over the table`（趴桌）

#### [NEW] `src/data/eda.py`, `src/data/split.py`, `scripts/01_prepare_data.py`
- **数据体检与清洗**：过滤损坏图片、剔除孤立/越界标签框（$0 \le x_c, y_c, w, h \le 1$ 且 $w, h > 0$），输出 `outputs/reports/data_audit.json`。
- **防视频帧泄露划分**：按文件名场景/视频前缀执行 **Group Stratified Split**，按 `8 : 1 : 1` 划分为 `train / val / test`（同时支持保留官方 `train/val` 划分模式），防止相邻视频帧跨集泄露。
- **论文级 300 DPI EDA 图表**：自动输出 6 类样本柱状图、目标像素尺度与 COCO 小目标（$< 32^2$）占比饼图、目标中心点空间热力图。

---

### 模块二：项目工程目录结构

```text
d:\淮大\大四\深度学习课题\
├── configs/
│   ├── scb3u.yaml                      # [NEW] SCB3-U 6 类 YOLO 数据集配置
│   ├── concentration_weights.yaml      # [NEW] 行为专注度权重、配色与预警阈值配置
│   ├── remote_ssh.example.yaml         # [NEW] SSH 云端 GPU 服务器连接配置模板（真实配置不入 Git）
│   └── models/
│       ├── yolo11s_ema.yaml            # [NEW] Exp-3: YOLO11s + EMA 注意力
│       ├── yolo11s_p2.yaml             # [NEW] Exp-4: YOLO11s + P2/SPD 小目标增强
│       └── yolo11s_scb_final.yaml      # [NEW] Exp-5/6: 完整改进模型 (EMA + P2/SPD)
├── data/                               # 存放原始下载包与清洗后标准 YOLO 数据集
│   ├── raw/
│   └── processed/
├── src/
│   ├── __init__.py                     # [NEW]
│   ├── data/
│   │   ├── ingest.py                   # [NEW] 多格式解压、目录探测与 6 类映射
│   │   ├── eda.py                      # [NEW] 数据体检、清洗与 300 DPI 学术图生成
│   │   └── split.py                    # [NEW] 防视频帧泄露分层划分
│   ├── models/
│   │   ├── attention.py                # [NEW] 轻量级注意力模块 (EMA, CBAM)
│   │   ├── blocks.py                   # [NEW] 空间到深度卷积 (SPDConv) 小目标保留模块
│   │   ├── registry.py                 # [NEW] 非侵入式向 Ultralytics 动态注册自定义模块
│   │   └── exporter.py                 # [NEW] 导出 ONNX 并基准测试 CPU 加速 FPS
│   └── analytics/
│       ├── concentration.py            # [NEW] 帧级 FCI + EMA 平滑 + ByteTrack 个体跟踪与预警
│       └── visualizer.py               # [NEW] Pillow 中文高清渲染、语义色框与 HUD 状态条
├── scripts/
│   ├── 00_download_and_ingest.py       # [NEW] 下载引导、自动解压与标准化接入
│   ├── 01_prepare_data.py              # [NEW] 数据清洗、EDA 绘图与防泄露划分入口
│   ├── 02_train_experiment.py          # [NEW] 统一训练与消融调度（支持本地 --smoke-test 与云端全量 GPU）
│   ├── 03_remote_ssh_train.py          # [NEW] SSH 全自动上云脚本（同步/配环境/后台训练/查日志/拉回结果）
│   ├── 04_evaluate_report.py           # [NEW] 批量测试集评估、混淆矩阵、PR 曲线与难例对比图导出
│   └── 05_infer_video.py               # [NEW] 视频离线推理、跟踪与专注度报表生成
├── app/
│   ├── dashboard.py                    # [NEW] 高颜值 Streamlit 双主题演示平台主入口
│   ├── styles.py                       # [NEW] 自定义 CSS（深空科研风 / 浅色学术风、毛玻璃卡片）
│   └── components.py                   # [NEW] Plotly 仪表盘、动态双曲线、预警卡片与消融实验看板
├── tests/
│   ├── test_data_pipeline.py           # [NEW] 解压映射、标签校验与防泄露划分单元测试
│   ├── test_custom_modules.py          # [NEW] 自定义模块前向维度与 6 组 YAML 模型实例化测试
│   └── test_concentration.py           # [NEW] 专注度公式边界、平滑与超时分心预警单元测试
├── outputs/                            # 云端回传权重、消融汇总表、300 DPI 学术图、导出视频与报告
├── .gitignore                          # [NEW] 保护 remote_ssh.yaml 凭证与大体积数据文件
├── requirements.txt                    # [NEW] 依赖清单（本地与云端统一）
└── README.md                           # [NEW] 完整复现手册、SSH 一键训练指引与答辩演示说明
```

---

### 模块三：方案 A 算法改进与 SSH 云端全自动训练流水线

#### 1. 课堂场景针对性网络改进（`src/models/`）
通过 `registry.py` 动态注入 `ultralytics.nn.tasks`，不改动任何第三方库源码，确保本地 CPU 与远程 Linux GPU 100% 行为一致：
- **改进点 A — 高效多尺度注意力（`EMA` / `CBAM`）**：插入 Backbone 输出及 Neck 融合节点，跨空间聚合多尺度上下文，抑制课桌、书本、幕布干扰，聚焦举手、低头、手持手机等局部细微动作，参数增量 $< 0.1\text{M}$。
- **改进点 B — 小目标感知增强（`P2` 检测层 + `SPDConv`）**：
  - 在 Neck 融合 stride=4 浅层高分辨率特征图，新增 **P2（$160\times 160$）小目标检测头**，大幅提升教室后排小目标学生的召回率。
  - 在浅层下采样引入 **SPD-Conv**（空间到深度重组卷积），保留微弱像素细节不因跨步卷积丢失。
- **改进点 C — 课堂先验增强与训练调优**：
  - 关闭上下翻转 `flipud=0.0`（保持姿态重力语义）；启用 `mosaic=1.0`（末期 `close_mosaic=15`）+ `copy_paste=0.15` 缓解 `using phone` 等小样本类别不均衡；Cosine 退火学习率 + 混合精度 AMP。

#### 2. 方案 A 完整 6 组对比与消融实验矩阵
| 实验编号 | 实验名称 | 模型架构 | EMA 注意力 | P2/SPD 小目标增强 | 课堂先验增强/调优 | 记录指标 |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **Exp-1** | 横向基线 1 | `YOLOv8s` | — | — | — | P, R, mAP@0.5, mAP@0.5:0.95, Params, GFLOPs, FPS |
| **Exp-2** | 主对比基线 | `YOLO11s` | — | — | — | 同上 |
| **Exp-3** | 消融组 1 | `YOLO11s + EMA` | ✓ | — | — | 验证注意力对遮挡/背景噪声的抑制效果 |
| **Exp-4** | 消融组 2 | `YOLO11s + P2/SPD` | — | ✓ | — | 验证小目标层对后排 Recall 与小目标 AP 的增益 |
| **Exp-5** | 消融组 3 | `YOLO11s + EMA + P2/SPD` | ✓ | ✓ | — | 验证双模块协同效应与计算开销 |
| **Exp-6** | **最终模型** | `YOLO11s-SCB` | ✓ | ✓ | ✓ | 最终交付权重（含 6 类细项 AP 与难例对比） |

#### 3. 本地 CPU 烟雾验证 + SSH 云端 GPU 全自动训练闭环
1. **本地零成本烟雾验证**：运行 `python scripts/02_train_experiment.py --all --smoke-test`（微型抽样 32 图、`imgsz=320`、`epochs=2`、`batch=4`），1–2 分钟内在本机 i5-13500H 上确认 6 组模型架构与训练/验证管线零报错。
2. **SSH 全自动远程训练（`scripts/03_remote_ssh_train.py`）**：
   待您准备好数据并租用按小时计费 GPU 实例（如 AutoDL RTX 3090/4090，全套约 1.5–2.5 小时）后，仅需填入 `configs/remote_ssh.yaml`（已加入 `.gitignore` 防泄露），即可由我直接执行以下自动化流水线：
   - `--step sync`：通过 `sftp`/`scp` 自动压缩并推送项目代码与清洗后的 `data/processed/`（若云服务器已通过网盘直拉数据则自动跳过数据上传）。
   - `--step setup`：远程检测 CUDA GPU 并一键安装项目依赖。
   - `--step train`：远程使用 `nohup` 后台顺序跑完 Exp-1 ~ Exp-6（内置**断点续训检查**，已完成实验自动跳过，支持单组或全量运行），日志实时落盘。
   - `--step status` / `--step logs`：远程查询 GPU 利用率与最新训练 epoch/mAP 进度。
   - `--step fetch`：训练完成后自动将最优权重 `best.pt`、全部实验指标 `ablation_summary.csv`、训练曲线与预测样例压缩拉回本地 `outputs/`，随后您即可立即释放云服务器停止计费。
3. **本地 CPU ONNX 加速导出（`src/models/exporter.py`）**：将回传的最优权重 `best.pt` 导出为 `.onnx`，利用本机 `onnxruntime 1.30.0` + Intel 13 代 CPU 实现 **2.5x–4x 推理提速**。

---

### 模块四：课堂专注度量化分析与时序跟踪引擎

#### [NEW] `configs/concentration_weights.yaml` 与 `src/analytics/concentration.py`

#### 1. SCB3-U 6 类行为专注度映射体系
| 行为类别 | 英文标签 | 行为极性 | 基础专注度分值 $s_c$ | UI 语义配色 | 学术设定依据 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| 举手 | `hand-raising` | 高度正向 | `1.00` | 翠绿 `#10B981` | 主动课堂互动，专注度最高 |
| 书写 | `writing` | 正向专注 | `0.90` | 亮青 `#06B6D4` | 记笔记或课堂练习，深度投入 |
| 阅读 | `reading` | 正向专注 | `0.85` | 天蓝 `#38BDF8` | 阅读教材讲义，稳定听讲 |
| 低头 | `bowing the head` | 中性偏低 | `0.35` | 琥珀 `#F59E0B` | 存在看书与走神的视觉歧义，赋中低分而非归零 |
| 趴桌 | `leaning over the table` | 负向疲劳 | `0.15` | 亮橙 `#F97316` | 明显倦怠或瞌睡状态 |
| 玩手机 | `using phone` | 高度分心 | `0.05` | 珊瑚红 `#EF4444` | 明确与课堂无关的强分心行为 |

#### 2. 帧级整体专注度指数（FCI）与 EMA 时序平滑
对于第 $t$ 帧中检测到的 $N_t$ 个学生目标（置信度 $\text{conf}_i \ge \tau$）：

$$\text{FCI}_{\text{raw}}(t) = \frac{\sum_{i=1}^{N_t} \text{conf}_i \cdot s_{c_i}}{\sum_{i=1}^{N_t} \text{conf}_i} \times 100$$

视频流引入指数移动平均（EMA）消除单帧误检毛刺：

$$\text{FCI}_{\text{smooth}}(t) = \alpha \cdot \text{FCI}_{\text{raw}}(t) + (1 - \alpha) \cdot \text{FCI}_{\text{smooth}}(t - 1), \quad \alpha = 0.2$$

#### 3. 基于 `ByteTrack` 的个体级追踪与持续分心预警
- 结合 `ByteTrack` 持久化分配每位学生 `track_id`，维护滑动窗口 $W$（默认 30 秒）内的个体行为轨迹。
- **持续分心预警**：当同一 `track_id` 连续超过 $T_{\text{warn}}$ 秒（默认 10 秒）被持续判定为 `using phone` 或 `leaning over the table` 时，触发预警事件、红色高亮框提示并抓取预警帧卡片。
- **分级标准**：🟢 高度专注（$\ge 80$）、🟡 一般专注（$60 \sim 79$）、🔴 低专注/需关注（$< 60$）。

---

### 模块五：高颜值可视化演示平台 UI/UX 专项设计

#### [NEW] `app/dashboard.py`, `app/styles.py`, `app/components.py`, `src/analytics/visualizer.py`

基于本机已安装的 `streamlit 1.58.0`、`streamlit-option-menu 0.4.0` 与 `plotly 6.8.0`，打造**答辩级高颜值界面**：

1. **双主题与玻璃拟态美学（`app/styles.py`）**：
   - **深空科研大屏模式（默认，适合答辩投屏）**：深海藏青底色（`#0B1120`）+ 半透明毛玻璃 KPI 卡片（`backdrop-filter: blur(12px)` + 细微发光边框）+ 霓虹语义点缀色。
   - **纯白学术论文模式（一键切换，适合直接截图放论文）**：高对比度浅灰白底（`#F8FAFC`）+ 极简卡片阴影，所有 Plotly 图表自动适配主题配色。
   - 定制渐变 Hero Banner + 系统运行状态徽章（模型版本、ONNX CPU 加速状态、设备标识）；隐藏 Streamlit 默认冗余水印与彩条；图像画面由 `Pillow` 绘制清晰中文圆角标签与右上角半透明专注度 HUD 状态条。
2. **四大精致导航模块（左侧 `streamlit-option-menu`）**：
   - **📸 单图精析工作台**：拖拽上传或一键体验样例 → 左右分屏对比原图与高质感标注图 → Plotly 环形专注度仪表盘（Gauge Chart）、6 类行为渐变水平条形图、正向/中性/分心三态胶囊进度条与中文课堂诊断建议。
   - **🎬 视频动态追踪分析**：上传课堂视频或内置示例 → 跳帧步长与进度条控制 → 标注视频回放 + **Plotly 交互式“时间–课堂专注度双曲线（原始 vs EMA 平滑）”** + 行为占比堆叠面积图 + **分心预警抓拍画廊** + MP4/CSV/JSON 一键导出。
   - **📊 方案 A 消融实验看板**：答辩现场一站式展示 Exp-1 ~ Exp-6 对比数据表、多维雷达图（精度/召回/速度/轻量化）、6 类 AP 细项柱状图、混淆矩阵与**基线 vs 改进模型难例对比画廊**。
   - **⚙️ 专注度权重与推理实验室**：自由切换 `.onnx`/`.pt` 权重、调节 `conf`/`IoU` 阈值、实时拖动 6 类行为专注度权重滑块与预警时长阈值，即时观测专注度变化（支撑答辩灵敏度演示）。

---

## 4. 分阶段执行路线图（Execution Roadmap）

```mermaid
flowchart TD
    P0["Phase 0: 工程骨架与轻量依赖补齐 (本地 CPU)"] --> P1["Phase 1: SCB3-U 下载接入、清洗与 EDA 绘图 (本地 CPU)"]
    P1 --> P2["Phase 2: 方案 A 自定义模块、单测与 CPU 烟雾验证 (本地 CPU)"]
    P2 --> P3["Phase 3: SSH 自动化脚本与云端 GPU 6 组消融训练 (SSH GPU)"]
    P3 --> P4["Phase 4: 专注度量化引擎与 ByteTrack 集成 (本地 CPU)"]
    P4 --> P5["Phase 5: 高颜值双主题 Streamlit 平台与 ONNX 加速 (本地 CPU)"]
    P5 --> P6["Phase 6: 全量测试、300 DPI 论文图表与结题文档 (本地 CPU)"]
```

- **Phase 0（本地）**：搭建完整工程目录、`requirements.txt`、`.gitignore`，基于系统 **Python 3.12.6** 补充安装 `pytest`、`py7zr`、`paramiko`（用于 SSH 自动化）。
- **Phase 1（本地）**：开发并验证 `00_download_and_ingest.py` 与 `01_prepare_data.py`（含样例数据自检模式）；待您将 SCB3-U 放入 `data/raw/` 后一键解压清洗、防泄露划分并导出全套 300 DPI EDA 图表。
- **Phase 2（本地）**：实现 `EMA`/`CBAM` 注意力与 `P2`/`SPDConv` 小目标模块及动态注册，完成 6 组 YAML 配置，运行 `pytest` 与本地 CPU `--smoke-test` 确保零报错。
- **Phase 3（本地编写 + SSH 云端执行）**：完成 `03_remote_ssh_train.py`；待数据到位且您租好 SSH GPU 实例后，自动执行同步、远程训练 Exp-1 ~ Exp-6 并拉回权重与评估数据，运行 `04_evaluate_report.py` 产出全部 300 DPI 消融对比图。
- **Phase 4（本地）**：实现 `ConcentrationAnalyzer`（FCI + EMA 平滑 + ByteTrack 个体跟踪与分心预警）与 `visualizer.py` 中文高清渲染器。
- **Phase 5（本地）**：完成高颜值双主题 `app/dashboard.py`、导出最优模型 ONNX 实现本地 CPU 加速演示与视频端到端联调。
- **Phase 6（本地）**：执行全量 `pytest` 断言与 UI 视觉走查，生成 `README.md` 与 `walkthrough.md` 结题总结。

---

## 5. 验证计划（Verification Plan）

### 自动化测试（Automated Tests）
```bash
pytest tests/ -v
```
- `tests/test_data_pipeline.py`：验证解压目录探测、SCB3-U 6 类 ID 映射一致性、越界标签清洗与分组划分防泄露断言。
- `tests/test_custom_modules.py`：验证 `EMA`、`CBAM`、`SPDConv` 前向输出维度无误且无 NaN，全部 6 组实验 YAML 均可被 `ultralytics.YOLO(...)` 实例化并完成前向/反向步进。
- `tests/test_concentration.py`：验证空帧无除零异常、纯正向/纯分心边界得分、EMA 平滑收敛特性、以及连续分心超阈值触发/复位预警。
- **本地 CPU 端到端烟雾测试**：验证 `02_train_experiment.py --smoke-test`、`exporter.py`（ONNX 导出及数值一致性校验）与 `05_infer_video.py`。

### 人工与美学核验清单（Manual Verification）
1. **CPU 推理性能核验**：在本机 i5-13500H 上对比 `.pt` 与导出 `.onnx` 的单帧耗时（ms）与 FPS，确认演示流畅。
2. **UI 界面视觉走查**：运行 `streamlit run app/dashboard.py`，完整核验深浅双主题切换、毛玻璃卡片布局、中文标签与 HUD 清晰度、Plotly 仪表盘/动态双曲线交互、消融实验看板及报告下载功能。
3. **论文图表清晰度核验**：检查 `outputs/figures/` 下所有 300 DPI 图表的中文排版、字号与图例布局，确保可直接用于结课论文与答辩 PPT。
