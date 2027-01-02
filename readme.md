# 无人机图传检测

本项目基于 DroneRFa 射频数据集，目标是判断已知机型新录波的单通道 IQ 时间片中是否含有图传信号。当前提供 STFT 和 SCF/FAM 特征预计算、可视化、DeepCluster 清洗与盲审、IQ 归档、固定划分、训练期在线 IQ 增强、[ResNet-18 检测训练](docs/detection_contrastive_learning.md)和[信噪比评估工具](#图传信噪比评估)。

已有正负 IQ 归档和划分清单时，直接[加载 V2 固定划分](#图传检测-iq-固定划分-v2)。本轮共保留 8,658 条样本。图传标签为 1，背景和图传对侧候选标签为 0。原始 T 编码用于追溯来源和分层统计。

原始数据含 25 类，T 编码对应整数 0–24。清洗范围包括 `T0001-T10000` 的 16 类无人机及 `T0000` 背景，排除 `T10001-T11000` 飞控器。本轮有 14 个机型保留了图传正样本。预计算和 H5 导图默认处理输入目录中的全部类别。

清洗时使用 `--rf-mode independent` 保留双路独立候选。图传检测按清洗结果选路，V2 按正样本的实际 `rf_channel` 分层。预计算仍支持按 S 编码选路的历史对照模式。

## 数据集

- DroneRFa 下载链接：[DroneRFa](https://china.scidb.cn/download?fileId=c403fc76444e4b9989e4f3ff570f3b3d&traceId=e1937db6-783a-47dd-9df2-16c869a5dc33)
- 数据集说明文档：`docs/DroneRFa：用于侦测低空无人机的大规模无人机射频信号数据集.pdf`

默认数据路径：

- Windows: `F:/droneRFa`
- macOS: `~/Desktop/dataset/droneRFa`
- Linux: `/mnt/data/wurixin/DroneRFa`

## 运行环境

macOS 上可使用 `~/Desktop/venv` 或 `~/venv-3.12` 运行项目和验证代码。根据本机环境任选一条命令。

```bash
~/Desktop/venv/bin/python scripts/split_detection_iq.py --help
# 或
~/venv-3.12/bin/python scripts/split_detection_iq.py --help
```

Windows 上使用 `droneRFa` conda 环境：

```powershell
conda activate droneRFa
python scripts/split_detection_iq.py --help
```

Git 忽略 `tests/` 目录，新克隆的仓库不包含本地测试。已有用例时，在仓库根目录运行以下命令可检查 IQ 导出、固定划分、组批、预计算、聚类、探针和盲审。测试使用合成数据，缺少 CUDA 时会列出跳过的用例。

```bash
python -m pytest -q tests/regression tests/test_detection_iq_splits.py tests/test_export_detection_iq.py \
  tests/test_float32_loading.py tests/test_iq_augmentation.py tests/test_deepcluster_performance_optimizations.py -rs
```

## 项目目录结构

```text
.
├── AGENTS.md                         # 代码代理协作规则和项目运行约定
├── readme.md                         # 项目说明文档
├── requirements.txt                  # 项目依赖列表
├── scripts/
│   ├── precompute_features.py        # 预计算 STFT 或 SCF/FAM 特征并写入 H5
│   ├── plot_features.py              # 从特征 H5 绘制 STFT 或 SCF/FAM 图
│   ├── plot_raw_fft.py               # 从原始 .mat IQ 绘制单通道或双通道对比 FFT 频谱
│   ├── run_deepcluster_baselines.py  # 正式双路基线，CH0 B0 → 离线 S2 → CH1 A1
│   ├── train_stft_deepcluster.py     # 通用单路 DeepCluster 训练与审核材料生成
│   ├── review_deepcluster_samples.py # 混合簇逐审和可选的双探针误删保护
│   ├── export_deepcluster_manifest.py # 按人工确认决定轻量导出清洗清单、审计报告与处置图
│   ├── export_detection_iq.py        # 按最终清单导出图传检测的单通道正样本或负样本候选 IQ
│   ├── split_detection_iq.py         # 按原始 MAT 生成图传检测 IQ 的固定三集划分
│   ├── train_detection.py            # 单通道 ResNet-18 检测训练及阈值校准
│   ├── evaluate_detection_snr.py     # SNR 估计、离线审核、合成验证与检测评估
│   └── audit_cleaning.py             # 独立清洗盲审抽样与效果评估
├── src/
│   ├── data/
│   │   ├── labels.py                 # 类别定义、T 编码与标签解析
│   │   ├── drone_rfa_io.py           # MAT 读取、RF 选择与 IQ 样本切片
│   │   ├── h5_schema.py              # H5 格式校验、特征参数和按需读取
│   │   ├── h5_index.py               # DeepCluster 的 STFT 候选索引与跨文件校验
│   │   ├── detection_iq_dataset.py   # 按正负样本清单读取 float32 IQ 和二分类标签
│   │   ├── detection_iq_splits.py    # 校验并加载冻结的 IQ 划分
│   │   ├── detection_sampler.py      # 训练期按 MAT、时间片及正例通道配对组批
│   │   └── loader.py                 # IQ 归档和划分子集的 DataLoader
│   ├── cleaning/
│   │   ├── dataset.py                # 候选与背景索引、聚类样本预加载与变换
│   │   ├── clustering.py             # 伪标签聚类、采样、原型头训练与最终拟合
│   │   ├── training_runtime.py       # 设备与精度、STFT 批次传输、全量编码
│   │   ├── diagnostics.py            # 逐轮指标、采样统计与稳定性追踪
│   │   ├── artifacts.py              # 训练权重、执行记录、审核材料与报告写出
│   │   ├── refit.py                  # CH0 离线 S2 背景白化与重聚类
│   │   ├── review.py                 # 样本指纹与人工审核
│   │   ├── pairs.py                  # 双路候选冲突检测与跨通道择优
│   │   ├── export.py                 # 清洗决策与清单导出
│   │   ├── manifest.py               # 清单读取和样本筛选
│   │   ├── visualization.py          # t-SNE 与处置图
│   │   └── audit.py                  # 清洗效果盲审
│   ├── evaluation/                  # 线性功率谱、时频选区、加噪、同 RF 配对与检测指标
│   ├── training/                    # 图传检测训练、验证和监督对比损失
│   ├── models/
│   │   ├── detector.py               # 单通道 ResNet-18 与分类头、投影头
│   │   ├── __init__.py               # 导出 StftCNN
│   │   └── networks.py               # STFT DeepCluster 编码器
│   ├── preprocess/
│   │   ├── config.py                 # 预计算参数
│   │   ├── detection_features.py     # 逐窗 STFT 和在线双视图
│   │   ├── iq_augmentation.py        # 训练集在线 IQ 增强，含 Nyquist 杂散和带边保护
│   │   ├── iq_prefetch.py            # STFT 与 SCF 共用的多进程共享内存 IQ 预读
│   │   ├── precompute.py             # MAT 筛选与特征计算调度
│   │   ├── h5_writer.py              # H5 布局和样本写入
│   │   ├── normalization.py          # 特征归一化
│   │   ├── stft.py                   # STFT 频谱图特征生成
│   │   ├── scf.py                    # 单通道 SCF/FAM 网格生成
│   │   └── fam.py                    # PyTorch FAM/SCF 计算与默认坐标范围，支持 CPU/CUDA/MPS
│   └── utils/
│       ├── logger.py                 # 全局日志与命令记录工具
│       ├── device.py                 # 设备选择与随机种子工具
│       ├── files.py                  # 文件扫描、CSV/JSON 读写与 HDF5 句柄缓存
│       ├── plot.py                   # 通用频谱、STFT/SCF 与盲审可视化工具
│       └── paths.py                  # 输出目录与导图路径约定
├── docs/
│   ├── TODO.md
│   ├── detection_contrastive_learning.md
│   ├── detection_snr_evaluation.md
│   ├── drone_rfa_rf_channel_selection_analysis.md
│   ├── deepcluster_review.md
│   ├── deepcluster_tsne_anomaly_analysis.md
│   ├── T0001-T10000_protocol_survey.md
│   ├── Yan 等 - 2025 - TASE-Net A Novel Robust Deep-Learning Network for Open-Set Few-Shot UAV Recognition.pdf
│   └── DroneRFa：用于侦测低空无人机的大规模无人机射频信号数据集.pdf
└── outputs/
    ├── README.md                     # 统一实验输出目录规划
    ├── logs/                         # 命令与运行日志
    ├── S2_A1_seed43_*/               # 双路清洗、模型权重、审核与盲审产物
    ├── snr/                         # SNR 审核包、合成验证与评估结果
    └── splits/detection_iq_seed42/   # 本轮 IQ 固定划分
```

Git 忽略 `outputs/` 下的生成文件。跨机器复现实验时，请一并保留原始归档、清洗结果及完整的划分目录。

## H5 数据兼容性

默认 H5 目录中的 `16class` 沿用历史名称。各模式的 STFT、SCF/FAM 特征形状均为 `(N, 1, H, W)`。H5 属性 `rf_mode` 记录通道选择模式，逐样本的 `/rf_channel` 记录实际通道。

DeepCluster 建立 STFT 索引时核对各文件的 RF 模式、IQ 切片长度、特征尺寸、FFT 点数、窗长和步长。聚类和清洗导出均要求 `source_sample_idx`。S2 单独读取背景，避免背景样本进入无人机候选索引。已按清单回算的 `independent` 文件不能再次用于候选聚类。

PNG 导出按文件校验 STFT 尺寸或 SCF 坐标轴。旧特征 H5 缺少 `rf_mode` 时，读取器结合非背景文件的 S 编码和实际通道推断历史选路模式。读取过程保留原文件。

## 常用命令

以下命令默认从仓库根目录运行。macOS 可将示例中的 `python` 换成本机虚拟环境解释器（`~/Desktop/venv/bin/python` 或 `~/venv-3.12/bin/python`）。

### 原始 MAT 读取

STFT、SCF/FAM、FFT 频谱图和正负样本 IQ 导出均默认使用 `--iq-reader auto`。对于仅使用 gzip 过滤器的标准单行数值数据集，直接按块解压。其他布局自动使用 h5py，跳过压缩或未分配的块由 h5py 单独读取。损坏的压缩块会报错。可用 `--iq-reader h5py` 强制常规读取。

`--iq-reader` 控制 MAT 读取方式。IQ 归档保留源类型，特征计算与 FFT 使用 `complex64`（I、Q 各为 `float32`）。常规 MAT 读取每次最多读取 1,000,000 个点。本机字节序的双精度数据可直接读成单精度，向复数实部和虚部写入时，单个临时缓冲区最多占 4 MB。异序双精度仍由 NumPy 转换以保持舍入一致。

DeepCluster 预加载、审核和导图按需读取单精度特征。当 STFT 与模型输入尺寸相同且目标行连续时，直接读入预加载缓存并原地截断、缩放。

原始 FFT 导图在独立的幅值数组中原地完成分贝转换，保留全长 FFT、频率坐标和每个分箱的最小值与最大值。

例如，生成 RF0 和 RF1 的对比频谱图可运行

```bash
python scripts/plot_raw_fft.py --data-dir ~/Desktop/dataset/droneRFa --paired
```

### 预计算 STFT 特征

双路清洗使用 `--rf-mode independent`，生成 `_independent_h5` 目录。历史对照的默认模式 `normal` 对 `S0000-S0111` 选 RF0，对 `S1000-S1111` 选 RF1，`reverse` 交换两组通道。`T0000` 始终保留双路。

```bash
python scripts/precompute_features.py --feature stft \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent \
  --device mps
```

默认串行读取（`--iq-reader auto --reader-workers 0 --batch-size 1`）。可通过 `--reader-workers` 启用多进程预读。

```bash
python scripts/precompute_features.py --feature stft \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent --device mps \
  --reader-workers 3 --batch-size 1
```

- `--reader-workers` 为正时启动常驻读取进程，共享内存约占 `(进程数 + 1) × batch_size × sample_length × 8` 字节（上例约 320 MB），内存不足时优先减小批量或进程数。
- 每个 STFT H5 先写入临时文件并在关闭后原子替换目标文件，避免中途失败污染已有输出。

### 预计算 SCF/FAM 特征

预计算默认每条读取 10,000,000 点（100 MHz 下对应 100 ms）；省略 `--segment-samples` 时整条样本做一次 FAM，默认每批处理 512 对频率通道。

预计算时，若一批频率通道对可分为两个连续区间，程序将两段乘积按原顺序写入同一块 `complex64` 缓冲区，再执行一次整批 FFT 和网格归约。更复杂的索引和启用梯度的计算保留原索引读取方式。

```bash
python scripts/precompute_features.py --feature scf \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent \
  --device mps
```

SCF 默认串行读取（`--iq-reader auto --reader-workers 0`），每个读取任务固定一条 IQ 样本（`--batch-size` 仅用于 STFT）。以下示例启用一个预读进程。

```bash
python scripts/precompute_features.py --feature scf \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent --device mps \
  --reader-workers 1
```

- 默认 100 ms（10,000,000 点）下，1 / 2 / 3 个预读进程的共享内存占用分别为 160 / 240 / 320 MB，跨 MAT 文件复用进程池。
- 与 STFT 一致，每个 SCF H5 先写入同目录临时文件并在关闭后原子替换目标文件，同时保留跨帧数策略覆盖保护。

#### 100 ms SCF 帧数策略

`--fam-frame-policy smooth` 为默认策略，`aligned` 与旧版一致。`smooth` 从原帧数向下寻找满足频点对齐且素因子只有 2、3、5 的最大帧数，额外舍弃超过 2% 或无候选时回退。默认 `nfft=1024`、`hop=256` 下，第二级 FFT 从 39,056 帧变为 38,880 帧，不额外补零。样本边界保持不变，参与 FAM 的信号比原来少了末尾 45,056 点（约 0.451 ms）。频率分辨率和网格内最大值会变化，特别要留意尾部突发信号。

新 H5 记录请求的 `fam_frame_policy` 和实际 `fam_frame_count`。`smooth` 默认在目录名末尾的 `_h5` 前添加 `_smooth`。预计算拒绝跨策略覆盖同名 SCF 文件。比较两种策略时，请分目录保存特征。

### 生成特征图片

STFT 和 SCF/FAM 可视化统一先通过 `precompute_features.py --feature stft|scf` 预计算 `.h5`（局部预览可配合 `--include-labels`），再批量导出图片：

```bash
# 沿用上方 independent 预计算示例的输出目录
stft=~/Desktop/dataset/DroneRFa_stft_16class_independent_h5
scf=~/Desktop/dataset/DroneRFa_scf_16class_independent_smooth_h5
# 逐通道导图
python scripts/plot_features.py --feature stft --h5-dir "$stft"
python scripts/plot_features.py --feature scf --h5-dir "$scf"
# 从未清洗的 independent H5 导出上下双通道对比图片
python scripts/plot_features.py --feature stft --paired --h5-dir "$stft"
python scripts/plot_features.py --feature scf --paired --h5-dir "$scf"
```

图片默认保存到 H5 目录旁：`normal`/`reverse` 为 `<feature>_png/`，未传 `--paired` 的 `independent` 为 `<feature>_independent_png/`，传 `--paired` 时为 `<feature>_paired_png/`（仅接受未清洗的 `independent` H5），按类别子目录组织且文件名包含实际 RF 通道编号。STFT 显示逐样本 z-score 归一化功率（色条不表示可跨图比较的绝对功率），SCF/FAM 经过 dB 压缩与主定义域 z-score 归一化。

### 双路候选清洗与人工择优

**当前阶段（2026-12-25）** 已归档[独立盲审基线](outputs/S2_A1_seed43_760_oc5c/baseline/cleaning_audit_report.md)，CH1 C32 全部保留，[最终清单](outputs/S2_A1_seed43_760_oc5c/final/deepcluster_cleaning_manifest.csv)已冻结。请按 [CH0 / CH1 审核路线](docs/deepcluster_review.md) 使用本轮复现实验目录。审核路线中列出的历史选型目录和簇号仅供追溯。

DeepCluster 多轮训练仍预加载全部单精度 STFT。CH0 离线 S2 只需一次编码，每次最多加载 256 条，仍按每批 64 条前向计算。特征方差按列分块统计，背景白化和探针评分按样本分块计算。统计累加、原型均值、采样权重、白化和探针拟合与评分保留双精度，聚类输入保持单精度。

整份 STFT 已常驻 CUDA 时，训练脚本在完成输入摘要后释放主存副本。流式传输仍保留主存输入。训练阶段只有首批编译前向失败且参数和缓冲区未变时才允许回退到 eager。若 BatchNorm 已更新或已完成前面的批次，程序会停止，避免重复训练。请使用新目录从头复现。

复用已冻结的结果时，设置 `manifest=outputs/S2_A1_seed43_760_oc5c/final/deepcluster_cleaning_manifest.csv`，直接跳到下方的 H5 回算步骤。复现实验时，在仓库根目录用已激活的 Python 环境执行以下 Bash 命令，每次使用新目录。

#### 正式双路基线

候选 H5 每个完整时间片有两行，按 RF0、RF1 分块写入。按 `(文件名, source_sample_idx)` 配对，不能按相邻行配对。正式基线使用 512×512 STFT，两路各 7,815 条无人机候选，CH0 另有来自 16 个 T0000 文件的 230 条背景样本。

```bash
python scripts/precompute_features.py --feature stft --rf-mode independent --include-labels {0..16} \
  --stft-freq-bins 512 --stft-time-bins 512 --output-dir outputs/candidates
DATA_DIR=outputs/candidates DEVICE=cuda:0 python -m scripts.run_deepcluster_baselines
```

程序在 `outputs/` 下创建并打印本轮结果目录。出现 `DONE` 后，将下方的 `run` 设为实际路径。审核和导出使用 `CH0_S2`、`CH1_A1` 两个目录。`CH0_B0` 仅提供离线重聚类前的训练结果。

按照[审核文件填写规则](#审核文件填写规则)填写两路的 `cluster_review.csv`，然后[逐条审核混合簇](docs/deepcluster_review.md#混合簇逐审与可选误删保护)。默认完成混合簇审核即可。需要额外检查整簇剔除的样本时，显式运行 `fit-and-propose`。导出前确认最新的 `cluster_review.csv` 和 `sample_review.csv` 已写入各自工作目录。覆盖全部无人机类别，不传 `--passthrough-labels`。背景自动保留两路。

`fit-and-propose` 首次提取双探针特征时默认逐批回传，两路特征仍保存在 `band_features.npz`。CUDA 整块回传暂仅用于独立验收。本地有回归用例时，可在 CUDA 设备上运行 `python -m pytest -q tests/regression/test_probe_transfer.py -k cuda -rs`，比较特征、缓存指纹、评分和送审顺序。

```bash
run=outputs/S2_A1_seed43_XXXXXXXX
python scripts/export_deepcluster_manifest.py --data-dir outputs/candidates \
  --work-dir "$run/CH0_S2" "$run/CH1_A1" --output-dir "$run/draft"
```

仅两路均 keep 的无人机候选需要择优。查看 `$run/draft/pair_images`，上图 RF0、下图 RF1。在 `$run/draft/pair_review.csv` 中填写 `selected_rf=0` 或 `1` 及 `confirmed=true`。结构不清晰时留空，两路均隔离。固定色阶显示各自归一化的 STFT，不能比较绝对功率。冻结聚类审核后，使用同一批数据重新导出。

```bash
python scripts/export_deepcluster_manifest.py --data-dir outputs/candidates \
  --work-dir "$run/CH0_S2" "$run/CH1_A1" --pair-review "$run/draft/pair_review.csv" --output-dir "$run/final"
manifest="$run/final/deepcluster_cleaning_manifest.csv"
```

#### H5 回算

如需对清洗结果导图或分析特征，可从原始 MAT 与最终清单回算 `independent` H5。导出检测 IQ 可直接从下一节开始。

```bash
for feature in stft scf; do
  python scripts/precompute_features.py --rf-mode independent --feature "$feature" --cleaning-manifest "$manifest" --output-dir "outputs/clean_$feature"
done
```

保持原始数据目录与 `--sample-length` 一致。清单中 `candidate_decision`、`candidate_reason` 保留择优前的结论，t-SNE 也显示该阶段的决定。回算只写入 `decision=keep` 的样本。`not_selected` 表示两路均有效时未被选中的一路。

#### 导出图传检测正负样本 IQ

`export_detection_iq.py` 从原始双路 `.mat` 中按最终清单的 `source_sample_idx` 和 `rf_channel` 提取 IQ。两种模式需要独立的输出目录。

- 默认 `--sample-type positive` 提取 `decision=keep` 的无人机时间片，排除 `T0000`。本轮预计导出 325 个 H5，共 4,726 条图传（CH0 2,562 条，CH1 2,164 条）。
- `--sample-type negative` 提取清单中 `T0000` 的双路背景，以及无人机同一源文件、同一时间片中与 `keep` 配对的 `drop` 通道。排除双路 `drop`、`quarantine` 和可能也有图传的 `not_selected`。本轮预计导出 341 个 H5，共 5,186 条候选（背景 460 条，对侧 4,726 条，CH0 2,394 条，CH1 2,792 条）。仅有正样本 IQ 归档无法恢复对侧或背景 IQ。

以下示例与 [V2 固定划分](#图传检测-iq-固定划分-v2) 使用相同的归档路径。已有正负归档时可跳过导出。

```bash
data=~/Desktop/DroneRFa_detection_iq
manifest=outputs/S2_A1_seed43_760_oc5c/final/deepcluster_cleaning_manifest.csv
python scripts/export_detection_iq.py --data-dir /path/to/DroneRFa \
  --cleaning-manifest "$manifest" --output-dir "$data/positive" --dry-run

# 预检通过后，按 MAT 文件并行导出
python scripts/export_detection_iq.py --data-dir /path/to/DroneRFa \
  --cleaning-manifest "$manifest" --output-dir "$data/positive" --workers 4 --iq-reader auto

# 负样本单独预检和导出，已有正样本无需重新导出
python scripts/export_detection_iq.py --data-dir /path/to/DroneRFa \
  --cleaning-manifest "$manifest" --output-dir "$data/negative" --sample-type negative --dry-run
python scripts/export_detection_iq.py --data-dir /path/to/DroneRFa \
  --cleaning-manifest "$manifest" --output-dir "$data/negative" --sample-type negative --workers 4
```

`--data-dir` 指向直接存放原始 `.mat` 文件的目录，省略时使用项目默认原始数据目录。`--cleaning-manifest` 和 `--output-dir` 必填。`--workers` 必须是正整数，默认 `1` 串行导出。多核机器可先试 `--workers 4`，再与 `--workers 8` 比较吞吐量。并行导出优先提交待写入 IQ 字节数较大的 MAT，最终清单顺序保持不变。`--dry-run` 仅在主进程预检。

默认 `--iq-reader auto` 在抽样和导出时直接解压仅使用 gzip 的标准数值 MAT 数据块，其他布局自动使用常规 h5py 读取。若源块宽度超过复制缓冲区的一半，连续导出同一行时最多复用一个已解压的边界块。源块解压失败时会报错。可用 `--iq-reader h5py` 强制常规读取。两种模式共用相同的 H5 压缩配置。

中断后可在相同模式下加 `--resume` 续跑，允许调整 `--workers` 和 `--iq-reader`。续跑会校验样本类型、来源、清单、索引和压缩配置，仅对待写入的文件估算剩余空间。已有未记录样本类型的图传归档按正样本处理。旧版未压缩 H5 请保留在原目录，另选新目录导出。

输出按原始 T 编码分目录，每个有入选样本的源文件对应一个 H5。I、Q 分开保存，沿用原始数据类型，按原时间片编号、物理通道升序排列，逐条记录原索引和物理通道。I、Q 使用 gzip 3 级和 Shuffle 无损压缩，每块包含同一条切片的 125,000 个点，短切片按实际长度分块。上述 IQ 归档不能直接作为 `precompute_features.py` 的输入。回算图传 STFT 或 SCF/FAM 时仍按上节使用原始 `.mat` 和最终清单。

负样本 H5 的 `/labels` 和清单的 `original_label` 保留原始 T 编码。H5 属性和 `manifest.csv` 额外记录 `detection_label=0`、`negative_source`（背景 `background` 或图传对侧 `paired_opposite`）。H5 属性和 `dataset_summary.json` 标记 `sample_type=negative`，汇总中用 `negative_source_counts` 统计两种来源。全量归档包含原清洗盲审时间片。后续实验通过 V2 清单排除整对盲审样本并按 MAT 分组。

- 预检按机型、通道分组，使用固定种子 42 从每组最多抽取 3 条入选切片，在内存中压缩首、中、尾的完整块。按各组未压缩字节数加权估计压缩后 IQ 大小，不含 H5 元数据，不创建输出目录。按双分量 float64 计算，本轮正、负样本未压缩 IQ 分别为 756.16 GB 和 829.76 GB，实际占用取决于信号。
- 正式导出时，若可用空间低于待写入的未压缩量，也会抽样并在低于建议值时告警。建议空间为预计压缩量与最大待写入文件未压缩 IQ 量中较大者再加 10%。
- 主进程按每个文件未压缩 IQ 量的 110% 为已提交且尚未完成的任务预留空间。若剩余空间不足以再提交一个文件，会自动降低并发，等待已有任务完成后重新检查。若单独写入下一个文件仍空间不足，导出停止，可释放空间后续跑。
- `manifest.csv` 记录逐条来源。`dataset_summary.json` 中的 `source_mat_bytes` 仅统计参与导出的完整 MAT 文件，含双通道及未选切片。`iq_layout` 记录压缩配置，`iq_bytes` 为保留 IQ 未压缩量，`h5_bytes` 为所有输出 H5 的实际总大小，`compression_ratio` 为后两者之比。

#### 加载图传检测 IQ

`DetectionIQDataset` 先读取各目录的 `manifest.csv`，核对 H5 元数据、清洗清单指纹、采样率和窗口长度。仅在取样时读取 I、Q 并直接写入同一块 `float32` 数组。可先只传正样本目录检查数据，负样本就绪后再传入 `negative_dir`。指定的目录缺文件时会报错。

- 单个样本返回 `(iq, label)`。IQ 形状为 `[2, sample_length]`，第 0 行为 I，第 1 行为 Q。标量标签为 `torch.int64`，图传为 1，背景及图传对侧候选为 0。
- 索引先正后负，各自保留 CSV 顺序。`dataset.index[i]` 保留原始 T 标签、源文件、通道和负样本来源。`source_sample_idx` 是原始时间片编号，`output_row_idx` 是对应 IQ 归档的行号。
- 默认 `batch_size=1`、`num_workers=0`。100 MS/s 下的 100 ms 单窗批次形状为 `[1, 2, 10000000]`，数组占 80 MB。批次大小为 1 时直接增加批次维。启用多进程后每个工作进程预取 1 批 IQ，仅 CUDA 启用锁页内存。预取、设备传输和模型还会占用额外内存。

#### 图传检测 IQ 固定划分 V2

本轮评估已知机型在新录波文件中的单通道图传检测能力。先按文件主名和 `source_sample_idx` 从两份归档中排除与原清洗盲审相交的 627 对，再把每个 MAT 的其余样本整体分给一个集合。后续切窗、特征和增强继承原归属。原盲审与监督集仍可能同源，仅用于清洗审计。DeepCluster 已接触全库，结果限于冻结清洗库内的跨文件评估。

已有 `outputs/splits/detection_iq_seed42/` 时直接使用下方 Python 示例。仅在首次生成该划分时运行以下命令。脚本使用本轮固定配额和种子 42，仅写清单，不复制 IQ，拒绝覆盖已有目录。

```bash
data=~/Desktop/DroneRFa_detection_iq
python scripts/split_detection_iq.py --positive-dir "$data/positive" --negative-dir "$data/negative" \
  --audit-csv outputs/S2_A1_seed43_760_oc5c/audit/audit.csv \
  --output-dir outputs/splits/detection_iq_seed42
```

| 集合 | 无人机 / 背景 MAT | RF0 / RF1 正样本 | 对侧负样本 | 背景负样本 | 合计 |
|---|---:|---:|---:|---:|---:|
| train | 195 / 10 | 1,338 / 1,121 | 2,459 | 284 | 5,202 |
| val | 65 / 3 | 446 / 374 | 820 | 88 | 1,728 |
| test | 65 / 3 | 446 / 374 | 820 | 88 | 1,728 |

无人机按 T、D（缺失记 `unknown`）和**正样本实际 `rf_channel`** 联合分层。S 仅保留在文件名中，不用于选路或分配。配对负样本跟随正样本，T0000 双路背景单独分配。三集均覆盖 14 个机型和 24 个机型距离组合。40 个无人机分层中，只有 `T1011/unknown/RF1` 因仅有两个源文件而缺席验证集。`T1001/D10/RF1` 三个文件各分一集。

6∶2∶2 沿用 [DroneRFa 原论文第 4.3 节](https://www.sciengine.com/cfs/files/pdfs/view/1009-5896/39B200E0DB2042BCB1A7DCEA59D18468.pdf#page=7) 的比例，文件隔离参考 [Luan 等第 5.1.3 和 5.6 节的同库分组对照](https://www.mdpi.com/2504-446X/10/9/709)。正样本通道分层依据本项目的[配对盲审结果](outputs/S2_A1_seed43_760_oc5c/baseline/cleaning_audit_report.md#配对时间片与原-s-规则)。本轮每个无人机文件仅有一个保留的正样本通道，数据版本或分层条件变化时需重新核定配额。

`file_split.csv` 记录源文件归属。仅按文件过滤会把 1,254 条盲审记录带回三集。`sample_split.csv` 和 `excluded_audit.csv` 分别记录三集与排除样本的物理身份和归档行号。`split_summary.json` 保存分层统计、求解环境和清单指纹。后续实验用 `load_detection_iq_splits()` 一起校验并读取这四个文件。

```python
from contextlib import closing
from pathlib import Path

import torch

from src.data.detection_iq_dataset import DetectionIQDataset
from src.data.detection_iq_splits import load_detection_iq_splits
from src.data.loader import build_dataloader

root = Path.home() / "Desktop/DroneRFa_detection_iq"
with closing(DetectionIQDataset(root / "positive", root / "negative")) as dataset:
    train, val, test = load_detection_iq_splits(dataset, "outputs/splits/detection_iq_seed42")
    print(len(train), len(val), len(test))  # 5202 1728 1728
    loader = build_dataloader(train, device=torch.device("cpu"), shuffle=True)
    iq, labels = next(iter(loader))
    print(iq.shape, iq.dtype, labels.shape, labels.dtype)
```

三个 `Subset` 共享同一个归档。示例在 `with` 块内读取批次，退出时统一关闭 H5 句柄。通过 `dataset.index[train.indices[i]]` 可追溯训练集第 `i` 条的来源。

后续训练只在训练集拟合预处理参数，用验证集选模型和阈值，冻结后再测。除 Precision、Recall、F1、ROC-AUC 外，分别统计对侧和纯背景误报率，以及各机型、距离、物理通道的召回率。测试背景仅 3 个 MAT，报告时列出文件数、样本数和误报数。

#### 训练集在线 IQ 增强

在上例的 `with` 块内，加载 V2 划分后可按下例处理训练批次。先将 IQ 放到训练设备，再增强，之后才计算表征或送入模型。验证集和测试集直接使用原始批次。增强只接收 `[B, 2, N]` 的 `torch.float32`，不改写输入或标签。整批未触发时复用输入存储。

```python
from src.preprocess.iq_augmentation import IQAugmentationConfig, augment_iq_batch
from src.utils.device import resolve_device

device = resolve_device(None)
train_loader = build_dataloader(train, device=device, shuffle=True)
config = IQAugmentationConfig()
# 在轮次循环外初始化，复用同一随机流，独立于模型初始化和 DataLoader 洗牌。
generator = torch.Generator(device=device).manual_seed(43)
for iq, labels in train_loader:
    iq = augment_iq_batch(iq.to(device), sample_rate=dataset.sample_rate, config=config, generator=generator)
    # 后续表征或模型使用增强后的 IQ 和原标签。
```

每条样本以 `probability=0.8` 进入增强流程，正负样本共用以下分布。各操作独立触发，按表中顺序执行。将任一概率设为 0 可关闭对应操作。

| 顺序 | 概率参数 | 默认值 | 操作 |
|---|---|---:|---|
| 1 | `time_roll_probability` | 0.5 | I、Q 同步循环平移，`max_roll_ms=10` 时在 ±10 ms 内均匀抽取整数采样点 |
| 2 | `inversion_probability` | 0.3 | 对 IQ 取共轭，保持 I、翻转 Q 符号 |
| 3 | `frequency_shift_probability` | 0.5 | 按 `shift_mhz=(1, 5)` 均匀抽取整数 MHz，正负等概率，整窗同步搬移 |
| 4 | `awgn_probability` | 0.5 | 按 `awgn_ratio_db=(10, 20)` 均匀抽取 dB 值，对 I、Q 加独立高斯白噪声 |

频移按原始采样率（整数 Hz）逐窗计算一次全窗 FFT。抽查 V2 训练集的 18 条录波时，Nyquist 附近的杂散延伸到多个相邻频点，距带边约 100 kHz 时功率接近局部噪声底。因此默认清零 Nyquist 及两侧各 100 kHz 的频点（`nyquist_guard_hz=100000`）。这是固定保护带，换用其他采集设备时需要重新核对宽度。

频移以清除杂散后的总功率为分母，检查候选方向将越界的能量占比。占比超过 `max_edge_power_ratio=0.01` 时换候选，最多尝试 3 次（`max_shift_attempts`）。全部失败则原样保留进入频移算子的 IQ。通过时先清除越界频点，再逆变换并用周期复指数搬移。

AWGN 按前三项操作完成后每条录波的总功率定标，dB 参数表示录波与新增噪声的功率比，不能当作真实图传 SNR。后续模型的评估口径、文献依据与实验步骤见[图传检测的信噪比评估方案](docs/detection_snr_evaluation.md)。

消融时优先比较 E0（`probability=0`）、E1（仅 AWGN）、E2（仅频移）、E5（AWGN 和频移）与 E8（默认全部开启）。例如 E5 使用 `IQAugmentationConfig(time_roll_probability=0, inversion_probability=0)`。再补充 E3（仅平移）、E4（仅镜像）、E6（E5 加平移）和 E7（E5 加镜像）。

#### 图传检测训练

先安装匹配的 PyTorch 和 torchvision，再用 V2 固定划分做小规模验证。下例每轮只跑两批，使用六个验证窗，生成的权重不能用于正式测试。

```bash
~/venv-3.12/bin/python scripts/train_detection.py --method m4 --smoke-test \
  --pairs-per-batch 3 --output-dir outputs/detection/resnet18/smoke_m4_local
```

M1 为原窗 BCE，M2 使用原窗与加噪窗，M3 加入监督对比损失，M4 在 M3 中屏蔽对侧和背景负例间的对比关系。详见[在线增强、RTX 5090 训练、续训及评估](docs/detection_contrastive_learning.md)。

#### 图传信噪比评估

已有本轮试验包时，在浏览器打开 `outputs/snr/pilot_manual_v1/public/review.html`，保留旁边的 `samples/`。首次运行可用以下命令验证算法并从 V2 训练集的 40 个机型、距离和物理通道组合各抽一窗。输出目录必须是新目录。

```bash
~/venv-3.12/bin/python scripts/evaluate_detection_snr.py validate --output-dir outputs/snr/validation
~/venv-3.12/bin/python scripts/evaluate_detection_snr.py pilot --workers 4 --output-dir outputs/snr/pilot_manual_v1
```

V5 从空白选区开始。先看完整录波，手动标注图传频带、代表性活动段和附近空闲参照，导出 `review.csv`，用 `finalize` 从原始 IQ 复算功率。试验包独立重标后，用 `compare` 与 V4 按物理样本配对。冻结规范后再开展测试集审核。人工选取的代表性活动片段带内 SNR 用于定标，检测和注噪仍覆盖整窗。默认单进程，建议本机用 `--workers 4` 并行处理数据和运行内置能量检测器。自定义模型保持单进程，可用 `--reuse-pairs-from` 复用已校验的 SNR 负例配对。详见[完整命令、审核操作与结果解读](docs/detection_snr_evaluation.md#使用评估工具)。

#### 新实验的独立盲审

清洗盲审沿用历史抽样规则，按机型、距离和 S 高位分层。该规则只用于清洗审计。每层最多抽 15 对，任一通道进入开发审核即排除整对。完成全部开发审核后再抽样。若另用 `usable.csv` 拟合探针，请将该文件也列入 `--exclude-review-csv`。请由独立审核者按随机编号看图，隐藏元数据，逐行填写 `manual_label`，不得回填至开发审核。

```bash
python scripts/audit_cleaning.py sample --paired --data-dir outputs/candidates --output-dir "$run/audit" \
  --exclude-review-csv "$run/CH0_S2/sample_review.csv" "$run/CH1_A1/sample_review.csv"
# 完成 audit.csv 的独立标注后运行
python scripts/audit_cleaning.py evaluate --audit-csv "$run/audit/audit.csv" --cleaning-manifest "$manifest"
```

查看报告的 `paired.overall` 及分组结果。成对指标仅使用两路都有明确标注的时间片。原规则漏选率为仅反向通道有效的对数除以至少一路有效的对数。累计结果描述抽样集，不能直接当作全量数据比例。顶层指标按物理通道样本统计。

### DeepCluster 训练与审核

#### 正式基线参数

两路均使用 D2_D3 v1，seed 43，训练 30 轮，每轮 3 个内循环。STFT 主干使用时间 Top-K=4，调制分支启用周期增强（α=1，τ=0.15），附加噪声标准差为 0.01。

- **CH0 离线 S2** 先按 inverse-sqrt 有放回采样，固定每轮原型头，训练 B0 编码器（β=0.5，384 维）。训练后冻结编码器，用 CH0 背景估计均值和收缩白化矩阵（η=0.60）。候选特征经 L2 归一化、背景中心化、白化、再次 L2 归一化后，离线重跑 KMeans（K=60，seed 73，n_init=10）。审核以 `CH0_S2/deepcluster_assignments.csv` 为准，配套保留 `refit.npz` 和 `training_report.json` 的 `review_refit`。权重文件仍保留 B0 编码器及训练时的聚类中心。
- **CH1 A1** 启用确定性执行，按 power 有放回采样（指数 0.75），训练原型头和编码器。β=0 保留调制融合，关闭输出端的独立调制特征拼接。对 128 维融合特征做 L2 归一化后运行 KMeans（K=40）。保留 `stability_trace.npz`、`sampling_trace.npz` 和 `execution.json` 供复核。

#### CUDA 训练回归复核

1. 在同一块 GPU、相同软件环境和同一份候选 H5 上，分别从对照版本（本次重构前为 `1a0374b`）和待验证版本运行正式双路基线。两次都使用新目录，记录命令输出，确认 `DONE`、数据指纹和训练参数一致。
2. 对照日志中的 AMP 类型、显存常驻或异步传输路径，以及 CH0 的编译与回退情况。核对 CH1 的 `execution.json` 中的设备、线程数、确定性和编译状态。代码哈希、版本号、输出路径、耗时和峰值显存单独记录。
3. 对 CH1 逐轮比对两份追踪文件内的数组、训练历史和权重张量，再比对最终中心、分配和距离。出现差异时从第一处不同的输入摘要、模型摘要或抽样序列开始排查。
4. CH0 默认允许非确定性执行。先比对 B0 权重与聚类输出，再用同一份 B0 权重、训练报告和输入分别复核两版 S2 的 `refit.npz` 与分配表。若 B0 有差异，先重复运行对照版检查同环境波动，禁止直接沿用旧簇号的审核决定。

#### 通用单路训练

单独运行 `train_stft_deepcluster.py` 时，每次必须用 `--rf-channels 0` 或 `--rf-channels 1` 指定一路。默认分别输出到 `outputs/D2_D3_rf0` 和 `outputs/D2_D3_rf1`。下面的默认配置与正式基线不同，复现正式基线请使用上文的双路入口。

```bash
python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 0
```

- 支持 512×512 和 1024×1024 单通道候选 STFT H5，参与聚类的文件尺寸须一致。截断缩放后，512×512 直接用于训练，1024×1024 经 2×2 平均池化至 512×512。两种尺寸的标准化与池化顺序不同，聚类结果可能有差异。审核图仍使用源 H5 原始矩阵。主干使用 7×3 和 3×7 双分支首层。
- 调制分支将频率压缩到 64 行，沿时间去均值后以 FP32 计算实数 FFT。取前 128 个非零频点的幅度及其相对幅度，分别做 `log1p`。相对幅度的分母为 `sqrt(mean(magnitude²) + tau²)`，默认 `--mod-tau 0.15`。
- 两个分支默认各按 8 个频率子带取均值和最大值，逐带融合后拼接跨带最大值、均值和 4 个粗频段的位置特征，投影到 128 维。
- `--stft-time-topk` 默认 1，保留原始最大值。取 2 或 4 时，仅 STFT 主干的峰值分支在子带内先沿频率取最大值，再对 16 个时间位置中最大的 K 个值求均值。调制分支不变。
- `--periodicity-alpha` 为有限非负数，默认 0，关闭周期增强。启用时复用调制谱计算每个子带的周期性评分，按 `1 + alpha × 评分` 缩放。周期性也可能来自干扰，仍需审核共存样本。
- `--periodicity-target fused`（默认）在融合层 BN 和 ReLU 后进行缩放。`--periodicity-target modulation` 仅在调制分支 GroupNorm 后、拼接前缩放，STFT 分支保持原值。α 为 0 时两者均跳过评分。
- `--mod-embedding-beta` 为有限非负数，默认 0，保留原 128 维输出。β > 0 时，对进入融合层的调制子带分别取跨带最大值和均值，拼成 256 维。将原融合特征和独立调制特征分别做 FP32 L2 归一化，后者乘 β，再拼成 384 维供余弦分类头与 KMeans 使用。两路均非零时，整体归一化前的 `feat_norm` 约为 `sqrt(1 + β²)`。
- 两路为单位向量时，整体归一化后的平方距离中，独立调制项系数为 `β² / (1 + β²)`。报告和权重中的 `training_summary.mod_distance_share` 记录最终聚类特征中调制部分的方差和占总方差和的比例，即全体样本两两平方距离中该部分的实际占比。
- 默认训练全部 16 类无人机，K=60，30 轮，每轮训练 3 个内层 epoch。训练和全量编码批量均为 64，可分别用 `--batch-size`、`--encode-batch-size` 调小。默认使用时间循环平移、零附加噪声、seed 42，CUDA 默认开启 AMP，可用 `--no-amp` 关闭。
- `--head-lr-scale 0` 冻结余弦分类头，每个外轮首次前向时归一化原型权重并在该轮内复用。新外轮重新计算原型。可训练的分类头仍逐批归一化。
- 每个内轮有放回抽取 N 个样本。设样本所在簇大小为 n，`--cluster-sampling inverse`（默认）按 1/n 加权，`inverse-sqrt` 按 1/√n 加权，`power` 按 `n^(-α)` 加权并要求显式设置 `--cluster-sampling-alpha`。每个外轮汇总所有内轮的实际覆盖率、最高抽取次数和未抽到的样本数。最终簇大小及惯量以 `training_summary` 的 `final_cluster_counts` 和 `final_inertia` 为准，`final_reassignment_nmi` 比较末轮更新前与导出时的分配。
- `--execution-mode` 默认 `default`，可选 `deterministic`。`--save-stability-trace` 同时保存采样记录，也可仅用 `--save-sampling-trace` 保存采样记录。
- 已有训练或审核产物的工作目录会被拒绝。重跑时用 `--work-dir` 指定新目录。可用 `--reuse-review-dir` 复用数据指纹一致的逐样本审核，簇决定须重新确认。

```bash
python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 0 \
  --device cuda:0 --work-dir outputs/D2_D3_rf0_repeat --reuse-review-dir outputs/D2_D3_rf0
```

#### 历史复现

CH0 冻结与循环内背景抑制、CH1 采样与消融对照及相关分析脚本已退役。需要复现这些实验时，请使用 Git 提交 `9dabf91` 的脚本和配套训练代码。历史选型结论见 [CH0 / CH1 审核路线](docs/deepcluster_review.md#历史选型与审核顺序)。

历史版本请先核实实验配置。原始 v1（`63551bf`）与 v2（`e0078e9`）均记录为 `subband_mil`，v2 含 `mil_head.band_gate`。v1.5（`b9e04b9`）和 v1.6A/B（`1fa39bd`）与 v1 的权重形状相同，前向计算不同，须按历史 `pool_type` 回到对应提交复现。

#### 审核文件填写规则

- `cluster_review.csv`（可优先看 `cluster_review_sheets/` 的 `3×4` 盲审拼图，可疑样本再看 `deepcluster_review_images/` 单图）：填写 `decision=keep/drop/quarantine` 与 `confirmed=true`。须覆盖所有非空簇；`mixed=true` 或 `confirmed=false` 时不得填 `keep/drop`（整簇默认隔离，仅允许逐样本覆盖）。
- `sample_review.csv`：仅填写 `manual_label`（`video` / `other` / `uncertain`，自动映射为 `keep` / `drop` / `quarantine`）和 `confirmed=true`。已确认的逐样本决定优先于整簇决定；空标签表示未标注，不等同于 `uncertain`。
- `audit.csv`：与开发审核隔离的独立盲审集，使用相同 `video/other/uncertain` 标签，仅用于评估，不得回填开发审核。

`export_deepcluster_manifest.py` 为轻量导出，不复制 H5，生成 `deepcluster_cleaning_manifest.csv`、`deepcluster_cleaning_report.json`、双路择优表与对比图，并在有坐标时生成决策 t-SNE 图（自动保留 `T0000` 并排除飞控器，通过源 H5 SHA256 核验一致性）。

## 历史机型分类实验

STFT／SCF 机型分类、清洗前后对照及按类别屏蔽的实验已退役。Git 提交 `7816963` 保留旧代码和使用说明。可在另一个工作目录复现历史实验，保留当前目录中的 IQ 划分实现。

```bash
git worktree add --detach ../uavIdentification-legacy 7816963
```

旧实验的特征 H5、划分 CSV、模型权重与本地测试需另行保留。旧 CSV 只有文件归属，无法表示本轮 IQ 盲审排除范围。
