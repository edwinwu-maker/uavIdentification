# 无人机识别

本项目基于 DroneRFa 无人机射频信号数据集，提供 STFT 频谱图和 SCF/FAM 特征的预计算、可视化、训练与测试脚本。

无人机信号研究对象为 `T0001-T10000` 共 16 类，保留 `T0000` 背景类，训练和评估共 17 类（`T0001` 与其他低质量类统一经 DeepCluster 清洗流程判定去留）；`T10001-T11000` 飞控器不纳入研究。

原始标签为 T 编码的二进制整数值（全部 25 类对应 `0-24`，研究类别为 `0-16`），H5 和 split manifest 保留原始标签；模型内部连续映射为 `0-16`，混淆矩阵显示原始标签。`precompute_h5.py` 和 `generate_h5_png.py` 默认处理输入目录中的所有 DroneRFa 类别（含飞控器）；训练/评估的 H5 加载及 DeepCluster 清洗自动排除飞控器，无需额外指定排除飞控器标签。

`T0000` 始终按 `RF0`、`RF1` 的顺序生成独立单通道样本。其他文件默认按 `S` 编码选择通道（`--rf-mode normal`），`S0000-S0111` 使用 `RF0`，`S1000-S1111` 使用 `RF1`。`--rf-mode reverse` 交换这两组的通道，保留原始标签。推荐离线清洗与双路对比使用 `--rf-mode independent`，保留双路独立候选，详见下文“双路候选清洗与人工择优”。各模式的 STFT 和 SCF/FAM 特征均为 `(N, 1, H, W)`，H5 的 `rf_mode` 属性记录选择模式，逐样本 `/rf_channel` 数据集记录实际通道。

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
~/Desktop/venv/bin/python <script-or-command>
# 或
~/venv-3.12/bin/python <script-or-command>
```

Windows 上使用 `droneRFa` conda 环境：

```powershell
conda activate droneRFa
python <script-or-command>
```

回归测试仅保留在本地，Git 会忽略 `tests/` 目录，新克隆的仓库不包含这些用例。本地已有 `tests/regression/` 时，可在项目根目录运行 `python -m pytest -q tests/regression -rs`，检查文件划分、预计算、组批、监督训练、聚类、探针、盲审与评估。测试使用合成数据，无需下载 DroneRFa。缺少 CUDA 时，测试报告会列出跳过的 CUDA 用例。

## 项目目录结构

```text
.
├── AGENTS.md                         # 代码代理协作规则和项目运行约定
├── readme.md                         # 项目说明文档
├── requirements.txt                  # 项目依赖列表
├── scripts/
│   ├── common.py                     # 监督训练和评估公共 CLI 参数
│   ├── train.py                      # 统一训练入口，支持 --feature stft|scf
│   ├── evaluate.py                   # 统一评估入口，支持 --feature stft|scf
│   ├── derive_cleaned_split.py       # 从原始划分派生清洗后的训练划分
│   ├── precompute_h5.py              # 统一预计算入口，支持 --feature stft|scf
│   ├── generate_h5_png.py            # 统一 H5 导图入口，支持 --feature stft|scf
│   ├── generate_raw_fft_png.py       # 从原始 .mat IQ 生成单通道 FFT 频谱 PNG
│   ├── run_cleaning_baselines.py     # 正式双路基线，CH0 B0 → 离线 S2 → CH1 A1
│   ├── train_stft_deepcluster.py     # 通用单路 DeepCluster 训练与审核材料生成
│   ├── refine_deepcluster_probe.py   # 混合簇逐审和可选的双探针误删保护
│   ├── export_deepcluster_manifest.py # 按人工确认决定轻量导出清洗清单、审计报告与处置图
│   ├── export_detection_iq.py        # 按最终清单导出图传检测的单通道正样本或负样本候选 IQ
│   └── eval_cleaning_audit.py        # 独立清洗盲审抽样与效果评估脚本
├── src/
│   ├── data/
│   │   ├── labels.py                 # 类别定义、T 编码与标签解析
│   │   ├── drone_rfa_io.py           # MAT 读取、RF 选择与 IQ 样本切片
│   │   ├── h5_schema.py              # H5 格式校验、特征参数和按需读取
│   │   ├── h5_index.py               # 共享样本索引与跨文件一致性校验
│   │   ├── h5_dataset.py             # STFT、SCF 监督学习 Dataset
│   │   ├── detection_iq_dataset.py   # 按正负样本清单读取 float32 IQ 和二分类标签
│   │   ├── loader.py                 # DataLoader 构造
│   │   ├── class_filter.py           # 类别过滤和连续映射
│   │   └── splits.py                 # 文件级数据划分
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
│   ├── evaluation/
│   │   ├── evaluator.py              # 验证与测试循环
│   │   └── metrics.py                # 分类指标和混淆矩阵
│   ├── models/
│   │   ├── __init__.py               # 统一导出两个模型类
│   │   └── networks.py               # 分类 ResNet-18 与聚类轻量 CNN
│   ├── preprocess/
│   │   ├── config.py                 # 预计算参数
│   │   ├── iq_prefetch.py            # STFT 与 SCF 共用的多进程共享内存 IQ 预读
│   │   ├── precompute.py             # MAT 筛选与特征计算调度
│   │   ├── h5_writer.py              # H5 布局和样本写入
│   │   ├── normalization.py          # 特征归一化
│   │   ├── stft.py                   # STFT 频谱图特征生成
│   │   ├── scf.py                    # 单通道 SCF/FAM 网格生成
│   │   └── fam.py                    # PyTorch FAM/SCF 计算与默认坐标范围，支持 CPU/CUDA/MPS
│   ├── training/
│   │   ├── model_io.py               # 模型权重保存与加载
│   │   └── trainer.py                # 模型训练循环
│   └── utils/
│       ├── logger.py                 # 全局日志与命令记录工具
│       ├── device.py                 # 设备选择与随机种子工具
│       ├── files.py                  # 文件扫描、CSV/JSON 读写与 HDF5 句柄缓存
│       ├── plot.py                   # 通用频谱、STFT/SCF 与盲审可视化工具
│       └── paths.py                  # 输出目录与导图路径约定
├── docs/
│   ├── TODO.md
│   ├── drone_rfa_rf_channel_selection_analysis.md
│   ├── deepcluster_review.md
│   ├── deepcluster_tsne_anomaly_analysis.md
│   ├── T0001-T10000_protocol_survey.md
│   ├── Yan 等 - 2025 - TASE-Net A Novel Robust Deep-Learning Network for Open-Set Few-Shot UAV Recognition.pdf
│   └── DroneRFa：用于侦测低空无人机的大规模无人机射频信号数据集.pdf
└── outputs/
    ├── README.md                     # 统一实验输出目录规划
    ├── models/                       # 模型权重输出目录
    ├── figures/                      # 图片和曲线输出目录
    ├── logs/                         # 训练与评估日志输出目录
    └── metrics/                      # 指标、曲线数据和混淆矩阵输出目录
```

`outputs/` 是统一实验输出目录。日志、模型权重、图片和指标数组默认分别写入 `logs/`、`models/`、`figures/`、`metrics/`。

## H5 数据兼容性

默认目录和模型名中的 `16class` 沿用历史命名。监督学习默认包含 16 类无人机和背景，共 17 类。

监督训练、评估和 DeepCluster 在构建索引时检查所用文件的 RF 模式、IQ 切片长度、特征尺寸和计算参数。STFT 比较 FFT、窗长和步长。SCF 还比较分段、FAM 参数、坐标轴、动态范围及归一化方式。请分目录存放不同配置。PNG 导出按文件校验。

旧 H5 缺少 `rf_mode` 时，根据非背景文件的 S 编码和实际通道推断。背景文件可与两种模式搭配。缺失输出尺寸时使用矩阵形状。缺少 `source_sample_idx` 的文件仍可用于监督学习，聚类和清洗导出需要原始样本编号。若缺少实际通道、无法确定关键计算参数或仍为旧版双通道格式，请重新预计算。读取时不会修改原文件。

## 常用命令

以下命令默认从仓库根目录运行。macOS 可将示例中的 `python` 换成本机虚拟环境解释器（`~/Desktop/venv/bin/python` 或 `~/venv-3.12/bin/python`）。

### 原始 MAT 读取

STFT、SCF/FAM、FFT 频谱图和正负样本 IQ 导出均默认使用 `--iq-reader auto`。对于仅使用 gzip 过滤器的标准单行数值数据集，直接按块解压。其他布局自动使用 h5py，跳过压缩或未分配的块由 h5py 单独读取。损坏的压缩块会报错。可用 `--iq-reader h5py` 强制常规读取。

`--iq-reader` 控制 MAT 读取方式。IQ 归档保留源类型，特征计算与 FFT 使用 `complex64`（I、Q 各为 `float32`）。常规 MAT 读取每次最多读取 1,000,000 个点。本机字节序的双精度数据可直接读成单精度，向复数实部和虚部写入时，单个临时缓冲区最多占 4 MB。异序双精度仍由 NumPy 转换以保持舍入一致。

监督训练与评估加载 STFT、SCF 时统一返回 `torch.float32` 特征和 `torch.int64` 标签。DeepCluster 预加载、审核和导图也按需读取单精度特征，原文件保持不变。当 STFT 与模型输入尺寸相同且目标行连续时，直接读入预加载缓存并原地截断、缩放。

监督训练与评估默认在主进程按采样顺序把特征直接读入批次缓冲区，同一文件的相邻行可合并读取。验证和测试按索引递增读取时，对无过滤器、每块一个样本、本机字节序的 `float32` 特征关闭 H5 块缓存，只保留当前文件的句柄。随机训练及其他文件布局继续使用原缓存。设置 `--num-workers` 为正数时仍由工作进程逐条加载并组批。

原始 FFT 导图在独立的幅值数组中原地完成分贝转换，保留全长 FFT、频率坐标和每个分箱的最小值与最大值。

例如，生成 RF0 和 RF1 的对比频谱图可运行

```bash
python scripts/generate_raw_fft_png.py --data-dir ~/Desktop/dataset/droneRFa --paired
```

### 预计算 STFT 特征

支持 `--rf-mode normal|reverse|independent`（默认 `normal`；`reverse` 为反向基线，写入 `_reverse_h5`；推荐清洗流程使用 `independent`，写入 `_independent_h5`）。

```bash
python scripts/precompute_h5.py --feature stft \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent \
  --device mps
```

默认串行读取（`--iq-reader auto --reader-workers 0 --batch-size 1`）。可通过 `--reader-workers` 启用多进程预读。

```bash
python scripts/precompute_h5.py --feature stft \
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
python scripts/precompute_h5.py --feature scf \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent \
  --device mps
```

SCF 默认串行读取（`--iq-reader auto --reader-workers 0`），每个读取任务固定一条 IQ 样本（`--batch-size` 仅用于 STFT）。以下示例启用一个预读进程。

```bash
python scripts/precompute_h5.py --feature scf \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent --device mps \
  --reader-workers 1
```

- 默认 100 ms（10,000,000 点）下，1 / 2 / 3 个预读进程的共享内存占用分别为 160 / 240 / 320 MB，跨 MAT 文件复用进程池。
- 与 STFT 一致，每个 SCF H5 先写入同目录临时文件并在关闭后原子替换目标文件，同时保留跨帧数策略覆盖保护。

#### 100 ms SCF 帧数策略对照

`--fam-frame-policy smooth` 为默认策略，`aligned` 与旧版一致。`smooth` 从原帧数向下寻找满足频点对齐且素因子只有 2、3、5 的最大帧数，额外舍弃超过 2% 或无候选时回退。默认 `nfft=1024`、`hop=256` 下，第二级 FFT 从 39,056 帧变为 38,880 帧，不额外补零。样本边界保持不变，参与 FAM 的信号比原来少了末尾 45,056 点（约 0.451 ms）。频率分辨率和网格内最大值会变化，特别要留意尾部突发信号。

新 H5 记录请求的 `fam_frame_policy` 和实际 `fam_frame_count`，旧文件按 `aligned` 读取。`smooth` 默认在目录名末尾的 `_h5` 前添加 `_smooth`。预计算拒绝跨策略覆盖同名 SCF 文件，训练索引会拒绝混合策略或帧数不一致的文件。

下面用相同的单通道选择规则、文件划分和随机种子进行对照。在仓库根目录执行，使用新的实验目录。评估脚本会写入固定的混淆矩阵路径，示例在每轮结束后将它归档。若该路径已有结果，请先另存。

```bash
(
  set -e
  raw="$HOME/Desktop/dataset/droneRFa"
  run="outputs/scf_100ms_ab"
  cm="outputs/metrics/scf_16class_confusion_matrix.npy"
  test ! -e "$cm" || { echo "请先另存 $cm"; exit 1; }
  mkdir "$run"
  for policy in aligned smooth; do
    data="$run/${policy}_h5"
    python scripts/precompute_h5.py --feature scf --device mps --data-dir "$raw" \
      --sample-length 10000000 --fam-frame-policy "$policy" --output-dir "$data"
    common=(--feature scf --device mps --data-dir "$data" --split-manifest "$run/split.csv" --model-path "$run/$policy.pth")
    python -c 'from src.utils.device import set_random_seed; from scripts.train import main; set_random_seed(42); main()' "${common[@]}"
    python scripts/evaluate.py "${common[@]}" --cm-image-path "$run/$policy.png"
    mv "$cm" "$run/$policy.npy"
  done
)
```

比较两组预计算时间、准确率和 Macro-F1。混淆矩阵每行对应真实类别，对角元素除以该行总数即该类别的召回率。

### 生成特征图片

STFT 和 SCF/FAM 可视化统一先通过 `precompute_h5.py --feature stft|scf` 预计算 `.h5`（局部预览可配合 `--include-labels`），再批量导出图片：

```bash
# 从预计算 H5 生成单通道 STFT/SCF 图片
python scripts/generate_h5_png.py --feature stft --h5-dir ~/Desktop/dataset/DroneRFa_stft_16class_h5
python scripts/generate_h5_png.py --feature scf --h5-dir ~/Desktop/dataset/DroneRFa_scf_16class_h5
# 从未清洗的 independent H5 导出上下双通道对比图片
python scripts/generate_h5_png.py --feature stft --paired --h5-dir ~/Desktop/dataset/DroneRFa_stft_16class_independent_h5
python scripts/generate_h5_png.py --feature scf --paired --h5-dir ~/Desktop/dataset/DroneRFa_scf_16class_independent_h5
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
python scripts/precompute_h5.py --feature stft --rf-mode independent --include-labels {0..16} \
  --stft-freq-bins 512 --stft-time-bins 512 --output-dir outputs/candidates
DATA_DIR=outputs/candidates DEVICE=cuda:0 python -m scripts.run_cleaning_baselines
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

只有经清单回算的 independent H5 可用于监督训练。

```bash
for feature in stft scf; do
  python scripts/precompute_h5.py --rf-mode independent --feature "$feature" --cleaning-manifest "$manifest" --output-dir "outputs/clean_$feature"
done
```

保持原始数据目录与 `--sample-length` 一致。训练时显式指定对应清洗目录。清单中 `candidate_decision`、`candidate_reason` 保留择优前的结论，t-SNE 也显示该阶段的决定。最终仅 `decision=keep` 写入训练数据。`not_selected` 表示两路均有效时未被选中的一路。

#### 导出图传检测正负样本 IQ

`export_detection_iq.py` 从原始双路 `.mat` 中按最终清单的 `source_sample_idx` 和 `rf_channel` 提取 IQ。两种模式需要独立的输出目录。

- 默认 `--sample-type positive` 提取 `decision=keep` 的无人机时间片，排除 `T0000`。本轮预计导出 325 个 H5，共 4,726 条图传（CH0 2,562 条，CH1 2,164 条）。
- `--sample-type negative` 提取清单中 `T0000` 的双路背景，以及无人机同一源文件、同一时间片中与 `keep` 配对的 `drop` 通道。排除双路 `drop`、`quarantine` 和可能也有图传的 `not_selected`。本轮预计导出 341 个 H5，共 5,186 条候选（背景 460 条，对侧 4,726 条，CH0 2,394 条，CH1 2,792 条）。仅有正样本 IQ 归档无法恢复对侧或背景 IQ。

```bash
manifest=outputs/S2_A1_seed43_760_oc5c/final/deepcluster_cleaning_manifest.csv
python scripts/export_detection_iq.py --data-dir /path/to/DroneRFa \
  --cleaning-manifest "$manifest" --output-dir outputs/video_iq --dry-run

# 预检通过后，按 MAT 文件并行导出
python scripts/export_detection_iq.py --data-dir /path/to/DroneRFa \
  --cleaning-manifest "$manifest" --output-dir outputs/video_iq --workers 4 --iq-reader auto

# 负样本单独预检和导出，已有正样本无需重新导出
python scripts/export_detection_iq.py --data-dir /path/to/DroneRFa \
  --cleaning-manifest "$manifest" --output-dir outputs/negative_iq --sample-type negative --dry-run
python scripts/export_detection_iq.py --data-dir /path/to/DroneRFa \
  --cleaning-manifest "$manifest" --output-dir outputs/negative_iq --sample-type negative --workers 4
```

`--data-dir` 指向直接存放原始 `.mat` 文件的目录，省略时使用项目默认原始数据目录。`--cleaning-manifest` 和 `--output-dir` 必填。`--workers` 必须是正整数，默认 `1` 串行导出。多核机器可先试 `--workers 4`，再与 `--workers 8` 比较吞吐量。并行导出优先提交待写入 IQ 字节数较大的 MAT，最终清单顺序保持不变。`--dry-run` 仅在主进程预检。

默认 `--iq-reader auto` 在抽样和导出时直接解压仅使用 gzip 的标准数值 MAT 数据块，其他布局自动使用常规 h5py 读取。若源块宽度超过复制缓冲区的一半，连续导出同一行时最多复用一个已解压的边界块。源块解压失败时会报错。可用 `--iq-reader h5py` 强制常规读取。两种模式共用相同的 H5 压缩配置。

中断后可在相同模式下加 `--resume` 续跑，允许调整 `--workers` 和 `--iq-reader`。续跑会校验样本类型、来源、清单、索引和压缩配置，仅对待写入的文件估算剩余空间。已有未记录样本类型的图传归档按正样本处理。旧版未压缩 H5 请保留在原目录，另选新目录导出。

输出按原始 T 编码分目录，每个有入选样本的源文件对应一个 H5。I、Q 分开保存，沿用原始数据类型，按原时间片编号、物理通道升序排列，逐条记录原索引和物理通道。I、Q 使用 gzip 3 级和 Shuffle 无损压缩，每块包含同一条切片的 125,000 个点，短切片按实际长度分块。上述 IQ 归档不能直接作为 `precompute_h5.py` 的输入。回算图传 STFT 或 SCF/FAM 时仍按上节使用原始 `.mat` 和最终清单。

负样本 H5 的 `/labels` 和清单的 `original_label` 保留原始 T 编码。H5 属性和 `manifest.csv` 额外记录 `detection_label=0`、`negative_source`（背景 `background` 或图传对侧 `paired_opposite`）。H5 属性和 `dataset_summary.json` 标记 `sample_type=negative`，汇总中用 `negative_source_counts` 统计两种来源。全量归档包含原盲审时间片，候选标签来自清洗决定。训练前应按原始文件分组，避免正负配对或同源切片跨集合，独立盲审样本仅用于评估。

- 预检按机型、通道分组，使用固定种子 42 从每组最多抽取 3 条入选切片，在内存中压缩首、中、尾的完整块。按各组未压缩字节数加权估计压缩后 IQ 大小，不含 H5 元数据，不创建输出目录。按双分量 float64 计算，本轮正、负样本未压缩 IQ 分别为 756.16 GB 和 829.76 GB，实际占用取决于信号。
- 正式导出时，若可用空间低于待写入的未压缩量，也会抽样并在低于建议值时告警。建议空间为预计压缩量与最大待写入文件未压缩 IQ 量中较大者再加 10%。
- 主进程按每个文件未压缩 IQ 量的 110% 为已提交且尚未完成的任务预留空间。若剩余空间不足以再提交一个文件，会自动降低并发，等待已有任务完成后重新检查。若单独写入下一个文件仍空间不足，导出停止，可释放空间后续跑。
- `manifest.csv` 记录逐条来源。`dataset_summary.json` 中的 `source_mat_bytes` 仅统计参与导出的完整 MAT 文件，含双通道及未选切片。`iq_layout` 记录压缩配置，`iq_bytes` 为保留 IQ 未压缩量，`h5_bytes` 为所有输出 H5 的实际总大小，`compression_ratio` 为后两者之比。

#### 加载图传检测 IQ

`DetectionIQDataset` 先读取各目录的 `manifest.csv`，核对 H5 元数据、清洗清单指纹、采样率和窗口长度。仅在取样时读取 I、Q 并直接写入同一块 `float32` 数组。可先只传正样本目录检查数据，负样本就绪后再传入 `negative_dir`。指定的目录缺文件时会报错。

```python
from contextlib import closing

import torch

from src.data.detection_iq_dataset import DetectionIQDataset
from src.data.loader import build_dataloader

with closing(DetectionIQDataset("outputs/video_iq", negative_dir="outputs/negative_iq")) as dataset:
    print(len(dataset), dataset.index[0])
    loader = build_dataloader(dataset, device=torch.device("cpu"), shuffle=False)
    iq, labels = next(iter(loader))
    print(iq.shape, iq.dtype, labels.shape, labels.dtype)
```

- 单个样本返回 `(iq, label)`。IQ 形状为 `[2, sample_length]`，第 0 行为 I，第 1 行为 Q。标量标签为 `torch.int64`，图传为 1，背景及图传对侧候选为 0。
- 索引先正后负，各自保留 CSV 顺序。`dataset.index[i]` 保留原始 T 标签、源文件、通道和负样本来源。`source_sample_idx` 是原始时间片编号，`output_row_idx` 是对应 IQ 归档的行号。
- 默认 `batch_size=1`、`num_workers=0`。100 MS/s 下的 100 ms 单窗批次形状为 `[1, 2, 10000000]`，数组占 80 MB。批次大小为 1 时直接增加批次维。启用多进程后每个工作进程预取 1 批 IQ，仅 CUDA 启用锁页内存。预取、设备传输和模型还会占用额外内存。

示例用于检查归档，未划分训练、验证和测试集，也未筛除盲审样本。现有 `train.py` 与 `evaluate.py` 仍接收 STFT 或 SCF 特征。

#### 新实验的独立盲审

独立盲审按机型、距离和 S 高位分层，每层最多抽 15 对，任一通道进入开发审核即排除整对。完成全部开发审核后再抽样。若另用 `usable.csv` 拟合探针，请将该文件也列入 `--exclude-review-csv`。请由独立审核者按随机编号看图，隐藏元数据，逐行填写 `manual_label`，不得回填至开发审核。

```bash
python scripts/eval_cleaning_audit.py sample --paired --data-dir outputs/candidates --output-dir "$run/audit" \
  --exclude-review-csv "$run/CH0_S2/sample_review.csv" "$run/CH1_A1/sample_review.csv"
# 完成 audit.csv 的独立标注后运行
python scripts/eval_cleaning_audit.py evaluate --audit-csv "$run/audit/audit.csv" --cleaning-manifest "$manifest"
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

`export_deepcluster_manifest.py` 为轻量导出，不复制 H5，生成 `deepcluster_cleaning_manifest.csv`、`deepcluster_cleaning_report.json`、双路择优表与对比图，并在有坐标时生成决策 t-SNE 图（自动保留 `T0000` 并排除飞控器，通过源 H5 SHA256 核验一致性）。下游评估须固定原始文件划分与同一测试集，不得清洗后重新随机划分。

### 训练模型

STFT 与 SCF 统一使用单通道输入的 `DroneRFaResNet18`，保持对比实验的网络结构一致。该模型类从 `src.models` 导入，实现在 `src/models/networks.py`。

CUDA 和 MPS 训练每批更新模型和进度条，每 32 批及轮末回传损失，显示最近一批的损失和学习率。CPU 训练仍逐批显示。评估每 32 批及末批回传统计量。训练与评估均按原顺序和每批实际样本数加权计算平均损失。

#### 清洗前后对照

先用清洗前的特征生成并保留原始文件划分。清洗会改变各类别的文件数量，相同种子重新划分也可能使测试文件进入训练集。用最终清洗清单筛选原始划分，再将派生 CSV 用于清洗后的训练。下例中的 `full` 是已有文件，`manifest` 使用上文冻结清单。

```bash
full=outputs/splits/full_16class_seed42.csv
clean=outputs/splits/clean_seed42.csv
python scripts/derive_cleaned_split.py --split-manifest "$full" --cleaning-manifest "$manifest" --output "$clean"
python scripts/train.py --feature stft --data-dir outputs/clean_stft --split-manifest "$clean" \
  --model-path outputs/models/clean_stft.pth
```

派生命令只保留原划分中至少有一条 `keep` 的文件，保留原始标签和集合归属，不覆盖已有 CSV。若保留类别缺少训练、验证或测试文件，命令会报错。当前冻结清单保留 341 个文件、15 个类别，`T0001` 和 `T0100` 没有保留样本。默认分类头仍有 17 个输出，加载时会提示缺少的类别。

对照评估时，两组权重都使用同一份清洗前的特征目录、原始 `--split-manifest` 和相同的类别选项。分别指定 `--model-path`，并在下一次评估前归档混淆矩阵。只在清洗后测试集上评估会改变参与比较的样本。

#### 常规训练

```bash
python scripts/train.py --feature stft --data-dir ~/Desktop/dataset/DroneRFa_stft_16class_h5 \
  --split-manifest outputs/splits/full_16class_seed42.csv --batch-size 64
python scripts/train.py --feature scf --data-dir ~/Desktop/dataset/DroneRFa_scf_16class_h5 \
  --split-manifest outputs/splits/full_16class_seed42.csv --batch-size 64
```

可通过 `--device` 指定设备，例如 `cuda:0`、`mps` 或 `cpu`。

### 测试模型

```bash
python scripts/evaluate.py \
  --feature stft \
  --data-dir ~/Desktop/dataset/DroneRFa_stft_16class_h5 \
  --split-manifest outputs/splits/full_16class_seed42.csv \
  --model-path outputs/models/best_stft_16class_model.pth

python scripts/evaluate.py \
  --feature scf \
  --data-dir ~/Desktop/dataset/DroneRFa_scf_16class_h5 \
  --split-manifest outputs/splits/full_16class_seed42.csv \
  --model-path outputs/models/best_scf_16class_model.pth
```

测试脚本会输出 accuracy、precision、recall、F1-score 和 loss，并将混淆矩阵数组保存到 `outputs/metrics/`，混淆矩阵图片保存到 `outputs/figures/`。

## 可选类别屏蔽实验

可通过 `--exclude-labels` 排除任意原始研究标签。标签与 T 编码的二进制值一致，例如 `T1101` 和 `T1110` 对应 `--exclude-labels 13 14`。程序会在模型内部重映射为连续标签，混淆矩阵坐标仍显示原始标签。

```bash
# STFT：训练与常规评估
python scripts/train.py --feature stft --data-dir "$STFT_H5" \
  --split-manifest "$MANIFEST" --exclude-labels 13 14 --device cuda:0
python scripts/evaluate.py --feature stft --data-dir "$STFT_H5" \
  --split-manifest "$MANIFEST" --exclude-labels 13 14 --device cuda:0

# SCF：训练与常规评估
python scripts/train.py --feature scf --data-dir "$SCF_H5" \
  --split-manifest "$MANIFEST" --exclude-labels 13 14 --device cuda:0
python scripts/evaluate.py --feature scf --data-dir "$SCF_H5" \
  --split-manifest "$MANIFEST" --exclude-labels 13 14 --device cuda:0
```

未显式指定模型路径或混淆矩阵路径时，屏蔽实验自动在文件名中附加排除标签。
