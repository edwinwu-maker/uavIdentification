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
│   ├── precompute_h5.py              # 统一预计算入口，支持 --feature stft|scf
│   ├── generate_h5_png.py            # 统一 H5 导图入口，支持 --feature stft|scf
│   ├── generate_raw_fft_png.py       # 从原始 .mat IQ 生成单通道 FFT 频谱 PNG
│   ├── train_stft_deepcluster.py     # DeepCluster 训练、伪标签反馈与人工审核
│   ├── export_deepcluster_manifest.py # 按人工确认决定轻量导出清洗清单、审计报告与处置图
│   └── eval_cleaning_audit.py        # 独立清洗盲审抽样与效果评估脚本
├── src/
│   ├── data/
│   │   ├── labels.py                 # 类别定义、T 编码与标签解析
│   │   ├── drone_rfa_io.py           # MAT 读取、RF 选择与 IQ 样本切片
│   │   ├── h5_schema.py              # H5 格式校验与特征参数读取
│   │   ├── h5_index.py               # 共享样本索引与跨文件一致性校验
│   │   ├── h5_dataset.py             # 监督学习 Dataset
│   │   ├── loader.py                 # DataLoader 构造
│   │   ├── class_filter.py           # 类别过滤和连续映射
│   │   └── splits.py                 # 文件级数据划分
│   ├── cleaning/
│   │   ├── dataset.py                # 聚类样本预加载与变换
│   │   ├── clustering.py             # DeepCluster 训练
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

### 预计算 STFT 特征

支持 `--rf-mode normal|reverse|independent`（默认 `normal`；`reverse` 为反向基线，写入 `_reverse_h5`；推荐清洗流程使用 `independent`，写入 `_independent_h5`）。

```bash
python scripts/precompute_h5.py --feature stft \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent \
  --device mps
```

默认通过 `h5py` 串行读取（`--iq-reader h5py --reader-workers 0 --batch-size 1`）。对 gzip 压缩的 MAT 文件，可显式启用直接块解压与多进程预读加速：

```bash
python scripts/precompute_h5.py --feature stft \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent --device mps \
  --iq-reader auto --reader-workers 3 --batch-size 1
```

- `--iq-reader auto` 对仅含 gzip 过滤器的标准数据集尝试直接解压，其他布局自动回退 `h5py`。
- `--reader-workers` 为正时启动常驻读取进程，共享内存约占 `(进程数 + 1) × batch_size × sample_length × 8` 字节（上例约 320 MB），内存不足时优先减小批量或进程数。
- 每个 STFT H5 先写入临时文件并在关闭后原子替换目标文件，避免中途失败污染已有输出。

### 预计算 SCF/FAM 特征

预计算默认每条读取 10,000,000 点（100 MHz 下对应 100 ms）；省略 `--segment-samples` 时整条样本做一次 FAM，默认每批处理 512 对频率通道。

```bash
python scripts/precompute_h5.py --feature scf \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent \
  --device mps
```

SCF 同样支持复用共享内存 MAT 预读与直接 gzip 块解压（默认 `--iq-reader h5py --reader-workers 0`），每个读取任务固定一条 IQ 样本（`--batch-size` 仅用于 STFT）：

```bash
python scripts/precompute_h5.py --feature scf \
  --data-dir ~/Desktop/dataset/droneRFa \
  --rf-mode independent --device mps \
  --iq-reader auto --reader-workers 1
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

以下为仓库根目录下的 Bash 示例，使用已激活的 Python 环境。每次实验使用新目录。候选 H5 每个完整时间片有两行，按 RF0、RF1 分块写入。按 `(文件名, source_sample_idx)` 配对，不能按相邻行配对。只有经清单回算的 independent H5 可用于监督训练。

```bash
python scripts/precompute_h5.py --feature stft --rf-mode independent --include-labels {0..16} --output-dir outputs/candidates
for ch in 0 1; do
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels "$ch"
done
```

分别填写两个目录的 `cluster_review.csv` 和 `sample_review.csv`（规则见下节）。覆盖全部无人机类别，不传 `--passthrough-labels`。背景自动保留两路。

```bash
python scripts/export_deepcluster_manifest.py --data-dir outputs/candidates --work-dir outputs/D2_D3_rf0 outputs/D2_D3_rf1 --output-dir outputs/draft
```

查看 `outputs/draft/pair_images`，上图 RF0、下图 RF1。在 `pair_review.csv` 中填写 `selected_rf=0` 或 `1` 及 `confirmed=true`。仅两路均 keep 时需要择优。结构不清晰时留空，两路均隔离。固定色阶显示各自归一化的 STFT，不能比较绝对功率。冻结聚类审核后，使用同一批数据重新导出。

```bash
python scripts/export_deepcluster_manifest.py --data-dir outputs/candidates --work-dir outputs/D2_D3_rf0 outputs/D2_D3_rf1 --pair-review outputs/draft/pair_review.csv --output-dir outputs/final
manifest=outputs/final/deepcluster_cleaning_manifest.csv
for feature in stft scf; do
  python scripts/precompute_h5.py --rf-mode independent --feature "$feature" --cleaning-manifest "$manifest" --output-dir "outputs/clean_$feature"
done
```

保持原始数据目录与 `--sample-length` 一致。训练时显式指定对应清洗目录。清单中 `candidate_decision`、`candidate_reason` 保留择优前的结论，t-SNE 也显示该阶段的决定。最终仅 `decision=keep` 写入训练数据。`not_selected` 表示两路均有效时未被选中的一路。

独立盲审按机型、距离和 S 高位分层，每层最多抽 15 对，任一通道进入开发审核即排除整对。请由独立审核者按随机编号看图，隐藏元数据，逐行填写 `manual_label`，不得回填至开发审核。

```bash
python scripts/eval_cleaning_audit.py sample --paired --data-dir outputs/candidates --output-dir outputs/audit --exclude-review-csv outputs/D2_D3_rf0/sample_review.csv outputs/D2_D3_rf1/sample_review.csv
# 完成 audit.csv 的独立标注后运行
python scripts/eval_cleaning_audit.py evaluate --audit-csv outputs/audit/audit.csv --cleaning-manifest "$manifest"
```

查看报告的 `paired.overall` 及分组结果。成对指标仅使用两路都有明确标注的时间片。原规则漏选率为仅反向通道有效的对数除以至少一路有效的对数。累计结果描述抽样集，不能直接当作全量数据比例。顶层指标按物理通道样本统计。

### DeepCluster 训练与审核

**当前阶段（2026-12-25）** 已冻结网络结构，进入人工审核。请从 [CH0 / CH1 审核路线](docs/deepcluster_review.md) 打开已有分簇和审核材料。下方训练命令和历轮实验仅供复现。

#### CH0 正式清洗基线 · 离线 S2（`B0_off_S2`）

CH0 人工审核和清单导出统一使用 [offline_s2/work](outputs/CH0_S2_review_seed43/offline_s2/work/)。从 [60 张簇拼图](outputs/CH0_S2_review_seed43/offline_s2/work/cluster_review_sheets/) 开始，填写工作目录下的 `cluster_review.csv` 和 `sample_review.csv`。双路导出时，将上节示例中的 `outputs/D2_D3_rf0` 替换为该工作目录。循环内 S2-A 仅作历史对照。

1. 用 7,815 条 CH0 候选训练 B0（D2_D3 v1，seed 43）。每轮固定原型头，更新编码器。保留调制分支，时间 Top-K=4，α=1，β=0.5，输出 384 维特征。
2. 训练结束后固定编码器，用 16 个 T0000 文件的 230 条 CH0 背景样本估计均值和收缩白化矩阵（η=0.60）。对候选特征做 L2 归一化、背景中心化、白化，再做 L2 归一化。
3. 离线重跑 KMeans（K=60，seed 73，n_init=10），结果不再反馈训练。审核以 `deepcluster_assignments.csv` 为准，保留配套的 `refit.npz` 和 `training_report.json` 中的 `review_refit` 记录。

#### CH1 正式清洗基线 · A1（K=40）

CH1 人工审核和清单导出统一使用 [A1_seed43](outputs/CH1_K40_ablation_f9k7u1qy/A1_seed43/)。双路导出时，将上节示例中的 `outputs/D2_D3_rf1` 替换为该工作目录。B0 粗审仅作历史对照，禁止按簇号迁移审核决定。

1. A1 使用 7,815 条 CH1 候选（512×512 STFT），采用 D2_D3 v1、seed 43 和确定性执行，按 power 方式有放回采样（指数 0.75），训练 30 轮。
2. STFT 主干使用时间 Top-K=4。调制分支经周期性增强（α=1）后，与主干按 8 个频率子带拼接，在 MIL 池化前用 1×1 卷积融合。β=0 仅关闭输出端的独立调制特征拼接。128 维融合特征经 L2 归一化后用于 KMeans（K=40），分簇以 `deepcluster_assignments.csv` 为准。
3. 查看 [40 张簇拼图](outputs/CH1_K40_ablation_f9k7u1qy/A1_seed43/cluster_review_sheets/)，填写 `cluster_review.csv`。C13 和 C20 均已发现图传与背景混杂，先隔离再逐样本复核，不能整簇丢弃。初始 `sample_review.csv` 仅覆盖这两簇 285 条中的 24 条，逐审时按分配表核对完整名单。

#### 训练与历史实验复现

训练入口默认使用原始 D2_D3 v1。每次必须用 `--rf-channels 0` 或 `--rf-channels 1` 指定一路。默认分别输出到 `outputs/D2_D3_rf0` 和 `outputs/D2_D3_rf1`。双路导出时显式传入两个工作目录，见上节。

- 支持 512×512 和 1024×1024 单通道候选 STFT H5，参与聚类的文件尺寸须一致。截断缩放后，512×512 直接用于训练，1024×1024 经 2×2 平均池化至 512×512。两种尺寸的标准化与池化顺序不同，聚类结果可能有差异。审核图仍使用源 H5 原始矩阵。主干使用 7×3 和 3×7 双分支首层。
- 调制分支将频率压缩到 64 行，沿时间去均值后以 FP32 计算实数 FFT。取前 128 个非零频点的幅度及其相对幅度，分别做 `log1p`。相对幅度的分母为 `sqrt(mean(magnitude²) + tau²)`，默认 `--mod-tau 0.15`。
- 两个分支默认各按 8 个频率子带取均值和最大值，逐带融合后拼接跨带最大值、均值和 4 个粗频段的位置特征，投影到 128 维。
- `--stft-time-topk` 默认 1，保留原始最大值。取 2 或 4 时，仅 STFT 主干的峰值分支在子带内先沿频率取最大值，再对 16 个时间位置中最大的 K 个值求均值。调制分支不变。
- `--periodicity-alpha` 为有限非负数，默认 0，关闭周期增强。启用时复用调制谱计算每个子带的周期性评分，按 `1 + alpha × 评分` 缩放。周期性也可能来自干扰，仍需审核共存样本。
- `--periodicity-target fused`（默认）在融合层 BN 和 ReLU 后进行缩放，兼容 Round 6。`--periodicity-target modulation` 仅在调制分支 GroupNorm 后、拼接前缩放，STFT 分支保持原值。α 为 0 时两者均跳过评分。
- `--mod-embedding-beta` 为有限非负数，默认 0，保留原 128 维输出。β > 0 时，对进入融合层的调制子带分别取跨带最大值和均值，拼成 256 维。将原融合特征和独立调制特征分别做 FP32 L2 归一化，后者乘 β，再拼成 384 维供余弦分类头与 KMeans 使用。两路均非零时，整体归一化前的 `feat_norm` 约为 `sqrt(1 + β²)`。
- 两路为单位向量时，整体归一化后的平方距离中，独立调制项系数为 `β² / (1 + β²)`。报告和权重中的 `training_summary.mod_distance_share` 记录最终聚类特征中调制部分的方差和占总方差和的比例，即全体样本两两平方距离中该部分的实际占比。
- 默认训练全部 16 类无人机，K=60，30 轮，每轮训练 3 个内层 epoch。训练和全量编码批量均为 64，可分别用 `--batch-size`、`--encode-batch-size` 调小。默认使用时间循环平移、零附加噪声、seed 42，CUDA 默认开启 AMP，可用 `--no-amp` 关闭。
- 每个内轮有放回抽取 N 个样本。设样本所在簇大小为 n，`--cluster-sampling inverse`（默认）按 1/n 加权，`inverse-sqrt` 按 1/√n 加权。每个外轮汇总所有内轮的实际覆盖率、最高抽取次数和未抽到的样本数。最终簇大小及惯量以 `training_summary` 的 `final_cluster_counts` 和 `final_inertia` 为准，`final_reassignment_nmi` 比较末轮更新前与导出时的分配。
- 已有训练或审核产物的工作目录会被拒绝。重跑时用 `--work-dir` 指定新目录。可用 `--reuse-review-dir` 复用数据指纹一致的逐样本审核，簇决定须重新确认。

```bash
python scripts/train_stft_deepcluster.py --data-dir "$STFT_H5" --rf-channels 0 \
  --device cuda:0 --work-dir outputs/D2_D3_rf0_repeat --reuse-review-dir outputs/D2_D3_rf0
```

CH1 AL K40 采样对照在仓库根目录分两阶段运行，可用 `PY`、`DATA_DIR`、`DEVICE` 覆盖服务器默认值。将每阶段打印的实验目录分别赋给 `SCREEN` 和 `CONFIRM`。初筛评估需要原 K40 的报告和分配 CSV，复验还需原 K30、K50、K60 的对应文件，均沿用 `outputs/CH1_AL_f512_t512_K*_ep30_seed43/` 路径。

```bash
bash scripts/run_ch1_sampling.sh screen
"${PY:-/home/wurixin/venv-3.10/bin/python}" scripts/eval_ch1_sampling.py "$SCREEN"

# seed 43 通过筛选后，追加 seed 42 和 44
bash scripts/run_ch1_sampling.sh confirm
"${PY:-/home/wurixin/venv-3.10/bin/python}" scripts/eval_ch1_sampling.py "$SCREEN" "$CONFIRM"
```

初筛要求前 10 轮平均覆盖率提高至少 5 个百分点、单样本最高抽取次数降低至少 50%、末 5 轮平均重分配 NMI 降幅不超过 0.02、最终最大簇占比增幅不超过 3 个百分点。复验分别比较全体样本、原四组中所属簇的最大机型占比均低于 30% 的样本及其余样本的跨种子 ARI。该分组仅用于稳定性分析，仍需检查审核图。

在服务器仓库根目录执行 `bash scripts/run_round6.sh` 可后台串行运行 ch0 的五组实验。默认使用 `/home/wurixin/venv-3.10/bin/python` 和 `/mnt/ssd/wurixin/DroneRFa_stft`，可通过环境变量 `PY` 和 `DATA_DIR` 指定其他路径。固定 K=60、噪声 0.010、τ=0.15、seed=43，沿用 M 的其他训练参数。按 (Top-K, α) 依次执行 X (2, 0)、Y (4, 0)、Z (1, 0.5)、AA (1, 1)、AB (2, 0.5)。在新建的 `outputs/D2_D3_v1_ch0_f512_t512_ep30_round6_时间戳/` 查看 `all.log`、`summary.txt` 和各组的 `train.log`，全部成功后标记 `DONE`，有失败则标记 `FAILED`。

执行 `bash scripts/run_round7.sh` 可用相同的服务器路径、训练参数和日志规则运行 Round 7，输出到 `outputs/D2_D3_v1_ch0_f512_t512_ep30_round7_时间戳/`。五组均显式选择 `modulation`，依次为 AC (1, 0.5)、AD (1, 1)、AE (2, 0.5)、AF (4, 0.5)、AG (4, 1)。前三组分别与 Z、AA、AB 对照增强位置，后两组与 Y 对照增强强度。

执行 `bash scripts/run_round8.sh` 可后台串行运行 Round 8，沿用 Round 7 的服务器路径、日志规则和训练参数，固定 ch0、Top-K=4、`modulation`。按 (α, β) 依次运行 AH (0, 0.25)、AI (0, 0.50)、AJ (0, 1.00)、AK (1, 0.25)、AL (1, 0.50)，前三组与 Y 对照，后两组与 AG 对照。结果写入 `outputs/D2_D3_v1_ch0_f512_t512_ep30_round8_时间戳/`。

旧命令需移除 `--input-mode`、`--input-size`、`--stem-type`、`--pool-type` 和 `--[no-]use-modulation`。新权重和报告标记 `model_variant=d2_d3_v1`，同时记录 `stft_time_topk`、`periodicity_alpha`、`periodicity_target` 和 `mod_embedding_beta`。这四个参数会改变前向计算，无法从权重形状推断。确认属于此系列后，按下例恢复，原始 v1 权重缺少新字段时沿用默认值。

```python
model = StftCNN(
    latent_dim=ckpt["latent_dim"], mod_tau=ckpt["mod_tau"],
    stft_time_topk=ckpt.get("stft_time_topk", 1),
    periodicity_alpha=ckpt.get("periodicity_alpha", 0.0),
    periodicity_target=ckpt.get("periodicity_target", "fused"),
    mod_embedding_beta=ckpt.get("mod_embedding_beta", 0.0),
)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
```

历史版本请先核实实验配置。原始 v1（`63551bf`）与 v2（`e0078e9`）均记录为 `subband_mil`，v2 含 `mil_head.band_gate`。v1.5（`b9e04b9`）和 v1.6A/B（`1fa39bd`）与 v1 的权重形状相同，前向计算不同，须按历史 `pool_type` 回到对应提交复现。

**审核文件填写规则**：

- `cluster_review.csv`（可优先看 `cluster_review_sheets/` 的 `3×4` 盲审拼图，可疑样本再看 `deepcluster_review_images/` 单图）：填写 `decision=keep/drop/quarantine` 与 `confirmed=true`。须覆盖所有非空簇；`mixed=true` 或 `confirmed=false` 时不得填 `keep/drop`（整簇默认隔离，仅允许逐样本覆盖）。
- `sample_review.csv`：仅填写 `manual_label`（`video` / `other` / `uncertain`，自动映射为 `keep` / `drop` / `quarantine`）和 `confirmed=true`。已确认的逐样本决定优先于整簇决定；空标签表示未标注，不等同于 `uncertain`。
- `audit.csv`：与开发审核隔离的独立盲审集，使用相同 `video/other/uncertain` 标签，仅用于评估，不得回填开发审核。

`export_deepcluster_manifest.py` 为轻量导出，不复制 H5，仅生成 `deepcluster_cleaning_manifest.csv`、`deepcluster_cleaning_report.json` 及决策 t-SNE 图（自动保留 `T0000` 并排除飞控器，通过源 H5 SHA256 核验一致性）。下游评估须固定原始文件划分与同一测试集，不得清洗后重新随机划分。

### 训练模型

STFT 与 SCF 统一使用单通道输入的 `DroneRFaResNet18`，保持对比实验的网络结构一致。该模型类从 `src.models` 导入，实现在 `src/models/networks.py`。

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
