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
│   ├── Yan 等 - 2025 - TASE-Net A Novel Robust Deep-Learning Network for Open-Set Few-Shot UAV Recognition.pdf
│   └── DroneRFa：用于侦测低空无人机的大规模无人机射频信号数据集.pdf
└── outputs/
    ├── README.md                     # 统一实验输出目录规划
    ├── models/                       # 模型权重输出目录
    ├── figures/                      # 图片和曲线输出目录
    ├── logs/                         # 训练与评估日志输出目录
    └── metrics/                      # 指标、曲线数据和混淆矩阵输出目录
```

`outputs/` 是统一实验输出目录。日志默认写入 `outputs/logs/`，模型权重默认写入 `outputs/models/`，图片默认写入 `outputs/figures/`，指标和混淆矩阵数组默认写入 `outputs/metrics/`。

仓库内代码使用 `src.*` 导入路径。FAM 相关实现位于 `src.preprocess`，绘图和 H5 导图工具位于 `src.utils`。

## H5 数据兼容性

默认目录和模型名中的 `16class` 沿用历史命名。监督学习默认包含 16 类无人机和背景，共 17 类。

监督训练、评估和 DeepCluster 在构建索引时检查所用文件的 RF 模式、IQ 切片长度、特征尺寸和计算参数。STFT 比较 FFT、窗长和步长。SCF 还比较分段、FAM 参数、坐标轴、动态范围及归一化方式。请分目录存放不同配置。PNG 导出按文件校验。

旧 H5 缺少 `rf_mode` 时，根据非背景文件的 S 编码和实际通道推断。背景文件可与两种模式搭配。缺失输出尺寸时使用矩阵形状。缺少 `source_sample_idx` 的文件仍可用于监督学习，聚类和清洗导出需要原始样本编号。若缺少实际通道、无法确定关键计算参数或仍为旧版双通道格式，请重新预计算。读取时不会修改原文件。

## 常用命令

以下命令默认从仓库根目录运行。macOS 可将示例中的 `python` 或 `~/Desktop/venv/bin/python` 换成本机虚拟环境的解释器，例如 `~/venv-3.12/bin/python`。

### 反向 RF 通道预计算

```bash
python scripts/precompute_h5.py --feature stft --rf-mode reverse --device mps
python scripts/precompute_h5.py --feature scf --rf-mode reverse --device mps
```

反向模式默认写入原始数据目录旁的 `DroneRFa_<feature>_16class_reverse_h5`。使用 `--cleaning-manifest` 时，清单中的通道必须符合所选模式，否则预计算前会报错。此时反向模式的目录后缀为 `_reverse_cleaned_h5`。显式指定 `--output-dir` 时请为两种模式使用不同目录，以免覆盖同名 H5。

### 预计算 STFT 特征

```bash
python scripts/precompute_h5.py --feature stft \
  --data-dir ~/Desktop/dataset/droneRFa \
  --output-dir ~/Desktop/dataset/DroneRFa_stft_16class_h5 \
  --device mps
```

默认通过 h5py 串行读取（`--iq-reader h5py --reader-workers 0 --batch-size 1`）。MPS 遇到非整除的自适应池化时，会在 CPU 上完成池化和归一化，保留原始时间分桶。

对 gzip 压缩的 MAT 文件，可显式启用并行预读。以下用 T0001 双通道数据举例，输出目录请与原有结果分开。

```bash
~/venv-3.12/bin/python scripts/precompute_h5.py --feature stft \
  --data-dir ~/Desktop/T0001 --output-dir ~/Desktop/T0001_stft_optimized_h5 \
  --rf-mode independent --device mps --iq-reader auto --reader-workers 3 --batch-size 1
```

- `--iq-reader auto` 对仅使用 gzip 过滤器的受支持数据集尝试直接读取压缩块并用 zlib 解压，其他布局和未分配块回退到普通切片。可与串行读取搭配。macOS 并行读取本地文件时会对相邻压缩块预读，减少交错小块读取造成的等待。
- `--reader-workers` 为正时启动常驻读取进程。共享 IQ 内存约为 `(进程数 + 1) × batch_size × sample_length × 8` 字节，上例约 320 MB，另需预留计算内存。内存不足时优先减小批量或进程数。
- 主进程按原样本位置写入，每个 STFT 文件成功关闭后才替换目标文件。日志中的 `read/wait` 包含等待预读的时间，并行时各阶段的耗时不能直接当作独立读取耗时。

### 预计算 SCF/FAM 特征

预计算默认每条读取 10,000,000 点，在 100 MHz 下对应 100 ms。省略 `--segment-samples` 时，整条样本做一次 FAM；每批处理 512 对频率通道。

```bash
python scripts/precompute_h5.py --feature scf \
  --data-dir ~/Desktop/dataset/droneRFa \
  --output-dir ~/Desktop/dataset/scf_100ms_h5 \
  --device mps
```

同一批 100 ms 样本上，10 ms 分段平均基线使用 `--segment-samples 1000000`，约 84 ms 对照使用 `--segment-samples 8388608`（取前 2²³ 点）。复现旧版绘图的 10 ms 输入时使用 `--sample-length 1000000`。

对照实验为每组指定独立的 H5 目录、模型文件和评估输出，训练共用同一文件级划分。例如，100 ms 组使用：

```bash
python scripts/train.py --feature scf --data-dir ~/Desktop/dataset/scf_100ms_h5 \
  --split-manifest outputs/splits/full_16class_seed42.csv --model-path outputs/models/scf_100ms.pth
python scripts/evaluate.py --feature scf --data-dir ~/Desktop/dataset/scf_100ms_h5 \
  --split-manifest outputs/splits/full_16class_seed42.csv --model-path outputs/models/scf_100ms.pth
```

### 生成特征图片

STFT 和 SCF/FAM 可视化统一先通过 `precompute_h5.py --feature stft|scf` 预计算 `.h5`（需要局部预览时可配合 `--include-labels`），再从 `.h5` 批量导出图片：

```bash
# 从预计算 H5 生成单通道 STFT/SCF 图片
python scripts/generate_h5_png.py --feature stft --h5-dir ~/Desktop/dataset/DroneRFa_stft_16class_h5
python scripts/generate_h5_png.py --feature scf --h5-dir ~/Desktop/dataset/DroneRFa_scf_16class_h5
# 从未清洗的 independent H5 导出上下双通道对比图片
python scripts/generate_h5_png.py --feature stft --paired --h5-dir ~/Desktop/dataset/DroneRFa_stft_16class_independent_h5
python scripts/generate_h5_png.py --feature scf --paired --h5-dir ~/Desktop/dataset/DroneRFa_scf_16class_independent_h5
```

H5 生成的图片默认保存到 H5 目录旁：`normal`/`reverse` 为 `<feature>_png/`，未传 `--paired` 的 `independent` 为 `<feature>_independent_png/`，传 `--paired` 时为 `<feature>_paired_png/`（仅接受未清洗的 `independent` H5），按类别子目录组织且文件名包含 H5 中记录的实际 RF 通道编号。图片与模型输入一致：STFT 显示逐样本 z-score 归一化功率（色条不表示可跨图片比较的绝对功率），SCF/FAM 经过 dB 压缩与主定义域 z-score 归一化。

实验使用带 `16class` 的独立目录和文件名，不覆盖已有产物。DeepCluster 实验使用独立 `work-dir` 保存训练与审核产物。

### 双路候选清洗与人工择优

以下为仓库根目录下的 Bash 示例，使用已激活的 Python 环境。每次实验使用新目录。候选 H5 每个完整时间片有两行，按 RF0、RF1 分块写入。按 `(文件名, source_sample_idx)` 配对，不能按相邻行配对。只有经清单回算的 independent H5 可用于监督训练。

```bash
python scripts/precompute_h5.py --feature stft --rf-mode independent --include-labels {0..16} --output-dir outputs/candidates
for ch in 0 1; do
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --labels {1..16} --rf-channels "$ch" --work-dir "outputs/rf$ch"
done
```

分别填写两个目录的 `cluster_review.csv` 和 `sample_review.csv`（规则见下节）。覆盖全部无人机类别，不传 `--passthrough-labels`。背景自动保留两路。

```bash
python scripts/export_deepcluster_manifest.py --data-dir outputs/candidates --work-dir outputs/rf0 outputs/rf1 --output-dir outputs/draft
```

查看 `outputs/draft/pair_images`，上图 RF0、下图 RF1。在 `pair_review.csv` 中填写 `selected_rf=0` 或 `1` 及 `confirmed=true`。仅两路均 keep 时需要择优。结构不清晰时留空，两路均隔离。固定色阶显示各自归一化的 STFT，不能比较绝对功率。冻结聚类审核后，使用同一批数据重新导出。

```bash
python scripts/export_deepcluster_manifest.py --data-dir outputs/candidates --work-dir outputs/rf0 outputs/rf1 --pair-review outputs/draft/pair_review.csv --output-dir outputs/final
manifest=outputs/final/deepcluster_cleaning_manifest.csv
for feature in stft scf; do
  python scripts/precompute_h5.py --rf-mode independent --feature "$feature" --cleaning-manifest "$manifest" --output-dir "outputs/clean_$feature"
done
```

保持原始数据目录与 `--sample-length` 一致。训练时显式指定对应清洗目录。清单中 `candidate_decision`、`candidate_reason` 保留择优前的结论，t-SNE 也显示该阶段的决定。最终仅 `decision=keep` 写入训练数据。`not_selected` 表示两路均有效时未被选中的一路。

独立盲审按机型、距离和 S 高位分层，每层最多抽 15 对，任一通道进入开发审核即排除整对。请由独立审核者按随机编号看图，隐藏元数据，逐行填写 `manual_label`，不得回填至开发审核。

```bash
python scripts/eval_cleaning_audit.py sample --paired --data-dir outputs/candidates --output-dir outputs/audit --exclude-review-csv outputs/rf0/sample_review.csv outputs/rf1/sample_review.csv
# 完成 audit.csv 的独立标注后运行
python scripts/eval_cleaning_audit.py evaluate --audit-csv outputs/audit/audit.csv --cleaning-manifest "$manifest"
```

查看报告的 `paired.overall` 及分组结果。成对指标仅使用两路都有明确标注的时间片。原规则漏选率为仅反向通道有效的对数除以至少一路有效的对数。累计结果描述抽样集，不能直接当作全量数据比例。顶层指标按物理通道样本统计。

### DeepCluster 独立图传清洗

从随机初始化的 CNN 开始，交替执行全量编码、L2 归一化、KMeans 伪标签和分类训练。默认处理低质量的 11 类 `1,4,6,8,10,11,12,13,14,15,16`，不使用机型标签训练。

```bash
~/Desktop/venv/bin/python scripts/train_stft_deepcluster.py \
  --data-dir <原始clean-H5目录> --work-dir outputs/stft_deepcluster --device mps
```

默认 K=32、20 轮聚类反馈，每轮伪标签训练 3 个 epoch（`--inner-epochs 3`）。可分别用 `--n-clusters 16`、`--n-clusters 64` 做对照。每轮重置分类头、按簇均衡抽样，最终更新后重新聚类。CNN 不包含 decoder，也不使用重建误差阈值。

训练固定执行 `--epochs` 指定的轮数，默认20轮。history 和日志保留轮间 `reassignment_nmi` 作为诊断指标，不参与停止决策。训练结束后重新编码、聚类，最终聚类种子为 `seed + epochs`；checkpoint 与训练报告的 `training_summary` 记录 `epochs_requested` 和 `epochs_completed`。

输入形式由 `--input-mode stft|rgb` 选择，默认 `stft` 保持原单通道浮点矩阵输入。两种模式均从 H5 读取 STFT，截断至 `[-5, 5]`、除以 5 并平均池化至 256×256，保持原坐标方向；`rgb` 再以固定 256 色 `jet` 查找表映射为三通道像素矩阵，RGB 分量统一缩放至 `[-1, 1]`。输入不包含标题、坐标轴、色条或留白，也不需要保存中间 PNG。该映射使用的强度范围与审核图的 `[-3, 3]` 显示范围不同。

```bash
~/Desktop/venv/bin/python scripts/train_stft_deepcluster.py \
  --data-dir <原始clean-H5目录> --input-mode rgb \
  --work-dir outputs/stft_deepcluster_rgb --device mps
```

CNN 首层随模式使用 1 或 3 个输入通道。`deepcluster.pt` 记录 `input_mode`、`in_channels` 和 `colormap`，`training_report.json` 的 `parameters.input_mode` 记录本次选择；重建模型时按 checkpoint 的 `in_channels` 初始化。两种模式的权重不能直接互换。对照实验使用独立工作目录，并可通过 `--reuse-review-dir` 固定审核样本。

DeepCluster 使用轻量五层 CNN：通道依次为 `32,64,128,256,256`，每层采用 `3×3 / stride=2 / padding=1` 无偏置卷积、BatchNorm2d 和 ReLU；空间尺寸依次为 `128,64,32,16,8`，末端经全局平均池化和 `256→128` 线性层输出特征。卷积采用 Kaiming normal（fan_in、ReLU）初始化。BN 训练时更新运行统计，编码时使用 eval 模式及运行统计，不额外预热或校准。

checkpoint 和报告的 `model_type` 为 `stft_light_cnn`，`algorithm` 为 `deepcluster_v1`，`feature_transform` 为 `l2`。重建时使用 `src.models.StftCNN`，传入保存的 `latent_dim`、`in_channels` 后严格加载 `model_state_dict`，提取特征前调用 `eval()`；BN 运行统计随 state_dict 保存。

轻量 CNN 约101万参数、0.269 GMAC（256×256 输入，仅统计卷积和全连接）。对照实验固定数据、输入模式、批次大小、seed、K、轮数和学习率，使用独立工作目录，并通过 `--reuse-review-dir` 复用相同盲审样本及逐样本审核。

审核工作目录中的 `cluster_review.csv`（可优先查看 `cluster_review_sheets/` 下每簇一张的 `3×4` `center/boundary/random` 盲审拼图，可疑样本再按 `display_id` 查阅 `deepcluster_review_images/` 单张原图）：填写 `decision=keep/drop/quarantine`；`sample_review.csv` 只填写 `manual_label` 和 `confirmed`。逐样本标签为 `video`（可确认的有效图传）、`other`（明确应剔除的其它信号）、`uncertain`（无法确认），分别自动映射为 `keep/drop/quarantine`。两种审核均需明确填写 `confirmed=true` 才生效。已确认的簇或逐样本标签均不得为空；空标签表示尚未标注，不等同于 `uncertain`。`cluster_review.csv` 须覆盖所有非空簇且拒绝冲突填写（`mixed=true` 或 `confirmed=false` 时不得填 `keep/drop`，`confirmed=true` 时 `decision` 不得为空）。逐样本决定优先；混合簇设 `mixed=true`（`decision` 保持 `quarantine` 或留空）后整簇默认隔离，只允许逐样本覆盖。未确认的逐样本标签不覆盖整簇决定；未确认的簇默认隔离。仅保留可确认的可用图传；纯背景、仅控制跳频、明确非目标通信可剔除；弱信号或混合信号仍可确认有效图传时标为 `video`，无法确认时标为 `uncertain` 并隔离。簇代表图仅辅助审核，距离近或抽样一致不证明整个簇有效。

`audit.csv` 是与开发审核分离的固定盲审样本，`manual_label` 使用 `video/other/uncertain`；应在处置决定冻结后填写，仅用于评估，不参与清洗决定。原始高分辨率审核图用于检查池化可能掩盖的细窄信号。重跑保留同身份、同输入指纹的样本审核；簇编号不具有跨运行语义，簇级处置需要重新确认。

盲审中，`other` 用于 `nonvideo_drop_recall`；`drop_precision` 只计算已删除的 `video/other`，`uncertain` 仅进入标签/处置分布和总体隔离率，空标签不计入已标注数。

不同方法使用独立 `work-dir`，添加 `--reuse-review-dir <参考实验目录>` 复用同一盲审样本和已有逐样本审核；要求输入指纹一致。这样可固定审核集，而非仅依赖相同随机种子。各方法的簇处置仍需重新确认。

```bash
~/Desktop/venv/bin/python scripts/export_deepcluster_manifest.py \
  --data-dir <原始clean-H5目录> --work-dir outputs/stft_deepcluster \
  --output-dir <新的清洗输出目录>
```

支持在 `--work-dir` 中同时传入多个目录（如分通道 `RF0/RF1` 实验）合并导出，并可通过 `--passthrough-labels` 指定需要直接透传保留的原始类别（例如 `2 3 5 7 9`）。导出为轻量清单模式，不复制 H5 数据，仅在目标目录生成 `deepcluster_cleaning_manifest.csv`、`deepcluster_cleaning_report.json` 及决策 t-SNE 图；源文件不修改，目标不覆盖。`T0000` 自动透传保留，飞控器类别排除；未纳入本轮类别且未在 `--passthrough-labels` 中的文件不写入保留清单，另列报告。训练及导出通过源 H5 全文件 SHA256 核验内容，数据量大时需要额外顺序读取。下游预计算 STFT/SCF 特征时，在 `precompute_h5.py` 中传入 `--cleaning-manifest <output-dir>/deepcluster_cleaning_manifest.csv` 即可仅对 `decision=keep` 的原始 IQ 样本计算 H5。审核采用人工语义，表征训练无监督。该实验允许全量无标签聚类，属于现有数据整理，不能据此宣称未见文件泛化能力。

训练结束后自动生成 `deepcluster_tsne_clusters.png`（簇编号）和 `deepcluster_tsne_original_labels.png`（原始 T 类别）。投影使用最终参与 KMeans 的 L2 归一化特征，单通道与 RGB 模式采用相同流程。`deepcluster_tsne.csv` 保存坐标与完整样本身份，`training_report.json` 的 `tsne` 记录参数及抽样数量。

审核导出时复用同一坐标，按 `keep/drop/quarantine` 着色生成决策图（单 `--work-dir` 写入 `deepcluster_tsne_decisions.png`，多 `--work-dir` 按目录名写入 `tsne/<work-dir>/deepcluster_tsne_decisions.png`）；`T0000` 不参与投影。工作目录缺少坐标时仍可导出清洗清单与报告，报告注明未生成处置图。坐标与当前分配表身份不匹配时拒绝导出。

最多展示10,000条样本，超出时按实验 seed 均匀无放回抽样，小簇不保证覆盖。投影使用二维、`perplexity=min(30, 展示数量-1)`、自动学习率和1,000次迭代；PCA 初始化，单维特征改用随机初始化，常量特征使用零坐标并注明退化。同次实验的各图共享坐标范围；不同实验分别拟合，位置不可直接比较。t-SNE 只用于观察邻域与审核结果，不参与聚类或清洗判定。

对照实验应使用相同数据和人工审核预算，比较单通道 CNN+DeepCluster+审核、RGB CNN+DeepCluster+审核。关注明确图传错误剔除率、隔离率、删除集合无效样本比例及逐类/逐文件覆盖；训练损失、NMI 和 t-SNE 不代替清洗验收。下游识别须固定原始文件划分与同一个测试集，不能清洗后重新随机划分。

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
