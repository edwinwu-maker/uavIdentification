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

### DeepCluster 审核规则与常用选项

`train_stft_deepcluster.py` 使用轻量 CNN（`src.models.StftCNN`）进行无监督 L2 归一化 KMeans 交替训练（默认 `K=32`、`--epochs 20`、`--inner-epochs 3`），支持以下常用选项：

- `--input-mode stft|rgb`：默认 `stft` 单通道矩阵，可选 `rgb`（`jet` 查表三通道）；两种模式权重不可互换。
- `--input-size FREQ TIME` 指定池化后的频率和时间格数，每轴可选 256 或 512，默认 `256 256`。H5 及审核图仍使用原始 1024×1024 矩阵。
- `--stem-type standard|standard_maxpool|asymmetric` 默认使用原始步长 2 的 3×3 卷积。后两种使用步长 1 的 3×3 或双分支 7×3、3×7 卷积，激活后做 2×2 最大池化。
- `--pool-type avg|avgmax|subband_mil|subband_mil_v15|subband_mil_v16a|subband_mil_v16b` 默认全局平均池化。`avgmax` 拼接全局平均与最大响应。`subband_mil`（v2）支持 STFT 和 RGB，对 8 个子带分别取均值，融合后拼接门控加权值、均值及 4 个粗频段的位置特征，再做 LayerNorm 和 Dropout。
- `--use-modulation` 默认关闭，仅适用于子带模型的单通道 STFT。调制分支将频率压缩至 64 行，沿时间去均值并以 FP32 计算实数 FFT。正频点 1～128 的幅度扣除 9-bin 局部均值后取正部，按原始幅度 RMS 和稳定项 `--mod-tau`（默认 0.15）计算相对幅度。两路对数压缩后经卷积、子带均值和最大值汇聚，再与主干逐带融合。
- v1.5、v1.6A 和 v1.6B 均要求 `--input-mode stft --use-modulation`。三者权重形状相同，恢复时须按 checkpoint 的 `pool_type` 区分。
  - `subband_mil_v15` 主干每个子带保留均值，并对逐时刻的频率峰值取时间轴前 20% 均值（512、256 个输入时间点分别取 3、2 个）。融合后沿用 v1 的逐通道跨带最大值、均值及粗频段位置特征。
  - `subband_mil_v16a` 仅将 v1.5 主干的时间池化比例改为 30%（512、256 个输入时间点分别取 5、2 个）。时间长度为 256 时与 v1.5 的 K 相同。
  - `subband_mil_v16b` 保留 v1.5 的 20% 时间池化，仅调整调制谱。对原序列和循环平移 `T/4` 的序列分别切成两个半窗。每个半窗独立去均值、补零至全长 `T`，再计算实数 FFT 并扣除同样的 9-bin 基线。逐频率行计算每种切分下两个半窗谐波谱的余弦相似度，取两次的均值 `c`。全窗两路调制谱在 `log1p` 后同乘 `0.75 + 0.25 * c`。
- 历史 v1 和 v2 均记录为 `subband_mil`。历史 v1（无 `mil_head.band_gate`）请使用提交 `63551bf` 恢复，v1.5 虽与 v1 权重形状相同，前向计算有差异。
- 恢复模型时读取 checkpoint 的 `stem_type`、`pool_type`、`use_modulation` 和 `mod_tau`，旧文件缺字段时分别使用 `standard`、`avg`、`False` 和 `0.15`。两种标准 Stem 的权重形状相同，无法从权重判断步长。
- `--encode-batch-size N` 独立控制每轮及最终全量编码批量。省略时沿用 `max(4 × batch_size, 256)`，高分辨率实验建议显式设置并先试跑一轮。
- `--reuse-review-dir <参考目录>` 要求输入指纹一致。改变池化尺寸后不能直接复用。改变 Stem 或汇聚方式可保留已标注样本，代表样本按新簇重选，簇处置须重新确认。
- 历史单路 `normal`/`reverse` 基线默认清洗 11 个低质量类（`1,4,6,8,10,11,12,13,14,15,16`），导出时可通过 `--passthrough-labels` 透传其余无人机类。

高分辨率消融示例（每组使用独立输出目录，统一训练批量和 AMP 设置后重跑基线）

```bash
python scripts/train_stft_deepcluster.py --data-dir "$STFT_H5" \
  --device cuda:0 --amp --batch-size 16 --encode-batch-size 16 \
  --labels 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 --rf-channels 0 \
  --n-clusters 60 --epochs 30 --inner-epochs 3 --augment-noise-std 0 \
  --input-size 512 256 --stem-type asymmetric --pool-type avgmax \
  --work-dir outputs/stft_ch0_k60_f512_t256_asym_avgmax
```

与 B3 对照的 512×512 实验（Bash，`STFT_H5` 指向原始候选 H5 目录，使用新的输出目录）

```bash
common=(
  --data-dir "$STFT_H5" --device cuda:0 --amp --input-mode stft
  --input-size 512 512 --stem-type asymmetric --labels {1..16} --rf-channels 0
  --batch-size 64 --encode-batch-size 64 --epochs 30 --inner-epochs 3
  --n-clusters 60 --learning-rate 1e-4 --head-lr-scale 5 --cosine-scale 10
  --augment-time-roll --augment-noise-std 0 --seed 42
)
python scripts/train_stft_deepcluster.py "${common[@]}" --pool-type subband_mil \
  --work-dir outputs/D2_f512_t512_asymmetric_subband_mil_seed42
python scripts/train_stft_deepcluster.py "${common[@]}" --pool-type subband_mil \
  --use-modulation --mod-tau 0.15 \
  --work-dir outputs/D2_D3_v2_inner3_f512_t512_asymmetric_subband_mil_seed42
python scripts/train_stft_deepcluster.py "${common[@]}" --pool-type subband_mil_v15 \
  --use-modulation --mod-tau 0.15 \
  --work-dir outputs/D2_D3_v1.5_f512_t512_asymmetric_subband_mil_seed42
python scripts/train_stft_deepcluster.py "${common[@]}" --pool-type subband_mil_v16a \
  --use-modulation --mod-tau 0.15 \
  --work-dir outputs/D2_D3_v1.6A_f512_t512_asymmetric_subband_mil_seed42
python scripts/train_stft_deepcluster.py "${common[@]}" --pool-type subband_mil_v16b \
  --use-modulation --mod-tau 0.15 \
  --work-dir outputs/D2_D3_v1.6B_f512_t512_asymmetric_subband_mil_seed42
python scripts/train_stft_deepcluster.py "${common[@]}" --pool-type avgmax \
  --work-dir outputs/D1_f512_t512_asymmetric_avgmax_seed42
```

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
