# 单通道图传检测实验

每个 100 ms IQ 窗只给出一个图传分数。训练和验证使用[冻结划分 V2](../readme.md#图传检测-iq-固定划分-v2)，测试由独立的[评估工具](detection_snr_evaluation.md)完成。目标是衡量同一清洗库内已知机型在新录波上的表现。DeepCluster 已接触全库，训练使用随机初始化的 ResNet-18，不能据此推断未知机型或独立采集环境的性能。

## 先检查数据和运行环境

从仓库根目录运行。服务器需有正负两份 IQ 归档和完整的四份 V2 划分文件。归档根目录包含 `positive/`、`negative/`，每个目录中均需有 `manifest.csv` 及相应 H5。用 `--split-dir` 指定划分，默认 `outputs/splits/detection_iq_seed42`。训练入口校验清洗清单、采样参数、划分指纹和样本身份，仅读取 train 和 val 的 IQ。

Windows 先执行 `conda activate droneRFa`，macOS 用 `~/venv-3.12/bin/python` 或 `~/Desktop/venv/bin/python` 代替下文的 `python`。RTX 5090 服务器可选用下面一对 [PyTorch 官方 CUDA 12.8 构建](https://pytorch.org/get-started/previous-versions/)，已有匹配环境时跳过安装。

```bash
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

## 小规模验证

下面是 Bash 示例。先改 `iq` 指向服务器上的归档根目录。

```bash
iq=/path/to/DroneRFa_detection_iq
runs=outputs/detection/resnet18
python scripts/train_detection.py --method m4 --device cuda:0 --amp bf16 \
  --iq-root "$iq" --pairs-per-batch 17 --iq-batch-size 2 --num-workers 4 \
  --smoke-test --output-dir "$runs/smoke_m4_p17"
```

`--smoke-test` 固定两轮，每轮分别取一个含背景和一个无背景的批次。验证只选 RF0 正例对、RF1 正例对和双路背景各一对。检查训练损失、梯度及验证分数是否有限，核对保存的权重能否重载。六窗验证只能检查程序，正式评估会拒绝这些权重。

- 单张卡推荐先试 17 对，再将 `--pairs-per-batch` 改成 9，换新目录对比第二轮的吞吐和峰值显存。17 对是候选配置，尚未在 RTX 5090 上实测。四组正式训练使用同一配置。
- `--iq-batch-size` 只控制每次读入和计算 STFT 的物理窗数。单窗 FP32 IQ 约 80 MB。若 FFT 阶段显存不足可先降为 1。若网络前向或反向显存不足，减少配对数。
- CUDA 默认 4 个读进程、每进程预取 1 批，开启锁页内存和异步传输。容器共享内存不足时可用 `--num-workers 0`。CPU/MPS 默认 0 个读进程、FP32，建议本地先用 `--pairs-per-batch 3`。
- CUDA 默认 `--amp bf16`，仅网络前向启用混合精度。可用 `--amp off` 验证 FP32。IQ、归一化、损失、验证和正式评分使用 FP32，复数 STFT 使用 complex64。

本地已有 `tests/` 时，可用以下命令复查配对、在线增强、损失、断点恢复、权重加载及 SNR 评估。该目录按项目配置由 Git 忽略，全新克隆可直接运行上方的 `--smoke-test`。

```bash
python -m pytest -q tests/test_detection*.py tests/test_snr*.py tests/test_iq_augmentation.py \
  tests/test_stft_modulation.py tests/test_float32_loading.py tests/test_export_detection_iq.py -rs
```

## 正式训练与恢复

确定批量后再启动正式训练。以下示例按同一训练种子和早停规则逐个运行四组，各组独立决定停止轮次。

```bash
for method in m1 m2 m3 m4; do
  python scripts/train_detection.py --method "$method" --iq-root "$iq" \
    --device cuda:0 --amp bf16 --pairs-per-batch 17 --iq-batch-size 2 --num-workers 4 \
    --early-stopping --epochs 60 --min-epochs 20 --patience 10 --min-delta 1e-4 \
    --lr 0.001 --min-lr 1e-6 --weight-decay 0.0001 --temperature 0.1 --contrast-weight 0.1 \
    --seed 42 --output-dir "$runs/${method}_es_seed42" || break
done
```

新训练拒绝覆盖已有目录。每个完整轮次后原子写入 `last.pt`，包含模型、投影头（如有）、最佳权重、优化器、余弦调度器、随机状态、历史记录及早停状态。中断后在同一目录重复该组原命令并追加 `--resume`。训练参数（含早停规则和最大轮数）、设备和划分必须一致，未完成的轮次从头重跑。若检查点已触发早停或达到上限，恢复时直接用最佳权重重新校准并导出，不再训练。旧检查点沿用固定轮次和最低学习率 0。

### 早停与最佳权重

- 不传 `--early-stopping` 时默认固定训练 30 轮，余弦退火下限为 0。开启后默认最多 60 轮，下限为 1e-6。`--epochs` 和 `--min-lr` 可覆盖这两个值。调度周期始终按最大轮数计算，提前停止时学习率可能尚未降至下限。`--smoke-test` 与早停互斥。
- 第 1 轮以未增强验证集的 FP32 平均 BCE 建立参照值，计数为 0。之后仅当 `val_bce < reference_bce - min_delta` 时更新参照值并清零计数，否则计数加 1。训练总损失、SupCon 和 AUC 不参与判断。
- 默认从第 20 轮结束时开始检查是否已连续至少 10 轮无明显改善，前 19 轮的计数也保留。若同一轮达到上限和早停条件，记录为 `max_epochs`。
- 每次验证 BCE 创新低都保留权重，持平取早。假设第 22 轮参照值为 0.09800，第 25 轮降至 0.09795，降幅小于默认的 0.0001，计数继续累积。若之后到第 32 轮都没有更低的值，第 32 轮停止并恢复第 25 轮权重。多次小幅改善累计超过 0.0001 也会清零计数。

### 训练目标

| 方法 | 每窗输入 | 训练目标 |
|---|---|---|
| m1 | 原始 | BCE |
| m2 | 原始、加噪 | 全部视图的平均 BCE |
| m3 | 同 m2 | BCE + λ × SupCon |
| m4 | 同 m2 | BCE + λ × 区分负例来源的 SupCon |

默认 AdamW，学习率 0.001，权重衰减 0.0001，每轮执行一次余弦退火。λ 为 0.1，温度为 0.1。每轮用未增强验证集的平均 BCE 选模型，持平取早。完成后重载最佳权重，逐窗复算原始验证分数，按两种负例来源分别限制虚警率至 5%。取对侧第 42 高和背景第 5 高分数中的较大值，严格使用 `score > threshold`。

## 数据流与对比关系

1. 以源 MAT 和原时间片编号配对 RF0、RF1。按正路 RF0、正路 RF1、双路背景分组，在组内打乱 MAT 和文件内时间片，连续轮流分入各批次。每轮 5,202 个训练窗恰好使用一次，同一批的配对来自不同 MAT。通道、机型、距离、负例来源均不输入网络。
2. 每个窗在物理通道上独立加复白噪声。录波与新增噪声的全窗功率比 R 取 0、5、10 dB，按物理键和种子确定起始档位，每轮换档并重新采噪。不同方法在同一设备、种子、轮次和物理窗下使用相同噪声。R 不能作为带内图传 SNR。首轮关闭平移、镜像和频移。
3. 每个视图使用 Hann 窗，FFT 和窗长均为 2048，步长 1024。dB 域池化至 512×512，逐窗 Z-score，截断至 [−5, 5] 后除以 5。在线提取，不缓存增强图。
4. 谱图按原窗、加噪窗交错排列。凑齐整个逻辑批次后只前向一次，统一更新 BatchNorm。单通道 ResNet-18 输出 512 维，线性分类头给出一个 logit。对比训练另用 512→512→ReLU→128 投影头，逐行 L2 归一化。推理丢弃该分支。

| 每批配对数 | 物理窗 | m2–m4 视图 | 每轮更新次数 |
|---:|---:|---:|---:|
| 17 | 34 | 68 | 153 |
| 9 | 18 | 36 | 289 |
| 3 | 6 | 12 | 867 |

m3 采用 [SupCon 式 (2)](https://proceedings.neurips.cc/paper_files/paper/2020/file/d89a66c7c80a29b1bdbab0f2a1a94af8-Paper.pdf) 的批内正对平均。除自身外，同检测标签为正对，异标签为负对。每个锚点先对各正对的负对数概率取平均，再对锚点平均。这里与 BCE 联合训练。

m4 只屏蔽对侧与背景之间的关系，从正对集合和概率分母中对称移除。对侧和背景仍与图传构成负对，所有窗参与 BCE。不同方法的对比分母不同，不能单看对比损失大小判断优劣。m3 对 m2 检验对比损失，m4 对 m3 检验来源掩码。m1 对 m2 还涉及批内视图数量和 BatchNorm 统计量的变化。

## 输出与评估

- `config.json` 记录运行参数、采样设置、数据划分指纹、软件环境和显卡。
- `history.csv`、`training_curves.png` 记录每轮的训练损失、原窗验证 BCE 和 ROC-AUC。启用早停时 CSV 增加 `reference_bce` 和 `bad_epochs`，曲线标记最佳轮次和实际停止轮次。吞吐量按物理窗计，`iq_wait_s` 是主进程等待读取的时间，`feature_s` 包括传输、预处理和组批。CUDA 另记峰值分配和保留显存（字节）。
- `best.pt` 仅含推理权重和校准元数据，`validation_scores.csv` 保留原始验证窗分数，`summary.json` 记录最佳轮次及 BCE、冻结阈值、各来源误报计数、早停开关、最大和实际训练轮数、停止原因（`early_stopping` 或 `max_epochs`）及总更新次数。

训练和方法选择完成后再运行以下命令。评估会核对划分、采样及预处理配置，复算验证负例工作点，始终使用检查点中的冻结阈值。建议与训练使用相同设备。

```bash
manifest=outputs/snr/test_final/snr_manifest.csv
python scripts/evaluate_detection_snr.py evaluate --experiment original --iq-root "$iq" \
  --checkpoint "$runs/m3_es_seed42/best.pt" --device cuda:0 \
  --manifest "$manifest" --output-dir outputs/snr/m3_original
python scripts/evaluate_detection_snr.py evaluate --experiment snr --iq-root "$iq" \
  --checkpoint "$runs/m3_es_seed42/best.pt" --device cuda:0 --workers 4 \
  --manifest "$manifest" --output-dir outputs/snr/m3_snr
```

若需要全窗 R 曲线，直接用 `ratio` 代替 `original` 即包含原始对照。两种实验都可选传入正式清单，以输出七个自然 SNR 分箱和低于 0 dB 的汇总。当前审核的 820 个正例中，179 个原生弱窗有 177 个来自 RF1。受控 `snr` 曲线只覆盖其中起始 SNR 足够的 641 个正例，每档三次噪声重复。其他模型可用 `--reuse-pairs-from outputs/snr/m3_snr` 复用首次配对，统一评估种子。分别报告两类虚警，背景只有三个测试 MAT，应同时核对逐文件误报数。
