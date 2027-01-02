# 无人机图传检测的信噪比评估方案

调研日期为 2026-12-29。适用范围是 [DroneRFa 单通道图传检测 V2](../readme.md#图传检测-iq-固定划分-v2)，每个 100 ms IQ 窗作一次有无图传的判决。下文区分已实现的评估工具和后续研究设计。尚无监督模型性能结果。

**建议先做全量原始录波与额外白噪声实验，同时在训练集验证图传功率估计。** 只有能够区分图传、原有噪声和干扰的样本，才进入带有图传 SNR 刻度的实验。各模型在验证集定一次阈值。全量测试逐档给出准确率、检出率和两类虚警率。

## 使用评估工具

在仓库根目录使用 [evaluate_detection_snr.py](../scripts/evaluate_detection_snr.py)。示例中的 `python` 指项目虚拟环境的解释器。除 `validate` 和 `compare` 外，默认读取 `~/Desktop/DroneRFa_detection_iq/{positive,negative}` 及 `outputs/splits/detection_iq_seed42/`，可用 `--iq-root` 和 `--split-dir` 修改。每次写到新目录，已有结果不会被覆盖。

默认单进程。建议本机在 `pilot`、`prepare`、`finalize`、`evaluate` 中使用 `--workers 4`。各进程独立读取 IQ，主进程按原始顺序汇总。进程数越多，内存和并发读盘压力越大，小归档可直接用默认值。`validate` 和 `compare` 不接受此参数。自定义模型只在主进程加载一次，按验证负例、测试正例及配对负例的顺序逐窗完成 SNR 评分，公共的负例匹配仍可并行。

### 第一步，合成验证与训练集试验

```bash
python scripts/evaluate_detection_snr.py validate --output-dir outputs/snr/validation
python scripts/evaluate_detection_snr.py pilot --workers 4 --output-dir outputs/snr/pilot_manual_v1
```

- `validate` 在 100 MS/s 下生成独立的随机带限突发与复白噪声。已知频带和时间只用于定标及对照。自动算法仅接收合成后的数据。0、5、10、20 dB 各 20 条，逐档要求成功率 ≥90%、绝对误差中位数 ≤1 dB、P90 ≤2 dB。未估出按无穷大参与最近秩分位数计算。对新增功率用实际差值 $y-x$ 回测，误差上限为 0.1 dB。零新增时检查样本未变。验收失败时保留报告并返回非零退出码。
- `validation.json` 汇总验收与压力场景，`estimates.csv` 对照自动选区和已知选区，`injections.csv` 单列新增功率误差和合成分量实际 SNR。默认种子 42 的标准突发 80/80 成功，四档绝对误差 P90 依次约 0.143、0.083、0.067、0.053 dB。纯噪声、持续发射、本底漂移各 5 条均未选中，同频重叠干扰 5 条中有 1 条被选为候选。这些是合成验证，无法推断实测误差。
- `pilot` 沿用种子 42，按机型、距离和 RF 通道分层，先抽 MAT、再抽一窗。V5 与 V4 的 40 个物理样本相同，另行打乱顺序并分配 M 开头的新盲号。保留 V4 审核包及复算结果作对照。
- `pilot` 和 `prepare` 生成 `manual_v1` 纯人工审核包，不运行自动估计，不生成 `auto_estimates.csv`。包编号绑定划分、盲号映射、采样与审核参数、各窗预览文件。仅向审核员提供完整的 `public/` 目录。保留包根目录的 `summary.json`、`private/sample_mapping.csv` 和原始 `public/` 供复算。

### 第二步，纯人工盲审与功率复算

直接用浏览器离线打开 `outputs/snr/pilot_manual_v1/public/review.html`，保留相邻的 `samples/`。每窗按需载入，从空白选区和频带模式开始。独立重标期间不要查看旧审核结果。

1. 先看完整 100 ms 时频图，判断图传归属和本底是否变化。按 F 纵向拖选频带，或输入基带频率上下界（MHz）。
2. 按 A 横向拖选代表性活动段，尽量在前、中、后各取一段。按 B 在相应活动附近选可靠空闲参照。避开突发干扰、活动边缘和无法判断归属的区域。段数可增减。**禁止按预览 SNR 高低挑选区间。** 未覆盖异常区域可能使本底不稳的窗通过检查。
3. 用滚轮对准局部缩放，或点击放大、缩小。滑块和箭头平移，点击「全窗」恢复。可输入起止毫秒数，或用 − / ＋ 移动一个帧步长。各段独立，不能重叠。× 删除一段，撤销或 Ctrl / Cmd + Z 回退本窗操作，重置清空本窗选区、结论和备注。
4. 在右栏顶部的「审核结论」中，按 1 确认选区。图传无法分离或缺少可靠空闲参照时按 2 标记不可估。目标归属存疑时请在备注写「归属争议」并说明原因。按 0 或修改选区回到待审核。左右键翻页，回车跳至下一未审窗。
5. 及时导出 `review.csv`，可在同一包续审。将本轮导出另存为 `manual_review.csv`，避免混入 V4 对照文件。

预览保留原始时间帧（100 MS/s 时每 10.24 μs 一帧，共 9,764 帧），每四个频点线性求和，以 0.5 dB 步长编码为 8 位。浏览器还原线性功率，按原始频点覆盖比例折算边缘，只累计完整帧。页面显示各段及总体功率、时长、帧数和前中后覆盖情况。空闲累计至少 0.2 ms，可只选单段、同侧或同一间隙内的参照。位置、覆盖和最近空闲间隔提示不限制确认。预览不参与入选判定。

```bash
python scripts/evaluate_detection_snr.py finalize --package outputs/snr/pilot_manual_v1 \
  --review-csv ~/Downloads/manual_review.csv --workers 4 --output-dir outputs/snr/pilot_manual_final
```

结果表示**人工选取的代表性活动片段带内 SNR**。检测和受控注噪始终覆盖完整 100 ms 录波。

复算使用原始单通道 IQ，时频选区按 Hz 和秒表示，左闭右开。2048 点周期 Hann 窗、1024 点步长、双边谱、不补零。仅累计中心频率位于带内且完整落在时间段内的帧，以 $|\mathrm{FFT}|^2/(2048\sum w^2)$ 定标，按频率求和、按帧数平均。每个选区至少包含一帧，活动总计至少 20 帧。

所有选中空闲帧都计入本底功率，包括短于 0.2 ms 的空闲段。复算时将所有空闲帧按时间拼接，分别计算前后两半的平均功率，并计算每个持续 ≥0.2 ms 的空闲段的平均功率。这些均值之间的最大差即本底波动。超过 1 dB 时保留估计值，标记本底不稳并排除出正式 SNR 曲线。可根据盲号复核选区，再导出并复算。原始 IQ 必须满足活动功率大于空闲功率且空闲功率为正，否则需修正选区或标为不可估。

审核页保留七列 `package_id,blind_id,decision,band_hz,on_s,off_s,notes`。结论为 `confirmed`、`unavailable` 或 `pending`。新旧包隔离浏览器暂存和 CSV。导入或恢复时，格式合法但不满足帧数、频点或空闲时长要求的已确认选区转为待审核，保留选区和备注。全部处理完才能复算。`finalize` 先核对包及所有已确认选区，再读 IQ。旧包仍用原映射和 `auto_estimates.csv` 校验，旧 `snr` 视作已确认，旧 `sinr` 须在原包的 V4 页面重审。

- `snr_manifest.csv` 用 `snr_db` 保存已确认选区的估计值，记录活动段数 `on_count`、空闲段数 `off_count`、累计空闲时长 `idle_total_ms` 和本底波动 `background_spread_db`。质量标记 `quality_flags` 为 JSON 数组，包含单段 `single_idle`、同侧 `one_sided_idle`、同一间隙 `same_gap_idle` 或本底不稳 `unstable_background`。只有人工确认选区、原始估计 ≥0 dB 且本底波动 ≤1 dB 时，`eligible` 为 1。
- `coverage.csv` 分组统计已确认、不可估、本底稳定、本底不稳和本底稳定但低于 0 dB 的数量。`coverage` 为确认选区的比例，`eligible` 和 `eligible_fraction` 分别为满足入选条件的数量和占该组全部审核窗的比例。`summary.json` 汇总全包统计和各质量标记次数。`snr_distribution.png` 包含全部已确认选区的 SNR 估计值。

### 训练试验配对复盘

完成独立重标和原始 IQ 复算后运行。基准目录为本轮保留的 V4 结果。

```bash
python scripts/evaluate_detection_snr.py compare --baseline outputs/snr/pilot_final_v4_b8b4b297 \
  --manual outputs/snr/pilot_manual_final --output-dir outputs/snr/pilot_comparison
```

- `paired.csv` 按源 MAT、原窗编号和物理通道连接，列出两轮盲号、选段数量与时长、审核结论、备注、本底和入选变化。`delta_db` 为新值减 V4 值。任一轮不可估时，差值与本底变化留空。
- `summary.json` 提供总体、RF0 和 RF1 统计。绝对差的中位数、P90、最大值只计两轮均确认的窗。段数和时长按复算清单中保留的选区汇总。
- 逐窗分析绝对差 ≥1 dB、入选变化及归属争议，核对本底变化是否源于遗漏异常。差值阈值只用于复盘。以选区可信度、复算一致性和审核成本冻结规范，再开放 820 个测试正例的独立审核。

### 第三步，规则冻结后的独立评估

```bash
python scripts/evaluate_detection_snr.py prepare --split test --workers 4 --output-dir outputs/snr/test_review
# 逐窗复核新审核包，另存为 test_review.csv
python scripts/evaluate_detection_snr.py finalize --package outputs/snr/test_review \
  --review-csv ~/Downloads/test_review.csv --workers 4 --output-dir outputs/snr/test_final
python scripts/evaluate_detection_snr.py evaluate --experiment snr --workers 4 \
  --manifest outputs/snr/test_final/snr_manifest.csv --output-dir outputs/snr/test_snr

# 原始测试和全量额外噪声对照不需要人工 SNR 标注
python scripts/evaluate_detection_snr.py evaluate --experiment original --workers 4 --output-dir outputs/snr/raw
python scripts/evaluate_detection_snr.py evaluate --experiment ratio --workers 4 --output-dir outputs/snr/test_ratio
```

默认 `--predictor energy` 以整窗复数平均功率打分。接入模型时指定 `--predictor my_detector:predict_score`，其中 `my_detector` 是可导入的本地 Python 模块。模型权重在模块中加载一次并设置推理模式。评分函数接收 CPU 上形状为 `[B,2,N]` 的 float32 张量，当前逐窗调用，返回形状为 `[B]` 的浮点张量，所有分数必须有限，分数越高越可能含图传。函数自行转设备并计算特征，不改写输入。请返回连续分数，避免先做阈值判决。使用不同模型时保持 `--seed` 不变，分别指定新输出目录。

对于[训练的 ResNet-18](detection_contrastive_learning.md)，用 `--checkpoint <训练目录>/best.pt` 代替 `--predictor`，可加 `--device cuda:0`。评估前复核划分指纹、采样参数、预处理和冻结的双来源阈值。小规模验证权重不能参与正式评估。

同一模型需要全量原始结果和 $R$ 曲线时，执行 `ratio` 即包含原始对照。若只需原始结果，可单独执行 `original`。这两种实验可选传入正式 `--manifest`，在 `natural_bins.csv` 中按原始估计 SNR 的 −5、0、5、10、15、20 dB 边界分箱，左闭右开。仅纳入已确认且本底稳定的正例，含低于 0 dB 的窗。`summary.json` 的 `natural_snr.below_0db` 单独汇总弱信号，负例仍按来源统计虚警。

| 实验 | 参与样本与输出 |
| --- | --- |
| `original` | 全量原始测试集一次，报告全体及两种负例来源的指标。 |
| `ratio` | 原始对照和 −20 至 20 dB 每 5 dB 的全窗功率比 $R$，生成 `ratio_curves.png`。 |
| `snr` | 正式测试清单中 `eligible=1` 的固定正例集。原始对照及 −15、−10、−5、0 dB 共用配对，生成 `approximate_pairs.csv` 和 `snr_curves.png`。 |

各模型从原始验证集定一次阈值，判决采用严格大于。各加噪条件重复三次。以固定种子、物理身份和重复号生成噪声，同一窗跨档复用。固定测试集上的正负样本按同 RF 和同相对频带做**近似配对**。每种负来源分别选其他 MAT，在正例的空闲段掩码下计算负例带内背景功率。差值 ≤1 dB 才允许匹配，先最大化一对一配对数，再最小化功率差总和。每对使用相同标准噪声和缩放，两种负例来源各自汇报。归档缺少逐文件中心频率和增益，不能宣称接收配置完全一致。

`scores.csv` 保存验证负例、测试分数、种子和功率误差。`trials.csv` 保存每次重复的计数和指标。`metrics.csv` 按重复取均值，分母为原窗数。SNR 下 `positive` 行表示所有入选正例，仅能计算检出和漏检。无匹配、单类或未定义的指标留空。`recall_by_group.csv` 和 `background_files.csv` 分别提供分层召回与逐背景文件的误报。每个负例来源达到 90% 检出且虚警 ≤5% 的最低连续达标档位写入 `summary.json`。原始和 $R$ 对照不据此推断图传 SNR。

### 换模型时复用 SNR 配对

默认每次重新匹配。已用内置检测器生成 `outputs/snr/test_snr` 后，可显式指定该目录。把示例中的模块和函数替换为实际检测器。

```bash
python scripts/evaluate_detection_snr.py evaluate --experiment snr \
  --predictor my_detector:predict_score --manifest outputs/snr/test_final/snr_manifest.csv \
  --reuse-pairs-from outputs/snr/test_snr --output-dir outputs/snr/model_snr
```

- 仅 `snr` 支持复用，仍需同一份正式清单。程序检查划分、清单、全部测试负例 H5 文件的 SHA-256，以及匹配版本、参数、配对表哈希和配对数量。逐行检查物理键、来源、同 RF、不同 MAT、1 dB 上限和一对一约束。核验会读取负例文件，省去重新计算频谱和求解分配的时间。
- 旧目录缺少元数据或任何校验失败时会报错退出。去掉 `--reuse-pairs-from` 可重新匹配。只复用可信的本地评估目录，哈希用于发现输入变化，无法验证同时改写的配对表和摘要。
- 新模型独立在验证集定阈值、重新打分并写出整套结果，含自己的 `approximate_pairs.csv` 和 `summary.json`。`pairs_reused` 记录是否复用。比较模型时保持同一噪声种子。内置检测器按正例分组，每次重复只生成一份标准噪声，各配对窗分别用实际差值回测功率。带内功率只计算活动段涉及的原始 FFT 块，覆盖整窗的注噪方式不变。

## 1. 文献里怎样评估

### 1.1 通信期刊中的检测、识别与定位

频谱感知最接近当前问题。令 $H_1$ 表示有目标，$H_0$ 表示无目标。检测论文通常在给定虚警约束下比较检出概率 $P_D$ 或漏检概率 $P_M=1-P_D$ 随 SNR 的变化。分类论文常画多类准确率曲线，定位论文还要求预测信号的位置。三者的分母和判对条件不同。

| 论文与原文位置 | 实验做法 | 对本项目的启发 |
| --- | --- | --- |
| Cheng 等，[Sensing OFDM Signal: A Deep Learning Approach](https://doi.org/10.1109/TCOMM.2019.2940013)，IEEE Transactions on Communications，2019，[§II、§VI，图 6–11](https://www.researchgate.net/publication/335722353_Sensing_OFDM_Signal_A_Deep_Learning_Approach) | 多径 OFDM 加噪与仅噪声二选一。训练、测试各 2 万例，−20 至 −8 dB，设 $P_{FA}=0.05$ 比较漏检率。另在固定 SNR 下比较虚警和漏检，测试噪声不确定性、定时偏差和频偏。 | 图 6 区分逐档专用模型和混合 SNR 训练的单模型。实际接收时未知 SNR，主实验使用后者的推理方式。 |
| Mehrabian 等，[CNN-Based Detector for Spectrum Sensing With General Noise Models](https://doi.org/10.1109/TWC.2022.3203732)，IEEE Transactions on Wireless Communications，2023，§IV-B、§V，图 9、11–12 | 用 $H_0$ 样本调输出偏置以满足虚警要求。默认目标虚警 10%，图 9 改为 2%。图 12 只在 −25、−20、−15、−10、−5 dB 训练，测试含未见档位。部分重尾噪声用广义 SNR。 | 记录阈值如何获得，区分训练覆盖和未见条件。不同噪声模型的 dB 定义需单独说明。 |
| Gao 等，[Deep Learning for Spectrum Sensing](https://doi.org/10.1109/LWC.2019.2939314)，IEEE Wireless Communications Letters，2019，[§III，表 II–III、图 2–4](https://arxiv.org/pdf/1909.02730#page=2) | 8 种调制信号对复高斯噪声。从 −20 到 20 dB，每 1 dB 一档。训练、验证、测试分别为 48,000、16,000、16,000 例。比较达到 90% 检出所需的 SNR 及观测长度的影响。 | 模型之间固定有效观测时长。除整条曲线，给出满足虚警要求时达到目标检出率的最低实测档。 |
| Sathyanarayanan 等，[RML22](https://doi.org/10.1109/TWC.2023.3254490)，IEEE Transactions on Wireless Communications，2023，[§IV-C 式 (18)、§V 图 9–10](https://noiselab.ucsd.edu/papers/Sathyanarayanan2023.pdf#page=9) | 10 类调制识别，−20 至 20 dB，每 2 dB 一档，每类每档生成 2,000 帧。作者指出 RML16 将功率缩放系数用作噪声标准差，令标称 ±20 dB 变成实际 ±40 dB。 | 对复 IQ 的新增噪声做功率回测。分类准确率能借鉴作图方式，不能替代虚警统计。 |
| Xing 等，[Joint Signal Detection and Automatic Modulation Classification via Deep Learning](https://doi.org/10.1109/TWC.2024.3450972)，IEEE Transactions on Wireless Communications，2024，[§VI，图 7、10、12](https://arxiv.org/pdf/2405.00736#page=8) | 分开评估定位、调制分类和联合任务。图 7 比较 12 至 30 dB 下的理想 AWGN 与随机信道等条件，用 mAP 等指标评价定位。 | 当前 V2 标签到窗级为止，无逐目标框真值。应按窗统计混淆矩阵，实测与受控条件分开报告。 |

**固定阈值与固定虚警率要分开解释。** [Diskin 等，CFARnet，Signal Processing，2024，§5、图 1–3](https://arxiv.org/pdf/2208.02474#page=11) 比较了各环境的 ROC、同一阈值下虚警率的变化，以及所有环境虚警均不超过 1% 时的检出率。即使各档 ROC 都好，固定阈值下的虚警也可能漂移。若用每档测试 ROC 读取 $P_D$ 在指定 $P_{FA}$ 下的值，只能作为该档判别能力的对照，不能当成现场共用阈值的成绩。

### 1.2 无人机射频论文给出的约束

| 论文与原文位置 | 可复用的经验和适用边界 |
| --- | --- |
| Ezuma 等，[Detection and Classification of UAVs Using RF Fingerprints in the Presence of Wi-Fi and Bluetooth Interference](https://doi.org/10.1109/OJCOMS.2019.2955889)，IEEE Open Journal of the Communications Society，2020，[§VII-A，图 13](https://people.computing.clemson.edu/~jmarty/projects/lowLatencyNetworking/papers/FutureMilitaryBattlefields/DetectionAndClassificationofDroneswithRFFingerprints.pdf#page=12) | 2 dB 时，阈值从 $0.1\sigma$ 提至 $1.1\sigma$，文中检出表现由超过 99% 变为 96.6%，虚警由 100% 降至 14.8%。该级检测任意射频活动，后续才排除干扰。图传检测更需单列含其他信号的负例。 |
| 俞宁宁等，[DroneRFa 原论文](https://doi.org/10.11999/JEIT230570)，《电子与信息学报》，2024，[表 3、采集流程、§4.3](https://www.sciengine.com/cfs/files/pdfs/view/1009-5896/39B200E0DB2042BCB1A7DCEA59D18468.pdf#page=4) | 默认 RF0、RF1 的中心频率分别为 2440、5800 MHz。距离编码是采集条件。记录中可能同时有跳频和图传。对侧通道不能直接作为本路的同频底噪。 |
| Shi 等，[RFUAV，2025，arXiv v2，§4.4、§5.1、附录 D 图 11 和式 (3)–(5)](https://arxiv.org/html/2503.09033v2) | 用双滑窗定位信号，Welch 功率谱辅助定位频率，用活动段和空闲段估计原始 SNR。五款 DJI 的实验用原始和 20 dB 样本训练，−20 至 20 dB 每 2 dB 验证。可借鉴本底估计，结果是机型分类。 |
| La 等，[Drones，2026，§3.1–3.2.1、表 1](https://www.mdpi.com/2504-446X/10/9/672) | 在 RFUAV 上仅保留参考 SNR 不低于目标的样本。0 dB 有 1,460 窗，20 dB 只剩 1,120 窗。作者提醒高档准确率变化可能来自样本构成。主曲线应锁定同一批窗，并披露覆盖率。 |
| Luan 等，[Drones，2026，§5.1.3、§5.6](https://www.mdpi.com/2504-446X/10/9/709) | 受控 AWGN 和 DroneRFa 真实距离衰减分开评估。DroneRFa 按采集会话分组后，六种配置的平衡准确率均低于会话内切片划分。支持保留 V2 源文件隔离。 |
| Song，[IEEE Access，2026，论文摘要](https://ieeexplore.ieee.org/abstract/document/11770211)及[作者复现说明](https://github.com/song-lalala/drone-rf-id) | DroneRF 的 227 段来自 10 次连续采集。作者检查分组和时间隔离，在原始信号域注噪，测量模型输入的变化。对实测 Wi-Fi、蓝牙干扰未发现明确的抗噪迁移收益。该库与 DroneRFa 不同。 |

## 2. V2 能回答的问题

通过 [DetectionIQDataset](../src/data/detection_iq_dataset.py) 和 [load_detection_iq_splits](../src/data/detection_iq_splits.py) 核查本机 `outputs/splits/detection_iq_seed42/`。三集的 MAT 无交叉，627 对原清洗盲审样本已排除。每条图传正样本与同文件、同时间片、另一物理通道的负候选配对。DeepCluster 清洗曾使用全库，结论限于冻结清洗库内已知机型的新文件。

| 集合 | 无人机 / 背景 MAT | 图传 | 对侧候选 | T0000 背景 | 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 195 / 10 | 2,459 | 2,459 | 284 | 5,202 |
| val | 65 / 3 | 820 | 820 | 88 | 1,728 |
| test | 65 / 3 | 820 | 820 | 88 | 1,728 |

- 主表覆盖全部 14 个机型。测试正例按 RF0 / RF1 分为 446 / 374，按 D00 / D01 / D10 / unknown 分为 293 / 197 / 132 / 198。用[待办中的五个机型](TODO.md)比较距离时，三个已知距离档分别有 213 / 197 / 132 个正例。另报各机型结果，避免机型占比改变造成误读。
- 908 条负例中，对侧候选占 90.3%。测试背景来自 3 个 MAT，分别为 30、30、28 条，共 44 个双通道时间片。原始测试中一次背景误报就占 1.14%。即使 0/88，假设独立时单侧 95% 二项上界也有 $1-0.05^{1/88}=3.35\%$。同源相关使这个独立假设过于乐观，不能据此宣称背景虚警低于 1%。
- IQ 归档没有逐窗图传功率和噪声功率真值。[诊断标注](signal_diagnostic.md)中的 P1 允许跳频共存，P2 允许 Wi-Fi 共存。清洗保留、近距、对侧或 T0000 都不足以证明获得了无噪图传或纯白噪声。

## 3. 先冻结判决和统计规则

以下为项目建议值。5% 是便于首轮比较的验证集工作点，实际容许的虚警预算由应用决定。

1. **一个窗一个分数。** 模型只看单通道 IQ 或由其计算的表征。若内部切短窗，先固定聚合规则再输出 100 ms 分数 $q$。短窗继承 MAT 归属，不能直接把每个短窗都当成独立的有图传真值。所有可学习的预处理只拟合 train。
2. **每个模型只校准一次。** 用原始 val 选定检查点，再对两类负例各自按分数从高到低排序。规定 $q>\tau$ 判有图传。取对侧第 42 高、背景第 5 高两者的较大值作为 $\tau$。含并列时也至多误报 41/820 和 4/88。记录实际验证虚警、阈值和比较符号，冻结后用于全部测试条件，不按测试 SNR 换模型或调阈值。
3. **报告实际代价。** 每档保留 TP、FN、两类 FP、TN 和分母。给出准确率、检出率、两类虚警率，补充平衡准确率、Precision、F1、ROC-AUC。原始与低、中、高三个代表档可附 ROC 或 PR 曲线。验证集的 5% 约束不保证在测试集继续成立。

$$
\mathrm{Acc}=\frac{TP+TN}{N_++N_-},\qquad
P_D=\frac{TP}{N_+},\qquad
P_{FA,k}=\frac{FP_k}{N_{-,k}},\qquad
\mathrm{BAcc}=\tfrac12\left(P_D+1-\frac{\sum_k FP_k}{N_-}\right).
$$

其中 $k$ 为对侧或背景。全量测试中 $N_+=820$，$N_-=908$。按正样本机型、距离和 RF 通道分层时报告 $P_D$ 和分母。没有与之对应的负样本总体时，该分层无法计算二分类准确率。

## 4. 三组互补的实验

| 实验 | 横轴 | 主要读数 | 数据条件 |
| --- | --- | --- | --- |
| A 全量录波 | 原始单列，另按录波与新增噪声功率比 $R$ 扫描 | Acc、$P_D$、两类 $P_{FA}$ | 当前 V2 可以构造 |
| B 实测图传 | 估计的活动段带内 SNR | 同一批图传窗的 $P_D$、覆盖率，匹配负例后可报配对 Acc | 须先验证活动段、频带和本底估计 |
| C 已知分量 | 已知图传与噪声分量的带内 SNR | 每档 Acc、$P_D$、$P_{FA}$ 和达到目标所需的 SNR | 须有独立的图传参考波形与可控噪声 |

### A. 全量测试原始性能与额外 AWGN 鲁棒性

先在原始 test 的 1,728 窗上测一次，保留为独立基线。再对同一批正负样本用相同规则逐档添加复高斯白噪声。建议 $R$ 从 −20 到 20 dB 每 5 dB 一档，每档 3 次独立噪声重复。训练默认 AWGN 范围为 10 至 20 dB，低于 10 dB 的测试可观察范围外表现。原始录波自身含噪，图中单列「原始」。

对原始单窗 $x=I+jQ$，用全窗、全采样带宽计算线性功率。若 $u,v$ 为独立标准正态序列，新增噪声为

$$
P_x=\mathrm{mean}(I^2+Q^2),\qquad
P_{add}=P_x10^{-R/10},\qquad
y=x+\sqrt{P_{add}/2}\,(u+jv).
$$

这里的 2 是标准复噪声的期望功率，与[训练增强的 AWGN 定标](../src/preprocess/iq_augmentation.py)一致。评估代码用本次生成的 $\mathrm{mean}(u^2+v^2)$ 代替 2，消除有限窗长引入的功率偏差。评估用固定条件，关闭随机平移、镜像、频移及概率开关。先给原始 IQ 加噪，再走模型原有预处理。[STFT](../src/preprocess/stft.py) 在 dB 域池化并逐窗归一化，向归一化谱图加像素噪声无法复现这一过程。

**为什么横轴要写 $R$？** 假设同一观测范围内只有互不相关的图传和噪声，原始线性信噪比为 $g=P_s/P_n$。加噪后的理论信噪比为

$$
\mathrm{SNR}_{out}=10\log_{10}\frac{g}{1+(g+1)10^{-R/10}}.
$$

例如同取 $R=0$ dB，原始 SNR 为 0 dB 和 10 dB 时，结果分别是 −4.77 dB 和 −0.79 dB。背景同样可以设置 $R$，却没有图传目标。各窗按自身功率定标还会保留窗间平均功率的相对差异，建议加一个仅用全窗能量判决的基线，检查模型能否只靠功率区分类别。

**已做的功率核验。** 从 train 取 `T0000_D00_S0000`、`T0010_D00_S0011`、`T0010_D00_S1001` 的第 0 个时间片，各取 RF0、RF1，按上述顺序分别用 CPU 种子 2026 至 2031。令现有增强器只执行 AWGN，每窗在 10、0、−10 dB 复用该窗种子。18 次 $10\log_{10}(P_x/P_{y-x})$ 回测中，最大绝对误差约 0.00245 dB。该检查只验证新增功率。

### B. 在可校准的实录正例上评估带内 SNR

1. **先在 train 验证估计方法。** 用相同的训练样本进行独立人工盲审，比较弱信号、持续发射、跳频及 Wi-Fi 共存案例。自动估计仅在 `validate` 中作合成回归。人工选区只用于定标，不向检测器提供位置。
2. **统一功率口径。** 在同一物理通道、同一增益和同一带通滤波器下，以线性域平均平方模得到活动功率 $P_{on}$ 和邻近空闲功率 $P_{off}$。记录有效噪声带宽、占空比和时间掩码。先分别在线性域汇总，再转 dB。活动段带内值与整窗全带宽值不能混用。
3. **筛查可估性。** 人工确认空闲段可信且 $P_{on}>P_{off}>0$ 时计算下式。本底波动超限的估计值留作复核，正式曲线只采用本底稳定的样本。1 dB 检查只能衡量所选参照的功率波动，无法识别干扰来源或证明本底只含噪声。若带内干扰无法避开或分离、无空闲段或功率差不可靠，标为不可估，保留在 A。单列每个机型的失败原因和数量。

$$
\widehat P_s=P_{on}-P_{off},\qquad
\widehat\gamma_0=10\log_{10}\frac{\widehat P_s}{P_{off}},\qquad
P_{add,B}=\widehat P_s\,10^{-\gamma_t/10}-P_{off}.
$$

4. **分别画原始分箱和逐档加噪的检出率曲线。** 原始窗按 $\widehat\gamma_0$ 每 5 dB 分箱，给出各箱检出数和总数。这个结果会混入机型和距离差异。另做受控加噪，训练集先试目标 $\gamma_t$ 为 −15、−10、−5、0 dB，观察覆盖率后在测试前锁定档位。主曲线只用原始估计不低于最高目标档的同一组窗，原始对照也用这组窗。若 $P_{add,B}<0$，该目标不可达，不能把未加噪的窗标为目标值。补表允许逐档纳入可达样本，注明有效窗数、MAT 数和占 820 窗的比例。
5. **把带内功率换算到注入点。** 生成覆盖整窗的单位复白噪声 $z$，通过上述带通滤波器 $F_B$ 测得活动段功率 $P_B(z)=\mathrm{mean}_{on}|F_B z|^2$。向原始全带宽 IQ 加 $z\sqrt{P_{add,B}/P_B(z)}$。同一窗所有档位复用注噪前确定的时频范围。只在活动处加噪会泄露图传位置，直接把带内功率作为全带噪声功率则会低估带内扰动。
6. **验证和报告。** 先用已知分量、占空比和频带的合成窗检查整个估计过程，按信噪比给出估计偏差、绝对误差分位数和失败率。若误差接近档间距，扩大分箱或只报 A。实录复核的是新增带内功率，无法由此证明原始本底准确。B 只对正例定义图传 SNR，旁列同一阈值下 V2 原始负例的两类虚警，明确它们是固定对照。

**怎样在实录上给出每档准确率？** 当前工具采用前述同 RF 近似匹配。检测分数不参与配对。这里的负例来自另一个 MAT，区别于 V2 中同窗不同频段的原始配对。

固定配对后，每档给一对窗叠加相同的全带噪声序列和幅度，按该对正例的目标 SNR 标记实验条件。每种负例来源分别在成功匹配的子集上重算 $P_D$、$P_{FA}$ 和 $\mathrm{Acc}=(P_D+1-P_{FA})/2$。仅按通道匹配时，对侧最多有 $\min(446,374)+\min(374,446)=748$ 对，背景最多 88 对，校准筛查后还会更少。必须报告实际匹配数和覆盖率，不能把子集准确率当成全量结果。无法可靠匹配时只报告检出率和独立的负例对照。

### C. 后续受控实验设想（未实现）

在可取得独立的图传基带参考波形 $s$ 后开展。若仅有通用仿真 OFDM 波形，应把结果注明为仿真验证。不得把一条带原有底噪的 `keep` 录波直接当成 $s$。测试用的参考波形与噪声来源也要同训练、验证隔离。

固定接收端噪声 $n$，采用与 B 相同的活动段和带宽定义。每对样本共用同一噪声实现，仅改变目标幅度，模型仍接收完整 100 ms 窗。

$$
H_0:x_0=n,\qquad
H_1:x_1=a\,s+n,\qquad
a=\sqrt{\frac{P_B(n)}{P_B(s)}\,10^{\gamma_t/10}}.
$$

从 −20 到 20 dB 每 2 dB 一档，先测 AWGN。各档使用同一批配对样本，负例只需推理一次。$\gamma_t$ 描述该实验中有目标时的强度，负例本身没有图传 SNR。正负等量时每档 $\mathrm{Acc}=(P_D+1-P_{FA})/2$。阈值和噪声固定时虚警率是一条水平线。若换用含其他发射源的实测背景，另标为信号与背景功率比，按来源分别汇报。

**已做的公式核验。** 用已知活动区间的合成复信号，分别取 1,024 点 FFT 中的 64 和 256 个频点作为测量带宽。原始带内 SNR 设为 10 dB，直接用已知分量代入 B 的加噪公式，两个带宽共 8 个条件，实际总噪声下的 SNR 与目标最大相差约 0.008 dB。再用 C 的幅度公式核对了两个带宽共 42 个条件。此处活动区间和本底均已知，实录上的人工选区误差仍需单独评估。

## 5. 后续模型对照建议

- **模型对照。** 先比较能量基线、同一网络的 E0（无增强）和 E1（仅 AWGN）。E1 保留[当前训练配置](../readme.md#训练集在线-iq-增强)的整体概率 0.8 和条件概率 0.5，实际约 40% 的训练窗加噪。需要比较全部增强时再加入 E8。训练随机种子与注噪重复分开，至少保留每个训练种子的独立结果。
- **复现。** 按固定实验种子、源文件名、原窗编号、物理通道和重复号确定噪声。相同窗与重复号跨模型、跨强度复用标准噪声，只改变缩放，重复号之间独立。不要依赖批次顺序或归档行号。保留划分指纹、模型版本、阈值、样本身份、条件、目标值、功率回测值、分数和标签。每窗约 80 MB，逐窗读一次并遍历条件，无需另存加噪 IQ。A 每个模型共 $1,728\times(1+9\times3)=48,384$ 次窗级判决。
- **统计。** 每次噪声重复单独算指标，再取均值。不能把重复次数乘入独立样本数。A 比较模型时以 MAT 为单位做配对 bootstrap，例如 2,000 次，分别重采样无人机与背景文件，保留文件内双路、所有强度和重复，报告差值的 95% 区间。背景只有 3 个文件，含背景的区间只作描述，逐文件列出 FP/总数。B 的跨文件匹配结果需保留双方来源，不能把配对数当成独立采集次数。若已知多个 MAT 来自同一连续采集，应按更高层采集批次复核。
- **结果表。** A、B、C 分表，每行注明条件、档位、独立 MAT 数、正负窗数、Acc、$P_D$、分来源 FP/总数和 $P_{FA}$。无对应负例的字段留空。主图用上下两幅分别画检出率与实际虚警率，另画准确率。真实距离、额外噪声、估计 SNR 和已知 SNR 使用各自的横轴。
- **比较结论。** 在 C 上可汇报达到 $P_D\ge90\%$ 且满足预设测试虚警预算的最低实测 SNR，要求该档及所有更高档均达标。若最高档仍失败，报告未达到。若最低档已满足且随后均满足，报告不高于最低档。A 只能给相同口径的 $R$，B 若没有匹配的无目标对照，只报告给定阈值下的检出曲线。
