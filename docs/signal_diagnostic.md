# CH0 信号诊断盲审

## 开始标注

用浏览器打开 `outputs/D2_D3_diagnostics/benchmark_v2/public/review.html`。分发时只复制整个 `public/`，保留其中的 `images/`。来源、分组和哈希在 `private/`。历史回归案例另用 `regression/public/review.html`，两份导出的 CSV 请分开保存。

图中横轴是频率，从左到右递增，纵轴是时间，从下到上递增。色阶为 z-score −3 到 3。按数字键分类，用左右方向键翻页。分类后可填图传频率下界和上界，均为 0–511 的整数，含端点。只能确认类别时可同时留空。多个不连续频带可在备注补充。每次暂停前导出 CSV 备份，本地缓存仅用于临时恢复。

| 键 | 类别 | 标注依据 |
|---|---|---|
| 1 | P1 | 有图传，无明显 Wi-Fi。图传与疑似飞控跳频共存也选 P1 |
| 2 | P2 | 有图传，同时可辨认 Wi-Fi，有无跳频均选 P2 |
| 3 | N1 | 无图传，有其他信号，包括 Wi-Fi、跳频或离散突发 |
| 4 | N2 | 纯背景或噪声，仅作审核标记，评价时并入 N1 |
| 5 | U | 无法确认是否有图传，保留记录并排除在评价之外 |
| 0 | 未审 | 待补标，不能完成合并 |

## 可选属性

先判断是否有图传，能确认弱图传时仍按有无明显 Wi-Fi 选择 P1 或 P2。无法确认是否有图传时选 U。属性可以多选，未勾选仅表示未标记。仅凭宽带横条不能确认 Wi-Fi，跳频形态也无法确定信号归属。

| 属性 | 使用场景 |
|---|---|
| `weak` | 弱图传，仅 P1、P2 可用 |
| `wifi` | 疑似 Wi-Fi。P2 自动标记，P1 不标记 |
| `hopping` | 疑似跳频，例如近似等间隔的窄带脉冲在不同频点间跳变 |
| `burst` | 孤立或离散突发 |

例如，图传伴有疑似飞控跳频时选 P1 并勾选 `hopping`。若同时出现明显 Wi-Fi，改选 P2，保留 `hopping`。仅见跳频和 Wi-Fi 时选 N1 并勾选 `hopping`、`wifi`。背景 N2 不带属性。频率范围始终只填图传频段。

## 延续已有标注

刷新前建议先导出旧 CSV。使用原浏览器、原路径打开新版页面，首次加载会尝试迁移本机旧缓存。缓存不可用时，请导入备份。新旧 CSV 的 P2 和 N2 含义不同，页面及合并命令按表头识别版本，务必保留完整列。旧版同名标签不会按新版含义直接读取。

| 旧五列 CSV | 新主标签 | 自动补充的属性 |
|---|---|---|
| P1 | P1 | 无 |
| P2 | P1 | weak |
| P3 | P2 | wifi |
| N1 | N1 | wifi |
| N2 | N1 | burst |
| N3 | N2 | 无 |
| N4 | N1 | hopping |
| N5 | N1 | hopping、wifi |
| uncertain | U | 无 |

旧表没有记录的共存属性无法自动恢复，可在复核时补充。手填新版模板时，属性使用 1、0 或留空。P2 的 wifi 留空自动补 1，其余空属性按 0 处理。

## 合并已完成的标注

在仓库根目录执行。合并要求所有盲号恰好出现一次，顺序不限。请将文件名换成实际下载的 CSV 路径。

```bash
ROOT=outputs/D2_D3_diagnostics
~/venv-3.12/bin/python -B scripts/build_signal_diagnostic_set.py finalize \
  --pack "$ROOT/benchmark_v2" --labels ~/Downloads/signal_review.csv \
  --output-dir "$ROOT/reviewed" --target 30
```

评价只使用 P1、P2、N1 三类。N1 覆盖全部确认无图传的样本，包括背景。本阶段不补抽 T0000。

- `reviewed.csv` 保留审核标签，含 N2 和 U。
- `usable.csv` 排除 U，`signal_class` 将 N2 并入 N1，`review_class` 保留合并前的审核标签。
- `summary.json` 的 `counts`、`by_split`、`shortfall` 按三类评价，`review_counts` 记录全部审核标签，`attribute_counts` 仅统计可评价样本。

历史案例合并时将 pack 改为 `"$ROOT/benchmark_v2/regression"`，另选 CSV 和输出目录，结果单独复核。

## 重新抽样或扩容

以下命令生成新的 600 条候选包。首批复现用 180。两者均须指定尚不存在的输出目录。保持数据、种子、抽样条件和回归清单不变，扩容会保留原样本的盲号和分组。在新页面导入旧 CSV 可继续标注。合并时同步更新 pack、输出目录和每类目标数。首批 180 条用于摸底。每类 30 条仅用于统计缺口，不要求均衡或立即扩容。实际各类数量由人工确认，缺少的类别需继续补抽。

```bash
~/venv-3.12/bin/python -B scripts/build_signal_diagnostic_set.py sample \
  --data-dir ~/dataSet/DroneRFa_stft_512_512 \
  --output-dir outputs/D2_D3_diagnostics/benchmark_600 \
  --count 600 --seed 42
```

只扫描原始标签 1–16 的 CH0。按 T 类别、D 距离（缺失单列）和 S 首位分层，每层先随机分配约 30% 的 H5 文件到 test，其余到 train，再轮流从各层和文件取样。只有一个文件的层归 train。此划分用于下游探针，已有 DeepCluster 曾使用全量数据，不能据此推断模型对未见采集环境的泛化性能。

`docs/signal_regression.csv` 保存此前 mixed、historical、burst 三份清单。reference_index 仅用于与 AM 追溯，匹配使用文件、RF 和源切片号。历史案例所在文件全部排除出盲抽。默认允许抽到 AM、AS、AL 已展示的样本。只有显式传入 `--exclude-review-csv` 才按物理样本排除指定审核表。每个入选文件的 SHA-256 记录在 `private/files.json`。本机 H5 与服务器版本有差异，物理身份可对齐，跨版本不自动复用盲号。

## 阶段二　冻结特征诊断

在仓库根目录运行。默认读取本机 CH0 数据、benchmark_v2、reviewed/usable.csv、Round9 AM/AS 和 Round8 AL 权重，输出到全新目录 stage2_features。已有目录不会覆盖。

```bash
~/venv-3.12/bin/python -B scripts/diagnose_signal_features.py
```

可用 `--am`、`--as`、`--al` 指定各自包含 deepcluster.pt 和 deepcluster_assignments.csv 的训练目录。更换盲审包时同步指定 `--pack`、`--usable` 和新的 `--output-dir`。用 `--data-dir` 指向与盲审时文件哈希一致的数据。默认 CPU、批量 8，可用 `--device`、`--batch-size` 调整。

- 核对五项样本身份、盲号、文件级隔离和盲审哈希。训练 H5 哈希差异记录在 manifest.json，另将本地 F7 分配给原 KMeans 最近中心，在各模型 clusters.csv 中保留原簇、回放簇和距离。
- 各模型 features.npz 用 blind_id 对齐。F1 为主干空间最大值与均值，F2、F3 分别为 STFT 和调制子带，AL 另有 F3_gain。F4 为融合子带，F2 至 F4 使用跨带最大值与均值拼接，原始张量保留在对应的 *_bands。F5 为 MIL 输出，F6 为线性投影，F7 为归一化的实际聚类输入。AM、AS 的 F6 与 F7 在探针归一化后等价。
- 各层按行 L2 归一化。仅用 train 拟合等权余弦 5 近邻和类别平衡的 L2 逻辑回归，阈值固定为 0.5。P1 与 P2 合并为正类。metrics.csv 仅统计 test，附训练集中心化奇异值熵有效秩。N1 Wi-Fi 只统计显式勾选的 N1。
- predictions.csv 包含测试和历史样本，neighbors.csv 仅检索训练样本。p2_cases.csv 仅列测试 P2，regression.csv 仅列历史案例，历史分组可能重叠。report.md 与 layer_comparison.png 用分子和分母展示结果。
- 训练阶段的无监督编码器已接触这些样本。结果只用于定位后续实验方向，无法据此推断新数据泛化、因果关系或整簇清洗效果。

## 阶段三　冻结投影对照与干预

复用阶段二默认目录中的权重清单、盲号和特征缓存。以下命令在仓库根目录运行，保留历史训练产物。提取、评价、干预分别新建目录，重复执行前请确认输出路径。

```bash
~/venv-3.12/bin/python -B scripts/diagnose_signal_projection.py extract
~/venv-3.12/bin/python -B scripts/diagnose_signal_projection.py evaluate
~/venv-3.12/bin/python -B scripts/diagnose_signal_intervention.py
```

1. 提取按原始 sample_index 排序的全部 CH0 特征。默认写入 stage3_projection，提取与评价可同步指定另一处 `--output-dir`。npz 内 F7 是最终模型输出，评价时再归一化。核对三个模型的原始样本清单、权重、盲审 H5 文件哈希与阶段二特征。
2. 对 F5、去均值 F5、PCA128、F6、F7 做 L2 KMeans。PCA 使用未参与测试和历史回归的所有文件，不使用标签。加入去均值对照以区分平移原点和删除低方差方向的作用。K 固定 60，种子 72、73、74，每次 10 次初始化。种子覆盖 AM/AS 与 AL 原训练最后一次聚类的随机种子，仅度量聚类初始化敏感性。
3. stage3_projection/evaluation 中的 cases.csv 保存逐样本簇号、簇大小和训练标签数。votes.csv 分别统计图传、非图传、平票及空簇投票。空票指簇内无训练标注。报告只用训练标签估计簇去向，不能替代人工整簇审核。各模型 *_clusters.npz 按原 sample_index 保存每轮全量簇号。structure.csv 中 ARI 比较新旧划分，数值不代表业务正确率。
4. distances.csv 保存最近图传、最近 N1 和明确标注 Wi-Fi 的 N1 索引与余弦距离。margin 为最近 N1 距离减最近图传距离，正值表示更近图传。neighbors.csv 使用阶段二相同的五近邻。线性探针和近邻均只使用 133 个训练样本作参考。
5. stage3_intervention 逐条比较测试与回归案例的八段遮挡、固定随机时间块重排和两个子带分支置零。每段沿频率轴置零 64 bin，时间重排使用 32 个长度 16 的连续块。cases.csv 保存相对未干预时的得分下降量与余弦距离，win_share 是原融合层该带在非零通道中的最大响应获胜比例。调制子带置零同时影响 AL 的独立调制路径，保留原本的增益计算。分支置零存在分布偏移，频率遮挡无法单独分离重叠信号。

## 阶段四　子带图传存在性与定位

在仓库根目录运行。依赖阶段一的 benchmark_v2 和 reviewed、阶段二的 stage2_features。无需加载 H5 或重新训练编码器。每次写入独立的 stage4_bands_时间戳 目录。

```bash
bash scripts/run_stage4.sh
# 打开终端打印的 public/review.html，补标完毕后导出 CSV
bash scripts/run_stage4.sh ~/Downloads/signal_ranges.csv
```

- 补标包含全部 P2 与 mixed 历史案例，按盲号排序。输入横轴 0–511 闭区间，无法确定时勾选相应选项。中途备份仍可导入页面，分析时要求无空白行。只共享 public 目录即可单独补标。
- 复用原簇和阶段二整图线性探针。F2、F3、F4 及 AL 的 F3_gain 分别拟合共享线性 MIL。各图 8 个子带共用子带范数的均方根缩放，保留带间相对强度。以温度 0.25 的 LogMeanExp 汇聚 logit，用类别平衡的图级交叉熵和 L2 正则拟合。仅使用训练集图级标签。图级判定阈值固定 0.5，单带分值未经独立校准。
- metrics.csv、decisions.csv 仅含测试与历史案例。bands.csv 另含 6 个训练 P2 用于补标后定位参考，每带 64 bin，编号 0–7。f4_win_share 统一取原始 F4 参与 MIL 最大值汇聚的非零通道获胜比例。原簇平票或缺少训练标签记为待审。
- 传入 CSV 后，report.md 分开报告训练 P2、测试 P2 和历史共存组的定位结果。locations.csv 仅输出可判定的区间。最高分并列时均分权重。命中率需结合区间宽度对应的随机命中基准解释，获胜比例和定位交集无法证明某一带只包含图传。

## 阶段五　频率迁移、遮挡与时间干预

在仓库根目录运行。默认使用阶段四的 stage4_bands_20261220_213230、阶段二缓存、原 AM/AS/AL 权重与本地 CH0 H5。默认 CPU，每次新建时间戳目录，不覆盖旧结果。

```bash
bash scripts/run_stage5.sh
```

可通过 `--stage4` 指定另一份含 signal_ranges.csv 的已补标目录，`--data-dir` 指定盲审原始 H5，`--device` 指定推理设备，`--output-dir` 指定新目录。检查各阶段标签、输入、模型及特征哈希。探针在原始训练集拟合一次，所有干预使用相同参数，逐个核对原图的图级与子带评分能否复现阶段四。未确定的补标排除。

- E1 将整图沿频率轴移动 ±32、±64、±128、±192 bin。正值向高频，闭区间同步移动。图传越界时跳过该组合。主实验以图传外时间均值较低的一半频率行作为经验背景，逐点有放回抽样填补空缺。N1 使用全图估计背景。循环平移使用相同偏移作对照。每张图另保留一次未平移基准。
- E2 精确遮挡标注区间，另向两侧扩展 8 或 16 bin。E3 比较图传外高能等宽窗、五个随机等宽窗和只保留图传区间。能量用标准化谱正部均方估计。两组均比较经验背景和零值填充。
- E4 用 42–46 五个种子将 32 个连续的 16 帧时间块重排。各次图传区间、图传外等宽窗和全图共用同一置换。
- 主报告按原图等权，不把视图当作独立样本。shift_metrics.csv 的 shift、whole、half、left_original 分别表示非零偏移、整带、半带和标注离开原最高带。tracking 仅在整带平移且原最高带平移后仍可观测时统计。detected 为预测图传比例，在 N1 上为误报率。lost 仅统计原图已检出者。mask_metrics.csv 和 temporal_metrics.csv 中 contrast 为目标区域分数降幅减去等宽随机对照降幅。
- sample_details.csv 保留每个视图的八带得分和新旧频率范围。case_visualizations 中白线标记平移后的区间，红点为 AL F3_gain 最高分子带中心。频移可能同时改变干扰和边界，时间打乱也会改变块间连续性。须另用独立案例评估泛化表现。

## 阶段五 E5　独立文件盲审

在仓库根目录运行。默认目录为 outputs/D2_D3_diagnostics/stage5_e5。已有盲审包可直接打开 public/review.html，首次生成才需要 prepare。

```bash
bash scripts/run_stage5_e5.sh prepare
open outputs/D2_D3_diagnostics/stage5_e5/public/review.html
bash scripts/run_stage5_e5.sh evaluate ~/Downloads/signal_e5.csv
```

1. 两版 benchmark 和各自回归包按整个源文件排除。AM、AS、AL 已展示图按源文件、通道、源样本号排除，同文件的其他行仍可入选。编码器曾对全量数据做无监督训练，独立性仅限于探针和诊断开发。未测试新设备、新采集域泛化。
2. seed=20261221，从符合条件的文件中随机无放回分配 140 个主组和 56 个挑战组文件。主组每文件均匀随机一张。挑战组每文件按 8 个等宽带中不相邻带的共同活跃度取最高一张。每帧取两带中较低的 z>1.5 频点比例，对时间求均值，再取带对最大值。该规则不依赖模型得分，也不能保证样本含共存图传。
3. 预先指定 AL_F3_gain 为主探针，AL_F3、AL_F4、AM_F3、AS_F3 为对照。仅用原始训练集拟合并复核阶段四评分。盲审前锁定预测，阈值为 0.5。private 文件包含来源、组别与分数，仅向审核者提供 public。
4. 页面沿用 P1、P2、N1、N2、U，P2 请尽量填图传频率闭区间，N1 含明显 Wi-Fi 时勾选。导出 signal_e5.csv 后执行 evaluate。按盲号合并完整 CSV，拒绝缺失、重复或未知样本。N2 并入 N1，U 不计入分母。定位比较最高得分带与固定 256–319 带，范围未填只影响定位指标。
5. 结果写入包内独立的 evaluation_时间戳 目录。report.md 按组列出检出率、误报率、定位命中率及 95% Wilson 区间，metrics.csv 含各项分子分母，cases.csv 供逐张复核。主组代表合格文件等权抽样，挑战组仅供压力测试。P2 例数由盲审确定，例数不足时以区间和逐例结果为主。

## 阶段六 E6　CH0 图传保护回放

```bash
bash scripts/run_stage6.sh
# 打开本轮输出的 cluster_review.html，审完 AL 60 个簇后导出 CSV
bash scripts/run_stage6.sh --cluster-review ~/Downloads/cluster_review.csv
```

- 默认读取 ~/dataSet/DroneRFa_stft_512_512，使用 CPU 分块提取 AL F3_gain、AL F4、AS F3。首次生成 stage6_bands.npz，后续复用。核对阶段三 H5、权重、聚类分配和行序，用阶段二训练组拟合固定探针，复核 E5 三个探针的图级和八带分数。每次写入新的 stage6_protection_时间戳 目录。
- A0、A1、A2 分别使用上述三个探针，图级阈值 0.5。A3 为 A1 或 A0，A4 为 A1 或 A2。B0 同 A0。B1 最高带、B2 前两带均值均使用 AL F3_gain，阈值刚好高于开发组第 k+1 高的负例得分，k 为 B0 在该组的误报数。并列时可能更保守。原测试组 47 张现作为开发组，E5 两组按实测误报分别报告。E5 已参与方案设计，不能作为最终独立验收。
- C1 同 A1，C2 同 A3，C3 额外允许最高带达到 max(0.5, B1 阈值)。diagnostic_cases.csv 记录每例触发情况，三个比较表的 added/lost 均相对 A0。N2 归入 N1，U 排除。各组分开统计，单文件单样本给出 95% Wilson 区间。
- cluster_review.html 加载同目录下的 cluster_review_sheets 图片副本，移动时请一并复制。建议先审簇再查看模型诊断。1 保留，2 剔除，3 混合，4 无法判断，0 待审。混合、无法判断、未确认均隔离。页面缓存仅作辅助，完成后导出。回放读取 AL 原 sample_review.csv，已确认单样本优先。不会改动原有审核或正式清单。
- cluster_summary.csv 的 hits 为全量触发，protected 为实际新增复核。replay_manifest.csv 保留原决策、三个策略的模拟决策和原因。replay_metrics.csv 的 P1/P2/N1 分母为该类原计划剔除样本，precision 分母为已标注新增复核样本，before_loss 和 after_loss 分母为已标注图传。无分母留空。
- protection_candidates.csv 为三种策略拦截样本的并集。非空时生成 review/public/review.html，混入最多同量的随机未拦截簇级剔除样本，映射见 review/private/mapping.csv。该复核包供人工检查，抽样比例不同，不能直接合并估计总体误删率。

## 阶段七 E7　CH0 训练样本质量盲审

默认基于 stage6_protection_20261221_105128 的原始审核决定。保留 C15 的 drop 决策，不使用 C1–C3 改写清单。已有盲审包可直接打开，首次创建才需 prepare。脚本拒绝覆盖已有包。

```bash
bash scripts/run_stage7.sh prepare
open outputs/D2_D3_diagnostics/stage7_quality/public/review.html
bash scripts/run_stage7.sh evaluate ~/Downloads/signal_e7.csv
```

- E7-A 按 1 选清晰稳定完整的图传 Q1，2 选受干扰但仍清晰的图传 Q2，3 选低质量图传 Q3，4 选非图传 Q4，5 选无法判断 U。0 清除，左右键翻页，回车跳至未审。可导出部分进度再导入。评估要求全部审核，盲号完整且唯一。
- E7-B 固定种子 20261223。混合簇 AL_F4 ≥ 0.5 全取 138 张（hit）。其余混合样本按原 Keep 是否缺失该类别分组。缺失组 362 张按原始类别抽 60 张（missing），其余 534 张按簇抽 48 张（other）。Keep 的 2437 张按簇抽 54 张（keep）。每层至少一张，按比例缺额分配剩余名额，层内等概率无放回抽取。public 仅含盲号、图片、页面和空表。private 保存来源、抽样分母、分数和指纹。
- E7-C quality_metrics.csv 按层总体数加权。Q1+Q2 为确认可用，Q4 为非图传，U 单列且保留在分母。超几何区间仅针对固定样本总体的抽样误差，多个层用 Bonferroni 校正，少量抽查下可能很宽。feature_comparison.csv 按组报告抽样权重 AUC 和未加权各级中位数，排除 U，单类 AUC 留空。簇中心距离取负向，其余取正向。形态指标取 AL_F4 最高子带，逐帧计算 z>1.5 的最长连续频点数。达到 4 个频点的帧占比为 persistence，这些帧的平均连续宽度除以 64 为 continuity。仅作探索性对照。
- E7-D 每次评估生成独立目录。D0.csv 为原 Keep，D1.csv 为未逐张审核的原 Keep 加已审 Q1，D2.csv 追加已审 Q2。已审 Q3、Q4、U 和未审混合不进 D1/D2。decisions.csv 对原 Keep 和混合簇的 3471 张标明 basis 与选入情况。class_coverage.csv 给出各类样本及训练和测试源文件数。三套候选清单基于入选文件并集，按类别固定约 20% 文件作测试，单文件类只进训练。后续双通道及监督阶段需重新核对覆盖与独立性。本阶段不直接写入正式训练清单。由人工标签选中的样本不能用同一批标签宣称达到独立精确率目标。

## E7+　CH0 混合簇补审

基于 E7 的 evaluation_20261221_111907_353007，冻结 AL 及 D2。首次生成才运行 prepare，已有包直接打开。按 E7 质量等级标完 91 张后导出。

```bash
bash scripts/run_stage7_plus.sh prepare
open outputs/D2_D3_diagnostics/stage7_plus/public/review.html
bash scripts/run_stage7_plus.sh evaluate ~/Downloads/signal_e7_plus.csv
```

- 788 张未审混合样本中，A 取 F3_gain ≥ 0.5 的 11 张。剩余 777 张按周期分数降序，同分取较小 sample_index。B 取前 40，C 从其余 737 张随机抽 40。种子 20261224。private/scores.csv 记录全部得分，period_rank 仅对 A 以外样本计算。
- 原始 512×512 STFT 每 8 个频点取均值，沿时间去均值后做正交 RFFT。功率除以非直流总功率加 256 × 0.15²。对 k=3–64，取基频与最强二、三次谐波（±1 bin）的较小值，再取连续四带的最小值，全图最大者用于排序。freq_start 为 32 个频点窗口的零基起点。周期分数不直接决定去留。
- evaluate 在独立目录输出分组报告、added.csv 与 D2_plus.csv。仅补入 Q1/Q2，原有文件划分固定，新增文件按类别补足约 20% 测试配额。decision 保留原簇决定，入选看 D2_plus。C 组有可用图传时扩大补审，零命中仍需报告抽样区间。
