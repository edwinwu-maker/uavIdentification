# CH0 / CH1 DeepCluster 人工审核路线

## 2026-12-25 复现实验与独立盲审

[本轮实验目录](../outputs/S2_A1_seed43_760_oc5c/) 已完成 100 簇审核、641 条混合簇逐审和双路草稿导出。网络和分簇已冻结。本轮使用 `reviewed/CH0_S2` 与 `reviewed/CH1_A1`，保留 `draft/` 的原始决定。下文历史工作目录和簇号仅供选型追溯。

[原始基线评估报告](../outputs/S2_A1_seed43_760_oc5c/baseline/cleaning_audit_report.md) 覆盖 998 对分层抽样时间片。624 条图传中保留 620 条，1,372 条非图传中误留 7 条。图传精确率 98.88%，召回率 99.36%，F1 为 99.12%。这些指标仅适用于该基线的盲审样本。

2026-12-25 已按人工簇级确认冻结[最终清单](../outputs/S2_A1_seed43_760_oc5c/final/deepcluster_cleaning_manifest.csv)。CH1 C32 的 120 条均认定为无人机图传，含低质量样本，全部保留。取消 97 条开发候选的逐条质量筛选，未回填盲审标签。原独立盲审中 6 条 C32 样本标为 `other`，保留这一分歧与原始指标。

最终清单与基线逐字节一致，共保留 4,726 条无人机候选和 460 条背景。详见[冻结摘要](../outputs/S2_A1_seed43_760_oc5c/final/final_cleaning_summary.md)。后续回算 H5 使用本轮 `final/deepcluster_cleaning_manifest.csv`。

## 新实验审核顺序

按 [双路候选清洗与人工择优](../readme.md#双路候选清洗与人工择优) 准备 512×512 候选 H5，在仓库根目录运行正式基线。

```bash
DATA_DIR=outputs/candidates DEVICE=cuda:0 python -m scripts.run_deepcluster_baselines
```

在本次打印的结果目录中，等待 `DONE` 标记出现后，打开两路各自的 `cluster_review_sheets/`。使用各自的 `deepcluster_assignments.csv` 核对簇号和样本，填写同目录的 `cluster_review.csv` 和 `sample_review.csv`。重新训练后禁止按旧簇号迁移审核决定。

| 通道 | 审核对象 | 第一步 |
| --- | --- | --- |
| CH0 | `CH0_S2/`，K=60 | 审核离线 S2 的 60 张簇拼图，跳过重聚类前的 `CH0_B0/` |
| CH1 | `CH1_A1/`，K=40 | 独立审核 A1 全部 40 簇，再核对历史冲突 |

两路各有 7,815 条候选，按文件名和源样本号一一配对。固定 512×512 单通道 STFT、D2_D3 v1、训练 seed 43、30 轮、每轮 3 个内循环。两路均使用调制分支，STFT 时间 Top-K=4，周期增强作用于调制分支，α=1，τ=0.15。下列路径相对仓库根目录，`outputs/` 是本机产物，未随 Git 提交。

## 混合簇逐审与可选误删保护

先填写工作目录的 `cluster_review.csv`，将混合簇标为 `mixed=true` 并隔离。以下以 CH0 为例，`run` 设为本次基线的实际目录，CH1 改用 `CH1_A1` 并单独建包。每次生成和合并都使用新的输出目录。

```bash
run=outputs/S2_A1_seed43_XXXXXXXX
channel=CH0_S2
session="$run/${channel}_mixed"
python scripts/review_deepcluster_samples.py prepare-mixed --work-dir "$run/$channel" \
  --data-dir outputs/candidates --output-dir "$session"
```

有单独的簇级审核表时加 `--cluster-review <CSV>`。程序将混合簇中所有尚未逐条确认的样本放入审核包，包含未确认的拼图代表。普通隔离簇和已确认单样本保持原决定。只分发 `$session/candidate_review/public/`，打开其中的 `review.html`。可辨认的图传（含弱图传）选 `video`，非图传选 `other`，无法判断选 `uncertain`。导出 CSV 后合并。

```bash
python scripts/review_deepcluster_samples.py apply --proposal-dir "$session" \
  --candidate-review ~/Downloads/candidate_review.csv --write-work-dir
```

**默认到此结束。** 两轮 `apply` 均将标准审核表写到各自的 `applied/`。只有加 `--write-work-dir` 时才回写工作目录并保留首次 `*.pre_probe.bak`。只想检查结果时可省略该参数。导出清单需要含训练产物的完整工作目录。若 `proposal.json` 中 `candidate_count` 为 0，则没有审核页，执行 `apply` 时省略 `--candidate-review`。

**可选的误删保护** 只针对已确认整簇剔除且没有单样本确认的记录。默认读取第一轮的 `applied/`，也可以通过 `--review-dir` 指定同一轮的合并结果。混合簇零候选时可直接使用首轮快照。两路探针阈值默认均为 0.5，任一命中即送审。分数不会自动改变去留。

```bash
python scripts/review_deepcluster_samples.py fit-and-propose --session-dir "$session"
# 打开 $session/proposal/candidate_review/public/review.html，将本轮导出文件另存为 drop.csv
python scripts/review_deepcluster_samples.py apply --proposal-dir "$session/proposal" \
  --candidate-review ~/Downloads/drop.csv --write-work-dir
```

默认用本通道已确认的 `video` 和 `other` 拟合，排除 `uncertain`。缺少任一类时可补标后重新建包，或跳过保护。可用 `--probe-labels usable.csv` 替代默认标签，提供五项身份（`source_file,source_row_idx,original_label,rf_channel,source_sample_idx`）、`signal_class`（P1/P2 为正，N1/N2 为负，U 排除）及 `split`（train/test）。仅外部标签有 test 记录时报告测试指标。特征缓存在会话目录的 `band_features.npz`，全量分数和统计保存在保护目录的 `probe_scores.csv` 与 `proposal.json`。

旧版 `prepare-probe`、独立训练标注页和旧会话已停用。请从标准审核表重新运行 `prepare-mixed`。不得将独立盲审标签用于开发审核或探针拟合。

## 审核完成条件

1. 按各路确定的分配表覆盖全部非空簇。混合簇全量逐审，其他证据不足的簇保持隔离。确认的 `video/other/uncertain` 分别对应保留、剔除、隔离，优先于簇决定。空白表示未审。
2. 核对源 H5、分配表及审核记录，确认冲突已处理。按 [双路候选清洗与人工择优](../readme.md#双路候选清洗与人工择优) 使用实际工作目录导出草稿。双路均保留时人工择优，无法判断则两路隔离。
3. 固定审核结果后导出最终清单。独立盲审集仅用于评估，不回填开发审核。

## 历史选型与审核顺序

以下目录和簇号仅对应选型实验。CH0 冻结与循环内背景抑制、CH1 采样与消融等历史实验脚本及配套训练代码可从 Git 提交 `9dabf91` 获取。

### CH0 选择离线 S2 的依据

两组均用 inverse-sqrt 采样、β=0.5、384 维特征。审核分簇以各自 `work/training_report.json` 的 `review_refit` 为准，S2 收缩白化 η=0.60，KMeans seed 73，n_init=10。

| 路线 | 相对 `outputs/CH0_S2_review_seed43/` 的工作目录 | 273 条开发样本中的同簇异类对 | 其中困难异类对 |
| --- | --- | ---: | ---: |
| 训练后离线 S2 | `offline_s2/work` | 32 | 0 |
| 训练循环内 S2 | `inloop_s2_a/work` | 56 | 1 |

循环内方案未通过三种子复验的全部筛选条件，见 `outputs/CH0_AL_bg_inloop_screen_wb6IKvFv/comparison.md`。循环内 S2-A 仅作历史对照。若已有 120 张混排盲审结果，使用 `cluster_blind_review/private/mapping.csv` 还原路线和簇号，只取 `offline_s2` 的记录，校验簇大小后回填。盲审 CSV 不能直接覆盖工作目录的同名文件。

### CH1 选择 A1 的依据

历史 A1 目录为 `outputs/CH1_K40_ablation_f9k7u1qy/A1_seed43/`。A1 使用确定性执行、power 有放回采样（指数 0.75），保留调制融合，β=0，输出 128 维。

选择依据来自 `outputs/CH1_K40_ablation_f9k7u1qy/ablation_screen_review.md`。同一批 320 条历史抽查中，A1 发现 2 个混簇，涉及 13 条已审图传，B0 发现 3 个，涉及 29 条。跨文件近邻识别弱图传时 A1 命中 25/31，B0 命中 27/31。A1 仅有 seed 43 的初筛结果，抽查仅覆盖其 27 个簇，不能推算全量误删率。

- A1 粗审后重点核对 C13 和 C20。两簇共 285 条，均已发现图传和背景共存，不能整簇丢弃。
- B0 对应 `outputs/CH1_AL_K40_stability_screen_RT7RbQWf/S1A_deterministic_seed43/`，与 A0 的分配表完全一致。粗审保存在 `outputs/CH1_B0_review/`，尚未回写训练目录。C07 粗审为 drop，但 181 条中已发现 24 条图传，含 16 条弱图传。原混簇 C04、C17、C28、C36 的 378 条逐审清单未覆盖 C07。
- 对照 `outputs/CH1_B0_review/analysis/coarse.csv` 时按源文件、源行、通道和源样本号匹配，追踪上述弱图传在 A1 的去向。禁止按簇号迁移决定。
