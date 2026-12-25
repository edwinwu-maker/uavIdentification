# CH0 / CH1 DeepCluster 人工审核路线

2026-12-25 冻结网络结构和现有分簇。停止调参、分支消融和追加训练。下一步是人工判断图传、非图传和不确定样本。以下为建议审核顺序，最终清洗决定待人工确认。

| 通道 | 审核对象 | 第一步 |
| --- | --- | --- |
| CH0 | K=60，离线 S2 为正式清洗基线 | 审核 offline_s2 的 60 张簇拼图 |
| CH1 | K=40，A1 为正式清洗基线，B0 粗审仅作对照 | 独立审核 A1 全部 40 簇，再核对历史冲突 |

两路各有 7,815 条候选，按文件名和源样本号一一配对。固定 512×512 单通道 STFT、D2_D3 v1、训练 seed 43、30 轮、每轮 3 个内循环。两路均使用调制分支，STFT 时间 Top-K=4，周期增强作用于调制分支，α=1，τ=0.15。下列路径相对仓库根目录，`outputs/` 是本机产物，未随 Git 提交。

## CH0 离线 S2 正式清洗基线

固定使用 `outputs/CH0_S2_review_seed43/offline_s2/work/`。查看其 `cluster_review_sheets/`，按真实簇号填写工作目录中的 `cluster_review.csv`，逐样本复核写入 `sample_review.csv`。导出清单时使用同一工作目录。

两组均用 inverse-sqrt 采样、β=0.5、384 维特征。审核分簇以各自 `work/training_report.json` 的 `review_refit` 为准，S2 收缩白化 η=0.60，KMeans seed 73，n_init=10。

| 路线 | 相对 `outputs/CH0_S2_review_seed43/` 的工作目录 | 273 条开发样本中的同簇异类对 | 其中困难异类对 |
| --- | --- | ---: | ---: |
| 训练后离线 S2 | `offline_s2/work` | 32 | 0 |
| 训练循环内 S2 | `inloop_s2_a/work` | 56 | 1 |

循环内方案未通过三种子复验的全部筛选条件，见 `outputs/CH0_AL_bg_inloop_screen_wb6IKvFv/comparison.md`。循环内 S2-A 仅作历史对照。若已有 120 张混排盲审结果，使用 `cluster_blind_review/private/mapping.csv` 还原路线和簇号，只取 `offline_s2` 的记录，校验簇大小后回填。盲审 CSV 不能直接覆盖工作目录的同名文件。

## CH1 A1 正式清洗基线

审核和导出固定使用 `outputs/CH1_K40_ablation_f9k7u1qy/A1_seed43/`。查看其 `cluster_review_sheets/`，填写工作目录中的 `cluster_review.csv`，逐样本复核写入 `sample_review.csv`。A1 使用确定性执行、power 有放回采样（指数 0.75），保留调制融合，β=0，输出 128 维。

选择依据来自 `outputs/CH1_K40_ablation_f9k7u1qy/ablation_screen_review.md`。同一批 320 条历史抽查中，A1 发现 2 个混簇，涉及 13 条已审图传，B0 发现 3 个，涉及 29 条。跨文件近邻识别弱图传时 A1 命中 25/31，B0 命中 27/31。A1 仅有 seed 43 的初筛结果，抽查仅覆盖其 27 个簇，不能推算全量误删率。

- A1 粗审后重点核对 C13 和 C20。两簇共 285 条，均已发现图传和背景共存，不能整簇丢弃。
- B0 对应 `outputs/CH1_AL_K40_stability_screen_RT7RbQWf/S1A_deterministic_seed43/`，与 A0 的分配表完全一致。粗审保存在 `outputs/CH1_B0_review/`，尚未回写训练目录。C07 粗审为 drop，但 181 条中已发现 24 条图传，含 16 条弱图传。原混簇 C04、C17、C28、C36 的 378 条逐审清单未覆盖 C07。
- 对照 `outputs/CH1_B0_review/analysis/coarse.csv` 时按源文件、源行、通道和源样本号匹配，追踪上述弱图传在 A1 的去向。禁止按簇号迁移决定。

## 审核完成条件

1. 按各路确定的分配表覆盖全部非空簇。混合或证据不足的簇先隔离，按需逐样本复核。确认的 `video/other/uncertain` 分别对应保留、剔除、隔离，优先于簇决定。空白表示未审。
2. 核对源 H5、分配表及审核记录，确认冲突已处理。按 [双路候选清洗与人工择优](../readme.md#双路候选清洗与人工择优) 使用实际工作目录导出草稿。双路均保留时人工择优，无法判断则两路隔离。
3. 固定审核结果后导出最终清单。独立盲审集仅用于评估，不回填开发审核。
