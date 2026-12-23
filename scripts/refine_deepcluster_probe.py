"""无监督 DeepCluster 粗分簇 + 冻结子带 MIL 双探针（F4 / F3_gain）精筛与保护流水线。

Usage:
  # 1. 在 K15 审核，用 K40 的冻结编码器提取特征。单目录模式可省略 --feature-work-dir。
  ~/venv-3.12/bin/python scripts/refine_deepcluster_probe.py prepare-probe \
    --work-dir outputs/CH1_AL_stage2_mixed_K15_ep30_seed43 \
    --feature-work-dir outputs/CH1_AL_f512_t512_K40_ep30_seed43 \
    --data-dir ~/dataSet/DroneRFa_stft_512_512 \
    --output-dir outputs/probe_ch1 --count 180 --seed 42

  # 2. 人工完成 cluster_review.html 与 probe_labels/public/review.html 后，拟合双探针并生成候选复核包
  ~/venv-3.12/bin/python scripts/refine_deepcluster_probe.py fit-and-propose \
    --session-dir outputs/probe_ch1 \
    --cluster-review ~/Downloads/cluster_review.csv \
    --probe-labels ~/Downloads/signal_review.csv

  # 3. 人工完成 proposal/candidate_review/public/review.html 后，合入标准审核表（可选 --write-work-dir 回写原目录）
  ~/venv-3.12/bin/python scripts/refine_deepcluster_probe.py apply \
    --proposal-dir outputs/probe_ch1/proposal \
    --candidate-review ~/Downloads/candidate_review.csv \
    --write-work-dir
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cleaning.probe_refinement import apply_reviews, fit_and_propose, prepare_session


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DeepCluster 粗分簇 + 冻结子带 MIL 双探针（F4 / F3_gain）精筛与保护流水线",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare-probe", help="生成离线簇粗审页与探针分层盲审包")
    p_prep.add_argument("--work-dir", required=True, help="单通道 DeepCluster 分簇、审核及可选回写目录")
    p_prep.add_argument("--feature-work-dir", type=Path, help="冻结编码器来源目录，默认使用 --work-dir")
    p_prep.add_argument("--data-dir", required=True, help="原始 STFT H5 目录")
    p_prep.add_argument("--output-dir", required=True, help="新建会话目录（拒绝覆盖）")
    p_prep.add_argument("--count", type=int, default=180, help="探针分层盲抽样本数（0 表示跳过抽样，后续直接复用已有 usable.csv）")
    p_prep.add_argument("--seed", type=int, default=42, help="抽样随机种子")

    p_prop = sub.add_parser("fit-and-propose", help="提取冻结子带特征、拟合双探针并生成 Drop 保护与 Mixed 精筛复核包")
    p_prop.add_argument("--session-dir", required=True, help="prepare-probe 生成的会话目录")
    p_prop.add_argument("--cluster-review", required=True, help="人工确认后的 cluster_review.csv")
    p_prop.add_argument("--probe-labels", required=True, help="盲审导出的 signal_review.csv 或已合并的 usable.csv")
    p_prop.add_argument("--output-dir", default=None, help="提案输出目录（默认 <session-dir>/proposal）")
    p_prop.add_argument("--f4-threshold", type=float, default=0.5, help="F4 融合子带探针触发阈值")
    p_prop.add_argument("--mod-threshold", type=float, default=0.5, help="F3_gain/F3 调制子带探针触发阈值")
    p_prop.add_argument("--device", default="cpu", help="特征提取设备（如 cpu、cuda:0）")
    p_prop.add_argument("--batch-size", type=int, default=8, help="模型推理批大小")
    p_prop.add_argument("--chunk-size", type=int, default=256, help="每次预加载到内存的 STFT 分块大小")
    p_prop.add_argument("--seed", type=int, default=42, help="候选复核顺序打乱种子")

    p_apply = sub.add_parser("apply", help="校验候选复核结果并合并产出标准 cluster_review.csv / sample_review.csv")
    p_apply.add_argument("--proposal-dir", required=True, help="fit-and-propose 生成的提案目录")
    p_apply.add_argument("--candidate-review", default=None, help="人工导出的 candidate_review.csv（候选为 0 时省略）")
    p_apply.add_argument("--output-dir", default=None, help="合并输出目录（默认 <proposal-dir>/applied）")
    p_apply.add_argument(
        "--write-work-dir",
        action="store_true",
        help="将合并后的 cluster_review.csv 与 sample_review.csv 写回原 work-dir（自动备份 *.pre_probe.bak）",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "prepare-probe":
        result = prepare_session(
            work_dir=args.work_dir,
            feature_work_dir=args.feature_work_dir,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            count=args.count,
            seed=args.seed,
        )
    elif args.command == "fit-and-propose":
        result = fit_and_propose(
            session_dir=args.session_dir,
            cluster_review_path=args.cluster_review,
            probe_labels_path=args.probe_labels,
            output_dir=args.output_dir,
            f4_threshold=args.f4_threshold,
            mod_threshold=args.mod_threshold,
            device=args.device,
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            seed=args.seed,
        )
    else:
        result = apply_reviews(
            proposal_dir=args.proposal_dir,
            candidate_review_path=args.candidate_review,
            output_dir=args.output_dir,
            write_work_dir=args.write_work_dir,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
