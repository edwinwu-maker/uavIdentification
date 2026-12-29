"""DeepCluster 混合簇逐审和可选双探针误删保护。在仓库根目录运行。

先用工作目录中的簇拼图填写 cluster_review.csv，生成混合簇审核包：
  ~/venv-3.12/bin/python scripts/review_deepcluster_samples.py prepare-mixed \
    --work-dir outputs/run/CH0_S2 --data-dir outputs/candidates --output-dir outputs/mixed_ch0

打开 outputs/mixed_ch0/candidate_review/public/review.html，逐条标注后合并：
  ~/venv-3.12/bin/python scripts/review_deepcluster_samples.py apply \
    --proposal-dir outputs/mixed_ch0 --candidate-review ~/Downloads/candidate_review.csv

可选：复用已确认的单样本标签检查 Drop。审核新页面后再次合并，按需回写：
  ~/venv-3.12/bin/python scripts/review_deepcluster_samples.py fit-and-propose --session-dir outputs/mixed_ch0
  ~/venv-3.12/bin/python scripts/review_deepcluster_samples.py apply \
    --proposal-dir outputs/mixed_ch0/proposal --candidate-review ~/Downloads/drop.csv --write-work-dir
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cleaning.probe_refinement import apply_reviews, fit_and_propose, prepare_mixed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="混合簇逐审与可选双探针误删保护")
    sub = parser.add_subparsers(required=True)

    mixed = sub.add_parser("prepare-mixed", help="为混合簇中尚未逐条确认的全部样本生成审核包")
    mixed.set_defaults(run=prepare_mixed)
    mixed.add_argument("--work-dir", required=True, help="单通道 DeepCluster 工作目录")
    mixed.add_argument("--data-dir", required=True, help="原始 STFT H5 目录")
    mixed.add_argument("--output-dir", required=True, help="新建混合簇审核目录")
    mixed.add_argument("--cluster-review", dest="cluster_review_path", help="默认使用工作目录的 cluster_review.csv")

    probe = sub.add_parser("fit-and-propose", help="可选：拟合双探针，只检查已确认整簇剔除的样本")
    probe.set_defaults(run=fit_and_propose)
    probe.add_argument("--session-dir", required=True, help="prepare-mixed 生成的目录")
    probe.add_argument("--review-dir", help="已合并审核表目录，默认 <session-dir>/applied")
    probe.add_argument("--probe-labels", dest="probe_labels_path", help="用五项身份 usable.csv 替代已确认的单样本标签")
    probe.add_argument("--output-dir", help="新建误删保护审核目录，默认 <session-dir>/proposal")
    probe.add_argument("--f4-threshold", type=float, default=0.5, help="F4 融合子带探针阈值")
    probe.add_argument("--mod-threshold", type=float, default=0.5, help="F3_gain/F3 调制子带探针阈值")
    probe.add_argument("--device", default="cpu", help="特征提取设备，如 cpu、cuda:0")
    probe.add_argument("--batch-size", type=int, default=8, help="模型推理批大小")
    probe.add_argument("--chunk-size", type=int, default=256, help="每次预加载的 STFT 样本数")
    for command in (mixed, probe):
        command.add_argument("--seed", type=int, default=42, help="盲号及审核顺序种子")

    apply = sub.add_parser("apply", help="合并任一审核包，输出标准簇级和逐样本审核表")
    apply.set_defaults(run=apply_reviews)
    apply.add_argument("--proposal-dir", required=True, help="prepare-mixed 或 fit-and-propose 生成的审核包目录")
    apply.add_argument("--candidate-review", dest="candidate_review_path", help="导出的标注 CSV，零候选时省略")
    apply.add_argument("--output-dir", help="新建合并目录，默认 <proposal-dir>/applied")
    apply.add_argument("--write-work-dir", action="store_true", help="回写原工作目录，保留首次 *.pre_probe.bak 备份")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    params = vars(parse_args(argv))
    run = params.pop("run")
    print(json.dumps(run(**params), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
