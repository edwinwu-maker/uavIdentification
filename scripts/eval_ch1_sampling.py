"""对照 CH1 K40 的两种采样策略，复验时按固定样本集合计算跨种子 ARI。

Usage:
  ~/venv-3.12/bin/python scripts/eval_ch1_sampling.py "$SCREEN"
  ~/venv-3.12/bin/python scripts/eval_ch1_sampling.py "$SCREEN" "$CONFIRM"
"""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.metrics import adjusted_rand_score

from src.cleaning.review import source_identity_to_key
from src.utils.files import read_csv_records


def _baseline(k):
    return Path(f"outputs/CH1_AL_f512_t512_K{k}_ep30_seed43")


def _report(directory):
    return json.loads((directory / "training_report.json").read_text(encoding="utf-8"))


def _rows(directory, keys=None):
    rows = read_csv_records(directory / "deepcluster_assignments.csv")
    indexed = {source_identity_to_key(row): row for row in rows}
    if len(indexed) != len(rows) or (keys is not None and indexed.keys() != keys):
        raise ValueError(f"{directory} 样本身份重复或与基线不一致")
    return indexed


def _mixed_keys(keys, fingerprint):
    # 固定原四组共同的混合样本，避免用新模型自己的簇决定比较范围。
    mixed = set(keys)
    for k in (30, 40, 50, 60):
        directory = _baseline(k)
        if _report(directory)["dataset_fingerprint"] != fingerprint:
            raise ValueError(f"{directory} 数据指纹不一致")
        rows = _rows(directory, keys)
        counts = defaultdict(Counter)
        for row in rows.values():
            counts[row["cluster_id"]][row["original_label"]] += 1
        low_purity = {c for c, n in counts.items() if max(n.values()) / sum(n.values()) < 0.30}
        mixed.intersection_update(key for key, row in rows.items() if row["cluster_id"] in low_purity)
    return mixed


def _metrics(directory, mode, seed, baseline, keys):
    report = _report(directory)
    params = report["parameters"]
    for name, value in baseline["parameters"].items():
        if name not in ("work_dir", "data_dir", "device", "seed", "cluster_sampling") and params[name] != value:
            raise ValueError(f"{directory} 参数 {name} 与 K40 基线不同")
    if params["cluster_sampling"] != mode or params["seed"] != seed:
        raise ValueError(f"{directory} 采样策略或 seed 与目录不符")
    if report["dataset_fingerprint"] != baseline["dataset_fingerprint"] or report["sample_count"] != len(keys):
        raise ValueError(f"{directory} 数据指纹或样本数不一致")
    history, summary = report["history"], report["training_summary"]
    if len(history) != 30 or summary["epochs_completed"] != 30 or history[-1]["optimizer_steps"] != 11070:
        raise ValueError(f"{directory} 训练轮数或步数不符合计划")
    labels = {key: int(row["cluster_id"]) for key, row in _rows(directory, keys).items()}
    counts = Counter(labels.values())
    sizes = [counts[i] for i in range(40)]
    if min(sizes) == 0 or any(min(row["cluster_counts"]) == 0 for row in history):
        raise ValueError(f"{directory} 出现空簇")
    if sizes != summary["final_cluster_counts"]:
        raise ValueError(f"{directory} 最终簇大小与 CSV 不符")
    coverage = mean(row["sampling_coverage"] for row in history[:10])
    peak = max(row["max_sample_draws"] for row in history[:10])
    nmi = mean(row["reassignment_nmi"] for row in history[-5:])
    largest = max(sizes) / len(keys)
    print(f"{directory.name}  前10轮覆盖率 {coverage:.2%}  最高抽取 {peak}  末5轮 NMI {nmi:.4f}"
          f"  最终最大簇占比 {largest:.2%}  最小簇 {min(sizes)}  小于50的簇 {sum(n < 50 for n in sizes)}")
    return labels, (coverage, peak, nmi, largest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path, help="seed 43 初筛根目录")
    parser.add_argument("confirm", nargs="?", type=Path, help="seed 42 和 44 复验根目录")
    args = parser.parse_args()
    baseline = _report(_baseline(40))
    keys = set(_rows(_baseline(40)))
    runs = {"inverse": {}, "inverse-sqrt": {}}
    for seed in ((43, 42, 44) if args.confirm else (43,)):
        root = args.screen if seed == 43 else args.confirm
        metrics = []
        for mode in runs:
            labels, values = _metrics(root / f"{mode}_seed{seed}", mode, seed, baseline, keys)
            runs[mode][seed] = labels
            metrics.append(values)
        (cov, peak, nmi, largest), (new_cov, new_peak, new_nmi, new_largest) = metrics
        checks = {
            "覆盖率增幅 ≥ 5 个百分点": new_cov >= cov + 0.05,
            "峰值抽取次数降幅 ≥ 50%": new_peak <= peak / 2,
            "末5轮 NMI 降幅 ≤ 0.02": new_nmi >= nmi - 0.02,
            "最大簇占比增幅 ≤ 3 个百分点": new_largest <= largest + 0.03,
        }
        failed = [name for name, passed in checks.items() if not passed]
        print(f"seed {seed} " + ("未满足 " + "、".join(failed) if failed else "通过筛选"))

    if args.confirm:
        mixed = _mixed_keys(keys, baseline["dataset_fingerprint"])
        for name, group in (("全部", keys), ("共同混合", mixed), ("其余", keys - mixed)):
            print(f"{name}样本 {len(group)}  ARI 顺序 42/43、42/44、43/44")
            for mode, by_seed in runs.items():
                vectors = [[by_seed[seed][key] for key in group] for seed in (42, 43, 44)]
                scores = [adjusted_rand_score(a, b) for a, b in combinations(vectors, 2)]
                print(f"  {mode}  " + "  ".join(f"{s:.4f}" for s in scores) + f"  中位数 {median(scores):.4f}")


if __name__ == "__main__":
    main()
