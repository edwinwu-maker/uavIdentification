"""以 CH0 冻结单头单视图为基线，初筛双视图、同 K 多头与多粒度多头，再配对复验。

Usage:
  python scripts/eval_ch0_variants.py --root outputs/ch0_variants
  python scripts/eval_ch0_variants.py --root outputs/ch0_variants --confirm
"""

import argparse
from itertools import combinations, product
from pathlib import Path
from statistics import median
import sys

from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import eval_ch0_freeze as freeze
from scripts.eval_ch0_spherical import FIELDS, FROZEN, _video_pairs
from src.utils.files import write_json


SPHERICAL = Path("outputs/CH0_AL_spherical_screen_qsuwJB2Z")
VARIANTS = {"B0": (1, None), "C1": (2, None), "D1": (1, [60, 60, 60]), "D2": (1, [40, 60, 80])}


def _hard_pairs(original, labels):
    """固定 B1 三种子的历史交集，不能用新模型的簇号重选诊断样本。"""
    keys = set(labels)
    for seed, cid in ((42, 37), (43, 37), (44, 15)):
        assignments = freeze._assignments(SPHERICAL / f"spherical_seed{seed}")
        if assignments.keys() != original.keys():
            raise ValueError(f"B1 seed {seed} 的来源身份不匹配")
        keys &= {k for k, cluster in assignments.items() if cluster == cid}
    video = [k for k in keys if labels[k] == "video"]
    other = [k for k in keys if labels[k] == "other"]
    if (len(video), len(other)) != (19, 5):
        raise ValueError("B1 困难子集应为 19 个 video 和 5 个 other")
    return set(product(video, other))


def _noninferior(base, row):
    return row["E"] <= base["E"] and row["cross_pairs"] <= base["cross_pairs"]


def _screen(base, row):
    return _noninferior(base, row) and (
        row["E"] < base["E"] or row["cross_pairs"] < base["cross_pairs"] or row["VV"] > base["VV"]
    )


def _passes(total):
    return (total["E"] <= 26 and total["cross_pairs"] <= 266 and total["persistent_pairs"] < 11
            and total["VV"] >= 6312 and total["VV46"] >= 4996 and total["VV_rest"] >= 1059
            and len(total["noninferior_seeds"]) >= 2)


def _metrics(directory, name, seed, historical, original, labels, hard_pairs):
    report = freeze._report(directory)
    base = freeze._report(FROZEN / f"frozen_seed{seed}")["parameters"]
    views, heads = VARIANTS[name]
    expected = base | {"kmeans_mode": "l2", "num_views": views, "prototype_heads": heads}
    actual = report["parameters"].copy()
    if name == "B0":
        actual = {"kmeans_mode": "l2", "num_views": 1, "prototype_heads": None} | actual
    for key in ("work_dir", "data_dir"):
        expected.pop(key)
        actual.pop(key)
    if expected != actual:
        diff = expected.keys() ^ actual.keys()
        diff.update(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
        raise ValueError(f"{directory} 与目标配置不符 {sorted(diff)}")

    # 复用冻结实验的指纹、训练步数、样本身份和非空簇校验。
    row, vector, _ = freeze._metrics(directory, "frozen", seed, historical, original, labels, {})
    row.pop("risk_distribution")
    assignments = dict(zip(original, vector))
    row.update(_video_pairs(assignments, original, labels))
    video = [k for k in labels if labels[k] == "video"]
    other = [k for k in labels if labels[k] == "other"]
    pairs = {(v, o) for v, o in product(video, other) if assignments[v] == assignments[o]}
    row["hard_pairs"] = len(pairs & hard_pairs)
    row["peak_cuda_memory_mb"] = report["training_summary"].get("peak_cuda_memory_mb")
    return row, vector, pairs


def _evaluate(root, confirm, check_only):
    original, labels, _, _ = freeze._reference()
    hard_pairs = _hard_pairs(original, labels)
    historical = freeze._report(freeze.BASELINE)
    runs, totals, eligible, passed = {}, {}, [], []
    for name in (("B0",) if check_only and not confirm else VARIANTS):
        rows = runs[name] = {}
        vectors, pairs = [], []
        for seed in (43, 42, 44):
            directory = FROZEN / f"frozen_seed{seed}" if name == "B0" else root / f"{name}_seed{seed}"
            row, vector, cross = _metrics(directory, name, seed, historical, original, labels, hard_pairs)
            rows[seed] = row
            vectors.append(vector)
            pairs.append(cross)
            if seed == 43 and name != "B0":
                if _screen(runs["B0"][seed], row):
                    eligible.append(name)
                if not confirm or check_only or name not in eligible:
                    break
        if len(rows) == 3:
            persistent = set.intersection(*pairs)
            total = totals[name] = {k: sum(row[k] for row in rows.values()) for k in FIELDS}
            total["persistent_pairs"] = len(persistent)
            total["persistent_hard_pairs"] = len(persistent & hard_pairs)
            total["median_ari"] = median(adjusted_rand_score(a, b) for a, b in combinations(vectors, 2))
            total["noninferior_seeds"] = sorted(s for s, r in rows.items() if _noninferior(runs["B0"][s], r))
            if name == "B0":
                if tuple(total[k] for k in FIELDS) != (26, 266, 6312, 4996, 1059) or len(persistent) != 11:
                    raise ValueError("B0 三种子基线自检失败")
            elif _passes(total):
                passed.append(name)
    if check_only:
        # 启动脚本读取此行，仅启动通过初筛的组。
        print(" ".join(eligible if confirm else [name for name in VARIANTS if name != "B0"]))
        return
    result = dict(baseline=str(FROZEN), hard_reference=str(SPHERICAL), runs=runs, totals=totals,
                  eligible=eligible, passed=passed, confirmed=confirm)
    write_json(root / "comparison.json", result)
    report = _markdown(result)
    (root / "comparison.md").write_text(report, encoding="utf-8")
    print(report)


def _markdown(result):
    lines = [
        "# CH0 AL K60 双视图与多头原型", "",
        "B0 冻结单头单视图，C1 双视图，D1 三头 60/60/60，D2 三头 40/60/80。均以 L2 K60 导出。",
        "开发集含 169 video、104 other，已排除探针测试集。困难对为历史 B1 的 19 × 5 对，仅用于诊断。",
        "E 为簇内少数类之和，X 为异类同簇对数，VV 为 video 同簇对数。C46 与其余只统计各自组内。",
        "", "初筛要求 seed 43 的 E 和 X 均不增加，且 E、X、VV 至少一项改善。",
        "初筛通过组为" + ("、".join(result["eligible"]) or "无") + "。",
    ]
    if result["confirmed"]:
        lines.append("三种子复验要求 E、X 合计不增，至少两个种子的 E、X 均不增，持续异类对减少，VV 及分层 VV 均不降。")
        lines.append("三种子复验通过组为" + ("、".join(result["passed"]) or "无，保留 B0") + "。")
    lines.extend([
        "", "| 组别 | seed | E | X | 困难对/95 | VV | C46 | 其余 | R | 混杂簇 | 最小簇 | 调制占比 | 秒 | 峰值显存 MiB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for name, rows in result["runs"].items():
        for seed, r in sorted(rows.items()):
            peak = r["peak_cuda_memory_mb"]
            memory = "未记录" if peak is None else f"{peak:.1f}"
            lines.append(f"| {name} | {seed} | {r['E']} | {r['cross_pairs']} | {r['hard_pairs']} | "
                         f"{r['VV']} | {r['VV46']} | {r['VV_rest']} | {r['R']:.2%} | {r['mixed_clusters']} | "
                         f"{r['final_min_cluster_size']} | {r['mod_distance_share']:.2%} | {r['training_seconds']:.1f} | "
                         f"{memory} |")
    lines.extend([
        "", "## 三种子合计与稳定性", "",
        "| 组别 | E | X | VV | C46 | 其余 | 持续异类对 | 其中困难对 | 全量 ARI 中位数 | E、X 未增种子 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])
    for name, t in result["totals"].items():
        lines.append(f"| {name} | {t['E']} | {t['cross_pairs']} | {t['VV']} | {t['VV46']} | {t['VV_rest']} | "
                     f"{t['persistent_pairs']} | {t['persistent_hard_pairs']} | {t['median_ari']:.4f} | "
                     f"{t['noninferior_seeds']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--confirm", action="store_true", help="对通过初筛的组追加 seed 42、44")
    parser.add_argument("--check-baseline", action="store_true", help="核对基线并输出待运行组名")
    args = parser.parse_args()
    _evaluate(args.root, args.confirm, args.check_baseline)


if __name__ == "__main__":
    main()
