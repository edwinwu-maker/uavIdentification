"""对照同种子 CH0 B0，评估单视图冻结原型的 Cosine LR。

Usage:
  python scripts/eval_ch0_cosine.py --root outputs/ch0_cosine
  python scripts/eval_ch0_cosine.py --root outputs/ch0_cosine --confirm
"""

import argparse
from collections import Counter
from itertools import combinations, product
import math
from pathlib import Path
from statistics import median
import sys

from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import eval_ch0_freeze as freeze
from src.utils.files import write_json


B0 = Path("outputs/CH0_AL_freeze_screen_gu6TtUBW")
FIELDS = ("E", "cross_pairs", "VV", "VV46", "VV_rest")
SEEDS = (43, 42, 44)


def _validate(directory, seed, schedule):
    report = freeze._report(directory)
    expected = freeze._report(B0 / f"frozen_seed{seed}")["parameters"] | {"num_views": 1, "lr_schedule": schedule}
    actual = report["parameters"].copy()
    if schedule == "constant":
        # 历史 B0 早于多视图和调度开关。
        actual = {"num_views": 1, "lr_schedule": "constant"} | actual
    for key in ("data_dir", "work_dir"):
        expected.pop(key)
        actual.pop(key)
    if actual != expected:
        diff = [k for k in actual.keys() | expected.keys() if k not in actual or k not in expected or actual[k] != expected[k]]
        raise ValueError(f"{directory} 与配对配置不符 {sorted(diff)}")
    for i, row in enumerate(report["history"], 1):
        lr = 1e-4 if schedule == "constant" else 1e-5 + 9e-5 * (1 + math.cos(math.pi * (i - 1) / 29)) / 2
        if row["epoch"] != i or row["optimizer_steps"] != 369 * i or not math.isclose(row["encoder_lr"], lr):
            raise ValueError(f"{directory} 第 {i} 轮步数或学习率不符")


def _measure(root, schedule, seeds, original, labels):
    historical = freeze._report(freeze.BASELINE)
    video = [k for k in labels if labels[k] == "video"]
    other = [k for k in labels if labels[k] == "other"]
    rows, vectors, cross = {}, [], []
    for seed in seeds:
        directory = B0 / f"frozen_seed{seed}" if schedule == "constant" else root / f"cosine_seed{seed}"
        _validate(directory, seed, schedule)
        row, vector, _ = freeze._metrics(directory, "frozen", seed, historical, original, labels, {})
        row.pop("risk_distribution")
        assignments = dict(zip(original, vector))
        # 按原始 C46 划分，防止大簇合并掩盖其余 video 的碎片化。
        for name, keys in (("VV", video), ("VV46", [k for k in video if original[k] == 46]),
                           ("VV_rest", [k for k in video if original[k] != 46])):
            counts = Counter(assignments[k] for k in keys)
            row[name] = sum(n * (n - 1) // 2 for n in counts.values())
        rows[seed] = row
        vectors.append(vector)
        cross.append({(v, o) for v, o in product(video, other) if assignments[v] == assignments[o]})
    total = {}
    if len(seeds) == 3:
        total = {k: sum(row[k] for row in rows.values()) for k in FIELDS}
        total["persistent_pairs"] = len(set.intersection(*cross))
        total["median_ari"] = median(adjusted_rand_score(a, b) for a, b in combinations(vectors, 2))
    return rows, total


def _noninferior(base, new):
    return new["E"] <= base["E"] and new["cross_pairs"] <= base["cross_pairs"]


def _evaluate(root, confirm, check_only):
    original, labels, _, _ = freeze._reference()
    base, b = _measure(root, "constant", SEEDS, original, labels)
    if tuple(b[k] for k in (*FIELDS, "persistent_pairs")) != (26, 266, 6312, 4996, 1059, 11):
        raise ValueError("B0 三种子基线自检失败")
    if check_only and not confirm:
        print("B0 自检通过", b)
        return
    seeds = SEEDS if confirm and not check_only else (43,)
    new, n = _measure(root, "cosine", seeds, original, labels)
    a, c = base[43], new[43]
    eligible = _noninferior(a, c) and (c["E"] < a["E"] or c["cross_pairs"] < a["cross_pairs"] or c["VV"] > a["VV"])
    if check_only:
        if not eligible:
            sys.exit("seed 43 未通过初筛，跳过复验")
        return

    wins = [s for s in seeds if _noninferior(base[s], new[s])]
    runs = {"constant": {s: base[s] for s in seeds}, "cosine": new}
    totals = {"constant": b, "cosine": n} if confirm else {}
    decision = "建议复验" if eligible else "初筛未通过"
    if confirm:
        passed = (eligible and len(wins) >= 2 and _noninferior(b, n) and n["persistent_pairs"] < b["persistent_pairs"]
                  and all(n[k] >= b[k] for k in ("VV", "VV46", "VV_rest")))
        decision = "复验通过" if passed else "复验未通过"
    lines = [
        "# CH0 AL K60 Cosine LR", "", decision, "",
        "固定开发集 169 video、104 other，排除 47 条探针测试样本。历史 B0 耗时仅供参考。",
        "E 为各簇少数类之和，X 为同簇异类对数，R 为异类对占同簇对比例。VV 为同簇 video 对数，分组只计组内。",
        "初筛要求 E、X 均不增，且 E 下降、X 下降、VV 增加三者至少满足一项。"
        "复验要求至少两个种子及合计 E、X 均不增，三种子共同的异类同簇对减少，三项 VV 合计均不降。",
        "", "| 调度 | seed | E | X | R | VV | 原 C46 | 其余 | 末五轮 NMI | 最小簇 | 调制占比 | 秒 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for seed in seeds:
        for mode, rows in runs.items():
            r = rows[seed]
            lines.append(f"| {mode} | {seed} | {r['E']} | {r['cross_pairs']} | {r['R']:.3%} | {r['VV']} "
                         f"| {r['VV46']} | {r['VV_rest']} | {r['last5_reassignment_nmi']:.5f} "
                         f"| {r['final_min_cluster_size']} | {r['mod_distance_share']:.2%} | {r['training_seconds']:.1f} |")
    for mode, t in totals.items():
        lines.extend(["", f"{mode} 合计 E {t['E']}，X {t['cross_pairs']}，持续异类对 {t['persistent_pairs']}，"
                      f"VV {t['VV']}，原 C46 {t['VV46']}，其余 {t['VV_rest']}，全量 ARI 中位数 {t['median_ari']:.4f}。"])
    write_json(root / "comparison.json", dict(baseline=str(B0), runs=runs, totals=totals, eligible=eligible,
                                               noninferior_seeds=wins, decision=decision))
    report = "\n".join(lines) + "\n"
    (root / "comparison.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="训练前检查 B0，复验前重新检查初筛结果")
    args = parser.parse_args()
    _evaluate(args.root, args.confirm, args.check_only)
