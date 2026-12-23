"""以同种子冻结组为基线，评估 CH0 球面聚类的类别分离和 video 碎片化。

Usage:
  python scripts/eval_ch0_spherical.py --root outputs/ch0_spherical
  python scripts/eval_ch0_spherical.py --root outputs/ch0_spherical --confirm
"""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import median
import sys

from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import eval_ch0_freeze as freeze
from src.utils.files import write_json


FROZEN = Path("outputs/CH0_AL_freeze_screen_gu6TtUBW")
FIELDS = ("E", "cross_pairs", "VV", "VV46", "VV_rest")


def _video_pairs(assignments, original, labels):
    video = [k for k, label in labels.items() if label == "video"]
    c46 = [k for k in video if original[k] == 46]
    rest = [k for k in video if original[k] != 46]
    if (len(c46), len(rest)) != (82, 87):
        raise ValueError("历史 C46 与其余 video 样本数不符")

    def pairs(keys):
        counts = Counter(assignments[k] for k in keys)
        return sum(n * (n - 1) // 2 for n in counts.values())

    return {"VV": pairs(video), "VV46": pairs(c46), "VV_rest": pairs(rest)}


def _paired_win(base, new):
    return (new["E"] <= base["E"] and new["cross_pairs"] <= base["cross_pairs"]
            and new["VV"] > base["VV"])


def _decision(totals, wins):
    base, new = totals["l2"], totals["spherical"]
    return (_paired_win(base, new) and new["VV46"] > base["VV46"]
            and new["VV_rest"] >= base["VV_rest"] and wins >= 2)


def _evaluate(root, seeds, check_only):
    original, labels, _, risk = freeze._reference()
    historical = freeze._report(freeze.BASELINE)
    runs, totals, stability = {}, {}, {}
    for mode in ("l2", "spherical"):
        vectors = []
        rows = {}
        for seed in seeds:
            base_dir = FROZEN / f"frozen_seed{seed}"
            directory = base_dir if mode == "l2" else root / f"spherical_seed{seed}"
            expected = freeze._report(base_dir)["parameters"].copy()
            actual = freeze._report(directory)["parameters"].copy()
            actual.setdefault("kmeans_mode", "l2")
            expected["kmeans_mode"] = mode
            for key in ("work_dir", "data_dir"):
                expected.pop(key)
                actual.pop(key)
            if expected != actual:
                diff = [k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)]
                raise ValueError(f"{directory} 与目标配置不符 {diff}")

            # 复用冻结实验的数据指纹、样本身份、训练步数及空簇校验。
            row, vector, _ = freeze._metrics(directory, "frozen", seed, historical, original, labels, risk)
            row.pop("risk_distribution")
            row.update(_video_pairs(dict(zip(original, vector)), original, labels))
            rows[seed] = row
            vectors.append(vector)
        runs[mode] = rows
        totals[mode] = {k: sum(row[k] for row in rows.values()) for k in FIELDS}
        if len(seeds) == 3:
            stability[mode] = median(adjusted_rand_score(a, b) for a, b in combinations(vectors, 2))
        if check_only:
            print("冻结组校验通过", totals[mode])
            return

    wins = [s for s in seeds if _paired_win(runs["l2"][s], runs["spherical"][s])]
    if len(seeds) == 3:
        verdict = "通过" if _decision(totals, len(wins)) else "未通过，保留 L2 基线"
    else:
        verdict = "初筛完成，需补齐 42、44 后判定"
    result = dict(baseline=str(FROZEN), runs=runs, totals=totals, median_ari=stability,
                  paired_wins=wins, verdict=verdict)
    lines = ["# CH0 K60 冻结原型球面聚类对照", "", verdict, "",
             "开发集 169 video、104 other，排除 47 条探针测试样本。X 为异类同簇对数，VV 为 video 同簇对数。",
             "C46 和其余组分别统计组内对数，全体 VV 还包含跨组样本对。", "",
             "| 模式 | seed | E | X | VV | C46 | 其余 | R | 混杂簇 | 最小簇 | 调制占比 | 秒 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode, rows in runs.items():
        for seed, r in rows.items():
            lines.append(f"| {mode} | {seed} | {r['E']} | {r['cross_pairs']} | {r['VV']} | {r['VV46']} | "
                         f"{r['VV_rest']} | {r['R']:.2%} | {r['mixed_clusters']} | {r['final_min_cluster_size']} | "
                         f"{r['mod_distance_share']:.2%} | {r['training_seconds']:.1f} |")
        if stability:
            values = " | ".join(str(totals[mode][k]) for k in FIELDS)
            lines.append(f"| {mode} | 合计 | {values} | | | | | |")
    lines.extend(["", f"E、X 不增且 VV 增加的种子为 {wins}。"])
    for mode, ari in stability.items():
        lines.append(f"\n{mode} 全量跨种子 ARI 中位数为 {ari:.4f}。")
    report = "\n".join(lines) + "\n"
    write_json(root / "comparison.json", result)
    (root / "comparison.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--confirm", action="store_true", help="同时评估三种子")
    parser.add_argument("--check-baseline", action="store_true", help="训练前只校验冻结组")
    args = parser.parse_args()
    _evaluate(args.root, (42, 43, 44) if args.confirm else (43,), args.check_baseline)


if __name__ == "__main__":
    main()
