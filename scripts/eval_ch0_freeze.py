"""按固定人工标签对照 CH0 AL K60 的可训练头与冻结原型。

Usage:
  ~/venv-3.12/bin/python scripts/eval_ch0_freeze.py --root outputs/ch0_freeze
  ~/venv-3.12/bin/python scripts/eval_ch0_freeze.py --root outputs/ch0_freeze --confirm
"""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.metrics import adjusted_rand_score

from src.cleaning.review import source_identity_to_key, validate_sample_review_row
from src.utils.files import read_csv_records, write_json


BASELINE = Path("outputs/CH0_AL_f512_t512_K60_ep30_seed43")
PROBE = Path("outputs/CH0_AL_probe")
SCALES = {"trainable": 5.0, "frozen": 0.0}


def _report(directory):
    return json.loads((directory / "training_report.json").read_text(encoding="utf-8"))


def _assignments(directory):
    rows = read_csv_records(directory / "deepcluster_assignments.csv")
    result = {source_identity_to_key(row): int(row["cluster_id"]) for row in rows}
    if len(result) != 7815 or len(rows) != len(result) or set(result.values()) != set(range(60)):
        raise ValueError(f"{directory} 应有 7815 个唯一来源样本和 60 个非空簇")
    return result


def _dev_labels(keys):
    mapping = read_csv_records(PROBE / "probe_labels/private/mapping.csv")
    reviews = read_csv_records(PROBE / "signal_review.csv")
    by_id = {row["blind_id"]: row for row in reviews}
    if (len(by_id) != 180 or len(by_id) != len(reviews) or by_id.keys() != {row["blind_id"] for row in mapping}
            or len({source_identity_to_key(row) for row in mapping}) != 180
            or Counter(row["split"] for row in mapping) != {"train": 133, "test": 47}):
        raise ValueError("探针盲审 ID 或训练与测试划分不匹配")
    labels, held_out = {}, set()
    for row in mapping:
        key = source_identity_to_key(row)
        if row["split"] == "test":
            held_out.add(key)
            continue
        cls = by_id[row["blind_id"]]["signal_class"]
        if cls != "U":
            labels[key] = {"P1": "video", "P2": "video", "N1": "other", "N2": "other"}[cls]

    # 逐样本审核与探针测试集有交集，合并前按五字段身份排除全部测试样本。
    for row in read_csv_records(BASELINE / "sample_review.csv"):
        label, confirmed = validate_sample_review_row(row)
        key = source_identity_to_key(row)
        if not confirmed or label == "uncertain" or key in held_out:
            continue
        if labels.setdefault(key, label) != label:
            raise ValueError(f"逐样本审核与探针标签冲突 {key}")
    if not (labels.keys() | held_out) <= keys or Counter(labels.values()) != {"video": 169, "other": 104}:
        raise ValueError("CH0 固定开发集应为 169 个 video 和 104 个 other")
    return labels


def _quality(assignments, labels):
    groups = defaultdict(Counter)
    for key, label in labels.items():
        groups[assignments[key]][label] += 1
    errors = sum(min(c["video"], c["other"]) for c in groups.values())
    cross = sum(c["video"] * c["other"] for c in groups.values())
    pairs = sum(c.total() * (c.total() - 1) // 2 for c in groups.values())
    mixed = sorted(cid for cid, counts in groups.items() if len(counts) == 2)
    return {
        "E": errors, "purity": 1 - errors / len(labels), "R": cross / pairs,
        "cross_pairs": cross, "pairs": pairs, "labeled_clusters": len(groups), "mixed_clusters": len(mixed),
    }, mixed


def _reference():
    original = _assignments(BASELINE)
    labels = _dev_labels(original.keys())
    quality, mixed = _quality(original, labels)
    if (quality["E"], quality["cross_pairs"], quality["pairs"], len(mixed)) != (14, 209, 4170, 7):
        raise ValueError(f"CH0 历史基线自检失败 {quality}")
    # 追踪历史混杂簇全体成员，不用新模型的簇号选择样本。
    risk = {cid: [key for key, old in original.items() if old == cid] for cid in mixed}
    return original, labels, quality, risk


def _metrics(directory, mode, seed, baseline, original, labels, risk):
    report = _report(directory)
    params = report["parameters"]
    expected = baseline["parameters"] | {
        "seed": seed, "head_lr_scale": SCALES[mode], "cluster_sampling": "inverse-sqrt",
        "exclude_drop_work_dir": None,
    }
    for field, value in expected.items():
        if field not in ("device", "data_dir", "work_dir") and params[field] != value:
            raise ValueError(f"{directory} 参数 {field} 应为 {value}，实际为 {params[field]}")
    assignments = _assignments(directory)
    if (report["dataset_fingerprint"] != baseline["dataset_fingerprint"]
            or report["sample_count"] != len(original) or assignments.keys() != original.keys()):
        raise ValueError(f"{directory} 数据指纹或样本身份不一致")
    history, summary = report["history"], report["training_summary"]
    if len(history) != 30 or summary["epochs_completed"] != 30 or history[-1]["optimizer_steps"] != 11070:
        raise ValueError(f"{directory} 外轮数或优化步数不符")
    if any(not math.isfinite(row["loss"]) or row["head_lr"] != row["encoder_lr"] * SCALES[mode]
           for row in history):
        raise ValueError(f"{directory} 损失非有限或分类头学习率不符")
    counts = Counter(assignments.values())
    sizes = [counts[i] for i in range(60)]
    if sizes != summary["final_cluster_counts"] or any(min(row["cluster_counts"]) < 1 for row in history):
        raise ValueError(f"{directory} 最终簇大小与 CSV 不符或训练出现空簇")

    stable = next((history[i]["epoch"] for i in range(len(history) - 2)
                   if all((row["reassignment_nmi"] or 0) >= 0.999 for row in history[i:i + 3])), None)
    quality, _ = _quality(assignments, labels)
    metrics = {
        **quality, "last5_reassignment_nmi": mean(row["reassignment_nmi"] for row in history[-5:]),
        "first_stable_epoch": stable, "final_min_cluster_size": min(sizes),
        "final_largest_cluster_fraction": max(sizes) / len(original),
        "mod_distance_share": summary["mod_distance_share"], "training_seconds": summary["training_seconds"],
        **{k: history[-1][k] for k in ("sampling_coverage", "max_sample_draws", "hard_ce", "pseudo_label_accuracy")},
        "risk_distribution": {cid: dict(Counter(assignments[k] for k in group).most_common())
                              for cid, group in risk.items()},
    }
    return metrics, [assignments[key] for key in original], params["device"]


def _decision(trainable, frozen):
    de = trainable["E"] - frozen["E"]
    dr = trainable["R"] - frozen["R"]
    if de >= 2 and dr > 0:
        return "优先复验"
    if de == dr == 0:
        return "无改善"
    if de >= 0 and dr >= 0:
        return "建议复验"
    if de * dr < 0:
        return "方向不一致，效果不确定"
    return "暂停"


def _confirm(runs, vectors):
    summary = {}
    for mode in SCALES:
        seeds = (42, 43, 44)
        scores = {f"{a}/{b}": adjusted_rand_score(vectors[mode][a], vectors[mode][b])
                  for a, b in combinations(seeds, 2)}
        summary[mode] = {
            **{k: median(runs[f"{mode}_seed{s}"][k] for s in seeds) for k in ("E", "purity", "R")},
            "ari": scores, "median_ari": median(scores.values()),
        }
    return summary


def _markdown(result):
    lines = [
        "# CH0 AL K60 冻结原型对照", "",
        f"设备 {result['device']}，采样 inverse-sqrt。固定开发集 273 条，含 169 video 和 104 other，已排除 47 条探针测试样本。",
        "E 为各簇少数类计数之和，R 为同簇异类对占全部同簇对的比例。两者越低越好。"
        "开发集包含旧探针筛选的候选样本，结果仅适用于该集合。", "",
        "| 组别 | E | 纯度 | 异类对/同簇对 | R | 有标签簇 | 混杂簇 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in {"历史自检": result["reference"], **result["runs"]}.items():
        lines.append(f"| {name} | {row['E']} | {row['purity']:.2%} | {row['cross_pairs']}/{row['pairs']} "
                     f"| {row['R']:.3%} | {row['labeled_clusters']} | {row['mixed_clusters']} |")
    for seed, decision in result["decisions"].items():
        lines.extend(["", f"seed {seed}　{decision}"])
    if "confirmation" in result:
        lines.extend(["", "## 三种子中位数与全量 ARI"])
        for mode, row in result["confirmation"].items():
            scores = "、".join(f"{pair} 为 {v:.4f}" for pair, v in row["ari"].items())
            lines.extend(["", f"{mode}　E {row['E']}，纯度 {row['purity']:.2%}，R {row['R']:.3%}。"
                          f"ARI {scores}，中位数 {row['median_ari']:.4f}。"])
    lines.extend([
        "", "## 训练诊断", "", "稳定起点取首次连续三轮 reassignment_nmi ≥ 0.999 的首轮。", "",
        "| 组别 | 末五轮 NMI | 稳定起点 | 最小簇 | 最大簇占比 | 末轮覆盖率 | 末轮最多抽取 | 调制距离占比 | 末轮硬 CE | 末轮准确率 | 训练秒数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, row in result["runs"].items():
        lines.append(f"| {name} | {row['last5_reassignment_nmi']:.5f} | {row['first_stable_epoch'] or '未达到'} "
                     f"| {row['final_min_cluster_size']} | {row['final_largest_cluster_fraction']:.2%} "
                     f"| {row['sampling_coverage']:.2%} | {row['max_sample_draws']} | {row['mod_distance_share']:.2%} "
                     f"| {row['hard_ce']:.5f} | {row['pseudo_label_accuracy']:.2%} | {row['training_seconds']:.1f} |")
    lines.extend(["", "## 历史混杂簇全体成员的去向", "", "| 组别 | 历史簇 | 新簇及样本数 |", "|---|---|---|"])
    for name, row in result["runs"].items():
        for cid, counts in row["risk_distribution"].items():
            dist = "、".join(f"C{k} × {n}" for k, n in counts.items())
            lines.append(f"| {name} | C{cid} | {dist} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="包含 trainable_seed43 和 frozen_seed43 的目录")
    parser.add_argument("--confirm", action="store_true", help="同时评估 seed 42 和 44 的两组复验")
    args = parser.parse_args()
    original, labels, quality, risk = _reference()
    baseline = _report(BASELINE)
    result = {"dataset_fingerprint": baseline["dataset_fingerprint"], "reference": quality,
              "runs": {}, "decisions": {}}
    vectors = {mode: {} for mode in SCALES}
    for seed in ((43, 42, 44) if args.confirm else (43,)):
        pair = {}
        for mode in SCALES:
            name = f"{mode}_seed{seed}"
            metrics, vectors[mode][seed], device = _metrics(
                args.root / name, mode, seed, baseline, original, labels, risk,
            )
            if result.setdefault("device", device) != device:
                raise ValueError(f"{name} 与对照组设备不一致")
            result["runs"][name] = pair[mode] = metrics
        decision = _decision(**pair)
        if pair["frozen"]["final_largest_cluster_fraction"] - pair["trainable"]["final_largest_cluster_fraction"] > 0.03:
            decision += "。警告，最大簇占比增加超过 3 个百分点"
        result["decisions"][seed] = decision
    if args.confirm:
        result["confirmation"] = _confirm(result["runs"], vectors)
    report = _markdown(result)
    write_json(args.root / "comparison.json", result)
    (args.root / "comparison.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
