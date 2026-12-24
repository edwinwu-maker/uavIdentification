"""对照 CH1 K40 的两种采样策略，复验时按固定样本集合计算跨种子 ARI。

Usage:
  ~/venv-3.12/bin/python scripts/eval_ch1_sampling.py "$SCHEDULE_SCREEN" --schedule-screen
  ~/venv-3.12/bin/python scripts/eval_ch1_sampling.py "$POWER_SCREEN" --power-screen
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
from src.utils.files import read_csv_records, write_csv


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
        if name not in ("work_dir", "data_dir", "device", "seed", "cluster_sampling",
                        "cluster_sampling_alpha", "cluster_sampling_policy") and params[name] != value:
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


def _review_sets(keys, fingerprint):
    root = _baseline(40)
    if _report(root)["dataset_fingerprint"] != fingerprint:
        raise ValueError("历史审核集指纹不一致")
    reviews = {int(r["cluster_id"]): r["decision"] for r in read_csv_records(root / "cluster_review.csv")}
    original = {k: int(r["cluster_id"]) for k, r in _rows(root, keys).items()}
    groups = {k: reviews[c] for k, c in original.items()}
    weak = {k for k, c in original.items() if c in (3, 26, 30, 31)}
    if (Counter(groups.values()) != Counter(keep=1680, drop=5096, quarantine=1039)
            or len(weak) != 339 or any(groups[k] != "keep" for k in weak)):
        raise ValueError("历史审核分组与 CH1 K40 参考集不一致")
    return groups, weak, original


def _review_metrics(run, labels, groups, weak, conflicts, original=None):
    counts = defaultdict(Counter)
    for key, c in labels.items():
        counts[c][groups[key]] += 1
    majority = {}
    e = x = 0
    for c, n in sorted(counts.items()):
        group, count = n.most_common(1)[0]
        majority[c] = group if 2 * count > sum(n.values()) else "none"
        k, d = n["keep"], n["drop"]
        if k and d:
            conflicts.append(dict(run=run, cluster=c, keep=k, drop=d, mixed=n["quarantine"]))
            e += min(k, d)
            x += k * d
    result = dict(E=e, X=x)
    for name, subset in (("weak", weak), ("keep", [k for k in groups if groups[k] == "keep"]),
                         ("mixed", [k for k in groups if groups[k] == "quarantine"])):
        flow = Counter(majority[labels[k]] for k in subset)
        for group in ("keep", "drop", "quarantine", "none"):
            result[f"{name}_to_{group}"] = flow[group]
    if original is not None:
        result["keep_rate"] = result["keep_to_keep"] / 1680
        for cid in (3, 26, 30, 31):
            flow = Counter(majority[labels[k]] for k in weak if original[k] == cid)
            for group in ("keep", "drop", "quarantine", "none"):
                result[f"C{cid:02d}_to_{group}"] = flow[group]
    result["weak_rate"] = result["weak_to_keep"] / len(weak)
    return result


def _power_screen(args):
    root = args.screen
    runs = {
        "A0": (args.baselines / "inverse_seed43", "inverse", 1.0, "replacement"),
        "A1": (args.baselines / "inverse-sqrt_seed43", "inverse-sqrt", 0.5, "replacement"),
        "B0": (root / "B0_power075_replacement_seed43", "power", 0.75, "replacement"),
        "B1": (root / "B1_power050_cyclic_seed43", "power", 0.5, "cyclic"),
        "B2": (root / "B2_power075_cyclic_seed43", "power", 0.75, "cyclic"),
        "B3": (root / "B3_power100_cyclic_seed43", "power", 1.0, "cyclic"),
    }
    reference = _baseline(40)
    complete = all((d / f).is_file() for d in (args.baselines / "inverse_seed43",
                   args.baselines / "inverse-sqrt_seed43", reference)
                   for f in ("training_report.json", "deepcluster_assignments.csv"))
    complete = complete and (reference / "cluster_review.csv").is_file()
    if not complete:
        if not args.allow_missing_reference:
            raise FileNotFoundError("需要 A0、A1 和历史 K40 审核集，使用 --baselines 指定 A0/A1 目录")
        runs = {k: v for k, v in runs.items() if k.startswith("B")}
    _screen_results(args, runs, complete)


# 目录名、初始 α 持续轮数、冻结轮数、分类头学习率倍率。
_SCHEDULE = {
    "B0": ("B0_power075_replacement", 0, 0, 5),
    "C0": ("C0_dynamic", 5, 0, 5),
    "C1": ("C1_freeze5", 0, 5, 5),
    "C2": ("C2_dynamic_freeze5", 5, 5, 5),
    "C3": ("C3_freeze_all", 0, 0, 0),
}


def _schedule_screen(args):
    runs = {}
    for run, (name, *_) in _SCHEDULE.items():
        directory = args.b0_dir if run == "B0" else args.screen / f"{name}_seed43"
        runs[run] = (directory, "power", 0.75, "replacement")
    reference = _baseline(40)
    complete = all((reference / f).is_file() for f in (
        "training_report.json", "deepcluster_assignments.csv", "cluster_review.csv"))
    if not all((args.b0_dir / f).is_file() for f in ("training_report.json", "deepcluster_assignments.csv")):
        del runs["B0"]
        complete = False
    if not complete and not args.allow_missing_reference:
        raise FileNotFoundError("需要 B0 和历史 K40 审核集，可通过 --b0-dir 指定 B0")
    _screen_results(args, runs, complete)
    if complete:
        (args.screen / "DONE").touch()


def _check_schedule(run, report):
    _, start, freeze, scale = _SCHEDULE[run]
    params = report["parameters"]
    expected = dict(cluster_sampling_start_alpha=0.5 if start else None, cluster_sampling_start_epochs=start,
                    head_freeze_epochs=freeze, head_lr_scale=scale, learning_rate=1e-4, warmup_epochs=0,
                    rf_channels=[1], n_clusters=40, inner_epochs=3, epochs=30, batch_size=64)
    # 历史 B0 没有调度参数和逐轮状态，只为这组补默认值。
    if run == "B0":
        params = dict(cluster_sampling_start_alpha=None, cluster_sampling_start_epochs=0, head_freeze_epochs=0) | params
    for key, value in expected.items():
        if key not in params or params[key] != value:
            raise ValueError(f"{run} 配置 {key} 错误")
    for epoch, row in enumerate(report["history"], 1):
        if run == "B0":
            row.setdefault("sampling_alpha", 0.75)
            row.setdefault("head_frozen", False)
        frozen = epoch <= freeze or scale == 0
        if (row["epoch"] != epoch or row["sampling_alpha"] != (0.5 if epoch <= start else 0.75)
                or row["head_frozen"] is not frozen or row["encoder_lr"] != 1e-4
                or row["head_lr"] != (0 if frozen else 5e-4)):
            raise ValueError(f"{run} 第 {epoch} 轮采样或冻结调度错误")


def _schedule_lines(results, history, complete):
    lines = ["", "## 分阶段统计", "", "|组别|外轮|覆盖率|峰值|平均 NMI|可避免重复总数|平均调制贡献|",
             "|---|---|---:|---:|---:|---:|---:|"]
    for run in results:
        rows = [r for r in history if r["run"] == run]
        for start, end in ((1, 5), (6, 10), (11, 25), (26, 30)):
            part = rows[start - 1:end]
            lines.append(f"|{run}|{start}–{end}|{mean(r['sampling_coverage'] for r in part):.2%}|"
                         f"{max(r['max_sample_draws'] for r in part)}|"
                         f"{mean(r['reassignment_nmi'] for r in part if r['reassignment_nmi'] is not None):.4f}|"
                         f"{sum(r['avoidable_repeat_count'] for r in part)}|{mean(r['mod_distance_share'] for r in part):.2%}|")
    if not complete:
        return lines + ["", "评估不完整，缺少 B0 或历史审核资料。补齐后重跑 --schedule-screen。"]
    lines += ["", "## 消融差值", "", "弱图传比例来自历史簇级审核，交互效应为 C2 − C1 − C0 + B0。",
              "", "|对照|覆盖率|末5轮 NMI|弱图传比例|全部 Keep 进入 Keep 主导簇的比例|", "|---|---:|---:|---:|---:|"]
    for a, b in (("C0", "B0"), ("C1", "B0"), ("C2", "C0"), ("C2", "C1"), ("C3", "B0"), ("C1", "C3"), ("交互", None)):
        title = f"{a} − {b}" if b else a
        values = []
        for key in ("coverage", "nmi", "weak_rate", "keep_rate"):
            v = {k: r[key] for k, r in results.items()}
            delta = v[a] - v[b] if b else v["C2"] - v["C1"] - v["C0"] + v["B0"]
            values.append(f"{delta:+.4f}" if key == "nmi" else f"{delta:+.2%}")
        lines.append("|" + "|".join([title, *values]) + "|")
    passed = [r for k, r in results.items() if k.startswith("C") and r["passed"]]
    passed.sort(key=lambda r: (-r["weak_rate"], r["E"], -r["nmi"], -r["coverage"]))
    return lines + ["", "推荐复验 " + passed[0]["run"] if passed else "未通过初筛，保留 B0 作为研究基线。"]


def _screen_results(args, runs, complete):
    root = args.screen
    schedule = args.schedule_screen
    first = next(iter(runs.values()))[0]
    baseline, keys = _report(first), set(_rows(first))
    if len(keys) != 7815:
        raise ValueError("CH1 样本数量应为 7815")
    if complete:
        groups, weak, original = _review_sets(keys, baseline["dataset_fingerprint"])
    results, history, conflicts = {}, [], []
    for run, (directory, mode, alpha, policy) in runs.items():
        report = _report(directory)
        expected = baseline
        if schedule:
            _check_schedule(run, report)
            # 这四项由各组独立校验，其余配置必须与基线一致。
            controls = {k: v for k, v in baseline["parameters"].items()
                        if k not in ("head_lr_scale", "head_freeze_epochs", "cluster_sampling_start_alpha",
                                     "cluster_sampling_start_epochs")}
            expected = {"parameters": controls, "dataset_fingerprint": baseline["dataset_fingerprint"]}
        labels, (coverage, peak, nmi, largest) = _metrics(directory, mode, 43, expected, keys)
        params, summary = report["parameters"], report["training_summary"]
        if (params.get("cluster_sampling_alpha", None if mode == "power" else alpha) != alpha
                or params.get("cluster_sampling_policy", "replacement") != policy
                or params.get("num_views", 1) != 1 or params.get("bg_suppression_mode", "none") != "none"):
            raise ValueError(f"{run} 采样或特征配置不符")
        for row in report["history"]:
            if mode == "power":
                totals = row["cluster_draw_counts"]
                expected = sum(map(min, row["cluster_counts"], totals)) - (len(keys) - row["unseen_sample_count"])
                if len(totals) != 40 or sum(totals) != 23445 or expected != row["avoidable_repeat_count"]:
                    raise ValueError(f"{run} 采样统计异常")
                if policy == "cyclic" and (expected or row["max_intra_cluster_draw_gap"] > 1):
                    raise ValueError(f"{run} 循环采样未通过检查")
            history.append({"run": run, **row})
        sizes = summary["final_cluster_counts"]
        item = dict(run=run, alpha=alpha, policy=policy, coverage=coverage, peak=peak, nmi=nmi,
                    final_nmi=summary["final_reassignment_nmi"], largest=largest, smallest=min(sizes),
                    below50=sum(n < 50 for n in sizes), mod_share=summary["mod_distance_share"],
                    unseen=mean(r["unseen_sample_count"] for r in report["history"][:10]))
        if schedule:
            item.update(start_epochs=params.get("cluster_sampling_start_epochs", 0),
                        start_alpha=params.get("cluster_sampling_start_alpha"),
                        freeze_epochs=params.get("head_freeze_epochs", 0), head_lr_scale=params["head_lr_scale"])
        if complete:
            item.update(_review_metrics(run, labels, groups, weak, conflicts, original if schedule else None))
            item["passed"] = coverage >= .85 and nmi >= .935 and item["weak_rate"] >= .88 and not item["keep_to_drop"]
        results[run] = item

    rows = list(results.values())
    write_csv(root / "comparison.csv", rows, rows[0].keys())
    write_csv(root / "sampling_history.csv", history, dict.fromkeys(k for r in history for k in r))
    lines = ["# CH1 K40 动态采样与冻结初筛" if schedule else "# CH1 K40 采样初筛", "", "|组别|覆盖率|峰值|末5轮 NMI|最大簇|弱图传代理比例|E|X|通过|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for run, r in results.items():
        review = (f"{r['weak_rate']:.2%}|{r['E']}|{r['X']}|{r['passed']}" if complete else "—|—|—|—")
        lines.append(f"|{run}|{r['coverage']:.2%}|{r['peak']}|{r['nmi']:.4f}|{r['largest']:.2%}|{review}|")
    if complete:
        write_csv(root / "conflicts.csv", conflicts, ["run", "cluster", "keep", "drop", "mixed"])
    if schedule:
        lines += _schedule_lines(results, history, complete)
    elif complete:
        lines += ["", "以下差值为循环组减有放回组，弱图传比例来自历史簇级审核。", ""]
        for new, old in (("B3", "A0"), ("B1", "A1"), ("B2", "B0")):
            a, b = results[new], results[old]
            lines.append(f"- {new} − {old} 覆盖率 {a['coverage']-b['coverage']:+.2%}，"
                         f"NMI {a['nmi']-b['nmi']:+.4f}，弱图传比例 {a['weak_rate']-b['weak_rate']:+.2%}")
        passed = [r for r in rows if r["run"].startswith("B") and r["passed"]]
        passed.sort(key=lambda r: (-r["weak_rate"], r["E"], -r["nmi"], -r["coverage"]))
        lines += ["", "推荐复验 " + passed[0]["run"] if passed else "未通过初筛，保留 A0、A1。"]
    else:
        lines += ["", "缺少历史资料，仅检查四组训练。请在资料齐全后重新运行 --power-screen。"]
    content = "\n".join(lines) + "\n"
    (root / "comparison.md").write_text(content, encoding="utf-8")
    print(content)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, metric in zip(axes, ("sampling_coverage", "max_sample_draws", "unseen_sample_count")):
        for run in runs:
            ax.plot(range(1, 31), [r[metric] for r in history if r["run"] == run], label=run)
        ax.set_ylabel(metric)
    axes[0].legend(ncol=len(runs))
    axes[-1].set_xlabel("Outer epoch")
    fig.tight_layout()
    fig.savefig(root / "sampling_history.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path, help="seed 43 初筛根目录")
    parser.add_argument("confirm", nargs="?", type=Path, help="seed 42 和 44 复验根目录")
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--schedule-screen", action="store_true", help="评估 CH1 动态采样与冻结")
    parser.add_argument("--b0-dir", type=Path, default=Path(
        "outputs/CH1_AL_K40_power_screen_LQFSHHBG/B0_power075_replacement_seed43"))
    stages.add_argument("--power-screen", action="store_true", help="评估 CH1 幂次采样矩阵")
    parser.add_argument("--baselines", type=Path, default=Path("outputs/CH1_AL_K40_screen_HGTYDapZ"))
    parser.add_argument("--allow-missing-reference", action="store_true", help="历史资料缺失时仅检查四组新训练")
    args = parser.parse_args()
    if args.schedule_screen:
        if args.confirm:
            parser.error("--schedule-screen 仅用于 seed 43 初筛")
        return _schedule_screen(args)
    if args.power_screen:
        if args.confirm:
            parser.error("--power-screen 仅用于 seed 43 初筛")
        return _power_screen(args)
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
