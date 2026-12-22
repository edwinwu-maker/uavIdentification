"""本地 B1 实验：重聚 F5/F6，回放服务器 F7，对比 E5 清洗结果。

Usage:
  ~/venv-3.12/bin/python scripts/eval_ch0_byol_layers.py --run-dir outputs/CH0_BYOL_V1_seed43_20261222_164343
"""

from __future__ import annotations

import argparse
import itertools
import os
import platform
import sys
import time
from pathlib import Path

# 在加载数值库前限制并行度，避免小矩阵的嵌套并行开销。
if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["LOKY_MAX_CPU_COUNT"] = "4"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import sklearn
from sklearn.metrics import adjusted_rand_score

from scripts.eval_ch0_byol import E5, GROUPS, SEEDS, USABLE, align, positive, verify, vote
from src.cleaning.clustering import _fit_l2_kmeans
from src.utils.files import read_csv_records, write_csv


LAYERS = ("F5", "F6", "F7")
FOCUS = ("Beac7d3bf2bcf1cf4", "B127d603768b8879b", "Bf9036a25da5233d3",
         "Bf3e89f4382bdefd7", "Bb4e188af3dfe9d7b")


def assignments(root, out, model):
    with np.load(root / "features" / f"{model}.npz") as features:
        local = {}
        for layer, dim in (("F5", 320), ("F6", 128)):
            x = features[layer]
            if x.shape != (7815, dim):
                raise ValueError(f"{model} {layer} 特征形状不符")
            for seed in SEEDS:
                local[f"{layer}_{seed}"] = _fit_l2_kmeans(x, n_clusters=60, seed=seed)[2]
    np.savez(out / "clusters" / f"{model}.npz", **local)
    with np.load(root / "clusters" / f"{model}.npz") as server:
        local.update({f"F7_{seed}": server[str(seed)] for seed in SEEDS})
    return local


def summarize(model, layer, seed, labels, ids, rows):
    if labels.shape != (7815,) or not np.array_equal(np.unique(labels), np.arange(60)):
        raise ValueError(f"{model} {layer} {seed} 簇号不完整")
    metrics, cases = vote(model, seed, labels, ids, rows)
    train = labels[ids["train"]]
    y = positive(rows["train"])
    pos = np.bincount(train[y], minlength=60)
    neg = np.bincount(train[~y], minlength=60)
    sizes = np.bincount(labels)
    empty = pos + neg == 0
    tie = (pos == neg) & ~empty
    load = dict(model=model, layer=layer, seed=seed, review_clusters=int((pos == neg).sum()),
                review_samples=sizes[pos == neg].sum(), empty_clusters=empty.sum(),
                empty_samples=sizes[empty].sum(), tie_clusters=tie.sum(), tie_samples=sizes[tie].sum(),
                keep_samples=sizes[pos > neg].sum(), drop_samples=sizes[pos < neg].sum(),
                min_size=sizes.min(), median_size=np.median(sizes), max_size=sizes.max())
    for case in cases:
        cid = case["cluster"]
        case.update(layer=layer, cluster_size=sizes[cid], positive=pos[cid], negative=neg[cid])
    for m in metrics:
        m["layer"] = layer
        for cls in ("P1", "P2", "N1"):
            group = [c for c in cases if c["cohort"] == m["cohort"] and c["signal_class"] == cls]
            for decision in ("keep", "drop", "review"):
                m[f"{cls}_{decision}"] = sum(c["decision"] == decision for c in group)
    return metrics, cases, load


def check_f7(root, metrics):
    reference = read_csv_records(root / "evaluation/cluster_metrics.csv")
    def signature(r):
        return tuple(str(r[k]) for k in ("model", "seed", "cohort", "correct", "false_drop", "false_keep", "review"))
    if sorted(map(signature, reference)) != sorted(signature(r) for r in metrics if r["layer"] == "F7"):
        raise ValueError("F7 回放与原始评价不一致")


def comparisons(metrics):
    # 主组先比较误丢、误保、待审，挑战组只约束两类错误。
    values = {}
    for r in metrics:
        key = (r["model"], r["layer"], r["seed"], r["cohort"])
        values[key] = [r["false_drop"], r["false_keep"], r["review"]]

    def scores(model, layer, seed):
        return np.array(values[model, layer, seed, "primary"] + values[model, layer, seed, "challenge"][:2])

    for model, layer in itertools.product(GROUPS, LAYERS):
        if (model, layer) == ("A0", "F7"):
            continue
        refs = [("A0", "F7")]
        if layer != "F7":
            refs.append((model, "F7"))
        if model == "B0":
            refs.extend([("A0", layer), ("R0", layer)])
        for base, space in dict.fromkeys(refs):
            for seed in SEEDS:
                x = scores(model, layer, seed)
                delta = x - scores(base, space, seed)
                yield dict(candidate=f"{model}_{layer}", baseline=f"{base}_{space}", seed=seed,
                           primary_drop_delta=delta[0], primary_keep_delta=delta[1], primary_review_delta=delta[2],
                           challenge_drop_delta=delta[3], challenge_keep_delta=delta[4],
                           win=bool(np.all(delta <= 0) and np.any(delta[:3] < 0)),
                           random_matches=bool(np.all(scores("R0", layer, seed) <= x)))


def report(metrics, cases, loads, stability, comparisons, elapsed):
    lines = ["# CH0 B1 冻结特征聚类", "",
             f"本地 {platform.system()} {platform.machine()}，scikit-learn {sklearn.__version__}，"
             f"F5/F6 共 18 次聚类耗时 {elapsed:.2f} 秒（含特征读取与簇号保存）。",
             "F7 复用服务器簇号，18 行评价全部复现。K=60，n_init=10，种子按 72、73、74 排列。",
             "E5 主组 140 张、挑战组 56 张。三次划分重复使用同一批样本，不能当作独立复验。",
             "", "## 逐种子结果", "",
             "|模型|层|主组误丢|误保|待审|挑战误丢|误保|待审|平均全量待审张数|平均待审簇数|平均 ARI|",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for model, layer in itertools.product(GROUPS, LAYERS):
        def select(records):
            return [r for r in records if r["model"] == model and r["layer"] == layer]
        cells = ["/".join(str(r[k]) for r in select(metrics) if r["cohort"] == cohort)
                 for cohort in ("primary", "challenge") for k in ("false_drop", "false_keep", "review")]
        means = [np.mean([r[k] for r in select(loads)]) for k in ("review_samples", "review_clusters")]
        ari = np.mean([r["ari"] for r in select(stability)])
        lines.append(f"|{model}|{layer}|{'|'.join(cells)}|{means[0]:.1f}|{means[1]:.1f}|{ari:.3f}|")
    lines += ["", "## 配对判断", "",
              "主组三项及挑战组两类错误均不增且主组至少一项下降，计一次胜出。至少两个种子胜出才通过对应比较。",
              "业务基准为 A0 F7。同层训练收益还需在相对 A0 同层胜出的种子中，排除 R0 五项均持平或更好的情况。",
              "", "|候选|对照|胜出种子|通过|", "|---|---|---|---|"]
    pairs = dict.fromkeys((r["candidate"], r["baseline"]) for r in comparisons)
    for candidate, base in pairs:
        wins = [r for r in comparisons if r["candidate"] == candidate and r["baseline"] == base and r["win"]]
        seeds = ", ".join(str(r["seed"]) for r in wins) or "无"
        lines.append(f"|{candidate}|{base}|{seeds}|{'是' if len(wins) >= 2 else '否'}|")
    lines += [""]
    for layer in LAYERS:
        seeds = [r["seed"] for r in comparisons if r["candidate"] == f"B0_{layer}"
                 and r["baseline"] == f"A0_{layer}" and r["win"] and not r["random_matches"]]
        lines.append(f"- B0 {layer} 同层训练收益通过 {len(seeds)}/3，种子 {seeds}。")
    lines += ["", "## 关键案例", "", "各格按种子顺序列出去向（正票/负票）。簇大小及簇号见 paired_cases.csv。",
              "", "|盲号|类别|模型|F5|F6|F7|", "|---|---|---|---|---|---|"]
    decisions = {"keep": "保", "drop": "丢", "review": "审"}
    for blind, model in itertools.product(FOCUS, GROUPS):
        subset = [c for c in cases if c["blind_id"] == blind and c["model"] == model]
        cells = [" ".join(f"{decisions[c['decision']]}({c['positive']}/{c['negative']})"
                          for c in subset if c["layer"] == layer) for layer in LAYERS]
        lines.append(f"|{blind}|{subset[0]['signal_class']}|{model}|{'|'.join(cells)}|")
    return "\n".join(lines) + "\n"


def evaluate(root):
    if verify(root)["algorithm"] != "byol_v1":
        raise ValueError("B1 仅适用于 V1，V2 请运行 eval_ch0_byol.py")
    samples = read_csv_records(root / "samples.csv")
    if len(samples) != 7815:
        raise ValueError("CH0 样本数不符")
    ids, rows = align(samples, read_csv_records(USABLE), read_csv_records(E5))
    out = root / "b1_evaluation"
    (out / "clusters").mkdir(parents=True, exist_ok=True)
    metrics, cases, loads, stability = [], [], [], []
    elapsed = 0
    for model in GROUPS:
        start = time.perf_counter()
        labels = assignments(root, out, model)
        elapsed += time.perf_counter() - start
        for layer in LAYERS:
            for seed in SEEDS:
                m, c, load = summarize(model, layer, seed, labels[f"{layer}_{seed}"], ids, rows)
                metrics.extend(m)
                cases.extend(c)
                loads.append(load)
            for a, b in itertools.combinations(SEEDS, 2):
                ari = adjusted_rand_score(labels[f"{layer}_{a}"], labels[f"{layer}_{b}"])
                stability.append(dict(model=model, layer=layer, seed_a=a, seed_b=b, ari=ari))
    check_f7(root, metrics)
    paired = list(comparisons(metrics))
    cases.sort(key=lambda c: (c["blind_id"], c["model"], c["layer"], c["seed"]))
    for filename, records in (("cluster_metrics", metrics), ("review_load", loads), ("stability", stability),
                              ("paired_cases", cases), ("comparison", paired)):
        write_csv(out / f"{filename}.csv", records, records[0].keys())
    path = out / "report.md"
    path.write_text(report(metrics, cases, loads, stability, paired, elapsed), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    evaluate(parser.parse_args().run_dir)
