"""CH1 R0 背景冗余诊断。在仓库根目录运行，prepare 可先于服务器训练。

~/venv-3.12/bin/python scripts/analyze_ch1_redundancy.py prepare
~/venv-3.12/bin/python scripts/analyze_ch1_redundancy.py analyze outputs/CH1_AL_K40_redundancy_audit_XXXXXXXX
~/venv-3.12/bin/python scripts/analyze_ch1_redundancy.py summarize --labels ~/Downloads/signal_review.csv
"""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.eval_ch1_sampling import _baseline, _report, _review_sets, _rows
from src.cleaning.probe_refinement import (
    SOURCE_IDENTITY_FIELDS, _normalize_review, _read_csv_strict, _write_probe_review_pack,
)
from src.cleaning.review import source_identity_to_key
from src.utils.files import compute_file_sha256, read_csv_records, write_csv

BASE = _baseline(40)
REF = Path("outputs/CH1_AL_K40_screen_HGTYDapZ/inverse-sqrt_seed43")
CACHE = Path("outputs/CH1_T0000_bg_suppression/ch1_features_cache.npz")
PROBE = Path("outputs/CH1_AL_probe/probe_labels/private/mapping.csv")
N = 7815
HARD = (28, 29, 35)
WEAK = (3, 26, 30, 31)
LEVELS = ("high", "general", "protected", "ordinary")


def save(path, rows):
    write_csv(path, rows, tuple(rows[0]))


def ordered(path, fingerprint):
    rows = sorted(_rows(path).values(), key=lambda r: int(r["sample_index"]))
    if (_report(path)["dataset_fingerprint"] != fingerprint or
            [int(r["sample_index"]) for r in rows] != list(range(N))):
        raise ValueError(f"{path} 数据指纹或索引不一致")
    return rows


def unit(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise ValueError("无效的特征向量")
    return x / norms


def classify(rows, keys, fp, out):
    groups, weak, original = _review_sets(set(keys), fp)
    h = np.array([original[k] for k in keys])
    d = np.array([groups[k] == "drop" for k in keys])
    keep = np.array([groups[k] == "keep" for k in keys])
    w = np.array([k in weak for k in keys])
    protected = np.isin(h, HARD)
    masks = {p: d.copy() for p in (50, 60, 70, 75, 80, 90)}
    features, scores = {}, {}
    with np.load(CACHE) as cache:
        for name, root in (("main_K40", BASE), ("invsqrt_K40", REF)):
            if ([source_identity_to_key(r) for r in ordered(root, fp)] != keys or
                    cache[name + "_sha"].item() != compute_file_sha256(root / "deepcluster.pt")):
                raise ValueError(f"{name} 缓存与模型或样本顺序不匹配")
            x, t = (unit(cache[name + suffix]) for suffix in ("_uav_f7", "_t0_f7"))
            if x.shape != (N, 384) or t.shape != (230, 384):
                raise ValueError("缓存维度异常")
            features[name] = x[d]
            sim = x @ x.T
            np.fill_diagonal(sim, -np.inf)
            j = np.argpartition(sim, -20)[:, -20:]
            density = np.take_along_axis(sim, j, axis=1).mean(1)
            bg = np.partition(x @ t.T, -5)[:, -5:].mean(1)
            near = sim[:, w].max(1)
            purity = d[j].mean(1)
            del sim
            protected |= near >= np.percentile(near[d], 95)
            for p in masks:
                masks[p] &= ((density >= np.percentile(density[d], p)) & (bg >= np.percentile(bg[d], p))
                             & (purity >= .95) & ~keep[j].any(1))
            for key, value in zip("DBPH", (density, bg, purity, near)):
                scores[name + "_" + key] = value
    save(out / "threshold_sensitivity.csv", [
        dict(percentile=p, before=int(m.sum()), after=int((m & ~protected).sum())) for p, m in masks.items()])
    level = np.select([~d, protected, masks[75], masks[50]], ["other", "protected", "high", "general"], "ordinary")
    records = [dict(sample_index=i, **{k: row[k] for k in SOURCE_IDENTITY_FIELDS},
                    cluster=h[i], decision=groups[keys[i]], level=level[i],
                    **{k: v[i] for k, v in scores.items()}) for i, row in enumerate(rows)]
    return records, features, h, d, keep, w, level


def review_pack(out, data, records, keys, h, level):
    pack = out / "review"
    excluded = {source_identity_to_key(r) for r in read_csv_records(PROBE)}
    rng = np.random.default_rng(43)
    strata = np.where(np.isin(h, HARD + WEAK), np.char.mod("C%02d", h), level)
    quotas = dict(high=40, general=40, ordinary=8)
    quotas.update({f"C{i:02}": 8 if i in HARD else 2 for i in HARD + WEAK})
    pools = {s: list(rng.permutation([i for i in np.flatnonzero(strata == s) if keys[i] not in excluded]))
             for s in quotas}
    selected = []
    for s, count in quotas.items():
        for _ in range(count):
            choices = [s] + (["general"] if s == "high" else ["high"] if s == "general" else []) + ["ordinary"]
            selected.append(next(pools[t].pop() for t in choices if pools[t]))
    rng.shuffle(selected)
    fields = ("sample_index", *SOURCE_IDENTITY_FIELDS)
    sample = [dict(stratum=strata[i], **{k: records[i][k] for k in fields}) for i in selected]
    mapping = pack / "private/mapping.csv"
    if mapping.exists():
        old = read_csv_records(mapping)
        if ([(source_identity_to_key(r), r["stratum"]) for r in old] !=
                [(source_identity_to_key(r), r["stratum"]) for r in sample]):
            raise ValueError("盲审分层已变化，请使用新的 --out")
        if (pack / "public/review.html").exists():
            return
    _write_probe_review_pack(data, pack, sample, rf_channel=1, seed=43)


def regions(out, features, records, drop, draws):
    files = np.array([r["source_file"] for r in records])[drop]
    grid, stats = [], []
    for name, x in features.items():
        sim = x @ x.T
        np.fill_diagonal(sim, -np.inf)
        j = np.argpartition(sim, -20)[:, -20:]
        same = (files[j] == files[:, None]).mean(1)
        sim[files[:, None] == files[None, :]] = -np.inf
        cross = sim.max(1)
        del sim
        choices = {}
        for k in range(5, 31, 5):
            labels = [KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(x) for s in (42, 43, 44)]
            ari = np.mean([adjusted_rand_score(a, b) for a, b in combinations(labels, 2)])
            score = np.mean([silhouette_score(x, y) for y in labels])
            grid.append(dict(model=name, k=k, ari=ari, silhouette=score, stable=ari >= .85,
                             sizes_seed43=" ".join(map(str, np.bincount(labels[1])))))
            if ari >= .85:
                choices[k] = (score, labels[1])
        if not choices:
            continue
        best = max(choices, key=lambda k: choices[k][0])
        y = choices[best][1]
        for i, c in zip(np.flatnonzero(drop), y):
            records[i][name + "_region"] = c
        for c in range(best):
            mask = y == c
            counts = Counter(files[mask])
            stats.append(dict(model=name, k=best, region=c, size=mask.sum(), files=len(counts),
                              top_file=counts.most_common(1)[0][0], top_share=max(counts.values()) / mask.sum(),
                              same_file_neighbor_share=same[mask].mean(), cross_file_max_cosine=cross[mask].mean(),
                              actual_share="" if draws is None else draws[:, drop][:, mask].sum() / draws.sum()))
    save(out / "region_search.csv", grid)
    write_csv(out / "background_regions.csv", stats, tuple(stats[0]) if stats else ("model", "k", "region"))
    return [f"{name} 的稳定区域数为 {r['k']}" for name in features
            for r in stats if r["model"] == name and r["region"] == 0] or ["未找到稳定的背景区域划分"]


def load_trace(root, keys, fp):
    run = root / "R0_power075_trace_seed43"
    if [source_identity_to_key(r) for r in ordered(run, fp)] != keys:
        raise ValueError("R0 样本顺序不一致")
    report = _report(run)
    params = report["parameters"]
    expected = dict(seed=43, cluster_sampling="power", cluster_sampling_policy="replacement",
                    cluster_sampling_alpha=.75, n_clusters=40, epochs=30, inner_epochs=3,
                    head_lr_scale=5, head_freeze_epochs=0, cluster_sampling_start_epochs=0, batch_size=64)
    if any(params.get(k) != v for k, v in expected.items()):
        raise ValueError("R0 训练参数不一致")
    with np.load(run / "sampling_trace.npz") as trace:
        y, draws = trace["assignments"], trace["draw_counts"]
        if (trace["dataset_fingerprint"].item() != fp or not np.array_equal(trace["sample_index"], np.arange(N))
                or not np.array_equal(trace["sampling_alpha"], np.full(30, .75))
                or any(a.shape != (30, N) or a.dtype.kind not in "iu" for a in (draws, y))
                or draws.min() < 0 or y.min() < 0 or y.max() >= 40 or len(report["history"]) != 30):
            raise ValueError("R0 记录不完整或身份不符")
    weights = []
    for i, (labels, counts, row) in enumerate(zip(y, draws, report["history"]), 1):
        sizes = np.bincount(labels, minlength=40)
        if (row["epoch"] != i or row["optimizer_steps"] != 369 * i or counts.sum() != N * 3
                or row["sampling_alpha"] != .75 or row["head_frozen"]
                or sizes.tolist() != row["cluster_counts"] or counts.max() != row["max_sample_draws"]
                or not np.isclose((counts > 0).mean(), row["sampling_coverage"])
                or np.bincount(labels, counts, minlength=40).tolist() != row["cluster_draw_counts"]):
            raise ValueError(f"第 {i} 轮采样统计不一致")
        weights.append(sizes[labels] ** -.75)
    weights = np.array(weights)
    return draws, weights / weights.sum(axis=1, keepdims=True)


def audit(out, records, h, d, keep, w, level, draws, prob):
    groups = dict(drop=d, keep=keep, mixed=~(d | keep), weak=w, hard=np.isin(h, HARD))
    groups.update({s: level == s for s in LEVELS})
    clusters = {f"C{i:02}": h == i for i in np.unique(h[d | w])}
    total = draws.sum(0)
    freq = np.array(["low", "normal", "high", "extreme"])[np.digitize(total / 90, [.75, 1.25, 2])]
    for i, row in enumerate(records):
        row.update(draws=total[i], multiplier=total[i] / 90, frequency=freq[i], expected=prob[:, i].sum() * N * 3)
    for s in LEVELS:
        for band in ("low", "normal", "high", "extreme"):
            groups[s + "_" + band] = groups[s] & (freq == band)
    groups["frequent_redundant"] = np.isin(level, ["general", "high"]) & (total >= 112.5)

    def stats(masks, ranges):
        result = []
        for a, b in ranges:
            for name, mask in masks.items():
                x = draws[a:b, mask]
                z = x.sum(0)
                result.append(dict(start=a + 1, end=b, group=name, size=len(z), draws=z.sum(),
                                   actual=z.sum() / draws[a:b].sum(), expected=prob[a:b, mask].sum() / (b-a),
                                   mean=z.mean() if z.size else "", p95=np.percentile(z, 95) if z.size else "",
                                   p99=np.percentile(z, 99) if z.size else "", maximum=z.max(initial=0),
                                   coverage=(x > 0).mean() if z.size else "",
                                   multiplier=x.mean() / 3 if z.size else ""))
        return result

    stages = [(0, 5), (5, 10), (10, 25), (25, 30), (0, 30)]
    save(out / "sampling_by_epoch.csv", stats(groups | clusters, [(i, i+1) for i in range(30)]))
    save(out / "sampling_by_group.csv", stats(groups, stages))
    save(out / "sampling_by_cluster.csv", stats(clusters, stages))
    candidate = np.isin(level, ["high", "general"])
    simulations = []
    for i, (general, high) in enumerate([(1, 1), (1, .25), (.5, .25), (.5, .5)]):
        q = prob * np.select([level == "general", level == "high"], [general, high], 1.)
        q /= q.sum(axis=1, keepdims=True)
        # 以每轮 3N 次独立有放回抽样计算至少访问一次的概率。
        simulations.append(dict(run=f"R{i}", general=general, high=high, drop=q[:, d].sum()/30,
                                weak=q[:, w].sum()/30, protected=q[:, groups["protected"]].sum()/30,
                                candidate=q[:, candidate].sum()/30, released=(prob-q)[:, candidate].sum()/30,
                                coverage=(-np.expm1(3*N*np.log1p(-q))).mean()))
    save(out / "reweight_simulation.csv", simulations)
    from src.utils.plot import import_pyplot
    plt = import_pyplot(False)
    fig, ax = plt.subplots()
    for name in ("drop", "keep", "weak", "hard", "high", "general"):
        ax.plot(np.arange(1, 31), draws[:, groups[name]].sum(1) / (3*N), label=name)
    ax.legend()
    ax.set(xlabel="Epoch", ylabel="Actual draw share")
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures/draw_share.png")
    plt.close(fig)
    return [f"{r['group']} 第 {r['start']}–{r['end']} 轮实际 {r['actual']:.2%}，期望 {r['expected']:.2%}"
            for r in stats(groups, stages) if r["group"] in ("drop", "weak", "hard", "frequent_redundant")] + [
        f"{r['run']} 固定轨迹预计释放 {r['released']*100:.2f} 个百分点，覆盖率 {r['coverage']:.2%}" for r in simulations]


def prepare(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "reweight_simulation.csv").exists() and not args.root:
        raise ValueError("该目录已有 R0 分析，请使用 analyze、summarize 或指定新的 --out")
    fp = _report(BASE)["dataset_fingerprint"]
    rows = ordered(BASE, fp)
    keys = [source_identity_to_key(r) for r in rows]
    trace = load_trace(args.root, keys, fp) if args.root else None
    records, features, h, d, keep, w, level = classify(rows, keys, fp, out)
    review_pack(out, args.data_dir.expanduser(), records, keys, h, level)
    strata = Counter(r["stratum"] for r in read_csv_records(out / "review/private/mapping.csv"))
    names = {"high": "高置信候选", "general": "一般候选", "protected": "保护背景", "ordinary": "普通背景"}
    lines = ["# CH1 背景冗余诊断", "历史分组是整簇审核代理标签。盲审结论见 review_summary.md。",
             "、".join(f"{v} {sum(level == k)} 条" for k, v in names.items()),
             "实际盲审分层为 " + "、".join(f"{names.get(k, k)} {v} 条" for k, v in sorted(strata.items()))]
    lines.extend(regions(out, features, records, d, trace[0] if trace else None))
    if trace:
        lines.append(f"训练目录 {args.root}")
        lines.extend(audit(out, records, h, d, keep, w, level, *trace))
    else:
        lines.append("等待 R0 真实采样记录。")
    write_csv(out / "sample_redundancy.csv", records, tuple(dict.fromkeys(k for r in records for k in r)))
    (out / "report.md").write_text("\n\n".join(lines) + "\n", encoding="utf-8")
    summarize(out, args.labels)
    print(out / "report.md")


def summarize(out, labels):
    mapping = read_csv_records(out / "review/private/mapping.csv")
    expected = {r["blind_id"]: r["stratum"] for r in mapping}
    if len(mapping) != 120 or len(expected) != 120:
        raise ValueError("盲审映射缺失或重复")
    result = {s: Counter() for s in expected.values()}
    seen = set()
    saved = out / "review/private/signal_review.csv"
    rows = _read_csv_strict(labels or (saved if saved.exists() else out / "review/public/labels.csv"))
    for row in rows:
        bid = row["blind_id"]
        if bid in seen or bid not in expected:
            raise ValueError(f"未知或重复盲审编号 {bid}")
        seen.add(bid)
        if row["signal_class"]:
            result[expected[bid]][_normalize_review(row)["signal_class"]] += 1
    if labels and rows and len(seen) == 120:
        save(saved, rows)
    lines = ["# CH1 盲审结果", "|分层|已审|P1|P2|N1|N2|U|图传率及 Wilson 95% 区间|",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    passed = {}
    for s, counts in sorted(result.items()):
        n = sum(counts.values())
        pos = counts["P1"] + counts["P2"]
        rate = "待审核"
        if n:
            z, p = 1.96, pos/n
            mid = (pos + z*z/2) / (n + z*z)
            width = z * np.sqrt(n*p*(1-p) + z*z/4) / (n + z*z)
            rate = f"{p:.1%} [{max(0, mid-width):.1%}, {min(1, mid+width):.1%}]"
        cells = [f"{counts[k]} ({counts[k]/n:.1%})" if n else "—" for k in ("P1", "P2", "N1", "N2", "U")]
        lines.append("|" + "|".join([s, str(n), *cells, rate]) + "|")
        passed[s] = n >= 40 and not pos and counts["U"]/n <= .05 and counts["N2"]/n >= (.9 if s == "high" else .8)
    lines.append("")
    for s in ("high", "general", "C28", "C29", "C35"):
        if result[s]["P1"] + result[s]["P2"]:
            lines.append(f"- {s} 出现图传，请复核相关样本和近邻，暂停对该层降权。")
    sim = out / "reweight_simulation.csv"
    if sum(sum(c.values()) for c in result.values()) != 120:
        decision = "待审核，未完成 120 条。"
    elif not sim.exists():
        decision = "等待 R0 实际轨迹模拟。"
    elif any(result[s]["P1"] + result[s]["P2"] for s in ("C28", "C29", "C35")):
        decision = "优先扩大困难背景审核，重新评估历史 Drop。"
    else:
        released = {r["run"]: float(r["released"]) for r in read_csv_records(sim)}
        if passed.get("high") and passed.get("general") and max(released.values()) >= .02:
            decision = "建议开展 R1、R2、R3 对照。"
        elif passed.get("high") and released["R1"] >= .02:
            decision = "仅建议开展 R1。"
        else:
            decision = "暂停背景降权，优先动态采样与冻结优化。"
    lines.extend(["", decision, "", "小样本盲审只能提供初步安全证据。"])
    (out / "review_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(decision)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for mode in ("prepare", "analyze", "summarize"):
        sub = subs.add_parser(mode)
        sub.add_argument("--out", type=Path, default=Path("outputs/CH1_AL_R0/redundancy_analysis"))
        sub.add_argument("--labels", type=Path)
        if mode != "summarize":
            sub.add_argument("--data-dir", type=Path, default=Path("~/dataSet/DroneRFa_stft_512_512"))
        if mode == "analyze":
            sub.add_argument("root", type=Path)
        else:
            sub.set_defaults(root=None)
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize(args.out, args.labels)
    else:
        with threadpool_limits(limits=2):
            prepare(args)
