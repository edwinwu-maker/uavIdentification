"""CH1 S2/S3 重复性、Mixed 盲审与固定特征消融。仓库根目录运行。

bash scripts/run_ch1_sampling.sh reproducibility-screen
~/venv-3.12/bin/python scripts/analyze_ch1_boundary.py prepare
~/venv-3.12/bin/python scripts/analyze_ch1_boundary.py summarize --labels ~/Downloads/signal_review.csv
~/venv-3.12/bin/python scripts/analyze_ch1_boundary.py analyze "$ROOT"
"""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import hashlib
from pathlib import Path
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import analyze_ch1_stability as st
from scripts.analyze_ch1_redundancy import BASE, PROBE, ordered, save
from scripts.eval_ch1_sampling import _report, _review_sets
from src.cleaning.probe_refinement import (
    SOURCE_IDENTITY_FIELDS, _normalize_review, _read_csv_strict, _write_probe_review_pack,
)
from src.cleaning.review import source_identity_to_key
from src.utils.files import read_csv_records

OLD = Path("outputs/CH1_AL_K40_stability_screen_RT7RbQWf")
PACK = Path("outputs/CH1_AL_M0/review")
R0 = Path("outputs/CH1_AL_R0/redundancy_analysis/review/private/mapping.csv")
QUOTA = dict(M01=16, M02=14, M03=11, M04=19, W01=12, W02=12, E01=7, E02=9)
SINGLE = "kmeans-single"


def reference():
    fp = _report(BASE)["dataset_fingerprint"]
    rows = ordered(BASE, fp)
    keys = list(map(source_identity_to_key, rows))
    groups, _, original = _review_sets(set(keys), fp)
    return rows, np.array([original[k] for k in keys]), np.array([groups[k] for k in keys])


def nearest(x, w):
    sim = x[w] @ x.T
    sim[np.arange(len(w)), w] = -np.inf
    return st.neighbors(sim, 20)


def jaccard(a, b):
    return np.array([len(set(i) & set(j))/len(set(i) | set(j)) for i, j in zip(a, b)])


def conflicts(y, g):
    for k in np.unique(y):
        sides = [np.flatnonzero((y == k) & (g == s)) for s in ("keep", "drop")]
        small, large = sorted(sides, key=len)
        if len(small):
            yield k, small, large


def select():
    rows, h, g = reference()
    keys = list(map(source_identity_to_key, rows))
    excluded = {source_identity_to_key(r) for path in (PROBE, R0) for r in read_csv_records(path)}
    if len(excluded) != 300 or not excluded.issubset(keys):
        raise ValueError("历史审核身份异常")
    available = np.array([k not in excluded for k in keys])
    near = []
    for run in st.RUNS[:3]:
        path = OLD/(run+"_seed43")
        fp = _report(BASE)["dataset_fingerprint"]
        if list(map(source_identity_to_key, ordered(path, fp))) != keys:
            raise ValueError("历史样本顺序异常")
        with np.load(path/"stability_trace.npz") as t:
            if t["dataset_fingerprint"].item() != fp:
                raise ValueError("历史轨迹指纹异常")
            x, y = t["features_final"], t["final_labels"]
            if run.startswith("S0"):
                near.append(nearest(x, np.arange(len(h))[np.isin(h, (30, 31))]))
    scores = np.ones(len(h))
    scores[np.isin(h, (30, 31))] = jaccard(*near)
    rng = np.random.default_rng(43)
    sample = []

    def take(name, indices, population=None):
        for i in indices:
            if not available[i]:
                raise ValueError("重复或已占用样本")
            available[i] = False
            sample.append(dict(stratum=name, population=population or len(indices),
                               **{k: rows[i][k] for k in ("sample_index", *SOURCE_IDENTITY_FIELDS)}))

    for k, small, large in conflicts(y, g):
        take("E01", small)
        pool = large[available[large]]
        sim = (x[pool] @ x[small].T).max(1)
        take("E02", pool[np.argsort(-sim, kind="stable")[:3]])
    for c, k, a, b in [(34, 16, "M01", "M02"), (20, 22, "M03", "M04")]:
        take(a, np.flatnonzero((h == c) & (y == k)))
        pool = np.flatnonzero((h == c) & available)
        take(b, rng.choice(pool, QUOTA[b], replace=False), len(pool))
    for c, name in [(30, "W01"), (31, "W02")]:
        pool = np.flatnonzero((h == c) & available)
        take(name, pool[np.argsort(scores[pool], kind="stable")[:12]])
    if Counter(r["stratum"] for r in sample) != QUOTA:
        raise ValueError("分层配额不符")
    rng.shuffle(sample)
    return sample


def prepare(data):
    sample = select()
    mapping = PACK/"private/mapping.csv"
    if mapping.exists():
        old = read_csv_records(mapping)
        if [{k: r[k] for k in sample[0]} for r in old] != [
                {k: str(v) for k, v in r.items()} for r in sample]:
            raise ValueError("已有盲审包与当前分层不符")
        if (PACK/"public/review.html").exists():
            return
    _write_probe_review_pack(data, PACK, sample, rf_channel=1, seed=43)


def summarize(labels):
    private = PACK/"private"
    mapping = read_csv_records(private/"mapping.csv")
    ids = {r["blind_id"]: r for r in mapping}
    reviews = _read_csv_strict(labels)
    if (len(ids) != 100 or len(reviews) != 100 or set(ids) != {r["blind_id"] for r in reviews}
            or Counter(r["stratum"] for r in mapping) != QUOTA):
        raise ValueError("必须提交本批全部 100 条唯一盲审编号")
    counts = defaultdict(Counter)
    pop = {}
    detail = []
    base, h, g = reference()
    if len({source_identity_to_key(r) for r in mapping}) != 100:
        raise ValueError("盲审身份重复")
    for row in reviews:
        info = ids[row["blind_id"]]
        value = _normalize_review(row.copy())
        s, i = info["stratum"], int(info["sample_index"])
        if source_identity_to_key(info) != source_identity_to_key(base[i]):
            raise ValueError("盲审身份与历史审核集不符")
        pop[s] = int(info["population"])
        cls = value["signal_class"]
        counts[s][cls] += 1
        mismatch = (g[i] == "keep" and cls.startswith("N")) or (g[i] == "drop" and cls.startswith("P"))
        detail.append(dict(**info, historical=h[i], decision=g[i], signal=cls, weak=value["weak"], mismatch=mismatch))
    lines = ["# M0 分层盲审", "图传、干扰、底噪按已确定样本计算，U 按全层计算。图传区间为 Wilson 95%。",
             "|层|样本|P1/P2/N1/N2/U|图传及区间|干扰|底噪|U|建议|", "|---|---|---|---|---|---|---|---|"]
    for s, n in QUOTA.items():
        c = counts[s]
        m = n-c["U"]
        p = (c["P1"]+c["P2"])/m if m else np.nan
        u = c["U"]/n
        decision = ""
        if s in ("M01", "M03"):
            decision = ("暂缓" if u > .2 else "图传回收" if p >= .8 else
                        "局部聚类" if p >= .3 else "特征分离")
        rates = "—|—|—"
        if m:
            z = 1.96
            mid = (m*p+z*z/2)/(m+z*z)
            half = z*np.sqrt(m*p*(1-p)+z*z/4)/(m+z*z)
            rates = f"{p:.1%} [{max(0,mid-half):.1%},{min(1,mid+half):.1%}]|{c['N1']/m:.1%}|{c['N2']/m:.1%}"
        cells = "/".join(str(c[k]) for k in ("P1","P2","N1","N2","U"))
        lines.append(f"|{s}|{n}|{cells}|{rates}|{u:.1%}|{decision}|")
    lines.append("\n按可抽样层规模加权，排除历史占用样本。区间用分层 bootstrap 95% 分位数，全查层固定。")
    rng = np.random.default_rng(43)
    for c, a, b in [(34,"M01","M02"), (20,"M03","M04")]:
        def freq(s):
            v = counts[s]
            return np.array([v["P1"]+v["P2"], v["N1"]+v["N2"], v["U"]])/QUOTA[s]
        total = pop[a]+pop[b]
        est = pop[a]*freq(a)+pop[b]*freq(b)
        draws = pop[a]*freq(a)+pop[b]*rng.multinomial(QUOTA[b], freq(b), 10000)/QUOTA[b]
        valid = draws[:, :2].sum(1) > 0
        rate = "无确定样本"
        if est[:2].sum():
            lo, hi = np.quantile(draws[valid, 0]/draws[valid, :2].sum(1), [.025,.975])
            rate = f"{est[0]/est[:2].sum():.1%} [{lo:.1%},{hi:.1%}]"
        lines.append(f"- C{c} 抽样 30/{total}，图传 {rate}，U {est[2]/total:.1%}")
    save(private/"signal_review.csv", reviews)
    save(private/"audit.csv", detail)
    (private/"report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print("\n".join(lines))


def load(path, fp, keys, seed, mode, tables):
    rows = ordered(path, fp)
    if list(map(source_identity_to_key, rows)) != keys:
        raise ValueError(f"{path} 样本身份不符")
    y = np.array([int(r["cluster_id"]) for r in rows])
    t = st.load_run(path, fp, y, tables, seed=seed, mode=mode)
    env = tables["execution_environment"][-1]
    params = env["parameters"]
    expected = dict(rf_channels=[1], labels=list(range(1,17)), encode_batch_size=64,
                    mod_tau=.15, periodicity_alpha=1, periodicity_target="modulation",
                    cosine_scale=10, label_smoothing=0, warmup_epochs=0, augment_time_roll=True,
                    augment_noise_std=.01, augment_time_mask_prob=0, save_stability_trace=True,
                    save_sampling_trace=True, num_views=1, bg_suppression_mode="none",
                    augment_noise_std_range=None, cluster_sampling_start_alpha=None)
    if any(params[k] != v for k,v in expected.items()):
        raise ValueError(f"{path} B0 参数不符")
    if mode == SINGLE and (not np.array_equal(t["fit_threads"], np.ones(31))
                           or not env["benchmark"] or not env["tf32"] or not all(env["compiled"])):
        raise ValueError(f"{path} KMeans 线程或加速模式异常")
    if (any(t[k].shape != (30,) for k in ("before","after","raw","normalized","compiled"))
            or t["final_centers"].shape != (40,384) or not np.isfinite(t["centers"]).all()
            or not np.isfinite(t["final_centers"]).all() or not np.array_equal(t["after"][:-1], t["before"][1:])):
        raise ValueError(f"{path} 轨迹损坏")
    for i, digest in enumerate(t["normalized"], 1):
        key = f"features_{i}"
        if key in t and hashlib.sha256(t[key]).hexdigest() != digest:
            raise ValueError(f"{path} 第 {i} 轮特征与摘要不符")
    if not np.array_equal(t["compiled"], env["compiled"]) or not np.array_equal(np.unique(y), np.arange(40)):
        raise ValueError(f"{path} 编译记录或最终标签异常")
    return t


def validate_env(envs):
    ref = envs[0]
    for e in envs[1:]:
        if any(e[k] != ref[k] for k in ("code","python","torch","cuda","cudnn","gpu","numpy","sklearn")):
            raise ValueError("新训练运行环境不一致")
        for k, v in ref["parameters"].items():
            if k not in ("work_dir","seed","execution_mode") and e["parameters"][k] != v:
                raise ValueError(f"训练配置不一致 {k}")


def decide(root):
    paths = [root/f"S2{i}_{SINGLE}_seed43" for i in "AB"]
    fp = _report(paths[0])["dataset_fingerprint"]
    keys = list(map(source_identity_to_key, ordered(paths[0], fp)))
    tables = defaultdict(list)
    a,b = [load(p, fp, keys, 43, SINGLE, tables) for p in paths]
    validate_env(tables["execution_environment"])
    rows, result = st.compare(a,b,"S2A-S2B")
    save(root/"reproducibility.csv", rows)
    save(root/"first_divergence.csv", [result])
    mode = SINGLE if result["identical"] else "deterministic"
    (root/"selected_mode.txt").write_text(mode+"\n")
    print(result, mode)
    return mode


def metrics(y, h, g):
    n = np.bincount(y)
    keep, drop = [np.bincount(y[g == s], minlength=len(n)) for s in ("keep","drop")]
    weak, *groups = st.purity(y, h, g)
    return dict(keep=weak["keep"], mixed=weak["mixed"], drop=weak["drop"],
                **{r["group"]: r["keep"] for r in groups}, conflict=np.minimum(keep,drop).sum(),
                keep_to_drop=((g=="keep") & (2*drop[y]>n[y])).sum(),
                min_size=n.min(), small=(n<20).sum(), singletons=(n==1).sum())


def sweep(run, x, h, g):
    with threadpool_limits(limits=1):
        for k in (40,50,60,80):
            for seed in range(71,76):
                y = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(x)
                if len(np.unique(y)) != k:
                    raise ValueError("离线聚类出现空簇")
                yield dict(run=run, k=k, init_seed=seed, **metrics(y,h,g))


def aggregate(data, runs):
    cols = list(data[0])[3:]
    by_run, summary = [], []
    selected = 40
    for k in (40,50,60,80):
        for run in runs:
            rows = [r for r in data if r["run"] == run and r["k"] == k]
            if sorted(r["init_seed"] for r in rows) != list(range(71,76)):
                raise ValueError("离线种子不完整")
            by_run.append(dict(run=run,k=k,**{c:np.mean([r[c] for r in rows]) for c in cols}))
        group = by_run[-3:]
        means = {c:np.mean([r[c] for r in group]) for c in cols}
        gains = [r["keep"]-b["keep"] for r,b in zip(group,by_run[:3])]
        ok = (np.mean(gains)>=.02 and sum(v>0 for v in gains)>=2
              and means["conflict"]<=np.mean([r["conflict"] for r in by_run[:3]])
              and means["keep_to_drop"]==0 and means["singletons"]==0)
        if ok and selected == 40:
            selected = k
        summary.append(dict(k=k,eligible=ok, gain=np.mean(gains), **means))
    return by_run, summary, selected


def analyze(root):
    recorded = (root/"selected_mode.txt").read_text().strip()
    mode = decide(root)
    if recorded != mode:
        raise ValueError("本地重复性判定与服务器不一致")
    rows, h, g = reference()
    keys = list(map(source_identity_to_key, rows))
    fp = _report(BASE)["dataset_fingerprint"]
    out = root/"boundary_analysis"
    out.mkdir(exist_ok=True)
    tables = defaultdict(list)
    paths = [(root/f"S2{i}_{SINGLE}_seed43",43,SINGLE) for i in "AB"]
    paths += [(root/f"S3{i}_{mode}_seed{seed}",seed,mode) for i,seed in zip("AB",(42,44))]
    paths += [(OLD/(name+"_seed43"),43,"default" if name.startswith("S0") else "deterministic")
              for name in st.RUNS[:3]]
    primary = ["S3A","S2A" if mode == SINGLE else "S1A","S3B"]
    features, labels, near = {}, {}, {}
    w = np.flatnonzero(np.isin(h, st.WEAK))
    for path, seed, execution in paths:
        run = path.name.split("_")[0]
        t = load(path, fp, keys, seed, execution, tables)
        y = labels[run] = t["final_labels"]
        features[run] = t["features_final"]
        near[run] = nearest(features[run], w)
        report = _report(path)
        nmi = np.mean([r["reassignment_nmi"] for r in report["history"][-5:]])
        m = metrics(y,h,g)
        passed = (m["keep"]>=.9 and min(m["C30"],m["C31"])>=.8 and m["drop"]<=.005
                  and m["keep_to_drop"]==m["conflict"]==0 and nmi>=.935)
        tables["quality"].append(dict(run=run,seed=seed,primary=run in primary,passed=passed,
                                      **m,nmi=nmi,seconds=report["training_summary"]["training_seconds"]))
        for k, small, large in conflicts(y,g):
            for i in small:
                tables["conflicts"].append(dict(run=run,cluster=k,opposite=len(large),historical=h[i],
                                                sample_index=i,**{f:rows[i][f] for f in SOURCE_IDENTITY_FIELDS}))
        # 各历史 Mixed 簇对弱图传平均纯度的损失，分母排除自身及单样本簇。
        n = np.bincount(y)[y]
        for c in np.unique(h[g=="quarantine"]):
            cnt = np.bincount(y[h==c], minlength=40)[y]
            for group, mask in st.group_masks(h).items():
                valid = mask & (n>1)
                tables["mixed_sources"].append(dict(run=run,group=group,source=c,
                    contribution=np.mean(cnt[valid]/(n[valid]-1)) if valid.any() else np.nan))
    envs = tables["execution_environment"]
    validate_env(envs[:4])
    for a,b in [("S2A","S2B"), *combinations(primary,2)]:
        j = jaccard(near[a],near[b])
        for group, mask in st.group_masks(h[w]).items():
            tables["similarity"].append(dict(pair=a+"-"+b, group=group,
                ari=adjusted_rand_score(labels[a],labels[b]), jaccard=j[mask].mean(), minimum=j[mask].min()))
    main = [r for r in tables["quality"] if r["primary"]]
    for key in list(main[0])[4:]:
        v = [r[key] for r in main]
        worst = max if key in ("drop","mixed","conflict","keep_to_drop","small","singletons","seconds") else min
        tables["statistics"].append(dict(metric=key,mean=np.mean(v),std=np.std(v),worst=worst(v)))
    for run, x in features.items():
        if run == "S2B" and mode == SINGLE:
            continue
        print("固定特征消融", run, flush=True)
        tables["sweep"].extend(sweep(run,x,h,g))
    by_run, summary, selected = aggregate(tables["sweep"], primary)
    tables["sweep_by_seed"], tables["sweep_summary"] = by_run, summary
    for key, data in tables.items():
        if data:
            save(out/(key+".csv"), data)
    first = read_csv_records(root/"first_divergence.csv")[0]["first"]
    lines = ["# CH1 跨种子验证", f"S2 首次分歧 {first}，选择 {mode}，推荐最终 K={selected}。",
             "历史整簇审核仅作代理指标。以下三次训练等权，轨迹复验不重复计数。",
             "|Seed|运行|Keep|C30|C31|Drop|E|误入 Drop|NMI|通过|", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(main,key=lambda r:r["seed"]):
        lines.append("|{seed}|{run}|{keep:.2%}|{C30:.2%}|{C31:.2%}|{drop:.2%}|{conflict}|{keep_to_drop}|{nmi:.4f}|{passed}|".format(**r))
    lines.extend(["","## 固定特征消融","|K|Keep|增益|平均 E|入选|","|---|---|---|---|---|"])
    for r in summary:
        lines.append("|{k}|{keep:.2%}|{gain:.2%}|{conflict:.2f}|{eligible}|".format(**r))
    if mode != SINGLE:
        diff = [k for k in ("code","python","torch","cuda","cudnn","gpu","numpy","sklearn") if envs[-1][k]!=envs[2][k]]
        lines.append("\n复用 S1A，与 S3A 的环境差异 " + ", ".join(diff or ["无"]) + "。详见 execution_environment.csv。")
    review = PACK/"private/report.md"
    lines.extend(["",review.read_text(encoding="utf8") if review.exists() else "M0 盲审尚未导入。"])
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(out/"report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("prepare").add_argument("--data-dir",type=Path,default=Path.home()/"dataSet/DroneRFa_stft_512_512")
    sub.add_parser("summarize").add_argument("--labels",type=Path,required=True)
    for name in ("decide","analyze"):
        sub.add_parser(name).add_argument("root",type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.data_dir)
        print(PACK/"public/review.html")
    elif args.action == "summarize":
        summarize(args.labels)
    elif args.action == "decide":
        decide(args.root)
    else:
        analyze(args.root)
