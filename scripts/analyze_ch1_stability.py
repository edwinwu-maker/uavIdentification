"""CH1 稳定性诊断，仓库根目录运行。服务器脚本包含预检与重放。

bash scripts/run_ch1_sampling.sh stability-screen
~/venv-3.12/bin/python scripts/analyze_ch1_stability.py preflight --device cpu
~/venv-3.12/bin/python scripts/analyze_ch1_stability.py historical
~/venv-3.12/bin/python scripts/analyze_ch1_stability.py replay "$ROOT"
~/venv-3.12/bin/python scripts/analyze_ch1_stability.py analyze "$ROOT"
"""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.analyze_ch1_redundancy import BASE, N, WEAK, ordered, save, unit
from scripts.eval_ch1_sampling import _report, _review_sets
from src.cleaning.review import source_identity_to_key
from src.utils.files import read_csv_records

RUNS = ("S0A_default", "S0B_default", "S1A_deterministic", "S1B_deterministic")
STAGES = (1, 5, 10, 20, "final")
HISTORY = ["power_screen_LQFSHHBG/B0_power075_replacement",
           "redundancy_audit_5ZRK8yyl/R0_power075_trace"] + [
    "schedule_screen_G9fXG9wI/" + name for name in ("C0_dynamic", "C1_freeze5", "C2_dynamic_freeze5", "C3_freeze_all")]


def preflight(device):
    from scripts.train_stft_deepcluster import configure_determinism, set_random_seed, setup_device, logger
    from src.cleaning.clustering import train_deepcluster, StftCNN
    configure_determinism()
    set_random_seed(43)
    dev = setup_device(device, logger)
    model = StftCNN(stft_time_topk=4, mod_tau=.15, periodicity_alpha=1,
                    periodicity_target="modulation", mod_embedding_beta=.5)
    train_deepcluster(model, torch.randn(6, 1, 512, 512), device=dev, n_clusters=2, batch_size=3,
                      epochs=1, inner_epochs=1, seed=43, deterministic=True, stability={},
                      cluster_sampling="power", cluster_sampling_alpha=.75, augment_noise_std=.01)
    print("确定性前向、反向和参数更新预检通过")


def match(a, b):
    table = np.zeros((40, 40), dtype=int)
    np.add.at(table, (a, b), 1)
    _, perm = linear_sum_assignment(-table)
    return perm, perm[a] != b


def replay(root):
    # 服务器无需持有历史审核集，弱图传分组在本地补齐。
    path = root / (RUNS[0] + "_seed43")
    data = {}
    with np.load(path / "stability_trace.npz") as trace:
        data["fingerprint"] = trace["dataset_fingerprint"]
        for epoch, seed in ((1, 43), (5, 47), ("final", 73)):
            x = trace[f"features_{epoch}"]
            for mode, threads in (("K0", None), ("K1", 1)):
                with threadpool_limits(limits=threads):
                    fits = [KMeans(n_clusters=40, n_init=10, random_state=seed).fit(x) for _ in range(5)]
                for field in ("labels_", "cluster_centers_", "inertia_"):
                    data[f"{mode}_{epoch}_{field}"] = np.stack([getattr(f, field) for f in fits])
                print(f"重放 {mode} 第 {epoch} 轮完成", flush=True)
    np.savez(root / "kmeans_replay.npz", **data)


def first_draws(y):
    weights = torch.from_numpy(1 / np.power(np.bincount(y)[y], .75))
    ids = torch.cat([torch.multinomial(weights, len(y), replacement=True,
                                      generator=torch.Generator().manual_seed(44000 + j)) for j in (1, 2, 3)])
    return weights.numpy(), ids.numpy()


def replay_metrics(root, fp, h):
    rows = []
    with np.load(root / "kmeans_replay.npz") as replay_data:
        if replay_data["fingerprint"].item() != fp:
            raise ValueError("重放指纹不符")
        for epoch in (1, 5, "final"):
            for mode in ("K0", "K1"):
                labels, centers, inertia = [replay_data[f"{mode}_{epoch}_{key}"]
                                            for key in ("labels_", "cluster_centers_", "inertia_")]
                draws = [first_draws(y) for y in labels] if epoch == 1 else []
                for i, j in combinations(range(5), 2):
                    perm, diff = match(labels[i], labels[j])
                    rows.append(dict(mode=mode, epoch=epoch, a=i, b=j, ari=adjusted_rand_score(labels[i], labels[j]),
                                     changed=diff.sum(), inertia_delta=abs(inertia[i]-inertia[j]),
                                     center_delta=np.abs(centers[i]-centers[j][perm]).max(),
                                     weights_changed=(draws[i][0] != draws[j][0]).sum() if draws else "",
                                     order_changed=(draws[i][1] != draws[j][1]).sum() if draws else "",
                                     **{f"C{c:02}": diff[h == c].sum() for c in WEAK}))
    return rows


def group_masks(h):
    return {"weak": np.isin(h, WEAK), **{f"C{c:02}": h == c for c in WEAK}}


def purity(y, h, g):
    n = np.bincount(y)[y]
    k, d, m = [np.bincount(y[g == s], minlength=int(y.max())+1)[y] for s in ("keep", "drop", "quarantine")]
    for name, mask in group_masks(h).items():
        valid = mask & (n > 1)
        rates = [(v[valid] / (n[valid]-1)).mean() if valid.any() else np.nan for v in (k-1, d, m)]
        yield dict(group=name, valid=valid.sum(), singletons=mask.sum()-valid.sum(),
                   keep=rates[0], drop=rates[1], mixed=rates[2],
                   **{f"gt{t}": (100*k[mask] > t*n[mask]).mean() for t in (45, 50, 55)})


def compare(a, b, pair):
    rows = []
    first = "" if a["input"] == b["input"] else "input"
    for i in range(31):
        final = i == 30
        stage = "final" if final else i+1
        keys = ("features_final", "final_centers", "final_labels") if final else (
            "before", "raw", "normalized", "centers", "assignments", "sequence", "draw_counts", "after")
        values = {k: [(r[k] if final else r[k][i]) for r in (a, b)] for k in keys}
        diff = [k for k in keys if not np.array_equal(*values[k])]
        if diff and not first:
            first = f"{stage}/{diff[0]}"
        x, y = values["final_labels" if final else "assignments"]
        perm, changed = match(x, y)
        u, v = values["final_centers" if final else "centers"]
        f = f"features_{stage}"
        rows.append(dict(pair=pair, epoch=stage, differences=" ".join(diff), ari=adjusted_rand_score(x, y),
                         exact=(x == y).mean(), matched=1-changed.mean(), center_max=np.abs(u-v[perm]).max(),
                         feature_max=np.abs(a[f]-b[f]).max() if f in a else ""))
    return rows, dict(pair=pair, first=first or "none", final_ari=rows[-1]["ari"],
                      identical=not first, min_ari=min(r["ari"] for r in rows))


def neighbors(sim, count):
    idx = np.argpartition(-sim, count-1, axis=1)[:, :count]
    if not np.isfinite(np.take_along_axis(sim, idx, axis=1)).all():
        raise ValueError("可用近邻不足")
    return np.take_along_axis(idx, np.argsort(-np.take_along_axis(sim, idx, axis=1), axis=1), axis=1)


def ablate(run, trace, h, g, files, tables):
    w = np.flatnonzero(np.isin(h, WEAK))
    masks = group_masks(h[w])
    for epoch in STAGES:
        x = trace[f"features_{epoch}"]
        fused, mod = unit(x[:, :128]), unit(x[:, 128:])
        # 只计算弱图传到全体样本的相似度，独立调制分支先去掉训练权重。
        for i, beta in enumerate((0, .25, .5, .75, 1, None)):
            z = mod if beta is None else unit(np.column_stack([fused, beta*mod]))
            if i == 2:
                np.testing.assert_allclose(z, x, atol=2e-5)
                z = x
            sim = z[w] @ z.T
            sim[np.arange(len(w)), w] = -np.inf
            base = dict(run=run, epoch=epoch, variant=f"F{i}")
            if epoch == "final" and i == 2:
                scores = sim.max(0)
            for cross in (False, True):
                if cross:
                    sim[files[w, None] == files[None, :]] = -np.inf
                idx = neighbors(sim, 50)
                if epoch == "final" and i == 2 and not cross:
                    nearest = idx[:, :20].copy()
                for k in (10, 20, 50):
                    labels = g[idx[:, :k]]
                    for group, mask in masks.items():
                        tables["modulation_ablation"].append(dict(**base, group=group, cross_file=cross, k=k,
                            keep=(labels[mask]=="keep").mean(), drop=(labels[mask]=="drop").mean(),
                            mixed=(labels[mask]=="quarantine").mean(),
                            mod_share=trace["share"][30 if epoch == "final" else epoch-1]))
            if epoch == "final":
                runs = [list(purity(KMeans(n_clusters=40, n_init=10, random_state=s).fit_predict(z), h, g))
                        for s in (42, 43, 44)]
                for group in zip(*runs):
                    stats = {}
                    for key in ("keep", "drop", "mixed", "gt50"):
                        vals = [r[key] for r in group]
                        stats[key], stats[key+"_std"] = np.mean(vals), np.std(vals)
                    tables["ablation_kmeans"].append(dict(**base, group=group[0]["group"], **stats))
    return nearest, scores


def load_run(path, fp, y, tables, *, seed=43, mode=None):
    name = path.name.split("_")[0]
    report = _report(path)
    params, hist = report["parameters"], report["history"]
    env = json.loads((path / "execution.json").read_text())
    mode = mode or ("deterministic" if name.startswith("S1") else "default")
    strict = mode == "deterministic"
    expected = dict(execution_mode=mode, seed=seed, epochs=30, inner_epochs=3, n_clusters=40, cluster_sampling="power",
                    cluster_sampling_alpha=.75, cluster_sampling_policy="replacement", batch_size=64,
                    head_freeze_epochs=0, head_lr_scale=5, cluster_sampling_start_epochs=0,
                    mod_embedding_beta=.5, stft_time_topk=4, amp=True, learning_rate=.0001)
    if (any(params[k] != v for k, v in expected.items()) or len(hist) != 30
            or env["deterministic"] != strict or env["mode"] != params["execution_mode"]
            or (strict and (env["benchmark"] or env["tf32"] or any(env["compiled"])
                            or env["cublas"] != ":4096:8" or any(t["num_threads"] != 1 for t in env["threads"])))):
        raise ValueError(f"{name} 运行模式或参数不符")
    tables["execution_environment"].append(dict(run=name, **env, parameters=params))
    with np.load(path/"stability_trace.npz") as data, np.load(path/"sampling_trace.npz") as sampling:
        trace = dict(data)
        a, counts = sampling["assignments"], sampling["draw_counts"]
        if (trace["dataset_fingerprint"].item() != fp or sampling["dataset_fingerprint"].item() != fp
                or not np.array_equal(sampling["sample_index"], np.arange(N))
                or not np.array_equal(trace["final_labels"], y) or a.shape != (30, N) or counts.shape != a.shape
                or trace["sequence"].shape != (30, 3) or trace["centers"].shape != (30, 40, 384)
                or not (counts.sum(1) == 3*N).all() or counts.min() < 0 or not (sampling["sampling_alpha"] == .75).all()):
            raise ValueError(f"{name} 轨迹不完整或身份不一致")
        for j, row in enumerate(hist):
            if (np.bincount(a[j], minlength=40).tolist() != row["cluster_counts"]
                    or np.bincount(a[j], counts[j], minlength=40).tolist() != row["cluster_draw_counts"]
                    or row["optimizer_steps"] != 369*(j+1)):
                raise ValueError(f"{name} 第 {j+1} 轮抽样统计异常")
        for stage in (1, 2, 3, 5, 10, 15, 20, 25, 30, "final"):
            x = trace[f"features_{stage}"]
            if x.shape != (N, 384) or not np.isfinite(x).all():
                raise ValueError(f"{name} 第 {stage} 轮特征异常")
    trace.update(assignments=a, draw_counts=counts,
                 share=[r["mod_distance_share"] for r in hist] + [report["training_summary"]["mod_distance_share"]])
    return trace


def boundaries(rows, h, g, near, scores, tables):
    w = np.flatnonzero(np.isin(h, WEAK))
    for a, b in combinations(near, 2):
        j = np.array([len(set(x) & set(y))/len(set(x) | set(y)) for x, y in zip(near[a], near[b])])
        if (a, b) == ("S0A", "S0B"):
            default = j
        for name, mask in group_masks(h[w]).items():
            tables["neighborhood_stability"].append(dict(pair=a+"-"+b, group=name, jaccard=j[mask].mean(),
                                                         minimum=j[mask].min()))
    review = Path("outputs/CH1_AL_R0/redundancy_analysis/review/private")
    ids = {r["blind_id"]: source_identity_to_key(r) for r in read_csv_records(review/"mapping.csv")}
    audit = {ids[r["blind_id"]]: r["signal_class"] for r in read_csv_records(review/"signal_review.csv")}
    if len(audit) != 120:
        raise ValueError("R0 盲审记录不全")
    candidates = []
    for c in (30, 31):
        pos = np.flatnonzero(h[w] == c)
        candidates.extend((w[t], f"C{c}", default[t]) for t in pos[np.argsort(default[pos], kind="stable")[:20]])
    mean = np.mean(scores, axis=0)
    for group, size in (("quarantine", 40), ("drop", 20)):
        indices = np.flatnonzero(g == group)
        candidates.extend((i, group, mean[i]) for i in indices[np.argsort(-mean[indices], kind="stable")[:size]])
    np.random.default_rng(43).shuffle(candidates)
    for j, (i, group, score) in enumerate(candidates):
        row = rows[i]
        tables["boundary_candidates"].append(dict(blind_id=f"S{j+1:03}", group=group, score=score,
            reviewed=audit.get(source_identity_to_key(row), ""), **{k:v for k,v in row.items() if k != "source_path"}))


def record(tables, run, y, h, g, epoch, nmi):
    keep, drop = [np.bincount(y[g == s], minlength=40) for s in ("keep", "drop")]
    for r in purity(y, h, g):
        tables["weak_group_metrics"].append(dict(run=run, epoch=epoch, **r, conflict=np.minimum(keep, drop).sum(),
            keep_to_drop=((g == "keep") & (2*drop[y] > np.bincount(y)[y])).sum(), last5_nmi=nmi))
        tables["threshold_sensitivity"].append(dict(run=run, epoch=epoch, group=r["group"],
                                                   **{k:v for k,v in r.items() if k.startswith("gt")}))


def report(out, tables):
    from src.utils.plot import import_pyplot
    plt = import_pyplot(False)
    for name, rows in tables.items():
        save(out / (name+".csv"), rows)
    lines = ["# CH1 弱图传稳定性分析", "历史整簇审核为代理标签。纯度排除样本自身和单样本簇。",
             "|实验|平均 Keep 纯度|Drop|Mixed|45%|50%|55%|冲突 E|Keep 进入 Drop|末五轮 NMI|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    final = [r for r in tables["weak_group_metrics"] if r["epoch"] == "final"]
    for r in final:
        if r["group"] == "weak":
            rates = "|".join(f"{r[k]:.2%}" for k in ("keep","drop","mixed","gt45","gt50","gt55"))
            lines.append(f"|{r['run']}|{rates}|{r['conflict']}|{r['keep_to_drop']}|{r['last5_nmi']:.4f}|")
    fig, ax = plt.subplots(figsize=(9,4))
    for name in group_masks(np.empty(0)):
        data = [r for r in final if r["group"] == name]
        ax.plot([r["run"] for r in data], [r["keep"] for r in data], "o-", label=name)
    ax.legend()
    ax.set(ylabel="Keep purity", ylim=(0, 1.08))
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures/purity.png")
    plt.close(fig)
    if "first_divergence" in tables:
        lines.extend(["", "## 重复性与分歧定位"])
        for r in tables["first_divergence"]:
            lines.append(f"- {r['pair']} 首次差异 {r['first']}，最终 ARI {r['final_ari']:.6f}，完全一致 {r['identical']}")
        for mode in ("K0", "K1"):
            peak = max(r["changed"] for r in tables["kmeans_replay"] if r["mode"] == mode)
            lines.append(f"- {mode} 重放两两匹配后最多变化 {peak} 条。")
        peak0, peak1 = [max(r["changed"] for r in tables["kmeans_replay"] if r["mode"] == mode)
                        for mode in ("K0", "K1")]
        if peak0 and not peak1:
            lines.append("固定特征的多线程重放出现分歧，优先验证仅限制 KMeans 线程。")
        lines.extend(["", "## 质量验收"])
        for name in ("S0A", "S0B", "S1A", "S1B"):
            by_group = {r["group"]: r for r in final if r["run"] == name}
            weak = by_group["weak"]
            tests = {"总体纯度": weak["keep"] >= .9, "C30": by_group["C30"]["keep"] >= .8,
                     "C31": by_group["C31"]["keep"] >= .8, "Drop 混入": weak["drop"] <= .005,
                     "Keep 进入 Drop": weak["keep_to_drop"] == 0, "冲突": weak["conflict"] == 0,
                     "末五轮 NMI": weak["last5_nmi"] >= .935}
            tables["quality"].append(dict(run=name, passed=all(tests.values()), **tests))
            failed = "、".join(k for k, v in tests.items() if not v)
            lines.append(f"- {name} " + ("未通过 " + failed if failed else "全部通过"))
        save(out/"quality.csv", tables["quality"])
        lines.extend(["", "## 最终特征的 KNN-20 离线消融", "四次训练等权平均，同一 seed 的重复运行不能视为独立种子。"])
        data = [r for r in tables["modulation_ablation"] if r["epoch"]=="final" and r["group"]=="weak"
                and not r["cross_file"] and r["k"]==20]
        rates = np.array([np.mean([[r["keep"],r["drop"]] for r in data if r["variant"]==f"F{i}"],0)
                          for i in range(6)])
        for i, (k,d) in enumerate(rates):
            lines.append(f"- F{i} Keep {k:.2%}，Drop {d:.2%}")
        eligible = [b for i,b in ((3,.75),(4,1.)) if rates[i,0]-rates[2,0]>=.02 and rates[i,1]-rates[2,1]<=.002]
        if not tables["first_divergence"][-1]["identical"]:
            lines.append("确定性复验未通过，先定位首次分歧，暂停参数搜索。")
        elif all(r["passed"] for r in tables["quality"][-2:]):
            lines.append("S1 质量与重复性通过，建议验证 seed42、44。")
        elif eligible:
            lines.append(f"建议训练验证 β {eligible}。离线重加权无法代表重训效果。")
        else:
            lines.append("增强调制未达预设增益，优先复核 Mixed 边界。")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(out/"report.md")


def analyze(root):
    fp = _report(BASE)["dataset_fingerprint"]
    rows = ordered(BASE, fp)
    keys = list(map(source_identity_to_key, rows))
    groups, _, original = _review_sets(set(keys), fp)
    h, g = np.array([original[k] for k in keys]), np.array([groups[k] for k in keys])
    files = np.array([r["source_file"] for r in rows])
    out = root/"stability_analysis" if root else Path("outputs/CH1_AL_stability_history")
    out.mkdir(parents=True, exist_ok=True)
    tables = defaultdict(list)
    traces, near, scores = {}, {}, []
    paths = [Path("outputs/CH1_AL_K40_"+s+"_seed43") for s in HISTORY]
    if root:
        tables["kmeans_replay"] = replay_metrics(root, fp, h)
        paths += [root/(name+"_seed43") for name in RUNS]
    for path in paths:
        name = path.name.split("_")[0]
        samples = ordered(path, fp)
        if list(map(source_identity_to_key, samples)) != keys:
            raise ValueError(f"{name} 样本身份不一致")
        y = np.array([int(r["cluster_id"]) for r in samples])
        nmi = np.mean([r["reassignment_nmi"] for r in _report(path)["history"][-5:]])
        record(tables, name, y, h, g, "final", nmi)
        if name.startswith("S"):
            traces[name] = load_run(path, fp, y, tables)
    if root:
        environments = tables["execution_environment"]
        for env in environments[1:]:
            for key in ("code", "python", "torch", "cuda", "cudnn", "gpu", "numpy", "sklearn"):
                if env[key] != environments[0][key]:
                    raise ValueError(f"四组运行环境不一致 {key}")
            for key, value in environments[0]["parameters"].items():
                if key not in ("work_dir", "execution_mode") and env["parameters"].get(key) != value:
                    raise ValueError(f"四组训练配置不一致 {key}")
        for a, b in (("S0A","S0B"), ("S1A","S1B")):
            detail, summary = compare(traces[a], traces[b], a+"-"+b)
            tables["reproducibility"].extend(detail)
            tables["first_divergence"].append(summary)
        for name, trace in traces.items():
            print("离线消融", name, flush=True)
            for i, labels in enumerate(trace["assignments"], 1):
                record(tables, name, labels, h, g, i, "")
            near[name], score = ablate(name, trace, h, g, files, tables)
            scores.append(score)
        boundaries(rows, h, g, near, scores, tables)
        for result in tables["first_divergence"]:
            pair = result["pair"]
            result["min_jaccard"] = min(r["minimum"] for r in tables["neighborhood_stability"] if r["pair"] == pair)
            rates = [r["keep"] for r in tables["weak_group_metrics"] if r["epoch"] == "final"
                     and r["group"] == "weak" and r["run"] in pair.split("-")]
            result["purity_delta"] = abs(rates[0] - rates[1])
            result["identical"] &= result["min_jaccard"] == 1 and result["purity_delta"] == 0
    report(out, tables)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("preflight").add_argument("--device", default="cuda:0")
    sub.add_parser("historical")
    for action in ("analyze", "replay"):
        sub.add_parser(action).add_argument("root", type=Path)
    args = parser.parse_args()
    if args.mode == "preflight":
        preflight(args.device)
    elif args.mode == "replay":
        replay(args.root)
    else:
        with threadpool_limits(limits=2):
            analyze(getattr(args, "root", None))
