"""本地读取服务器导出的特征和簇号，评价 CH0 清洗收益。

Usage:
  ~/venv-3.12/bin/python scripts/eval_ch0_byol.py --run-dir outputs/CH0_BYOL_V2_seed43_时间戳
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

from src.cleaning.review import source_identity_to_key
from src.cleaning.ssl_pretrain import effective_rank
from src.utils.files import compute_file_sha256, read_csv_records, write_csv


DIAG = Path("outputs/D2_D3_diagnostics")
USABLE = DIAG / "reviewed/usable.csv"
E5 = DIAG / "stage5_e5/evaluation_20261221_102709/reviewed.csv"
SEEDS = (72, 73, 74)
GROUPS = ("R0", "A0", "B0")
LAYERS = ("F2", "F3", "F3_gain", "F4", "F5", "F6", "F7")


def verify(root):
    path = root / "experiment.json"
    if not (root / "DONE").is_file() or (root / "DONE").read_text().strip() != compute_file_sha256(path):
        raise ValueError("实验未完成或 experiment.json 已改变")
    config = json.loads(path.read_text())
    if tuple(config["cluster_seeds"]) != SEEDS or config["k"] != 60 or config["n_init"] != 10:
        raise ValueError("聚类配置与 CH0 验证协议不符")
    if config["algorithm"] == "byol_v2":
        if (config["representation_layer"] != "F5" or config["feature_dim"] != 320
                or config["cluster_layers"] != {"A0_F7": "F7", "A0": "F5", "R0": "F5", "B0": "F5"}):
            raise ValueError("V2 特征配置不匹配")
    elif config["algorithm"] != "byol_v1":
        raise ValueError("未知 BYOL 版本")
    for name, digest in config["sha256"].items():
        if compute_file_sha256(root / name) != digest:
            raise ValueError(f"文件校验失败 {name}")
    return config


def align(samples, usable, e5):
    index = {source_identity_to_key(r): i for i, r in enumerate(samples)}
    if len(index) != len(samples):
        raise ValueError("重复样本身份")
    rows = {split: [r for r in usable if r["split"] == split] for split in ("train", "test")}
    rows.update({group: [r for r in e5 if r["cohort"] == group] for group in ("primary", "challenge")})
    if [len(v) for v in rows.values()] != [133, 47, 140, 56]:
        raise ValueError("诊断集分组数量不一致")
    ids = {key: np.array([index[source_identity_to_key(r)] for r in group]) for key, group in rows.items()}
    if len(np.unique(np.concatenate(list(ids.values())))) != 376:
        raise ValueError("诊断样本重叠")
    train_files = {r["source_file"] for r in rows["train"]}
    if any(r["source_file"] in train_files for g in ("test", "primary", "challenge") for r in rows[g]):
        raise ValueError("训练与评价源文件重叠")
    if any(r["signal_class"] not in ("P1", "P2", "N1", "N2") for r in usable + e5):
        raise ValueError("未知审核类别")
    return ids, rows


def positive(rows):
    return np.array([r["signal_class"] in ("P1", "P2") for r in rows])


def probes(name, features, ids, rows, layers=LAYERS):
    y, truth = positive(rows["train"]), positive(rows["test"])
    p2 = np.array([r["signal_class"] == "P2" for r in rows["test"]])
    wifi = np.array([r["wifi"] == "1" for r in rows["test"]]) & ~truth
    for layer in layers:
        x = features[layer]
        train = normalize(x[ids["train"]].astype(float))
        test = normalize(x[ids["test"]].astype(float))
        rank = effective_rank(x[ids["train"]])
        for kind, clf in (("linear", LogisticRegression(class_weight="balanced", max_iter=1000)),
                          ("knn", KNeighborsClassifier(n_neighbors=5, metric="cosine"))):
            pred = clf.fit(train, y).predict_proba(test)[:, 1] >= 0.5
            yield dict(model=name, layer=layer, probe=kind, rank=rank,
                       ba=balanced_accuracy_score(truth, pred), p2_hits=pred[p2].sum(),
                       p2_total=p2.sum(), wifi_fp=pred[wifi].sum(), wifi_total=wifi.sum())


def vote(name, seed, labels, ids, rows):
    # 仅训练标签参与投票，无票和平票都进入待审。
    votes = np.zeros(60, dtype=int)
    np.add.at(votes, labels[ids["train"]], np.where(positive(rows["train"]), 1, -1))
    metrics, cases = [], []
    for cohort in ("primary", "challenge"):
        truth = positive(rows[cohort])
        clusters = labels[ids[cohort]]
        scores = votes[clusters]
        drop = (scores < 0) & truth
        keep = (scores > 0) & ~truth
        review = scores == 0
        metrics.append(dict(model=name, seed=seed, cohort=cohort, correct=(~(drop | keep | review)).sum(),
                            false_drop=drop.sum(), false_keep=keep.sum(), review=review.sum()))
        for row, cid, score in zip(rows[cohort], clusters, scores, strict=True):
            cases.append(dict(model=name, seed=seed, cohort=cohort, blind_id=row["blind_id"],
                              signal_class=row["signal_class"], cluster=cid, vote_margin=score,
                              decision="keep" if score > 0 else "drop" if score < 0 else "review"))
    return metrics, cases


def verdict(metrics, baseline="A0"):
    # 同种子配对，主组前三项、挑战组两项均为越低越好。
    def values(name, seed):
        pair = {r["cohort"]: r for r in metrics if r["model"] == name and r["seed"] == seed}
        return np.array([pair[g][k] for g in ("primary", "challenge")
                         for k in ("false_drop", "false_keep", "review") if g == "primary" or k != "review"])

    wins, blocked = [], []
    for seed in SEEDS:
        random, al, byol = (values(name, seed) for name in ("R0", baseline, "B0"))
        if np.all(byol <= al) and np.any(byol[:3] < al[:3]):
            if np.all(random <= byol):
                blocked.append(seed)
            else:
                wins.append(seed)
    if len(wins) >= 2:
        conclusion = "清洗收益初步成立，建议增加训练种子复验。"
    elif len(wins + blocked) >= 2:
        conclusion = "相对 AL 有改善，但随机骨干已持平或更好，无法确认自监督训练收益。"
    else:
        conclusion = "未达到清洗收益判据。"
    return f"{conclusion} 通过种子 {wins}，受随机对照限制的种子 {blocked}。"


def report(config, metrics, probe_rows, stability, history):
    v2 = config["algorithm"] == "byol_v2"
    conclusion = verdict(metrics)
    if v2:
        conclusion = ("V2 对 AL F7 业务基准，" + verdict(metrics, "A0_F7")
                      + "\n\nV2 对 AL F5 同层对照，" + conclusion
                      + "\n\nA0_F7 使用 F7，其余三组使用 F5。")
    lines = ["# CH0 BYOL 清洗验证", "", conclusion, "",
             f"训练 seed={config['seed']}，{config['epochs']} 轮。R0 随机骨干，A0 当前 AL，B0 BYOL。",
             "仅用 133 个训练标签多数票，平票或空票待审。E5 评价为清洗代理指标，不能证明未见环境泛化。",
             "", "## E5 逐种子对照", "", "|模型|种子|组别|正确|误丢|误保|待审|", "|---|---|---|---|---|---|---|"]
    for r in metrics:
        lines.append("|{model}|{seed}|{cohort}|{correct}|{false_drop}|{false_keep}|{review}|".format(**r))
    lines += ["", "## 聚类稳定性" if v2 else "## F7 聚类稳定性", ""]
    for name in config.get("cluster_layers", GROUPS):
        ari = [r["ari"] for r in stability if r["model"] == name]
        lines.append(f"- {name} 跨种子 ARI {min(ari):.4f}–{max(ari):.4f}")
    lines += ["", "## 冻结探针", ""]
    if not v2:
        f6 = min(r["ba"] for r in probe_rows if r["model"] == "B0" and r["layer"] == "F6")
        middle = min(r["ba"] for r in probe_rows if r["model"] == "B0" and r["layer"] in ("F4", "F5", "F7"))
        lines += [f"B0 F6 双探针最低平衡准确率 {f6:.2%}，{'达到' if f6 >= .95 else '未达到'} 95% 恢复门槛。",
                  f"B0 F4/F5/F7 最低平衡准确率 {middle:.2%}，{'达到' if middle >= 29/30 else '未达到'} 96.67% 参考值。"]
    lines += ["", "|模型|层|探针|平衡准确率|有效秩|P2 命中|Wi-Fi 误报|", "|---|---|---|---|---|---|---|"]
    for r in probe_rows:
        lines.append(("|{model}|{layer}|{probe}|{ba:.2%}|{rank:.2f}|{p2_hits}/{p2_total}|"
                      "{wifi_fp}/{wifi_total}|").format(**r))
    ranks = ("F5",) if v2 else ("F5", "F6", "F7")
    lines += ["", "## 训练健康度", "", "相似度和标准差来自目标投影，秩来自固定无标签子集。",
              "", "|轮次|损失|正对|随机对|标准差|" + "".join(f"{k} 秩|" for k in ranks),
              "|" + "---|" * (5 + len(ranks))]
    for h in history:
        if h["rank_F5"] or h in (history[0], history[-1]):
            lines.append(f"|{h['epoch']}|" + "|".join(f"{float(h[k]):.4f}" if h[k] else "—" for k in
                         ("byol_loss", "pos_cos_sim", "rand_cos_sim", "feat_std_mean",
                          *(f"rank_{layer}" for layer in ranks))) + "|")
    return "\n".join(lines) + "\n"


def evaluate(root):
    config = verify(root)
    samples = read_csv_records(root / "samples.csv")
    if len(samples) != 7815:
        raise ValueError("CH0 样本数量不符")
    ids, rows = align(samples, read_csv_records(USABLE), read_csv_records(E5))
    metrics, cases, probe_rows, stability = [], [], [], []
    v2 = config["algorithm"] == "byol_v2"
    for name in GROUPS:
        with np.load(root / "features" / f"{name}.npz") as features:
            probe_rows.extend(probes(name, features, ids, rows, LAYERS[:-2] if v2 else LAYERS))
    for name in config.get("cluster_layers", GROUPS):
        with np.load(root / "clusters" / f"{name}.npz") as clusters:
            for seed in SEEDS:
                labels = clusters[str(seed)]
                if labels.shape != (len(samples),) or not np.array_equal(np.unique(labels), np.arange(60)):
                    raise ValueError(f"无效簇分配 {name} {seed}")
                result, details = vote(name, seed, labels, ids, rows)
                metrics.extend(result)
                cases.extend(details)
            for a, b in itertools.combinations(SEEDS, 2):
                stability.append(dict(model=name, seed_a=a, seed_b=b,
                                      ari=adjusted_rand_score(clusters[str(a)], clusters[str(b)])))
    out = root / "evaluation"
    summary = report(config, metrics, probe_rows, stability, read_csv_records(root / "training_metrics.csv"))
    if v2:
        summary += "\n## V1 挑战组重点样本\n\n"
        for case in cases:
            if case["model"] == "B0" and case["blind_id"] in ("Beac7d3bf2bcf1cf4", "B127d603768b8879b"):
                summary += "- {blind_id} {signal_class} seed={seed} 簇 {cluster} {decision}\n".format(**case)
    for filename, records in (("probe_metrics", probe_rows), ("cluster_metrics", metrics),
                              ("cluster_cases", cases), ("stability", stability)):
        write_csv(out / f"{filename}.csv", records, records[0].keys())
    (out / "report.md").write_text(summary, encoding="utf-8")
    print(verdict(metrics, "A0_F7" if v2 else "A0"), out / "report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    evaluate(parser.parse_args().run_dir)
