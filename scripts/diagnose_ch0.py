"""CH0 困难样本诊断。只读冻结组和球面组，在服务器重新编码，不训练。

Usage:
  python scripts/diagnose_ch0.py --data-dir /mnt/ssd/wurixin/DroneRFa_stft_512_512 --device cuda:0 --root outputs/CH0_C0
"""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

import h5py
import numpy as np
from sklearn.metrics import adjusted_rand_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import eval_ch0_freeze as freeze
from scripts.eval_ch0_spherical import FROZEN, _video_pairs
from scripts.eval_ch0_variants import SPHERICAL, _hard_pairs
from src.cleaning import clustering as c
from src.cleaning.dataset import preload_pooled_stft, scan_clean_stft_h5
from src.cleaning.manifest import SOURCE_IDENTITY_FIELDS
from src.cleaning.review import compute_dataset_fingerprint, source_identity_to_key, stft_sample_to_identity
from src.cleaning.signal_features import extract_features, load_model
from src.models import StftCNN
from src.utils.files import read_csv_records, write_csv
from src.utils.plot import StftReviewPlotter


SEEDS = (42, 43, 44)
FITS = {"l2": c._fit_l2_kmeans, "spherical": c._fit_spherical_kmeans}


def _history(original, labels, risk, baseline):
    runs = {}
    for seed, mode in product(SEEDS, FITS):
        directory = FROZEN / f"frozen_seed{seed}" if mode == "l2" else SPHERICAL / f"spherical_seed{seed}"
        if freeze._report(directory)["parameters"].get("kmeans_mode", "l2") != mode:
            raise ValueError(f"{directory} 聚类模式不匹配")
        _, vector, _ = freeze._metrics(directory, "frozen", seed, baseline, original, labels, risk)
        runs[mode, seed] = directory, dict(zip(original, vector))
    return runs


def _save_samples(root, hard, samples, labels, original):
    mapping = read_csv_records(freeze.PROBE / "probe_labels/private/mapping.csv")
    train_keys = {source_identity_to_key(r) for r in mapping if r["split"] == "train"}
    rows = []
    with StftReviewPlotter() as plotter:
        for key in hard:
            sample = samples[key]
            name = f"{key[0]}_row{key[1]}"
            with h5py.File(sample.path, "r") as h5:
                plotter.save(h5["stft"][sample.row_idx, 0], root / "hard_sample_sheets" / f"{name}.png", title=name)
            rows.append({**dict(zip(SOURCE_IDENTITY_FIELDS, key)), "label": labels[key],
                         "history_cluster": original[key], "probe_train": int(key in train_keys)})
    write_csv(root / "hard_samples.csv", rows, rows[0].keys())


def _layers(model, dev, device):
    batches = defaultdict(list)
    for batch in dev.split(64):
        for layer, features in extract_features(model, batch.to(device)).items():
            batches[layer].append(features.cpu().numpy())
    return {name: np.concatenate(chunks) for name, chunks in batches.items()}


def _separation(features, classes, selected):
    # 仅以 273 条开发样本为参考，每层排除自身后分别取同类和异类最近 5 条。
    norms = np.linalg.norm(features, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("层特征非有限或为零，余弦距离无定义")
    z = features / norms[:, None]
    distances = np.clip(1 - z[selected] @ z.T, 0, 2)
    distances[np.arange(len(selected)), selected] = np.inf
    for idx, row in zip(selected, distances):
        order = np.argsort(row, kind="stable")
        same = classes[order] == classes[idx]
        within = float(row[order[same][:5]].mean())
        across = float(row[order[~same][:5]].mean())
        yield {"same5": within, "other5": across, "margin": across - within,
               "purity5": float(same[:5].mean())}


def _branches(f7, pairs, fused_dim):
    # F7 已包含 β 和整体 L2 归一化，按维拆分后无需二次加权。
    for v, o in pairs:
        square = np.square(f7[v] - f7[o], dtype=np.float64)
        yield {"fused_d2": square[:fused_dim].sum(), "mod_d2": square[fused_dim:].sum(),
               "total_d2": square.sum()}


def _cross(embeddings, keys, original, labels, pairs, historical, mode, seed):
    saved, _ = freeze._quality(historical, labels)
    for export, fit in FITS.items():
        _, _, vector, _ = fit(embeddings, n_clusters=60, seed=seed + 30)
        assign = dict(zip(keys, vector.tolist()))
        quality, _ = freeze._quality(assign, labels)
        row = dict(encoder=mode, export=export, seed=seed, **quality, **_video_pairs(assign, original, labels),
                   hard_X=sum(assign[v] == assign[o] for v, o in pairs),
                   historical_ari=None, delta_E=None, delta_X=None)
        if mode == export:
            row.update(historical_ari=adjusted_rand_score([historical[k] for k in keys], vector),
                       delta_E=quality["E"] - saved["E"], delta_X=quality["cross_pairs"] - saved["cross_pairs"])
        yield row


def _report(rows, layers, fingerprint):
    lines = ["# CH0 冻结原型交叉诊断", "", f"数据指纹 `{fingerprint}`", "",
             "每个编码器复用同一份干净特征做两种最终聚类。固定编码器比较导出方法，固定导出方法比较训练差异。",
             "E 是簇内少数类数，X 是异类同簇对数，困难 X 只计固定的 19 × 5 对。以下均为三种子合计。", "",
             "| 编码器 | 导出 | E | X | 困难 X | VV | C46 | 其余 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for mode, export in product(FITS, repeat=2):
        group = [r for r in rows if r["encoder"] == mode and r["export"] == export]
        cells = [sum(r[k] for r in group) for k in ("E", "cross_pairs", "hard_X", "VV", "VV46", "VV_rest")]
        lines.append(f"| {mode} | {export} | " + " | ".join(map(str, cells)) + " |")
    diag = [r for r in rows if r["encoder"] == r["export"]]
    lines += ["", "## 对角线与历史 CSV 的复现检查", "",
              "| 编码器 | seed | 全量 ARI | ΔE | ΔX |", "|---|---:|---:|---:|---:|"]
    for r in diag:
        lines.append(f"| {r['encoder']} | {r['seed']} | {r['historical_ari']:.6f} | {r['delta_E']} | {r['delta_X']} |")
    if any(r["historical_ari"] != 1 for r in diag):
        lines += ["", "**存在复现偏差。仅比较本次重算的四格结果，不能混用历史导出。**"]
    lines += ["", "## 困难样本分层诊断", "",
              "每层按编码器合并三个种子。间隔为异类与同类各五个最近邻的平均余弦距离之差，正值表示同类更近。",
              "参考集为排除 47 条探针测试样本后的 273 条开发样本。困难子集由历史球面结果选定，仅用于诊断。", "",
              "| 编码器 | 层 | 平均间隔 | 近邻纯度 |", "|---|---|---:|---:|"]
    for mode, layer in product(FITS, sorted({r["layer"] for r in layers})):
        group = [r for r in layers if r["encoder"] == mode and r["layer"] == layer]
        lines.append(f"| {mode} | {layer} | {np.mean([r['margin'] for r in group]):.4f} | "
                     f"{np.mean([r['purity5'] for r in group]):.2%} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    root, device = args.root, torch.device(args.device)
    original, labels, _, risk = freeze._reference()
    baseline = freeze._report(freeze.BASELINE)
    runs = _history(original, labels, risk, baseline)
    pairs = sorted(_hard_pairs(original, labels))
    hard = sorted({key for pair in pairs for key in pair})
    samples = [s for s in scan_clean_stft_h5(args.data_dir, labels=range(1, 17)) if s.rf_channel == 0]
    keys = [source_identity_to_key(stft_sample_to_identity(s)) for s in samples]
    fingerprint, _ = compute_dataset_fingerprint(samples, input_size=StftCNN.input_size)
    if fingerprint != baseline["dataset_fingerprint"] or keys != list(original):
        raise ValueError("CH0 源数据指纹或样本顺序与基线不符")
    _save_samples(root, hard, dict(zip(keys, samples)), labels, original)

    inputs = preload_pooled_stft(samples, output_size=StftCNN.input_size)
    indices = {k: i for i, k in enumerate(keys)}
    dev = inputs[[indices[k] for k in labels]]
    classes = np.array(list(labels.values()))
    positions = {k: i for i, k in enumerate(labels)}
    selected = [positions[k] for k in hard]
    pair_indices = [(positions[v], positions[o]) for v, o in pairs]
    cross, layers, branches = [], [], []
    if device.type == "cuda":
        c._enable_cuda_tf32()
        torch.backends.cudnn.benchmark = True
    for (mode, seed), (directory, historical) in runs.items():
        print(f"诊断 {directory}", flush=True)
        model = load_model(directory / "deepcluster.pt", device)
        # 交叉聚类沿用训练时的 AMP 编码，逐层 hook 单独用 eager 前向。
        with c.stft_embedding_encoder(model, device=device, batch_size=64, use_amp=True) as encode:
            embeddings = encode(inputs)
        cross.extend(_cross(embeddings, keys, original, labels, pairs, historical, mode, seed))
        features = _layers(model, dev, device)
        for layer, values in features.items():
            for key, stats in zip(hard, _separation(values, classes, selected)):
                layers.append(dict(encoder=mode, seed=seed, layer=layer, label=labels[key],
                                   **dict(zip(SOURCE_IDENTITY_FIELDS, key)), **stats))
        for (v, o), stats in zip(pairs, _branches(features["F7"], pair_indices, model.fused_embedding_dim)):
            branches.append(dict(encoder=mode, seed=seed, video_file=v[0], video_row=v[1],
                                 other_file=o[0], other_row=o[1], **stats))
    for name, rows in (("cross_clustering", cross), ("layer_separation", layers), ("branch_distance", branches)):
        write_csv(root / f"{name}.csv", rows, rows[0].keys())
    report = _report(cross, layers, fingerprint)
    (root / "diagnosis.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
