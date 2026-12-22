"""从已完成的 CH0 BYOL 实验导出离线逐簇审核材料。

Usage:
  python scripts/export_byol_review.py --run-dir outputs/CH0_BYOL_V2_test \
      --data-dir ~/dataSet/DroneRFa_stft_512_512 --layer F5 --cluster-seed 72
"""

import argparse
from collections import defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.manifold import TSNE

from scripts.eval_ch0_byol import SEEDS, verify
from src.cleaning.dataset import scan_clean_stft_h5
from src.cleaning.review import (
    _select_review_samples, source_identity_to_key, stft_sample_to_identity,
)
from src.cleaning.visualization import _plot
from src.utils.files import H5FileHandleCache, read_csv_records, write_csv
from src.utils.plot import ClusterReviewSheetPlotter, import_pyplot


def coordinates(root, layer, seed, rows, x, legacy):
    # B1 的坐标和簇号来自同一份本地对照表，按来源身份逐条校验。
    old = root / "b1_evaluation/visuals/BYOL_coords.csv"
    if legacy and old.exists():
        records = read_csv_records(old)
        keys = (layer + "_x", layer + "_y")
    else:
        cached = sorted((root / "review").glob(f"{layer}_seed*/tsne_coordinates.csv"))
        if not cached:
            return TSNE(init="pca", learning_rate="auto", random_state=43,
                        perplexity=30, max_iter=1000).fit_transform(x)
        records = read_csv_records(cached[0])
        keys = ("tsne_x", "tsne_y")
    for i, (r, sample) in enumerate(zip(records, rows, strict=True)):
        if int(r["sample_index"]) != i or source_identity_to_key(r) != source_identity_to_key(sample):
            raise ValueError(f"t-SNE 样本错位 {i}")
        if keys[0] != "tsne_x" and int(r[f"{layer}_{seed}_cluster"]) != sample["cluster_id"]:
            raise ValueError(f"B1 簇号错位 {i}")
    return np.array([[float(r[k]) for k in keys] for r in records])


def highlight(path, xy, mask, selected, title):
    plt = import_pyplot(show=False)
    fig, ax = plt.subplots(figsize=(10, 7))
    try:
        fig.subplots_adjust(right=.78)
        ax.scatter(*xy.T, s=5, c="#d8dee5", linewidths=0)
        ax.scatter(*xy[mask].T, s=13, c="#1769be", linewidths=0)
        ax.set(xlabel="t-SNE 1", ylabel="t-SNE 2", title=title)
        ax.set_autoscale_on(False)
        styles = {"center": ("*", "#00804c"), "boundary": ("^", "#d5263b"),
                  "random": ("s", "#ec8c00")}
        # 代表点可能非常密集，按纵坐标排序后将编号引到图外。
        for j, (i, role, display) in enumerate(sorted(selected, key=lambda p: xy[p[0], 1])):
            marker, color = styles[role]
            ax.scatter(*xy[i], s=85, marker=marker, color=color, edgecolors="white", linewidths=.6, zorder=4)
            ax.annotate(f"{display}  {role}", xy[i], xytext=(1.02, (j+.5)/len(selected)),
                        textcoords="axes fraction", va="center", color=color, fontsize=9,
                        arrowprops=dict(arrowstyle="-", relpos=(0, .5), color=color, alpha=.65, lw=.8))
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)


def render(out, samples, rows, labels, distance, xy, title, seed):
    for folder in ("cluster_review_sheets", "cluster_tsne"):
        (out / folder).mkdir()
    coords = [dict(r, tsne_x=a, tsne_y=b) for r, (a, b) in zip(rows, xy, strict=True)]
    _plot(out / "tsne_clusters.png", coords, "cluster_id", title, len(rows))
    _plot(out / "tsne_original_labels.png", coords, "original_label", title + " | Original labels", len(rows))
    chosen = defaultdict(list)
    reviews, clusters = [], []
    for n, (i, role) in enumerate(_select_review_samples(labels, distance, {}, {}, seed=seed), 1):
        display = f"S{n:06d}"
        chosen[labels[i]].append((i, role, display))
        reviews.append(dict(rows[i], display_id=display, review_role=role, manual_label="", confirmed="false"))
    html = ['<!doctype html><meta charset="utf-8"><title>' + title + '</title>',
            '<style>body{font:16px system-ui;margin:3%;background:#f2f5fa;color:#173351}'
            'img{width:49%;vertical-align:middle}a{color:#175693}</style>',
            f'<h1>{title}</h1><a href="tsne_clusters.png">全局分簇</a> · '
            '<a href="tsne_original_labels.png">原始类别</a><p>',
            " ".join(f'<a href="#c{c}">{c:02}</a>' for c in sorted(chosen))]
    with H5FileHandleCache(rdcc_nbytes=0, max_files=32) as cache, ClusterReviewSheetPlotter() as plot:
        for cid, selected in sorted(chosen.items()):
            mask = labels == cid
            size = int(mask.sum())
            name = f"cluster_{cid:02}_n{size}.png"
            sheet, scatter = "cluster_review_sheets/" + name, "cluster_tsne/" + name
            roles = defaultdict(list)
            for i, role, display in selected:
                sample = samples[i]
                raw = cache.get(sample.path)["stft"][sample.row_idx, 0]
                roles[role].append((raw, display, distance[i]))
            plot.save(cid, size, distance[mask], roles, out / sheet)
            heading = f"Cluster {cid:02} | N={size} ({size/len(rows):.2%})"
            highlight(out / scatter, xy, mask, selected, title + " | " + heading)
            clusters.append(dict(cluster_id=cid, cluster_size=size, sheet_path=sheet, tsne_path=scatter,
                                 decision="quarantine", confirmed="false", mixed="false", review_note=""))
            html.append(f'<h2 id="c{cid}">{heading} <a href="#">↑</a></h2>')
            for path in (sheet, scatter):
                html.append(f'<a href="{path}"><img loading="lazy" src="{path}" alt="{path}"></a>')
    for name, data in (("assignments", rows), ("tsne_coordinates", coords),
                       ("sample_review", reviews), ("cluster_review", clusters)):
        write_csv(out / f"{name}.csv", data, data[0].keys())
    (out / "index.html").write_text("\n".join(html), encoding="utf-8")


def export(root, data_dir, layer, seed):
    config = verify(root)
    legacy = config["algorithm"] == "byol_v1"
    if not legacy and (config["algorithm"] != "byol_v2" or layer != "F5"):
        raise ValueError("V2 仅支持 F5")
    dest = root / "review" / f"{layer}_seed{seed}"
    if dest.exists():
        raise FileExistsError(f"保护已有审核结果 {dest}")
    rows = read_csv_records(root / "samples.csv")
    samples = [s for s in scan_clean_stft_h5(data_dir, labels=range(1, 17))
               if s.rf_channel == 0 and 1 <= s.label <= 16]
    for i, (s, r) in enumerate(zip(samples, rows, strict=True)):
        if source_identity_to_key(stft_sample_to_identity(s)) != source_identity_to_key(r):
            raise ValueError(f"H5 样本错位 {i}")
    b1 = legacy and layer != "F7"
    folder = root / "b1_evaluation" if b1 else root
    with np.load(folder / "clusters/B0.npz") as clusters:
        labels = clusters[f"{layer}_{seed}" if b1 else str(seed)]
    with np.load(root / "features/B0.npz") as features:
        x = features[layer].astype(np.float32)
    if (len(rows) != 7815 or labels.shape != (len(rows),) or labels.dtype.kind not in "iu"
            or not np.array_equal(np.unique(labels), np.arange(60))
            or x.shape != (len(rows), {"F5": 320, "F6": 128, "F7": 384}[layer])):
        raise ValueError("特征或簇号不完整")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("特征无效")
    x /= norms
    centers = np.stack([x[labels == c].mean(0) for c in range(60)])
    distance = np.linalg.norm(x - centers[labels], axis=1)
    for i, r in enumerate(rows):
        r.update(sample_index=i, cluster_id=int(labels[i]), centroid_distance=float(distance[i]))
    xy = coordinates(root, layer, seed, rows, x, legacy)
    if not np.isfinite(xy).all():
        raise ValueError("t-SNE 坐标无效")
    dest.parent.mkdir(exist_ok=True)
    title = f"BYOL {'V1' if legacy else 'V2'} | {layer} | Seed {seed}"
    with TemporaryDirectory(dir=dest.parent) as tmp:
        render(Path(tmp), samples, rows, labels, distance, xy, title, seed)
        Path(tmp).rename(dest)
    print(dest / "index.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--layer", choices=("F5", "F6", "F7"), default="F5")
    parser.add_argument("--cluster-seed", choices=SEEDS, type=int, default=72)
    args = parser.parse_args()
    export(args.run_dir, args.data_dir, args.layer, args.cluster_seed)
