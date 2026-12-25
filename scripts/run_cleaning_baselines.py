"""仓库根目录运行 PYTHONUNBUFFERED=1 python -m scripts.run_cleaning_baselines
可设置 DATA_DIR、DEVICE。依次训练 CH0 B0、离线 S2 重聚类、训练 CH1 A1。
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from sklearn.cluster import KMeans
import torch
from torch.nn.functional import normalize

from scripts import train_stft_deepcluster as train
from src.cleaning.clustering import apply_background_transform_numpy, fit_background_transform
from src.cleaning.signal_features import load_model
from src.utils.files import read_csv_records, write_json


def training_args(root, channel):
    common = [
        "--data-dir", os.getenv("DATA_DIR", "/mnt/ssd/wurixin/DroneRFa_stft_512_512"),
        "--rf-channels", str(channel), "--labels", *map(str, range(1, 17)),
        "--device", os.getenv("DEVICE", "cuda:0"), "--amp", "--batch-size", "64",
        "--encode-batch-size", "64", "--epochs", "30", "--inner-epochs", "3", "--seed", "43",
        "--learning-rate", "1e-4", "--cosine-scale", "10", "--mod-tau", "0.15",
        "--stft-time-topk", "4", "--periodicity-target", "modulation", "--periodicity-alpha", "1",
        "--augment-time-roll", "--augment-noise-std", "0.01", "--augment-time-mask-prob", "0",
        "--label-smoothing", "0", "--warmup-epochs", "0", "--bg-suppression-mode", "none",
        "--cluster-sampling-policy", "replacement",
    ]
    if channel == 0:
        return common + [
            "--work-dir", str(root / "CH0_B0"), "--n-clusters", "60",
            "--cluster-sampling", "inverse-sqrt", "--head-lr-scale", "0", "--mod-embedding-beta", "0.5",
        ]
    return common + [
        "--work-dir", str(root / "CH1_A1"), "--n-clusters", "40", "--cluster-sampling", "power",
        "--cluster-sampling-alpha", "0.75", "--head-lr-scale", "5", "--mod-embedding-beta", "0",
        "--execution-mode", "deterministic", "--save-stability-trace",
    ]


@torch.inference_mode()
def encode(model, samples, device):
    tensors = train.preload_pooled_stft(samples, output_size=model.input_size)
    return torch.cat([
        normalize(model(batch.to(device)).float(), dim=1).cpu() for batch in tensors.split(64)
    ]).numpy()


def refit(uav, bg):
    transform = fit_background_transform(bg, mode="whiten", whiten_eta=0.60)
    features = apply_background_transform_numpy(uav, transform)
    km = KMeans(n_clusters=60, random_state=73, n_init=10).fit(features)
    distances = np.linalg.norm(features - km.cluster_centers_[km.labels_], axis=1)
    return transform, features, km, distances


def offline_s2(args, samples, background, work):
    base = Path(args.work_dir)
    report = json.loads((base / "training_report.json").read_text())
    fingerprint, _ = train.compute_dataset_fingerprint(samples, input_size=train.StftCNN.input_size)
    if fingerprint != report["dataset_fingerprint"]:
        raise ValueError("CH0 候选数据与 B0 训练指纹不一致")
    model = load_model(base / "deepcluster.pt", args.device)
    transform, features, km, distances = refit(
        encode(model, samples, args.device), encode(model, background, args.device)
    )
    work.mkdir()
    # 保留原始 B0 编码器及训练统计，S2 的白化参数和最终中心单独保存。
    shutil.copyfile(base / "deepcluster.pt", work / "deepcluster.pt")
    np.savez(work / "refit.npz", mean=transform.mean, whitening=transform.whitening_matrix,
             centers=km.cluster_centers_)
    report["review_refit"] = {
        "entry": "B0_off_S2", "eta": 0.60, "seed": 73, "n_init": 10, "k": 60,
        "transform": "refit.npz", "bg_sample_count": len(background),
        "cluster_counts": np.bincount(km.labels_, minlength=60).tolist(),
    }
    result = SimpleNamespace(assignments=km.labels_, distances=distances)
    report["review"] = train.write_deepcluster_review(work, samples, result, fingerprint=fingerprint, seed=43)
    rows = read_csv_records(work / "deepcluster_assignments.csv")
    report["tsne"] = train.write_deepcluster_tsne(work, features, rows, seed=43)
    write_json(work / "training_report.json", report)


def verify(work, k):
    rows = read_csv_records(work / "deepcluster_assignments.csv")
    clusters = read_csv_records(work / "cluster_review.csv")
    if (len(rows) != 7815 or len({row["cluster_id"] for row in rows}) != k
            or len(clusters) != k or len(list((work / "cluster_review_sheets").glob("*.png"))) != k
            or not read_csv_records(work / "sample_review.csv")):
        raise RuntimeError(f"审核材料不完整，请检查 {work}")
    print(f"审核目录 {work}，共 {len(rows)} 条，{k} 簇")


def main():
    Path("outputs").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="S2_A1_seed43_", dir="outputs"))
    print(f"结果目录 {root}", flush=True)
    ch0, ch1 = (training_args(root, ch) for ch in (0, 1))
    args = train.parse_args(ch0)
    device = torch.device(args.device)
    if device.type == "cuda":
        print(torch.cuda.get_device_name(device))
    samples = train._select_samples(args)
    background = train._select_bg_samples(args, samples[0].path)
    counts = (len(samples), len(train._select_samples(train.parse_args(ch1))),
              len(background), len({s.path for s in background}))
    if counts != (7815, 7815, 230, 16):
        raise ValueError(f"CH0、CH1、CH0 背景、背景文件数量与基线不符，实际为 {counts}")

    command = [sys.executable, "-u", "scripts/train_stft_deepcluster.py"]
    subprocess.run(command + ch0, check=True)
    print("CH0 B0 完成，开始离线 S2")
    offline_s2(args, samples, background, root / "CH0_S2")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    verify(root / "CH0_S2", 60)

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    subprocess.run(command + ch1, env=env, check=True)
    verify(root / "CH1_A1", 40)
    (root / "DONE").touch()
    print(f"全部完成 {root}/DONE")


if __name__ == "__main__":
    main()
