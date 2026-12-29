"""依次训练 CH0 B0、离线 S2 重聚类、训练 CH1 A1。

在仓库根目录运行：
  DATA_DIR=/path/to/stft_h5 DEVICE=cuda:0 python -u -m scripts.run_deepcluster_baselines
"""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from src.cleaning.dataset import scan_clean_stft_h5, select_bg_samples
from src.cleaning.refit import S2_CLUSTERS, offline_s2
from src.data.labels import UAV_LABELS
from src.utils.files import read_csv_records

DATA_DIR = os.getenv("DATA_DIR", "/mnt/ssd/wurixin/DroneRFa_stft_512_512")
DEVICE = os.getenv("DEVICE", "cuda:0")
A1_CLUSTERS = 40


def training_args(root, channel):
    common = [
        "--data-dir", DATA_DIR, "--rf-channels", str(channel), "--labels", *map(str, UAV_LABELS),
        "--device", DEVICE, "--amp", "--batch-size", "64",
        "--encode-batch-size", "64", "--epochs", "30", "--inner-epochs", "3", "--seed", "43",
        "--learning-rate", "1e-4", "--cosine-scale", "10", "--mod-tau", "0.15",
        "--stft-time-topk", "4", "--periodicity-target", "modulation", "--periodicity-alpha", "1",
        "--augment-time-roll", "--augment-noise-std", "0.01",
    ]
    if channel == 0:
        return common + [
            "--work-dir", str(root / "CH0_B0"), "--n-clusters", str(S2_CLUSTERS),
            "--cluster-sampling", "inverse-sqrt", "--head-lr-scale", "0", "--mod-embedding-beta", "0.5",
        ]
    return common + [
        "--work-dir", str(root / "CH1_A1"), "--n-clusters", str(A1_CLUSTERS), "--cluster-sampling", "power",
        "--cluster-sampling-alpha", "0.75", "--head-lr-scale", "5", "--mod-embedding-beta", "0",
        "--execution-mode", "deterministic", "--save-stability-trace",
    ]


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
    device = torch.device(DEVICE)
    if device.type == "cuda":
        print(torch.cuda.get_device_name(device))
    # 预检共用一次索引扫描，保留 CH0 的原始顺序供离线 S2 核验。
    candidates = scan_clean_stft_h5(DATA_DIR, labels=UAV_LABELS)
    samples = [s for s in candidates if s.rf_channel == 0]
    ch1_count = len(candidates) - len(samples)
    if len(samples) < S2_CLUSTERS or ch1_count < A1_CLUSTERS:
        raise ValueError("Selected samples must cover n-clusters")
    background = select_bg_samples(DATA_DIR, rf_channel=0, uav_reference_path=samples[0].path)
    counts = (len(samples), ch1_count, len(background), len({s.path for s in background}))
    if counts != (7815, 7815, 230, 16):
        raise ValueError(f"CH0、CH1、CH0 背景、背景文件数量与基线不符，实际为 {counts}")

    command = [sys.executable, "-u", "scripts/train_stft_deepcluster.py"]
    subprocess.run(command + ch0, check=True)
    print("CH0 B0 完成，开始离线 S2")
    offline_s2(root / "CH0_B0", samples, background, root / "CH0_S2", device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    verify(root / "CH0_S2", S2_CLUSTERS)

    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               BLIS_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    subprocess.run(command + ch1, env=env, check=True)
    verify(root / "CH1_A1", A1_CLUSTERS)
    (root / "DONE").touch()
    print(f"全部完成 {root}/DONE")


if __name__ == "__main__":
    main()
