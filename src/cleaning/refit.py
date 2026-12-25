"""CH0 离线 S2：使用 T0000 的收缩协方差白化 B0 特征，再独立重聚类。"""

from collections.abc import Sequence
import json
from pathlib import Path
import shutil

import numpy as np
from sklearn.cluster import KMeans
import torch
from torch.nn.functional import normalize

from src.cleaning.clustering import validate_embeddings
from src.cleaning.dataset import preload_pooled_stft
from src.cleaning.review import compute_dataset_fingerprint, write_deepcluster_review
from src.cleaning.signal_features import load_model
from src.cleaning.visualization import write_deepcluster_tsne
from src.data.h5_index import H5Sample
from src.models import StftCNN
from src.utils.files import read_csv_records, write_json

WHITEN_ETA = 0.60
S2_CLUSTERS = 60


def _unit_rows(features: np.ndarray) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or not values.size:
        raise ValueError("Expected a non-empty 2D feature matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("Features contain non-finite or zero-norm rows")
    return values / norms


def refit(
    uav: np.ndarray, bg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, KMeans, np.ndarray]:
    """返回背景均值、白化矩阵、白化后特征、KMeans 和各样本到所属中心的距离。"""
    validate_embeddings(bg)
    unit_bg = _unit_rows(bg)
    mean = unit_bg.mean(axis=0, keepdims=True)
    centered = unit_bg - mean
    cov = (centered.T @ centered) / (len(centered) - 1)
    avg_var = float(np.trace(cov) / cov.shape[0])
    cov_reg = (1.0 - WHITEN_ETA) * cov + WHITEN_ETA * avg_var * np.eye(cov.shape[0], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov_reg)
    eigvals = np.maximum(eigvals, 1e-12)
    whitening = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T

    # 与冻结基线一致，先以 float64 完成两次归一化和白化，再转回 float32 聚类。
    unit_uav = _unit_rows(uav)
    if unit_uav.shape[1] != mean.shape[1]:
        raise ValueError("UAV and background embedding dimensions must match")
    features = _unit_rows((unit_uav - mean) @ whitening).astype(np.float32)
    km = KMeans(n_clusters=S2_CLUSTERS, random_state=73, n_init=10).fit(features)
    distances = np.linalg.norm(features - km.cluster_centers_[km.labels_], axis=1)
    return mean, whitening, features, km, distances


@torch.inference_mode()
def encode(model: StftCNN, samples: Sequence[H5Sample], device: torch.device) -> np.ndarray:
    tensors = preload_pooled_stft(samples, output_size=model.input_size)
    return torch.cat([
        normalize(model(batch.to(device)).float(), dim=1).cpu() for batch in tensors.split(64)
    ]).numpy()


def offline_s2(
    base: Path, samples: Sequence[H5Sample], background: Sequence[H5Sample], work: Path, device: torch.device,
) -> None:
    """核对 B0 指纹，使用冻结编码器重新聚类并写出独立的 S2 审核目录。"""
    report = json.loads((base / "training_report.json").read_text(encoding="utf-8"))
    fingerprint, _ = compute_dataset_fingerprint(samples, input_size=StftCNN.input_size)
    if fingerprint != report["dataset_fingerprint"]:
        raise ValueError("CH0 候选数据与 B0 训练指纹不一致")
    model = load_model(base / "deepcluster.pt", device)
    mean, whitening, features, km, distances = refit(
        encode(model, samples, device), encode(model, background, device)
    )
    work.mkdir()
    # 保留原始 B0 编码器及训练统计，S2 的白化参数和最终中心单独保存。
    shutil.copyfile(base / "deepcluster.pt", work / "deepcluster.pt")
    np.savez(work / "refit.npz", mean=mean, whitening=whitening, centers=km.cluster_centers_)
    report["review_refit"] = {
        "entry": "B0_off_S2", "eta": WHITEN_ETA, "seed": km.random_state, "n_init": km.n_init, "k": km.n_clusters,
        "transform": "refit.npz", "bg_sample_count": len(background),
        "cluster_counts": np.bincount(km.labels_, minlength=km.n_clusters).tolist(),
    }
    report["review"] = write_deepcluster_review(work, samples, km.labels_, distances, fingerprint=fingerprint, seed=43)
    rows = read_csv_records(work / "deepcluster_assignments.csv")
    report["tsne"] = write_deepcluster_tsne(work, features, rows, seed=43)
    write_json(work / "training_report.json", report)
