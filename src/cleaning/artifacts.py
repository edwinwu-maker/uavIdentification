"""保存 DeepCluster 训练权重、执行记录、审核材料与训练报告。"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import torch

from src.cleaning.clustering import DeepClusterResult
from src.cleaning.diagnostics import compute_mod_distance_share
from src.cleaning.review import write_deepcluster_review
from src.cleaning.visualization import write_deepcluster_tsne
from src.data.h5_index import H5Sample
from src.models import StftCNN
from src.utils.files import compute_file_sha256, write_json
from src.utils.logger import logger

REPO_ROOT = Path(__file__).resolve().parents[2]


def check_work_dir(work_dir: Path) -> None:
    # 即使上次训练只写出了部分材料，也不能覆盖已经开始的审核。
    if not work_dir.exists():
        return
    for path in work_dir.iterdir():
        if path.name.startswith("deepcluster_tsne") or path.name in {
            "deepcluster.pt", "deepcluster_assignments.csv", "deepcluster_review_images",
            "stability_trace.npz", "execution.json", "sampling_trace.npz",
            "training_report.json", "cluster_review.csv", "sample_review.csv", "cluster_review_sheets",
        }:
            raise FileExistsError(f"Refusing to overwrite {path}. Choose a new --work-dir.")


def execution_info(device: torch.device, mode: str, compiled: list[bool]) -> dict[str, object]:
    """仅在开启稳定性追踪时采集本次训练的代码和设备信息。"""
    import sklearn
    from threadpoolctl import threadpool_info

    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = "unknown"
    return dict(
        revision=revision,
        code={path: compute_file_sha256(REPO_ROOT / path) for path in (
            "scripts/train_stft_deepcluster.py", "scripts/run_deepcluster_baselines.py",
            "src/cleaning/dataset.py", "src/cleaning/clustering.py", "src/cleaning/refit.py",
            "src/cleaning/training_runtime.py", "src/cleaning/diagnostics.py", "src/cleaning/artifacts.py",
            "src/models/networks.py",
        )},
        python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        numpy=np.__version__, sklearn=sklearn.__version__, threads=threadpool_info(),
        benchmark=torch.backends.cudnn.benchmark, deterministic=torch.are_deterministic_algorithms_enabled(),
        compiled=compiled, cublas=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
        mode=mode, tf32=device.type == "cuda" and mode != "deterministic",
    )


def _training_summary(result: DeepClusterResult, epochs: int) -> dict[str, object]:
    model = result.model
    # 导出使用最后一次参数更新后重新拟合的簇，history 记录的是更新前的簇。
    final_counts = np.bincount(result.assignments, minlength=result.kmeans.n_clusters)
    mod_distance_share = compute_mod_distance_share(
        result.features, model.fused_embedding_dim, model.mod_embedding_dim,
    )
    return {
        "epochs_requested": epochs,
        "epochs_completed": len(result.history),
        "final_initial_nmi": result.final_initial_nmi,
        "final_reassignment_nmi": result.final_reassignment_nmi,
        "final_cluster_counts": final_counts.tolist(),
        "final_min_cluster_size": int(final_counts.min()),
        "final_inertia": float(result.kmeans.inertia_),
        "final_largest_cluster_fraction": float(final_counts.max() / len(result.assignments)),
        "mod_distance_share": mod_distance_share,
    }


def _architecture(model: StftCNN) -> dict[str, object]:
    """按实际训练模型记录结构，供权重恢复和训练报告共用。"""
    return {
        "input_mode": "stft", "input_size": list(model.input_size), "stem_type": "asymmetric",
        "pool_type": "subband_mil", "use_modulation": model.use_modulation, "mod_tau": model.mod_tau,
        "stft_time_topk": model.stft_time_topk, "periodicity_alpha": model.periodicity_alpha,
        "periodicity_target": model.periodicity_target, "mod_embedding_beta": model.mod_embedding_beta,
        "latent_dim": model.latent_dim, "fused_embedding_dim": model.fused_embedding_dim,
        "mod_embedding_dim": model.mod_embedding_dim,
    }


def _save_traces(work_dir: Path, result: DeepClusterResult, fingerprint: str) -> None:
    if result.sampling_trace is not None:
        np.savez_compressed(
            work_dir / "sampling_trace.npz", **result.sampling_trace,
            sampling_alpha=[row["sampling_alpha"] for row in result.history],
            sample_index=np.arange(len(result.assignments)), dataset_fingerprint=fingerprint,
        )
    if result.stability is not None:
        np.savez(work_dir / "stability_trace.npz", **result.stability, dataset_fingerprint=fingerprint)
        write_json(work_dir / "execution.json", result.execution)


def save_training_results(
    work_dir: Path,
    samples: list[H5Sample],
    result: DeepClusterResult,
    *,
    parameters: dict[str, Any],
    fingerprint: str,
    fingerprint_payload: dict[str, object],
    training_seconds: float,
    peak_cuda_memory_mb: float | None,
) -> None:
    """保持权重与报告元数据一致，并用同一批分配记录生成审核表和 t-SNE。"""
    # 训练期间目录可能已被其他任务写入，落盘前再次检查。
    check_work_dir(work_dir)
    logger.info("Writing new clustering results with unconfirmed cluster decisions")
    review, assignment_rows = write_deepcluster_review(
        work_dir, samples, result.assignments, result.distances, fingerprint=fingerprint,
        seed=parameters["seed"], reuse_review_dir=parameters["reuse_review_dir"],
    )
    _save_traces(work_dir, result, fingerprint)
    architecture = _architecture(result.model)
    summary = _training_summary(result, parameters["epochs"])
    summary["training_seconds"] = training_seconds
    summary["peak_cuda_memory_mb"] = peak_cuda_memory_mb
    summary["max_forward_batch"] = min(parameters["batch_size"], len(result.assignments))
    metadata = {
        **architecture, "model_variant": "d2_d3_v1", "in_channels": 1,
        "model_type": "stft_light_cnn", "feature_transform": "l2",
        "algorithm": "deepcluster_v2" if parameters["head_lr_scale"] == 0 else "deepcluster_v1",
        "encode_batch_size": parameters["encode_batch_size"],
        "dataset_fingerprint": fingerprint,
        "fingerprint_payload": fingerprint_payload,
        "parameters": parameters | architecture,
        "training_summary": summary,
    }
    logger.info(
        "Final refit | largest_cluster: %.3f | min_cluster_size: %d | final_NMI: %.4f | inertia: %.2f | mod_distance_share: %.6f",
        summary["final_largest_cluster_fraction"],
        summary["final_min_cluster_size"],
        summary["final_reassignment_nmi"],
        summary["final_inertia"],
        summary["mod_distance_share"],
    )
    logger.info("DeepCluster completed %d/%d epochs", len(result.history), parameters["epochs"])

    torch.save({
        **metadata,
        "colormap": None,
        "model_state_dict": result.model.state_dict(),
        "clip_range": (-5.0, 5.0), "scale_divisor": 5.0,
        "cluster_centers": torch.from_numpy(result.kmeans.cluster_centers_),
    }, work_dir / "deepcluster.pt")

    tsne = write_deepcluster_tsne(work_dir, result.features, assignment_rows, seed=parameters["seed"])
    write_json(work_dir / "training_report.json", {
        "analysis_mode": "deepcluster", **metadata,
        "sample_count": len(samples),
        "history": result.history, "review": review, "tsne": tsne,
    })
    logger.info("DeepCluster checkpoint and review materials saved to %s", work_dir)
