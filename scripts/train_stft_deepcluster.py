"""训练 D2_D3 v1，每次选择一个 RF 通道并生成独立审核材料。

正式双路清洗请运行 python -m scripts.run_cleaning_baselines。单路验证示例：
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 1
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 0 --work-dir outputs/rf0_new --reuse-review-dir outputs/D2_D3_rf0
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from src.cleaning.clustering import (
    DeepClusterResult,
    resolve_sampling_alpha,
    compute_mod_distance_share,
    train_deepcluster,
    validate_training_schedule,
)
from src.cleaning.dataset import preload_pooled_stft, select_uav_samples
from src.cleaning.review import (
    compute_dataset_fingerprint,
    validate_review_fingerprint,
    write_deepcluster_review,
)
from src.cleaning.visualization import write_deepcluster_tsne
from src.data.h5_index import H5Sample
from src.data.labels import UAV_LABELS
from src.models import StftCNN
from src.utils.device import default_device, set_random_seed, setup_device
from src.utils.files import read_csv_records, write_json
from src.utils.logger import log_current_command, logger


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train D2_D3 v1 on single-channel 512x512 STFT")
    data = parser.add_argument_group("Data and review")
    data.add_argument("--data-dir", required=True)
    data.add_argument("--work-dir", help="New output directory (default: outputs/D2_D3_rf0 or outputs/D2_D3_rf1)")
    data.add_argument("--labels", nargs="+", type=int, default=list(UAV_LABELS))
    data.add_argument("--rf-channels", action="append", type=int, choices=(0, 1), required=True,
                      help="Select exactly one RF channel per run")
    data.add_argument("--reuse-review-dir", type=Path, default=None,
                      help="Reuse sample reviews from an identical dataset")

    model = parser.add_argument_group("Model")
    model.add_argument("--mod-tau", type=float, default=0.15,
                       help="Positive stabilizer for modulation RMS normalization (default: 0.15)")
    model.add_argument("--stft-time-topk", type=int, choices=(1, 2, 4), default=1,
                       help="Average the top K temporal peaks per STFT subband (default: 1, original max)")
    model.add_argument("--periodicity-alpha", type=float, default=0.0,
                       help="Non-negative periodicity gain on subbands (default: 0, disabled)")
    model.add_argument("--periodicity-target", choices=("fused", "modulation"), default="fused",
                       help="Apply gain after fusion or only to modulation features before fusion")
    model.add_argument("--mod-embedding-beta", type=float, default=0.0,
                       help="Weight of the independent modulation embedding (default: 0, disabled)")

    train = parser.add_argument_group("Training")
    train.add_argument("--device", default=default_device())
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--encode-batch-size", type=int, default=64)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--inner-epochs", type=int, default=3, help="Training epochs per clustering round")
    train.add_argument("--n-clusters", type=int, default=60)
    train.add_argument("--cluster-sampling", choices=("inverse", "inverse-sqrt", "power"), default="inverse")
    train.add_argument("--cluster-sampling-alpha", type=float, choices=(0.5, 0.75, 1.0),
                       help="Exponent in n^(-alpha), required only for power")
    train.add_argument("--execution-mode", choices=("default", "deterministic"), default="default")
    train.add_argument("--save-stability-trace", action="store_true", help="保存稳定性诊断及逐样本抽取记录")
    train.add_argument("--save-sampling-trace", action="store_true", help="保存逐轮伪标签及样本抽取次数")
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--head-lr-scale", type=float, default=5.0,
                       help="Cosine head LR multiplier (0 freezes the prototypes within each round)")
    train.add_argument("--cosine-scale", type=float, default=10.0, help="Cosine classifier logit scale")
    train.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                       help="Enable CUDA automatic mixed precision (bf16/fp16)")
    train.add_argument("--seed", type=int, default=42)

    augment = parser.add_argument_group("Augmentation")
    augment.add_argument("--augment-time-roll", action=argparse.BooleanOptionalAction, default=True,
                         help="Randomly circular-shift STFT along time axis during training")
    augment.add_argument("--augment-noise-std", type=float, default=0.0,
                         help="Gaussian jitter std in [-1, 1] scale during training; 0 disables")
    return parser


def _training_schedule(args: argparse.Namespace) -> dict[str, int | float]:
    return {
        "batch_size": args.batch_size,
        "encode_batch_size": args.encode_batch_size,
        "epochs": args.epochs,
        "inner_epochs": args.inner_epochs,
        "n_clusters": args.n_clusters,
        "learning_rate": args.learning_rate,
        "head_lr_scale": args.head_lr_scale,
        "cosine_scale": args.cosine_scale,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.save_stability_trace:
        args.save_sampling_trace = True
    try:
        resolve_sampling_alpha(args.cluster_sampling, args.cluster_sampling_alpha)
        validate_training_schedule(**_training_schedule(args))
    except ValueError as exc:
        parser.error(str(exc))
    if len(args.rf_channels) != 1:
        parser.error("specify --rf-channels exactly once")
    if not set(args.labels).issubset(UAV_LABELS):
        parser.error("--labels must be original UAV labels within 1..16")
    if not math.isfinite(args.mod_tau) or args.mod_tau <= 0:
        parser.error("--mod-tau must be finite and positive")
    if not math.isfinite(args.periodicity_alpha) or args.periodicity_alpha < 0:
        parser.error("--periodicity-alpha must be finite and non-negative")
    if not math.isfinite(args.augment_noise_std) or args.augment_noise_std < 0:
        parser.error("--augment-noise-std must be finite and non-negative")
    if not math.isfinite(args.mod_embedding_beta) or args.mod_embedding_beta < 0:
        parser.error("--mod-embedding-beta must be finite and non-negative")
    if args.work_dir is None:
        args.work_dir = f"outputs/D2_D3_rf{args.rf_channels[0]}"
    return args


def _check_work_dir(work_dir: Path) -> None:
    # 即使上次训练只写出了部分材料，也不能覆盖已经开始的审核。
    if not work_dir.exists():
        return
    for path in work_dir.iterdir():
        if path.name.startswith("deepcluster_tsne") or path.name in {
            "deepcluster.pt", "deepcluster_assignments.csv", "deepcluster_review_images",
            "stability_trace.npz", "execution.json", "sampling_trace.npz", "training_report.json", "cluster_review.csv", "sample_review.csv", "cluster_review_sheets",
        }:
            raise FileExistsError(f"Refusing to overwrite {path}. Choose a new --work-dir.")


def _training_clock(device: torch.device) -> float:
    """等待设备完成异步任务，确保训练计时不跨越预加载和审核阶段。"""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()
    return time.perf_counter()


def _train(
    args: argparse.Namespace,
    samples: list[H5Sample],
    device: torch.device,
) -> tuple[DeepClusterResult, float]:
    # 预加载张量只在训练期间持有，生成审核图与 t-SNE 前即可释放。
    preload_start = time.perf_counter()
    stft_tensors = preload_pooled_stft(samples, output_size=StftCNN.input_size, device=device)
    logger.info(
        "Preloaded %d pooled STFT tensors into RAM (%.1f MiB) in %.2fs",
        len(samples), stft_tensors.nbytes / (1024 * 1024), time.perf_counter() - preload_start,
    )

    model = StftCNN(
        mod_tau=args.mod_tau, stft_time_topk=args.stft_time_topk, periodicity_alpha=args.periodicity_alpha,
        periodicity_target=args.periodicity_target, mod_embedding_beta=args.mod_embedding_beta,
    )
    logger.info(
        "DeepCluster D2_D3 v1 input=%s mod_tau=%g stft_time_topk=%d periodicity_alpha=%g "
        "periodicity_target=%s mod_embedding_beta=%g latent_dim=%d parameters=%d",
        model.input_size, args.mod_tau, args.stft_time_topk, args.periodicity_alpha,
        args.periodicity_target, args.mod_embedding_beta, model.latent_dim, sum(p.numel() for p in model.parameters()),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    stability = {} if args.save_stability_trace else None
    start = _training_clock(device)
    result = train_deepcluster(
        model, stft_tensors, device=device, **_training_schedule(args),
        augment_time_roll=args.augment_time_roll, augment_noise_std=args.augment_noise_std,
        cluster_sampling=args.cluster_sampling, cluster_sampling_alpha=args.cluster_sampling_alpha,
        save_sampling_trace=args.save_sampling_trace, stability=stability,
        deterministic=args.execution_mode == "deterministic",
        use_amp=args.amp, seed=args.seed, logger=logger,
    )
    elapsed = _training_clock(device) - start
    if stability is not None:
        import sklearn
        from threadpoolctl import threadpool_info
        from src.utils.files import compute_file_sha256

        # 留到输出目录二次检查之后再落盘。
        result.stability = stability
        try:
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = "unknown"
        result.execution = dict(
            revision=revision,
            code={path: compute_file_sha256(REPO_ROOT / path) for path in (
                "scripts/train_stft_deepcluster.py", "scripts/run_cleaning_baselines.py",
                "src/cleaning/dataset.py", "src/cleaning/clustering.py", "src/cleaning/refit.py",
                "src/models/networks.py",
            )},
            python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
            numpy=np.__version__, sklearn=sklearn.__version__, threads=threadpool_info(),
            benchmark=torch.backends.cudnn.benchmark, deterministic=torch.are_deterministic_algorithms_enabled(),
            compiled=stability["compiled"], cublas=os.getenv("CUBLAS_WORKSPACE_CONFIG"),
            mode=args.execution_mode, tf32=device.type == "cuda" and args.execution_mode != "deterministic")
    return result, elapsed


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


def _save_results(
    args: argparse.Namespace,
    work_dir: Path,
    samples: list[H5Sample],
    result: DeepClusterResult,
    fingerprint: str,
    fingerprint_payload: dict[str, object],
    training_seconds: float,
    peak_cuda_memory_mb: float | None = None,
) -> None:
    # 训练期间目录可能已被其他任务写入，落盘前再次检查。
    _check_work_dir(work_dir)
    logger.info("Writing new clustering results with unconfirmed cluster decisions")
    review = write_deepcluster_review(
        work_dir, samples, result.assignments, result.distances, fingerprint=fingerprint, seed=args.seed,
        reuse_review_dir=args.reuse_review_dir,
    )
    if args.save_sampling_trace:
        np.savez_compressed(work_dir / "sampling_trace.npz", **result.sampling_trace,
                            sampling_alpha=[row["sampling_alpha"] for row in result.history],
                            sample_index=np.arange(len(samples)), dataset_fingerprint=fingerprint)
    if args.save_stability_trace:
        np.savez(work_dir / "stability_trace.npz", **result.stability, dataset_fingerprint=fingerprint)
        write_json(work_dir / "execution.json", result.execution)
    architecture = _architecture(result.model)
    summary = _training_summary(result, args.epochs)
    summary["training_seconds"] = training_seconds
    summary["peak_cuda_memory_mb"] = peak_cuda_memory_mb
    summary["max_forward_batch"] = min(args.batch_size, len(result.assignments))
    metadata = {
        **architecture, "model_variant": "d2_d3_v1", "in_channels": 1,
        "model_type": "stft_light_cnn", "feature_transform": "l2",
        "algorithm": "deepcluster_v2" if args.head_lr_scale == 0 else "deepcluster_v1",
        "encode_batch_size": args.encode_batch_size,
        "dataset_fingerprint": fingerprint,
        "fingerprint_payload": fingerprint_payload,
        "parameters": vars(args) | architecture | {
            "cluster_sampling_alpha": resolve_sampling_alpha(args.cluster_sampling, args.cluster_sampling_alpha),
            "reuse_review_dir": str(args.reuse_review_dir) if args.reuse_review_dir else None,
        },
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
    logger.info("DeepCluster completed %d/%d epochs", len(result.history), args.epochs)

    torch.save({
        **metadata,
        "colormap": None,
        "model_state_dict": result.model.state_dict(),
        "clip_range": (-5.0, 5.0), "scale_divisor": 5.0,
        "cluster_centers": torch.from_numpy(result.kmeans.cluster_centers_),
    }, work_dir / "deepcluster.pt")

    tsne = write_deepcluster_tsne(
        work_dir, result.features, read_csv_records(work_dir / "deepcluster_assignments.csv"), seed=args.seed
    )
    write_json(work_dir / "training_report.json", {
        "analysis_mode": "deepcluster", **metadata,
        "sample_count": len(samples),
        "history": result.history, "review": review, "tsne": tsne,
    })
    logger.info("DeepCluster checkpoint and review materials saved to %s", work_dir)


def configure_determinism():
    # 训练入口为独立进程，在线程池初始化后也显式限制原生库。
    from threadpoolctl import threadpool_limits
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)
    work_dir = Path(args.work_dir).expanduser()
    _check_work_dir(work_dir)

    if args.execution_mode == "deterministic":
        configure_determinism()
    set_random_seed(args.seed)
    device = setup_device(args.device, logger)
    samples = select_uav_samples(
        args.data_dir, labels=args.labels, rf_channel=args.rf_channels[0], n_clusters=args.n_clusters,
    )
    fingerprint, fingerprint_payload = compute_dataset_fingerprint(samples, logger, input_size=StftCNN.input_size)
    if args.reuse_review_dir is not None:
        validate_review_fingerprint(args.reuse_review_dir.expanduser(), fingerprint)

    work_dir.mkdir(parents=True, exist_ok=True)
    result, training_seconds = _train(args, samples, device)
    peak_mb = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    _save_results(
        args, work_dir, samples, result,
        fingerprint, fingerprint_payload, training_seconds, peak_cuda_memory_mb=peak_mb,
    )


if __name__ == "__main__":
    main()
