"""训练 D2_D3 v1，每次选择一个 RF 通道并生成独立审核材料。

Usage:
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 1 --work-dir outputs/ch1_stft_only --no-modulation --n-clusters 40 --stft-time-topk 4
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 1 --work-dir outputs/ch1_dynamic --n-clusters 40 --cluster-sampling power --cluster-sampling-alpha 0.75 --cluster-sampling-start-alpha 0.5 --cluster-sampling-start-epochs 5 --head-freeze-epochs 5 --seed 43 --execution-mode kmeans-single --save-stability-trace
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 1 --work-dir outputs/ch1_cyclic --n-clusters 40 --cluster-sampling power --cluster-sampling-alpha 0.75 --cluster-sampling-policy cyclic --seed 43
  python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0 --work-dir outputs/ch0_views --head-lr-scale 0 --num-views 2 --augment-noise-std 0.01
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0 --work-dir outputs/ch0_al_frozen --head-lr-scale 0 --cluster-sampling inverse-sqrt --periodicity-target modulation --stft-time-topk 4 --periodicity-alpha 1 --mod-embedding-beta 0.5 --augment-noise-std 0.01 --seed 43
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 1 --work-dir outputs/ch1_sqrt --n-clusters 40 --cluster-sampling inverse-sqrt --seed 43
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0 --work-dir outputs/p0 --augment-noise-std-range 0 0.05 --augment-time-mask-prob 0.7 --augment-time-mask-width 24 64 --label-smoothing 0.1 --warmup-epochs 5
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 1 --device cuda:0
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 0 --work-dir outputs/rf0_new --reuse-review-dir outputs/D2_D3_rf0
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 0 --work-dir outputs/rf0_al --periodicity-target modulation --stft-time-topk 4 --periodicity-alpha 1 --mod-embedding-beta 0.5 --augment-noise-std 0.01 --seed 43
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0 --work-dir outputs/ch0_bg_damped --bg-suppression-mode damped-subspace --bg-inloop-apply kmeans-and-head --bg-subspace-rank 16 --bg-damped-eps 0.15 --head-lr-scale 0 --cluster-sampling inverse-sqrt --periodicity-target modulation --stft-time-topk 4 --periodicity-alpha 1 --mod-embedding-beta 0.5 --augment-noise-std 0.01 --seed 43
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

import h5py
import numpy as np
import torch

from src.cleaning.clustering import (
    DeepClusterResult,
    resolve_sampling_alpha,
    validate_outer_schedule,
    compute_mod_distance_share,
    train_deepcluster,
    validate_bg_suppression_options,
    validate_training_options,
    validate_training_schedule,
)
from src.cleaning.dataset import preload_pooled_stft, scan_clean_stft_h5
from src.cleaning.review import (
    compute_dataset_fingerprint,
    validate_review_fingerprint,
    write_deepcluster_review,
)
from src.cleaning.visualization import write_deepcluster_tsne
from src.data.h5_index import H5Sample
from src.data.h5_schema import feature_settings, read_h5_metadata
from src.data.labels import BACKGROUND_LABEL, UAV_LABELS
from src.models import StftCNN
from src.utils.device import default_device, set_random_seed, setup_device
from src.utils.files import list_files_by_suffix, read_csv_records, write_json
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
    model.add_argument("--no-modulation", dest="use_modulation", action="store_false",
                       help="Disable modulation CNN and FFT (requires zero periodicity alpha and beta)")
    model.add_argument("--mod-embedding-beta", type=float, default=0.0,
                       help="Weight of the independent modulation embedding (default: 0, disabled)")

    train = parser.add_argument_group("Training")
    train.add_argument("--device", default=default_device())
    train.add_argument("--batch-size", type=int, default=64)
    train.add_argument("--encode-batch-size", type=int, default=64)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--inner-epochs", type=int, default=3, help="Training epochs per clustering round")
    train.add_argument("--n-clusters", type=int, default=60)
    train.add_argument("--num-views", type=int, choices=(1, 2), default=1,
                       help="Independent full-size views per sampled STFT")
    train.add_argument("--cluster-sampling", choices=("inverse", "inverse-sqrt", "power"), default="inverse")
    train.add_argument("--cluster-sampling-alpha", type=float, choices=(0.5, 0.75, 1.0),
                       help="Exponent in n^(-alpha), required only for power")
    train.add_argument("--cluster-sampling-start-alpha", type=float, choices=(0.5, 0.75, 1.0))
    train.add_argument("--cluster-sampling-start-epochs", type=int, default=0, help="Initial power sampling outer epochs")
    train.add_argument("--execution-mode", choices=("default", "deterministic", "kmeans-single"), default="default")
    train.add_argument("--save-stability-trace", action="store_true", help="保存稳定性诊断及逐样本抽取记录")
    train.add_argument("--save-sampling-trace", action="store_true", help="保存逐轮伪标签及样本抽取次数")
    train.add_argument("--head-freeze-epochs", type=int, default=0, help="Initial frozen-head outer epochs")
    train.add_argument("--cluster-sampling-policy", choices=("replacement", "cyclic"), default="replacement")
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--head-lr-scale", type=float, default=5.0,
                       help="Cosine head LR multiplier (0 freezes the prototypes within each round)")
    train.add_argument("--cosine-scale", type=float, default=10.0, help="Cosine classifier logit scale")
    train.add_argument("--label-smoothing", type=float, default=0.0, help="Pseudo-label CE smoothing in [0, 1)")
    train.add_argument("--warmup-epochs", type=int, default=0, help="Linear LR warmup in outer epochs (0 disables)")
    train.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                       help="Enable CUDA automatic mixed precision (bf16/fp16)")
    train.add_argument("--seed", type=int, default=42)

    augment = parser.add_argument_group("Augmentation")
    augment.add_argument("--augment-time-roll", action=argparse.BooleanOptionalAction, default=True,
                         help="Randomly circular-shift STFT along time axis during training")
    augment.add_argument("--augment-noise-std", type=float, default=0.0,
                         help="Gaussian jitter std in [-1, 1] scale during training; 0 disables")
    augment.add_argument("--augment-noise-std-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                         help="Uniform per-sample noise std range, exclusive with nonzero fixed std")
    augment.add_argument("--augment-time-mask-prob", type=float, default=0.0,
                         help="Probability of masking one time interval per sample with per-row P20")
    augment.add_argument("--augment-time-mask-width", type=int, nargs=2, default=(24, 64), metavar=("MIN", "MAX"),
                         help="Inclusive time mask width range in frames (default: 24 64)")

    bg = parser.add_argument_group("Background suppression")
    bg.add_argument("--bg-suppression-mode", choices=("none", "whiten", "damped-subspace"), default="none",
                    help="In-loop T0000 background feature suppression mode (default: none)")
    bg.add_argument("--bg-inloop-apply", choices=("kmeans-only", "kmeans-and-head"), default="kmeans-and-head",
                    help="Apply background transform only to KMeans or to both KMeans and cosine head")
    bg.add_argument("--bg-whiten-eta", type=float, default=0.60,
                    help="Covariance shrinkage factor in (0, 1] for whiten mode (default: 0.60)")
    bg.add_argument("--bg-subspace-rank", type=int, default=16,
                    help="Top-r singular directions of T0000 to project out in damped-subspace mode (default: 16)")
    bg.add_argument("--bg-damped-eps", type=float, default=0.15,
                    help="Positive damping constant appended in damped-subspace mode (default: 0.15)")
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
    if args.augment_noise_std_range is not None:
        args.augment_noise_std_range = tuple(args.augment_noise_std_range)
    args.augment_time_mask_width = tuple(args.augment_time_mask_width)
    try:
        resolve_sampling_alpha(args.cluster_sampling, args.cluster_sampling_alpha)
        validate_outer_schedule(args.cluster_sampling, args.cluster_sampling_start_alpha,
                                args.cluster_sampling_start_epochs, args.head_freeze_epochs, args.epochs, args.head_lr_scale)
        validate_training_schedule(**_training_schedule(args))
        validate_training_options(
            args.augment_noise_std, args.augment_noise_std_range, args.augment_time_mask_prob,
            args.augment_time_mask_width, args.label_smoothing, args.warmup_epochs, StftCNN.input_size[-1],
        )
        validate_bg_suppression_options(
            args.bg_suppression_mode, args.bg_inloop_apply,
            args.bg_whiten_eta, args.bg_subspace_rank, args.bg_damped_eps,
        )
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
    if not args.use_modulation and (args.periodicity_alpha or args.mod_embedding_beta):
        parser.error("--no-modulation requires zero --periodicity-alpha and --mod-embedding-beta")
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


def _select_samples(args: argparse.Namespace) -> list[H5Sample]:
    rf_channels = args.rf_channels
    samples = [
        sample for sample in scan_clean_stft_h5(args.data_dir, labels=args.labels)
        if sample.label in args.labels and sample.rf_channel in rf_channels
    ]
    if len(samples) < args.n_clusters:
        raise ValueError("Selected samples must cover n-clusters")
    logger.info("Selected %d UAV samples from labels %s and rf_channels %s",
                len(samples), sorted(set(args.labels)), rf_channels)
    return samples


_CLUSTERING_STFT_SHAPES = ((512, 512), (1024, 1024))


def _select_bg_samples(
    args: argparse.Namespace,
    uav_reference_path: str | None = None,
) -> list[H5Sample]:
    """扫描目录中 T0000*.h5 的单通道背景样本，严禁混入 UAV 列表或数据指纹。"""
    root = Path(args.data_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"H5 directory does not exist: {root}")
    target_channel = args.rf_channels[0]
    bg_paths = [
        Path(file_path)
        for file_path in list_files_by_suffix(str(root), ".h5")
        if Path(file_path).stem.split("_")[0] == "T0000"
    ]
    if not bg_paths:
        raise ValueError(f"No T0000*.h5 background files found in {root}")

    reference: dict[str, tuple[Path, object]] = {}
    if uav_reference_path is not None:
        ref_path = Path(uav_reference_path)
        with h5py.File(ref_path, "r", rdcc_nbytes=0) as h5f:
            ref_meta = read_h5_metadata(h5f, "stft", require_indices=True)
            ref_settings = feature_settings(h5f, "stft")
        if ref_meta.rf_mode is not None:
            ref_settings["rf_mode"] = ref_meta.rf_mode
        for key, value in ref_settings.items():
            reference[key] = (ref_path, value)

    bg_samples: list[H5Sample] = []
    for path in bg_paths:
        with h5py.File(path, "r", rdcc_nbytes=0) as h5f:
            meta = read_h5_metadata(h5f, "stft", require_indices=True)
            settings = feature_settings(h5f, "stft")
            if meta.rf_mode != "independent":
                raise ValueError(f"Background H5 must use rf_mode='independent', got {meta.rf_mode!r}: {path}")
            if "cleaning_manifest_sha256" in h5f.attrs:
                raise ValueError(f"Expected uncleaned independent candidates for background H5: {path}")
        if settings["spatial_shape"] not in _CLUSTERING_STFT_SHAPES:
            h, w = settings["spatial_shape"]
            allowed = ", ".join(f"{f}x{t}" for f, t in _CLUSTERING_STFT_SHAPES)
            raise ValueError(f"Expected {allowed} STFT in {path}, got {h}x{w}")
        settings["rf_mode"] = meta.rf_mode
        for key, value in settings.items():
            source, expected = reference.setdefault(key, (path, value))
            if not np.array_equal(value, expected):
                raise ValueError(f"Inconsistent background H5 {key}: {source} = {expected}, {path} = {value}")
        filename = str(path)
        for row, label in enumerate(meta.labels):
            if int(label) == BACKGROUND_LABEL and int(meta.rf_channels[row]) == target_channel:
                bg_samples.append(H5Sample(
                    filename,
                    row,
                    BACKGROUND_LABEL,
                    target_channel,
                    None if meta.source_indices is None else int(meta.source_indices[row]),
                ))

    if len(bg_samples) < 2:
        raise ValueError(
            f"Background suppression requires at least 2 T0000 samples on rf_channel={target_channel}, "
            f"found {len(bg_samples)} in {root}"
        )
    logger.info("Selected %d background T0000 samples for rf_channel=%d", len(bg_samples), target_channel)
    return bg_samples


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
    bg_samples: list[H5Sample] | None = None,
) -> tuple[DeepClusterResult, float]:
    # 预加载张量只在训练期间持有，生成审核图与 t-SNE 前即可释放。
    preload_start = time.perf_counter()
    stft_tensors = preload_pooled_stft(samples, output_size=StftCNN.input_size, device=device)
    logger.info(
        "Preloaded %d pooled STFT tensors into RAM (%.1f MiB) in %.2fs",
        len(samples), stft_tensors.nbytes / (1024 * 1024), time.perf_counter() - preload_start,
    )
    bg_stft_tensors: torch.Tensor | None = None
    if bg_samples:
        bg_preload_start = time.perf_counter()
        bg_stft_tensors = preload_pooled_stft(bg_samples, output_size=StftCNN.input_size, device=device)
        logger.info(
            "Preloaded %d background T0000 STFT tensors into RAM (%.1f MiB) in %.2fs",
            len(bg_samples), bg_stft_tensors.nbytes / (1024 * 1024), time.perf_counter() - bg_preload_start,
        )

    model = StftCNN(
        use_modulation=args.use_modulation,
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
        model, stft_tensors, device=device, num_views=args.num_views, **_training_schedule(args),
        augment_time_roll=args.augment_time_roll, augment_noise_std=args.augment_noise_std,
        augment_noise_std_range=args.augment_noise_std_range, augment_time_mask_prob=args.augment_time_mask_prob,
        augment_time_mask_width=args.augment_time_mask_width, label_smoothing=args.label_smoothing,
        warmup_epochs=args.warmup_epochs, cluster_sampling=args.cluster_sampling,
        cluster_sampling_alpha=args.cluster_sampling_alpha, cluster_sampling_policy=args.cluster_sampling_policy,
        cluster_sampling_start_alpha=args.cluster_sampling_start_alpha,
        save_sampling_trace=args.save_sampling_trace, stability=stability,
        kmeans_single=args.execution_mode == "kmeans-single",
        deterministic=args.execution_mode == "deterministic",
        cluster_sampling_start_epochs=args.cluster_sampling_start_epochs, head_freeze_epochs=args.head_freeze_epochs,
        use_amp=args.amp, seed=args.seed, logger=logger,
        bg_stft_tensors=bg_stft_tensors,
        bg_suppression_mode=args.bg_suppression_mode,
        bg_inloop_apply=args.bg_inloop_apply,
        bg_whiten_eta=args.bg_whiten_eta,
        bg_subspace_rank=args.bg_subspace_rank,
        bg_damped_eps=args.bg_damped_eps,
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
            revision=revision, code={f: compute_file_sha256(REPO_ROOT / f) for f in
                                     ("scripts/train_stft_deepcluster.py", "src/cleaning/clustering.py", "src/models/networks.py")},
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
    bg_sample_count: int = 0,
) -> None:
    # 训练期间目录可能已被其他任务写入，落盘前再次检查。
    _check_work_dir(work_dir)
    logger.info("Writing new clustering results with unconfirmed cluster decisions")
    review = write_deepcluster_review(
        work_dir, samples, result, fingerprint=fingerprint, seed=args.seed,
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
    summary["max_forward_batch"] = min(args.batch_size, len(result.assignments)) * args.num_views
    bg_transform = getattr(result, "bg_transform", None)
    bg_suppression = {
        "mode": args.bg_suppression_mode,
        "inloop_apply": args.bg_inloop_apply,
        "whiten_eta": float(args.bg_whiten_eta),
        "subspace_rank": int(args.bg_subspace_rank),
        "damped_eps": float(args.bg_damped_eps),
        "bg_sample_count": int(bg_sample_count),
        "bg_effective_rank": None if bg_transform is None else float(bg_transform.effective_rank),
        "output_dim": int(result.model.latent_dim if bg_transform is None else bg_transform.output_dim),
    }
    metadata = {
        **architecture, "model_variant": "d2_d3_v1", "in_channels": 1,
        "model_type": "stft_light_cnn", "feature_transform": "l2",
        "algorithm": "deepcluster_v2" if args.head_lr_scale == 0 else "deepcluster_v1",
        "encode_batch_size": args.encode_batch_size,
        "dataset_fingerprint": fingerprint,
        "fingerprint_payload": fingerprint_payload,
        "bg_suppression": bg_suppression,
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
    samples = _select_samples(args)
    bg_samples = (
        _select_bg_samples(args, uav_reference_path=samples[0].path)
        if args.bg_suppression_mode != "none"
        else None
    )
    fingerprint, fingerprint_payload = compute_dataset_fingerprint(samples, logger, input_size=StftCNN.input_size)
    if args.reuse_review_dir is not None:
        validate_review_fingerprint(args.reuse_review_dir.expanduser(), fingerprint)

    work_dir.mkdir(parents=True, exist_ok=True)
    result, training_seconds = _train(args, samples, device, bg_samples=bg_samples)
    peak_mb = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    _save_results(
        args, work_dir, samples, result,
        fingerprint, fingerprint_payload, training_seconds, peak_cuda_memory_mb=peak_mb,
        bg_sample_count=len(bg_samples) if bg_samples else 0,
    )


if __name__ == "__main__":
    main()
