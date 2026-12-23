"""训练 D2_D3 v1，每次选择一个 RF 通道并生成独立审核材料。

Usage:
  python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0 --work-dir outputs/ch0_views --head-lr-scale 0 --num-views 2 --augment-noise-std 0.01
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0 --work-dir outputs/ch0_al_frozen --head-lr-scale 0 --cluster-sampling inverse-sqrt --periodicity-target modulation --stft-time-topk 4 --periodicity-alpha 1 --mod-embedding-beta 0.5 --augment-noise-std 0.01 --seed 43
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 1 --work-dir outputs/ch1_sqrt --n-clusters 40 --cluster-sampling inverse-sqrt --seed 43
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0 --work-dir outputs/p0 --augment-noise-std-range 0 0.05 --augment-time-mask-prob 0.7 --augment-time-mask-width 24 64 --label-smoothing 0.1 --warmup-epochs 5
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 1 --device cuda:0
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 0 --work-dir outputs/rf0_new --reuse-review-dir outputs/D2_D3_rf0
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 0 --work-dir outputs/rf0_al --periodicity-target modulation --stft-time-topk 4 --periodicity-alpha 1 --mod-embedding-beta 0.5 --augment-noise-std 0.01 --seed 43
  python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0 --work-dir outputs/ch0_stage2_K30 --exclude-drop-work-dir outputs/CH0_AL_f512_t512_K60_ep30_seed43 --retain-drop-boundary-ratio 0.03 --n-clusters 30 --warmup-epochs 2 --label-smoothing 0 --periodicity-target modulation --stft-time-topk 4 --periodicity-alpha 1 --mod-embedding-beta 0.5 --augment-noise-std 0.01 --seed 43
  python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 1 --work-dir outputs/CH1_AL_stage2_mixed_K15_ep30_seed43 --exclude-drop-work-dir outputs/CH1_AL_f512_t512_K40_ep30_seed43 --stage2-mode mixed-only --n-clusters 15 --cluster-sampling inverse-sqrt --warmup-epochs 2 --periodicity-target modulation --stft-time-topk 4 --periodicity-alpha 1 --mod-embedding-beta 0.5 --augment-noise-std 0.01 --seed 43
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0 --work-dir outputs/ch0_bg_damped --bg-suppression-mode damped-subspace --bg-inloop-apply kmeans-and-head --bg-subspace-rank 16 --bg-damped-eps 0.15 --head-lr-scale 0 --cluster-sampling inverse-sqrt --periodicity-target modulation --stft-time-topk 4 --periodicity-alpha 1 --mod-embedding-beta 0.5 --augment-noise-std 0.01 --seed 43
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import math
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
    apply_background_transform_numpy,
    compute_mod_distance_share,
    stft_embedding_encoder,
    train_deepcluster,
    validate_bg_suppression_options,
    validate_training_options,
    validate_training_schedule,
)
from src.cleaning.dataset import preload_pooled_stft, scan_clean_stft_h5
from src.cleaning.export import resolve_deepcluster_decisions
from src.cleaning.manifest import parse_review_boolean
from src.cleaning.review import (
    ReviewResult,
    compute_dataset_fingerprint,
    source_identity_to_key,
    stft_sample_to_identity,
    validate_review_fingerprint,
    validate_sample_review_row,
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
    data.add_argument("--exclude-drop-work-dir", type=Path, default=None,
                      help="Stage-1 work directory with cluster and sample reviews")
    data.add_argument("--stage2-mode", choices=("exclude-drop", "mixed-only"), default="exclude-drop",
                      help="Exclude drop samples or train only mixed clusters and confirmed uncertain samples")
    data.add_argument("--retain-drop-boundary-ratio", type=float,
                      help="Keep the farthest fraction per drop cluster (default 0.03, mixed-only requires 0)")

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
    train.add_argument("--num-views", type=int, choices=(1, 2), default=1,
                       help="Independent full-size views per sampled STFT")
    train.add_argument("--cluster-sampling", choices=("inverse", "inverse-sqrt"), default="inverse",
                       help="Sample weights by cluster size n: 1/n (default) or 1/sqrt(n)")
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
    if args.augment_noise_std_range is not None:
        args.augment_noise_std_range = tuple(args.augment_noise_std_range)
    args.augment_time_mask_width = tuple(args.augment_time_mask_width)
    try:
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
    if not math.isfinite(args.mod_embedding_beta) or args.mod_embedding_beta < 0:
        parser.error("--mod-embedding-beta must be finite and non-negative")
    if args.stage2_mode == "mixed-only":
        if args.exclude_drop_work_dir is None:
            parser.error("--stage2-mode mixed-only requires --exclude-drop-work-dir")
        if args.retain_drop_boundary_ratio not in (None, 0.0):
            parser.error("--stage2-mode mixed-only requires --retain-drop-boundary-ratio 0")
        args.retain_drop_boundary_ratio = 0.0
    elif args.retain_drop_boundary_ratio is None:
        args.retain_drop_boundary_ratio = 0.03
    if not math.isfinite(args.retain_drop_boundary_ratio) or not 0.0 <= args.retain_drop_boundary_ratio < 1.0:
        parser.error("--retain-drop-boundary-ratio must be finite and in [0, 1)")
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
            "training_report.json", "cluster_review.csv", "sample_review.csv", "cluster_review_sheets",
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
    start = _training_clock(device)
    result = train_deepcluster(
        model, stft_tensors, device=device, num_views=args.num_views, **_training_schedule(args),
        augment_time_roll=args.augment_time_roll, augment_noise_std=args.augment_noise_std,
        augment_noise_std_range=args.augment_noise_std_range, augment_time_mask_prob=args.augment_time_mask_prob,
        augment_time_mask_width=args.augment_time_mask_width, label_smoothing=args.label_smoothing,
        warmup_epochs=args.warmup_epochs, cluster_sampling=args.cluster_sampling,
        use_amp=args.amp, seed=args.seed, logger=logger,
        bg_stft_tensors=bg_stft_tensors,
        bg_suppression_mode=args.bg_suppression_mode,
        bg_inloop_apply=args.bg_inloop_apply,
        bg_whiten_eta=args.bg_whiten_eta,
        bg_subspace_rank=args.bg_subspace_rank,
        bg_damped_eps=args.bg_damped_eps,
    )
    return result, _training_clock(device) - start


def _merge_sample_reviews(
    stage1: list[dict[str, str]], extra: list[dict[str, str]],
) -> list[dict[str, str]]:
    """按来源身份合并；确认优先，未确认时优先使用显式复用目录的非空标签。"""
    merged = {}
    for rows in (stage1, extra):
        seen = set()
        for row in rows:
            key = source_identity_to_key(row)
            if key in seen:
                raise ValueError(f"Duplicate sample review: {key}")
            seen.add(key)
            label, confirmed = validate_sample_review_row(row)
            if key in merged:
                old_label, old_confirmed = validate_sample_review_row(merged[key])
                if confirmed and old_confirmed and label != old_label:
                    raise ValueError(f"Conflicting confirmed sample reviews: {key}")
                if old_confirmed or not label:
                    continue
            merged[key] = row
    return list(merged.values())


@dataclass
class Stage2Split:
    active_indices: list[int]
    keep_indices: list[int]
    drop_indices: list[int]
    metadata: dict[str, object]
    previous_reviews: list[dict[str, str]]

    @property
    def fixed_groups(self) -> list[tuple[str, list[int]]]:
        # 固定组按 keep、drop 顺序紧接训练簇，空组不占编号。
        groups = [("keep", self.keep_indices), ("drop", self.drop_indices)]
        return [(action, indices) for action, indices in groups if indices]


def _resolve_stage2_split(
    exclude_dir: Path,
    samples: list[H5Sample],
    fingerprint: str,
    *,
    retain_ratio: float,
    n_clusters: int,
    reuse_review_dir: Path | None = None,
    mode: str = "exclude-drop",
) -> Stage2Split:
    """按审核快照划分训练、固定保留和固定排除三组。"""
    validate_review_fingerprint(exclude_dir, fingerprint, required=True)
    assignments_path = exclude_dir / "deepcluster_assignments.csv"
    cluster_review_path = exclude_dir / "cluster_review.csv"
    for required_path in (assignments_path, cluster_review_path):
        if not required_path.is_file():
            raise FileNotFoundError(f"Missing Stage-1 review artifact: {required_path}")

    assignment_rows = read_csv_records(assignments_path)
    cluster_review_rows = read_csv_records(cluster_review_path)
    sample_review_rows = read_csv_records(exclude_dir / "sample_review.csv")
    decisions = resolve_deepcluster_decisions(assignment_rows, cluster_review_rows, sample_review_rows)

    identities = {source_identity_to_key(stft_sample_to_identity(sample)): idx for idx, sample in enumerate(samples)}
    if len(decisions) != len(samples):
        raise ValueError("Stage-1 assignments count does not match current sample count")

    # 其他运行的簇号可能不同，按样本身份复用，训练和审核使用同一份快照。
    extra = []
    if reuse_review_dir is not None and reuse_review_dir.expanduser().resolve() != exclude_dir.resolve():
        extra = read_csv_records(reuse_review_dir.expanduser() / "sample_review.csv")
    reviews = _merge_sample_reviews(sample_review_rows, extra)
    overrides = {}
    for review in reviews:
        key = source_identity_to_key(review)
        if key not in identities:
            raise ValueError(f"Unknown sample review identity: {key}")
        label, confirmed = validate_sample_review_row(review)
        if confirmed:
            overrides[key] = label

    if len(identities) != len(samples):
        raise ValueError("Duplicate current sample identity")
    mixed_only = mode == "mixed-only"
    keep_set: set[int] = set()
    excluded_set: set[int] = set()
    drop_by_cluster: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for row in decisions:
        key = source_identity_to_key(row)
        idx = identities.get(key)
        if idx is None:
            raise ValueError(f"Stage-1 sample identity missing from current dataset: {key}")
        distance = float(row["centroid_distance"])
        if not math.isfinite(distance) or distance < 0:
            raise ValueError(f"Invalid centroid_distance for sample {idx}")
        if key in overrides:
            if overrides[key] == "other":
                excluded_set.add(idx)
            elif mixed_only and overrides[key] == "video":
                keep_set.add(idx)
            # uncertain 参与训练，审核时仍由单样本标注隔离。
        elif mixed_only:
            if row["decision"] == "keep":
                keep_set.add(idx)
            elif row["decision"] == "drop":
                excluded_set.add(idx)
            elif row["decision_reason"] != "mixed_cluster":
                raise ValueError(f"Unresolved Stage-1 cluster {row['cluster_id']}: confirm keep/drop or mark mixed")
        elif row["decision"] == "drop":
            drop_by_cluster[int(row["cluster_id"])].append((distance, idx))

    forced_count = sum(label == "other" for label in overrides.values())
    cluster_stats = []
    boundary_retained = 0
    for cid in sorted(drop_by_cluster):
        group = drop_by_cluster[cid]
        # 按距底噪质心从远到近排序，同距离按原下标稳定打破平局。
        group.sort(key=lambda item: (-item[0], item[1]))
        keep_n = min(len(group), math.ceil(len(group) * retain_ratio)) if retain_ratio > 0.0 else 0
        cluster_stats.append({
            "cluster_id": cid, "candidate_count": len(group),
            "boundary_retained_count": keep_n, "excluded_count": len(group) - keep_n,
        })
        boundary_retained += keep_n
        for _, idx in group[keep_n:]:
            excluded_set.add(idx)

    if not mixed_only and not excluded_set:
        raise ValueError(
            f"No Stage-1 samples excluded from {exclude_dir}; confirm at least one drop cluster "
            "or reduce --retain-drop-boundary-ratio"
        )

    active_indices = [idx for idx in range(len(samples)) if idx not in excluded_set and idx not in keep_set]
    keep_indices = sorted(keep_set)
    excluded_indices = sorted(excluded_set)
    if len(active_indices) + len(keep_indices) + len(excluded_indices) != len(samples):
        raise ValueError("Overlapping Stage-2 sample groups")
    if len(active_indices) < n_clusters:
        raise ValueError(
            f"Stage-2 active sample count ({len(active_indices)}) is smaller than --n-clusters ({n_clusters})"
        )

    meta: dict[str, object] = {
        "source_work_dir": str(exclude_dir),
        "retain_drop_boundary_ratio": retain_ratio,
        "total_sample_count": len(samples),
        "train_sample_count": len(active_indices),
        "boundary_retained_count": boundary_retained,
        "excluded_sample_count": len(keep_indices) + len(excluded_indices),
        "mode": mode,
        "confirmed_other_count": forced_count,
        "confirmed_video_count": sum(label == "video" for label in overrides.values()),
        "confirmed_uncertain_count": sum(label == "uncertain" for label in overrides.values()),
        "train_cluster_count": n_clusters,
    }
    split = Stage2Split(active_indices, keep_indices, excluded_indices, meta, reviews)
    meta["output_cluster_count"] = n_clusters + len(split.fixed_groups)
    if mixed_only:
        meta["fixed_keep_sample_count"] = len(keep_indices)
        meta["fixed_drop_sample_count"] = len(excluded_indices)
        meta["fixed_keep_cluster_id"] = meta["fixed_drop_cluster_id"] = None
        for cid, (action, _) in enumerate(split.fixed_groups, n_clusters):
            meta[f"fixed_{action}_cluster_id"] = cid
        # 记录覆写之前的整簇来源，便于回溯。
        source_clusters = {"keep": [], "drop": [], "mixed": []}
        for row in cluster_review_rows:
            action = row.get("decision", "").strip().lower()
            if parse_review_boolean(row.get("mixed", ""), "mixed"):
                action = "mixed"
            if action in source_clusters:
                source_clusters[action].append(int(row["cluster_id"]))
        for action, ids in source_clusters.items():
            meta[f"stage1_{action}_clusters"] = sorted(ids)
    else:
        meta.update(stage1_drop_clusters=sorted(drop_by_cluster), drop_cluster_stats=cluster_stats,
                    excluded_cluster_id=n_clusters)
    logger.info(
        "Stage-2 %s from %s | total=%d | train=%d | fixed_keep=%d | fixed_drop=%d | boundary_retained=%d",
        mode, exclude_dir, len(samples), len(active_indices), len(keep_indices), len(excluded_indices), boundary_retained,
    )
    return split


_EXCLUDED_CHUNK_SIZE = 512


def _merge_stage2_samples(
    args: argparse.Namespace,
    samples: list[H5Sample],
    result: DeepClusterResult,
    split: Stage2Split,
    device: torch.device,
) -> tuple[ReviewResult, np.ndarray]:
    """分块编码固定组并按原始索引恢复全量审核结果。"""
    if not split.fixed_groups:
        return ReviewResult(result.features, result.assignments, result.distances), result.kmeans.cluster_centers_
    total = len(samples)
    full_features = np.empty((total, result.features.shape[1]), dtype=result.features.dtype)
    full_features[split.active_indices] = result.features
    excluded_indices = sorted(split.keep_indices + split.drop_indices)
    with stft_embedding_encoder(
        result.model, device=device, batch_size=args.encode_batch_size, use_amp=args.amp,
    ) as encode:
        for start in range(0, len(excluded_indices), _EXCLUDED_CHUNK_SIZE):
            indices = excluded_indices[start:start + _EXCLUDED_CHUNK_SIZE]
            # 每块仅读取一次，避免为小块重复创建进程池。
            inputs = preload_pooled_stft(
                [samples[i] for i in indices], output_size=StftCNN.input_size, num_workers=1,
            )
            embeddings = encode(inputs)
            del inputs
            bg_transform = getattr(result, "bg_transform", None)
            if bg_transform is not None:
                # 启用背景抑制时同步对固定组施加最终背景变换，保持全量审核特征维度一致。
                full_features[indices] = apply_background_transform_numpy(embeddings, bg_transform)
            else:
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
                    raise ValueError("Stage-2 model produced non-finite or zero-norm features on excluded samples")
                full_features[indices] = embeddings / norms

    # 追加中心仅用于审核距离，不参与 KMeans 预测。
    assignments = np.empty(total, dtype=np.int64)
    assignments[split.active_indices] = result.assignments
    distances = np.empty(total, dtype=np.float64)
    distances[split.active_indices] = result.distances
    centers = [result.kmeans.cluster_centers_]
    for cid, (_, indices) in enumerate(split.fixed_groups, args.n_clusters):
        features = full_features[indices]
        center = features.mean(axis=0, dtype=np.float64).astype(np.float32)
        centers.append(center)
        assignments[indices] = cid
        distances[indices] = np.linalg.norm(features - center, axis=1)
    return ReviewResult(full_features, assignments, distances), np.vstack(centers)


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
        "pool_type": "subband_mil", "use_modulation": True, "mod_tau": model.mod_tau,
        "stft_time_topk": model.stft_time_topk, "periodicity_alpha": model.periodicity_alpha,
        "periodicity_target": model.periodicity_target, "mod_embedding_beta": model.mod_embedding_beta,
        "latent_dim": model.latent_dim, "fused_embedding_dim": model.fused_embedding_dim,
        "mod_embedding_dim": model.mod_embedding_dim,
    }


def _save_results(
    args: argparse.Namespace,
    work_dir: Path,
    samples: list[H5Sample],
    train_result: DeepClusterResult,
    output_result: ReviewResult,
    cluster_centers: np.ndarray,
    fingerprint: str,
    fingerprint_payload: dict[str, object],
    training_seconds: float,
    split: Stage2Split | None = None,
    peak_cuda_memory_mb: float | None = None,
    bg_sample_count: int = 0,
) -> None:
    # 训练期间目录可能已被其他任务写入，落盘前再次检查。
    _check_work_dir(work_dir)
    preset_cluster_reviews = {}
    if split is not None:
        source_name = Path(str(split.metadata["source_work_dir"])).name
        prefix = "stage1_fixed" if args.stage2_mode == "mixed-only" else "stage1_excluded"
        for cid, (action, _) in enumerate(split.fixed_groups, args.n_clusters):
            preset_cluster_reviews[cid] = {
                "decision": action,
                "confirmed": "true",
                "mixed": "false",
                "review_note": f"{prefix}_{action}:{source_name}",
            }
            logger.info("Stage-2 cluster %d pre-marked %s from %s", cid, action, source_name)
    else:
        logger.info("Writing new clustering results with unconfirmed cluster decisions")
    review = write_deepcluster_review(
        work_dir, samples, output_result, fingerprint=fingerprint, seed=args.seed,
        reuse_review_dir=args.reuse_review_dir, previous_samples=split.previous_reviews if split else None,
        preset_cluster_reviews=preset_cluster_reviews,
    )
    architecture = _architecture(train_result.model)
    summary = _training_summary(train_result, args.epochs)
    summary["training_seconds"] = training_seconds
    summary["peak_cuda_memory_mb"] = peak_cuda_memory_mb
    summary["max_forward_batch"] = min(args.batch_size, len(train_result.assignments)) * args.num_views
    if split is not None:
        summary["stage2_filtering"] = split.metadata
    bg_transform = getattr(train_result, "bg_transform", None)
    bg_suppression = {
        "mode": args.bg_suppression_mode,
        "inloop_apply": args.bg_inloop_apply,
        "whiten_eta": float(args.bg_whiten_eta),
        "subspace_rank": int(args.bg_subspace_rank),
        "damped_eps": float(args.bg_damped_eps),
        "bg_sample_count": int(bg_sample_count),
        "bg_effective_rank": None if bg_transform is None else float(bg_transform.effective_rank),
        "output_dim": int(train_result.model.latent_dim if bg_transform is None else bg_transform.output_dim),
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
            "reuse_review_dir": str(args.reuse_review_dir) if args.reuse_review_dir else None,
            "exclude_drop_work_dir": str(args.exclude_drop_work_dir) if args.exclude_drop_work_dir else None,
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
    logger.info("DeepCluster completed %d/%d epochs", len(train_result.history), args.epochs)

    torch.save({
        **metadata,
        "colormap": None,
        "model_state_dict": train_result.model.state_dict(),
        "clip_range": (-5.0, 5.0), "scale_divisor": 5.0,
        "cluster_centers": torch.from_numpy(cluster_centers),
    }, work_dir / "deepcluster.pt")

    tsne = write_deepcluster_tsne(
        work_dir, output_result.features, read_csv_records(work_dir / "deepcluster_assignments.csv"), seed=args.seed
    )
    write_json(work_dir / "training_report.json", {
        "analysis_mode": "deepcluster", **metadata,
        "sample_count": len(samples),
        "history": train_result.history, "review": review, "tsne": tsne,
    })
    logger.info("DeepCluster checkpoint and review materials saved to %s", work_dir)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)
    work_dir = Path(args.work_dir).expanduser()
    _check_work_dir(work_dir)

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

    split = None
    if args.exclude_drop_work_dir is not None:
        split = _resolve_stage2_split(
            args.exclude_drop_work_dir.expanduser(),
            samples,
            fingerprint,
            retain_ratio=args.retain_drop_boundary_ratio, mode=args.stage2_mode,
            n_clusters=args.n_clusters, reuse_review_dir=args.reuse_review_dir,
        )

    work_dir.mkdir(parents=True, exist_ok=True)
    train_samples = samples if split is None else [samples[idx] for idx in split.active_indices]
    train_result, training_seconds = _train(args, train_samples, device, bg_samples=bg_samples)
    peak_mb = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    if split is not None:
        output_result, cluster_centers = _merge_stage2_samples(
            args, samples, train_result, split, device,
        )
    else:
        output_result = ReviewResult(train_result.features, train_result.assignments, train_result.distances)
        cluster_centers = train_result.kmeans.cluster_centers_
    _save_results(
        args, work_dir, samples, train_result, output_result, cluster_centers,
        fingerprint, fingerprint_payload, training_seconds, split=split, peak_cuda_memory_mb=peak_mb,
        bg_sample_count=len(bg_samples) if bg_samples else 0,
    )


if __name__ == "__main__":
    main()
