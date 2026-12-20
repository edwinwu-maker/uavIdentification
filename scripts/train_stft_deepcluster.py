"""训练 D2_D3 v1，每次选择一个 RF 通道并生成独立审核材料。

Usage:
  bash scripts/run_round9.sh
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0 --work-dir outputs/p0 --augment-noise-std-range 0 0.05 --augment-time-mask-prob 0.7 --augment-time-mask-width 24 64 --label-smoothing 0.1 --warmup-epochs 5
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/stft_h5 --rf-channels 0
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 1 --device cuda:0
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 0 --work-dir outputs/rf0_new --reuse-review-dir outputs/D2_D3_rf0
  python scripts/train_stft_deepcluster.py --data-dir outputs/candidates --rf-channels 0 --work-dir outputs/rf0_al --periodicity-target modulation --stft-time-topk 4 --periodicity-alpha 1 --mod-embedding-beta 0.5 --augment-noise-std 0.01 --seed 43
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch

from src.cleaning.clustering import train_deepcluster, validate_training_options
from src.cleaning.dataset import preload_pooled_stft, scan_clean_stft_h5
from src.cleaning.review import compute_dataset_fingerprint, validate_review_fingerprint, write_deepcluster_review
from src.cleaning.visualization import write_deepcluster_tsne
from src.data.labels import UAV_LABELS
from src.models import StftCNN
from src.utils.device import default_device, set_random_seed, setup_device
from src.utils.files import read_csv_records, write_json
from src.utils.logger import log_current_command, logger


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Train D2_D3 v1 on single-channel 512x512 STFT")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--work-dir", help="New output directory (default: outputs/D2_D3_rf0 or outputs/D2_D3_rf1)")
    parser.add_argument("--mod-tau", type=float, default=0.15,
                        help="Positive stabilizer for modulation RMS normalization (default: 0.15)")
    parser.add_argument("--stft-time-topk", type=int, choices=(1, 2, 4), default=1,
                        help="Average the top K temporal peaks per STFT subband (default: 1, original max)")
    parser.add_argument("--periodicity-alpha", type=float, default=0.0,
                        help="Non-negative periodicity gain on subbands (default: 0, disabled)")
    parser.add_argument("--periodicity-target", choices=("fused", "modulation"), default="fused",
                        help="Apply gain after fusion or only to modulation features before fusion")
    parser.add_argument("--mod-embedding-beta", type=float, default=0.0,
                        help="Weight of the independent modulation embedding (default: 0, disabled)")
    parser.add_argument("--labels", nargs="+", type=int, default=list(UAV_LABELS))
    parser.add_argument("--rf-channels", action="append", type=int, choices=(0, 1), required=True,
                        help="Select exactly one RF channel per run")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--inner-epochs", type=int, default=3, help="Training epochs per clustering round")
    parser.add_argument("--n-clusters", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-lr-scale", type=float, default=5.0, help="Cosine head LR multiplier")
    parser.add_argument("--cosine-scale", type=float, default=10.0, help="Cosine classifier logit scale")
    parser.add_argument("--augment-time-roll", action=argparse.BooleanOptionalAction, default=True,
                        help="Randomly circular-shift STFT along time axis during training")
    parser.add_argument("--augment-noise-std", type=float, default=0.0,
                        help="Gaussian jitter std in [-1, 1] scale during training; 0 disables")
    parser.add_argument("--augment-noise-std-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="Uniform per-sample noise std range, exclusive with nonzero fixed std")
    parser.add_argument("--augment-time-mask-prob", type=float, default=0.0,
                        help="Probability of masking one time interval per sample with per-row P20")
    parser.add_argument("--augment-time-mask-width", type=int, nargs=2, default=(24, 64), metavar=("MIN", "MAX"),
                        help="Inclusive time mask width range in frames (default: 24 64)")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Pseudo-label CE smoothing in [0, 1)")
    parser.add_argument("--warmup-epochs", type=int, default=0, help="Linear LR warmup in outer epochs (0 disables)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="Enable CUDA automatic mixed precision (bf16/fp16)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-review-dir", type=Path, default=None,
                        help="Reuse sample reviews from an identical dataset")
    args = parser.parse_args(argv)
    if args.augment_noise_std_range is not None:
        args.augment_noise_std_range = tuple(args.augment_noise_std_range)
    args.augment_time_mask_width = tuple(args.augment_time_mask_width)
    try:
        validate_training_options(
            args.augment_noise_std, args.augment_noise_std_range, args.augment_time_mask_prob,
            args.augment_time_mask_width, args.label_smoothing, args.warmup_epochs, StftCNN.input_size[-1],
        )
    except ValueError as exc:
        parser.error(str(exc))
    if len(args.rf_channels) != 1:
        parser.error("specify --rf-channels exactly once")
    if not math.isfinite(args.periodicity_alpha) or args.periodicity_alpha < 0:
        parser.error("--periodicity-alpha must be finite and non-negative")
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
            "training_report.json", "cluster_review.csv", "sample_review.csv", "cluster_review_sheets",
        }:
            raise FileExistsError(f"Refusing to overwrite {path}. Choose a new --work-dir.")


def main():
    args = parse_args()
    log_current_command(logger)
    if args.encode_batch_size <= 0:
        raise ValueError("encode-batch-size must be positive")
    if not math.isfinite(args.mod_tau) or args.mod_tau <= 0:
        raise ValueError("--mod-tau must be finite and positive")
    input_size = StftCNN.input_size
    if args.n_clusters < 2:
        raise ValueError("n-clusters must be >= 2")
    if not set(args.labels).issubset(UAV_LABELS):
        raise ValueError("labels must be original UAV labels within 1..16")
    rf_channels = args.rf_channels
    work_dir = Path(args.work_dir).expanduser()
    _check_work_dir(work_dir)

    set_random_seed(args.seed)
    device = setup_device(args.device, logger)
    samples = [
        sample for sample in scan_clean_stft_h5(args.data_dir, labels=args.labels)
        if sample.label in args.labels and sample.rf_channel in rf_channels
    ]
    if len(samples) < args.n_clusters:
        raise ValueError("Selected samples must cover n-clusters")
    logger.info("Selected %d UAV samples from labels %s and rf_channels %s",
                len(samples), sorted(set(args.labels)), rf_channels)

    fingerprint, fingerprint_payload = compute_dataset_fingerprint(samples, logger, input_size=input_size)
    if args.reuse_review_dir is not None:
        validate_review_fingerprint(args.reuse_review_dir.expanduser(), fingerprint)
    work_dir.mkdir(parents=True, exist_ok=True)

    preload_start = time.perf_counter()
    stft_tensors = preload_pooled_stft(samples, output_size=input_size, device=device)
    logger.info(
        "Preloaded %d pooled STFT tensors into RAM (%.1f MiB) in %.2fs",
        len(samples), stft_tensors.nbytes / (1024 * 1024), time.perf_counter() - preload_start,
    )

    model = StftCNN(
        mod_tau=args.mod_tau, stft_time_topk=args.stft_time_topk, periodicity_alpha=args.periodicity_alpha,
        periodicity_target=args.periodicity_target, mod_embedding_beta=args.mod_embedding_beta,
    )
    architecture = {
        "input_mode": "stft", "input_size": list(input_size), "stem_type": "asymmetric",
        "pool_type": "subband_mil", "use_modulation": True, "mod_tau": args.mod_tau,
        "stft_time_topk": args.stft_time_topk, "periodicity_alpha": args.periodicity_alpha,
        "periodicity_target": args.periodicity_target, "mod_embedding_beta": args.mod_embedding_beta,
        "latent_dim": model.latent_dim, "fused_embedding_dim": model.fused_embedding_dim,
        "mod_embedding_dim": model.mod_embedding_dim,
    }
    model_config = {
        **architecture, "model_variant": "d2_d3_v1", "in_channels": 1,
        "model_type": "stft_light_cnn", "algorithm": "deepcluster_v1", "feature_transform": "l2",
        "encode_batch_size": args.encode_batch_size,
    }
    logger.info(
        "DeepCluster D2_D3 v1 input=%s mod_tau=%g stft_time_topk=%d periodicity_alpha=%g "
        "periodicity_target=%s mod_embedding_beta=%g latent_dim=%d parameters=%d",
        input_size, args.mod_tau, args.stft_time_topk, args.periodicity_alpha,
        args.periodicity_target, args.mod_embedding_beta, model.latent_dim, sum(p.numel() for p in model.parameters()),
    )

    result = train_deepcluster(
        model, stft_tensors, device=device, batch_size=args.batch_size,
        encode_batch_size=args.encode_batch_size, epochs=args.epochs, n_clusters=args.n_clusters,
        learning_rate=args.learning_rate,
        inner_epochs=args.inner_epochs, head_lr_scale=args.head_lr_scale, cosine_scale=args.cosine_scale,
        augment_time_roll=args.augment_time_roll, augment_noise_std=args.augment_noise_std,
        augment_noise_std_range=args.augment_noise_std_range, augment_time_mask_prob=args.augment_time_mask_prob,
        augment_time_mask_width=args.augment_time_mask_width, label_smoothing=args.label_smoothing,
        warmup_epochs=args.warmup_epochs,
        use_amp=args.amp, seed=args.seed, logger=logger,
    )
    # 训练结束后立即释放预加载张量，避免审核图与 t-SNE 阶段背负额外数 GiB 内存。
    del stft_tensors

    _check_work_dir(work_dir)
    logger.info("Writing new clustering results with unconfirmed cluster decisions")
    review = write_deepcluster_review(
        work_dir, samples, result, fingerprint=fingerprint, seed=args.seed, reuse_review_dir=args.reuse_review_dir
    )
    parameters = vars(args) | architecture | {
        "reuse_review_dir": str(args.reuse_review_dir) if args.reuse_review_dir else None,
    }
    training_summary = {"epochs_requested": args.epochs, "epochs_completed": len(result.history)}
    training_summary["final_initial_nmi"] = result.final_initial_nmi
    # 各维方差之和与全体样本两两平方距离之和成正比，无需构建距离矩阵。
    mod_distance_share = 0.0
    if model.mod_embedding_dim:
        variance = result.features.var(axis=0, dtype="float64")
        mod_distance_share = float(variance[model.fused_embedding_dim:].sum() / variance.sum())
    training_summary["mod_distance_share"] = mod_distance_share
    logger.info("Final mod_distance_share=%.6f", mod_distance_share)
    logger.info("DeepCluster completed %d/%d epochs", len(result.history), args.epochs)

    torch.save({
        **model_config,
        "colormap": None,
        "model_state_dict": result.model.state_dict(),
        "clip_range": (-5.0, 5.0), "scale_divisor": 5.0,
        "dataset_fingerprint": fingerprint, "fingerprint_payload": fingerprint_payload,
        "cluster_centers": torch.from_numpy(result.kmeans.cluster_centers_),
        "parameters": parameters, "training_summary": training_summary,
    }, work_dir / "deepcluster.pt")

    tsne = write_deepcluster_tsne(
        work_dir, result.features, read_csv_records(work_dir / "deepcluster_assignments.csv"), seed=args.seed
    )
    write_json(work_dir / "training_report.json", {
        "analysis_mode": "deepcluster", **model_config,
        "sample_count": len(samples),
        "dataset_fingerprint": fingerprint, "fingerprint_payload": fingerprint_payload,
        "parameters": parameters, "training_summary": training_summary,
        "history": result.history, "review": review, "tsne": tsne,
    })
    logger.info("DeepCluster checkpoint and review materials saved to %s", work_dir)


if __name__ == "__main__":
    main()
