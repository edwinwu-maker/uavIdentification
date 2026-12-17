"""随机初始化训练 STFT DeepCluster；使用轻量 CNN 与 L2 归一化聚类。

Usage:
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/clean_stft_h5
  python scripts/train_stft_deepcluster.py --data-dir ... --input-size 512 256 --stem-type asymmetric --pool-type avgmax --batch-size 16 --encode-batch-size 16 --amp --work-dir outputs/stft_asym_512x256
  python scripts/train_stft_deepcluster.py --data-dir ... --input-size 512 512 --stem-type asymmetric --pool-type subband_mil --encode-batch-size 32 --work-dir outputs/stft_subband_mil
  python scripts/train_stft_deepcluster.py --data-dir ... --input-size 512 512 --stem-type asymmetric --pool-type subband_mil --use-modulation --mod-tau 0.15 --encode-batch-size 32 --work-dir outputs/stft_subband_modulation
  python scripts/train_stft_deepcluster.py --data-dir ... --input-size 512 512 --stem-type asymmetric --pool-type subband_mil_v15 --use-modulation --mod-tau 0.15 --encode-batch-size 64 --work-dir outputs/stft_subband_mil_v15
  python scripts/train_stft_deepcluster.py --data-dir ... --input-size 512 512 --stem-type asymmetric --pool-type subband_mil_v16a --use-modulation --mod-tau 0.15 --encode-batch-size 64 --work-dir outputs/stft_subband_mil_v16a
  python scripts/train_stft_deepcluster.py --data-dir ... --input-size 512 512 --stem-type asymmetric --pool-type subband_mil_v16b --use-modulation --mod-tau 0.15 --encode-batch-size 64 --work-dir outputs/stft_subband_mil_v16b
  python scripts/train_stft_deepcluster.py --data-dir ... --device cuda:0 --work-dir outputs/stft_deepcluster
  python scripts/train_stft_deepcluster.py --data-dir ... --device cuda:0 --batch-size 64 --amp --work-dir outputs/stft_deepcluster_amp
  python scripts/train_stft_deepcluster.py --data-dir ... --labels 4 6 8 --n-clusters 16
  python scripts/train_stft_deepcluster.py --data-dir ... --rf-channels 0 --epochs 30 --inner-epochs 3 --n-clusters 12 --work-dir outputs/stft_deepcluster_ch0
  ~/venv-3.12/bin/python scripts/train_stft_deepcluster.py --data-dir ... --input-mode rgb --work-dir outputs/stft_deepcluster_rgb
  python scripts/train_stft_deepcluster.py --data-dir ... --reuse-review-dir outputs/stft_deepcluster_reference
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

from src.cleaning.clustering import train_deepcluster
from src.cleaning.dataset import make_jet_rgb_lut, preload_pooled_stft, scan_clean_stft_h5
from src.cleaning.review import compute_dataset_fingerprint, validate_review_fingerprint, write_deepcluster_review
from src.cleaning.visualization import write_deepcluster_tsne
from src.data.labels import DEFAULT_CLEANING_LABELS, UAV_LABELS
from src.models import StftCNN
from src.utils.device import default_device, set_random_seed, setup_device
from src.utils.files import read_csv_records, write_json
from src.utils.logger import log_current_command, logger

DEFAULT_RF_CHANNELS = (0, 1)
MODULATION_REQUIRED_POOLS = ("subband_mil_v15", "subband_mil_v16a", "subband_mil_v16b")


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Train STFT DeepCluster and create development review materials")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--work-dir", default="outputs/stft_deepcluster")
    parser.add_argument("--input-mode", choices=("stft", "rgb"), default="stft",
                        help="Single-channel STFT matrix (default) or jet RGB pixels after pooling")
    parser.add_argument("--input-size", nargs=2, type=int, choices=(256, 512), default=[256, 256],
                        metavar=("FREQ", "TIME"), help="Pooled frequency and time bins (each 256 or 512)")
    parser.add_argument("--stem-type", choices=("standard", "standard_maxpool", "asymmetric"), default="standard")
    parser.add_argument("--pool-type", choices=("avg", "avgmax", "subband_mil", *MODULATION_REQUIRED_POOLS),
                        default="avg", help=f"{', '.join(MODULATION_REQUIRED_POOLS)} require "
                                            "--input-mode stft and --use-modulation")
    parser.add_argument("--use-modulation", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable modulation features for single-channel STFT with subband MIL pooling")
    parser.add_argument("--mod-tau", type=float, default=0.15,
                        help="Positive stabilizer for modulation RMS normalization (default: 0.15)")
    parser.add_argument("--labels", nargs="+", type=int, default=list(DEFAULT_CLEANING_LABELS))
    parser.add_argument("--rf-channels", nargs="+", type=int, choices=DEFAULT_RF_CHANNELS,
                        default=list(DEFAULT_RF_CHANNELS), help="RF channels to include (default: 0 1)")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encode-batch-size", type=int, default=None,
                        help="Batch size for full-dataset encoding (default: max(4 * batch_size, 256))")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--inner-epochs", type=int, default=3, help="Training epochs per clustering round")
    parser.add_argument("--n-clusters", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-lr-scale", type=float, default=5.0, help="Cosine head LR multiplier")
    parser.add_argument("--cosine-scale", type=float, default=10.0, help="Cosine classifier logit scale")
    parser.add_argument("--augment-time-roll", action=argparse.BooleanOptionalAction, default=True,
                        help="Randomly circular-shift STFT along time axis during training")
    parser.add_argument("--augment-noise-std", type=float, default=0.05,
                        help="Gaussian jitter std in [-1, 1] scale during training; 0 disables")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable CUDA automatic mixed precision (bf16/fp16)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-review-dir", type=Path, default=None,
                        help="Reuse sample reviews from an identical dataset")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    log_current_command(logger)
    if args.encode_batch_size is not None and args.encode_batch_size <= 0:
        raise ValueError("encode-batch-size must be positive")
    if not math.isfinite(args.mod_tau) or args.mod_tau <= 0:
        raise ValueError("--mod-tau must be finite and positive")
    if args.pool_type in MODULATION_REQUIRED_POOLS:
        if not args.use_modulation or args.input_mode != "stft":
            raise ValueError(f"--pool-type {args.pool_type} requires --input-mode stft and --use-modulation")
    elif args.use_modulation and (args.pool_type != "subband_mil" or args.input_mode != "stft"):
        raise ValueError("--use-modulation requires a subband MIL --pool-type and --input-mode stft")
    input_size = tuple(args.input_size)
    if args.n_clusters < 2:
        raise ValueError("n-clusters must be >= 2")
    if not set(args.labels).issubset(UAV_LABELS):
        raise ValueError("labels must be original UAV labels within 1..16")
    rf_channels = sorted(set(args.rf_channels))
    if not rf_channels or not set(rf_channels).issubset(set(DEFAULT_RF_CHANNELS)):
        raise ValueError("rf-channels must be within 0..1")

    set_random_seed(args.seed)
    device = setup_device(args.device, logger)
    samples = [
        sample for sample in scan_clean_stft_h5(args.data_dir)
        if sample.label in args.labels and sample.rf_channel in rf_channels
    ]
    if len(samples) < args.n_clusters:
        raise ValueError("Selected samples must cover n-clusters")
    logger.info("Selected %d UAV samples from labels %s and rf_channels %s",
                len(samples), sorted(set(args.labels)), rf_channels)

    fingerprint, fingerprint_payload = compute_dataset_fingerprint(samples, logger, input_size=input_size)
    if args.reuse_review_dir is not None:
        validate_review_fingerprint(args.reuse_review_dir.expanduser(), fingerprint)
    work_dir = Path(args.work_dir).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)

    preload_start = time.perf_counter()
    stft_tensors = preload_pooled_stft(samples, output_size=input_size, device=device)
    logger.info(
        "Preloaded %d pooled STFT tensors into RAM (%.1f MiB) in %.2fs",
        len(samples), stft_tensors.nbytes / (1024 * 1024), time.perf_counter() - preload_start,
    )
    rgb_lut = make_jet_rgb_lut() if args.input_mode == "rgb" else None

    model = StftCNN(in_channels=3 if args.input_mode == "rgb" else 1,
                    stem_type=args.stem_type, pool_type=args.pool_type,
                    use_modulation=args.use_modulation, mod_tau=args.mod_tau)
    model_config = {
        "model_type": "stft_light_cnn", "algorithm": "deepcluster_v1", "feature_transform": "l2",
        "input_size": fingerprint_payload["preprocessing"]["input_size"],
        "stem_type": model.stem_type, "pool_type": model.pool_type, "encode_batch_size": args.encode_batch_size,
        "use_modulation": args.use_modulation, "mod_tau": args.mod_tau,
    }
    logger.info("DeepCluster backbone: %s input=%s (F,T)=%s stem=%s pool=%s use_modulation=%s mod_tau=%g "
                "latent_dim=%d parameters=%d",
                model_config["model_type"], args.input_mode, input_size, model.stem_type, model.pool_type,
                args.use_modulation, args.mod_tau, model.latent_dim, sum(p.numel() for p in model.parameters()))

    result = train_deepcluster(
        model, stft_tensors, device=device, batch_size=args.batch_size, rgb_lut=rgb_lut,
        encode_batch_size=args.encode_batch_size, epochs=args.epochs, n_clusters=args.n_clusters,
        learning_rate=args.learning_rate,
        inner_epochs=args.inner_epochs, head_lr_scale=args.head_lr_scale, cosine_scale=args.cosine_scale,
        augment_time_roll=args.augment_time_roll, augment_noise_std=args.augment_noise_std,
        use_amp=args.amp, seed=args.seed, logger=logger,
    )

    logger.info("Writing new clustering results; all cluster decisions will reset to unconfirmed quarantine")
    review = write_deepcluster_review(
        work_dir, samples, result, fingerprint=fingerprint, seed=args.seed, reuse_review_dir=args.reuse_review_dir
    )
    parameters = vars(args) | {
        "rf_channels": rf_channels,
        "reuse_review_dir": str(args.reuse_review_dir) if args.reuse_review_dir else None,
    }
    training_summary = {"epochs_requested": args.epochs, "epochs_completed": len(result.history)}
    logger.info("DeepCluster completed %d/%d epochs", len(result.history), args.epochs)

    torch.save({
        **model_config,
        "input_mode": args.input_mode, "in_channels": model.in_channels,
        "colormap": "jet" if args.input_mode == "rgb" else None,
        "model_state_dict": result.model.state_dict(), "latent_dim": model.latent_dim,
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
