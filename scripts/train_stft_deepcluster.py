"""随机初始化训练 STFT DeepCluster；使用轻量 CNN 与 L2 归一化聚类。

Usage:
  ~/Desktop/venv/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/clean_stft_h5
  python scripts/train_stft_deepcluster.py --data-dir ... --device cuda:0 --work-dir outputs/stft_deepcluster
  python scripts/train_stft_deepcluster.py --data-dir ... --device cuda:0 --batch-size 64 --amp --work-dir outputs/stft_deepcluster_amp
  python scripts/train_stft_deepcluster.py --data-dir ... --labels 4 6 8 --n-clusters 16
  python scripts/train_stft_deepcluster.py --data-dir ... --rf-channels 0 --epochs 30 --inner-epochs 3 --n-clusters 12 --work-dir outputs/stft_deepcluster_ch0
  ~/Desktop/venv/bin/python scripts/train_stft_deepcluster.py --data-dir ... --input-mode rgb --work-dir outputs/stft_deepcluster_rgb
  python scripts/train_stft_deepcluster.py --data-dir ... --reuse-review-dir outputs/stft_deepcluster_reference
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch

from src.data.deepcluster_review import compute_dataset_fingerprint, write_deepcluster_review
from src.data.deepcluster_visualization import write_deepcluster_tsne
from src.data.stft_clustering import make_jet_rgb_lut, preload_pooled_stft, scan_clean_stft_h5
from src.models import StftCNN
from src.training.deepcluster import train_deepcluster
from src.utils.device import default_device, set_random_seed, setup_device
from src.utils.files import read_csv_records, write_json
from src.utils.logger import log_current_command, logger

DEFAULT_LABELS = (1, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16)
DEFAULT_RF_CHANNELS = (0, 1)


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Train STFT DeepCluster and create development review materials")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--work-dir", default="outputs/stft_deepcluster")
    parser.add_argument("--input-mode", choices=("stft", "rgb"), default="stft",
                        help="Single-channel STFT matrix (default) or jet RGB pixels after pooling")
    parser.add_argument("--labels", nargs="+", type=int, default=list(DEFAULT_LABELS))
    parser.add_argument("--rf-channels", nargs="+", type=int, choices=DEFAULT_RF_CHANNELS,
                        default=list(DEFAULT_RF_CHANNELS), help="RF channels to include (default: 0 1)")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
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
    if args.n_clusters < 2:
        raise ValueError("n-clusters must be >= 2")
    if not set(args.labels).issubset(set(range(1, 17))):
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

    fingerprint, fingerprint_payload = compute_dataset_fingerprint(samples, logger)
    work_dir = Path(args.work_dir).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)

    preload_start = time.perf_counter()
    stft_tensors = preload_pooled_stft(samples, device=device)
    logger.info(
        "Preloaded %d pooled STFT tensors into RAM (%.1f MiB) in %.2fs",
        len(samples), stft_tensors.nbytes / (1024 * 1024), time.perf_counter() - preload_start,
    )
    rgb_lut = make_jet_rgb_lut() if args.input_mode == "rgb" else None

    model_type, algorithm, feature_transform = "stft_light_cnn", "deepcluster_v1", "l2"
    model = StftCNN(in_channels=3 if args.input_mode == "rgb" else 1)
    logger.info("DeepCluster backbone: %s (amp=%s)", model_type, args.amp)

    result = train_deepcluster(
        model, stft_tensors, device=device, batch_size=args.batch_size, rgb_lut=rgb_lut,
        epochs=args.epochs, n_clusters=args.n_clusters, learning_rate=args.learning_rate,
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
        "model_type": model_type, "algorithm": algorithm, "feature_transform": feature_transform,
        "input_mode": args.input_mode, "in_channels": model.in_channels,
        "colormap": "jet" if args.input_mode == "rgb" else None,
        "model_state_dict": result.model.state_dict(), "latent_dim": model.latent_dim,
        "input_size": 256, "clip_range": (-5.0, 5.0), "scale_divisor": 5.0,
        "dataset_fingerprint": fingerprint, "fingerprint_payload": fingerprint_payload,
        "cluster_centers": torch.from_numpy(result.kmeans.cluster_centers_),
        "parameters": parameters, "training_summary": training_summary,
    }, work_dir / "deepcluster.pt")

    tsne = write_deepcluster_tsne(
        work_dir, result.features, read_csv_records(work_dir / "deepcluster_assignments.csv"), seed=args.seed
    )
    write_json(work_dir / "training_report.json", {
        "analysis_mode": "deepcluster", "model_type": model_type,
        "algorithm": algorithm, "feature_transform": feature_transform,
        "sample_count": len(samples),
        "dataset_fingerprint": fingerprint, "fingerprint_payload": fingerprint_payload,
        "parameters": parameters, "training_summary": training_summary,
        "history": result.history, "review": review, "tsne": tsne,
    })
    logger.info("DeepCluster checkpoint and review materials saved to %s", work_dir)


if __name__ == "__main__":
    main()
