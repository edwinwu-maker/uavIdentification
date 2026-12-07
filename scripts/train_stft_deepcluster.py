"""随机初始化训练 STFT DeepCluster；使用轻量 CNN 与 L2 归一化聚类。

Usage:
  ~/Desktop/venv/bin/python scripts/train_stft_deepcluster.py --data-dir /path/to/clean_stft_h5
  python scripts/train_stft_deepcluster.py --data-dir ... --device cuda:0 --work-dir outputs/stft_deepcluster
  python scripts/train_stft_deepcluster.py --data-dir ... --device cuda:0 --batch-size 64 --amp --work-dir outputs/stft_deepcluster_amp
  python scripts/train_stft_deepcluster.py --data-dir ... --labels 4 6 8 --n-clusters 16
  python scripts/train_stft_deepcluster.py --data-dir ... --rf-channels 0 --epochs 30 --inner-epochs 3 --n-clusters 12 --work-dir outputs/stft_deepcluster_ch0
  python scripts/train_stft_deepcluster.py --data-dir ... --rf-channels 1 --epochs 30 --inner-epochs 3 --n-clusters 12 --augment-noise-std 0.05 --work-dir outputs/stft_deepcluster_ch1
  python scripts/train_stft_deepcluster.py --data-dir ... --rf-channels 1 --no-augment-time-roll --augment-noise-std 0.0 --work-dir outputs/stft_deepcluster_ch1_noaug
  ~/Desktop/venv/bin/python scripts/train_stft_deepcluster.py --data-dir ... --input-mode rgb --work-dir outputs/stft_deepcluster_rgb
  python scripts/train_stft_deepcluster.py --data-dir ... --reuse-review-dir outputs/stft_deepcluster_reference
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch
import numpy as np
from torch.utils.data import DataLoader

from src.data.deepcluster_review import compute_dataset_fingerprint, write_deepcluster_review
from src.data.deepcluster_visualization import write_deepcluster_tsne
from src.data.stft_clustering import CleanStftClusteringDataset, scan_clean_stft_h5
from src.models import StftCNN
from src.training.deepcluster import train_deepcluster
from src.utils.cli import log_current_command
from src.utils.device import default_device, setup_device
from src.utils.logger import logger
from src.utils.files import read_csv_records
from src.utils.random import set_random_seed

DEFAULT_LABELS = (4, 6, 8, 10, 11, 12, 13, 14, 15, 16)
DEFAULT_RF_CHANNELS = (0, 1)


def parse_args():
    parser = argparse.ArgumentParser(description="Train STFT DeepCluster and create development review materials")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--work-dir", default="outputs/stft_deepcluster")
    parser.add_argument("--input-mode", choices=("stft", "rgb"), default="stft",
                        help="Single-channel STFT matrix (default) or jet RGB pixels after pooling")
    parser.add_argument("--labels", nargs="+", type=int, default=list(DEFAULT_LABELS))
    parser.add_argument("--rf-channels", nargs="+", type=int, choices=DEFAULT_RF_CHANNELS,
                        default=list(DEFAULT_RF_CHANNELS),
                        help="RF channels to include (0, 1, or both; default: 0 1)")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--inner-epochs", type=int, default=3,
                        help="Number of training epochs per clustering round (default: 3)")
    parser.add_argument("--n-clusters", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--head-lr-scale", type=float, default=5.0,
                        help="Learning rate multiplier for the per-round cosine head (default: 5.0)")
    parser.add_argument("--cosine-scale", type=float, default=10.0,
                        help="Inverse temperature scale for cosine classifier logits (default: 10.0)")
    parser.add_argument("--augment-time-roll", action=argparse.BooleanOptionalAction, default=True,
                        help="Randomly circular-shift STFT along the time axis during training (default: enabled)")
    parser.add_argument("--augment-noise-std", type=float, default=0.05,
                        help="Gaussian jitter std in [-1, 1] input scale during training; 0 disables (default: 0.05)")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable CUDA automatic mixed precision (bf16/fp16) during training and encoding (default: disabled)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reuse-review-dir", type=Path, default=None,
                        help="Reuse sample reviews from an identical dataset")
    return parser.parse_args()


def main():
    args = parse_args()
    log_current_command(logger)
    for name in ("batch_size", "epochs", "inner_epochs", "n_clusters"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name.replace('_', '-')} must be positive")
    if args.num_workers < 0 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("num-workers must be non-negative and learning-rate must be positive")
    if not np.isfinite(args.head_lr_scale) or args.head_lr_scale <= 0:
        raise ValueError("head-lr-scale must be positive")
    if not np.isfinite(args.cosine_scale) or args.cosine_scale <= 0:
        raise ValueError("cosine-scale must be positive")
    if not np.isfinite(args.augment_noise_std) or args.augment_noise_std < 0:
        raise ValueError("augment-noise-std must be non-negative")
    if args.n_clusters < 2:
        raise ValueError("n-clusters must be >= 2")
    if not set(args.labels).issubset(set(range(2, 17))):
        raise ValueError("labels must be original UAV labels within 2..16")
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
    logger.info(
        "Selected %d UAV samples from labels %s and rf_channels %s",
        len(samples), sorted(set(args.labels)), rf_channels,
    )
    fingerprint, fingerprint_payload = compute_dataset_fingerprint(samples, logger)
    work_dir = Path(args.work_dir).expanduser()
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset = CleanStftClusteringDataset(samples, input_mode=args.input_mode)

    try:
        preload_start = time.perf_counter()
        cached_stft = dataset.preload(device=device)
        preload_elapsed = time.perf_counter() - preload_start
        cache_mib = cached_stft.nbytes / (1024 * 1024)
        logger.info(
            "Preloaded %d pooled STFT tensors into RAM (%.1f MiB) in %.2fs",
            len(dataset), cache_mib, preload_elapsed,
        )
        loader_kwargs = {"batch_size": args.batch_size, "num_workers": args.num_workers,
                         "pin_memory": device.type == "cuda"}
        inference_loader = DataLoader(dataset, shuffle=False, **loader_kwargs)
        # 每次从随机 CNN 编码器开始。
        model_type = "stft_light_cnn"
        algorithm = "deepcluster_v1"
        feature_transform = "l2"
        model = StftCNN(in_channels=3 if args.input_mode == "rgb" else 1)

        logger.info("DeepCluster backbone: %s (amp=%s)", model_type, args.amp)

        # 交替聚类与伪标签训练，返回最终模型、特征、聚类结果及训练历史。
        result = train_deepcluster(
            model, inference_loader, device=device, epochs=args.epochs,
            n_clusters=args.n_clusters,
            learning_rate=args.learning_rate,
            inner_epochs=args.inner_epochs,
            head_lr_scale=args.head_lr_scale,
            cosine_scale=args.cosine_scale,
            augment_time_roll=args.augment_time_roll,
            augment_noise_std=args.augment_noise_std,
            use_amp=args.amp,
            seed=args.seed, logger=logger,
        )

        logger.info("Writing new clustering results; all cluster decisions will reset to unconfirmed quarantine")

        # 生成簇与样本复核材料，复用已有样本审核并重置整簇处置确认。
        review = write_deepcluster_review(work_dir, samples, result, fingerprint=fingerprint,
                                         seed=args.seed,
                                         reuse_review_dir=args.reuse_review_dir)
        
        parameters = vars(args) | {
            "rf_channels": rf_channels,
            "reuse_review_dir": str(args.reuse_review_dir) if args.reuse_review_dir else None,
        }
        training_summary = {
            "epochs_requested": args.epochs, "epochs_completed": len(result.history),
        }

        logger.info("DeepCluster completed %d/%d epochs", len(result.history), args.epochs)
        
        # 保存模型权重、预处理配置及聚类中心，供后续恢复与推理。
        torch.save({"model_type": model_type, "algorithm": algorithm,
                    "feature_transform": feature_transform,
                    "input_mode": args.input_mode, "in_channels": model.in_channels,
                    "colormap": "jet" if args.input_mode == "rgb" else None,
                    "model_state_dict": result.model.state_dict(), "latent_dim": model.latent_dim,
                    "input_size": 256, "clip_range": (-5.0, 5.0), "scale_divisor": 5.0,
                    "dataset_fingerprint": fingerprint, "fingerprint_payload": fingerprint_payload,
                    "cluster_centers": torch.from_numpy(result.kmeans.cluster_centers_),
                    "parameters": parameters, "training_summary": training_summary},
                   work_dir / "deepcluster.pt")
        # 基于最终聚类特征和样本归属生成 t-SNE 可视化。
        tsne = write_deepcluster_tsne(
            work_dir, result.features, read_csv_records(work_dir / "deepcluster_assignments.csv"),
            seed=args.seed,
        )
        # 汇总训练配置、数据指纹、训练历史及审核与可视化统计。
        report = {"analysis_mode": "deepcluster", "model_type": model_type,
                  "algorithm": algorithm, "feature_transform": feature_transform,
                  "sample_count": len(samples),
                  "dataset_fingerprint": fingerprint, "fingerprint_payload": fingerprint_payload,
                  "parameters": parameters,
                  "training_summary": training_summary,
                  "history": result.history, "review": review, "tsne": tsne}
        # 将汇总报告写入 JSON 文件，供后续追溯与分析。
        with (work_dir / "training_report.json").open("w", encoding="utf-8") as destination:
            json.dump(report, destination, ensure_ascii=False, indent=2, allow_nan=False)
        
        logger.info("DeepCluster checkpoint and review materials saved to %s", work_dir)
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
