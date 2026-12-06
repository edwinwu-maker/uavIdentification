"""
Convert .mat IQ files -> one .h5 per file with pre-computed stfts.

Each .mat is converted independently to a same-named .h5 in the output
directory.

Output HDF5 structure (per file):
  /stft                 (N, 1, 1024, 1024) float32
  /labels               (N,) int64
  /is_clean             (N,) bool
  /snr_db               (N,) float32
  /source_sample_idx    (N,) int64
  /augmentation_variant (N,) S16
  /rf_channel           (N,) int8
  attrs/noise_profile   clean, random, or mixed-3x

Usage:
  python scripts/precompute_stft_h5.py
  python scripts/precompute_stft_h5.py --data-dir ~/Desktop/dataset/droneRFa
  python scripts/precompute_stft_h5.py --data-dir ... --output-dir ...
  python scripts/precompute_stft_h5.py --data-dir ... --device cuda:0
  python scripts/precompute_stft_h5.py --data-dir ... --device cuda:2 --batch-size 1
  python scripts/precompute_stft_h5.py --data-dir ... --sample-length 10000000
  python scripts/precompute_stft_h5.py --data-dir ... --device mps
  python scripts/precompute_stft_h5.py --data-dir ... --include-labels 0 2 3 4
  python scripts/precompute_stft_h5.py --data-dir ... --noise-profile mixed-3x --snr-low-min -15 --snr-low-max 0 --snr-high-min 0 --snr-high-max 15
  python scripts/precompute_stft_h5.py --data-dir ... --snr-min -5 --snr-max 15 --noise-seed 42
  python scripts/precompute_stft_h5.py --data-dir ... --clean
  python scripts/precompute_stft_h5.py --data-dir ... --cleaning-manifest .../deepcluster_cleaning_manifest.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import h5py
import numpy as np
import torch
from tqdm import tqdm

from src.data.cleaning_manifest import (
    CleaningManifest,
    load_cleaning_manifest,
    read_selected_iq_samples,
)
from src.data.drone_rfa_io import (
    count_iq_samples,
    parse_label,
    rf_channels_from_filename,
)
from src.preprocess.h5_precompute import run_precompute_batch
from src.preprocess.random_snr_awgn import add_random_snr_awgn_with_snr
from src.preprocess.stft import compute_stft
from src.utils.cli import log_current_command
from src.utils.device import default_device
from src.utils.files import get_filename_with_suffix
from src.utils.logger import logger
from src.utils.paths import default_raw_data_dir

# ── Paper parameters (match transforms.py) ──
SAMPLE_LENGTH = 10_000_000
N_FFT = 2048
WIN_LENGTH = 2048
HOP_LENGTH = 1024
OUTPUT_FREQ_BINS = 1024
OUTPUT_TIME_BINS = 1024
SUPPORTED_NOISE_PROFILES = ("random", "mixed-3x")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert .mat IQ → .h5 stft files")
    parser.add_argument("--data-dir", type=str, default=default_raw_data_dir(),
                        help="Directory containing .mat files")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory for output .h5 files (default: <data-dir-parent>/DroneRFa_stft_awgn_random_16class_h5, "
                             "DroneRFa_stft_awgn_mixed3x_16class_h5 for mixed-3x, or "
                             "DroneRFa_stft_16class_h5 with --clean; appends _cleaned before _h5 with --cleaning-manifest)")
    parser.add_argument("--sample-length", type=int, default=SAMPLE_LENGTH,
                        help="Number of IQ samples per output stft")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="STFT batch size")
    parser.add_argument("--device", type=str, default=default_device(),
                        help='Torch device for STFT, e.g. "cpu", "cuda", "cuda:0", or "mps" '
                             '(default: auto-detect cuda/mps, fallback to cpu)')
    parser.add_argument("--include-labels", type=int, nargs="+", default=None,
                        help="Only process these original class labels, e.g. --include-labels 0 2 3 4")
    parser.add_argument("--cleaning-manifest", type=str, default=None,
                        help="Optional deepcluster_cleaning_manifest.csv to precompute only decision==keep IQ samples")
    parser.add_argument("--clean", action="store_true",
                        help="Skip AWGN noise; use clean IQ data for STFT precompute")
    parser.add_argument("--noise-profile", choices=SUPPORTED_NOISE_PROFILES, default="random",
                        help="Noise strategy: one random-AWGN version or clean/low/high mixed 3x")
    parser.add_argument("--snr-min", type=float, default=-5.0,
                        help="Minimum SNR in dB for AWGN")
    parser.add_argument("--snr-max", type=float, default=15.0,
                        help="Maximum SNR in dB for AWGN")
    parser.add_argument("--snr-low-min", type=float, default=-15.0,
                        help="Minimum SNR for the mixed-3x low-SNR version")
    parser.add_argument("--snr-low-max", type=float, default=0.0,
                        help="Maximum SNR for the mixed-3x low-SNR version (exclusive)")
    parser.add_argument("--snr-high-min", type=float, default=0.0,
                        help="Minimum SNR for the mixed-3x high-SNR version")
    parser.add_argument("--snr-high-max", type=float, default=15.0,
                        help="Maximum SNR for the mixed-3x high-SNR version (exclusive)")
    parser.add_argument("--noise-seed", type=int, default=42,
                        help="Seed for deterministic AWGN")
    args = parser.parse_args(argv)

    # 转换前校验噪声范围与互斥选项，避免无效配置进入文件处理。
    if args.snr_min > args.snr_max:
        parser.error("--snr-min must be <= --snr-max")
    if args.snr_low_min >= args.snr_low_max:
        parser.error("--snr-low-min must be < --snr-low-max")
    if args.snr_high_min >= args.snr_high_max:
        parser.error("--snr-high-min must be < --snr-high-max")
    if args.clean and args.noise_profile != "random":
        parser.error("--clean cannot be used with --noise-profile mixed-3x")
    return args


def process_one_mat(
    mat_path: str,
    output_dir: str,
    *,
    sample_length: int,
    batch_size: int,
    device: str,
    noise_profile: str = "random",
    snr_min: float = -5.0,
    snr_max: float = 15.0,
    snr_low_min: float = -15.0,
    snr_low_max: float = 0.0,
    snr_high_min: float = 0.0,
    snr_high_max: float = 15.0,
    noise_seed: int = 42,
    cleaning_manifest: CleaningManifest | None = None,
) -> tuple[str, int]:
    """转换单个 MAT 文件，返回源文件名与写入的单通道 STFT 样本总数。"""

    if noise_profile not in (*SUPPORTED_NOISE_PROFILES, "clean"):
        raise ValueError(f"Unsupported noise profile: {noise_profile}")
    if snr_low_min >= snr_low_max:
        raise ValueError("snr_low_min must be less than snr_low_max")
    if snr_high_min >= snr_high_max:
        raise ValueError("snr_high_min must be less than snr_high_max")

    mat_file = os.path.basename(mat_path)
    out_path = os.path.join(output_dir, get_filename_with_suffix(mat_path, ".h5"))
    label = parse_label(mat_file)
    # 各 RF 通道独立形成样本；背景保留双通道，其他文件沿用指定通道。
    rf_channels = rf_channels_from_filename(mat_file)

    logger.info("Processing: %s", mat_file)
    os.makedirs(output_dir, exist_ok=True)

    with h5py.File(mat_path, "r") as src:
        channel_sample_counts = {
            rf_channel: count_iq_samples(
                src,
                rf_channel=rf_channel,
                sample_length=sample_length,
            )
            for rf_channel in rf_channels
        }

        if cleaning_manifest is None:
            channel_selected_indices = {
                rf_channel: list(range(count))
                for rf_channel, count in channel_sample_counts.items()
            }
        else:
            channel_selected_indices = cleaning_manifest.selected_indices_for_file(
                mat_file,
                channel_sample_counts,
            )

        # mixed-3x 为每条源样本输出 clean、低 SNR、高 SNR 三个版本。
        variants_per_sample = 3 if noise_profile == "mixed-3x" else 1
        num_samples = (
            sum(len(indices) for indices in channel_selected_indices.values())
            * variants_per_sample
        )
        if cleaning_manifest is not None and num_samples == 0:
            logger.info("Skipping %s: no keep samples in cleaning manifest", mat_file)
            return mat_file, 0
        if noise_profile == "mixed-3x":
            variant_specs = (
                ("clean", True, None, None),
                ("snr_low", False, snr_low_min, snr_low_max),
                ("snr_high", False, snr_high_min, snr_high_max),
            )
        elif noise_profile == "clean":
            variant_specs = (("clean", True, None, None),)
        else:
            variant_specs = (("random", False, snr_min, snr_max),)

        # 输入和输出均由上下文管理器关闭，读取或特征计算失败时也释放句柄。
        with h5py.File(out_path, "w") as h5f:
            h5f.create_dataset(
                "stft", shape=(num_samples, 1, OUTPUT_FREQ_BINS, OUTPUT_TIME_BINS),
                chunks=(1, 1, OUTPUT_FREQ_BINS, OUTPUT_TIME_BINS), dtype="f4",
            )
            h5f.create_dataset(
                "labels", shape=(num_samples,), chunks=None, dtype="i8",
            )
            h5f.create_dataset("is_clean", shape=(num_samples,), dtype="?")
            h5f.create_dataset("snr_db", shape=(num_samples,), dtype="f4")
            h5f.create_dataset("source_sample_idx", shape=(num_samples,), dtype="i8")
            h5f.create_dataset("rf_channel", shape=(num_samples,), dtype="i1")
            h5f.create_dataset("augmentation_variant", shape=(num_samples,), dtype="S16")
            h5f.attrs["noise_profile"] = noise_profile
            h5f.attrs["sample_length"] = sample_length
            h5f.attrs["n_fft"] = N_FFT
            h5f.attrs["win_length"] = WIN_LENGTH
            h5f.attrs["hop_length"] = HOP_LENGTH
            h5f.attrs["source_freq_bins"] = N_FFT
            h5f.attrs["source_time_bins"] = sample_length // HOP_LENGTH + 1
            h5f.attrs["output_freq_bins"] = OUTPUT_FREQ_BINS
            h5f.attrs["output_time_bins"] = OUTPUT_TIME_BINS
            if cleaning_manifest is not None:
                h5f.attrs["cleaning_manifest"] = cleaning_manifest.path.name
                h5f.attrs["cleaning_manifest_sha256"] = cleaning_manifest.sha256

            channel_offset = 0
            for rf_channel, selected_indices in channel_selected_indices.items():
                batch_positions = range(0, len(selected_indices), batch_size)
                for batch_pos in tqdm(
                    batch_positions,
                    total=len(batch_positions),
                    desc=f"  {mat_file} RF{rf_channel}",
                ):
                    batch_source_indices = selected_indices[batch_pos : batch_pos + batch_size]
                    chunk_iq = read_selected_iq_samples(
                        src,
                        rf_channel=rf_channel,
                        sample_length=sample_length,
                        sample_indices=batch_source_indices,
                    )
                    # 以 (B, 1, L) 在指定设备批量处理，仅读取被保留的 IQ 片段。
                    chunk_iq = torch.as_tensor(chunk_iq, dtype=torch.complex64, device=device)
                    source_indices = np.asarray(batch_source_indices, dtype=np.int64)
                    local_positions = np.arange(
                        batch_pos, batch_pos + len(batch_source_indices), dtype=np.int64
                    )
                    for variant_idx, (variant_name, is_clean, range_min, range_max) in enumerate(
                        variant_specs
                    ):
                        variant_iq = chunk_iq
                        sampled_snrs = torch.full(
                            (len(source_indices),), float("nan"), dtype=torch.float32, device=device
                        )
                        if not is_clean:
                            # 使用批首源样本索引保持 batch_size=1 及未过滤场景下的加噪身份一致。
                            variant_iq, sampled_snrs = add_random_snr_awgn_with_snr(
                                chunk_iq,
                                file_id=f"{mat_file}:RF{rf_channel}",
                                start_idx=int(batch_source_indices[0]),
                                snr_min=float(range_min),
                                snr_max=float(range_max),
                                noise_seed=noise_seed,
                                variant_idx=variant_idx,
                                device=device,
                            )

                        batch_stft = compute_stft(
                            variant_iq,
                            device,
                            n_fft=N_FFT,
                            win_length=WIN_LENGTH,
                            hop_length=HOP_LENGTH,
                            output_freq_bins=OUTPUT_FREQ_BINS,
                            output_time_bins=OUTPUT_TIME_BINS,
                        ).cpu().numpy()
                        # 稠密写入输出行，source_sample_idx 保留原始通道内 IQ 索引。
                        output_indices = (
                            channel_offset + local_positions * variants_per_sample + variant_idx
                        )
                        h5f["stft"][output_indices] = batch_stft
                        h5f["labels"][output_indices] = label
                        h5f["is_clean"][output_indices] = is_clean
                        h5f["snr_db"][output_indices] = sampled_snrs.cpu().numpy()
                        h5f["source_sample_idx"][output_indices] = source_indices
                        h5f["rf_channel"][output_indices] = rf_channel
                        h5f["augmentation_variant"][output_indices] = variant_name
                channel_offset += len(selected_indices) * variants_per_sample

    logger.info("Done: %s -> %d stfts", mat_file, num_samples)
    return mat_file, num_samples


def main() -> None:
    # 解析并校验参数，记录实际执行命令。
    args = parse_args()
    log_current_command(logger)

    cleaning_manifest = (
        load_cleaning_manifest(args.cleaning_manifest) if args.cleaning_manifest else None
    )

    # 未指定输出目录时，按噪声模式与是否清洗选择数据目录同级的独立产物目录。
    data_dir = os.path.expanduser(args.data_dir)
    output_suffix = "_cleaned_h5" if cleaning_manifest is not None else "_h5"
    if args.output_dir:
        output_dir = os.path.expanduser(args.output_dir)
    elif args.clean:
        output_dir = str(Path(data_dir).parent / f"DroneRFa_stft_16class{output_suffix}")
    elif args.noise_profile == "mixed-3x":
        output_dir = str(Path(data_dir).parent / f"DroneRFa_stft_awgn_mixed3x_16class{output_suffix}")
    else:
        output_dir = str(Path(data_dir).parent / f"DroneRFa_stft_awgn_random_16class{output_suffix}")

    # 沿用既有 CUDA 简写解析，其他设备字符串原样传给计算回调。
    device = "cuda:0" if args.device == "cuda" else args.device
    logger.info("Using device: %s", device)

    # 共享批处理器负责文件筛选，单文件回调负责分批计算与 H5 写入。
    os.makedirs(output_dir, exist_ok=True)
    run_precompute_batch(
        data_dir,
        output_dir,
        process_one_mat=process_one_mat,
        process_kwargs={
            "sample_length": args.sample_length,
            "batch_size": args.batch_size,
            "device": device,
            "noise_profile": "clean" if args.clean else args.noise_profile,
            "snr_min": args.snr_min,
            "snr_max": args.snr_max,
            "snr_low_min": args.snr_low_min,
            "snr_low_max": args.snr_low_max,
            "snr_high_min": args.snr_high_min,
            "snr_high_max": args.snr_high_max,
            "noise_seed": args.noise_seed,
        },
        include_labels=args.include_labels,
        cleaning_manifest=cleaning_manifest,
        log_label="stfts",
    )


if __name__ == "__main__":
    main()
