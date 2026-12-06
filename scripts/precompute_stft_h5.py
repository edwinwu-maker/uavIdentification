"""
Convert .mat IQ files -> one .h5 per file with pre-computed stfts.

Each .mat is converted independently to a same-named .h5 in the output
directory.

Output HDF5 structure (per file):
  /stft                 (N, 1, 1024, 1024) float32
  /labels               (N,) int64
  /source_sample_idx    (N,) int64
  /rf_channel           (N,) int8

Usage:
  python scripts/precompute_stft_h5.py
  python scripts/precompute_stft_h5.py --data-dir ~/Desktop/dataset/droneRFa
  python scripts/precompute_stft_h5.py --data-dir ... --output-dir ...
  python scripts/precompute_stft_h5.py --data-dir ... --device cuda:0
  python scripts/precompute_stft_h5.py --data-dir ... --device cuda:2 --batch-size 1
  python scripts/precompute_stft_h5.py --data-dir ... --sample-length 10000000
  python scripts/precompute_stft_h5.py --data-dir ... --device mps
  python scripts/precompute_stft_h5.py --data-dir ... --include-labels 0 2 3 4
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert .mat IQ → .h5 stft files")
    parser.add_argument("--data-dir", type=str, default=default_raw_data_dir(),
                        help="Directory containing .mat files")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory for output .h5 files (default: <data-dir-parent>/DroneRFa_stft_16class_h5; "
                             "appends _cleaned before _h5 with --cleaning-manifest)")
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
    return parser.parse_args(argv)


def process_one_mat(
    mat_path: str,
    output_dir: str,
    *,
    sample_length: int,
    batch_size: int,
    device: str,
    cleaning_manifest: CleaningManifest | None = None,
) -> tuple[str, int]:
    """转换单个 MAT 文件，返回源文件名与写入的单通道 STFT 样本总数。"""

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

        num_samples = sum(len(indices) for indices in channel_selected_indices.values())
        if cleaning_manifest is not None and num_samples == 0:
            logger.info("Skipping %s: no keep samples in cleaning manifest", mat_file)
            return mat_file, 0

        # 输入和输出均由上下文管理器关闭，读取或特征计算失败时也释放句柄。
        with h5py.File(out_path, "w") as h5f:
            h5f.create_dataset(
                "stft", shape=(num_samples, 1, OUTPUT_FREQ_BINS, OUTPUT_TIME_BINS),
                chunks=(1, 1, OUTPUT_FREQ_BINS, OUTPUT_TIME_BINS), dtype="f4",
            )
            h5f.create_dataset(
                "labels", shape=(num_samples,), chunks=None, dtype="i8",
            )
            h5f.create_dataset("source_sample_idx", shape=(num_samples,), dtype="i8")
            h5f.create_dataset("rf_channel", shape=(num_samples,), dtype="i1")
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

                    batch_stft = compute_stft(
                        chunk_iq,
                        device,
                        n_fft=N_FFT,
                        win_length=WIN_LENGTH,
                        hop_length=HOP_LENGTH,
                        output_freq_bins=OUTPUT_FREQ_BINS,
                        output_time_bins=OUTPUT_TIME_BINS,
                    ).cpu().numpy()
                    # 稠密写入输出行，source_sample_idx 保留原始通道内 IQ 索引。
                    output_indices = channel_offset + local_positions
                    h5f["stft"][output_indices] = batch_stft
                    h5f["labels"][output_indices] = label
                    h5f["source_sample_idx"][output_indices] = source_indices
                    h5f["rf_channel"][output_indices] = rf_channel
                channel_offset += len(selected_indices)

    logger.info("Done: %s -> %d stfts", mat_file, num_samples)
    return mat_file, num_samples


def main() -> None:
    # 解析并校验参数，记录实际执行命令。
    args = parse_args()
    log_current_command(logger)

    cleaning_manifest = (
        load_cleaning_manifest(args.cleaning_manifest) if args.cleaning_manifest else None
    )

    # 未指定输出目录时，按是否清洗选择数据目录同级的独立产物目录。
    data_dir = os.path.expanduser(args.data_dir)
    output_suffix = "_cleaned_h5" if cleaning_manifest is not None else "_h5"
    if args.output_dir:
        output_dir = os.path.expanduser(args.output_dir)
    else:
        output_dir = str(Path(data_dir).parent / f"DroneRFa_stft_16class{output_suffix}")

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
        },
        include_labels=args.include_labels,
        cleaning_manifest=cleaning_manifest,
        log_label="stfts",
    )


if __name__ == "__main__":
    main()
