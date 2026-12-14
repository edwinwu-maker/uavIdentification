"""将 DroneRFa 原始 .mat IQ 文件预计算为单通道 STFT 或 SCF/FAM .h5 文件。

Usage:
  python scripts/precompute_h5.py --feature stft --data-dir ~/Desktop/dataset/droneRFa --device mps
  python scripts/precompute_h5.py --feature stft --rf-mode reverse --device mps
  python scripts/precompute_h5.py --feature scf --rf-mode reverse --device mps
  python scripts/precompute_h5.py --feature stft --data-dir ... --output-dir ... --batch-size 1
  python scripts/precompute_h5.py --feature scf --data-dir ~/Desktop/dataset/droneRFa --output-dir ~/Desktop/dataset/scf_100ms_h5 --device mps
  python scripts/precompute_h5.py --feature scf --data-dir ... --segment-samples 1000000 --fam-nfft 1024 --fam-hop 256 --alpha-max 0.2
  python scripts/precompute_h5.py --feature stft --data-dir ... --include-labels 0 2 3 4 --cleaning-manifest .../deepcluster_cleaning_manifest.csv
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

from src.data.cleaning_manifest import CleaningManifest, load_cleaning_manifest, read_selected_iq_samples
from src.data.drone_rfa_io import (
    count_iq_samples,
    parse_label,
    read_iq_samples,
    rf_channels_from_filename,
    select_mat_files,
)
from src.preprocess.scf import (
    DEFAULT_DYNAMIC_RANGE_DB,
    DEFAULT_FAM_HOP,
    DEFAULT_FAM_NFFT,
    DEFAULT_PAIR_CHUNK_SIZE,
    DEFAULT_SCF_ALPHA_BINS,
    DEFAULT_SCF_ALPHA_MAX,
    DEFAULT_SCF_F_BINS,
    compute_scf,
)
from src.preprocess.stft import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_OUTPUT_FREQ_BINS,
    DEFAULT_OUTPUT_TIME_BINS,
    DEFAULT_SAMPLE_LENGTH,
    DEFAULT_WIN_LENGTH,
    compute_stft,
)
from src.utils.device import default_device
from src.utils.files import get_filename_with_suffix
from src.utils.logger import log_current_command, logger
from src.utils.paths import default_raw_data_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert DroneRFa .mat IQ files to STFT or SCF/FAM .h5 files")
    parser.add_argument("--feature", choices=("stft", "scf"), default="stft", help="Feature type to precompute")
    parser.add_argument("--rf-mode", choices=("normal", "reverse"), default="normal",
                        help="Reverse swaps RF0/RF1 for non-background files only (default: normal)")
    parser.add_argument("--data-dir", type=str, default=default_raw_data_dir(), help="Directory containing .mat files")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output .h5 directory (default: <data-dir-parent>/DroneRFa_<feature>_16class[_reverse][_cleaned]_h5)",
    )
    parser.add_argument("--sample-length", type=int, default=DEFAULT_SAMPLE_LENGTH,
                        help="IQ points per sample (default: %(default)s, 100 ms at 100 MHz)")
    parser.add_argument("--device", type=str, default=default_device(), help='Torch device: "cpu", "cuda:0", or "mps"')
    parser.add_argument("--include-labels", type=int, nargs="+", default=None,
                        help="Only process these original class labels, e.g. --include-labels 0 2 3 4")
    parser.add_argument("--cleaning-manifest", type=str, default=None,
                        help="Optional deepcluster_cleaning_manifest.csv to keep only decision==keep IQ samples")
    # STFT 专用参数
    parser.add_argument("--batch-size", type=int, default=1, help="STFT batch size (stft only)")
    # SCF/FAM 专用参数
    parser.add_argument("--segment-samples", type=int, default=None,
                        help="IQ points per FAM segment (scf only; default: full --sample-length)")
    parser.add_argument("--segment-hop-samples", type=int, default=None,
                        help="Hop between internal FAM segments (scf only; default: --segment-samples)")
    parser.add_argument("--fam-nfft", type=int, default=DEFAULT_FAM_NFFT, help="FAM FFT size (scf only)")
    parser.add_argument("--fam-hop", type=int, default=DEFAULT_FAM_HOP, help="FAM hop size (scf only)")
    parser.add_argument("--alpha-max", type=float, default=DEFAULT_SCF_ALPHA_MAX,
                        help="Half-width of normalized cyclic frequency range [-alpha_max, alpha_max] (scf only)")
    parser.add_argument("--keep-zero-alpha", action="store_true",
                        help="Keep exact alpha=0 stationary PSD points (scf only)")
    parser.add_argument("--dynamic-range-db", type=float, default=DEFAULT_DYNAMIC_RANGE_DB,
                        help="Relative peak dB dynamic range for SCF compression (scf only)")
    parser.add_argument("--f-bins", type=int, default=DEFAULT_SCF_F_BINS, help="SCF frequency bins (scf only)")
    parser.add_argument("--alpha-bins", type=int, default=DEFAULT_SCF_ALPHA_BINS,
                        help="SCF cyclic-frequency bins (scf only)")
    parser.add_argument("--pair-chunk-size", type=int, default=DEFAULT_PAIR_CHUNK_SIZE,
                        help="Number of (k, l) channel pairs per torch batch (scf only)")
    args = parser.parse_args(argv)
    if args.feature == "scf":
        if args.segment_samples is None:
            args.segment_samples = args.sample_length
        if not (0.0 < args.alpha_max <= 1.0):
            parser.error("--alpha-max must be in (0, 1]")
        if args.dynamic_range_db <= 0:
            parser.error("--dynamic-range-db must be positive")
    elif args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    return args


def _filter_mat_files(
    data_dir: str,
    *,
    include_labels: list[int] | None,
    cleaning_manifest: CleaningManifest | None,
) -> list[str]:
    mat_files = select_mat_files(data_dir, include_labels=include_labels, include_all_classes=True)
    logger.info("Found %d .mat files in %s", len(mat_files), data_dir)
    if cleaning_manifest is None:
        return mat_files

    allowed_labels = None if include_labels is None else {int(label) for label in include_labels}
    expected_keep_ids = cleaning_manifest.keep_file_ids(include_labels=allowed_labels)
    available_ids = {Path(f).stem for f in mat_files}
    missing_keep = sorted(expected_keep_ids - available_ids)
    if missing_keep:
        raise FileNotFoundError(
            f"Cleaning manifest references missing .mat files ({len(missing_keep)}): {missing_keep[:5]}"
        )
    zero_keep_skipped = sum(
        Path(f).stem in cleaning_manifest.manifest_file_ids and Path(f).stem not in expected_keep_ids
        for f in mat_files
    )
    unlisted_skipped = sum(Path(f).stem not in cleaning_manifest.manifest_file_ids for f in mat_files)
    mat_files = [f for f in mat_files if Path(f).stem in expected_keep_ids]
    if not mat_files:
        raise ValueError("No .mat files remain after cleaning manifest filtering")
    logger.info(
        "Cleaning manifest filter (%s): %d files kept, %d zero-keep skipped, %d unlisted skipped",
        cleaning_manifest.path.name, len(mat_files), zero_keep_skipped, unlisted_skipped,
    )
    return mat_files


def process_one_mat(
    mat_path: str,
    output_dir: str,
    *,
    args: argparse.Namespace,
    device: str,
    cleaning_manifest: CleaningManifest | None = None,
) -> tuple[str, int]:
    """转换单个 MAT 文件为 STFT 或 SCF/FAM H5，返回 (源文件名, 写入样本数)。"""
    mat_name = os.path.basename(mat_path)
    out_path = os.path.join(output_dir, get_filename_with_suffix(mat_path, ".h5"))
    label = parse_label(mat_name, include_all_classes=True)
    rf_channels = rf_channels_from_filename(mat_name, rf_mode=args.rf_mode)
    sample_length = args.sample_length
    feature = args.feature

    logger.info("Processing: %s", mat_name)
    os.makedirs(output_dir, exist_ok=True)
    with h5py.File(mat_path, "r") as src:
        channel_counts = {
            ch: count_iq_samples(src, rf_channel=ch, sample_length=sample_length) for ch in rf_channels
        }
        channel_selected = (
            {ch: list(range(cnt)) for ch, cnt in channel_counts.items()}
            if cleaning_manifest is None
            else cleaning_manifest.selected_indices_for_file(mat_name, channel_counts)
        )
        num_samples = sum(len(indices) for indices in channel_selected.values())
        if cleaning_manifest is not None and num_samples == 0:
            logger.info("Skipping %s: no keep samples in cleaning manifest", mat_name)
            return mat_name, 0

        with h5py.File(out_path, "w") as h5f:
            height, width = (
                (DEFAULT_OUTPUT_FREQ_BINS, DEFAULT_OUTPUT_TIME_BINS)
                if feature == "stft"
                else (args.alpha_bins, args.f_bins)
            )
            h5f.create_dataset(feature, shape=(num_samples, 1, height, width), chunks=(1, 1, height, width), dtype="f4")
            h5f.create_dataset("labels", shape=(num_samples,), dtype="i8")
            h5f.create_dataset("source_sample_idx", shape=(num_samples,), dtype="i8")
            h5f.create_dataset("rf_channel", shape=(num_samples,), dtype="i1")
            h5f.attrs["sample_length"] = int(sample_length)
            h5f.attrs["rf_mode"] = args.rf_mode
            if cleaning_manifest is not None:
                h5f.attrs["cleaning_manifest"] = cleaning_manifest.path.name
                h5f.attrs["cleaning_manifest_sha256"] = cleaning_manifest.sha256

            if feature == "stft":
                h5f.attrs["n_fft"] = DEFAULT_N_FFT
                h5f.attrs["win_length"] = DEFAULT_WIN_LENGTH
                h5f.attrs["hop_length"] = DEFAULT_HOP_LENGTH
                h5f.attrs["source_freq_bins"] = DEFAULT_N_FFT
                h5f.attrs["source_time_bins"] = sample_length // DEFAULT_HOP_LENGTH + 1
                h5f.attrs["output_freq_bins"] = DEFAULT_OUTPUT_FREQ_BINS
                h5f.attrs["output_time_bins"] = DEFAULT_OUTPUT_TIME_BINS
                _write_stft_samples(src, h5f, mat_name, label, channel_selected, sample_length, args.batch_size, device)
            else:
                seg_hop = args.segment_hop_samples or args.segment_samples
                alpha_range = (-args.alpha_max, args.alpha_max)
                h5f.attrs["segment_samples"] = int(args.segment_samples)
                h5f.attrs["segment_hop_samples"] = int(seg_hop)
                h5f.attrs["fam_nfft"] = int(args.fam_nfft)
                h5f.attrs["fam_hop"] = int(args.fam_hop)
                h5f.attrs["alpha_range"] = np.asarray(alpha_range, dtype=np.float32)
                h5f.attrs["exclude_zero_alpha"] = not args.keep_zero_alpha
                h5f.attrs["dynamic_range_db"] = float(args.dynamic_range_db)
                h5f.attrs["normalization"] = "db_principal_zscore"
                f_axis, alpha_axis = _write_scf_samples(
                    src, h5f, mat_name, label, channel_selected, args, seg_hop, alpha_range, device
                )
                h5f.create_dataset("f_axis", data=f_axis)
                h5f.create_dataset("alpha_axis", data=alpha_axis)

    logger.info("Done: %s -> %d %s samples", mat_name, num_samples, feature.upper())
    return mat_name, num_samples


def _write_stft_samples(src, h5f, mat_name, label, channel_selected, sample_length, batch_size, device) -> None:
    channel_offset = 0
    for rf_channel, selected_indices in channel_selected.items():
        positions = range(0, len(selected_indices), batch_size)
        for batch_pos in tqdm(positions, total=len(positions), desc=f"  {mat_name} RF{rf_channel}"):
            batch_src_idx = selected_indices[batch_pos : batch_pos + batch_size]
            chunk_iq = read_selected_iq_samples(
                src, rf_channel=rf_channel, sample_length=sample_length, sample_indices=batch_src_idx,
            )
            batch_stft = compute_stft(
                torch.as_tensor(chunk_iq, dtype=torch.complex64, device=device),
                device,
                n_fft=DEFAULT_N_FFT,
                win_length=DEFAULT_WIN_LENGTH,
                hop_length=DEFAULT_HOP_LENGTH,
                output_freq_bins=DEFAULT_OUTPUT_FREQ_BINS,
                output_time_bins=DEFAULT_OUTPUT_TIME_BINS,
            ).cpu().numpy()
            out_idx = channel_offset + np.arange(batch_pos, batch_pos + len(batch_src_idx), dtype=np.int64)
            h5f["stft"][out_idx] = batch_stft
            h5f["labels"][out_idx] = label
            h5f["source_sample_idx"][out_idx] = np.asarray(batch_src_idx, dtype=np.int64)
            h5f["rf_channel"][out_idx] = rf_channel
        channel_offset += len(selected_indices)


def _write_scf_samples(
    src, h5f, mat_name, label, channel_selected, args, seg_hop, alpha_range, device
) -> tuple[np.ndarray, np.ndarray]:
    f_axis = (-0.5 + (np.arange(args.f_bins, dtype=np.float64) + 0.5) / args.f_bins).astype(np.float32)
    alpha_axis = (
        alpha_range[0] + (np.arange(args.alpha_bins, dtype=np.float64) + 0.5) * ((alpha_range[1] - alpha_range[0]) / args.alpha_bins)
    ).astype(np.float32)
    channel_offset = 0
    for rf_channel, selected_indices in channel_selected.items():
        for local_idx, sample_idx in enumerate(
            tqdm(selected_indices, total=len(selected_indices), desc=f"  {mat_name} RF{rf_channel}")
        ):
            iq = read_iq_samples(
                src, rf_channel=rf_channel, sample_length=args.sample_length,
                start_sample_idx=sample_idx, end_sample_idx=sample_idx + 1,
            )
            signal = torch.as_tensor(iq, dtype=torch.complex64, device=device)[0, 0, :]
            scf, f_axis, alpha_axis = compute_scf(
                signal,
                segment_samples=args.segment_samples,
                segment_hop_samples=seg_hop,
                f_bins=args.f_bins,
                alpha_bins=args.alpha_bins,
                device=device,
                pair_chunk_size=args.pair_chunk_size,
                fam_nfft=args.fam_nfft,
                fam_hop=args.fam_hop,
                alpha_range=alpha_range,
                exclude_zero_alpha=not args.keep_zero_alpha,
                dynamic_range_db=args.dynamic_range_db,
            )
            out_idx = channel_offset + local_idx
            h5f["scf"][out_idx] = scf.detach().cpu().numpy()
            h5f["labels"][out_idx] = label
            h5f["source_sample_idx"][out_idx] = sample_idx
            h5f["rf_channel"][out_idx] = rf_channel
        channel_offset += len(selected_indices)
    return f_axis, alpha_axis


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)
    cleaning_manifest = (
        load_cleaning_manifest(args.cleaning_manifest, rf_mode=args.rf_mode) if args.cleaning_manifest else None
    )

    data_dir = os.path.expanduser(args.data_dir)
    suffix = "_cleaned_h5" if cleaning_manifest is not None else "_h5"
    if args.rf_mode == "reverse":
        suffix = "_reverse" + suffix
    output_dir = (
        os.path.expanduser(args.output_dir)
        if args.output_dir
        else str(Path(data_dir).parent / f"DroneRFa_{args.feature}_16class{suffix}")
    )
    device = "cuda:0" if args.device == "cuda" else args.device
    logger.info("Feature: %s | RF mode: %s | Device: %s | Output directory: %s",
                args.feature, args.rf_mode, device, output_dir)

    mat_files = _filter_mat_files(data_dir, include_labels=args.include_labels, cleaning_manifest=cleaning_manifest)
    os.makedirs(output_dir, exist_ok=True)

    total_samples = 0
    for mat_file in tqdm(mat_files, desc="Processing .mat files"):
        _, count = process_one_mat(
            os.path.join(data_dir, mat_file), output_dir, args=args, device=device, cleaning_manifest=cleaning_manifest
        )
        total_samples += count
    logger.info("All done. %d files -> %d %s samples", len(mat_files), total_samples, args.feature.upper())


if __name__ == "__main__":
    main()
