"""按文件筛选 IQ 样本并调度 STFT 或 SCF 计算。"""

import os
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

from src.cleaning.manifest import CleaningManifest, load_cleaning_manifest
from src.data.drone_rfa_io import (
    count_iq_samples,
    count_paired_iq_samples,
    read_iq_samples,
    read_selected_iq_samples,
    rf_channels_from_filename,
    select_mat_files,
)
from src.data.labels import parse_label
from src.preprocess.config import ScfConfig, StftConfig
from src.preprocess.h5_writer import initialize_h5, write_axes, write_samples
from src.preprocess.scf import compute_scf
from src.preprocess.stft import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_OUTPUT_FREQ_BINS,
    DEFAULT_OUTPUT_TIME_BINS,
    DEFAULT_WIN_LENGTH,
    compute_stft,
)
from src.utils.files import get_filename_with_suffix
from src.utils.logger import logger
from src.utils.paths import default_h5_dir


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
    config: StftConfig | ScfConfig,
    cleaning_manifest: CleaningManifest | None = None,
) -> tuple[str, int]:
    """转换单个 MAT 文件为 STFT 或 SCF/FAM H5，返回 (源文件名, 写入样本数)。"""
    mat_name = os.path.basename(mat_path)
    out_path = os.path.join(output_dir, get_filename_with_suffix(mat_path, ".h5"))
    label = parse_label(mat_name, include_all_classes=True)
    rf_channels = rf_channels_from_filename(mat_name, rf_mode=config.rf_mode)
    sample_length = config.sample_length
    feature = config.feature

    logger.info("Processing: %s", mat_name)
    os.makedirs(output_dir, exist_ok=True)
    with h5py.File(mat_path, "r") as src:
        if config.rf_mode == "dual":
            if cleaning_manifest is not None:
                raise ValueError("Dual RF mode does not support cleaning manifests")
            num_samples = count_paired_iq_samples(src, sample_length=sample_length)
            channel_selected = {ch: range(num_samples) for ch in rf_channels}
        else:
            if config.rf_mode == "independent":
                # 两路共用原始切片编号，但按单通道行写入，清洗后允许只保留一路。
                count = count_paired_iq_samples(src, sample_length=sample_length)
                channel_counts = dict.fromkeys(rf_channels, count)
            else:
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
            initialize_h5(h5f, config, num_samples, cleaning_manifest)
            if isinstance(config, StftConfig):
                _write_stft_samples(src, h5f, mat_name, label, channel_selected, config)
            else:
                axes = _write_scf_samples(src, h5f, mat_name, label, channel_selected, config)
                write_axes(h5f, *axes)

    logger.info("Done: %s -> %d %s samples", mat_name, num_samples, feature.upper())
    return mat_name, num_samples


def _write_stft_samples(src, h5f, mat_name, label, channel_selected, config: StftConfig) -> None:
    sample_length, batch_size, device = config.sample_length, config.batch_size, config.device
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
            write_samples(h5f, "stft", channel_offset + batch_pos, batch_stft, label, rf_channel, batch_src_idx)
        if config.rf_mode != "dual":
            channel_offset += len(selected_indices)


def _write_scf_samples(src, h5f, mat_name, label, channel_selected, config: ScfConfig):
    device = config.device
    alpha_range = config.alpha_range
    f_axis = (-0.5 + (np.arange(config.f_bins, dtype=np.float64) + 0.5) / config.f_bins).astype(np.float32)
    alpha_axis = (
        alpha_range[0] + (np.arange(config.alpha_bins, dtype=np.float64) + 0.5) * ((alpha_range[1] - alpha_range[0]) / config.alpha_bins)
    ).astype(np.float32)
    channel_offset = 0
    for rf_channel, selected_indices in channel_selected.items():
        for local_idx, sample_idx in enumerate(
            tqdm(selected_indices, total=len(selected_indices), desc=f"  {mat_name} RF{rf_channel}")
        ):
            iq = read_iq_samples(
                src, rf_channel=rf_channel, sample_length=config.sample_length,
                start_sample_idx=sample_idx, end_sample_idx=sample_idx + 1,
            )
            signal = torch.as_tensor(iq, dtype=torch.complex64, device=device)[0, 0, :]
            scf, f_axis, alpha_axis = compute_scf(
                signal,
                segment_samples=config.segment_samples,
                segment_hop_samples=config.segment_hop_samples,
                f_bins=config.f_bins,
                alpha_bins=config.alpha_bins,
                device=device,
                pair_chunk_size=config.pair_chunk_size,
                fam_nfft=config.fam_nfft,
                fam_hop=config.fam_hop,
                alpha_range=alpha_range,
                exclude_zero_alpha=not config.keep_zero_alpha,
                dynamic_range_db=config.dynamic_range_db,
            )
            write_samples(h5f, "scf", channel_offset + local_idx, scf.detach().cpu().numpy()[None],
                          label, rf_channel, [sample_idx])
        if config.rf_mode != "dual":
            channel_offset += len(selected_indices)
    return f_axis, alpha_axis


def precompute(
    config: StftConfig | ScfConfig, *, data_dir: str, output_dir: str | None,
    include_labels: list[int] | None, manifest_path: str | None,
) -> None:
    cleaning_manifest = (
        load_cleaning_manifest(manifest_path, rf_mode=config.rf_mode, sample_length=config.sample_length)
        if manifest_path else None
    )
    output_dir = os.path.expanduser(output_dir) if output_dir else default_h5_dir(
        config.feature, data_dir, rf_mode=config.rf_mode, cleaned=cleaning_manifest is not None,
    )
    logger.info("Feature: %s | RF mode: %s | Device: %s | Output directory: %s",
                config.feature, config.rf_mode, config.device, output_dir)

    mat_files = _filter_mat_files(data_dir, include_labels=include_labels, cleaning_manifest=cleaning_manifest)
    os.makedirs(output_dir, exist_ok=True)

    total_samples = 0
    for mat_file in tqdm(mat_files, desc="Processing .mat files"):
        _, count = process_one_mat(
            os.path.join(data_dir, mat_file), output_dir, config=config, cleaning_manifest=cleaning_manifest
        )
        total_samples += count
    logger.info("All done. %d files -> %d %s samples", len(mat_files), total_samples, config.feature.upper())
