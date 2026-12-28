"""按文件筛选 IQ 样本并调度 STFT 或 SCF 计算。"""

import os
from contextlib import closing, nullcontext
from pathlib import Path
from time import perf_counter

import h5py
import torch
from tqdm import tqdm

from src.cleaning.manifest import CleaningManifest, load_cleaning_manifest
from src.data.drone_rfa_io import (
    count_iq_samples,
    count_paired_iq_samples,
    rf_channels_from_filename,
    select_mat_files,
)
from src.data.labels import parse_label
from src.preprocess.config import ScfConfig, StftConfig
from src.preprocess.fam import resolve_fam_frame_count
from src.preprocess.h5_writer import initialize_h5, write_axes, write_samples
from src.preprocess.iq_prefetch import iter_iq_batches, reader_pool
from src.preprocess.scf import compute_scf
from src.preprocess.stft import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_WIN_LENGTH,
    compute_stft,
)
from src.utils.files import get_filename_with_suffix, temporary_output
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
    by_id = {Path(name).stem: name for name in mat_files}
    missing_keep = sorted(expected_keep_ids.difference(by_id))
    if missing_keep:
        raise FileNotFoundError(
            f"Cleaning manifest references missing .mat files ({len(missing_keep)}): {missing_keep[:5]}"
        )
    kept = [name for file_id, name in by_id.items() if file_id in expected_keep_ids]
    if not kept:
        raise ValueError("No .mat files remain after cleaning manifest filtering")
    unlisted_skipped = len(by_id.keys() - cleaning_manifest.manifest_file_ids)
    zero_keep_skipped = len(mat_files) - len(kept) - unlisted_skipped
    logger.info(
        "Cleaning manifest filter (%s): %d files kept, %d zero-keep skipped, %d unlisted skipped",
        cleaning_manifest.path.name, len(kept), zero_keep_skipped, unlisted_skipped,
    )
    return kept


def process_one_mat(
    mat_path: str,
    output_dir: str,
    *,
    config: StftConfig | ScfConfig,
    cleaning_manifest: CleaningManifest | None = None,
    readers=None,
) -> tuple[str, int]:
    """转换单个 MAT 文件为 STFT 或 SCF/FAM H5，返回 (源文件名, 写入样本数)。"""
    mat_name = os.path.basename(mat_path)
    out_path = Path(output_dir) / get_filename_with_suffix(mat_path, ".h5")
    label = parse_label(mat_name, include_all_classes=True)
    rf_channels = rf_channels_from_filename(mat_name, rf_mode=config.rf_mode)
    sample_length = config.sample_length
    feature = config.feature

    logger.info("Processing: %s", mat_name)
    os.makedirs(output_dir, exist_ok=True)
    with h5py.File(mat_path, "r") as src:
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

        # 在创建输出前检查策略，旧版 SCF 没有该属性，视作 aligned。
        if isinstance(config, ScfConfig) and os.path.isfile(out_path):
            with h5py.File(out_path, "r") as existing:
                policy = existing.attrs.get("fam_frame_policy")
                if policy is None and "fam_frame_count" not in existing.attrs:
                    policy = "aligned"
                if isinstance(policy, bytes):
                    policy = policy.decode("utf-8")
                if "scf" in existing and policy != config.fam_frame_policy:
                    raise ValueError(
                        f"Refusing to overwrite {out_path}: fam_frame_policy={policy}, "
                        f"requested {config.fam_frame_policy}. Use a separate --output-dir."
                    )
        elif isinstance(config, StftConfig) and os.path.isfile(out_path):
            with h5py.File(out_path, "r") as existing:
                requested = (config.output_freq_bins, config.output_time_bins)
                if "stft" in existing and existing["stft"].shape[-2:] != requested:
                    raise ValueError(
                        f"Refusing to overwrite {out_path}: STFT shape={existing['stft'].shape[-2:]}, "
                        f"requested {requested}. Use a separate --output-dir."
                    )
        with temporary_output(out_path) as pending, h5py.File(pending, "w") as h5f:
            initialize_h5(h5f, config, num_samples, cleaning_manifest)
            with reader_pool(config) if readers is None else nullcontext(readers) as active:
                _write_feature_samples(src, h5f, mat_name, label, channel_selected, config, active)

    logger.info("Done: %s -> %d %s samples", mat_name, num_samples, feature.upper())
    return mat_name, num_samples


def _build_iq_jobs(channel_selected, batch_size: int):
    """按通道预先确定输出行号，异步预读完成顺序不影响写入位置。"""
    jobs = []
    offset = 0
    for channel, indices in channel_selected.items():
        for pos in range(0, len(indices), batch_size):
            jobs.append((offset + pos, channel, indices[pos:pos + batch_size]))
        offset += len(indices)
    return jobs


def _compute_scf_sample(iq, config: ScfConfig):
    signal = torch.from_numpy(iq[0, 0]).to(device=config.device, dtype=torch.complex64)
    scf, f_axis, alpha_axis = compute_scf(
        signal,
        segment_samples=config.segment_samples,
        segment_hop_samples=config.segment_hop_samples,
        f_bins=config.f_bins,
        alpha_bins=config.alpha_bins,
        device=config.device,
        pair_chunk_size=config.pair_chunk_size,
        fam_nfft=config.fam_nfft,
        fam_hop=config.fam_hop,
        fam_frame_policy=config.fam_frame_policy,
        alpha_range=config.alpha_range,
        exclude_zero_alpha=not config.keep_zero_alpha,
        dynamic_range_db=config.dynamic_range_db,
    )
    # 及时释放共享内存视图，回传 CPU 后再计时，避免异步计算混入 H5 写入。
    del signal
    return scf.cpu().numpy()[None], (f_axis, alpha_axis)


@torch.inference_mode()
def _write_feature_samples(src, h5f, mat_name, label, channel_selected, config: StftConfig | ScfConfig, readers) -> None:
    jobs = _build_iq_jobs(channel_selected, config.batch_size if isinstance(config, StftConfig) else 1)
    axes = None
    read_time = compute_time = write_time = 0.0
    # 进度条直接包装迭代器时会持有上一批 IQ，串行读取下一批时两份大数组同时存活。
    with (
        closing(iter_iq_batches(src, jobs, config, readers)) as batches,
        tqdm(total=len(jobs), desc=mat_name) as progress,
    ):
        start = perf_counter()
        for row, channel, indices, iq in batches:
            ready = perf_counter()
            if isinstance(config, StftConfig):
                values = compute_stft(
                    torch.from_numpy(iq), config.device,
                    n_fft=DEFAULT_N_FFT, win_length=DEFAULT_WIN_LENGTH, hop_length=DEFAULT_HOP_LENGTH,
                    output_freq_bins=config.output_freq_bins, output_time_bins=config.output_time_bins,
                    cpu_output=True,
                ).numpy()
            else:
                values, axes = _compute_scf_sample(iq, config)
            computed = perf_counter()
            write_samples(h5f, config.feature, row, values, label, channel, indices)
            del iq, values
            finished = perf_counter()
            read_time += ready - start
            compute_time += computed - ready
            write_time += finished - computed
            start = finished
            progress.update()

    if axes is None:
        logger.info("STFT %s | read/wait %.4fs | compute %.4fs | write %.4fs",
                    mat_name, read_time, compute_time, write_time)
    else:
        write_axes(h5f, *axes)
        total = read_time + compute_time + write_time
        logger.info("SCF %s | samples %d | read/wait %.4fs | compute %.4fs | write %.4fs | "
                    "avg %.4fs/sample | throughput %.4f samples/s",
                    mat_name, len(jobs), read_time, compute_time, write_time,
                    total / len(jobs), len(jobs) / total if total else 0.0)


def precompute(
    config: StftConfig | ScfConfig, *, data_dir: str, output_dir: str | None,
    include_labels: list[int] | None, manifest_path: str | None,
) -> None:
    cleaning_manifest = (
        load_cleaning_manifest(manifest_path, rf_mode=config.rf_mode, sample_length=config.sample_length)
        if manifest_path else None
    )
    stft_shape = None
    if isinstance(config, StftConfig):
        stft_shape = (config.output_freq_bins, config.output_time_bins)
        logger.info("STFT output: %dx%d", *stft_shape)
    output_dir = os.path.expanduser(output_dir) if output_dir else default_h5_dir(
        config.feature, data_dir, rf_mode=config.rf_mode, cleaned=cleaning_manifest is not None,
        stft_shape=stft_shape,
        fam_frame_policy=config.fam_frame_policy if isinstance(config, ScfConfig) else "aligned",
    )
    logger.info("Feature: %s | RF mode: %s | Device: %s | Output directory: %s",
                config.feature, config.rf_mode, config.device, output_dir)
    if isinstance(config, ScfConfig):
        segment, nfft, hop = config.segment_samples, config.fam_nfft, config.fam_hop
        aligned = resolve_fam_frame_count(segment, nfft, hop)
        selected = resolve_fam_frame_count(segment, nfft, hop, frame_policy=config.fam_frame_policy)
        logger.info(
            "FAM frame policy=%s | segment_samples=%d | nfft=%d | hop=%d | full_frames=%d | "
            "aligned_frames=%d | selected_frames=%d | additional_trim=%d frames (%.3f%%) | effective_samples=%d",
            config.fam_frame_policy, segment, nfft, hop, max(0, (segment - nfft) // hop + 1),
            aligned, selected, aligned - selected, (aligned - selected) * 100 / aligned,
            (selected - 1) * hop + nfft,
        )

    mat_files = _filter_mat_files(data_dir, include_labels=include_labels, cleaning_manifest=cleaning_manifest)
    os.makedirs(output_dir, exist_ok=True)

    total_samples = 0
    with reader_pool(config) as readers:
        for mat_file in tqdm(mat_files, desc="Processing .mat files"):
            _, count = process_one_mat(
                os.path.join(data_dir, mat_file), output_dir, config=config,
                cleaning_manifest=cleaning_manifest, readers=readers,
            )
            total_samples += count
    logger.info("All done. %d files -> %d %s samples", len(mat_files), total_samples, config.feature.upper())
