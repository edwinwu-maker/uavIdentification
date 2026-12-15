"""从预计算 STFT 或 SCF/FAM .h5 文件批量导出单通道或双通道对比 PNG 图像。

Usage:
  python scripts/generate_h5_png.py --feature stft --h5-dir .../DroneRFa_stft_16class_independent_h5
  python scripts/generate_h5_png.py --feature stft --paired --h5-dir .../DroneRFa_stft_16class_independent_h5
  python scripts/generate_h5_png.py --feature scf --paired --h5-dir .../DroneRFa_scf_16class_independent_h5
  python scripts/generate_h5_png.py --feature stft --h5-dir ~/Desktop/dataset/DroneRFa_stft_16class_h5
  python scripts/generate_h5_png.py --feature scf --h5-dir ~/Desktop/dataset/DroneRFa_scf_16class_h5
  python scripts/generate_h5_png.py --feature scf --h5-dir ... --save-root outputs/figures/scf_png
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import h5py
import numpy as np
import tqdm

from src.data.h5_schema import read_h5_metadata
from src.preprocess.stft import DEFAULT_HOP_LENGTH, DEFAULT_N_FFT, DEFAULT_SAMPLE_LENGTH, DEFAULT_SAMPLE_RATE
from src.utils.files import list_files_by_suffix
from src.utils.logger import log_current_command, logger
from src.utils.paths import build_sample_png_path, default_h5_dir
from src.utils.plot import ScfSamplePlotter, StftSamplePlotter, stft_plot_axes


def _stft_axis_params(h5f: h5py.File) -> tuple[int, int, int, int, int]:
    ds = h5f["stft"]
    sample_length = int(h5f.attrs.get("sample_length", DEFAULT_SAMPLE_LENGTH))
    n_fft = int(h5f.attrs.get("n_fft", DEFAULT_N_FFT))
    hop_length = int(h5f.attrs.get("hop_length", DEFAULT_HOP_LENGTH))
    source_time_bins = int(h5f.attrs.get("source_time_bins", 0)) or (sample_length // hop_length + 1)
    return n_fft, hop_length, source_time_bins, int(ds.shape[2]), int(ds.shape[3])


def _make_plotter(
    h5f: h5py.File,
    feature: str,
    *,
    dual: bool,
    plotter_cache: dict | None = None,
):
    """按 (feature, dual, 坐标轴签名) 复用或创建 Plotter，确保不同坐标轴不混用底图。"""
    if feature == "stft":
        n_fft, hop_length, source_time_bins, freq_bins, time_bins = _stft_axis_params(h5f)
        key = (feature, dual, n_fft, hop_length, source_time_bins, freq_bins, time_bins)
        if plotter_cache is not None and key in plotter_cache:
            return plotter_cache[key]
        freqs, times = stft_plot_axes(
            sample_rate=DEFAULT_SAMPLE_RATE,
            n_fft=n_fft,
            hop_length=hop_length,
            source_time_bins=source_time_bins,
            output_freq_bins=freq_bins,
            output_time_bins=time_bins,
        )
        plotter = StftSamplePlotter(freqs, times, dual=dual)
    else:
        f_axis = np.asarray(h5f["f_axis"][:])
        alpha_axis = np.asarray(h5f["alpha_axis"][:])
        key = (
            feature,
            dual,
            f_axis.dtype.str,
            f_axis.shape,
            f_axis.tobytes(),
            alpha_axis.dtype.str,
            alpha_axis.shape,
            alpha_axis.tobytes(),
        )
        if plotter_cache is not None and key in plotter_cache:
            return plotter_cache[key]
        plotter = ScfSamplePlotter(f_axis, alpha_axis, dual=dual)

    if plotter_cache is not None:
        plotter_cache[key] = plotter
    return plotter


def process_one_h5(
    h5_path: str,
    save_root: str | None,
    *,
    feature: str,
    paired: bool = False,
    plotter_cache: dict | None = None,
) -> None:
    """读取并校验特征 H5，逐样本导出 PNG；单样本绘图失败时记录并继续。"""
    h5_name = os.path.basename(h5_path)
    stem = os.path.splitext(h5_name)[0]
    drone_code = stem.split("_")[0]

    with h5py.File(h5_path, "r") as h5f:
        meta = read_h5_metadata(h5f, feature, require_indices=paired)
        if paired and (meta.rf_mode != "independent" or "cleaning_manifest_sha256" in h5f.attrs):
            raise ValueError(f"--paired requires uncleaned independent H5 files: {h5_path}")
        if save_root is None:
            if paired:
                folder = f"{feature}_paired_png"
            elif meta.rf_mode == "independent":
                folder = f"{feature}_independent_png"
            else:
                folder = f"{feature}_png"
            save_root = str(Path(h5_path).parent.parent / folder)
        logger.info("Processing: %s | Output: %s", h5_name, save_root)
        data_ds, labels, rf_channels = h5f[feature], meta.labels, meta.rf_channels
        plotter = _make_plotter(h5f, feature, dual=paired, plotter_cache=plotter_cache)
        # 仅当未传入外部缓存时由本函数负责关闭，保持单独调用向后兼容。
        plotter_ctx = nullcontext(plotter) if plotter_cache is not None else plotter
        with plotter_ctx:
            if paired:
                # 按 source_sample_idx 配对 RF0/RF1 行索引，不依赖相邻行或固定分块顺序。
                pairs: dict[int, dict[int, int]] = {}
                for row_idx, (ch, src_idx) in enumerate(zip(rf_channels, meta.source_indices)):
                    pairs.setdefault(int(src_idx), {})[int(ch)] = row_idx
                for sample_idx in tqdm.tqdm(sorted(pairs), total=len(pairs), desc=f"  {h5_name}"):
                    row0, row1 = pairs[sample_idx][0], pairs[sample_idx][1]
                    label = int(labels[row0])
                    title = f"{feature.upper()} — Sample {sample_idx} (label={label})"
                    save_path = build_sample_png_path(save_root, drone_code, stem, sample_idx, (0, 1))
                    # 逐行读取放在 try 外，读取错误向外传播，仅绘图失败时继续。
                    sample_slice = np.stack([data_ds[row0, 0], data_ds[row1, 0]])
                    try:
                        plotter.save(sample_slice, save_path, title=title)
                    except Exception as exc:
                        logger.error("Sample %d: %s", sample_idx, exc)
            else:
                num_samples = len(labels)
                for i in tqdm.tqdm(range(num_samples), total=num_samples, desc=f"  {h5_name}"):
                    label = int(labels[i])
                    sample_idx = int(meta.source_indices[i]) if meta.rf_mode == "independent" else i
                    rf_channel = int(rf_channels[i])
                    title = (
                        f"RF{rf_channel} — Sample {sample_idx} (label={label})"
                        if feature == "stft"
                        else f"RF{rf_channel} SCF - Sample {sample_idx} (label={label})"
                    )
                    save_path = build_sample_png_path(save_root, drone_code, stem, sample_idx, rf_channel)
                    # 逐行读取放在 try 外，读取错误向外传播，仅绘图失败时继续。
                    sample_slice = data_ds[i]
                    try:
                        plotter.save(sample_slice, save_path, title=title)
                    except Exception as exc:
                        logger.error("Sample %d: %s", sample_idx, exc)
    logger.info("Done: %s", h5_name)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate STFT or SCF/FAM PNGs from pre-computed .h5 files")
    parser.add_argument("--feature", choices=("stft", "scf"), default="stft", help="Feature type in H5 files")
    parser.add_argument("--h5-dir", type=str, default=None, help="Directory containing feature .h5 files")
    parser.add_argument("--paired", action="store_true",
                        help="Export paired RF0/RF1 comparison PNGs from uncleaned independent H5 files")
    parser.add_argument("--save-root", type=str, default=None,
                        help="Output PNG directory (default: sibling <feature>[_independent|_paired]_png next to --h5-dir)")
    args = parser.parse_args(argv)
    if args.h5_dir is None:
        args.h5_dir = default_h5_dir(args.feature, rf_mode="independent" if args.paired else "normal")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)

    h5_dir = os.path.expanduser(args.h5_dir)
    save_root = os.path.expanduser(args.save_root) if args.save_root is not None else None

    h5_files = list_files_by_suffix(h5_dir, ".h5")
    logger.info("Found %d .h5 files in %s", len(h5_files), h5_dir)
    plotter_cache: dict = {}
    try:
        for h5_path in tqdm.tqdm(h5_files, desc="Processing .h5 files"):
            process_one_h5(
                h5_path,
                save_root,
                feature=args.feature,
                paired=args.paired,
                plotter_cache=plotter_cache,
            )
    finally:
        for plotter in plotter_cache.values():
            plotter.close()
    logger.info("All done!")


if __name__ == "__main__":
    main()
