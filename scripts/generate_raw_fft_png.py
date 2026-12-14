"""Generate single-channel clean FFT spectrum PNGs directly from raw DroneRFa IQ files.

Usage:
  ~/Desktop/venv/bin/python scripts/generate_raw_fft_png.py --data-dir ~/Desktop/dataset/droneRFa
  ~/Desktop/venv/bin/python scripts/generate_raw_fft_png.py --data-dir ~/Desktop/dataset/droneRFa --device mps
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

from src.data.drone_rfa_io import (
    count_iq_samples,
    read_iq_samples,
    rf_channels_from_filename,
    select_mat_files,
    signal_code_from_filename,
)
from src.data.labels import parse_label
from src.preprocess.stft import DEFAULT_SAMPLE_LENGTH as SAMPLE_LENGTH, DEFAULT_SAMPLE_RATE as FS
from src.utils.device import default_device
from src.utils.logger import log_current_command, logger
from src.utils.paths import build_raw_sample_png_path, default_raw_data_dir
from src.utils.plot import FftSpectrumPlotter

DEFAULT_PLOT_BINS = 10_000
EPS = 1e-10


def compute_fft_envelope(
    iq_1d: torch.Tensor,
    *,
    sample_rate: float = FS,
    plot_bins: int = DEFAULT_PLOT_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """对一维复数 IQ 做不加窗全长 FFT，返回按 plot_bins 做 min-max 保峰下采样的 (freqs_mhz, mag_db)。"""
    if iq_1d.ndim != 1 or iq_1d.numel() == 0:
        raise ValueError(f"Expected non-empty 1D IQ tensor, got shape {tuple(iq_1d.shape)}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if plot_bins <= 0:
        raise ValueError(f"plot_bins must be positive, got {plot_bins}")

    n = int(iq_1d.numel())
    # 直接按 fftshift(fftfreq(n, 1/fs)) 线性规律计算频率，避免为 10M 点分配 80 MB 数组。
    freq_step_mhz = (sample_rate / n) / 1e6
    zero_idx = n // 2

    with torch.no_grad():
        fft_vals = torch.fft.fftshift(torch.fft.fft(iq_1d.to(dtype=torch.complex64)))
        mag_db = 20.0 * torch.log10(fft_vals.abs() + EPS)

        if n <= plot_bins:
            return (np.arange(n, dtype=np.float64) - zero_idx) * freq_step_mhz, mag_db.cpu().numpy()

        if n % plot_bins == 0:
            # 可整除时直接在计算设备完成分箱归约，仅回传几十 KB 绘图数据。
            bin_size = n // plot_bins
            reshaped = mag_db.reshape(plot_bins, bin_size)
            mag_min = reshaped.amin(dim=1).cpu().numpy()
            mag_max = reshaped.amax(dim=1).cpu().numpy()
            bin_centers = (np.arange(plot_bins, dtype=np.float64) + 0.5) * bin_size - 0.5
        else:
            edges = np.linspace(0, n, plot_bins + 1, dtype=np.int64)
            mag_np = mag_db.cpu().numpy()
            starts = edges[:-1]
            mag_min = np.minimum.reduceat(mag_np, starts)
            mag_max = np.maximum.reduceat(mag_np, starts)
            bin_centers = 0.5 * (starts + edges[1:] - 1)

    freqs_plot = np.repeat((bin_centers - zero_idx) * freq_step_mhz, 2)
    mag_plot = np.empty(2 * plot_bins, dtype=np.float32)
    mag_plot[0::2] = mag_min
    mag_plot[1::2] = mag_max
    return freqs_plot, mag_plot


def process_one_mat(
    mat_path: str,
    save_root: Path,
    *,
    sample_length: int = SAMPLE_LENGTH,
    sample_rate: float = FS,
    plot_bins: int = DEFAULT_PLOT_BINS,
    device: str = "cpu",
) -> int:
    """读取一个原始 MAT 文件，为所选通道的各 clean IQ 样本导出 FFT PNG，返回处理样本总数。"""
    filename = os.path.basename(mat_path)
    rf_channels = rf_channels_from_filename(filename)
    signal_code = signal_code_from_filename(filename) or "background"
    label = parse_label(filename)

    logger.info("Processing: %s (%s -> %s)", filename, signal_code, rf_channels)
    total_samples = 0
    with h5py.File(mat_path, "r") as src, FftSpectrumPlotter(sample_rate=sample_rate) as plotter:
        for rf_channel in rf_channels:
            num_samples = count_iq_samples(src, rf_channel=rf_channel, sample_length=sample_length)
            total_samples += num_samples
            for sample_idx in tqdm(range(num_samples), total=num_samples, desc=f"  {filename} RF{rf_channel}", leave=False):
                iq = read_iq_samples(
                    src, rf_channel=rf_channel, sample_length=sample_length,
                    start_sample_idx=sample_idx, end_sample_idx=sample_idx + 1,
                )
                freqs_mhz, mag_db = compute_fft_envelope(
                    torch.as_tensor(iq[0, 0], dtype=torch.complex64, device=device),
                    sample_rate=sample_rate, plot_bins=plot_bins,
                )
                save_path = build_raw_sample_png_path(
                    save_root, filename=filename, sample_idx=sample_idx, rf_channel=rf_channel
                )
                title = f"{signal_code} / RF{rf_channel} FFT — Sample {sample_idx} — Clean (label={label}, N={sample_length})"
                plotter.save(freqs_mhz, mag_db, save_path, title=title)
                logger.debug("Saved sample %d to %s", sample_idx, save_path)

    logger.info("Done: %s -> %d samples", filename, total_samples)
    return total_samples


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate clean single-channel FFT spectrum PNGs from raw DroneRFa .mat files")
    parser.add_argument("--data-dir", type=str, default=default_raw_data_dir(), help="Directory containing raw .mat files")
    parser.add_argument("--save-root", type=str, default=None, help="Output root (default: <data-dir-parent>/DroneRFa_fft_png)")
    parser.add_argument("--sample-length", type=int, default=SAMPLE_LENGTH, help="IQ points per FFT sample")
    parser.add_argument("--plot-bins", type=int, default=DEFAULT_PLOT_BINS, help="Frequency bins for min-max downsampling")
    parser.add_argument("--device", type=str, default=default_device(), help='Torch device, e.g. "cpu", "cuda:0", or "mps"')
    args = parser.parse_args(argv)
    if args.sample_length <= 0:
        parser.error("--sample-length must be positive")
    if args.plot_bins <= 0:
        parser.error("--plot-bins must be positive")
    return args


def main() -> None:
    args = parse_args()
    log_current_command(logger)

    data_dir = os.path.expanduser(args.data_dir)
    save_root = Path(os.path.expanduser(args.save_root)) if args.save_root else Path(data_dir).parent / "DroneRFa_fft_png"
    device = "cuda:0" if args.device == "cuda" else args.device

    mat_files = select_mat_files(data_dir)
    if not mat_files:
        raise ValueError(f"No .mat files found in {data_dir}")

    logger.info("Found %d .mat files | sample_length=%d | plot_bins=%d | device=%s | output=%s",
                len(mat_files), args.sample_length, args.plot_bins, device, save_root)
    total_samples = 0
    for filename in tqdm(mat_files, desc="Processing .mat files"):
        total_samples += process_one_mat(
            os.path.join(data_dir, filename), save_root,
            sample_length=args.sample_length, sample_rate=FS, plot_bins=args.plot_bins, device=device,
        )
    logger.info("All done. %d files, %d PNGs", len(mat_files), total_samples)


if __name__ == "__main__":
    main()
