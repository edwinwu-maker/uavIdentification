"""Generate clean FFT spectrum PNGs directly from raw DroneRFa IQ files (always RF0 and RF1).

Usage:
  ~/venv-3.12/bin/python scripts/generate_raw_fft_png.py --data-dir ~/Desktop/dataset/droneRFa
  ~/venv-3.12/bin/python scripts/generate_raw_fft_png.py --data-dir ~/Desktop/dataset/droneRFa --paired
  ~/venv-3.12/bin/python scripts/generate_raw_fft_png.py --data-dir ~/Desktop/dataset/droneRFa --device mps
  ~/venv-3.12/bin/python scripts/generate_raw_fft_png.py --data-dir ~/Desktop/dataset/droneRFa --iq-reader h5py
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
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
    DEFAULT_IQ_READER,
    IQ_READERS,
    count_iq_samples,
    count_paired_iq_samples,
    read_iq_samples,
    select_mat_files,
    signal_code_from_filename,
)
from src.data.labels import parse_label
from src.preprocess.stft import DEFAULT_SAMPLE_LENGTH as SAMPLE_LENGTH, DEFAULT_SAMPLE_RATE as FS
from src.utils.device import default_device, resolve_device
from src.utils.logger import log_current_command, logger
from src.utils.paths import build_raw_sample_png_path, default_raw_data_dir
from src.utils.plot import FftSpectrumPlotter

DEFAULT_PLOT_BINS = 10_000
EPS = 1e-10
RF_CHANNELS = (0, 1)


@dataclass(frozen=True)
class FftExportConfig:
    """原始 MAT 文件 FFT 导出的计算与分箱配置。"""

    sample_length: int = SAMPLE_LENGTH
    sample_rate: float = FS
    plot_bins: int = DEFAULT_PLOT_BINS
    device: str = "cpu"
    paired: bool = False
    iq_reader: str = DEFAULT_IQ_READER

    def __post_init__(self) -> None:
        _validate_fft_params(self.sample_length, self.sample_rate, self.plot_bins)
        if self.iq_reader not in IQ_READERS:
            raise ValueError(f"Invalid IQ reader: {self.iq_reader}")


def _validate_fft_params(sample_length: int, sample_rate: float, plot_bins: int) -> None:
    if sample_length <= 0:
        raise ValueError(f"sample_length must be positive, got {sample_length}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if plot_bins <= 0:
        raise ValueError(f"plot_bins must be positive, got {plot_bins}")


def build_fft_freq_axis(
    sample_length: int,
    *,
    sample_rate: float = FS,
    plot_bins: int = DEFAULT_PLOT_BINS,
) -> np.ndarray:
    """按 fftshift(fftfreq) 线性规律构建绘图频率轴（MHz），避免为 10M 点分配整段频率数组。"""
    _validate_fft_params(sample_length, sample_rate, plot_bins)
    freq_step_mhz = (sample_rate / sample_length) / 1e6
    zero_idx = sample_length // 2

    if sample_length <= plot_bins:
        return (np.arange(sample_length, dtype=np.float64) - zero_idx) * freq_step_mhz

    if sample_length % plot_bins == 0:
        bin_size = sample_length // plot_bins
        bin_centers = (np.arange(plot_bins, dtype=np.float64) + 0.5) * bin_size - 0.5
    else:
        edges = np.linspace(0, sample_length, plot_bins + 1, dtype=np.int64)
        bin_centers = 0.5 * (edges[:-1] + edges[1:] - 1)

    return np.repeat((bin_centers - zero_idx) * freq_step_mhz, 2)


def compute_fft_magnitude_db(
    iq_1d: torch.Tensor,
    *,
    plot_bins: int = DEFAULT_PLOT_BINS,
) -> np.ndarray:
    """对一维复数 IQ 做不加窗全长 FFT，返回按 plot_bins 做 min-max 保峰下采样的幅度包络（dB）。"""
    if iq_1d.ndim != 1 or iq_1d.numel() == 0:
        raise ValueError(f"Expected non-empty 1D IQ tensor, got shape {tuple(iq_1d.shape)}")
    if plot_bins <= 0:
        raise ValueError(f"plot_bins must be positive, got {plot_bins}")

    n = int(iq_1d.numel())
    # 半谱边界恰好落在分箱边界上时，只需移动分箱后的小包络。
    late_shift = n > plot_bins and plot_bins % 2 == 0 and n % plot_bins == 0
    with torch.inference_mode():
        fft_vals = torch.fft.fft(iq_1d.to(dtype=torch.complex64))
        if not late_shift:
            fft_vals = torch.fft.fftshift(fft_vals)
        # abs 生成独立的实数缓冲区，后续分贝转换可原地完成，不改动原始 IQ。
        mag_db = fft_vals.abs()
        del fft_vals
        mag_db.add_(EPS).log10_().mul_(20.0)

        if n <= plot_bins:
            return mag_db.cpu().numpy()

        if n % plot_bins == 0:
            # 可整除时直接在计算设备完成分箱归约，仅回传几十 KB 绘图数据。
            reshaped = mag_db.reshape(plot_bins, n // plot_bins)
            mag_min = reshaped.amin(dim=1).cpu().numpy()
            mag_max = reshaped.amax(dim=1).cpu().numpy()
        else:
            edges = np.linspace(0, n, plot_bins + 1, dtype=np.int64)
            mag_np = mag_db.cpu().numpy()
            starts = edges[:-1]
            mag_min = np.minimum.reduceat(mag_np, starts)
            mag_max = np.maximum.reduceat(mag_np, starts)

    mag_plot = np.empty(2 * plot_bins, dtype=np.float32)
    mag_plot[0::2] = mag_min
    mag_plot[1::2] = mag_max
    # 每个分箱对应 min、max 两点，平移半数分箱即 plot_bins 个点。
    return np.roll(mag_plot, plot_bins) if late_shift else mag_plot


def compute_fft_envelope(
    iq_1d: torch.Tensor,
    *,
    sample_rate: float = FS,
    plot_bins: int = DEFAULT_PLOT_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """对一维复数 IQ 做不加窗全长 FFT，返回按 plot_bins 做 min-max 保峰下采样的 (freqs_mhz, mag_db)。"""
    if iq_1d.ndim != 1 or iq_1d.numel() == 0:
        raise ValueError(f"Expected non-empty 1D IQ tensor, got shape {tuple(iq_1d.shape)}")
    freqs_mhz = build_fft_freq_axis(int(iq_1d.numel()), sample_rate=sample_rate, plot_bins=plot_bins)
    mag_db = compute_fft_magnitude_db(iq_1d, plot_bins=plot_bins)
    return freqs_mhz, mag_db


def _read_channel_magnitude_db(
    src: h5py.File,
    rf_channel: int,
    sample_idx: int,
    config: FftExportConfig,
) -> np.ndarray:
    """读取单切片单通道 IQ 并计算绘图幅度包络，保证双通道循环中只占用一份 IQ 内存。"""
    iq = read_iq_samples(
        src,
        rf_channel=rf_channel,
        sample_length=config.sample_length,
        start_sample_idx=sample_idx,
        end_sample_idx=sample_idx + 1,
        iq_reader=config.iq_reader,
    )
    iq_tensor = torch.as_tensor(iq[0, 0], dtype=torch.complex64, device=config.device)
    return compute_fft_magnitude_db(iq_tensor, plot_bins=config.plot_bins)


def _export_mat(
    mat_path: str, save_root: Path, config: FftExportConfig, plotter: FftSpectrumPlotter, freqs_mhz: np.ndarray,
) -> int:
    filename = os.path.basename(mat_path)
    signal_code = signal_code_from_filename(filename) or "background"
    label = parse_label(filename)
    logger.info("Processing: %s (%s -> %s, paired=%s)", filename, signal_code, RF_CHANNELS, config.paired)
    total = 0
    with h5py.File(mat_path, "r") as src:
        # 双路图校验两路原始长度，单路图则各自按完整切片数导出。
        channels = (RF_CHANNELS,) if config.paired else RF_CHANNELS
        for channel in channels:
            if isinstance(channel, tuple):
                count = count_paired_iq_samples(src, sample_length=config.sample_length)
                name, desc = "RF0 vs RF1", "RF0/RF1"
            else:
                count = count_iq_samples(src, rf_channel=channel, sample_length=config.sample_length)
                name = desc = f"RF{channel}"
            for idx in tqdm(range(count), desc=f"  {filename} {desc}", leave=False):
                if isinstance(channel, tuple):
                    mags = tuple(_read_channel_magnitude_db(src, ch, idx, config) for ch in channel)
                else:
                    mags = _read_channel_magnitude_db(src, channel, idx, config)
                path = build_raw_sample_png_path(save_root, filename=filename, sample_idx=idx, rf_channel=channel)
                title = f"{signal_code} / {name} FFT — Sample {idx} — Clean (label={label}, N={config.sample_length})"
                plotter.save(freqs_mhz, mags, path, title=title)
                logger.debug("Saved %ssample %d to %s", "paired " if config.paired else "", idx, path)
            total += count
    logger.info("Done: %s -> %d PNGs", filename, total)
    return total


def process_one_mat(
    mat_path: str,
    save_root: Path,
    *,
    sample_length: int = SAMPLE_LENGTH,
    sample_rate: float = FS,
    plot_bins: int = DEFAULT_PLOT_BINS,
    device: str = "cpu",
    paired: bool = False,
    iq_reader: str = DEFAULT_IQ_READER,
    plotter: FftSpectrumPlotter | None = None,
    freqs_mhz: np.ndarray | None = None,
) -> int:
    """读取一个原始 MAT 文件，固定导出 RF0/RF1 的 clean IQ FFT PNG（单通道或双通道对比），返回导图数。"""
    config = FftExportConfig(sample_length, sample_rate, plot_bins, device, paired, iq_reader)
    if plotter is not None and plotter.dual != paired:
        raise ValueError(f"plotter.dual ({plotter.dual}) does not match paired ({paired})")
    if freqs_mhz is None:
        freqs_mhz = build_fft_freq_axis(sample_length, sample_rate=sample_rate, plot_bins=plot_bins)
    # 仅关闭本次调用创建的画布。
    context = nullcontext(plotter) if plotter is not None else FftSpectrumPlotter(sample_rate=sample_rate, dual=paired)
    with context as active:
        return _export_mat(mat_path, save_root, config, active, freqs_mhz)


def _resolve_save_root(data_dir: str, save_root: str | None, *, paired: bool) -> Path:
    if save_root:
        return Path(os.path.expanduser(save_root))
    default_folder = "DroneRFa_fft_paired_png" if paired else "DroneRFa_fft_png"
    return Path(data_dir).parent / default_folder


def _resolve_runtime_device(device: str) -> str:
    """规范化设备字符串并在启动阶段校验后端可用性。"""
    normalized = "cuda:0" if device == "cuda" else device
    return str(resolve_device(normalized))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate clean RF0/RF1 FFT spectrum PNGs from raw DroneRFa .mat files")
    parser.add_argument("--data-dir", type=str, default=default_raw_data_dir(), help="Directory containing raw .mat files")
    parser.add_argument(
        "--save-root",
        type=str,
        default=None,
        help="Output root (default: <data-dir-parent>/DroneRFa_fft_png, or DroneRFa_fft_paired_png with --paired)",
    )
    parser.add_argument("--paired", action="store_true", help="Export paired RF0/RF1 comparison PNGs")
    parser.add_argument("--iq-reader", choices=IQ_READERS, default=DEFAULT_IQ_READER,
                        help="MAT IQ reader (auto tries direct gzip chunks, default: %(default)s)")
    parser.add_argument("--sample-length", type=int, default=SAMPLE_LENGTH, help="IQ points per FFT sample")
    parser.add_argument("--plot-bins", type=int, default=DEFAULT_PLOT_BINS, help="Frequency bins for min-max downsampling")
    parser.add_argument("--device", type=str, default=default_device(), help='Torch device, e.g. "cpu", "cuda:0", or "mps"')
    args = parser.parse_args(argv)
    if args.sample_length <= 0:
        parser.error("--sample-length must be positive")
    if args.plot_bins <= 0:
        parser.error("--plot-bins must be positive")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)

    data_dir = os.path.expanduser(args.data_dir)
    save_root = _resolve_save_root(data_dir, args.save_root, paired=args.paired)
    device = _resolve_runtime_device(args.device)

    mat_files = select_mat_files(data_dir)
    if not mat_files:
        raise ValueError(f"No .mat files found in {data_dir}")

    config = FftExportConfig(
        sample_length=args.sample_length,
        sample_rate=FS,
        plot_bins=args.plot_bins,
        device=device,
        paired=args.paired,
        iq_reader=args.iq_reader,
    )
    freqs_mhz = build_fft_freq_axis(
        config.sample_length, sample_rate=config.sample_rate, plot_bins=config.plot_bins
    )

    logger.info(
        "Found %d .mat files | paired=%s | sample_length=%d | plot_bins=%d | device=%s | output=%s",
        len(mat_files), config.paired, config.sample_length, config.plot_bins, config.device, save_root,
    )
    total_pngs = 0
    with FftSpectrumPlotter(sample_rate=config.sample_rate, dual=config.paired) as plotter:
        for filename in tqdm(mat_files, desc="Processing .mat files"):
            total_pngs += _export_mat(os.path.join(data_dir, filename), save_root, config, plotter, freqs_mhz)
    logger.info("All done. %d files, %d PNGs", len(mat_files), total_pngs)


if __name__ == "__main__":
    main()
