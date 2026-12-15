"""Generate clean FFT spectrum PNGs directly from raw DroneRFa IQ files (always RF0 and RF1).

Usage:
  ~/Desktop/venv/bin/python scripts/generate_raw_fft_png.py --data-dir ~/Desktop/dataset/droneRFa
  ~/Desktop/venv/bin/python scripts/generate_raw_fft_png.py --data-dir ~/Desktop/dataset/droneRFa --paired
  ~/Desktop/venv/bin/python scripts/generate_raw_fft_png.py --data-dir ~/Desktop/dataset/droneRFa --device mps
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

    def __post_init__(self) -> None:
        if self.sample_length <= 0:
            raise ValueError(f"sample_length must be positive, got {self.sample_length}")
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.plot_bins <= 0:
            raise ValueError(f"plot_bins must be positive, got {self.plot_bins}")


@dataclass(frozen=True)
class _MatMetadata:
    """由原始 MAT 文件名解析得到的标识信息。"""

    filename: str
    signal_code: str
    label: int


def _parse_mat_metadata(mat_path: str) -> _MatMetadata:
    filename = os.path.basename(mat_path)
    return _MatMetadata(
        filename=filename,
        signal_code=signal_code_from_filename(filename) or "background",
        label=parse_label(filename),
    )


def build_fft_freq_axis(
    sample_length: int,
    *,
    sample_rate: float = FS,
    plot_bins: int = DEFAULT_PLOT_BINS,
) -> np.ndarray:
    """按 fftshift(fftfreq) 线性规律构建绘图频率轴（MHz），避免为 10M 点分配整段频率数组。"""
    if sample_length <= 0:
        raise ValueError(f"sample_length must be positive, got {sample_length}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if plot_bins <= 0:
        raise ValueError(f"plot_bins must be positive, got {plot_bins}")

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
    with torch.inference_mode():
        fft_vals = torch.fft.fftshift(torch.fft.fft(iq_1d.to(dtype=torch.complex64)))
        mag_db = 20.0 * torch.log10(fft_vals.abs() + EPS)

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
    return mag_plot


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
    )
    iq_tensor = torch.as_tensor(iq[0, 0], dtype=torch.complex64, device=config.device)
    return compute_fft_magnitude_db(iq_tensor, plot_bins=config.plot_bins)


def _export_single_channel_pngs(
    src: h5py.File,
    meta: _MatMetadata,
    save_root: Path,
    freqs_mhz: np.ndarray,
    config: FftExportConfig,
    plotter: FftSpectrumPlotter,
) -> int:
    total_pngs = 0
    for rf_channel in RF_CHANNELS:
        num_samples = count_iq_samples(src, rf_channel=rf_channel, sample_length=config.sample_length)
        total_pngs += num_samples
        for sample_idx in tqdm(range(num_samples), total=num_samples, desc=f"  {meta.filename} RF{rf_channel}", leave=False):
            mag_db = _read_channel_magnitude_db(src, rf_channel, sample_idx, config)
            save_path = build_raw_sample_png_path(
                save_root, filename=meta.filename, sample_idx=sample_idx, rf_channel=rf_channel,
            )
            title = (
                f"{meta.signal_code} / RF{rf_channel} FFT — Sample {sample_idx} — Clean "
                f"(label={meta.label}, N={config.sample_length})"
            )
            plotter.save(freqs_mhz, mag_db, save_path, title=title)
            logger.debug("Saved sample %d to %s", sample_idx, save_path)
    return total_pngs


def _export_paired_pngs(
    src: h5py.File,
    meta: _MatMetadata,
    save_root: Path,
    freqs_mhz: np.ndarray,
    config: FftExportConfig,
    plotter: FftSpectrumPlotter,
) -> int:
    num_samples = count_paired_iq_samples(src, sample_length=config.sample_length)
    for sample_idx in tqdm(range(num_samples), total=num_samples, desc=f"  {meta.filename} RF0/RF1", leave=False):
        mags = tuple(_read_channel_magnitude_db(src, rf_channel, sample_idx, config) for rf_channel in RF_CHANNELS)
        save_path = build_raw_sample_png_path(
            save_root, filename=meta.filename, sample_idx=sample_idx, rf_channel=RF_CHANNELS,
        )
        title = (
            f"{meta.signal_code} / RF0 vs RF1 FFT — Sample {sample_idx} — Clean "
            f"(label={meta.label}, N={config.sample_length})"
        )
        plotter.save(freqs_mhz, mags, save_path, title=title)
        logger.debug("Saved paired sample %d to %s", sample_idx, save_path)
    return num_samples


def process_one_mat(
    mat_path: str,
    save_root: Path,
    *,
    sample_length: int = SAMPLE_LENGTH,
    sample_rate: float = FS,
    plot_bins: int = DEFAULT_PLOT_BINS,
    device: str = "cpu",
    paired: bool = False,
    plotter: FftSpectrumPlotter | None = None,
    freqs_mhz: np.ndarray | None = None,
) -> int:
    """读取一个原始 MAT 文件，固定导出 RF0/RF1 的 clean IQ FFT PNG（单通道或双通道对比），返回导图数。"""
    config = FftExportConfig(
        sample_length=sample_length,
        sample_rate=sample_rate,
        plot_bins=plot_bins,
        device=device,
        paired=paired,
    )
    if plotter is not None and plotter.dual != config.paired:
        raise ValueError(f"plotter.dual ({plotter.dual}) does not match paired ({config.paired})")

    meta = _parse_mat_metadata(mat_path)
    active_freqs = (
        freqs_mhz
        if freqs_mhz is not None
        else build_fft_freq_axis(config.sample_length, sample_rate=config.sample_rate, plot_bins=config.plot_bins)
    )

    logger.info("Processing: %s (%s -> %s, paired=%s)", meta.filename, meta.signal_code, RF_CHANNELS, config.paired)
    # 仅在未传入外部 plotter 时自行创建并关闭，保持单独调用向后兼容。
    plotter_ctx = (
        nullcontext(plotter)
        if plotter is not None
        else FftSpectrumPlotter(sample_rate=config.sample_rate, dual=config.paired)
    )
    with h5py.File(mat_path, "r") as src, plotter_ctx as active_plotter:
        export_fn = _export_paired_pngs if config.paired else _export_single_channel_pngs
        total_pngs = export_fn(src, meta, save_root, active_freqs, config, active_plotter)

    logger.info("Done: %s -> %d PNGs", meta.filename, total_pngs)
    return total_pngs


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
            total_pngs += process_one_mat(
                os.path.join(data_dir, filename),
                save_root,
                sample_length=config.sample_length,
                sample_rate=config.sample_rate,
                plot_bins=config.plot_bins,
                device=config.device,
                paired=config.paired,
                plotter=plotter,
                freqs_mhz=freqs_mhz,
            )
    logger.info("All done. %d files, %d PNGs", len(mat_files), total_pngs)


if __name__ == "__main__":
    main()
