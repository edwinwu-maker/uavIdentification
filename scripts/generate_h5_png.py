"""从预计算 STFT 或 SCF/FAM .h5 文件批量导出单通道 PNG 图像。

Usage:
  python scripts/generate_h5_png.py --feature stft --h5-dir ~/Desktop/dataset/DroneRFa_stft_16class_h5
  python scripts/generate_h5_png.py --feature scf --h5-dir ~/Desktop/dataset/DroneRFa_scf_16class_h5
  python scripts/generate_h5_png.py --feature scf --h5-dir ... --save-root outputs/figures/scf_png
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import h5py
import tqdm

from src.data.drone_rfa_io import EXCLUDED_CLASS_CODES
from src.data.h5_dataset import validate_h5_feature_file
from src.preprocess.stft import DEFAULT_HOP_LENGTH, DEFAULT_N_FFT, DEFAULT_SAMPLE_LENGTH, DEFAULT_SAMPLE_RATE
from src.utils.feature_config import get_feature_config
from src.utils.files import list_files_by_suffix
from src.utils.logger import log_current_command, logger
from src.utils.paths import build_sample_png_path
from src.utils.plot import ScfSamplePlotter, StftSamplePlotter, stft_plot_axes


def _make_plotter(h5f: h5py.File, feature: str):
    if feature == "stft":
        ds = h5f["stft"]
        sample_length = int(h5f.attrs.get("sample_length", DEFAULT_SAMPLE_LENGTH))
        n_fft = int(h5f.attrs.get("n_fft", DEFAULT_N_FFT))
        hop_length = int(h5f.attrs.get("hop_length", DEFAULT_HOP_LENGTH))
        source_time_bins = int(h5f.attrs.get("source_time_bins", 0)) or (sample_length // hop_length + 1)
        freqs, times = stft_plot_axes(
            sample_rate=DEFAULT_SAMPLE_RATE,
            n_fft=n_fft,
            hop_length=hop_length,
            source_time_bins=source_time_bins,
            output_freq_bins=ds.shape[2],
            output_time_bins=ds.shape[3],
        )
        return StftSamplePlotter(freqs, times)
    return ScfSamplePlotter(h5f["f_axis"][:], h5f["alpha_axis"][:])


def process_one_h5(h5_path: str, save_root: str, *, feature: str) -> None:
    """读取并校验特征 H5，逐样本导出 PNG；单样本绘图失败时记录并继续。"""
    h5_name = os.path.basename(h5_path)
    stem = os.path.splitext(h5_name)[0]
    drone_code = stem.split("_")[0]

    logger.info("Processing: %s", h5_name)
    with h5py.File(h5_path, "r") as h5f:
        num_samples, _ = validate_h5_feature_file(h5f, feature)
        data_ds, labels, rf_channels = h5f[feature], h5f["labels"], h5f["rf_channel"]
        with _make_plotter(h5f, feature) as plotter:
            for i in tqdm.tqdm(range(num_samples), total=num_samples, desc=f"  {h5_name}"):
                rf_channel = int(rf_channels[i])
                save_path = build_sample_png_path(save_root, drone_code, stem, i, rf_channel)
                # 逐行读取放在 try 外，读取错误向外传播，仅绘图失败时继续。
                sample_slice = data_ds[i]
                label = int(labels[i])
                title = (
                    f"RF{rf_channel} — Sample {i} (label={label})"
                    if feature == "stft"
                    else f"RF{rf_channel} SCF - Sample {i} (label={label})"
                )
                try:
                    plotter.save(sample_slice, save_path, title=title)
                except Exception as exc:
                    logger.error("Sample %d: %s", i, exc)
    logger.info("Done: %s", h5_name)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate STFT or SCF/FAM PNGs from pre-computed .h5 files")
    parser.add_argument("--feature", choices=("stft", "scf"), default="stft", help="Feature type in H5 files")
    parser.add_argument("--h5-dir", type=str, default=None, help="Directory containing feature .h5 files")
    parser.add_argument("--save-root", type=str, default=None,
                        help="Output PNG directory (default: sibling <feature>_png next to --h5-dir)")
    args = parser.parse_args(argv)
    if args.h5_dir is None:
        args.h5_dir = get_feature_config(args.feature).default_data_dir
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)

    h5_dir = os.path.expanduser(args.h5_dir)
    save_root = (
        str(Path(h5_dir).parent / f"{args.feature}_png")
        if args.save_root is None
        else os.path.expanduser(args.save_root)
    )
    os.makedirs(save_root, exist_ok=True)

    h5_files = [
        path for path in list_files_by_suffix(h5_dir, ".h5")
        if Path(path).stem.split("_")[0] not in EXCLUDED_CLASS_CODES
    ]
    logger.info("Found %d .h5 files in %s | Output: %s", len(h5_files), h5_dir, save_root)
    for h5_path in tqdm.tqdm(h5_files, desc="Processing .h5 files"):
        process_one_h5(h5_path, save_root, feature=args.feature)
    logger.info("All done!")


if __name__ == "__main__":
    main()
