"""将 DroneRFa 原始 .mat IQ 文件预计算为单通道 STFT 或 SCF/FAM .h5 文件。

Usage:
  python scripts/precompute_features.py --feature stft --stft-freq-bins 256 --stft-time-bins 512
  python scripts/precompute_features.py --feature stft --rf-mode independent --reader-workers 3 --batch-size 1
  python scripts/precompute_features.py --feature scf --rf-mode independent --reader-workers 1 --device mps
  python scripts/precompute_features.py --feature stft --iq-reader h5py
  python scripts/precompute_features.py --feature scf --rf-mode independent --cleaning-manifest .../deepcluster_cleaning_manifest.csv
  python scripts/precompute_features.py --feature stft --data-dir ~/Desktop/dataset/droneRFa --device mps
  python scripts/precompute_features.py --feature stft --rf-mode reverse --device mps
  python scripts/precompute_features.py --feature scf --rf-mode reverse --device mps
  python scripts/precompute_features.py --feature scf --sample-length 10000000 --fam-frame-policy aligned --device mps
  python scripts/precompute_features.py --feature stft --data-dir ... --output-dir ... --batch-size 1
  python scripts/precompute_features.py --feature scf --data-dir ~/Desktop/dataset/droneRFa --output-dir ~/Desktop/dataset/scf_100ms_h5 --device mps
  python scripts/precompute_features.py --feature scf --data-dir ... --segment-samples 1000000 --fam-nfft 1024 --fam-hop 256 --alpha-max 0.2
  python scripts/precompute_features.py --feature stft --data-dir ... --include-labels 0 2 3 4 --cleaning-manifest .../deepcluster_cleaning_manifest.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.drone_rfa_io import DEFAULT_IQ_READER, IQ_READERS
from src.preprocess.config import ScfConfig, StftConfig
from src.preprocess.precompute import precompute
from src.preprocess.scf import (
    DEFAULT_DYNAMIC_RANGE_DB,
    DEFAULT_FAM_HOP,
    DEFAULT_FAM_NFFT,
    DEFAULT_PAIR_CHUNK_SIZE,
    DEFAULT_SCF_ALPHA_BINS,
    DEFAULT_SCF_ALPHA_MAX,
    DEFAULT_SCF_F_BINS,
)
from src.preprocess.stft import DEFAULT_OUTPUT_FREQ_BINS, DEFAULT_OUTPUT_TIME_BINS, DEFAULT_SAMPLE_LENGTH
from src.utils.device import default_device
from src.utils.logger import log_current_command, logger
from src.utils.paths import default_raw_data_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert DroneRFa .mat IQ files to STFT or SCF/FAM .h5 files")
    parser.add_argument("--feature", choices=("stft", "scf"), default="stft", help="Feature type to precompute")
    parser.add_argument("--rf-mode", choices=("normal", "reverse", "independent"), default="normal",
                        help="Reverse swaps non-background channels. Independent writes one row per RF per slice "
                             "(default: normal)")
    parser.add_argument("--data-dir", type=str, default=default_raw_data_dir(), help="Directory containing .mat files")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output .h5 directory (default: <data-dir-parent>/DroneRFa_<feature>_16class[_reverse|_independent][_cleaned][_smooth][_<F>x<T>]_h5)",
    )
    parser.add_argument("--sample-length", type=int, default=DEFAULT_SAMPLE_LENGTH,
                        help="IQ points per sample (default: %(default)s, 100 ms at 100 MHz)")
    parser.add_argument("--device", type=str, default=default_device(), help='Torch device: "cpu", "cuda:0", or "mps"')
    parser.add_argument("--include-labels", type=int, nargs="+", default=None,
                        help="Only process these original class labels, e.g. --include-labels 0 2 3 4")
    parser.add_argument("--cleaning-manifest", type=str, default=None,
                        help="Optional deepcluster_cleaning_manifest.csv to keep only decision==keep IQ samples")
    parser.add_argument("--reader-workers", type=int, default=0, help="MAT reader processes (default: 0, serial)")
    parser.add_argument("--iq-reader", choices=IQ_READERS, default=DEFAULT_IQ_READER,
                        help="MAT IQ reader (auto tries direct gzip chunks, default: %(default)s)")
    # STFT 专用参数
    parser.add_argument("--batch-size", type=int, default=1, help="STFT batch size (stft only)")
    parser.add_argument("--stft-freq-bins", type=int, default=DEFAULT_OUTPUT_FREQ_BINS,
                        help="STFT output frequency bins (stft only, 1 to 2048, default: %(default)s)")
    parser.add_argument("--stft-time-bins", type=int, default=DEFAULT_OUTPUT_TIME_BINS,
                        help="STFT output time bins (stft only, 1 to source frame count, default: %(default)s)")
    # SCF/FAM 专用参数
    parser.add_argument("--segment-samples", type=int, default=None,
                        help="IQ points per FAM segment (scf only; default: full --sample-length)")
    parser.add_argument("--segment-hop-samples", type=int, default=None,
                        help="Hop between internal FAM segments (scf only; default: --segment-samples)")
    parser.add_argument("--fam-nfft", type=int, default=DEFAULT_FAM_NFFT, help="FAM FFT size (scf only)")
    parser.add_argument("--fam-hop", type=int, default=DEFAULT_FAM_HOP, help="FAM hop size (scf only)")
    parser.add_argument("--fam-frame-policy", choices=("aligned", "smooth"), default="smooth",
                        help="FAM frame count (scf only, default: smooth). Smooth trims up to 2%% more frames "
                             "to use an aligned FFT length with only factors 2, 3 and 5.")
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
    common = {
        "rf_mode": args.rf_mode,
        "sample_length": args.sample_length,
        "device": "cuda:0" if args.device == "cuda" else args.device,
        "reader_workers": args.reader_workers,
        "iq_reader": args.iq_reader,
    }
    try:
        if args.feature == "scf":
            segment = args.sample_length if args.segment_samples is None else args.segment_samples
            args.config = ScfConfig(
                **common, segment_samples=segment, segment_hop_samples=args.segment_hop_samples or segment,
                fam_nfft=args.fam_nfft, fam_hop=args.fam_hop, alpha_max=args.alpha_max,
                fam_frame_policy=args.fam_frame_policy,
                keep_zero_alpha=args.keep_zero_alpha, dynamic_range_db=args.dynamic_range_db,
                f_bins=args.f_bins, alpha_bins=args.alpha_bins, pair_chunk_size=args.pair_chunk_size,
            )
        else:
            args.config = StftConfig(
                **common, batch_size=args.batch_size,
                output_freq_bins=args.stft_freq_bins, output_time_bins=args.stft_time_bins,
            )
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)
    precompute(
        args.config, data_dir=os.path.expanduser(args.data_dir), output_dir=args.output_dir,
        include_labels=args.include_labels, manifest_path=args.cleaning_manifest,
    )


if __name__ == "__main__":
    main()
