"""Convert DroneRFa .mat IQ files to pre-computed SCF/FAM .h5 files.

Usage:
  python scripts/precompute_scf_h5.py --data-dir ~/Desktop/dataset/droneRFa --output-dir ~/Desktop/dataset/scf_100ms_h5
  python scripts/precompute_scf_h5.py --data-dir ~/Desktop/dataset/droneRFa --segment-samples 1000000 --output-dir ~/Desktop/dataset/scf_10ms_avg_h5
  python scripts/precompute_scf_h5.py --data-dir ~/Desktop/dataset/droneRFa --device mps
  python scripts/precompute_scf_h5.py --data-dir ~/Desktop/dataset/droneRFa --device cuda:0 --pair-chunk-size 4096
  python scripts/precompute_scf_h5.py --data-dir ~/Desktop/dataset/droneRFa --fam-nfft 1024 --fam-hop 256 --alpha-max 0.2
  python scripts/precompute_scf_h5.py --data-dir ~/Desktop/dataset/droneRFa --include-labels 0 2 3 4
  python scripts/precompute_scf_h5.py --data-dir ~/Desktop/dataset/droneRFa --noise-profile mixed-3x --snr-low-min -15 --snr-low-max 0 --snr-high-min 0 --snr-high-max 15
  python scripts/precompute_scf_h5.py --data-dir ~/Desktop/dataset/droneRFa --snr-min -5 --snr-max 15 --noise-seed 42
  python scripts/precompute_scf_h5.py --data-dir ~/Desktop/dataset/droneRFa --clean --keep-zero-alpha
  python scripts/precompute_scf_h5.py --data-dir ~/Desktop/dataset/droneRFa --cleaning-manifest .../deepcluster_cleaning_manifest.csv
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

from src.data.cleaning_manifest import CleaningManifest, load_cleaning_manifest
from src.data.drone_rfa_io import count_iq_samples, parse_label, read_iq_samples, rf_channels_from_filename
from src.preprocess.scf import (
    DEFAULT_DYNAMIC_RANGE_DB,
    DEFAULT_FAM_HOP,
    DEFAULT_FAM_NFFT,
    DEFAULT_PAIR_CHUNK_SIZE,
    DEFAULT_SAMPLE_LENGTH,
    DEFAULT_SCF_ALPHA_BINS,
    DEFAULT_SCF_ALPHA_MAX,
    DEFAULT_SCF_ALPHA_RANGE,
    DEFAULT_SCF_F_BINS,
    compute_scf,
)
from src.preprocess.h5_precompute import run_precompute_batch
from src.preprocess.random_snr_awgn import add_random_snr_awgn_with_snr
from src.utils.cli import log_current_command
from src.utils.device import default_device
from src.utils.files import get_filename_with_suffix
from src.utils.logger import logger
from src.utils.paths import default_raw_data_dir

F_BINS = DEFAULT_SCF_F_BINS
ALPHA_BINS = DEFAULT_SCF_ALPHA_BINS
SUPPORTED_NOISE_PROFILES = ("random", "mixed-3x")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析 SCF 预计算参数，保留既有范围与互斥校验。"""

    parser = argparse.ArgumentParser(description="Convert DroneRFa .mat IQ files to SCF/FAM .h5 files")
    parser.add_argument("--data-dir", type=str, default=default_raw_data_dir(),
                        help="Directory containing .mat files")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Directory for output .h5 files (default: <data-dir-parent>/DroneRFa_scf_awgn_random_16class_h5, "
                             "DroneRFa_scf_awgn_mixed3x_16class_h5 for mixed-3x, or "
                             "DroneRFa_scf_16class_h5 with --clean; appends _cleaned before _h5 with --cleaning-manifest)")
    parser.add_argument("--sample-length", type=int, default=DEFAULT_SAMPLE_LENGTH,
                        help="Number of IQ points per SCF sample (default: %(default)s, 100 ms at 100 MHz)")
    parser.add_argument("--segment-samples", type=int, default=None,
                        help="IQ points per FAM segment (default: full --sample-length)")
    parser.add_argument("--segment-hop-samples", type=int, default=None,
                        help="Hop size between internal FAM segments. Defaults to --segment-samples")
    parser.add_argument("--fam-nfft", type=int, default=DEFAULT_FAM_NFFT,
                        help="FAM FFT size")
    parser.add_argument("--fam-hop", type=int, default=DEFAULT_FAM_HOP,
                        help="FAM hop size")
    parser.add_argument("--alpha-max", type=float, default=DEFAULT_SCF_ALPHA_MAX,
                        help="Half-width of normalized cyclic frequency range [-alpha_max, alpha_max]")
    parser.add_argument("--keep-zero-alpha", action="store_true",
                        help="Keep exact alpha=0 stationary PSD points instead of excluding them")
    parser.add_argument("--dynamic-range-db", type=float, default=DEFAULT_DYNAMIC_RANGE_DB,
                        help="Relative peak dB dynamic range for SCF amplitude compression")
    parser.add_argument("--f-bins", type=int, default=F_BINS,
                        help="Number of frequency bins in the SCF grid")
    parser.add_argument("--alpha-bins", type=int, default=ALPHA_BINS,
                        help="Number of cyclic-frequency bins in the SCF grid")
    parser.add_argument("--device", type=str, default=default_device(),
                        help='FAM compute device: "cpu", "cuda", "cuda:0", or "mps"')
    parser.add_argument("--pair-chunk-size", type=int, default=DEFAULT_PAIR_CHUNK_SIZE,
                        help="Number of (k, l) channel pairs per torch batch (default: %(default)s)")
    parser.add_argument("--include-labels", type=int, nargs="+", default=None,
                        help="Only process these original class labels, e.g. --include-labels 0 2 3 4")
    parser.add_argument("--cleaning-manifest", type=str, default=None,
                        help="Optional deepcluster_cleaning_manifest.csv to precompute only decision==keep IQ samples")
    parser.add_argument("--clean", action="store_true",
                        help="Skip AWGN noise; use clean IQ data for SCF precompute")
    parser.add_argument("--noise-profile", choices=SUPPORTED_NOISE_PROFILES, default="random",
                        help="Noise strategy: one random-AWGN version or clean/low/high mixed 3x")
    parser.add_argument("--snr-min", type=float, default=-5.0,
                        help="Minimum SNR in dB for AWGN")
    parser.add_argument("--snr-max", type=float, default=15.0,
                        help="Maximum SNR in dB for AWGN")
    parser.add_argument("--snr-low-min", type=float, default=-15.0,
                        help="Minimum SNR for the mixed-3x low-SNR version")
    parser.add_argument("--snr-low-max", type=float, default=0.0,
                        help="Maximum SNR for the mixed-3x low-SNR version (exclusive in intent)")
    parser.add_argument("--snr-high-min", type=float, default=0.0,
                        help="Minimum SNR for the mixed-3x high-SNR version")
    parser.add_argument("--snr-high-max", type=float, default=15.0,
                        help="Maximum SNR for the mixed-3x high-SNR version")
    parser.add_argument("--noise-seed", type=int, default=42,
                        help="Seed for deterministic AWGN")
    args = parser.parse_args(argv)
    if args.segment_samples is None:
        args.segment_samples = args.sample_length

    # 转换前校验噪声范围与互斥选项，避免无效配置进入文件处理。
    if not (0.0 < args.alpha_max <= 1.0):
        parser.error("--alpha-max must be in (0, 1]")
    if args.dynamic_range_db <= 0:
        parser.error("--dynamic-range-db must be positive")
    if args.snr_min > args.snr_max:
        parser.error("--snr-min must be <= --snr-max")
    if args.snr_low_min >= args.snr_low_max:
        parser.error("--snr-low-min must be < --snr-low-max")
    if args.snr_high_min >= args.snr_high_max:
        parser.error("--snr-high-min must be < --snr-high-max")
    if args.clean and args.noise_profile != "random":
        parser.error("--clean cannot be used with --noise-profile mixed-3x")
    return args


def process_one_mat(
    mat_path: str,
    output_dir: str,
    *,
    sample_length: int,
    segment_samples: int,
    segment_hop_samples: int | None,
    f_bins: int,
    alpha_bins: int,
    device: str,
    pair_chunk_size: int,
    fam_nfft: int = DEFAULT_FAM_NFFT,
    fam_hop: int = DEFAULT_FAM_HOP,
    alpha_range: tuple[float, float] = DEFAULT_SCF_ALPHA_RANGE,
    exclude_zero_alpha: bool = True,
    dynamic_range_db: float = DEFAULT_DYNAMIC_RANGE_DB,
    noise_profile: str = "random",
    snr_min: float = -5.0,
    snr_max: float = 15.0,
    snr_low_min: float = -15.0,
    snr_low_max: float = 0.0,
    snr_high_min: float = 0.0,
    snr_high_max: float = 15.0,
    noise_seed: int = 42,
    cleaning_manifest: CleaningManifest | None = None,
) -> tuple[str, int]:
    """转换单个 MAT 文件，返回源文件名与写入的单通道 SCF 样本总数。"""

    if noise_profile not in (*SUPPORTED_NOISE_PROFILES, "clean"):
        raise ValueError(f"Unsupported noise profile: {noise_profile}")
    if snr_low_min >= snr_low_max:
        raise ValueError("snr_low_min must be less than snr_low_max")
    if snr_high_min >= snr_high_max:
        raise ValueError("snr_high_min must be less than snr_high_max")

    if segment_hop_samples is None:
        segment_hop_samples = segment_samples

    mat_name = os.path.basename(mat_path)
    out_path = os.path.join(output_dir, get_filename_with_suffix(mat_path, ".h5"))
    label = parse_label(mat_name)
    # 各 RF 通道独立形成样本；背景保留双通道，其他文件沿用指定通道。
    rf_channels = rf_channels_from_filename(mat_name)

    logger.info("Processing: %s", mat_name)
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
                mat_name,
                channel_sample_counts,
            )

        # mixed-3x 为每条源样本输出 clean、低 SNR、高 SNR 三个版本。
        variants_per_sample = 3 if noise_profile == "mixed-3x" else 1
        num_samples = (
            sum(len(indices) for indices in channel_selected_indices.values())
            * variants_per_sample
        )
        if cleaning_manifest is not None and num_samples == 0:
            logger.info("Skipping %s: no keep samples in cleaning manifest", mat_name)
            return mat_name, 0
        # 输入和输出均由上下文管理器关闭，读取或特征计算失败时也释放句柄。
        with h5py.File(out_path, "w") as h5f:
            h5f.create_dataset(
                "scf",
                shape=(num_samples, 1, alpha_bins, f_bins),
                chunks=(1, 1, alpha_bins, f_bins),
                dtype="f4",
            )
            h5f.create_dataset("labels", shape=(num_samples,), dtype="i8")
            h5f.create_dataset("is_clean", shape=(num_samples,), dtype="?")
            h5f.create_dataset("snr_db", shape=(num_samples,), dtype="f4")
            h5f.create_dataset("source_sample_idx", shape=(num_samples,), dtype="i8")
            h5f.create_dataset("rf_channel", shape=(num_samples,), dtype="i1")
            h5f.create_dataset("augmentation_variant", shape=(num_samples,), dtype="S16")
            h5f.attrs["noise_profile"] = "clean" if noise_profile == "clean" else noise_profile
            h5f.attrs["sample_length"] = int(sample_length)
            h5f.attrs["segment_samples"] = int(segment_samples)
            h5f.attrs["segment_hop_samples"] = int(segment_hop_samples)
            h5f.attrs["fam_nfft"] = int(fam_nfft)
            h5f.attrs["fam_hop"] = int(fam_hop)
            h5f.attrs["alpha_range"] = np.asarray(alpha_range, dtype=np.float32)
            h5f.attrs["exclude_zero_alpha"] = bool(exclude_zero_alpha)
            h5f.attrs["dynamic_range_db"] = float(dynamic_range_db)
            h5f.attrs["normalization"] = "db_principal_zscore"
            if cleaning_manifest is not None:
                h5f.attrs["cleaning_manifest"] = cleaning_manifest.path.name
                h5f.attrs["cleaning_manifest_sha256"] = cleaning_manifest.sha256

            f_axis = (
                -0.5 + (np.arange(f_bins, dtype=np.float64) + 0.5) * (1.0 / f_bins)
            ).astype(np.float32)
            alpha_axis = (
                alpha_range[0]
                + (np.arange(alpha_bins, dtype=np.float64) + 0.5)
                * ((alpha_range[1] - alpha_range[0]) / alpha_bins)
            ).astype(np.float32)
            channel_offset = 0
            for rf_channel, selected_indices in channel_selected_indices.items():
                for local_idx, sample_idx in enumerate(
                    tqdm(
                        selected_indices,
                        total=len(selected_indices),
                        desc=f"  {mat_name} RF{rf_channel}",
                    )
                ):
                    iq = read_iq_samples(
                        src,
                        rf_channel=rf_channel,
                        sample_length=sample_length,
                        start_sample_idx=sample_idx,
                        end_sample_idx=sample_idx + 1,
                    )
                    iq = torch.as_tensor(iq, dtype=torch.complex64, device=device)
                    if noise_profile == "mixed-3x":
                        variant_specs = (
                            ("clean", True, None, None),
                            ("snr_low", False, snr_low_min, snr_low_max),
                            ("snr_high", False, snr_high_min, snr_high_max),
                        )
                    elif noise_profile == "clean":
                        variant_specs = (("clean", True, None, None),)
                    else:
                        variant_specs = (("random", False, snr_min, snr_max),)

                    for variant_idx, (variant_name, is_clean, range_min, range_max) in enumerate(
                        variant_specs
                    ):
                        variant_iq = iq
                        snr_value = np.nan
                        if not is_clean:
                            # 文件、RF 通道、样本起点和版本共同确定随机身份。
                            variant_iq, sampled_snr = add_random_snr_awgn_with_snr(
                                iq,
                                file_id=f"{mat_name}:RF{rf_channel}",
                                start_idx=sample_idx,
                                snr_min=float(range_min),
                                snr_max=float(range_max),
                                noise_seed=noise_seed,
                                variant_idx=variant_idx,
                                device=device,
                            )
                            snr_value = float(sampled_snr[0].item())

                        # 单通道 IQ 转为一维序列，SCF 按样本做 dB 压缩与主定义域 z-score 后写入 H5。
                        signal = variant_iq[0, 0, :]
                        scf, f_axis, alpha_axis = compute_scf(
                            signal,
                            segment_samples=segment_samples,
                            segment_hop_samples=segment_hop_samples,
                            f_bins=f_bins,
                            alpha_bins=alpha_bins,
                            device=device,
                            pair_chunk_size=pair_chunk_size,
                            fam_nfft=fam_nfft,
                            fam_hop=fam_hop,
                            alpha_range=alpha_range,
                            exclude_zero_alpha=exclude_zero_alpha,
                            dynamic_range_db=dynamic_range_db,
                        )
                        # 按 RF 通道分组，组内稠密写入保留样本并记录原始 source_sample_idx。
                        output_idx = (
                            channel_offset + local_idx * variants_per_sample + variant_idx
                        )
                        h5f["scf"][output_idx] = (
                            scf
                            .detach()
                            .cpu()
                            .numpy()
                        )
                        h5f["labels"][output_idx] = label
                        h5f["is_clean"][output_idx] = is_clean
                        h5f["snr_db"][output_idx] = snr_value
                        h5f["source_sample_idx"][output_idx] = sample_idx
                        h5f["rf_channel"][output_idx] = rf_channel
                        h5f["augmentation_variant"][output_idx] = variant_name
                channel_offset += len(selected_indices) * variants_per_sample

            h5f.create_dataset("f_axis", data=f_axis)
            h5f.create_dataset("alpha_axis", data=alpha_axis)

    logger.info("Done: %s -> %d SCF samples", mat_name, num_samples)
    return mat_name, num_samples


def main() -> None:
    # 解析并校验参数，记录实际执行命令。
    args = parse_args()
    log_current_command(logger)

    cleaning_manifest = (
        load_cleaning_manifest(args.cleaning_manifest) if args.cleaning_manifest else None
    )

    # 未指定输出目录时，按噪声模式与是否清洗选择数据目录同级的独立产物目录。
    data_dir = os.path.expanduser(args.data_dir)
    output_suffix = "_cleaned_h5" if cleaning_manifest is not None else "_h5"
    if args.output_dir:
        output_dir = os.path.expanduser(args.output_dir)
    elif args.clean:
        output_dir = str(Path(data_dir).parent / f"DroneRFa_scf_16class{output_suffix}")
    elif args.noise_profile == "mixed-3x":
        output_dir = str(Path(data_dir).parent / f"DroneRFa_scf_awgn_mixed3x_16class{output_suffix}")
    else:
        output_dir = str(Path(data_dir).parent / f"DroneRFa_scf_awgn_random_16class{output_suffix}")

    # 共享批处理器负责文件筛选，单文件回调沿用既有设备与特征计算参数。
    os.makedirs(output_dir, exist_ok=True)
    run_precompute_batch(
        data_dir,
        output_dir,
        process_one_mat=process_one_mat,
        process_kwargs={
            "sample_length": args.sample_length,
            "segment_samples": args.segment_samples,
            "segment_hop_samples": args.segment_hop_samples,
            "f_bins": args.f_bins,
            "alpha_bins": args.alpha_bins,
            "fam_nfft": args.fam_nfft,
            "fam_hop": args.fam_hop,
            "alpha_range": (-args.alpha_max, args.alpha_max),
            "exclude_zero_alpha": not args.keep_zero_alpha,
            "dynamic_range_db": args.dynamic_range_db,
            "device": args.device,
            "pair_chunk_size": args.pair_chunk_size,
            "noise_profile": "clean" if args.clean else args.noise_profile,
            "snr_min": args.snr_min,
            "snr_max": args.snr_max,
            "snr_low_min": args.snr_low_min,
            "snr_low_max": args.snr_low_max,
            "snr_high_min": args.snr_high_min,
            "snr_high_max": args.snr_high_max,
            "noise_seed": args.noise_seed,
        },
        include_labels=args.include_labels,
        cleaning_manifest=cleaning_manifest,
        log_label="SCF samples",
    )


if __name__ == "__main__":
    main()
