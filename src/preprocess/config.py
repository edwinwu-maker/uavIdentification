"""从 CLI 解析后的预计算参数，计算层不依赖 argparse。"""

from dataclasses import dataclass
from typing import ClassVar

from src.data.drone_rfa_io import DEFAULT_IQ_READER, IQ_READERS
from src.preprocess.stft import (
    DEFAULT_N_FFT,
    DEFAULT_OUTPUT_FREQ_BINS,
    DEFAULT_OUTPUT_TIME_BINS,
    stft_source_time_bins,
)


def _validate_reader(reader_workers: int, iq_reader: str) -> None:
    if reader_workers < 0:
        raise ValueError("--reader-workers must be non-negative")
    if iq_reader not in IQ_READERS:
        raise ValueError("--iq-reader must be h5py or auto")


@dataclass(frozen=True)
class PrecomputeConfig:
    rf_mode: str
    sample_length: int
    device: str


@dataclass(frozen=True)
class StftConfig(PrecomputeConfig):
    feature: ClassVar[str] = "stft"
    batch_size: int
    reader_workers: int = 0
    iq_reader: str = DEFAULT_IQ_READER
    output_freq_bins: int = DEFAULT_OUTPUT_FREQ_BINS
    output_time_bins: int = DEFAULT_OUTPUT_TIME_BINS

    def __post_init__(self):
        _validate_reader(self.reader_workers, self.iq_reader)
        if self.sample_length <= 0:
            raise ValueError("--sample-length must be positive")
        if not 1 <= self.output_freq_bins <= DEFAULT_N_FFT:
            raise ValueError(f"--stft-freq-bins must be in [1, {DEFAULT_N_FFT}], got {self.output_freq_bins}")
        source_time_bins = stft_source_time_bins(self.sample_length)
        if not 1 <= self.output_time_bins <= source_time_bins:
            raise ValueError(f"--stft-time-bins must be in [1, {source_time_bins}], got {self.output_time_bins}")
        if self.batch_size <= 0:
            raise ValueError("--batch-size must be positive")


@dataclass(frozen=True)
class ScfConfig(PrecomputeConfig):
    feature: ClassVar[str] = "scf"
    segment_samples: int
    segment_hop_samples: int
    fam_nfft: int
    fam_hop: int
    alpha_max: float
    keep_zero_alpha: bool
    dynamic_range_db: float
    f_bins: int
    alpha_bins: int
    pair_chunk_size: int
    fam_frame_policy: str = "smooth"
    reader_workers: int = 0
    iq_reader: str = DEFAULT_IQ_READER

    def __post_init__(self):
        _validate_reader(self.reader_workers, self.iq_reader)
        if self.fam_frame_policy not in ("aligned", "smooth"):
            raise ValueError("--fam-frame-policy must be aligned or smooth")
        if not (0.0 < self.alpha_max <= 1.0):
            raise ValueError("--alpha-max must be in (0, 1]")
        if self.dynamic_range_db <= 0:
            raise ValueError("--dynamic-range-db must be positive")

    @property
    def alpha_range(self) -> tuple[float, float]:
        return -self.alpha_max, self.alpha_max
