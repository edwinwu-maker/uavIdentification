"""从 CLI 解析后的预计算参数，计算层不依赖 argparse。"""

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class PrecomputeConfig:
    rf_mode: str
    sample_length: int
    device: str


@dataclass(frozen=True)
class StftConfig(PrecomputeConfig):
    feature: ClassVar[str] = "stft"
    batch_size: int

    def __post_init__(self):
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

    def __post_init__(self):
        if not (0.0 < self.alpha_max <= 1.0):
            raise ValueError("--alpha-max must be in (0, 1]")
        if self.dynamic_range_db <= 0:
            raise ValueError("--dynamic-range-db must be positive")

    @property
    def alpha_range(self) -> tuple[float, float]:
        return -self.alpha_max, self.alpha_max
