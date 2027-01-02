"""图传检测的单通道 STFT 与训练期原窗、加噪双视图。"""

from collections.abc import Sequence
import hashlib
import json

import torch

from src.data.detection_iq_dataset import DetectionIQSample
from src.preprocess.iq_augmentation import IQAugmentationConfig, augment_iq_batch
from src.preprocess.stft import (
    DEFAULT_HOP_LENGTH,
    DEFAULT_N_FFT,
    DEFAULT_WIN_LENGTH,
    clip_scale_and_pool_stft,
    compute_stft,
)


STFT_CONFIG = {
    "n_fft": DEFAULT_N_FFT, "win_length": DEFAULT_WIN_LENGTH, "hop_length": DEFAULT_HOP_LENGTH,
    "output_freq_bins": 512, "output_time_bins": 512,
}

# R 是整窗录波与新增噪声的功率比，不能当作图传带内 SNR。
AWGN_RATIOS_DB = (0, 5, 10)
_AWGN_CONFIGS = tuple(
    IQAugmentationConfig(
        probability=1, time_roll_probability=0, inversion_probability=0, frequency_shift_probability=0,
        awgn_probability=1, awgn_ratio_db=(ratio, ratio),
    )
    for ratio in AWGN_RATIOS_DB
)


@torch.no_grad()
def detection_stft(iq: torch.Tensor) -> torch.Tensor:
    """将设备上的 [B, 2, N] 实数 I、Q 转为 [B, 1, 512, 512] 的 float32 谱图。"""
    if iq.ndim != 3 or not len(iq) or iq.shape[1] != 2 or not iq.shape[2]:
        raise ValueError("iq must have shape [B, 2, N] with B, N > 0")
    if iq.dtype != torch.float32:
        raise TypeError("iq must be float32")
    signal = torch.complex(iq[:, :1], iq[:, 1:])
    stft = compute_stft(signal, device=str(iq.device), **STFT_CONFIG)
    return clip_scale_and_pool_stft(stft, 512, inplace=True)


def _window_seed(sample: DetectionIQSample, seed: int, epoch: int) -> int:
    key = [seed, epoch, sample.source_file, sample.source_sample_idx, sample.rf_channel]
    return int.from_bytes(hashlib.sha256(json.dumps(key).encode()).digest()[:8], "big")


@torch.no_grad()
def training_views(
    iq: torch.Tensor, samples: Sequence[DetectionIQSample], *, sample_rate: float, seed: int, epoch: int,
) -> torch.Tensor:
    """按 [原窗0, 加噪0, 原窗1, 加噪1, ...] 返回训练谱图，轮次从 1 开始。"""
    if epoch < 1:
        raise ValueError("epoch must start at 1")
    if len(samples) != len(iq):
        raise ValueError("Expected one sample identity per IQ window")
    original = detection_stft(iq)
    noisy = torch.empty_like(iq)
    for i, sample in enumerate(samples):
        # 第 0 轮种子只确定循环起点；每轮按物理键重新抽噪声，不依赖微批大小或遍历顺序。
        start = _window_seed(sample, seed, 0)
        config = _AWGN_CONFIGS[(start + epoch - 1) % len(_AWGN_CONFIGS)]
        generator = torch.Generator(device=iq.device).manual_seed(_window_seed(sample, seed, epoch))
        noisy[i:i + 1] = augment_iq_batch(
            iq[i:i + 1], sample_rate=sample_rate, config=config, generator=generator,
        )
    # 原窗和加噪分开做 STFT，避免千万点 IQ 同时展开两份全分辨率时频图。
    return torch.stack((original, detection_stft(noisy)), dim=1).flatten(0, 1)
