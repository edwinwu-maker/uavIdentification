"""SCF/FAM feature generation helpers."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch

from src.preprocess.fam import DEFAULT_NYQUIST_GUARD_BINS, FAM_F_RANGE, compute_fam_grid
from src.preprocess.normalization import normalize_zscore

DEFAULT_SAMPLE_LENGTH = 10_000_000
DEFAULT_PAIR_CHUNK_SIZE = 512
DEFAULT_FAM_NFFT = 1024
DEFAULT_FAM_HOP = 256
DEFAULT_SCF_ALPHA_MAX = 0.2
DEFAULT_SCF_ALPHA_RANGE = (-DEFAULT_SCF_ALPHA_MAX, DEFAULT_SCF_ALPHA_MAX)
DEFAULT_SCF_F_BINS = 256
DEFAULT_SCF_ALPHA_BINS = 256
DEFAULT_DYNAMIC_RANGE_DB = 50.0
_PRINCIPAL_DOMAIN_BOUNDARY = 0.5


def _iter_scf_segments(
    x: torch.Tensor,
    *,
    segment_samples: int,
    segment_hop_samples: int,
) -> Iterator[torch.Tensor]:
    """迭代 IQ 分段：满长样本仅取完整段，短样本单段右侧补零。"""
    total_samples = x.numel()
    if total_samples == 0:
        return
    if total_samples < segment_samples:
        pad = torch.zeros(segment_samples - total_samples, dtype=x.dtype, device=x.device)
        yield torch.cat((x, pad))
        return
    # 舍弃不足一整段的尾部残段，避免大比例补零向非零 alpha 泄漏旁瓣。
    for start in range(0, total_samples - segment_samples + 1, segment_hop_samples):
        yield x[start : start + segment_samples]


def compute_scf(
    x: torch.Tensor,
    *,
    segment_samples: int,
    segment_hop_samples: int | None,
    f_bins: int,
    alpha_bins: int,
    device: str,
    pair_chunk_size: int,
    fam_nfft: int = DEFAULT_FAM_NFFT,
    fam_hop: int = DEFAULT_FAM_HOP,
    fam_frame_policy: str = "aligned",
    f_range: tuple[float, float] = FAM_F_RANGE,
    alpha_range: tuple[float, float] = DEFAULT_SCF_ALPHA_RANGE,
    exclude_zero_alpha: bool = True,
    nyquist_guard_bins: int = DEFAULT_NYQUIST_GUARD_BINS,
    dynamic_range_db: float = DEFAULT_DYNAMIC_RANGE_DB,
    remove_dc: bool = True,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """计算单通道复数 IQ 序列的 SCF 矩阵及坐标轴（跨分段均值、dB 压缩与主定义域 z-score）。"""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional complex IQ sequence")
    if segment_samples <= 0:
        raise ValueError("segment_samples must be positive")
    if segment_hop_samples is not None and segment_hop_samples <= 0:
        raise ValueError("segment_hop_samples must be positive")
    if dynamic_range_db <= 0:
        raise ValueError("dynamic_range_db must be positive")

    hop = segment_samples if segment_hop_samples is None else segment_hop_samples
    if remove_dc and x.numel() > 0:
        # 去除 IQ 直流偏置，避免 (f=0, alpha=0) 尖峰抬高全局峰值。
        x = x - x.mean()

    merged_fam_grid: torch.Tensor | None = None
    segment_count = 0
    f_axis: np.ndarray | None = None
    alpha_axis: np.ndarray | None = None

    for segment in _iter_scf_segments(x, segment_samples=segment_samples, segment_hop_samples=hop):
        segment_fam_grid, f_axis, alpha_axis = compute_fam_grid(
            segment,
            nfft=fam_nfft,
            hop=fam_hop,
            frame_policy=fam_frame_policy,
            f_bins=f_bins,
            alpha_bins=alpha_bins,
            window="hann",
            device=device,
            dtype=torch.complex64,
            pair_chunk_size=pair_chunk_size,
            f_range=f_range,
            alpha_range=alpha_range,
            exclude_zero_alpha=exclude_zero_alpha,
            nyquist_guard_bins=nyquist_guard_bins,
        )
        merged_fam_grid = segment_fam_grid if merged_fam_grid is None else merged_fam_grid + segment_fam_grid
        segment_count += 1

    if segment_count == 0 or merged_fam_grid is None or f_axis is None or alpha_axis is None:
        raise ValueError("input signal is empty")

    if segment_count > 1:
        merged_fam_grid = merged_fam_grid / segment_count
    # 压缩前记录有实际落点的像素，区分“空 bin”与“落到动态范围下限的有效 bin”。
    populated_mask = merged_fam_grid > 0.0

    # 相对峰值 dB 压缩：[-dynamic_range_db, 0] dB -> [0, 1]，空 bin 保持为 0。
    # 保持峰值不参与求导，避免标量回读同步；全零输入使用安全分母。
    max_value = merged_fam_grid.detach().amax()
    safe_max = torch.where(max_value > 0, max_value, torch.ones_like(max_value))
    floor_ratio = 10.0 ** (-dynamic_range_db / 10.0)
    relative_mag = torch.clamp(merged_fam_grid / safe_max, min=floor_ratio)
    db_norm = torch.clamp((10.0 * torch.log10(relative_mag) + dynamic_range_db) / dynamic_range_db, 0.0, 1.0)
    merged_fam_grid = torch.where(populated_mask, db_norm, torch.zeros_like(merged_fam_grid))

    f_axis_f32 = f_axis.astype(np.float32)
    alpha_axis_f32 = alpha_axis.astype(np.float32)
    scf = merged_fam_grid.unsqueeze(0).to(dtype=torch.float32)
    # 仅在主定义域菱形内有落点的像素上做 z-score，避免域外零值和空 bin 拉偏统计量。
    # 每行只算一次双精度边界，广播比较直接生成布尔掩码，避免整张 float64 网格。
    f_limit = _PRINCIPAL_DOMAIN_BOUNDARY - 0.5 * np.abs(alpha_axis_f32.astype(np.float64))
    principal_np = np.abs(f_axis_f32)[None, :] < f_limit[:, None]
    valid_mask = torch.as_tensor(principal_np, dtype=torch.bool, device=scf.device) & populated_mask
    return normalize_zscore(scf, valid_mask=valid_mask), f_axis_f32, alpha_axis_f32
