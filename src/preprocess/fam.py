from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import functools
import math
from typing import Final, Optional

import numpy as np
import torch

from src.utils.device import resolve_device
from src.utils.logger import logger

_COMPLEX_TO_REAL_DTYPE = {torch.complex64: torch.float32, torch.complex128: torch.float64}


def _create_window(name: str, length: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = name.lower()
    if key in ("hamming", "hamm"):
        return torch.hamming_window(length, periodic=False, device=device, dtype=dtype)
    if key in ("hann", "hanning"):
        return torch.hann_window(length, periodic=False, device=device, dtype=dtype)
    if key in ("rect", "boxcar", "rectangle"):
        return torch.ones(length, device=device, dtype=dtype)
    raise ValueError(f"unsupported window: {key}")


# 声明模块的公开接口，IDE 和静态检查工具依此识别公开 API。
__all__ = [
    "DEFAULT_NYQUIST_GUARD_BINS",
    "FAM_F_RANGE",
    "FAM_ALPHA_RANGE",
    "compute_fam_grid",
    "resolve_fam_frame_count",
]

# FAM/SCF 网格默认的归一化频率 f 与循环频率 alpha 范围。
FAM_F_RANGE: Final[tuple[float, float]] = (-0.5, 0.5)
FAM_ALPHA_RANGE: Final[tuple[float, float]] = (-1.0, 1.0)
# 默认在 Nyquist（k=0）两侧各多排除 1 个相邻 FFT 通道（即排除 k ∈ {0, 1, nfft-1}），
# 以屏蔽 Hann/Hamming 窗主瓣的 ±1 bin 对称泄漏。
DEFAULT_NYQUIST_GUARD_BINS: Final[int] = 1

_PRINCIPAL_DOMAIN_BOUNDARY: Final[float] = 0.5
# 记录已告警过的超限参数组合，避免批量分段计算时重复刷屏。
_WARNED_SPARSE_ALPHA_CONFIGS: set[tuple[int, tuple[float, float], int, int]] = set()


def _warn_if_alpha_bins_exceeds_resolution(
    *,
    alpha_bins: int,
    alpha_range: tuple[float, float],
    frame_count: int,
    hop: int,
) -> None:
    """当 alpha_bins 超出 FAM 循环频率分辨率上限时按配置去重告警。"""
    max_dense_alpha_bins = int((alpha_range[1] - alpha_range[0]) * frame_count * hop)
    if alpha_bins <= max_dense_alpha_bins:
        return
    normalized_range = (float(alpha_range[0]), float(alpha_range[1]))
    config_key = (alpha_bins, normalized_range, frame_count, hop)
    if config_key in _WARNED_SPARSE_ALPHA_CONFIGS:
        return
    _WARNED_SPARSE_ALPHA_CONFIGS.add(config_key)
    logger.warning(
        "alpha_bins=%d exceeds FAM cyclic-frequency resolution limit %d "
        "(int((alpha_max - alpha_min) * frame_count * hop), alpha_range=%s, "
        "frame_count=%d, hop=%d); empty alpha rows may appear as comb stripes.",
        alpha_bins,
        max_dense_alpha_bins,
        normalized_range,
        frame_count,
        hop,
    )


def _validate_fam_grid_args(
    x: torch.Tensor,
    *,
    nfft: int,
    hop: int,
    f_bins: int,
    alpha_bins: int,
    num_frames: Optional[int],
    pair_chunk_size: int,
    f_range: tuple[float, float],
    alpha_range: tuple[float, float],
    nyquist_guard_bins: int,
) -> None:
    """统一校验 FAM 网格计算的输入张量、正整数参数和坐标范围。"""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional complex IQ sequence")
    for name, val in (
        ("nfft", nfft), ("hop", hop), ("f_bins", f_bins),
        ("alpha_bins", alpha_bins), ("pair_chunk_size", pair_chunk_size),
    ):
        if val <= 0:
            raise ValueError(f"{name} must be positive")
    if num_frames is not None and num_frames <= 0:
        raise ValueError("n_blocks must be positive")
    if f_range[0] >= f_range[1]:
        raise ValueError("f_range must be strictly increasing")
    if alpha_range[0] >= alpha_range[1]:
        raise ValueError("alpha_range must be strictly increasing")
    if nyquist_guard_bins < 0:
        raise ValueError("nyquist_guard_bins must be non-negative")


def _largest_smooth_multiple(limit: int, align: int) -> int:
    """找出不超过 limit 的最大 2/3/5 平滑对齐帧数，找不到时返回 0。"""
    remainder = align
    for factor in (2, 3, 5):
        while remainder % factor == 0:
            remainder //= factor
    if remainder != 1:
        return 0

    # 从对齐因子出发枚举 3、5 的幂，每组只需尝试不超限的最大 2 的幂。
    best = 0
    base = align
    while base <= limit:
        candidate = base
        while candidate <= limit:
            exponent = int(limit // candidate).bit_length() - 1
            best = max(best, candidate << exponent)
            candidate *= 5
        base *= 3
    return best


@functools.lru_cache(maxsize=16)
def _smooth_frame_count(aligned: int, align: int) -> int:
    smooth = _largest_smooth_multiple(aligned, align)
    if smooth and (aligned - smooth) * 100 <= aligned * 2:
        return smooth
    logger.info(
        "FAM smooth fallback to %d aligned frames: %s",
        aligned, "additional trim exceeds 2%" if smooth else "no aligned 2/3/5-smooth length",
    )
    return aligned


def resolve_fam_frame_count(
    sample_count: int,
    nfft: int,
    hop: int,
    *,
    frame_policy: str = "aligned",
    n_blocks: int | None = None,
) -> int:
    """确定单段 FAM 帧数。显式 n_blocks 优先，smooth 最多额外舍弃 2% 的帧。"""
    if frame_policy not in ("aligned", "smooth"):
        raise ValueError("frame_policy must be aligned or smooth")
    if sample_count < 0 or nfft <= 0 or hop <= 0:
        raise ValueError("sample_count must be non-negative and nfft and hop must be positive")
    if n_blocks is not None:
        if n_blocks <= 0:
            raise ValueError("n_blocks must be positive")
        return n_blocks
    if sample_count <= nfft:
        return 1

    # 保留原策略：仅在 hop 整除 nfft 且至少有一个周期时向下对齐。
    aligned = full = (sample_count - nfft) // hop + 1
    if nfft % hop == 0:
        period = nfft // hop
        aligned = full // period * period or full
    if frame_policy == "aligned":
        return aligned

    # P * hop 须为 nfft 的整数倍，使 beta = ±1/nfft 落在第二级 DFT 频点上。
    return _smooth_frame_count(aligned, nfft // math.gcd(nfft, hop))


def _frame_iq_signal(
    x: torch.Tensor,
    nfft: int,
    hop: int,
    *,
    num_frames: int,
) -> torch.Tensor:
    """按 hop 对一维 IQ 信号分帧，返回 (P, nfft) 张量；不足部分补零。"""
    total_needed = (num_frames - 1) * hop + nfft
    if x.numel() < total_needed:
        pad = torch.zeros(total_needed - x.numel(), dtype=x.dtype, device=x.device)
        x = torch.cat((x, pad))

    # 重叠帧共享原始 IQ 存储，后续加窗不能原地修改。
    return x.unfold(0, nfft, hop)[:num_frames]


@functools.lru_cache(maxsize=1)
@torch.inference_mode(False)
@torch.no_grad()
def _channelization_tables(
    nfft: int,
    hop: int,
    window: str,
    phase_rows: int,
    device: torch.device,
    real_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """只保留最近一组通道化常量，供推理和普通模式复用。"""
    w = _create_window(window, nfft, device=device, dtype=real_dtype)
    window_energy = torch.sum(torch.abs(w) ** 2)

    # 补偿分帧引入的相位偏移，统一各帧的时间原点。
    # freqs = (arange(nfft) - nfft // 2) / nfft，先在 int64 下对 (frame * hop * freq_bin) mod nfft
    # 精确折返，再映射到 (-2π, 0]，避免长序列下 float32 大相位自变量发生三角函数舍入失真，并兼容 MPS。
    frame_mod = torch.remainder(
        torch.arange(phase_rows, device=device, dtype=torch.int64) * (hop % nfft),
        nfft,
    )
    freq_bins = torch.remainder(
        torch.arange(nfft, device=device, dtype=torch.int64) - (nfft // 2),
        nfft,
    )
    phase_bins = torch.remainder(frame_mod[:, None] * freq_bins[None, :], nfft)
    phase_angle = (-2.0 * torch.pi / nfft) * phase_bins.to(dtype=real_dtype)
    phase = torch.complex(torch.cos(phase_angle), torch.sin(phase_angle))
    return w, window_energy, phase


def _channelize_iq_signal(
    x: torch.Tensor,
    *,
    nfft: int,
    hop: int,
    window: str,
    num_frames: int,
    real_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 IQ 分块加窗、FFT 并校正时移相位，返回通道化频谱和窗能量。"""
    blocks = _frame_iq_signal(x, nfft, hop, num_frames=num_frames)
    frame_count = blocks.shape[0]
    # 帧起点按 nfft 取模后周期重复；短输入只需周期的前几行。
    period = min(frame_count, nfft // math.gcd(nfft, hop))
    w, window_energy, phase = _channelization_tables(
        nfft, hop, window, period, x.device, real_dtype,
    )
    spectrum = torch.fft.fft(blocks * w[None, :], dim=1)
    spectrum = torch.fft.fftshift(spectrum, dim=1)

    # 只原地修改独立的频谱张量，完整周期广播校正，尾帧单独校正。
    tail = frame_count % period
    end = frame_count - tail
    spectrum[:end].view(-1, period, nfft).mul_(phase)
    if tail:
        spectrum[end:].mul_(phase[:tail])
    return spectrum, window_energy


@dataclass(frozen=True)
class _BetaBinSlice:
    """单条对角线在某个 alpha 网格行上对应的 z_mag 连续列切片。"""

    a_idx: int
    col_start: int
    col_end: int
    min_abs_alpha: float
    max_abs_alpha: float
    abs_alpha_cols: np.ndarray


@dataclass(frozen=True)
class _DiagonalPlan:
    """单条需要执行 FFT 的对角线及其预归约切片计划。"""

    k_idx: np.ndarray
    l_idx: np.ndarray
    f_idx: np.ndarray
    abs_f: np.ndarray
    slices: list[_BetaBinSlice]


def _build_beta_bin_slices(
    *,
    d_eff: int,
    conjugate: bool,
    nfft: int,
    frame_count: int,
    beta_valid: torch.Tensor,
    m_valid: np.ndarray,
    alpha_range: tuple[float, float],
    alpha_bins: int,
    exclude_zero_alpha: bool,
    zero_alpha_tol: float,
    real_dtype: torch.dtype,
) -> list[_BetaBinSlice]:
    """为单条对角偏移 d_eff 构造按 a_idx 分组的 z_raw 连续列切片。"""
    alpha_min, alpha_max = alpha_range
    # 等宽半开区间 [alpha_min, alpha_max) 映射，使用 PyTorch 1D 浮点 floor 确定 bin 索引。
    alpha = torch.tensor(d_eff / nfft, dtype=real_dtype) + beta_valid
    abs_alpha = torch.abs(alpha)
    a_idx = torch.floor(
        (alpha - alpha_min) / (alpha_max - alpha_min) * alpha_bins
    ).to(torch.long)

    keep = (
        (alpha >= alpha_min)
        & (alpha < alpha_max)
        & (a_idx >= 0)
        & (a_idx < alpha_bins)
    )
    if exclude_zero_alpha:
        keep = keep & (abs_alpha > zero_alpha_tol)
    if not torch.any(keep):
        return []

    keep_np = keep.numpy()
    kept_a_idx = a_idx[keep].numpy()
    kept_m = m_valid[keep_np]
    kept_abs_alpha = abs_alpha[keep].numpy()
    # 正侧通道对 (k, l) 直接读取 z_mag[:, m]；共轭侧 (l, k) 读取 z_mag[:, (-m) % P]（|conj(z)| == |z|）。
    src_col = (frame_count - kept_m) % frame_count if conjugate else kept_m

    # 按 (a_idx, src_col) 排序后自动将同一 a_idx 内连续的源列合并为极大连续切片 [col_start, col_end)。
    order = np.lexsort((src_col, kept_a_idx))
    sorted_a = kept_a_idx[order]
    sorted_col = src_col[order]
    sorted_abs_alpha = kept_abs_alpha[order]

    split_mask = (sorted_a[1:] != sorted_a[:-1]) | (
        sorted_col[1:] != sorted_col[:-1] + 1
    )
    split_points = np.flatnonzero(split_mask) + 1
    starts = np.concatenate((np.array([0], dtype=np.int64), split_points))
    ends = np.concatenate((split_points, np.array([sorted_a.size], dtype=np.int64)))

    slices: list[_BetaBinSlice] = []
    for s_idx, e_idx in zip(starts.tolist(), ends.tolist()):
        abs_a_run = sorted_abs_alpha[s_idx:e_idx]
        slices.append(
            _BetaBinSlice(
                a_idx=int(sorted_a[s_idx]),
                col_start=int(sorted_col[s_idx]),
                col_end=int(sorted_col[e_idx - 1]) + 1,
                min_abs_alpha=float(abs_a_run.min()),
                max_abs_alpha=float(abs_a_run.max()),
                abs_alpha_cols=abs_a_run,
            )
        )
    return slices


def _build_diagonal_plans(
    *,
    nfft: int,
    hop: int,
    frame_count: int,
    freqs_cpu: torch.Tensor,
    f_range: tuple[float, float],
    alpha_range: tuple[float, float],
    f_bins: int,
    alpha_bins: int,
    exclude_zero_alpha: bool,
    real_dtype: torch.dtype,
    nyquist_guard_bins: int = DEFAULT_NYQUIST_GUARD_BINS,
) -> list[_DiagonalPlan]:
    """在 CPU 上规划需计算 FFT 的对角线、有效通道对及 beta 连续归约切片。"""
    # 排除 Nyquist（偶数 nfft 的 k=0）及其循环两侧各 nyquist_guard_bins 个相邻通道：
    # 默认 nyquist_guard_bins=1 排除 k ∈ {0, 1, nfft-1}，屏蔽 Hann/Hamming 窗 ±1 bin 主瓣泄漏。
    min_channel = nyquist_guard_bins + (1 if nfft % 2 == 0 else 0)
    max_channel = nfft - 1 - nyquist_guard_bins
    if min_channel > max_channel:
        return []

    # 使用未 fftshift 的频点索引直接截取 FAM 有效中心带 [-1/nfft, 1/nfft)，舍弃外侧抗混叠保护带。
    beta_raw = torch.fft.fftfreq(frame_count, d=hop, dtype=real_dtype)
    beta_limit = 1.0 / nfft
    valid_beta_mask = (beta_raw >= -beta_limit) & (beta_raw < beta_limit)
    m_valid_t = torch.nonzero(valid_beta_mask, as_tuple=False).reshape(-1)
    if m_valid_t.numel() == 0:
        return []
    beta_valid = beta_raw[m_valid_t]
    m_valid = m_valid_t.numpy()

    # 按目标等宽半开区间 [alpha_min, alpha_max) 构造对角偏移 d = k - l（保留 ±1 通道余量覆盖 beta 偏移）；
    # 当 +d 与 -d 均需要时，利用复数循环谱共轭对称性 Z_{l,k}[m] = conj(Z_{k,l}[(-m) % P])，
    # 仅对 d > 0 计算一次通道乘积与第二级 FFT，同时为 +d 与 -d 规划切片。
    d_min = max(-(nfft - 1), math.floor(alpha_range[0] * nfft) - 1)
    d_max = min(nfft - 1, math.ceil(alpha_range[1] * nfft) + 1)
    d_pair_max = min(d_max, -d_min)
    if d_pair_max >= 1:
        paired_diagonals = list(range(1, d_pair_max + 1))
        single_diagonals = [
            d for d in range(d_min, d_max + 1) if not (1 <= abs(d) <= d_pair_max)
        ]
    else:
        paired_diagonals = []
        single_diagonals = list(range(d_min, d_max + 1))

    # 零循环频率容差取 beta 步长与通道步长较小者的一半，兼顾短输入，
    # 同时覆盖 (k == l, beta == 0) 及相邻通道在 beta == -1/nfft 处落到 alpha == 0 的平稳 PSD 点。
    zero_alpha_tol = 0.5 * min(1.0 / (frame_count * hop), 1.0 / nfft)

    f_min, f_max = f_range

    plans: list[_DiagonalPlan] = []
    for diagonals, emit_conjugate in (
        (single_diagonals, False),
        (paired_diagonals, True),
    ):
        for d in diagonals:
            # 要求 k = l + d 与 l 同时落在有效通道区间 [min_channel, max_channel] 内。
            l_start = max(min_channel, min_channel - d)
            l_end = min(max_channel, max_channel - d) + 1
            if l_start >= l_end:
                continue

            slices = _build_beta_bin_slices(
                d_eff=d,
                conjugate=False,
                nfft=nfft,
                frame_count=frame_count,
                beta_valid=beta_valid,
                m_valid=m_valid,
                alpha_range=alpha_range,
                alpha_bins=alpha_bins,
                exclude_zero_alpha=exclude_zero_alpha,
                zero_alpha_tol=zero_alpha_tol,
                real_dtype=real_dtype,
            )
            if emit_conjugate:
                slices.extend(
                    _build_beta_bin_slices(
                        d_eff=-d,
                        conjugate=True,
                        nfft=nfft,
                        frame_count=frame_count,
                        beta_valid=beta_valid,
                        m_valid=m_valid,
                        alpha_range=alpha_range,
                        alpha_bins=alpha_bins,
                        exclude_zero_alpha=exclude_zero_alpha,
                        zero_alpha_tol=zero_alpha_tol,
                        real_dtype=real_dtype,
                    )
                )
            if not slices:
                continue

            l_diag = torch.arange(l_start, l_end, dtype=torch.long)
            k_diag = l_diag + d
            fk = freqs_cpu[k_diag]
            fl = freqs_cpu[l_diag]
            f_mid = 0.5 * (fk + fl)
            abs_f = torch.abs(f_mid)
            f_idx = torch.floor(
                (f_mid - f_min) / (f_max - f_min) * f_bins
            ).to(torch.long)

            # 过滤 f_range/网格越界点，并提前剪除必然落在主定义域菱形外的通道对。
            min_abs_alpha = min(s.min_abs_alpha for s in slices)
            valid = (
                (f_mid >= f_min)
                & (f_mid < f_max)
                & (f_idx >= 0)
                & (f_idx < f_bins)
                & ((abs_f + 0.5 * min_abs_alpha) < _PRINCIPAL_DOMAIN_BOUNDARY)
            )
            if not torch.any(valid):
                continue

            plans.append(
                _DiagonalPlan(
                    k_idx=k_diag[valid].numpy(),
                    l_idx=l_diag[valid].numpy(),
                    f_idx=f_idx[valid].numpy(),
                    abs_f=abs_f[valid].numpy(),
                    slices=slices,
                )
            )
    return plans


def _iter_packed_diagonal_batches(
    plans: list[_DiagonalPlan],
    pair_chunk_size: int,
) -> Iterator[
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[tuple[int, int, np.ndarray, list[_BetaBinSlice]]],
    ]
]:
    """将多条对角线按 pair_chunk_size 打包成 FFT 批次；超长对角线自动切分为子段。"""
    k_parts: list[np.ndarray] = []
    l_parts: list[np.ndarray] = []
    f_idx_parts: list[np.ndarray] = []
    segments: list[tuple[int, int, np.ndarray, list[_BetaBinSlice]]] = []
    current_rows = 0

    for plan in plans:
        total_pairs = int(plan.k_idx.size)
        offset = 0
        while offset < total_pairs:
            remaining_cap = pair_chunk_size - current_rows
            if remaining_cap <= 0:
                yield (
                    np.concatenate(k_parts),
                    np.concatenate(l_parts),
                    np.concatenate(f_idx_parts),
                    segments,
                )
                k_parts = []
                l_parts = []
                f_idx_parts = []
                segments = []
                current_rows = 0
                remaining_cap = pair_chunk_size

            take = min(remaining_cap, total_pairs - offset)
            end = offset + take
            row_start = current_rows
            row_end = current_rows + take
            k_parts.append(plan.k_idx[offset:end])
            l_parts.append(plan.l_idx[offset:end])
            f_idx_parts.append(plan.f_idx[offset:end])
            segments.append((row_start, row_end, plan.abs_f[offset:end], plan.slices))
            current_rows = row_end
            offset = end

    if current_rows > 0:
        yield (
            np.concatenate(k_parts),
            np.concatenate(l_parts),
            np.concatenate(f_idx_parts),
            segments,
        )


@dataclass(frozen=True)
class _Reduction:
    rows: slice | torch.Tensor
    cols: slice
    invalid: torch.Tensor | None = None


@dataclass(frozen=True)
class _ExecutionBatch:
    k: torch.Tensor
    l: torch.Tensor
    flat_idx: torch.Tensor
    reductions: list[_Reduction]
    # 每段按目标行、k 通道、l 通道排列，超过两段仍使用索引收集。
    channel_slices: tuple[tuple[slice, slice, slice], ...]


def _channel_slices(k: np.ndarray, l: np.ndarray) -> tuple[tuple[slice, slice, slice], ...]:
    breaks = np.flatnonzero((np.diff(k) != 1) | (np.diff(l) != 1)) + 1
    if len(breaks) > 1:
        return ()
    edges = [0, *breaks.tolist(), len(k)]
    return tuple(
        (slice(i, j), slice(int(k[i]), int(k[j - 1]) + 1), slice(int(l[i]), int(l[j - 1]) + 1))
        for i, j in zip(edges, edges[1:])
    )


@functools.lru_cache(maxsize=1)
@torch.inference_mode(False)
@torch.no_grad()
def _execution_plan(
    *,
    nfft: int,
    hop: int,
    frame_count: int,
    f_range: tuple[float, float],
    alpha_range: tuple[float, float],
    f_bins: int,
    alpha_bins: int,
    exclude_zero_alpha: bool,
    nyquist_guard_bins: int,
    pair_chunk_size: int,
    device: torch.device,
    real_dtype: torch.dtype,
) -> list[_ExecutionBatch]:
    """仅缓存最近一套配置。索引用普通张量，允许推理预计算与常规调用交替复用。"""
    # 保持原设备上的频点舍入方式。
    freqs = torch.fft.fftfreq(nfft, device=device, dtype=real_dtype)
    plans = _build_diagonal_plans(
        nfft=nfft,
        hop=hop,
        frame_count=frame_count,
        freqs_cpu=torch.fft.fftshift(freqs).cpu(),
        f_range=f_range,
        alpha_range=alpha_range,
        f_bins=f_bins,
        alpha_bins=alpha_bins,
        exclude_zero_alpha=exclude_zero_alpha,
        real_dtype=real_dtype,
        nyquist_guard_bins=nyquist_guard_bins,
    )

    np_real_dtype = np.dtype(np.float64 if real_dtype == torch.float64 else np.float32)
    half = np_real_dtype.type(0.5)
    boundary = np_real_dtype.type(_PRINCIPAL_DOMAIN_BOUNDARY)
    batches = []
    for k_np, l_np, f_idx_np, segments in _iter_packed_diagonal_batches(plans, pair_chunk_size):
        # 按归约顺序拼接目标索引，保证与执行时的 batch_max 逐行对应。
        flat_parts = []
        reductions = []
        for row_start, row_end, abs_f_sub, slices in segments:
            f_idx_sub = f_idx_np[row_start:row_end]
            for s in slices:
                cols = slice(s.col_start, s.col_end)
                max_a = np_real_dtype.type(s.max_abs_alpha)
                min_a = np_real_dtype.type(s.min_abs_alpha)
                interior = (abs_f_sub + half * max_a) < boundary
                interior_pos = np.flatnonzero(interior)
                if interior_pos.size:
                    # f_mid 单调递增使 |f_mid| 呈 V 字形，故严格内部行必为单段连续行区间。
                    i0 = int(interior_pos[0])
                    i1 = int(interior_pos[-1]) + 1
                    flat_parts.append(s.a_idx * f_bins + f_idx_sub[i0:i1])
                    reductions.append(_Reduction(slice(row_start + i0, row_start + i1), cols))

                boundary_pos = np.flatnonzero(
                    (~interior) & ((abs_f_sub + half * min_a) < boundary)
                )
                if boundary_pos.size:
                    # 仅对主定义域菱形边界行保留逐 beta 掩码。
                    rows = torch.as_tensor(boundary_pos + row_start, device=device)
                    abs_f_b = torch.as_tensor(abs_f_sub[boundary_pos], device=device)
                    abs_a_b = torch.as_tensor(s.abs_alpha_cols, device=device)
                    valid = (abs_f_b[:, None] + 0.5 * abs_a_b[None, :]) < _PRINCIPAL_DOMAIN_BOUNDARY
                    flat_parts.append(s.a_idx * f_bins + f_idx_sub[boundary_pos])
                    reductions.append(_Reduction(rows, cols, ~valid))

        if reductions:
            batches.append(_ExecutionBatch(
                k=torch.as_tensor(k_np, device=device),
                l=torch.as_tensor(l_np, device=device),
                flat_idx=torch.as_tensor(np.concatenate(flat_parts), device=device),
                reductions=reductions,
                channel_slices=_channel_slices(k_np, l_np),
            ))
    return batches


def compute_fam_grid(
    x: torch.Tensor,
    *,
    nfft: int,
    hop: int,
    f_bins: int,
    alpha_bins: int,
    n_blocks: Optional[int] = None,
    frame_policy: str = "aligned",
    window: str = "hamming",
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.complex64,
    pair_chunk_size: int = 8192,
    f_range: tuple[float, float] = FAM_F_RANGE,
    alpha_range: tuple[float, float] = FAM_ALPHA_RANGE,
    exclude_zero_alpha: bool = True,
    nyquist_guard_bins: int = DEFAULT_NYQUIST_GUARD_BINS,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """使用 FAM 估计 |SCF| 并按 bin 内最大幅值 max(|z|) 聚合到二维 (alpha, f) 网格。"""

    _validate_fam_grid_args(
        x,
        nfft=nfft,
        hop=hop,
        f_bins=f_bins,
        alpha_bins=alpha_bins,
        num_frames=n_blocks,
        pair_chunk_size=pair_chunk_size,
        f_range=f_range,
        alpha_range=alpha_range,
        nyquist_guard_bins=nyquist_guard_bins,
    )

    frame_count = resolve_fam_frame_count(x.numel(), nfft, hop, frame_policy=frame_policy, n_blocks=n_blocks)
    resolved_device = resolve_device(device)
    if dtype not in _COMPLEX_TO_REAL_DTYPE:
        raise ValueError("dtype must be torch.complex64 or torch.complex128")
    real_dtype = _COMPLEX_TO_REAL_DTYPE[dtype]
    grid_size = alpha_bins * f_bins

    # 初始化展平的 SCF 幅值网格，空 bin 保持为零。
    scf_magnitude_grid = torch.zeros(grid_size, device=resolved_device, dtype=real_dtype)

    x_tensor = x.to(device=resolved_device, dtype=dtype)
    x_tilde, window_energy = _channelize_iq_signal(
        x_tensor,
        nfft=nfft,
        hop=hop,
        window=window,
        num_frames=frame_count,
        real_dtype=real_dtype,
    )
    _warn_if_alpha_bins_exceeds_resolution(
        alpha_bins=alpha_bins,
        alpha_range=alpha_range,
        frame_count=frame_count,
        hop=hop,
    )
    batches = _execution_plan(
        nfft=nfft,
        hop=hop,
        frame_count=frame_count,
        f_range=tuple(f_range),
        alpha_range=tuple(alpha_range),
        f_bins=f_bins,
        alpha_bins=alpha_bins,
        exclude_zero_alpha=exclude_zero_alpha,
        nyquist_guard_bins=nyquist_guard_bins,
        pair_chunk_size=pair_chunk_size,
        device=x_tilde.device,
        real_dtype=real_dtype,
    )

    scale = frame_count * window_energy
    # 通道优先布局使每批通道乘积的帧维连续，第二级 FFT 可直接沿末维计算。
    x_tilde_t = x_tilde.T.contiguous()
    del x_tilde
    for batch in batches:
        # Step4：共轭侧由同一 FFT 幅值的反向频点给出。
        slices = batch.channel_slices if not torch.is_grad_enabled() else ()
        if len(slices) == 1:
            _, k, l = slices[0]
            product = x_tilde_t[k] * x_tilde_t[l].conj()
        elif len(slices) == 2 and dtype == torch.complex64:
            # 跨对角线时按原顺序填满同一块缓冲区，后续 FFT 和归约仍整批执行。
            product = x_tilde_t.new_empty((batch.k.numel(), frame_count))
            for dest, k, l in slices:
                torch.mul(x_tilde_t[k], x_tilde_t[l].conj(), out=product[dest])
        else:
            product = x_tilde_t.index_select(0, batch.k) * x_tilde_t.index_select(0, batch.l).conj()
        spectrum = torch.fft.fft(product, dim=1)
        del product
        z_mag = spectrum.abs()
        del spectrum

        # Step5：按预计算区域归约，再对整批执行一次 scatter_reduce_。
        batch_max = []
        for region in batch.reductions:
            values = z_mag[region.rows, region.cols]
            if region.invalid is not None:
                values = values.masked_fill(region.invalid, 0.0)
            batch_max.append(values.amax(dim=1))
        del values, z_mag
        scf_magnitude_grid.scatter_reduce_(
            0,
            batch.flat_idx,
            torch.cat(batch_max) / scale,
            reduce="amax",
            include_self=True,
        )

    # 恢复为 (alpha, f) 二维网格。
    scf_magnitude_grid = scf_magnitude_grid.reshape(alpha_bins, f_bins)

    # f_axis 与 alpha_axis 表示等宽半开区间划分下各 bin 的中心坐标。
    f_axis = f_range[0] + (np.arange(f_bins, dtype=np.float64) + 0.5) * (
        (f_range[1] - f_range[0]) / f_bins
    )
    alpha_axis = alpha_range[0] + (np.arange(alpha_bins, dtype=np.float64) + 0.5) * (
        (alpha_range[1] - alpha_range[0]) / alpha_bins
    )
    return scf_magnitude_grid, f_axis, alpha_axis
