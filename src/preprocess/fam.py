from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import math
from typing import Final, Literal, Optional

import numpy as np
import torch

from src.preprocess.window import create_window
from src.utils.device import resolve_device
from src.utils.dtype import get_real_dtype


# 声明模块的公开接口，IDE 和静态检查工具依此识别公开 API。
__all__ = ["FAM_F_RANGE", "FAM_ALPHA_RANGE", "compute_fam_grid"]

# FAM/SCF 网格默认的归一化频率 f 与循环频率 alpha 范围。
FAM_F_RANGE: Final[tuple[float, float]] = (-0.5, 0.5)
FAM_ALPHA_RANGE: Final[tuple[float, float]] = (-1.0, 1.0)

_PRINCIPAL_DOMAIN_BOUNDARY: Final[float] = 0.5
_FAM_NYQUIST_BIN: Final[float] = -0.5
_VALID_AGGREGATIONS: Final[tuple[str, str]] = ("max", "coherent_mean")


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
    aggregation: str,
) -> None:
    """统一校验 FAM 网格计算的输入张量、正整数参数和坐标范围。"""
    if not isinstance(x, torch.Tensor):
        raise TypeError("x must be a torch.Tensor")
    if x.ndim != 1:
        raise ValueError("x must be a one-dimensional complex IQ sequence")
    if nfft <= 0:
        raise ValueError("nfft must be positive")
    if hop <= 0:
        raise ValueError("hop must be positive")
    if f_bins <= 0:
        raise ValueError("f_bins must be positive")
    if alpha_bins <= 0:
        raise ValueError("alpha_bins must be positive")
    if num_frames is not None and num_frames <= 0:
        raise ValueError("n_blocks must be positive")
    if pair_chunk_size <= 0:
        raise ValueError("pair_chunk_size must be positive")
    if f_range[0] >= f_range[1]:
        raise ValueError("f_range must be strictly increasing")
    if alpha_range[0] >= alpha_range[1]:
        raise ValueError("alpha_range must be strictly increasing")
    if aggregation not in _VALID_AGGREGATIONS:
        raise ValueError(
            f"aggregation must be one of {_VALID_AGGREGATIONS}, got {aggregation!r}"
        )


def _frame_iq_signal(
    x: torch.Tensor,
    nfft: int,
    hop: int,
    *,
    num_frames: Optional[int],
) -> torch.Tensor:
    """按 hop 对一维 IQ 信号分帧，末帧不足时补零。

    输入：
        x: 形状为 (L,) 的一维 IQ 张量。
        nfft: 每帧的采样点数。
        hop: 相邻帧起点之间的采样点间隔。
        num_frames: 输出帧数；为 None 时自动计算以覆盖输入，且至少生成一帧。
    输出：
        形状为 (P, nfft) 的张量， P 为显式指定或自动计算的帧数；
        dtype 和 device 与 x 一致，末尾不足部分用零填充。
    """
    if num_frames is None:
        if x.numel() <= nfft:
            num_frames = 1
        else:
            full_frames = (x.numel() - nfft) // hop + 1
            # 当 nfft 可被 hop 整除且完整帧数足够时，向下对齐到 nfft // hop 的整数倍：
            # 既避免末帧补零，又使 beta = ±1/nfft 精确落在第二级 DFT 频点上，
            # 防止相邻通道的 alpha = 0 平稳分量向非零 alpha 泄漏旁瓣。
            if nfft % hop == 0:
                align = nfft // hop
                aligned_frames = (full_frames // align) * align
                num_frames = aligned_frames if aligned_frames > 0 else full_frames
            else:
                num_frames = full_frames

    total_needed = (num_frames - 1) * hop + nfft
    if x.numel() < total_needed:
        pad = torch.zeros(total_needed - x.numel(), dtype=x.dtype, device=x.device)
        x = torch.cat((x, pad))

    starts = torch.arange(num_frames, device=x.device) * hop
    sample_index = starts[:, None] + torch.arange(nfft, device=x.device)[None, :]
    return x[sample_index]


def _channelize_iq_signal(
    x: torch.Tensor,
    *,
    nfft: int,
    hop: int,
    window: str,
    num_frames: Optional[int],
    real_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ 对 IQ 分块加窗、FFT 并校正时移相位，返回通道化频谱、频率坐标和窗能量。 """
    # Step1：对一维 IQ 信号分帧，得到数据矩阵
    blocks = _frame_iq_signal(x, nfft, hop, num_frames=num_frames)
    frame_count = blocks.shape[0]

    # Step2：对数据矩阵加窗
    w = create_window(window, nfft, device=x.device, dtype=real_dtype, periodic=False)
    window_energy = torch.sum(torch.abs(w) ** 2)
    blocks_w = blocks * w[None, :]

    # Step3：对加窗后的矩阵做FFT
    spectrum = torch.fft.fft(blocks_w, dim=1)
    freqs = torch.fft.fftfreq(nfft, d=1.0, device=x.device, dtype=real_dtype)
    spectrum = torch.fft.fftshift(spectrum, dim=1)
    freqs = torch.fft.fftshift(freqs)

    frame_indices = torch.arange(frame_count, device=x.device, dtype=real_dtype)
    # 补偿分帧引入的相位偏移，统一各帧的时间原点。
    phase = torch.exp(
        -1j * 2.0 * torch.pi * frame_indices[:, None] * hop * freqs[None, :]
    )
    x_tilde = spectrum * phase

    return x_tilde, freqs, window_energy


@dataclass(frozen=True)
class _BetaBinSlice:
    """单条对角线在某个 alpha 网格行上对应的 z_raw 连续列切片。"""

    a_idx: int
    col_start: int
    col_end: int
    conjugate: bool
    min_abs_alpha: float
    max_abs_alpha: float
    abs_alpha_cols: np.ndarray


@dataclass(frozen=True)
class _DiagonalPlan:
    """单条需要执行 FFT 的对角线及其预归约切片计划。"""

    d: int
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
    # 使用与原实现一致的 PyTorch 1D 浮点算术，保证 bin 边界 floor 行为完全对齐。
    alpha = torch.tensor(d_eff / nfft, dtype=real_dtype) + beta_valid
    abs_alpha = torch.abs(alpha)
    a_idx = torch.floor(
        (alpha - alpha_min) / (alpha_max - alpha_min) * (alpha_bins - 1)
    ).to(torch.long)

    keep = (a_idx >= 0) & (a_idx < alpha_bins)
    if exclude_zero_alpha:
        keep = keep & (abs_alpha > zero_alpha_tol)
    if not torch.any(keep):
        return []

    keep_np = keep.numpy()
    kept_a_idx = a_idx[keep].numpy()
    kept_m = m_valid[keep_np]
    kept_abs_alpha = abs_alpha[keep].numpy()
    # 正侧通道对 (k, l) 直接读取 z_raw[:, m]；共轭侧 (l, k) 读取 z_raw[:, (-m) % P] 后虚部取反。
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
                conjugate=conjugate,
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
) -> list[_DiagonalPlan]:
    """在 CPU 上规划需计算 FFT 的对角线、有效通道对及 beta 连续归约切片。"""
    # 使用未 fftshift 的频点索引直接截取 FAM 有效中心带 [-1/nfft, 1/nfft)，舍弃外侧抗混叠保护带。
    beta_raw = torch.fft.fftfreq(frame_count, d=hop, dtype=real_dtype)
    beta_limit = 1.0 / nfft
    valid_beta_mask = (beta_raw >= -beta_limit) & (beta_raw < beta_limit)
    m_valid_t = torch.nonzero(valid_beta_mask, as_tuple=False).reshape(-1)
    if m_valid_t.numel() == 0:
        return []
    beta_valid = beta_raw[m_valid_t]
    m_valid = m_valid_t.numpy()

    # 按目标 alpha 范围构造对角偏移 d = k - l：
    # floor 网格的最后一个 bin（a_idx == alpha_bins - 1）覆盖 [alpha_max, alpha_max + da)，
    # 上界需计入 da，避免大步长时漏掉最顶行的相邻对角线贡献；
    # 当 +d 与 -d 均需要时，利用复数循环谱共轭对称性 Z_{l,k}[m] = conj(Z_{k,l}[(-m) % P])，
    # 仅对 d > 0 计算一次通道乘积与第二级 FFT，同时为 +d 与 -d 规划切片。
    alpha_step = (
        (alpha_range[1] - alpha_range[0]) / (alpha_bins - 1) if alpha_bins > 1 else 0.0
    )
    d_min = max(-(nfft - 1), math.floor(alpha_range[0] * nfft) - 1)
    d_max = min(nfft - 1, math.ceil((alpha_range[1] + alpha_step) * nfft) + 1)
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
    nyquist = torch.tensor(_FAM_NYQUIST_BIN, dtype=real_dtype)

    plans: list[_DiagonalPlan] = []
    for diagonals, emit_conjugate in (
        (single_diagonals, False),
        (paired_diagonals, True),
    ):
        for d in diagonals:
            l_start = max(0, -d)
            l_end = min(nfft, nfft - d)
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
                (f_mid - f_min) / (f_max - f_min) * (f_bins - 1)
            ).to(torch.long)

            # 过滤 Nyquist 频点、f_range/网格越界点，并提前剪除必然落在主定义域菱形外的通道对。
            min_abs_alpha = min(s.min_abs_alpha for s in slices)
            valid = (
                (~torch.isclose(fk, nyquist))
                & (~torch.isclose(fl, nyquist))
                & (f_mid >= f_min)
                & (f_mid <= f_max)
                & (f_idx >= 0)
                & (f_idx < f_bins)
                & ((abs_f + 0.5 * min_abs_alpha) < _PRINCIPAL_DOMAIN_BOUNDARY)
            )
            if not torch.any(valid):
                continue

            plans.append(
                _DiagonalPlan(
                    d=d,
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


def compute_fam_grid(
    x: torch.Tensor,
    *,
    nfft: int,
    hop: int,
    f_bins: int,
    alpha_bins: int,
    n_blocks: Optional[int] = None,
    window: str = "hamming",
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.complex64,
    pair_chunk_size: int = 8192,
    f_range: tuple[float, float] = FAM_F_RANGE,
    alpha_range: tuple[float, float] = FAM_ALPHA_RANGE,
    exclude_zero_alpha: bool = True,
    aggregation: Literal["max", "coherent_mean"] = "max",
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """使用 FAM 估计 |SCF| 并聚合到二维 (alpha, f) 网格。

    aggregation 支持两种 bin 内聚合方式：
    - "max"（默认）：取 bin 内最大幅值 max(|z|)，避免窄谱峰在宽 bin 内被平均稀释或相位抵消。
    - "coherent_mean"：取 bin 内复数相干均值幅值 |mean(z)|。
    """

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
        aggregation=aggregation,
    )

    resolved_device = resolve_device(device)
    real_dtype = get_real_dtype(dtype)
    grid_size = alpha_bins * f_bins
    use_max = aggregation == "max"

    # 初始化展平的 SCF 幅值网格，空 bin 保持为零。
    scf_magnitude_grid = torch.zeros(grid_size, device=resolved_device, dtype=real_dtype)
    if use_max:
        bin_real_sum: Optional[torch.Tensor] = None
        bin_imag_sum: Optional[torch.Tensor] = None
        bin_point_count: Optional[torch.Tensor] = None
    else:
        # 累计每个网格 bin 的复数 SCF 实部/虚部总和及落点数量（拆实虚部累加，兼容 CPU/CUDA/MPS）。
        bin_real_sum = torch.zeros(grid_size, device=resolved_device, dtype=real_dtype)
        bin_imag_sum = torch.zeros(grid_size, device=resolved_device, dtype=real_dtype)
        bin_point_count = torch.zeros(grid_size, device=resolved_device, dtype=real_dtype)

    x_tensor = x.to(device=resolved_device, dtype=dtype)
    x_tilde, freqs, window_energy = _channelize_iq_signal(
        x_tensor,
        nfft=nfft,
        hop=hop,
        window=window,
        num_frames=n_blocks,
        real_dtype=real_dtype,
    )
    frame_count = x_tilde.shape[0]
    np_real_dtype = np.dtype(np.float64 if real_dtype == torch.float64 else np.float32)
    freqs_cpu = freqs.detach().cpu()

    plans = _build_diagonal_plans(
        nfft=nfft,
        hop=hop,
        frame_count=frame_count,
        freqs_cpu=freqs_cpu,
        f_range=f_range,
        alpha_range=alpha_range,
        f_bins=f_bins,
        alpha_bins=alpha_bins,
        exclude_zero_alpha=exclude_zero_alpha,
        real_dtype=real_dtype,
    )

    scale = frame_count * window_energy
    half = np_real_dtype.type(0.5)
    boundary = np_real_dtype.type(_PRINCIPAL_DOMAIN_BOUNDARY)

    for k_np, l_np, f_idx_np, segments in _iter_packed_diagonal_batches(
        plans, pair_chunk_size
    ):
        k = torch.as_tensor(k_np, dtype=torch.long, device=resolved_device)
        l = torch.as_tensor(l_np, dtype=torch.long, device=resolved_device)
        f_idx_batch = torch.as_tensor(f_idx_np, dtype=torch.long, device=resolved_device)

        # Step4：对打包后的通道对整批做复数乘积与第二级 FFT，并准备切片归约输入。
        product = x_tilde[:, k] * torch.conj(x_tilde[:, l])
        z_raw = torch.fft.fft(product.T, dim=1)
        # max 模式只需幅值 |z|（对共轭侧 |conj(z)| == |z| 同样成立）；相干均值模式用零拷贝实虚视图。
        z_mag = torch.abs(z_raw) if use_max else None
        z_ri = None if use_max else torch.view_as_real(z_raw)

        batch_flat_idx: list[torch.Tensor] = []
        batch_max: list[torch.Tensor] = []
        batch_real: list[torch.Tensor] = []
        batch_imag: list[torch.Tensor] = []
        batch_count: list[torch.Tensor] = []

        # Step5：按对角线与 beta 连续切片在频点维先归约，消除海量单点原子写冲突。
        for row_start, row_end, abs_f_sub, slices in segments:
            f_idx_sub = f_idx_batch[row_start:row_end]
            for s in slices:
                max_a = np_real_dtype.type(s.max_abs_alpha)
                min_a = np_real_dtype.type(s.min_abs_alpha)
                interior = (abs_f_sub + half * max_a) < boundary

                if np.any(interior):
                    # f_mid 单调递增使 |f_mid| 呈 V 字形，故严格内部行必为单段连续行区间。
                    interior_pos = np.flatnonzero(interior)
                    i0 = int(interior_pos[0])
                    i1 = int(interior_pos[-1]) + 1
                    batch_flat_idx.append(s.a_idx * f_bins + f_idx_sub[i0:i1])
                    if use_max:
                        assert z_mag is not None
                        batch_max.append(
                            z_mag[
                                row_start + i0 : row_start + i1,
                                s.col_start : s.col_end,
                            ].amax(dim=1)
                        )
                    else:
                        assert z_ri is not None
                        sum_ri = z_ri[
                            row_start + i0 : row_start + i1, s.col_start : s.col_end, :
                        ].sum(dim=1)
                        batch_real.append(sum_ri[:, 0])
                        batch_imag.append(
                            -sum_ri[:, 1] if s.conjugate else sum_ri[:, 1]
                        )
                        batch_count.append(
                            torch.full(
                                (i1 - i0,),
                                float(s.col_end - s.col_start),
                                device=resolved_device,
                                dtype=real_dtype,
                            )
                        )

                boundary_pos = np.flatnonzero(
                    (~interior) & ((abs_f_sub + half * min_a) < boundary)
                )
                if boundary_pos.size > 0:
                    # 仅对主定义域菱形边界的极少数行（通常 0~2 行）做逐 beta 精确掩码。
                    b_local = torch.as_tensor(
                        boundary_pos, dtype=torch.long, device=resolved_device
                    )
                    b_rows = b_local + row_start
                    abs_f_b = torch.as_tensor(
                        abs_f_sub[boundary_pos],
                        dtype=real_dtype,
                        device=resolved_device,
                    )
                    abs_a_b = torch.as_tensor(
                        s.abs_alpha_cols, dtype=real_dtype, device=resolved_device
                    )
                    b_mask = (
                        abs_f_b[:, None] + 0.5 * abs_a_b[None, :]
                    ) < _PRINCIPAL_DOMAIN_BOUNDARY
                    batch_flat_idx.append(s.a_idx * f_bins + f_idx_sub[b_local])
                    if use_max:
                        assert z_mag is not None
                        b_slice = z_mag[b_rows, s.col_start : s.col_end]
                        batch_max.append(b_slice.masked_fill(~b_mask, 0.0).amax(dim=1))
                    else:
                        assert z_ri is not None
                        b_weights = b_mask.to(real_dtype)
                        b_slice = z_ri[b_rows, s.col_start : s.col_end, :]
                        sum_ri = (b_slice * b_weights[..., None]).sum(dim=1)
                        batch_real.append(sum_ri[:, 0])
                        batch_imag.append(
                            -sum_ri[:, 1] if s.conjugate else sum_ri[:, 1]
                        )
                        batch_count.append(b_weights.sum(dim=1))

        if not batch_flat_idx:
            continue

        # 整批合并后统一除以 scale 并执行一次 scatter 归约，兼顾防溢出与最少 kernel 启动次数。
        flat_idx = torch.cat(batch_flat_idx)
        if use_max:
            scf_magnitude_grid.scatter_reduce_(
                0,
                flat_idx,
                torch.cat(batch_max) / scale,
                reduce="amax",
                include_self=True,
            )
        else:
            assert bin_real_sum is not None
            assert bin_imag_sum is not None
            assert bin_point_count is not None
            bin_real_sum.scatter_add_(0, flat_idx, torch.cat(batch_real) / scale)
            bin_imag_sum.scatter_add_(0, flat_idx, torch.cat(batch_imag) / scale)
            bin_point_count.scatter_add_(0, flat_idx, torch.cat(batch_count))

    if not use_max:
        assert bin_real_sum is not None
        assert bin_imag_sum is not None
        assert bin_point_count is not None
        # 标记至少包含一个 FAM 点的非空 bin，先对复数累加和取模再除以落点数（即 |mean(z)|），避免除零。
        count_mask = bin_point_count > 0
        scf_magnitude_grid[count_mask] = (
            torch.hypot(bin_real_sum[count_mask], bin_imag_sum[count_mask])
            / bin_point_count[count_mask]
        )
    # 恢复为 (alpha, f) 二维网格。
    scf_magnitude_grid = scf_magnitude_grid.reshape(alpha_bins, f_bins)

    f_axis = np.linspace(f_range[0], f_range[1], f_bins)
    alpha_axis = np.linspace(alpha_range[0], alpha_range[1], alpha_bins)
    return scf_magnitude_grid, f_axis, alpha_axis
