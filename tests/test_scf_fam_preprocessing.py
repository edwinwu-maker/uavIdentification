from pathlib import Path
import logging

import h5py
import numpy as np
import pytest
import torch

from scripts import eval_snr_accuracy_scf, generate_raw_scf_png, precompute_scf_h5
from src.preprocess import fam as fam_module
from src.preprocess.fam import (
    DEFAULT_NYQUIST_GUARD_BINS,
    FAM_ALPHA_RANGE,
    FAM_F_RANGE,
    _build_diagonal_plans,
    _channelize_iq_signal,
    compute_fam_grid,
)
from src.preprocess.scf import (
    DEFAULT_FAM_HOP,
    DEFAULT_FAM_NFFT,
    DEFAULT_SCF_ALPHA_BINS,
    DEFAULT_SCF_ALPHA_MAX,
    DEFAULT_SCF_ALPHA_RANGE,
    DEFAULT_SCF_F_BINS,
    DEFAULT_SAMPLE_LENGTH,
    _build_principal_domain_mask,
    _iter_scf_segments,
    compute_scf,
)
from src.utils.plot import ScfSamplePlotter


def _reference_full_fam_grid(
    x: torch.Tensor,
    *,
    nfft: int,
    hop: int,
    f_bins: int,
    alpha_bins: int,
    f_range: tuple[float, float],
    alpha_range: tuple[float, float],
    exclude_zero_alpha: bool,
    n_blocks: int | None = None,
    nyquist_guard_bins: int = DEFAULT_NYQUIST_GUARD_BINS,
) -> torch.Tensor:
    """用全量 nfft×nfft 通道对构造参考网格，用于核对对角带剪枝与共轭对称复用的数值一致性。"""
    x_tilde, freqs, window_energy = _channelize_iq_signal(
        x,
        nfft=nfft,
        hop=hop,
        window="hann",
        num_frames=n_blocks,
        real_dtype=torch.float32,
    )
    frame_count = x_tilde.shape[0]
    beta_full = torch.fft.fftshift(torch.fft.fftfreq(frame_count, d=hop, dtype=torch.float32))
    beta_limit = 1.0 / nfft
    beta_mask = (beta_full >= -beta_limit) & (beta_full < beta_limit)
    beta = beta_full[beta_mask]

    channel = torch.arange(nfft)
    k_all, l_all = torch.meshgrid(channel, channel, indexing="ij")
    k_all = k_all.reshape(-1)
    l_all = l_all.reshape(-1)
    min_channel = nyquist_guard_bins + (1 if nfft % 2 == 0 else 0)
    max_channel = nfft - 1 - nyquist_guard_bins
    f_mid = 0.5 * (freqs[k_all] + freqs[l_all])
    valid = (
        (k_all >= min_channel)
        & (k_all <= max_channel)
        & (l_all >= min_channel)
        & (l_all <= max_channel)
        & (f_mid >= f_range[0])
        & (f_mid < f_range[1])
    )
    k_all = k_all[valid]
    l_all = l_all[valid]

    product = x_tilde[:, k_all] * torch.conj(x_tilde[:, l_all])
    z = torch.fft.fftshift(torch.fft.fft(product.T, dim=1), dim=1)[:, beta_mask] / (frame_count * window_energy)
    f_val = 0.5 * (freqs[k_all] + freqs[l_all])
    alpha = (freqs[k_all] - freqs[l_all])[:, None] + beta[None, :]
    f = f_val[:, None].expand_as(alpha)

    mask = torch.abs(f) + 0.5 * torch.abs(alpha) < 0.5
    if exclude_zero_alpha:
        tol = 0.5 * min(1.0 / (frame_count * hop), 1.0 / nfft)
        mask = mask & (torch.abs(alpha) > tol)

    f = f[mask]
    alpha = alpha[mask]
    z = z[mask]

    f_idx = torch.floor((f - f_range[0]) / (f_range[1] - f_range[0]) * f_bins).long()
    a_idx = torch.floor((alpha - alpha_range[0]) / (alpha_range[1] - alpha_range[0]) * alpha_bins).long()
    in_grid = (
        (f >= f_range[0])
        & (f < f_range[1])
        & (alpha >= alpha_range[0])
        & (alpha < alpha_range[1])
        & (f_idx >= 0)
        & (f_idx < f_bins)
        & (a_idx >= 0)
        & (a_idx < alpha_bins)
    )

    grid_size = alpha_bins * f_bins
    flat_idx = (a_idx[in_grid] * f_bins + f_idx[in_grid]).reshape(-1)
    vals = z[in_grid].reshape(-1)
    grid = torch.zeros(grid_size, dtype=torch.float32)
    grid.scatter_reduce_(0, flat_idx, torch.abs(vals), reduce="amax", include_self=True)
    return grid.reshape(alpha_bins, f_bins)


@pytest.mark.parametrize(
    "alpha_range",
    [
        (-0.2, 0.2),
        (-0.1, 0.15),
        (-0.25, 0.08),
        (0.05, 0.2),
        (-0.2, -0.05),
        FAM_ALPHA_RANGE,
    ],
)
@pytest.mark.parametrize("exclude_zero_alpha", [True, False])
def test_diagonal_pruning_matches_full_pair_reference(alpha_range, exclude_zero_alpha):
    gen = torch.Generator().manual_seed(123)
    x = torch.randn(512, generator=gen) + 1j * torch.randn(512, generator=gen)
    x = x.to(torch.complex64)

    grid, f_axis, alpha_axis = compute_fam_grid(
        x,
        nfft=32,
        hop=8,
        f_bins=33,
        alpha_bins=33,
        window="hann",
        device="cpu",
        dtype=torch.complex64,
        pair_chunk_size=128,
        f_range=FAM_F_RANGE,
        alpha_range=alpha_range,
        exclude_zero_alpha=exclude_zero_alpha,
    )
    ref = _reference_full_fam_grid(
        x,
        nfft=32,
        hop=8,
        f_bins=33,
        alpha_bins=33,
        f_range=FAM_F_RANGE,
        alpha_range=alpha_range,
        exclude_zero_alpha=exclude_zero_alpha,
    )

    df = (FAM_F_RANGE[1] - FAM_F_RANGE[0]) / 33
    da = (alpha_range[1] - alpha_range[0]) / 33
    assert f_axis[0] == pytest.approx(FAM_F_RANGE[0] + 0.5 * df)
    assert f_axis[-1] == pytest.approx(FAM_F_RANGE[1] - 0.5 * df)
    assert alpha_axis[0] == pytest.approx(alpha_range[0] + 0.5 * da)
    assert alpha_axis[-1] == pytest.approx(alpha_range[1] - 0.5 * da)
    torch.testing.assert_close(grid, ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("n_blocks", [1, 15, 16])
def test_conjugate_symmetry_matches_reference_for_odd_even_and_single_frame(n_blocks):
    gen = torch.Generator().manual_seed(321)
    x = (torch.randn(512, generator=gen) + 1j * torch.randn(512, generator=gen)).to(torch.complex64)

    grid, _, _ = compute_fam_grid(
        x,
        nfft=32,
        hop=8,
        f_bins=33,
        alpha_bins=33,
        n_blocks=n_blocks,
        window="hann",
        device="cpu",
        dtype=torch.complex64,
        pair_chunk_size=64,
        f_range=FAM_F_RANGE,
        alpha_range=(-0.2, 0.2),
        exclude_zero_alpha=True,
    )
    ref = _reference_full_fam_grid(
        x,
        nfft=32,
        hop=8,
        f_bins=33,
        alpha_bins=33,
        f_range=FAM_F_RANGE,
        alpha_range=(-0.2, 0.2),
        exclude_zero_alpha=True,
        n_blocks=n_blocks,
    )
    torch.testing.assert_close(grid, ref, atol=1e-6, rtol=1e-5)


def test_conjugate_symmetry_halves_second_stage_fft_pairs(monkeypatch):
    gen = torch.Generator().manual_seed(77)
    x = (torch.randn(512, generator=gen) + 1j * torch.randn(512, generator=gen)).to(torch.complex64)
    nfft = 32
    alpha_max = 0.2

    orig_fft = torch.fft.fft
    fft_calls: list[tuple[int, int]] = []

    def spy_fft(input_tensor, *args, **kwargs):
        fft_calls.append((input_tensor.shape[0], input_tensor.shape[1]))
        return orig_fft(input_tensor, *args, **kwargs)

    monkeypatch.setattr(torch.fft, "fft", spy_fft)
    compute_fam_grid(
        x,
        nfft=nfft,
        hop=8,
        f_bins=33,
        alpha_bins=33,
        window="hann",
        device="cpu",
        dtype=torch.complex64,
        pair_chunk_size=1024,
        alpha_range=(-alpha_max, alpha_max),
        exclude_zero_alpha=True,
    )

    # 第一次 fft 为通道化（shape=(frame_count, nfft)），其余均为第二级通道对 FFT。
    second_stage_pairs = sum(rows for rows, _ in fft_calls[1:])
    # 去掉 Nyquist 及默认 ±1 保护通道后有效通道数 m = nfft - 3 = 29；d_max = ceil(0.2 * 32) + 1 = 8。
    # 共轭对称复用仅算 d in [0, 8]，且进一步剪除了完全在菱形主定义域之外的通道对。
    m = nfft - 1 - 2 * DEFAULT_NYQUIST_GUARD_BINS
    d_max = int(np.ceil(alpha_max * nfft)) + 1
    expected_half_pairs = sum(m - d for d in range(0, d_max + 1))
    full_pairs = m + 2 * sum(m - d for d in range(1, d_max + 1))
    assert 0 < second_stage_pairs <= expected_half_pairs
    assert second_stage_pairs < 0.55 * full_pairs


@pytest.mark.parametrize("pair_chunk_size", [7, 32, 1024])
def test_beta_prereduction_matches_reference_for_subdiagonal_chunks_and_diamond_boundaries(
    pair_chunk_size,
):
    # 覆盖单条对角线被拆分为多个子块（pair_chunk_size=7 < nfft-1）、菱形边界行和窄 f_range。
    gen = torch.Generator().manual_seed(2026)
    x = (torch.randn(1024, generator=gen) + 1j * torch.randn(1024, generator=gen)).to(
        torch.complex64
    )

    for f_range, alpha_range in (
        (FAM_F_RANGE, FAM_ALPHA_RANGE),
        ((-0.3, 0.3), (-0.4, 0.25)),
    ):
        grid, _, _ = compute_fam_grid(
            x,
            nfft=64,
            hop=16,
            f_bins=41,
            alpha_bins=41,
            window="hann",
            device="cpu",
            dtype=torch.complex64,
            pair_chunk_size=pair_chunk_size,
            f_range=f_range,
            alpha_range=alpha_range,
            exclude_zero_alpha=True,
        )
        ref = _reference_full_fam_grid(
            x,
            nfft=64,
            hop=16,
            f_bins=41,
            alpha_bins=41,
            f_range=f_range,
            alpha_range=alpha_range,
            exclude_zero_alpha=True,
        )
        torch.testing.assert_close(grid, ref, atol=1e-6, rtol=1e-5)


def test_max_aggregation_preserves_narrow_cyclic_peak_and_rejects_removed_aggregation_arg():
    # 双音信号在 ±0.001 范围内产生离散窄循环谱峰，max(|z|) 应完整保留目标 bin 峰值。
    nfft = 128
    hop = 32
    n_samples = 16384
    n = torch.arange(n_samples, dtype=torch.float32)
    f1 = 16.0 / nfft
    alpha0 = 0.0005
    x = (
        torch.exp(1j * 2.0 * torch.pi * f1 * n)
        + torch.exp(1j * 2.0 * torch.pi * (f1 + alpha0) * n)
    ).to(torch.complex64)

    grid, _, _ = compute_fam_grid(
        x,
        nfft=nfft,
        hop=hop,
        f_bins=17,
        alpha_bins=17,
        window="hann",
        device="cpu",
        alpha_range=(-0.001, 0.001),
        exclude_zero_alpha=True,
    )
    ref = _reference_full_fam_grid(
        x,
        nfft=nfft,
        hop=hop,
        f_bins=17,
        alpha_bins=17,
        f_range=FAM_F_RANGE,
        alpha_range=(-0.001, 0.001),
        exclude_zero_alpha=True,
    )
    torch.testing.assert_close(grid, ref, atol=1e-6, rtol=1e-5)
    # 窄峰在目标像素处保留高对比度，不被同 bin 其余频点平均稀释。
    nonzero = grid[grid > 0]
    assert float(grid.max()) > 10.0 * float(nonzero.median())

    with pytest.raises(TypeError):
        compute_fam_grid(
            x[:256],
            nfft=32,
            hop=8,
            f_bins=9,
            alpha_bins=9,
            device="cpu",
            aggregation="coherent_mean",  # type: ignore[call-arg]
        )


def test_exclude_zero_alpha_filters_both_self_and_adjacent_channel_zero_points():
    # 选择能使 frame_count 整除 (nfft // hop) 的长度，确保 beta 命中 -1/nfft 边界。
    nfft = 16
    hop = 4
    num_frames = 16  # 16 % (16 // 4) == 0 -> beta 包含 -1/16
    freqs_cpu = torch.fft.fftshift(torch.fft.fftfreq(nfft, d=1.0, dtype=torch.float32))
    zero_tol = 0.5 * min(1.0 / (num_frames * hop), 1.0 / nfft)

    plans_keep = _build_diagonal_plans(
        nfft=nfft,
        hop=hop,
        frame_count=num_frames,
        freqs_cpu=freqs_cpu,
        f_range=FAM_F_RANGE,
        alpha_range=(-0.2, 0.2),
        f_bins=33,
        alpha_bins=33,
        exclude_zero_alpha=False,
        real_dtype=torch.float32,
    )
    kept_zero_by_d = {
        plan.d: sum(int(np.sum(s.abs_alpha_cols <= zero_tol)) for s in plan.slices)
        for plan in plans_keep
    }
    # d == 0（beta == 0）与 d == 1（beta == -1/nfft）均应命中零循环频率点。
    assert kept_zero_by_d.get(0, 0) > 0
    assert kept_zero_by_d.get(1, 0) > 0

    plans_excl = _build_diagonal_plans(
        nfft=nfft,
        hop=hop,
        frame_count=num_frames,
        freqs_cpu=freqs_cpu,
        f_range=FAM_F_RANGE,
        alpha_range=(-0.2, 0.2),
        f_bins=33,
        alpha_bins=33,
        exclude_zero_alpha=True,
        real_dtype=torch.float32,
    )
    excluded_zero_count = sum(
        int(np.sum(s.abs_alpha_cols <= zero_tol))
        for plan in plans_excl
        for s in plan.slices
    )
    assert excluded_zero_count == 0


def test_exclude_zero_alpha_suppresses_stationary_center_spike():
    # 纯复指数平稳单音仅在 alpha == 0 有能量，剔除 alpha == 0 后中心行幅值应大幅衰减。
    n = torch.arange(4096, dtype=torch.float32)
    x = torch.exp(1j * 2.0 * torch.pi * 0.125 * n).to(torch.complex64)

    grid_with_zero, _, _ = compute_fam_grid(
        x,
        nfft=64,
        hop=16,
        f_bins=32,
        alpha_bins=32,
        window="hann",
        device="cpu",
        alpha_range=(-0.2, 0.2),
        exclude_zero_alpha=False,
    )
    grid_no_zero, _, _ = compute_fam_grid(
        x,
        nfft=64,
        hop=16,
        f_bins=32,
        alpha_bins=32,
        window="hann",
        device="cpu",
        alpha_range=(-0.2, 0.2),
        exclude_zero_alpha=True,
    )

    assert grid_no_zero.max() < 0.1 * grid_with_zero.max()

    # 对平稳复高斯噪声，偶数 alpha_bins=32 时 row 15 ([-Δα, 0)) 与 row 16 ([0, +Δα)) 关于 α=0 对称。
    gen = torch.Generator().manual_seed(42)
    noise = (torch.randn(4096, generator=gen) + 1j * torch.randn(4096, generator=gen)).to(torch.complex64)
    noise_with_zero, _, _ = compute_fam_grid(
        noise,
        nfft=64,
        hop=16,
        f_bins=32,
        alpha_bins=32,
        window="hann",
        device="cpu",
        alpha_range=(-0.2, 0.2),
        exclude_zero_alpha=False,
    )
    noise_no_zero, _, _ = compute_fam_grid(
        noise,
        nfft=64,
        hop=16,
        f_bins=32,
        alpha_bins=32,
        window="hann",
        device="cpu",
        alpha_range=(-0.2, 0.2),
        exclude_zero_alpha=True,
    )
    # 半开区间下 alpha == 0 尖峰严格落在 row 16；剔除后 row 16 显著下降并与 row 15 恢复对称。
    assert noise_no_zero[16].mean() < 0.7 * noise_with_zero[16].mean()
    assert torch.isclose(noise_no_zero[15].mean(), noise_no_zero[16].mean(), rtol=1e-4)


def test_iter_scf_segments_drops_partial_tail_for_full_signal_and_pads_short_signal():
    full_signal = torch.arange(250, dtype=torch.float32).to(torch.complex64)
    full_segments = list(_iter_scf_segments(full_signal, segment_samples=100, segment_hop_samples=100))
    assert len(full_segments) == 2
    assert all(seg.numel() == 100 for seg in full_segments)
    torch.testing.assert_close(full_segments[0], full_signal[:100])
    torch.testing.assert_close(full_segments[1], full_signal[100:200])

    short_signal = torch.arange(40, dtype=torch.float32).to(torch.complex64)
    short_segments = list(_iter_scf_segments(short_signal, segment_samples=100, segment_hop_samples=100))
    assert len(short_segments) == 1
    assert short_segments[0].numel() == 100
    assert torch.all(short_segments[0][40:] == 0)


def test_compute_scf_defaults_and_zscore_populated_mask():
    assert DEFAULT_SAMPLE_LENGTH == 10_000_000
    assert DEFAULT_FAM_NFFT == 1024
    assert DEFAULT_FAM_HOP == 256
    assert DEFAULT_SCF_F_BINS == 256
    assert DEFAULT_SCF_ALPHA_BINS == 256
    assert DEFAULT_SCF_ALPHA_MAX == pytest.approx(0.2)
    assert DEFAULT_SCF_ALPHA_RANGE == (-0.2, 0.2)

    gen = torch.Generator().manual_seed(99)
    x = (torch.randn(1024, generator=gen) + 1j * torch.randn(1024, generator=gen)).to(torch.complex64)

    scf, f_axis, alpha_axis = compute_scf(
        x,
        segment_samples=512,
        segment_hop_samples=512,
        f_bins=33,
        alpha_bins=33,
        device="cpu",
        pair_chunk_size=128,
        fam_nfft=32,
        fam_hop=8,
    )

    assert scf.shape == (1, 33, 33)
    assert scf.dtype == torch.float32
    assert torch.isfinite(scf).all()
    df = 1.0 / 33
    da = 0.4 / 33
    assert alpha_axis[0] == pytest.approx(-0.2 + 0.5 * da)
    assert alpha_axis[-1] == pytest.approx(0.2 - 0.5 * da)
    assert f_axis[0] == pytest.approx(-0.5 + 0.5 * df)
    assert f_axis[-1] == pytest.approx(0.5 - 0.5 * df)

    # 非零有效像素经 z-score 后均值应接近 0、标准差接近 1。
    nonzero = scf[0][scf[0] != 0.0]
    assert nonzero.numel() > 0
    assert abs(float(nonzero.mean())) < 1e-4
    assert abs(float(nonzero.std(unbiased=False)) - 1.0) < 1e-4


def test_compute_scf_validates_ranges():
    x = torch.ones(128, dtype=torch.complex64)
    with pytest.raises(ValueError, match="alpha_range"):
        compute_scf(
            x,
            segment_samples=128,
            segment_hop_samples=128,
            f_bins=17,
            alpha_bins=17,
            device="cpu",
            pair_chunk_size=32,
            fam_nfft=16,
            fam_hop=4,
            alpha_range=(0.2, -0.2),
        )


def test_compute_scf_averages_across_segments(monkeypatch):
    # 中心像素两段为 9 与 1（均值 5、最大 9），其余像素两段均为 6（均值 6、最大 6）：
    # 均值合并后中心 < 邻点，若误走 max 则中心 > 邻点，可直接区分。
    grids = iter(
        [
            torch.full((5, 5), 6.0, dtype=torch.float32),
            torch.full((5, 5), 6.0, dtype=torch.float32),
        ]
    )
    grid_list = list(grids)
    grid_list[0][2, 2] = 9.0
    grid_list[1][2, 2] = 1.0
    grid_iter = iter(grid_list)
    f_axis = -0.5 + (np.arange(5, dtype=np.float64) + 0.5) * (1.0 / 5)
    alpha_axis = -0.2 + (np.arange(5, dtype=np.float64) + 0.5) * (0.4 / 5)

    def fake_compute_fam_grid(*args, **kwargs):
        return next(grid_iter), f_axis, alpha_axis

    import src.preprocess.scf as scf_module

    monkeypatch.setattr(scf_module, "compute_fam_grid", fake_compute_fam_grid)
    scf, _, _ = compute_scf(
        torch.ones(20, dtype=torch.complex64),
        segment_samples=10,
        segment_hop_samples=10,
        f_bins=5,
        alpha_bins=5,
        device="cpu",
        pair_chunk_size=8,
        fam_nfft=4,
        fam_hop=2,
        remove_dc=False,
    )
    assert scf[0, 2, 2] < scf[0, 2, 1]


def test_scf_scripts_parse_new_defaults_and_validate_alpha_max():
    for parse, required in (
        (precompute_scf_h5.parse_args, []),
        (generate_raw_scf_png.parse_args, ["--clean"]),
        (eval_snr_accuracy_scf.parse_args, ["--split-manifest", "dummy.csv"]),
    ):
        args = parse(required)
        assert args.segment_samples == args.sample_length == 10_000_000
        assert args.f_bins == DEFAULT_SCF_F_BINS == 256
        assert args.alpha_bins == DEFAULT_SCF_ALPHA_BINS == 256
        assert args.pair_chunk_size == 512
        assert args.fam_nfft == DEFAULT_FAM_NFFT
        assert args.fam_hop == DEFAULT_FAM_HOP
        assert args.alpha_max == pytest.approx(DEFAULT_SCF_ALPHA_MAX)
        assert args.keep_zero_alpha is False
        assert args.nyquist_guard_bins == DEFAULT_NYQUIST_GUARD_BINS
        assert parse([*required, "--nyquist-guard-bins", "2"]).nyquist_guard_bins == 2
        assert parse([*required, "--sample-length", "1000"]).segment_samples == 1000
        baseline = parse([*required, "--segment-samples", "1000000", "--pair-chunk-size", "32"])
        assert baseline.sample_length == 10_000_000
        assert baseline.segment_samples == 1_000_000
        assert baseline.pair_chunk_size == 32

    for invalid in ("0", "-0.1", "1.5"):
        with pytest.raises(SystemExit):
            precompute_scf_h5.parse_args(["--alpha-max", invalid])
        with pytest.raises(SystemExit):
            generate_raw_scf_png.parse_args(["--clean", "--alpha-max", invalid])
        with pytest.raises(SystemExit):
            eval_snr_accuracy_scf.parse_args(["--split-manifest", "dummy.csv", "--alpha-max", invalid])

    with pytest.raises(SystemExit):
        precompute_scf_h5.parse_args(["--nyquist-guard-bins", "-1"])
    with pytest.raises(SystemExit):
        generate_raw_scf_png.parse_args(["--clean", "--nyquist-guard-bins", "-1"])
    with pytest.raises(SystemExit):
        eval_snr_accuracy_scf.parse_args(["--split-manifest", "dummy.csv", "--nyquist-guard-bins", "-1"])

    # 确认 --fam-merge 已从三个脚本的 CLI 中移除。
    with pytest.raises(SystemExit):
        precompute_scf_h5.parse_args(["--fam-merge", "max"])
    with pytest.raises(SystemExit):
        generate_raw_scf_png.parse_args(["--clean", "--fam-merge", "max"])
    with pytest.raises(SystemExit):
        eval_snr_accuracy_scf.parse_args(["--split-manifest", "dummy.csv", "--fam-merge", "max"])


@pytest.mark.parametrize(("segment_args", "segments"), [([], 1), (["--segment-samples", "128"], 10)])
def test_scf_full_and_split_windows(monkeypatch, segment_args, segments):
    from src.preprocess import scf as scf_module

    lengths = []
    def record_segment(x, **kwargs):
        lengths.append(x.numel())
        return compute_fam_grid(x, **kwargs)

    monkeypatch.setattr(scf_module, "compute_fam_grid", record_segment)
    args = precompute_scf_h5.parse_args(["--sample-length", "1280", *segment_args])
    x = torch.randn(args.sample_length, dtype=torch.complex64, generator=torch.Generator().manual_seed(19))
    options = dict(segment_samples=args.segment_samples, segment_hop_samples=args.segment_hop_samples,
                   f_bins=17, alpha_bins=17, device="cpu", fam_nfft=16, fam_hop=4)
    scf, _, _ = compute_scf(x, pair_chunk_size=512, **options)
    assert lengths == [args.segment_samples] * segments
    other, _, _ = compute_scf(x, pair_chunk_size=8, **options)
    torch.testing.assert_close(scf, other)


@pytest.mark.parametrize("segment_hop", [None, 128])
def test_precompute_scf_h5_writes_alpha_range_and_metadata(tmp_path: Path, segment_hop):
    mat_path = tmp_path / "T0010_S1000_demo.mat"
    output_dir = tmp_path / "scf_out"
    rng = np.random.default_rng(0)
    data = rng.standard_normal((1, 512)).astype(np.float32)
    with h5py.File(mat_path, "w") as h5f:
        h5f.create_dataset("RF0_I", data=data)
        h5f.create_dataset("RF0_Q", data=data)
        h5f.create_dataset("RF1_I", data=data)
        h5f.create_dataset("RF1_Q", data=data)

    precompute_scf_h5.process_one_mat(
        str(mat_path),
        str(output_dir),
        sample_length=512,
        segment_samples=256,
        segment_hop_samples=segment_hop,
        f_bins=17,
        alpha_bins=17,
        device="cpu",
        pair_chunk_size=64,
        max_samples_per_file=1,
        fam_nfft=32,
        fam_hop=8,
        alpha_range=(-0.2, 0.2),
        exclude_zero_alpha=True,
        noise_profile="clean",
    )

    with h5py.File(output_dir / "T0010_S1000_demo.h5", "r") as h5f:
        assert h5f["scf"].shape == (1, 1, 17, 17)
        assert h5f["f_axis"][0] == pytest.approx(-0.5 + 0.5 * (1.0 / 17))
        assert h5f["f_axis"][-1] == pytest.approx(0.5 - 0.5 * (1.0 / 17))
        assert h5f["alpha_axis"][0] == pytest.approx(-0.2 + 0.5 * (0.4 / 17))
        assert h5f["alpha_axis"][-1] == pytest.approx(0.2 - 0.5 * (0.4 / 17))
        assert np.allclose(h5f.attrs["alpha_range"], np.array([-0.2, 0.2], dtype=np.float32))
        assert int(h5f.attrs["sample_length"]) == 512
        assert int(h5f.attrs["segment_hop_samples"]) == (256 if segment_hop is None else segment_hop)
        assert int(h5f.attrs["segment_samples"]) == 256
        assert int(h5f.attrs["fam_nfft"]) == 32
        assert int(h5f.attrs["fam_hop"]) == 8
        assert bool(h5f.attrs["exclude_zero_alpha"]) is True
        assert int(h5f.attrs["nyquist_guard_bins"]) == DEFAULT_NYQUIST_GUARD_BINS


def test_nyquist_guard_bins_excludes_hann_adjacent_channels_and_suppresses_nyquist_leakage():
    nfft = 64
    hop = 16
    freqs_cpu = torch.fft.fftshift(torch.fft.fftfreq(nfft, d=1.0, dtype=torch.float32))
    for guard in (0, 1, 2):
        plans = _build_diagonal_plans(
            nfft=nfft,
            hop=hop,
            frame_count=32,
            freqs_cpu=freqs_cpu,
            f_range=FAM_F_RANGE,
            alpha_range=(-0.2, 0.2),
            f_bins=33,
            alpha_bins=33,
            exclude_zero_alpha=True,
            real_dtype=torch.float32,
            nyquist_guard_bins=guard,
        )
        used = set()
        for plan in plans:
            used.update(plan.k_idx.tolist())
            used.update(plan.l_idx.tolist())
        expected_excluded = {0, *range(1, guard + 1), *range(nfft - guard, nfft)}
        assert used.isdisjoint(expected_excluded)
        assert (guard + 1) in used
        assert (nfft - 1 - guard) in used

    # 构造在 |f| > 0.35 滚降的带限信号，并在 Nyquist (f = ±0.5) 叠加缓变强杂散 c(t) * (-1)^n。
    n_samples = 16384
    gen = torch.Generator().manual_seed(2026)
    white = torch.randn(n_samples, generator=gen) + 1j * torch.randn(n_samples, generator=gen)
    freqs_full = torch.fft.fftfreq(n_samples)
    gain = torch.where(torch.abs(freqs_full) <= 0.35, 1.0, 1e-2)
    base_sig = torch.fft.ifft(torch.fft.fft(white) * gain).to(torch.complex64)
    n_idx = torch.arange(n_samples, dtype=torch.float32)
    alt = torch.where((torch.arange(n_samples) % 2) == 0, 1.0, -1.0)
    # 缓变包络使 Nyquist 杂散能量落在非零小 alpha 上。
    nyquist_spur = (2.0 * (1.0 + 0.5 * torch.cos(2.0 * torch.pi * 0.0005 * n_idx)) * alt).to(torch.complex64)
    sig = base_sig + nyquist_spur

    raw_no_guard, _, _ = compute_fam_grid(
        sig,
        nfft=128,
        hop=32,
        f_bins=16,
        alpha_bins=16,
        window="hann",
        device="cpu",
        alpha_range=(-0.002, 0.002),
        nyquist_guard_bins=0,
    )
    raw_guarded, _, _ = compute_fam_grid(
        sig,
        nfft=128,
        hop=32,
        f_bins=16,
        alpha_bins=16,
        window="hann",
        device="cpu",
        alpha_range=(-0.002, 0.002),
        nyquist_guard_bins=1,
    )
    # 等宽半开 bin 下最外侧两列为 0 与 f_bins - 1 (15)，护栏启用后两列均保持有效填充且杂散显著压制。
    assert float(raw_guarded[:, 0].max()) > 0.0
    assert float(raw_guarded[:, 15].max()) > 0.0
    assert float(raw_guarded[:, 0].max()) < 1e-2 * float(raw_no_guard[:, 0].max())
    assert float(raw_guarded[:, 15].max()) < 1e-2 * float(raw_no_guard[:, 15].max())

    scf_no_guard, _, _ = compute_scf(
        sig,
        segment_samples=n_samples,
        segment_hop_samples=n_samples,
        f_bins=16,
        alpha_bins=16,
        device="cpu",
        pair_chunk_size=128,
        fam_nfft=128,
        fam_hop=32,
        alpha_range=(-0.002, 0.002),
        nyquist_guard_bins=0,
    )
    scf_guarded, _, _ = compute_scf(
        sig,
        segment_samples=n_samples,
        segment_hop_samples=n_samples,
        f_bins=16,
        alpha_bins=16,
        device="cpu",
        pair_chunk_size=128,
        fam_nfft=128,
        fam_hop=32,
        alpha_range=(-0.002, 0.002),
        nyquist_guard_bins=1,
    )
    # guard=0 时 Hann 主瓣 ±1 bin 泄漏使对称最外侧两列（0 与 15）冲到高位正异常；
    # guard=1 排除 k ∈ {0, 1, nfft-1} 后，两列均回落至深阻带负值。
    assert float(scf_no_guard[0, :, 0].max()) > 2.0
    assert float(scf_no_guard[0, :, 15].max()) > 2.0
    assert float(scf_guarded[0, :, 0].max()) < 0.0
    assert float(scf_guarded[0, :, 15].max()) < 0.0

    with pytest.raises(ValueError, match="nyquist_guard_bins"):
        compute_fam_grid(
            sig[:256],
            nfft=32,
            hop=8,
            f_bins=9,
            alpha_bins=9,
            device="cpu",
            nyquist_guard_bins=-1,
        )
    with pytest.raises(ValueError, match="nyquist_guard_bins"):
        compute_scf(
            sig[:256],
            segment_samples=256,
            segment_hop_samples=256,
            f_bins=9,
            alpha_bins=9,
            device="cpu",
            pair_chunk_size=32,
            fam_nfft=32,
            fam_hop=8,
            nyquist_guard_bins=-1,
        )


def test_channelize_and_fam_float32_phase_precision_matches_float64_for_long_sequences():
    # 沿用生产比例 hop = nfft // 4 且保持长帧数，使未折返相位 2π * frame * hop * f 超 1.6e6 rad，
    # 验证 int64 模折返在非零分数相位旋转下仍能消除 float32 相位漂移。
    nfft = 128
    hop = 32
    n_blocks = 16384
    gen = torch.Generator().manual_seed(7)
    x = (torch.randn(n_blocks * hop + nfft, generator=gen) + 1j * torch.randn(n_blocks * hop + nfft, generator=gen))
    x64 = x.to(torch.complex128)
    x32 = x.to(torch.complex64)

    xt32, _, _ = _channelize_iq_signal(
        x32, nfft=nfft, hop=hop, window="hann", num_frames=n_blocks, real_dtype=torch.float32
    )
    xt64, _, _ = _channelize_iq_signal(
        x64, nfft=nfft, hop=hop, window="hann", num_frames=n_blocks, real_dtype=torch.float64
    )
    torch.testing.assert_close(xt32, xt64.to(torch.complex64), atol=1e-4, rtol=1e-4)

    grid32, _, _ = compute_fam_grid(
        x32,
        nfft=nfft,
        hop=hop,
        f_bins=33,
        alpha_bins=33,
        n_blocks=n_blocks,
        window="hann",
        device="cpu",
        dtype=torch.complex64,
        pair_chunk_size=128,
        alpha_range=(-0.0001, 0.0001),
        exclude_zero_alpha=True,
    )
    grid64, _, _ = compute_fam_grid(
        x64,
        nfft=nfft,
        hop=hop,
        f_bins=33,
        alpha_bins=33,
        n_blocks=n_blocks,
        window="hann",
        device="cpu",
        dtype=torch.complex128,
        pair_chunk_size=128,
        alpha_range=(-0.0001, 0.0001),
        exclude_zero_alpha=True,
    )
    torch.testing.assert_close(grid32, grid64.to(torch.float32), atol=1e-5, rtol=1e-4)


def test_alpha_bins_resolution_warning_dedup_and_preserves_shape(monkeypatch, caplog):
    monkeypatch.setattr(fam_module, "_WARNED_SPARSE_ALPHA_CONFIGS", set())
    gen = torch.Generator().manual_seed(99)
    x = (torch.randn(512, generator=gen) + 1j * torch.randn(512, generator=gen)).to(torch.complex64)
    # n_blocks=16, hop=8 -> frame_count * hop = 128; alpha_range=(-0.1, 0.1) -> 上限 int(0.2 * 128) = 25
    with caplog.at_level(logging.WARNING, logger="DroneRFa"):
        grid_ok, _, _ = compute_fam_grid(
            x,
            nfft=32,
            hop=8,
            f_bins=17,
            alpha_bins=25,
            n_blocks=16,
            window="hann",
            device="cpu",
            dtype=torch.complex64,
            pair_chunk_size=64,
            alpha_range=(-0.1, 0.1),
        )
        assert grid_ok.shape == (25, 17)
        assert len(caplog.records) == 0

        grid_over, _, _ = compute_fam_grid(
            x,
            nfft=32,
            hop=8,
            f_bins=17,
            alpha_bins=26,
            n_blocks=16,
            window="hann",
            device="cpu",
            dtype=torch.complex64,
            pair_chunk_size=64,
            alpha_range=(-0.1, 0.1),
        )
        assert grid_over.shape == (26, 17)
        assert len(caplog.records) == 1
        assert "alpha_bins=26" in caplog.records[0].message
        assert "limit 25" in caplog.records[0].message

        # 相同参数再次调用不重复告警。
        compute_fam_grid(
            x,
            nfft=32,
            hop=8,
            f_bins=17,
            alpha_bins=26,
            n_blocks=16,
            window="hann",
            device="cpu",
            dtype=torch.complex64,
            pair_chunk_size=64,
            alpha_range=(-0.1, 0.1),
        )
        assert len(caplog.records) == 1


def test_equal_width_bins_have_no_rightmost_dead_column_and_symmetric_principal_mask():
    gen = torch.Generator().manual_seed(202604)
    x_short = (
        torch.randn(4096, generator=gen) + 1j * torch.randn(4096, generator=gen)
    ).to(torch.complex64)
    grid, f_axis, alpha_axis = compute_fam_grid(
        x_short,
        nfft=1024,
        hop=256,
        f_bins=256,
        alpha_bins=256,
        n_blocks=8,
        window="hann",
        device="cpu",
        dtype=torch.complex64,
        pair_chunk_size=512,
        f_range=(-0.5, 0.5),
        alpha_range=(-0.2, 0.2),
        exclude_zero_alpha=True,
    )
    # 256 列等宽半开分箱下每一列（含首列 0 与末列 255）都应有非零命中，不再出现最右死列。
    assert bool((grid > 0).any(dim=0).all())
    assert float(grid[:, 0].max()) > 0.0
    assert float(grid[:, -1].max()) > 0.0

    # bin 中心坐标构造的主定义域掩码应严格满足上下与左右对称，且首末列在 alpha≈0 附近均为有效区。
    mask = _build_principal_domain_mask(f_axis, alpha_axis)
    assert torch.equal(mask, torch.flip(mask, dims=[0]))
    assert torch.equal(mask, torch.flip(mask, dims=[1]))
    assert torch.equal(mask[:, 0], mask[:, -1])
    assert bool(mask[127, 0]) and bool(mask[128, 0])
    assert bool(mask[127, -1]) and bool(mask[128, -1])

    # 窄 alpha_range=(-2.5e-5, 2.5e-5) 的主定义域掩码同样严格对称且首末列有效。
    narrow_ref_alpha_axis = -2.5e-5 + (np.arange(256, dtype=np.float64) + 0.5) * (5.0e-5 / 256)
    mask_narrow_ref = _build_principal_domain_mask(f_axis, narrow_ref_alpha_axis)
    assert torch.equal(mask_narrow_ref, torch.flip(mask_narrow_ref, dims=[0]))
    assert torch.equal(mask_narrow_ref, torch.flip(mask_narrow_ref, dims=[1]))
    assert torch.equal(mask_narrow_ref[:, 0], mask_narrow_ref[:, -1])
    assert bool(mask_narrow_ref[127, 0]) and bool(mask_narrow_ref[128, -1])

    # 按 100 ms / alpha_max=2.5e-5 相同分辨率比（Δα = 1.95 * Δβ）构造窄 alpha 网格，
    # 验证偶数 alpha_bins=256 在 exclude_zero_alpha=True 时中心两行（127 与 128）均满列命中无死行。
    n_blocks = 512
    hop = 256
    nfft = 1024
    delta_beta = 1.0 / (n_blocks * hop)
    narrow_alpha_max = (256 / 2) * 1.95 * delta_beta
    x_long = (
        torch.randn(n_blocks * hop + nfft, generator=gen)
        + 1j * torch.randn(n_blocks * hop + nfft, generator=gen)
    ).to(torch.complex64)
    narrow_grid, _, _ = compute_fam_grid(
        x_long,
        nfft=nfft,
        hop=hop,
        f_bins=256,
        alpha_bins=256,
        n_blocks=n_blocks,
        window="hann",
        device="cpu",
        dtype=torch.complex64,
        pair_chunk_size=512,
        f_range=(-0.5, 0.5),
        alpha_range=(-narrow_alpha_max, narrow_alpha_max),
        exclude_zero_alpha=True,
    )
    assert bool((narrow_grid > 0).any(dim=0).all())
    assert bool((narrow_grid[127] > 0).all())
    assert bool((narrow_grid[128] > 0).all())


def test_scf_sample_plotter_recovers_exact_outer_extent_from_bin_centers():
    f_axis = -0.5 + (np.arange(256, dtype=np.float64) + 0.5) * (1.0 / 256)
    alpha_axis = -0.2 + (np.arange(256, dtype=np.float64) + 0.5) * (0.4 / 256)
    with ScfSamplePlotter(f_axis, alpha_axis) as plotter:
        assert list(plotter._image.get_extent()) == pytest.approx([-0.5, 0.5, -0.2, 0.2])
