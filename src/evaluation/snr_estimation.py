"""单窗复 IQ 的图传候选区间及带内功率估计。自动候选需要人工复核。"""

from dataclasses import dataclass
from functools import cached_property
import math

import numpy as np
from scipy.fft import fft
from scipy.ndimage import binary_closing, uniform_filter1d
from scipy.signal.windows import hann


N_FFT = 2048
HOP = N_FFT // 2
FFT_BLOCK = 256
MIN_ON_FRAMES = 20
MIN_IDLE_S = 0.0002
TIME_EPS = 1e-12
SAMPLE_EPS = 1e-6
MAX_SPREAD_DB = 1.0
_WINDOW = hann(N_FFT, sym=False).astype(np.float32)
# Parseval 定标。所有频点功率之和等于该帧按窗函数平方加权的复 IQ 均方模。
_SCALE = np.float32(1 / (N_FFT * np.sum(_WINDOW ** 2, dtype=np.float64)))


@dataclass(frozen=True)
class Grid:
    """仅依赖采样设置，可在读取 IQ 前检查选区。"""
    sample_rate: float
    n_samples: int

    @cached_property
    def freq_hz(self):
        return np.arange(-HOP, HOP) * (self.sample_rate / N_FFT)


@dataclass
class Spectrum:
    power: np.ndarray
    freq_hz: np.ndarray
    time_s: np.ndarray
    sample_rate: float
    n_samples: int


def _frame_view(iq, sample_rate):
    if iq.ndim != 2 or iq.shape[0] != 2 or iq.shape[1] < N_FFT or iq.dtype != np.float32:
        raise ValueError("iq must be float32 with shape [2, N] and N >= 2048")
    if not math.isfinite(sample_rate) or sample_rate <= 0 or not np.isfinite(iq).all():
        raise ValueError("Invalid sample rate or non-finite IQ")
    return np.lib.stride_tricks.sliding_window_view(iq, N_FFT, axis=1)[:, ::HOP]


def _frame_power(frames):
    # 双边谱只保留线性功率。FFT 的批次形状也会影响末位舍入。
    power = np.empty(frames.shape[1:], dtype=np.float32)
    for i in range(0, len(power), FFT_BLOCK):
        rows = frames[:, i:i + FFT_BLOCK]
        block = np.empty(rows.shape[1:], dtype=np.complex64)
        np.multiply(rows[0], _WINDOW, out=block.real)
        np.multiply(rows[1], _WINDOW, out=block.imag)
        z = fft(block, axis=1, overwrite_x=True)
        out = power[i:i + len(z)]
        np.abs(z[:, HOP:], out=out[:, :HOP])
        np.abs(z[:, :HOP], out=out[:, HOP:])
        np.square(out, out=out)
        out *= _SCALE
    return power


def spectrum(iq: np.ndarray, sample_rate: float) -> Spectrum:
    """双边、频率升序的线性功率 [time, freq]，两端均不补零。"""
    power = _frame_power(_frame_view(iq, sample_rate))
    n = iq.shape[1]
    starts = np.arange(0, n - N_FFT + 1, HOP)
    freq_hz = Grid(sample_rate, n).freq_hz
    return Spectrum(power, freq_hz, (starts + HOP) / sample_rate, sample_rate, n)


def band_bins(spec, band_hz):
    if len(band_hz) != 2 or not -spec.sample_rate / 2 <= band_hz[0] < band_hz[1] <= spec.sample_rate / 2:
        raise ValueError("invalid_band")
    lo, hi = spec.freq_hz.searchsorted(band_hz)
    if lo == hi:
        raise ValueError("empty_band")
    return lo, hi


def frame_runs(spec, intervals_s):
    """只计入完整落在标注范围内的帧，秒与采样点的往返误差容许百万分之一个点。"""
    runs = []
    previous = 0
    for start, stop in intervals_s:
        if not previous <= start < stop <= spec.n_samples / spec.sample_rate:
            raise ValueError("invalid_intervals")
        first = math.ceil((start * spec.sample_rate - SAMPLE_EPS) / HOP)
        end = math.floor((stop * spec.sample_rate + SAMPLE_EPS - N_FFT) / HOP) + 1
        if end <= first:
            raise ValueError("interval_too_short")
        runs.append((first, end))
        previous = stop
    if not runs:
        raise ValueError("empty_intervals")
    return runs


def selected_band_power(iq, sample_rate, band_hz, intervals_s):
    """跳过不参与定标的 FFT 块，保留原始批次、尾块和逐段求和顺序。"""
    frames = _frame_view(iq, sample_rate)
    grid = Grid(sample_rate, iq.shape[1])
    lo, hi = band_bins(grid, band_hz)
    runs = frame_runs(grid, intervals_s)
    total = 0.0
    k = 0
    while k < len(runs):
        start = runs[k][0] // FFT_BLOCK * FFT_BLOCK
        end = start
        first = k
        # 同一原始块可能跨越多个活动段，只计算一次。
        while k < len(runs) and (k == first or runs[k][0] < end):
            end = (runs[k][1] + FFT_BLOCK - 1) // FFT_BLOCK * FFT_BLOCK
            k += 1
        power = _frame_power(frames[:, start:end])
        for i, j in runs[first:k]:
            total += power[i - start:j - start, lo:hi].sum(dtype=np.float64)
        del power
    return float(total / sum(j - i for i, j in runs))


def power_prefix(spec: Spectrum, columns=None) -> np.ndarray:
    """按频率、时间依次累加。匹配只保存查询边界列，左边和上边各补零。"""
    rows, cols = spec.power.shape
    if columns is None:
        columns = np.arange(cols + 1)
    prefix = np.zeros((rows + 1, len(columns)), dtype=np.float64, order="F")
    width = int(max(columns))
    block = np.zeros((FFT_BLOCK, width + 1), dtype=np.float64)
    for i in range(0, rows, FFT_BLOCK):
        values = spec.power[i:i + FFT_BLOCK, :width]
        part = block[:len(values)]
        np.cumsum(values, axis=1, dtype=np.float64, out=part[:, 1:])
        prefix[i + 1:i + 1 + len(values)] = part[:, columns]
    np.cumsum(prefix[1:], axis=0, out=prefix[1:])
    return prefix


def prefix_power(prefix, lo, hi, runs):
    total = 0.0
    for i, j in runs:
        total += (prefix[j, hi] - prefix[j, lo]) - (prefix[i, hi] - prefix[i, lo])
    return float(total / sum(j - i for i, j in runs))


def band_power(spec: Spectrum, band_hz, intervals_s, *, prefix=None) -> float:
    """按频点中心选取 [lo, hi) 并求和，再对所有入选帧等权平均。"""
    lo, hi = band_bins(spec, band_hz)
    runs = frame_runs(spec, intervals_s)
    if prefix is not None:
        return prefix_power(prefix, lo, hi, runs)
    total = sum(spec.power[i:j, lo:hi].sum(dtype=np.float64) for i, j in runs)
    return float(total / sum(j - i for i, j in runs))


def _unavailable(reason):
    return dict(status="unavailable", reason=reason, p_on=None, p_off=None, p_signal=None, snr_db=None)


def _mean_frames(trace, runs):
    return float(sum(trace[i:j].sum() for i, j in runs) / sum(j - i for i, j in runs))


def validate_regions(grid, band_hz, on_s, off_s, *, reviewed):
    lo, hi = band_bins(grid, band_hz)
    on = frame_runs(grid, on_s)
    off = frame_runs(grid, off_s)
    ordered = sorted([*on_s, *off_s])
    if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:])):
        raise ValueError("overlapping_intervals")
    if sum(j - i for i, j in on) < MIN_ON_FRAMES:
        raise ValueError("insufficient_activity")
    min_idle = MIN_IDLE_S - TIME_EPS
    idle_total = sum(b - a for a, b in off_s)
    if reviewed:
        if idle_total < min_idle:
            raise ValueError("insufficient_idle_duration")
        check_runs = [run for run, (a, b) in zip(off, off_s) if b - a >= min_idle]
    else:
        before = sum(b - a for a, b in off_s if b <= on_s[0][0])
        after = sum(b - a for a, b in off_s if a >= on_s[-1][1])
        if min(before, after) < min_idle:
            raise ValueError("missing_neighbor_idle")
        check_runs = [(i, j) for i, j in off if j - i >= 20]

    return lo, hi, on, off, check_runs, idle_total


def _band_trace(spec, lo, hi):
    return spec.power[:, lo:hi].sum(axis=1, dtype=np.float64)


def measure(spec: Spectrum, band_hz, on_s, off_s, *, reviewed: bool = False, _trace=None) -> dict:
    """自动初选要求双侧稳定本底，人工复核按累计空闲时长检查并记录质量提醒。"""
    try:
        regions = validate_regions(spec, band_hz, on_s, off_s, reviewed=reviewed)
    except ValueError as exc:
        return _unavailable(str(exc))
    lo, hi, on, off, check_runs, idle_total = regions
    trace = _band_trace(spec, lo, hi) if _trace is None else _trace
    p_on = _mean_frames(trace, on)
    p_off = _mean_frames(trace, off)
    if not 0 < p_off < p_on or not math.isfinite(p_on):
        return _unavailable("nonpositive_signal_or_background")
    # 短空闲段仍计入总体本底和前后半段的漂移检查。
    idle = np.concatenate([trace[i:j] for i, j in off])
    levels = [part.mean() for part in np.array_split(idle, 2)]
    levels.extend(trace[i:j].mean() for i, j in check_runs)
    low, high = min(levels), max(levels)
    unstable = high > low * 10 ** (MAX_SPREAD_DB / 10)
    if unstable and not reviewed:
        return _unavailable("unstable_background")
    signal = p_on - p_off
    result = dict(status="candidate", reason="", p_on=p_on, p_off=p_off, p_signal=signal,
                  snr_db=10 * math.log10(signal / p_off))
    if reviewed:
        flags = []
        if len(off_s) == 1:
            flags.append("single_idle")
        if off_s[-1][1] <= on_s[0][0] or off_s[0][0] >= on_s[-1][1]:
            flags.append("one_sided_idle")
        elif len(off_s) > 1 and not any(off_s[0][1] <= a and b <= off_s[-1][0] for a, b in on_s):
            flags.append("same_gap_idle")
        if unstable:
            flags.append("unstable_background")
        # 总本底为正时仍可能有局部零功率，此时波动无上界。
        result.update(on_count=len(on_s), off_count=len(off_s), idle_total_ms=idle_total * 1000,
                      background_spread_db=10 * math.log10(high / low) if low > 0 else math.inf,
                      quality_flags=flags)
    return result


def _runs(mask, minimum):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(i), int(j)) for i, j in edges.reshape(-1, 2) if j - i >= minimum]


def _initial_band(power):
    # 每 8 帧、8 个频点合并，以时间分位数找反复出现的宽带活动，抑制稳定窄带杂散。
    count = len(power) // 8
    coarse = power[:count * 8].reshape(count, 8, N_FFT // 8, 8).mean(axis=(1, 3))
    low, high = np.percentile(coarse, (10, 90), axis=0)
    active = uniform_filter1d(high - 1.8 * low, 3) > 0
    active[[0, -1]] = False
    bands = _runs(binary_closing(active, np.ones(3)), 5)
    if not bands:
        return None, "no_active_band"
    bands.sort(key=lambda b: b[1] - b[0], reverse=True)
    lo, hi = bands[0]
    if len(bands) > 1 and bands[1][1] - bands[1][0] >= 0.6 * (hi - lo):
        return None, "ambiguous_bands"
    return (lo * 8, hi * 8), ""


def _refine_edges(trace, active):
    """粗分界前后各搜索两帧，用相邻两个五帧滑窗的均值差定位上升沿、下降沿。"""
    edges = np.flatnonzero(active[1:] != active[:-1]) + 1
    lengths = np.diff(np.r_[0, edges, len(trace)])
    # 同一段的两端都可能向内移动。对可用段至少保留 24 帧，其他段保留滑窗宽度。
    reserved = np.where(lengths >= 24, 24, 5)
    shifts = np.clip((lengths - reserved) // 2, 0, 2)
    means = np.convolve(trace, np.ones(5) / 5, mode="valid")
    result = active.copy()
    for i, edge in enumerate(edges):
        if min(lengths[i], lengths[i + 1]) < 5:
            continue
        direction = 1 if active[edge] else -1
        best = edge
        for point in range(edge - shifts[i], edge + shifts[i + 1] + 1):
            if direction * (means[point] - means[point - 5]) > direction * (means[best] - means[best - 5]):
                best = point
        if best < edge:
            result[best:edge] = active[edge]
        else:
            result[edge:best] = active[edge - 1]
    return result


def _activity(trace):
    smooth = uniform_filter1d(trace, 5)
    low, high = np.percentile(smooth, (10, 90))
    if high < low * 1.4:
        return [], []
    active = _refine_edges(trace, smooth > (low + high) / 2)
    # 跳变两侧各缩进两帧，避免把 STFT 跨界泄漏计入本底。
    on = [(i + 2, j - 2) for i, j in _runs(active, 24)]
    off = [(i + 2, j - 2) for i, j in _runs(~active, 24)]
    return on, off


def _average_spectrum(power, runs):
    return sum(power[i:j].sum(axis=0, dtype=np.float64) for i, j in runs) / sum(j - i for i, j in runs)


def estimate(spec: Spectrum) -> dict:
    """盲估一条稳定频带及多段活动/空闲时间，不依据类别或待评估模型分数挑选。"""
    empty = dict(band_hz=[], on_s=[], off_s=[])
    if len(spec.time_s) < 72:
        return {**empty, **_unavailable("window_too_short")}
    band, reason = _initial_band(spec.power)
    if band is None:
        return {**empty, **_unavailable(reason)}
    lo, hi = band
    trace = _band_trace(spec, lo, hi)
    on, off = _activity(trace)
    if not on or len(off) < 2:
        return {**empty, **_unavailable("insufficient_activity" if not on else "insufficient_idle")}

    # 用活动与空闲的 Welch 平均谱之差细化带边，避免高信噪比时把旁瓣当作图传。
    difference = _average_spectrum(spec.power, on) - _average_spectrum(spec.power, off)
    smooth = uniform_filter1d(difference, 9)
    level = np.median(smooth[lo:hi])
    # 先保留两侧原值，避免闭运算的默认零填充把触及 Nyquist 的信号误缩到保护带内侧。
    occupied = np.pad(smooth > level * 0.5, 4, mode="edge")
    bands = _runs(binary_closing(occupied, np.ones(9))[4:-4], 32)
    bands = [(a, b) for a, b in bands if min(hi, b) > max(lo, a)]
    if level <= 0 or len(bands) != 1:
        return {**empty, **_unavailable("ambiguous_bands")}
    lo, hi = bands[0]
    if min(lo, N_FFT - hi) * (spec.sample_rate / N_FFT) <= 100_000:
        return {**empty, **_unavailable("nyquist_guard")}
    if (lo, hi) != band:
        trace = _band_trace(spec, lo, hi)
        on, off = _activity(trace)
        if not on or len(off) < 2:
            return {**empty, **_unavailable("insufficient_activity" if not on else "insufficient_idle")}
    # 录波首尾可能截断突发，只选择两侧有空闲参照的活动段。
    on = [(i, j) for i, j in on if off[0][1] <= i and j <= off[-1][0]]
    if not on:
        return {**empty, **_unavailable("missing_neighbor_idle")}

    def seconds(runs):
        return [[i * HOP / spec.sample_rate, (j + 1) * HOP / spec.sample_rate] for i, j in runs]

    regions = dict(band_hz=spec.freq_hz[[lo, hi]].tolist(), on_s=seconds(on), off_s=seconds(off))
    return {**regions, **measure(spec, _trace=trace, **regions)}
