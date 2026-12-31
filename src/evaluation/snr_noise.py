"""按整窗功率比或活动段带内 SNR 定标，始终向全窗 IQ 注入复白噪声。"""

import math

import numpy as np

from .snr_estimation import selected_band_power

TARGETS = (-15, -10, -5, 0)
MIN_SNR_DB = max(TARGETS)
MAX_POWER_ERROR_DB = 0.1
RATIOS = tuple(range(-20, 21, 5))


def _total_power(iq):
    return float(np.einsum("ij,ij->", iq, iq, dtype=np.float64) / iq.shape[1])


def group_sweep(iqs, levels, seeds, *, record=None, sample_rate=None):
    """同一正例及其配对窗共享标准噪声和缩放，各窗独立回测实际注噪功率。"""
    if not iqs or (record is None and len(iqs) != 1):
        raise ValueError("Expected one window or a matched SNR group")
    for iq in iqs:
        if (iq.ndim != 2 or iq.shape[0] != 2 or not iq.shape[1] or iq.dtype != np.float32
                or iq.shape != iqs[0].shape):
            raise ValueError("iq must be float32 with shape [2, N]")
    if record is None:
        # R 使用整窗总功率作为基准，包括原始本底。
        reference, background = _total_power(iq), 0.0
        power = _total_power
    else:
        reference, background = float(record["p_signal"]), float(record["p_off"])
        if not (math.isfinite(reference) and math.isfinite(background) and reference > 0 and background > 0):
            raise ValueError("Invalid signal or background power")
        original = 10 * math.log10(reference / background)

        def power(noise):
            return selected_band_power(noise, sample_rate, record["band_hz"], record["on_s"])

    levels = tuple(levels)
    for repeat, seed in enumerate(seeds, 1):
        noise = None
        for db in levels:
            if record is not None:
                if math.isclose(db, original, rel_tol=0, abs_tol=1e-12):
                    for index, iq in enumerate(iqs):
                        yield index, repeat, seed, db, iq.copy(), None
                    continue
                if db > original:
                    raise ValueError("Target SNR exceeds original SNR")
            requested = reference * 10 ** (-db / 10) - background
            if not math.isfinite(requested) or requested <= 0:
                raise ValueError("Additional noise power must be finite and positive")
            if noise is None:
                noise = np.random.default_rng(seed).standard_normal(iq.shape, dtype=np.float32)
                unit = power(noise)
            scale = np.float32(math.sqrt(requested / unit))
            for index, iq in enumerate(iqs):
                noisy = noise * scale
                noisy += iq
                # 必须回测 y-x，包含每个窗各自的 float32 舍入误差。
                realized = power(noisy - iq)
                if not math.isfinite(realized) or realized <= 0:
                    raise ValueError("Added noise cannot be represented in float32")
                yield index, repeat, seed, db, noisy, 10 * math.log10(realized / requested)
                del noisy


def noise_sweep(iq, levels, seed, *, record=None, sample_rate=None):
    """单窗、单次重复的逐档注噪。"""
    for _, _, _, db, noisy, error in group_sweep([iq], levels, [seed], record=record, sample_rate=sample_rate):
        yield db, noisy, error
        del noisy


def add_ratio(iq: np.ndarray, ratio_db: float, seed: int) -> tuple[np.ndarray, float]:
    """指定整窗录波与新增噪声功率比 R。"""
    _, noisy, error = next(noise_sweep(iq, [ratio_db], seed))
    return noisy, error


def add_snr(iq: np.ndarray, sample_rate: float, record: dict, target_db: float,
            seed: int) -> tuple[np.ndarray, float | None]:
    """复用注噪前的带宽和活动区间。仅靠加噪无法达到高于原始值的目标。"""
    _, noisy, error = next(noise_sweep(iq, [target_db], seed, record=record, sample_rate=sample_rate))
    return noisy, error
