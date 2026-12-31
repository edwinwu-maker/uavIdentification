"""已知分量的合成 IQ 回归。真值只用于定标和计分，不参与自动选区。"""

import math

import numpy as np
from scipy.fft import fft, fftfreq, ifft

from src.utils.files import write_csv, write_json
from .snr_estimation import band_power, estimate, measure, spectrum
from .snr_noise import MAX_POWER_ERROR_DB, RATIOS, TARGETS, noise_sweep

RATE = 100_000_000


def synthetic_window(rng, snr_db, scene="burst"):
    """构造随机频带、时长与间隔的宽带突发，返回混合 IQ 和独立的分量真值。"""
    n = 524288
    width = rng.uniform(5e6, 24e6)
    center = rng.uniform(-33e6, 33e6)
    band = [center - width / 2, center + width / 2]
    edges = np.rint(n * rng.uniform([.09, .29, .51, .74], [.17, .43, .61, .91])).astype(int)
    a, b, c, d = edges
    intervals = [(a, b), (c, d)]
    on = [[i / RATE, j / RATE] for i, j in intervals]
    off = [[0, a / RATE], [b / RATE, c / RATE], [d / RATE, n / RATE]]
    noise = rng.standard_normal((2, n), dtype=np.float32)
    if scene == "drift":
        noise[:, n // 2:] *= 2
    freq = fftfreq(n, 1 / RATE)
    mask = (freq >= band[0]) & (freq < band[1])

    def source():
        raw = rng.standard_normal((2, n), dtype=np.float32)
        signal = ifft(fft(raw[0] + 1j * raw[1]) * mask)
        return np.stack((signal.real, signal.imag))

    signal = source()
    if scene != "continuous":
        signal[:, :a] = 0
        signal[:, b:c] = 0
        signal[:, d:] = 0
    pn = band_power(spectrum(noise, RATE), band, on)
    ps = band_power(spectrum(signal, RATE), band, on)
    signal *= np.sqrt(pn * 10 ** (snr_db / 10) / ps)
    if scene == "overlap":
        # 同频干扰只与目标部分重叠，不能把其功率计入图传真值。
        other = source()
        noise[:, (a + b) // 2:c] += other[:, (a + b) // 2:c] * 2
    if scene == "noise_only":
        signal.fill(0)
    return signal + noise, signal, noise, dict(band_hz=band, on_s=on, off_s=off)


def _error_quantile(errors, fraction):
    # 不可估项按无穷大计入排序，不能靠丢弃困难样本通过验收。
    value = sorted(errors)[math.ceil(len(errors) * fraction) - 1]
    return value if math.isfinite(value) else None


def validate(output, seed=42, trials=20):
    rng = np.random.default_rng(seed)
    rows, groups, injection = [], [], []
    for db in (0, 5, 10, 20):
        errors = []
        for i in range(trials):
            iq, signal, noise, regions = synthetic_window(rng, db)
            spec = spectrum(iq, RATE)
            auto = estimate(spec)
            known = measure(spec, **regions)
            if known["status"] != "candidate":
                raise ValueError(f"Invalid known reference: {known}")
            ok = auto["status"] == "candidate"
            error = auto["snr_db"] - db if ok else None
            errors.append(abs(error) if ok else math.inf)
            rows.append(dict(scene="burst", true_db=db, trial=i, estimate_db=auto.get("snr_db"),
                             error_db=error, known_mask_db=known["snr_db"], status=auto["status"],
                             reason=auto.get("reason")))
            if i == 0:
                # 用已知功率隔离注噪误差。总 SNR 另含有限长度的噪声互相关项。
                pn = band_power(spectrum(noise, RATE), regions["band_hz"], regions["on_s"])
                ps = pn * 10 ** (db / 10)
                rec = dict(regions, p_signal=ps, p_off=pn, p_on=ps+pn, snr_db=db)
                for target, y, err in noise_sweep(iq, TARGETS, seed + db, record=rec, sample_rate=RATE):
                    if target == db and not np.array_equal(iq, y):
                        raise ValueError("Zero additional power must preserve IQ")
                    actual = band_power(spectrum(y - signal, RATE), regions["band_hz"], regions["on_s"])
                    injection.append(dict(kind="snr", original_db=db, target_db=target, power_error_db=err,
                                          achieved_db=10 * math.log10(ps / actual)))
        med, p90 = (_error_quantile(errors, p) for p in (.5, .9))
        success = sum(math.isfinite(x) for x in errors)
        groups.append(dict(true_db=db, trials=trials, estimated=success, median_abs_db=med, p90_abs_db=p90,
                           passed=success >= .9*trials and med is not None and med <= 1
                           and p90 is not None and p90 <= 2))
    for ratio, _, err in noise_sweep(iq, RATIOS, seed):
        injection.append(dict(kind="ratio", original_db=db, target_db=ratio, power_error_db=err,
                              achieved_db=None))

    # 这些压力场景用于暴露误接受，不能从能量变化判断干扰的发射源。
    stress = {}
    for scene in ("noise_only", "continuous", "drift", "overlap"):
        candidates = 0
        for i in range(5):
            iq, _, _, _ = synthetic_window(rng, 5, scene)
            auto = estimate(spectrum(iq, RATE))
            candidates += auto["status"] == "candidate"
            rows.append(dict(scene=scene, true_db=None, trial=i, estimate_db=auto.get("snr_db"),
                             error_db=None, known_mask_db=None, status=auto["status"], reason=auto.get("reason")))
        stress[scene] = dict(trials=5, candidates=candidates)

    worst = max(abs(x["power_error_db"]) for x in injection if x["power_error_db"] is not None)
    report = dict(seed=seed, estimates=groups, stress=stress, max_power_error_db=worst,
                  passed=all(g["passed"] for g in groups) and worst <= MAX_POWER_ERROR_DB)
    write_csv(output / "estimates.csv", rows, rows[0].keys())
    write_csv(output / "injections.csv", injection, injection[0].keys())
    write_json(output / "validation.json", report)
    return report
