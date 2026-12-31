"""生成可直接用浏览器打开的图传信噪比纯人工盲审包。"""

import base64
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .snr_estimation import HOP, MAX_SPREAD_DB, MIN_IDLE_S, MIN_ON_FRAMES, N_FFT, SAMPLE_EPS, TIME_EPS
from .snr_noise import MIN_SNR_DB

VERSION = "manual_v1"
GROUP_BINS = 4
STEP_DB = 0.5


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")


def _check_id(blind_id: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", blind_id):
        raise ValueError(f"Invalid blind ID: {blind_id!r}")


def review_rules(sample_rate, n_samples):
    return dict(rate=sample_rate, length=n_samples, fft=N_FFT, hop=HOP, minOn=MIN_ON_FRAMES,
                minIdle=MIN_IDLE_S, sampleEps=SAMPLE_EPS, timeEps=TIME_EPS, maxSpread=MAX_SPREAD_DB,
                minSnr=MIN_SNR_DB, groupBins=GROUP_BINS, stepDb=STEP_DB)


def package_id(metadata, digests):
    """按盲号顺序绑定每窗实际预览文件，进程完成顺序不影响包编号。"""
    payload = json.dumps([metadata, digests], sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _preview(spec) -> dict:
    """保留全部时间帧，先在线性域合并频点，再按单窗峰值相对编码。"""
    power = np.asarray(spec.power)
    nt, nf = power.shape
    if not nt or not nf or len(spec.time_s) != nt or len(spec.freq_hz) != nf:
        raise ValueError("Invalid time/frequency grid for SNR review")
    values = np.add.reduceat(power, np.arange(0, nf, GROUP_BINS), axis=1)
    peak = float(values.max())
    # 0 专用于零功率，1–255 覆盖峰值以下 127 dB。
    positive = values > 0
    if peak:
        np.log10(values, out=values, where=positive)
        values -= np.log10(peak)
        values *= 10 / STEP_DB
        np.rint(values, out=values)
        values += 255
        np.clip(values, 1, 255, out=values)
        values[~positive] = 0
    return dict(peak=peak, power=base64.b64encode(values.astype(np.uint8)).decode("ascii"))


def write_review_sample(public_dir: Path, blind_id: str, spec) -> str:
    """每窗一个本地脚本，避免 file:// 跨域读取限制。"""
    _check_id(blind_id)
    samples = public_dir / "samples"
    samples.mkdir(parents=True, exist_ok=True)
    payload = _json(dict(id=blind_id, **_preview(spec)))
    content = f"readSample({payload});\n".encode()
    (samples / f"{blind_id}.js").write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def write_review_page(public_dir: Path, blind_ids: list[str], package_id: str, rules: dict) -> None:
    """列表页只保存盲号，切换时按需载入当前窗，按审核包隔离本地进度。"""
    for blind_id in blind_ids:
        _check_id(blind_id)
    if len(set(blind_ids)) != len(blind_ids):
        raise ValueError("Duplicate blind IDs")
    template = Path(__file__).with_name("snr_review.html").read_text(encoding="utf-8")
    config = dict(version=VERSION, package=package_id, ids=blind_ids, rules=rules)
    page = template.replace("__REVIEW_PACKAGE__", _json(config))
    public_dir.mkdir(parents=True, exist_ok=True)
    (public_dir / "review.html").write_text(page, encoding="utf-8")
