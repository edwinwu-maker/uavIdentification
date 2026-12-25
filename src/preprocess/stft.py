"""STFT 计算与特征预处理工具。"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.data.drone_rfa_io import DEFAULT_SAMPLE_RATE
from src.preprocess.normalization import normalize_zscore

# 声明模块的公开接口
__all__ = [
    "DEFAULT_SAMPLE_RATE",
    "DEFAULT_SAMPLE_LENGTH",
    "DEFAULT_N_FFT",
    "DEFAULT_WIN_LENGTH",
    "DEFAULT_HOP_LENGTH",
    "DEFAULT_OUTPUT_FREQ_BINS",
    "DEFAULT_OUTPUT_TIME_BINS",
    "stft_source_time_bins",
    "compute_stft",
    "clip_scale_and_pool_stft",
]

DEFAULT_SAMPLE_LENGTH = 10_000_000
DEFAULT_N_FFT = 2048
DEFAULT_WIN_LENGTH = 2048
DEFAULT_HOP_LENGTH = 1024
DEFAULT_OUTPUT_FREQ_BINS = 1024
DEFAULT_OUTPUT_TIME_BINS = 1024

_WINDOW: torch.Tensor | None = None
_WINDOW_DEVICE: str | None = None


def _get_window(device: str, win_length: int) -> torch.Tensor:
    """获取并缓存指定设备与长度的周期 Hann 窗。"""
    global _WINDOW, _WINDOW_DEVICE
    if _WINDOW is None or _WINDOW_DEVICE != device or _WINDOW.numel() != win_length:
        _WINDOW = torch.hann_window(
            win_length, periodic=True, device=device, dtype=torch.get_default_dtype()
        )
        _WINDOW_DEVICE = device
    return _WINDOW


def stft_source_time_bins(
    sample_length: int, n_fft: int = DEFAULT_N_FFT, hop_length: int = DEFAULT_HOP_LENGTH,
) -> int:
    """torch.stft 使用 center=True 时，两端各填充 n_fft // 2 个点。"""
    return (sample_length + 2 * (n_fft // 2) - n_fft) // hop_length + 1


def compute_stft(
    iq_batch: torch.Tensor,
    device: str = "cpu",
    *,
    n_fft: int = 1024,
    win_length: int = 1024,
    hop_length: int | None = None,
    output_freq_bins: int | None = None,
    output_time_bins: int | None = None,
    cpu_output: bool = False,
) -> torch.Tensor:
    """
    iq_batch: (B, 1, L) complex64
    device:  torch device string, e.g. "cpu", "cuda:0", "mps"
    cpu_output: 预计算写盘时直接返回 CPU 张量。
    returns: torch.Tensor with shape (B, 1, output_freq_bins, output_time_bins), float32,
             z-score normalized per channel
    B: batch size, 1: selected RF channel, output_freq_bins: freq bins, output_time_bins: time bins
    """
    if not isinstance(iq_batch, torch.Tensor):
        raise TypeError("iq_batch must be a torch.Tensor")

    B, C, L = iq_batch.shape
    if C != 1:
        raise ValueError(f"iq_batch must have exactly one RF channel, got shape {tuple(iq_batch.shape)}")
    if hop_length is not None and hop_length <= 0:
        raise ValueError("hop_length must be positive")
    hop_length = hop_length or win_length // 2
    out_f = n_fft if output_freq_bins is None else output_freq_bins
    if not 1 <= out_f <= n_fft:
        raise ValueError(f"output_freq_bins must be in [1, {n_fft}], got {out_f}")
    window = _get_window(device, win_length)
    with torch.no_grad():
        sig = iq_batch.reshape(B * C, L).to(device=device, dtype=torch.complex64)
        Zxx = torch.stft(
            sig,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            return_complex=True,
            center=True,
        )
        # 半谱边界与池化分组对齐时，只需移动池化后的实数小图。
        late_shift = out_f < n_fft and out_f % 2 == 0 and n_fft % out_f == 0
        if not late_shift:
            Zxx = torch.fft.fftshift(Zxx, dim=1)
        # MPS STFT 的频率维连续，按物理顺序做逐点计算，避免 CPU 池化隐式转置大图。
        time_first = late_shift and Zxx.device.type == "mps"
        Zxx_db = (Zxx.transpose(1, 2) if time_first else Zxx).abs()
        del Zxx
        Zxx_db.add_(torch.finfo(torch.float32).eps).log10_().mul_(20.0)
        if time_first:
            Zxx_db = Zxx_db.transpose(1, 2).contiguous()
        if n_fft > 4:
            # Nyquist 杂散在移位后位于 0、1、-1，延迟移位时对应半谱边界。
            edge = n_fft // 2 if late_shift else 0
            Zxx_db[:, edge:edge + 2, :] = Zxx_db[:, edge + 2:edge + 3, :]
            Zxx_db[:, edge - 1, :] = Zxx_db[:, edge - 2, :]
        source_time_bins = Zxx_db.shape[-1]
        target_time_bins = source_time_bins if output_time_bins is None else output_time_bins
        if not 1 <= target_time_bins <= source_time_bins:
            raise ValueError(f"output_time_bins must be in [1, {source_time_bins}], got {target_time_bins}")
        if out_f != n_fft or target_time_bins != Zxx_db.shape[-1]:
            # MPS 不支持非整除的自适应池化，保留 CPU 原始分桶规则。
            if Zxx_db.device.type == "mps" and (n_fft % out_f or Zxx_db.shape[-1] % target_time_bins):
                Zxx_db = Zxx_db.cpu()
            # 先在 dB 域规整尺寸，再做每通道归一化，避免池化改变归一化统计。
            Zxx_db = F.adaptive_avg_pool2d(
                Zxx_db.unsqueeze(1),
                output_size=(out_f, target_time_bins),
            ).squeeze(1)
        if late_shift:
            Zxx_db = torch.fft.fftshift(Zxx_db, dim=1)
        Zxx_norm = normalize_zscore(Zxx_db.reshape(B, C, out_f, target_time_bins))
    return Zxx_norm.to("cpu" if cpu_output else device)


def clip_scale_and_pool_stft(
    stft: torch.Tensor,
    output_size: int | tuple[int, int] = 256,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """单张或批量 z-score STFT 截断缩放后保持原尺寸或下采样，尺寸为正方形边长或 (频率, 时间)。"""
    if stft.ndim not in (3, 4) or stft.shape[-3] != 1:
        raise ValueError(
            f"Expected STFT with shape (1, H, W) or (B, 1, H, W), got {tuple(stft.shape)}"
        )
    out_f, out_t = (output_size, output_size) if isinstance(output_size, int) else output_size
    src_f, src_t = stft.shape[-2:]
    if out_f <= 0 or out_t <= 0:
        raise ValueError(f"STFT output size must be positive, got {(out_f, out_t)}")
    if src_f < out_f or src_t < out_t:
        raise ValueError(f"STFT upsampling is not supported: {(src_f, src_t)} -> {(out_f, out_t)}")
    if not torch.isfinite(stft).all():
        raise ValueError("STFT contains non-finite values")
    # 转为 float32，将 z-score 值截断到 [-5, 5] 并缩放至 [-1, 1]，限制极端值影响。
    if inplace and stft.dtype == torch.float32:
        stft = stft.clamp_(-5.0, 5.0).div_(5.0)
    else:
        stft = stft.to(dtype=torch.float32).clamp(-5.0, 5.0).div_(5.0)
    if src_f == out_f and src_t == out_t:
        return stft
    if src_f % out_f == 0 and src_t % out_t == 0:
        kh, kw = src_f // out_f, src_t // out_t
        return F.avg_pool2d(stft, kernel_size=(kh, kw), stride=(kh, kw))
    return F.adaptive_avg_pool2d(stft, (out_f, out_t))
