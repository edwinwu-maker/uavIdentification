"""图传检测训练集的在线 IQ 增强。仅处理 DataLoader 组批后的实数 I/Q 双行张量。"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class IQAugmentationConfig:
    """
    各算子概率以通过整体概率筛选为前提，设为 0 可单独关闭。

    调用流程:
    IQAugmentationConfig(...)
          ↓
      __init__()       自动生成，完成参数赋值
          ↓
    __post_init__()    自动调用，检查参数合法性
          ↓
    合法 → 创建成功
    非法 → 抛出 ValueError
    """

    probability: float = 0.8                            # 每条样本进入增强流程的概率

    time_roll_probability: float = 0.5                  # I、Q 同步循环平移的概率
    max_roll_ms: float = 10.0                           # 正反向循环平移的最大时长（ms）

    inversion_probability: float = 0.3                  # 频谱镜像的概率（I 不变，Q 取反）

    frequency_shift_probability: float = 0.5            # 触发随机频移的概率
    shift_mhz: tuple[int, int] = (1, 5)                 # 频移绝对值范围（整数 MHz，正负等概率）
    nyquist_guard_hz: float = 100_000.0                 # Nyquist 频点两侧各自的保护带宽（Hz）
    max_edge_power_ratio: float = 0.01                  # 允许越界的功率占清除杂散后总功率的最大比例
    max_shift_attempts: int = 3                         # 频移候选最大尝试次数，全部失败则跳过频移

    awgn_probability: float = 0.5                       # 添加高斯白噪声的概率
    awgn_ratio_db: tuple[float, float] = (10.0, 20.0)   # 录波总功率与新增噪声功率之比的采样范围（dB）

    def __post_init__(self):
        """
        __post_init__ 是 Python dataclass 提供的初始化后处理方法，主要负责检查配置参数是否合法。
        """
        for name in (
            "probability", "time_roll_probability", "inversion_probability",
            "frequency_shift_probability", "awgn_probability", "max_edge_power_ratio",
        ):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

        for name in ("max_roll_ms", "nyquist_guard_hz"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
            
        low, high = self.shift_mhz
        if not (isinstance(low, int) and isinstance(high, int) and 1 <= low <= high):
            raise ValueError("shift_mhz must be an ordered pair of positive integers")
        if not isinstance(self.max_shift_attempts, int) or self.max_shift_attempts < 1:
            raise ValueError("max_shift_attempts must be a positive integer")
        low, high = self.awgn_ratio_db
        if not (math.isfinite(low) and math.isfinite(high) and low <= high):
            raise ValueError("awgn_ratio_db must be an ordered pair of finite values")


def _random_time_roll(iq: torch.Tensor, limit: int, generator: torch.Generator) -> None:
    """对 IQ 信号进行随机时间循环平移"""
    shift = torch.randint(-limit, limit + 1, (), device=generator.device, generator=generator).item()
    if shift:
        iq.copy_(iq.roll(shift, dims=-1))


def _spectral_inversion(iq: torch.Tensor) -> None:
    """对 IQ 信号进行频谱镜像"""
    iq[1].neg_()


def _modulate(signal: torch.Tensor, shift_hz: int, sample_rate: int) -> None:
    # 100 MS/s 下整数 MHz 的复指数至多 100 点一周期。整周期广播，尾段沿用同一相位表。
    period = sample_rate // math.gcd(sample_rate, shift_hz)
    n = signal.numel()
    indices = torch.arange(min(period, n), device=signal.device)
    phase = (indices * shift_hz % sample_rate).float().mul_(math.tau / sample_rate)
    phasor = torch.complex(phase.cos(), phase.sin())
    end = n - n % period
    if end:
        signal[:end].view(-1, period).mul_(phasor)
    if end < n:
        signal[end:].mul_(phasor[:n - end])


def _protected_frequency_shift(
    iq: torch.Tensor, sample_rate: int, candidates_hz: list[int], config: IQAugmentationConfig,
) -> None:
    """同一窗只做一次正向 FFT。所有候选被拒时，保留进入本算子前的 IQ。"""
    n = iq.shape[-1]
    spectrum = torch.fft.fft(torch.complex(iq[0], iq[1]))
    # 未 fftshift 的频谱中，正、负带边在 N/2 处相接。按已知位置同时去除固定杂散和两侧邻域。
    guard = config.nyquist_guard_hz * n / sample_rate
    spectrum[math.ceil(n / 2 - guard):math.floor(n / 2 + guard) + 1] = 0
    power = spectrum.abs().square_()
    threshold = power.sum() * config.max_edge_power_ratio
    split = (n + 1) // 2
    edges = []
    for shift in candidates_hz:
        # 基带为 [-Fs/2, Fs/2)，正移检查右带边，负移检查左带边。
        boundary = math.ceil(n / 2 - shift * n / sample_rate)
        edges.append(slice(min(split, boundary), max(split, boundary)))
    accepted = (torch.stack([power[edge].sum() for edge in edges]) <= threshold).tolist()
    del power
    for shift, edge, valid in zip(candidates_hz, edges, accepted):
        if valid:
            # 搬移前清零将越界的频点，避免循环折返至另一侧。
            spectrum[edge] = 0
            signal = torch.fft.ifft(spectrum)
            _modulate(signal, shift, sample_rate)
            iq.copy_(torch.view_as_real(signal).T)
            return


def _random_frequency_shift(
    iq: torch.Tensor, sample_rate: int, config: IQAugmentationConfig, generator: torch.Generator,
) -> None:
    low, high = config.shift_mhz
    draws = torch.randint(
        2 * (high - low + 1), (config.max_shift_attempts,), device=generator.device, generator=generator,
    )
    candidates = [(low + k // 2) * (1 if k % 2 else -1) * 1_000_000 for k in draws.tolist()]
    _protected_frequency_shift(iq, sample_rate, candidates, config)


def _random_awgn(iq: torch.Tensor, ratio_db: tuple[float, float], generator: torch.Generator) -> None:
    # 两行一起取均值即为整窗复功率的一半。R 是录波与新增噪声的功率比。
    ratio = torch.empty((), device=generator.device).uniform_(*ratio_db, generator=generator)
    sigma = (iq.square().mean() * torch.pow(10.0, ratio.to(iq.device) / -10)).sqrt()
    noise = torch.randn(iq.shape, dtype=iq.dtype, device=generator.device, generator=generator)
    iq.add_(noise.to(iq.device).mul_(sigma))


@torch.no_grad()
def augment_iq_batch(
    iq: torch.Tensor, *, sample_rate: float, config: IQAugmentationConfig, generator: torch.Generator,
) -> torch.Tensor:
    """仅在训练循环调用，输入输出均为 [B, 2, N] float32。独立的 generator 跨批次、跨轮次复用。"""
    if iq.ndim != 3 or iq.shape[1] != 2 or iq.shape[2] == 0:
        raise ValueError("iq must have shape [B, 2, N] with N > 0")
    if iq.dtype != torch.float32:
        raise TypeError("iq must be float32")
    if not math.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("sample_rate must be finite and positive")
    iq = iq.detach() if iq.requires_grad else iq
    if not config.probability or not any((
        config.time_roll_probability, config.inversion_probability,
        config.frequency_shift_probability, config.awgn_probability,
    )):
        return iq
    if config.frequency_shift_probability:
        if int(sample_rate) != sample_rate:
            raise ValueError("frequency shift requires an integer sample_rate in Hz")
        if max(config.shift_mhz[1] * 1_000_000, config.nyquist_guard_hz) >= sample_rate / 2:
            raise ValueError("frequency shift and Nyquist guard must be below half the sample rate")

    # 一次抽取整批开关。只在有算子触发时复制输入，逐窗处理以限制千万点 FFT 的临时内存。
    gates = torch.rand((len(iq), 5), device=generator.device, generator=generator).tolist()
    limit = math.floor(sample_rate * config.max_roll_ms / 1000)
    output = iq
    for i, (overall, roll, invert, shift, noise) in enumerate(gates):
        if overall >= config.probability:
            continue
        do_roll = roll < config.time_roll_probability and limit > 0
        do_invert = invert < config.inversion_probability
        do_shift = shift < config.frequency_shift_probability
        do_noise = noise < config.awgn_probability
        if not (do_roll or do_invert or do_shift or do_noise):
            continue
        if output is iq:
            output = iq.clone()
        sample = output[i]
        if do_roll:
            _random_time_roll(sample, limit, generator)
        if do_invert:
            _spectral_inversion(sample)
        if do_shift:
            _random_frequency_shift(sample, int(sample_rate), config, generator)
        if do_noise:
            _random_awgn(sample, config.awgn_ratio_db, generator)
    return output
