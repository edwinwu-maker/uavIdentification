"""监督分类与 STFT DeepCluster 使用的两个独立网络。"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

from src.data.labels import RESEARCH_LABELS

NUM_CLASSES = len(RESEARCH_LABELS)


class DroneRFaResNet18(nn.Module):
    """ResNet-18 adapted for DroneRFa single-channel input (SCF / STFT).

    Input: (B, 1, H, W) — feature map from the selected RF channel.
    Output: (B, num_classes) — 默认 17 类：背景与 16 类无人机。
    """

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.model = resnet18(weights=None)

        # Replace first conv: 3-channel RGB → single-channel feature
        self.model.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        
        # 按当前研究类别数设置分类层。
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


class _AsymmetricStem(nn.Module):
    """在完整时频网格上分别沿频率轴和时间轴提取局部特征。"""

    def __init__(self, in_channels: int) -> None:
        super().__init__()
        # 输入为 (B, C, F, T)，卷积核的第一维对应频率。
        self.freq_conv = nn.Conv2d(in_channels, 16, kernel_size=(7, 3), padding=(3, 1), bias=False)
        self.time_conv = nn.Conv2d(in_channels, 16, kernel_size=(3, 7), padding=(1, 3), bias=False)
        self.fuse = nn.Sequential(
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
        )

    def _branch_fuse(
        self,
        feat: torch.Tensor,
        bn: nn.BatchNorm2d,
        ch_slice: slice,
        bn_training: bool,
        exp_avg: float,
    ) -> torch.Tensor:
        running_mean = None if bn.running_mean is None or (bn.training and not bn.track_running_stats) else bn.running_mean[ch_slice]
        running_var = None if bn.running_var is None or (bn.training and not bn.track_running_stats) else bn.running_var[ch_slice]
        weight = None if bn.weight is None else bn.weight[ch_slice]
        bias = None if bn.bias is None else bn.bias[ch_slice]
        normed = F.batch_norm(feat, running_mean, running_var, weight, bias, bn_training, exp_avg, bn.eps)
        # ReLU 与 MaxPool2d 严格可交换且 BN 通道独立：先在单分支降采样后再 ReLU 与拼接，
        # 可消除 512x512 全分辨率 cat 拷贝并把 ReLU 流量降为 1/4，同时保持前反向数值与 state_dict 完全一致。
        return F.relu_(F.max_pool2d(normed, 2, stride=2))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        bn = self.fuse[0]
        assert isinstance(bn, nn.BatchNorm2d)
        if bn.training and bn.track_running_stats:
            if bn.num_batches_tracked is not None:
                bn.num_batches_tracked.add_(1)
                exp_avg = 1.0 / float(bn.num_batches_tracked) if bn.momentum is None else bn.momentum
            else:
                exp_avg = 0.0 if bn.momentum is None else bn.momentum
        else:
            exp_avg = 0.0 if bn.momentum is None else bn.momentum
        bn_training = bn.training or (bn.running_mean is None and bn.running_var is None)

        freq = self._branch_fuse(self.freq_conv(inputs), bn, slice(0, 16), bn_training, exp_avg)
        time = self._branch_fuse(self.time_conv(inputs), bn, slice(16, 32), bn_training, exp_avg)
        return torch.cat((freq, time), dim=1)


class _SubbandProjection(nn.Module):
    """按频率划分 8 个子带，每带汇聚均值和最大值，输出 (B, 128, 8)。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.projection = nn.Conv1d(2 * channels, 128, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(1, 128)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(features, (8, 1))
        peak = F.adaptive_max_pool2d(features, (8, 1))
        bands = torch.cat((avg, peak), dim=1).squeeze(-1)
        return self.norm(self.projection(bands))


class _ModulationEncoder(nn.Module):
    """沿时间轴提取调制谱，与 STFT 主干按频率子带对齐。"""

    def __init__(self, tau: float) -> None:
        super().__init__()
        self.tau = tau
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=(3, 5), stride=(2, 1), padding=(1, 2), bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=(1, 3), stride=(1, 2), padding=(0, 1), bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.subbands = _SubbandProjection(128)

    def _modulation_spectrum(self, inputs: torch.Tensor) -> torch.Tensor:
        # 仅压缩频率轴，保留原时间序列。AMP 下仍用 FP32 计算 FFT 和相对幅度。
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            x = F.avg_pool2d(inputs.float(), kernel_size=(inputs.shape[-2] // 64, 1))
            x = x - x.mean(dim=-1, keepdim=True)
            # 去掉直流项，取前 128 个非零频点。
            magnitude = torch.fft.rfft(x, dim=-1, norm="ortho").abs()[..., 1:129]
            scale = torch.sqrt(magnitude.square().mean(dim=-1, keepdim=True) + self.tau ** 2)
            return torch.cat((torch.log1p(magnitude), torch.log1p(magnitude / scale)), dim=1)

    def forward_spectrum(self, spectrum: torch.Tensor) -> torch.Tensor:
        return self.subbands(self.encoder(spectrum))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.forward_spectrum(self._modulation_spectrum(inputs))


class _SubbandMILHead(nn.Module):
    """融合对齐的子带特征，输出 320 维全局与粗频段描述。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.coarse = nn.Sequential(nn.Conv1d(128, 16, kernel_size=1), nn.AdaptiveAvgPool1d(4))
        self.fusion = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )

    def forward(self, bands: torch.Tensor) -> torch.Tensor:
        bands = self.fusion(bands)
        # 最大值与均值汇总各带响应，另保留 4 个粗频段的位置特征。
        coarse = self.coarse(bands).flatten(1)
        return torch.cat((bands.amax(dim=-1), bands.mean(dim=-1), coarse), dim=1)


class StftCNN(nn.Module):
    """D2_D3 v1：单通道 STFT 主干与时间调制谱逐子带融合。"""

    input_size = (512, 512)

    def __init__(self, latent_dim: int = 128, *, mod_tau: float = 0.15) -> None:
        super().__init__()
        if not math.isfinite(mod_tau) or mod_tau <= 0:
            raise ValueError("mod_tau must be finite and positive")
        self.latent_dim = latent_dim
        self.mod_tau = mod_tau

        # 保持 v1 的构造和初始化顺序，确保相同种子产生相同权重。
        stem = _AsymmetricStem(1)
        channels = (32, 64, 128, 256, 256)
        self.encoder_conv = nn.Sequential(stem)
        for in_ch, out_channels in zip(channels[:-1], channels[1:]):
            self.encoder_conv.append(nn.Sequential(
                nn.Conv2d(in_ch, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ))

        for module in self.encoder_conv.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")

        self.subbands = _SubbandProjection(256)
        self.encoder_fc = nn.Linear(128 + 128 + 16 * 4, latent_dim)
        self.mil_head = _SubbandMILHead(256)
        self.modulation = _ModulationEncoder(mod_tau)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        mod_spectrum: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs.shape[1:] != (1, *self.input_size):
            raise ValueError(f"Expected STFT shape (B, 1, 512, 512), got {tuple(inputs.shape)}")
        bands = self.subbands(self.encoder_conv(inputs))
        mod_bands = (
            self.modulation(inputs)
            if mod_spectrum is None
            else self.modulation.forward_spectrum(mod_spectrum)
        )
        bands = torch.cat((bands, mod_bands), dim=1)
        return self.encoder_fc(self.mil_head(bands))
