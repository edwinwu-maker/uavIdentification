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

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.fuse(torch.cat((self.freq_conv(inputs), self.time_conv(inputs)), dim=1))


class _SubbandProjection(nn.Module):
    """按频率划分 8 个子带并投影为 (B, 128, 8)；可选拼接最大值以保留离散谱峰。"""

    def __init__(self, channels: int, include_max: bool = False, *, temporal_topk: float | None = None) -> None:
        super().__init__()
        self.include_max = include_max
        self.temporal_topk = temporal_topk
        in_channels = 2 * channels if include_max else channels
        self.projection = nn.Conv1d(in_channels, 128, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(1, 128)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        avg = F.adaptive_avg_pool2d(features, (8, 1))
        if self.include_max:
            if self.temporal_topk is not None:
                # 先保留各时刻的子带频率峰值，再按比例取时间轴 Top-K 均值，减弱孤立突发。
                time_bins = features.shape[-1]
                peak = F.adaptive_max_pool2d(features, (8, time_bins))
                k = max(1, round(time_bins * self.temporal_topk))
                peak = peak.topk(k, dim=-1).values.mean(dim=-1, keepdim=True)
            else:
                peak = F.adaptive_max_pool2d(features, (8, 1))
            bands = torch.cat((avg, peak), dim=1).squeeze(-1)
        else:
            bands = avg.squeeze(-1)
        return self.norm(self.projection(bands))


class _ModulationEncoder(nn.Module):
    """沿时间轴提取调制谱，与 STFT 主干按频率子带对齐。"""

    def __init__(self, tau: float, *, use_consistency: bool = False) -> None:
        super().__init__()
        self.tau = tau
        self.use_consistency = use_consistency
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
        self.subbands = _SubbandProjection(128, include_max=True)

    @staticmethod
    def _magnitude_and_harmonic(x: torch.Tensor, n_fft: int) -> tuple[torch.Tensor, torch.Tensor]:
        # 每个窗口独立去均值，半窗补零到全长，使前 128 个非零频点与全窗对齐。
        x = x - x.mean(dim=-1, keepdim=True)
        magnitude = torch.fft.rfft(x, n=n_fft, dim=-1, norm="ortho").abs()[..., 1:129]
        # 扣减局部 9-bin 平滑基线以抑制宽带短突发；不计 padding 避免边缘伪峰。
        local_bg = F.avg_pool2d(
            magnitude, kernel_size=(1, 9), stride=1, padding=(0, 4), count_include_pad=False
        )
        return magnitude, F.relu(magnitude - local_bg)

    def _consistency_weight(self, x: torch.Tensor) -> torch.Tensor:
        # 两组切分相差四分之一窗，降低局部突发恰好跨越切分边界的影响。
        time_bins = x.shape[-1]
        shifted = x.roll(time_bins // 4, dims=-1)
        windows = torch.cat((*x.chunk(2, dim=-1), *shifted.chunk(2, dim=-1)), dim=1)
        _, harmonic = self._magnitude_and_harmonic(windows, time_bins)
        # 逐射频行比较同一组的前后半窗，再对两组取均值，两个调制通道共享权重。
        similarity = F.cosine_similarity(harmonic[:, 0::2], harmonic[:, 1::2], dim=-1, eps=1e-6)
        return 0.75 + 0.25 * similarity.clamp(0, 1).mean(dim=1, keepdim=True).unsqueeze(-1)

    def _modulation_spectrum(self, inputs: torch.Tensor) -> torch.Tensor:
        # 仅压缩频率轴，保留原时间序列。AMP 下仍用 FP32 计算 FFT 和相对幅度。
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            x = F.avg_pool2d(inputs.float(), kernel_size=(inputs.shape[-2] // 64, 1))
            magnitude, harmonic = self._magnitude_and_harmonic(x, x.shape[-1])
            scale = torch.sqrt(magnitude.square().mean(dim=-1, keepdim=True) + self.tau ** 2)
            spectrum = torch.cat((torch.log1p(harmonic), torch.log1p(harmonic / scale)), dim=1)
            if self.use_consistency:
                spectrum = spectrum * self._consistency_weight(x)
            return spectrum

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.subbands(self.encoder(self._modulation_spectrum(inputs)))


class _SubbandMILHead(nn.Module):
    """融合对齐的子带特征，输出 320 维全局与粗频段描述。"""

    def __init__(self, channels: int, *, use_gate: bool = True) -> None:
        super().__init__()
        # 先初始化共享层，再创建输入通道数随分支数变化的融合层。
        self.coarse = nn.Sequential(nn.Conv1d(128, 16, kernel_size=1), nn.AdaptiveAvgPool1d(4))
        self.fusion = nn.Sequential(
            nn.Conv1d(channels, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
        )
        self.use_gate = use_gate
        if not use_gate:
            return
        # 门控零初始化，使 Epoch 0 跨子带权重严格均匀为 1/8，避免初始聚类被随机子带绑架。
        self.band_gate = nn.Conv1d(128, 1, kernel_size=1)
        nn.init.zeros_(self.band_gate.weight)
        nn.init.zeros_(self.band_gate.bias)
        self.post_norm = nn.LayerNorm(320)
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, bands: torch.Tensor) -> torch.Tensor:
        bands = self.fusion(bands)
        coarse = self.coarse(bands).flatten(1)
        if not self.use_gate:
            return torch.cat((bands.amax(dim=-1), bands.mean(dim=-1), coarse), dim=1)
        # 门控注意力与均值汇总各带响应，另保留 4 个粗频段的位置特征。
        weights = torch.softmax(self.band_gate(bands), dim=-1)
        attended = (bands * weights).sum(dim=-1)
        pooled = torch.cat((attended, bands.mean(dim=-1), coarse), dim=1)
        return self.dropout(self.post_norm(pooled))


class StftCNN(nn.Module):
    """用于 STFT 深度聚类的轻量编码器，支持独立选择首层结构和全局汇聚方式。"""

    # latent_dim 为输出特征维度（默认 128），in_channels 为输入通道数（STFT 1、RGB 3）。
    def __init__(
        self,
        latent_dim: int = 128,
        in_channels: int = 1,
        *,
        stem_type: str = "standard",
        pool_type: str = "avg",
        use_modulation: bool = False,
        mod_tau: float = 0.15,
    ) -> None:
        super().__init__()
        if in_channels not in (1, 3):
            raise ValueError("in_channels must be 1 or 3")
        if stem_type not in ("standard", "standard_maxpool", "asymmetric"):
            raise ValueError("stem_type must be standard, standard_maxpool or asymmetric")
        use_temporal_topk = pool_type in ("subband_mil_v15", "subband_mil_v16a", "subband_mil_v16b")
        self.use_subbands = pool_type == "subband_mil" or use_temporal_topk
        if not self.use_subbands and pool_type not in ("avg", "avgmax"):
            raise ValueError("pool_type must be avg, avgmax, subband_mil, subband_mil_v15, "
                             "subband_mil_v16a or subband_mil_v16b")
        if use_temporal_topk and not use_modulation:
            raise ValueError(f"{pool_type} requires use_modulation=True")
        if use_modulation and (not self.use_subbands or in_channels != 1):
            raise ValueError(f"use_modulation requires subband MIL and single-channel STFT input, got {pool_type} "
                             f"with {in_channels} channels")
        if not math.isfinite(mod_tau) or mod_tau <= 0:
            raise ValueError("mod_tau must be finite and positive")
        self.latent_dim = latent_dim
        self.in_channels = in_channels
        self.stem_type = stem_type
        self.pool_type = pool_type
        self.use_modulation = use_modulation
        self.mod_tau = mod_tau

        # 首层仍占 encoder_conv[0]，保持默认模型的权重键名和初始化顺序。
        if stem_type == "asymmetric":
            stem = _AsymmetricStem(in_channels)
        else:
            stride = 2 if stem_type == "standard" else 1
            stem = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
            )
            if stem_type == "standard_maxpool":
                stem.append(nn.MaxPool2d(2, stride=2))

        channels = (32, 64, 128, 256, 256)
        self.encoder_conv = nn.Sequential(stem)
        for in_ch, out_channels in zip(channels[:-1], channels[1:]):
            self.encoder_conv.append(nn.Sequential(
                nn.Conv2d(in_ch, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ))

        # 旧模型先创建全连接层再初始化卷积，保留相同种子下的原始权重。
        if not self.use_subbands:
            self.encoder_pool = nn.AdaptiveAvgPool2d(1)
            if pool_type == "avgmax":
                self.encoder_maxpool = nn.AdaptiveMaxPool2d(1)
            self.encoder_fc = nn.Linear(512 if pool_type == "avgmax" else 256, latent_dim)

        for module in self.encoder_conv.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")

        if use_temporal_topk:
            # 保持 v1 的构造顺序与默认初始化，避免改变初始权重和随机数状态。
            ratio = 0.3 if pool_type == "subband_mil_v16a" else 0.2
            self.subbands = _SubbandProjection(256, include_max=True, temporal_topk=ratio)
            self.encoder_fc = nn.Linear(128 + 128 + 16 * 4, latent_dim)
            self.mil_head = _SubbandMILHead(256, use_gate=False)
            self.modulation = _ModulationEncoder(mod_tau, use_consistency=pool_type == "subband_mil_v16b")
        elif pool_type == "subband_mil":
            def _init_convs(root: nn.Module, *, skip: tuple[nn.Module, ...] = ()) -> None:
                for module in root.modules():
                    if isinstance(module, (nn.Conv1d, nn.Conv2d)) and module not in skip:
                        nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")

            # 先构造并初始化共享层，避免可选调制分支改变主干及共享投影的初始化。
            self.subbands = _SubbandProjection(256)
            self.encoder_fc = nn.Linear(128 + 128 + 16 * 4, latent_dim)
            _init_convs(self.subbands)
            self.mil_head = _SubbandMILHead(256 if use_modulation else 128)
            _init_convs(self.mil_head, skip=(self.mil_head.band_gate,))
            if use_modulation:
                self.modulation = _ModulationEncoder(mod_tau)
                _init_convs(self.modulation)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """输入 (B, in_channels, F, T)，返回 (B, latent_dim) 有符号特征。"""
        features = self.encoder_conv(inputs)
        if self.use_subbands:
            bands = self.subbands(features)
            if self.use_modulation:
                bands = torch.cat((bands, self.modulation(inputs)), dim=1)
            return self.encoder_fc(self.mil_head(bands))

        pooled = self.encoder_pool(features).flatten(1)
        if self.pool_type == "avgmax":
            pooled = torch.cat((pooled, self.encoder_maxpool(features).flatten(1)), dim=1)
        return self.encoder_fc(pooled)
