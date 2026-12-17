"""监督分类与 STFT DeepCluster 使用的两个独立网络。"""

from __future__ import annotations

import torch
import torch.nn as nn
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
    ) -> None:
        super().__init__()
        if in_channels not in (1, 3):
            raise ValueError("in_channels must be 1 or 3")
        if stem_type not in ("standard", "standard_maxpool", "asymmetric"):
            raise ValueError("stem_type must be standard, standard_maxpool or asymmetric")
        if pool_type not in ("avg", "avgmax"):
            raise ValueError("pool_type must be avg or avgmax")
        self.latent_dim = latent_dim
        self.in_channels = in_channels
        self.stem_type = stem_type
        self.pool_type = pool_type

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

        self.encoder_pool = nn.AdaptiveAvgPool2d(1)
        if pool_type == "avgmax":
            self.encoder_maxpool = nn.AdaptiveMaxPool2d(1)
        self.encoder_fc = nn.Linear(512 if pool_type == "avgmax" else 256, latent_dim)

        for module in self.encoder_conv.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """输入 (B, in_channels, F, T)，返回 (B, latent_dim) 有符号特征。"""
        features = self.encoder_conv(inputs)
        pooled = self.encoder_pool(features).flatten(1)
        if self.pool_type == "avgmax":
            pooled = torch.cat((pooled, self.encoder_maxpool(features).flatten(1)), dim=1)
        return self.encoder_fc(pooled)
