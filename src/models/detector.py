"""单通道时频图的图传检测网络。"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class ResNet18Detector(nn.Module):
    """分类头使用原始特征，投影头只在对比训练时参与计算。"""

    def __init__(self, *, with_projector: bool = False) -> None:
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(self.backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
        self.backbone.fc = nn.Identity()
        self.classifier = nn.Linear(512, 1)
        # 最后初始化可选分支，保证同一种子下各组的主干与分类头完全相同。
        self.projector = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 128),
        ) if with_projector else None

    def forward(
        self, inputs: torch.Tensor, *, project: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """输入 [N, 1, F, T]，返回 [N] 的 logit 和可选的 [N, 128] 单位向量。"""
        if project and self.projector is None:
            raise ValueError("project=True requires a detector with a projector")
        features = self.backbone(inputs)
        logits = self.classifier(features).squeeze(-1)
        embeddings = F.normalize(self.projector(features).float(), dim=1) if project else None
        return logits, embeddings
