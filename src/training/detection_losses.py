"""图传检测的监督对比损失。"""

import math

import torch
import torch.nn.functional as F


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 0.1,
    is_background: torch.Tensor | None = None,
) -> torch.Tensor:
    """按视图计算 SupCon。输入为已归一化的投影 [N, D] 和二分类标签 [N]。"""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if embeddings.ndim != 2 or not len(embeddings) or labels.shape != (len(embeddings),):
        raise ValueError("Expected embeddings [N, D] and labels [N] with N > 0")

    same_label = labels[:, None] == labels[None, :]
    candidates = ~torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    if is_background is not None:
        if is_background.shape != labels.shape or is_background.dtype != torch.bool:
            raise ValueError("is_background must be a boolean vector aligned with labels")
        # 只移除背景与对侧之间的边。两类负例仍分别与图传构成负对。
        different_source = is_background[:, None] != is_background[None, :]
        candidates &= ~(same_label & (labels[:, None] == 0) & different_source)

    positives = same_label & candidates
    counts = positives.sum(dim=1)
    if (counts == 0).any():
        raise ValueError("Each anchor must have at least one positive view")

    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        z = embeddings.float()
        similarities = (z @ z.T) / temperature
        log_prob = F.log_softmax(similarities.masked_fill(~candidates, -torch.inf), dim=1)
        # 先按每个锚点的正对数取均值，用填零代替掩码乘法，避免 0 × (-inf)。
        return -(log_prob.masked_fill(~positives, 0).sum(dim=1) / counts).mean()
