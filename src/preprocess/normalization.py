"""特征归一化工具。"""

from __future__ import annotations

import torch


def normalize_zscore(
    feature_map: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    fill_invalid: float = 0.0,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """对形状为 (C, H, W) 或 (B, C, H, W) 的特征图执行逐通道 z-score 标准化。

    当提供 valid_mask（形状为 (H, W) 或与 feature_map 相同的布尔张量）时，
    仅在有效区域内统计均值与标准差，并将无效区域填充为 fill_invalid；
    有效区域为空或标准差不大于 epsilon 的通道返回全零。
    """

    if not isinstance(feature_map, torch.Tensor):
        raise TypeError("feature_map must be a torch.Tensor")
    if feature_map.ndim not in (3, 4):
        raise ValueError(
            f"feature_map must have shape (C, H, W) or (B, C, H, W), got {tuple(feature_map.shape)}"
        )

    x = feature_map.to(dtype=torch.float32)

    # 未提供 valid_mask（全图均有效）时，沿最后两个空间维度执行逐通道 z-score 标准化
    if valid_mask is None:
        channel_std, channel_mean = torch.std_mean(
            x, dim=(-2, -1), keepdim=True, unbiased=False
        )
        centered = x - channel_mean
        valid_std_mask = channel_std > epsilon
        safe_std = torch.where(valid_std_mask, channel_std, torch.ones_like(channel_std))
        standardized = centered / safe_std
        return torch.where(valid_std_mask, standardized, torch.zeros_like(centered))

    mask = valid_mask.to(device=x.device, dtype=torch.bool)
    if mask.ndim == 2:
        if mask.shape != x.shape[-2:]:
            raise ValueError(
                f"valid_mask shape {tuple(mask.shape)} does not match spatial shape {tuple(x.shape[-2:])}"
            )
        mask = mask.expand_as(x)
    elif mask.shape != x.shape:
        raise ValueError(
            f"valid_mask shape {tuple(mask.shape)} does not match feature_map shape {tuple(x.shape)}"
        )

    valid_count = mask.sum(dim=(-2, -1), keepdim=True).to(dtype=x.dtype)
    has_valid = valid_count > 0
    safe_count = torch.where(has_valid, valid_count, torch.ones_like(valid_count))

    # 仅累加有效域内像素，避免主定义域外的零值拉偏均值与标准差。
    masked_x = torch.where(mask, x, torch.zeros_like(x))
    channel_mean = masked_x.sum(dim=(-2, -1), keepdim=True) / safe_count
    centered = torch.where(mask, x - channel_mean, torch.zeros_like(x))
    channel_var = (centered * centered).sum(dim=(-2, -1), keepdim=True) / safe_count
    channel_std = torch.sqrt(channel_var)

    valid_std_mask = has_valid & (channel_std > epsilon)
    safe_std = torch.where(valid_std_mask, channel_std, torch.ones_like(channel_std))
    standardized = torch.where(
        mask,
        centered / safe_std,
        torch.full_like(x, fill_invalid),
    )
    return torch.where(valid_std_mask, standardized, torch.zeros_like(x))
