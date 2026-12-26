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

    dims = (-2, -1)
    if valid_mask is None:
        channel_std, channel_mean = torch.std_mean(x, dim=dims, keepdim=True, unbiased=False)
        centered = x - channel_mean
        valid_std = channel_std > epsilon
    else:
        mask = valid_mask.to(device=x.device, dtype=torch.bool)
        if mask.ndim == 2:
            if mask.shape != x.shape[-2:]:
                raise ValueError(
                    f"valid_mask shape {tuple(mask.shape)} does not match spatial shape {tuple(x.shape[-2:])}"
                )
            mask = mask.expand_as(x)
        elif mask.shape != x.shape:
            raise ValueError(f"valid_mask shape {tuple(mask.shape)} does not match feature_map shape {tuple(x.shape)}")

        # 仅累加有效像素，空掩码的分母按 1 处理，最终整通道清零。
        count = mask.sum(dim=dims, keepdim=True).to(dtype=x.dtype)
        safe_count = count.clamp_min(1)
        channel_mean = torch.where(mask, x, 0.0).sum(dim=dims, keepdim=True) / safe_count
        centered = torch.where(mask, x - channel_mean, 0.0)
        channel_std = torch.sqrt((centered * centered).sum(dim=dims, keepdim=True) / safe_count)
        valid_std = (count > 0) & (channel_std > epsilon)

    standardized = centered / torch.where(valid_std, channel_std, 1.0)
    if valid_mask is not None:
        standardized = torch.where(mask, standardized, torch.full_like(x, fill_invalid))
    return torch.where(valid_std, standardized, 0.0)
