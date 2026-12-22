"""CH0 BYOL 预训练，骨干保持 AL 的双分支结构。"""

from __future__ import annotations

import copy
import csv
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.cleaning.clustering import _augment_stft_batch, _make_device_generator, _resolve_amp_dtype
from src.models import StftCNN


def effective_rank(features: np.ndarray) -> float:
    """与阶段二一致，逐行 L2 归一化后中心化，计算奇异值熵有效秩。"""
    x = features.astype(np.float64)
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    s = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    if not s.sum():
        return 0.0
    p = s[s > 0] / s.sum()
    return float(np.exp(-p @ np.log(p)))


def _head(dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim, 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 256),
    )


class _F5Encoder(nn.Module):
    def __init__(self, encoder: StftCNN):
        super().__init__()
        self.encoder = encoder
        encoder.encoder_fc.requires_grad_(False)

    def forward(self, inputs):
        return self.encoder(inputs, return_f5=True)


class BYOL(nn.Module):
    def __init__(self, encoder: StftCNN):
        super().__init__()
        self.online = nn.Sequential(_F5Encoder(encoder), _head(encoder.encoder_fc.in_features))
        self.predictor = _head(256)
        # 目标网络独立维护 BN 统计量，仅参数参与 EMA。
        self.target = copy.deepcopy(self.online).requires_grad_(False)

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        for target, online in zip(self.target.parameters(), self.online.parameters(), strict=True):
            target.lerp_(online, 1 - momentum)


def _view(batch, generator):
    return _augment_stft_batch(
        batch, generator=generator, time_roll=True, noise_std=0, noise_std_range=(0.01, 0.05),
        time_mask_prob=0.6, time_mask_width=(24, 64),
    )


def _backward(model, batch, generator, dtype, scaler):
    a, b = _view(batch, generator), _view(batch, generator)
    if torch.equal(a, b):
        raise RuntimeError("BYOL views are identical")
    with torch.no_grad(), torch.autocast(batch.device.type, dtype=dtype, enabled=dtype is not None):
        za = F.normalize(model.target(a).float(), dim=1)
        zb = F.normalize(model.target(b).float(), dim=1)

    # 两个方向各反传一半，避免同时保留两张主干计算图。
    losses = []
    for view, target in ((a, zb), (b, za)):
        with torch.autocast(batch.device.type, dtype=dtype, enabled=dtype is not None):
            prediction = model.predictor(model.online(view))
        loss = (F.normalize(prediction.float(), dim=1) - target).square().sum(1).mean() / 2
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite BYOL loss")
        scaler.scale(loss).backward()
        losses.append(loss.detach())

    if any(p.grad is not None for p in model.target.parameters()):
        raise RuntimeError("Unexpected target gradients")
    # 打乱顺序后的循环错位保证随机对没有自身配对。
    order = torch.randperm(len(a), device=a.device)
    return torch.stack((
        sum(losses), (za * zb).sum(1).mean(), (za[order] * zb[order.roll(1)]).sum(1).mean(),
        za.std(dim=0, unbiased=False).mean(),
    ))


@torch.inference_mode()
def _ranks(encoder, subset, device, batch_size):
    encoder.eval()
    chunks = [encoder(batch.to(device), return_f5=True).float().cpu().numpy()
              for batch in subset.split(batch_size)]
    encoder.train()
    return {"rank_F5": effective_rank(np.concatenate(chunks))}


def pretrain(encoder: StftCNN, inputs: torch.Tensor, log_path: Path, *, device: torch.device,
             epochs: int, batch_size: int, seed: int) -> None:
    """原地训练在线骨干，训练数据常驻 CPU，尾批丢弃。"""
    if not 2 <= batch_size <= len(inputs) or epochs < 1:
        raise ValueError("Need positive epochs and at least one batch of two or more samples")
    steps = len(inputs) // batch_size
    total = epochs * steps
    warmup = min(5, epochs) * steps
    model = BYOL(encoder).to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=1e-4)
    dtype = _resolve_amp_dtype(device, True)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    generator = _make_device_generator(device, seed + 1)
    sampler = torch.Generator().manual_seed(seed)
    subset = inputs[torch.randperm(len(inputs), generator=torch.Generator().manual_seed(seed + 2))[:256]]
    columns = ["epoch", "updates", "lr", "ema", "byol_loss", "pos_cos_sim", "rand_cos_sim",
               "feat_std_mean", "rank_F5"]
    step = 0
    with log_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            indices = torch.randperm(len(inputs), generator=sampler)[:steps * batch_size]
            metrics = torch.zeros(4, device=device)
            for ids in indices.split(batch_size):
                if step < warmup:
                    lr = 3e-4 * (step + 1) / warmup
                else:
                    phase = math.pi * (step + 1 - warmup) / (total - warmup)
                    lr = 1e-6 + (3e-4 - 1e-6) * (1 + math.cos(phase)) / 2
                optimizer.param_groups[0]["lr"] = lr
                ema = 1 - 0.005 * (1 + math.cos(math.pi * step / max(1, total - 1)))
                batch = inputs.index_select(0, ids).to(device)
                # FP16 动态缩放溢出时重试同一批，不推进 EMA 或学习率。
                while True:
                    optimizer.zero_grad(set_to_none=True)
                    stats = _backward(model, batch, generator, dtype, scaler)
                    scale = scaler.get_scale()
                    if not scaler.is_enabled():
                        torch.nn.utils.clip_grad_norm_(params, math.inf, error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale:
                        break
                    if scale <= 1:
                        raise FloatingPointError("Non-finite BYOL gradients")
                    print(f"FP16 梯度溢出，缩放降至 {scaler.get_scale()}，重试当前批次")
                model.update_target(ema)
                metrics += stats
                step += 1
            row = dict(zip(columns[:8], [epoch, step, lr, ema, *(metrics / steps).tolist()], strict=True))
            if epoch % 5 == 0:
                row.update(_ranks(encoder, subset, device, batch_size))
            writer.writerow(row)
            stream.flush()
            print(row, flush=True)
