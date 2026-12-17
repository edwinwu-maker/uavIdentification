"""以聚类伪标签迭代训练 STFT 编码器（基于全量内存预加载张量），保留独立的最终聚类结果。"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from logging import Logger

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score
from tqdm import tqdm

from src.cleaning.dataset import apply_rgb_lut
from src.models import StftCNN


@dataclass
class DeepClusterResult:
    """保存训练后的编码器、特征、聚类结果及训练历史。"""

    model: StftCNN
    kmeans: KMeans
    embeddings: np.ndarray
    features: np.ndarray
    assignments: np.ndarray
    distances: np.ndarray
    history: list[dict]


def _resolve_amp_dtype(device: torch.device, use_amp: bool) -> torch.dtype | None:
    if not use_amp or device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _enable_cuda_tf32() -> None:
    """启用 CUDA matmul/cuDNN 卷积 TF32；优先使用 PyTorch 2.9+ 新接口避免弃用告警。"""
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        matmul.fp32_precision = "tf32"
    else:
        matmul.allow_tf32 = True

    cudnn = torch.backends.cudnn
    cudnn_conv = getattr(cudnn, "conv", None)
    if cudnn_conv is not None and hasattr(cudnn_conv, "fp32_precision"):
        cudnn_conv.fp32_precision = "tf32"
    else:
        cudnn.allow_tf32 = True


def _make_adamw(params, *, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
    """CUDA 下优先使用 fused AdamW 降低小网络逐参数内核启动开销。"""
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _make_device_generator(device: torch.device, seed: int) -> torch.Generator:
    """尽量在目标设备上创建随机数生成器，减少增强时的跨设备拷贝。"""
    if device.type in ("cuda", "mps"):
        try:
            return torch.Generator(device=device).manual_seed(seed)
        except RuntimeError:
            pass
    return torch.Generator().manual_seed(seed)


class _PinnedStagingQueue:
    """CUDA 双槽位 pinned buffer + Event 同步传输，避免覆盖在途 DMA；非 CUDA 直接传输。"""

    def __init__(self, max_batch: int, sample_shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> None:
        self._device, self._slot, self._recorded = device, 0, [False, False]
        enabled = device.type == "cuda" and max_batch > 0
        self._buffers = (
            [torch.empty((max_batch, *sample_shape), dtype=dtype, pin_memory=True) for _ in range(2)]
            if enabled else None
        )
        self._events = [torch.cuda.Event() for _ in range(2)] if enabled else None

    def transfer(self, source: torch.Tensor, indices: torch.Tensor | None = None) -> torch.Tensor:
        if self._buffers is None or self._events is None:
            batch = source if indices is None else torch.index_select(source, 0, indices)
            return batch.to(self._device, non_blocking=True)
        slot, self._slot = self._slot, self._slot ^ 1
        if self._recorded[slot]:
            self._events[slot].synchronize()
        buf = self._buffers[slot][: (source.shape[0] if indices is None else indices.shape[0])]
        if indices is None:
            buf.copy_(source)
        else:
            torch.index_select(source, 0, indices, out=buf)
        tensor = buf.to(self._device, non_blocking=True)
        self._events[slot].record()
        self._recorded[slot] = True
        return tensor


@torch.inference_mode()
def _extract_embeddings(
    model: StftCNN,
    stft_tensors: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    use_channels_last: bool = False,
    rgb_lut: torch.Tensor | None = None,
) -> np.ndarray:
    """提取全量 CNN 特征并按全局顺序返回；调用后保持 eval 模式。"""
    model.eval()
    sample_count = stft_tensors.shape[0]
    embeddings = torch.empty((sample_count, model.latent_dim), device=device, dtype=torch.float32)
    autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    staging = _PinnedStagingQueue(min(batch_size, sample_count), stft_tensors.shape[1:], stft_tensors.dtype, device)

    for start in tqdm(range(0, sample_count, batch_size), desc="Encoding STFT", leave=False):
        end = min(start + batch_size, sample_count)
        inputs = staging.transfer(stft_tensors[start:end])
        if rgb_lut is not None:
            inputs = apply_rgb_lut(inputs, rgb_lut)
        if use_channels_last:
            inputs = inputs.to(memory_format=torch.channels_last)
        with autocast_ctx:
            embeddings[start:end] = model(inputs).to(dtype=torch.float32)
    return embeddings.cpu().numpy()


def _validate_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """校验聚类输入为无塌缩、有限值的二维 float32 矩阵。"""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("DeepCluster embeddings must be a finite two-dimensional array")
    if embeddings.shape[0] < 2:
        raise ValueError("DeepCluster requires at least two samples")
    if embeddings.shape[1] == 0:
        raise ValueError("DeepCluster requires non-empty features")
    scale = max(float(np.mean(np.square(embeddings, dtype=np.float64))), 1.0)
    if np.var(embeddings.astype(np.float64), axis=0).max() <= np.finfo(np.float32).eps * scale:
        raise ValueError("DeepCluster embeddings have collapsed or have negligible variance")
    return embeddings


def _fit_l2_kmeans(
    features: np.ndarray, *, n_clusters: int = 32, seed: int = 42,
) -> tuple[KMeans, np.ndarray, np.ndarray, np.ndarray]:
    """L2 归一化后拟合 KMeans，返回 (kmeans, 归一化特征, 簇标签, 所属中心距离)。"""
    features = _validate_embeddings(features).copy()
    if not 2 <= n_clusters <= len(features):
        raise ValueError("DeepCluster requires 2 <= n_clusters <= sample count")

    norms = np.linalg.norm(features, axis=1)
    if not np.isfinite(features).all() or np.any(norms <= 1e-12):
        raise ValueError("DeepCluster preprocessing produced non-finite or zero-norm features")
    features /= norms[:, None]

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    assignments = kmeans.fit_predict(features).astype(np.int64)
    if np.any(np.bincount(assignments, minlength=n_clusters) == 0):
        raise ValueError("DeepCluster produced empty clusters; reduce n_clusters or inspect feature collapse")

    distances = np.linalg.norm(features - kmeans.cluster_centers_[assignments], axis=1)
    if not np.isfinite(distances).all():
        raise ValueError("DeepCluster produced non-finite centroid distances")
    return kmeans, features, assignments, distances


class _CosineClassifier(nn.Module):
    """无偏置余弦分类头：对特征与簇原型同时 L2 归一化并按固定尺度缩放 logits。"""

    def __init__(self, in_features: int, n_clusters: int, *, scale: float = 10.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.scale, self.eps = float(scale), float(eps)
        self.weight = nn.Parameter(torch.empty(n_clusters, in_features, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # 始终在 float32 下完成余弦归一化与缩放 logits，保证 AMP 下数值稳定。
        norm_in = F.normalize(inputs.float(), dim=-1, eps=self.eps)
        norm_w = F.normalize(self.weight.float(), dim=-1, eps=self.eps)
        return self.scale * F.linear(norm_in, norm_w)


def _compute_cluster_prototypes(features: np.ndarray, assignments: np.ndarray, n_clusters: int) -> np.ndarray:
    """计算各簇单位均值原型，用于热启动余弦分类头。"""
    prototypes = np.empty((n_clusters, features.shape[1]), dtype=np.float32)
    for cid in range(n_clusters):
        members = features[assignments == cid]
        proto = members.mean(axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(proto))
        if not np.isfinite(norm) or norm <= 1e-12:
            proto = members[0].astype(np.float64, copy=False)
            norm = float(np.linalg.norm(proto))
        prototypes[cid] = (proto / norm).astype(np.float32)
    return prototypes


def _augment_stft_batch(
    inputs: torch.Tensor,
    *,
    time_roll: bool,
    noise_std: float,
    generator: torch.Generator,
    base_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """训练期保真 STFT 增强：沿时间轴（dim=-1）随机循环平移 + 轻量高斯幅值扰动。"""
    augmented = inputs
    gen_device = generator.device
    if time_roll and augmented.shape[-1] > 1:
        time_bins = augmented.shape[-1]
        if base_idx is None or base_idx.device != augmented.device or base_idx.numel() != time_bins:
            base_idx = torch.arange(time_bins, device=augmented.device)
        shifts = torch.randint(0, time_bins, (augmented.shape[0],), device=gen_device, generator=generator)
        if shifts.device != augmented.device:
            shifts = shifts.to(device=augmented.device, non_blocking=True)
        rolled_idx = (base_idx.unsqueeze(0) - shifts.unsqueeze(1)) % time_bins
        augmented = torch.gather(augmented, dim=-1, index=rolled_idx[:, None, None, :].expand_as(augmented))
    if noise_std > 0.0:
        noise = torch.randn(augmented.shape, device=gen_device, dtype=augmented.dtype, generator=generator)
        if noise.device != augmented.device:
            noise = noise.to(device=augmented.device, non_blocking=True)
        augmented = (
            (augmented + noise * noise_std).clamp_(-1.0, 1.0)
            if augmented is inputs
            else augmented.add_(noise, alpha=noise_std).clamp_(-1.0, 1.0)
        )
    return augmented


def _train_deepcluster_epoch(
    model: StftCNN,
    stft_tensors: torch.Tensor,
    assignments: np.ndarray,
    cluster_counts: np.ndarray,
    prototypes: np.ndarray,
    encoder_optimizer: torch.optim.Optimizer,
    *,
    batch_size: int,
    device: torch.device,
    learning_rate: float,
    epoch: int,
    epoch_seed: int,
    inner_epochs: int = 3,
    head_lr_scale: float = 5.0,
    cosine_scale: float = 10.0,
    augment_time_roll: bool = True,
    augment_noise_std: float = 0.05,
    amp_dtype: torch.dtype | None = None,
    use_channels_last: bool = False,
    rgb_lut: torch.Tensor | None = None,
) -> tuple[float, float]:
    """在同一套伪标签下用原型热启动余弦分类头训练若干内层轮次，返回 (首轮损失, 末轮损失)。"""
    sample_count = stft_tensors.shape[0]
    sample_weights = torch.from_numpy(1.0 / cluster_counts[assignments])
    targets = torch.from_numpy(assignments).to(device=device, dtype=torch.long)

    head = _CosineClassifier(model.latent_dim, len(cluster_counts), scale=cosine_scale)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(prototypes))
    head.to(device)
    # 分类头权重前向已做行归一化，不施加 weight decay。
    head_optimizer = _make_adamw(head.parameters(), lr=learning_rate * head_lr_scale, weight_decay=0.0, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    model.train()

    base_idx = torch.arange(stft_tensors.shape[-1], device=device) if augment_time_roll and stft_tensors.shape[-1] > 1 else None
    staging = _PinnedStagingQueue(min(batch_size, sample_count), stft_tensors.shape[1:], stft_tensors.dtype, device)

    inner_losses: list[float] = []
    for inner_epoch in range(1, inner_epochs + 1):
        sampling_gen = torch.Generator().manual_seed(epoch_seed * 1000 + inner_epoch)
        augment_gen = _make_device_generator(device, epoch_seed * 10000 + inner_epoch)
        sampled_indices = torch.multinomial(sample_weights, sample_count, replacement=True, generator=sampling_gen)
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)

        for start in tqdm(
            range(0, sample_count, batch_size), desc=f"DeepCluster epoch {epoch} ({inner_epoch}/{inner_epochs})", leave=False
        ):
            batch_idx = sampled_indices[start : min(start + batch_size, sample_count)]
            inputs = staging.transfer(stft_tensors, batch_idx)
            if rgb_lut is not None:
                inputs = apply_rgb_lut(inputs, rgb_lut)
            inputs = _augment_stft_batch(
                inputs, time_roll=augment_time_roll, noise_std=augment_noise_std,
                generator=augment_gen, base_idx=base_idx,
            )
            if use_channels_last:
                inputs = inputs.to(memory_format=torch.channels_last)
            labels = targets[batch_idx.to(device=device, dtype=torch.long, non_blocking=True)]

            encoder_optimizer.zero_grad(set_to_none=True)
            head_optimizer.zero_grad(set_to_none=True)
            with autocast_ctx:
                loss = F.cross_entropy(head(model(inputs)), labels)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(encoder_optimizer)
                scaler.step(head_optimizer)
                scaler.update()
            else:
                loss.backward()
                encoder_optimizer.step()
                head_optimizer.step()

            loss_sum.add_(loss.detach().float() * inputs.shape[0])

        mean_loss = (loss_sum / sample_count).item()
        if not np.isfinite(mean_loss):
            raise ValueError("DeepCluster training produced non-finite loss")
        inner_losses.append(mean_loss)
    return inner_losses[0], inner_losses[-1]


def train_deepcluster(
    model: StftCNN,
    stft_tensors: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 32,
    encode_batch_size: int | None = None,
    rgb_lut: torch.Tensor | None = None,
    epochs: int = 20,
    n_clusters: int = 32,
    learning_rate: float = 1e-4,
    inner_epochs: int = 3,
    head_lr_scale: float = 5.0,
    cosine_scale: float = 10.0,
    augment_time_roll: bool = True,
    augment_noise_std: float = 0.05,
    use_amp: bool = False,
    seed: int = 42,
    logger: Logger | None = None,
) -> DeepClusterResult:
    """基于预加载 STFT 张量交替执行编码、L2-KMeans 伪标签与余弦分类头训练。"""
    if not isinstance(stft_tensors, torch.Tensor) or stft_tensors.ndim != 4 or stft_tensors.shape[0] < 2:
        raise ValueError("DeepCluster stft_tensors must be a 4D tensor (N, C, H, W) with N >= 2")
    for name, val in (
        ("batch_size", batch_size), ("epochs", epochs), ("inner_epochs", inner_epochs),
        ("learning_rate", learning_rate), ("head_lr_scale", head_lr_scale), ("cosine_scale", cosine_scale),
    ):
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"DeepCluster {name} must be positive")
    if not np.isfinite(augment_noise_std) or augment_noise_std < 0:
        raise ValueError("DeepCluster augment_noise_std must be non-negative")

    # 仅在未指定时沿用原有放大规则，允许高分辨率编码使用更小的批量。
    if encode_batch_size is None:
        encode_batch_size = max(batch_size * 4, 256)
    elif not isinstance(encode_batch_size, int) or encode_batch_size <= 0:
        raise ValueError("DeepCluster encode_batch_size must be a positive integer")

    amp_dtype = _resolve_amp_dtype(device, use_amp)
    if logger is not None:
        logger.info(
            "DeepCluster batch_size=%d, encode_batch_size=%d, amp_dtype=%s",
            batch_size, encode_batch_size, amp_dtype,
        )
    # 实测 cuDNN 在单通道轻量 CNN 上仅 bfloat16 受益于 channels_last；fp32/fp16 会退化。
    use_channels_last = device.type == "cuda" and amp_dtype == torch.bfloat16
    if device.type == "cuda":
        _enable_cuda_tf32()
        torch.backends.cudnn.benchmark = True
    model.to(device=device, memory_format=torch.channels_last) if use_channels_last else model.to(device)

    device_lut = rgb_lut.to(device=device, dtype=torch.float32) if rgb_lut is not None else None
    encoder_optimizer = _make_adamw(model.parameters(), lr=learning_rate, weight_decay=1e-4, device=device)
    history: list[dict] = []
    previous_assignments: np.ndarray | None = None
    sample_count = stft_tensors.shape[0]
    runtime_kwargs = dict(
        device=device, amp_dtype=amp_dtype,
        use_channels_last=use_channels_last, rgb_lut=device_lut,
    )

    for epoch in range(1, epochs + 1):
        embeddings = _extract_embeddings(model, stft_tensors, batch_size=encode_batch_size, **runtime_kwargs)
        kmeans, features, assignments, _ = _fit_l2_kmeans(embeddings, n_clusters=n_clusters, seed=seed + epoch - 1)
        cluster_counts = np.bincount(assignments, minlength=n_clusters)
        prototypes = _compute_cluster_prototypes(features, assignments, n_clusters)

        inner_loss_start, epoch_loss = _train_deepcluster_epoch(
            model, stft_tensors, assignments, cluster_counts, prototypes, encoder_optimizer,
            batch_size=batch_size, learning_rate=learning_rate, epoch=epoch, epoch_seed=seed + epoch,
            inner_epochs=inner_epochs, head_lr_scale=head_lr_scale, cosine_scale=cosine_scale,
            augment_time_roll=augment_time_roll, augment_noise_std=augment_noise_std, **runtime_kwargs,
        )
        epoch_metrics = {
            "epoch": epoch,
            "loss": epoch_loss,
            "inner_loss_start": inner_loss_start,
            "inner_loss_end": epoch_loss,
            "inertia": float(kmeans.inertia_),
            "cluster_counts": cluster_counts.tolist(),
            "largest_cluster_fraction": float(cluster_counts.max() / sample_count),
            "feature_std_mean": float(embeddings.std(axis=0).mean()),
            "feature_norm_mean": float(np.linalg.norm(embeddings, axis=1).mean()),
            "reassignment_nmi": None if previous_assignments is None else float(
                normalized_mutual_info_score(previous_assignments, assignments)
            ),
        }
        history.append(epoch_metrics)
        previous_assignments = assignments
        if logger is not None:
            logger.info(
                "DeepCluster epoch %d | loss: %.6f -> %.6f | largest_cluster: %.3f | feat_norm: %.3f | NMI: %s",
                epoch, inner_loss_start, epoch_loss,
                epoch_metrics["largest_cluster_fraction"], epoch_metrics["feature_norm_mean"],
                epoch_metrics["reassignment_nmi"],
            )

    # 最后一轮更新后重新提取和拟合，避免导出前一轮权重对应的旧伪标签。
    embeddings = _extract_embeddings(model, stft_tensors, batch_size=encode_batch_size, **runtime_kwargs)
    kmeans, features, assignments, distances = _fit_l2_kmeans(embeddings, n_clusters=n_clusters, seed=seed + epochs)
    if use_channels_last:
        model.to(memory_format=torch.contiguous_format)
    model.zero_grad(set_to_none=True)
    return DeepClusterResult(model, kmeans, embeddings, features, assignments, distances, history)
