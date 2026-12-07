"""以聚类伪标签迭代训练 STFT 编码器，保留独立的最终聚类结果。"""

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
from torch.utils.data import DataLoader, SequentialSampler, WeightedRandomSampler
from tqdm import tqdm

from src.models import StftCNN


@dataclass
class DeepClusterResult:
    """保存训练后的编码器、特征、聚类结果及训练历史。"""

    model: StftCNN            # 训练后的 CNN 编码器
    kmeans: KMeans            # 拟合后的 KMeans 聚类器
    embeddings: np.ndarray    # 原始 CNN 特征，形状 (N, latent_dim)
    features: np.ndarray      # L2 归一化后的聚类特征，形状 (N, latent_dim)
    assignments: np.ndarray   # 各样本所属簇编号，形状 (N,)
    distances: np.ndarray     # 到所属簇中心的欧氏距离，形状 (N,)
    history: list[dict]       # 各轮训练损失与聚类统计


def _resolve_amp_dtype(device: torch.device, use_amp: bool) -> torch.dtype | None:
    """在 CUDA 上按硬件能力选择 AMP 精度；未启用或非 CUDA 设备返回 None。"""
    if not use_amp or device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _make_adamw(
    params,
    *,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> torch.optim.AdamW:
    """CUDA 下优先使用 fused AdamW 降低小网络逐参数内核启动开销。"""
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _make_device_generator(device: torch.device, seed: int) -> torch.Generator:
    """尽量在目标设备上创建随机数生成器，减少每批增强时的跨设备拷贝。"""
    if device.type == "cuda":
        return torch.Generator(device=device).manual_seed(seed)
    if device.type == "mps":
        try:
            return torch.Generator(device=device).manual_seed(seed)
        except RuntimeError:
            pass
    return torch.Generator().manual_seed(seed)


def _apply_rgb_lut_batch(inputs: torch.Tensor, rgb_lut: torch.Tensor) -> torch.Tensor:
    """在训练设备上对批量单通道 STFT (B, 1, H, W) 执行 jet 256 色映射。"""
    color_indices = ((inputs.squeeze(1) + 1.0) * 128.0).long().clamp_(0, 255)
    return rgb_lut[color_indices].permute(0, 3, 1, 2).contiguous()


def _get_cached_dataset_tensors(
    dataset: object,
    device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """若数据集已完成 RAM 预加载，返回缓存张量及可选的设备端 RGB 查找表。"""
    cached_stft = getattr(dataset, "cached_stft", None)
    if cached_stft is None:
        return None, None
    rgb_lut = getattr(dataset, "rgb_lut", None)
    if rgb_lut is not None:
        rgb_lut = rgb_lut.to(device=device, dtype=torch.float32)
    return cached_stft, rgb_lut


@torch.inference_mode()
def _extract_embeddings(
    model: StftCNN,
    loader: DataLoader,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    use_channels_last: bool = False,
    cached_stft: torch.Tensor | None = None,
    rgb_lut: torch.Tensor | None = None,
) -> np.ndarray:
    """提取 CNN 特征，按完整数据集的全局索引写回；调用后保持 eval 模式。"""
    model.eval()

    sample_count = len(loader.dataset)
    # 预分配矩阵 (样本数, 特征维度)
    embeddings = torch.empty(
        (sample_count, model.latent_dim), device=device, dtype=torch.float32,
    )
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if amp_dtype is not None
        else nullcontext()
    )

    if cached_stft is not None:
        # 推理阶段无梯度，放大 batch size 以提升 GPU 利用率，不影响数值语义。
        infer_batch_size = max(int(loader.batch_size or 32) * 4, 256)
        staging_buffers: list[torch.Tensor] | None = None
        copy_events: list[torch.cuda.Event] | None = None
        event_recorded = [False, False]
        if device.type == "cuda" and sample_count > 0:
            # 双槽位 pinned staging + Event 同步，避免下一批 CPU 写入覆盖仍在 DMA 传输中的旧批次。
            staging_buffers = [
                torch.empty(
                    (min(infer_batch_size, sample_count), *cached_stft.shape[1:]),
                    dtype=cached_stft.dtype,
                    pin_memory=True,
                )
                for _ in range(2)
            ]
            copy_events = [torch.cuda.Event() for _ in range(2)]
        starts = range(0, sample_count, infer_batch_size)
        for step, start in enumerate(tqdm(starts, desc="Encoding STFT", leave=False)):
            end = min(start + infer_batch_size, sample_count)
            batch_cpu = cached_stft[start:end]
            if staging_buffers is not None and copy_events is not None:
                slot = step & 1
                if event_recorded[slot]:
                    copy_events[slot].synchronize()
                buf = staging_buffers[slot][: end - start]
                buf.copy_(batch_cpu)
                inputs = buf.to(device, non_blocking=True)
                copy_events[slot].record()
                event_recorded[slot] = True
            else:
                inputs = batch_cpu.to(device, non_blocking=True)
            if rgb_lut is not None:
                inputs = _apply_rgb_lut_batch(inputs, rgb_lut)
            if use_channels_last:
                inputs = inputs.to(memory_format=torch.channels_last)
            with autocast_ctx:
                latent = model(inputs)
            embeddings[start:end] = latent.to(dtype=torch.float32)
        return embeddings.cpu().numpy()

    # input(B, C, 256, 256), indices(B)
    for inputs, indices in tqdm(loader, desc="Encoding STFT", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        if use_channels_last:
            inputs = inputs.to(memory_format=torch.channels_last)
        with autocast_ctx:
            latent = model(inputs)
        indices = indices.to(device=device, dtype=torch.long, non_blocking=True)
        embeddings.index_copy_(0, indices, latent.to(dtype=torch.float32))

    # 一次性回传，避免逐批同步。
    return embeddings.cpu().numpy()


def _validate_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """校验聚类输入，返回 float32 二维特征矩阵。"""

    # 统一为 float32，确保输入是无 NaN/Inf 的二维特征矩阵。
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("DeepCluster embeddings must be a finite two-dimensional array")

    # 聚类至少需要两个样本，并拒绝空特征。
    sample_count, feature_dim = embeddings.shape
    if sample_count < 2:
        raise ValueError("DeepCluster requires at least two samples")
    if feature_dim == 0:
        raise ValueError("DeepCluster requires non-empty features")

    # 按特征尺度设定方差阈值，检测特征塌缩或变化过小。
    scale = max(float(np.mean(np.square(embeddings, dtype=np.float64))), 1.0)
    if np.var(embeddings.astype(np.float64), axis=0).max() <= np.finfo(np.float32).eps * scale:
        raise ValueError("DeepCluster embeddings have collapsed or have negligible variance")
    return embeddings


def _fit_l2_kmeans(
    features: np.ndarray,
    *,
    n_clusters: int = 32,
    seed: int = 42,
) -> tuple[KMeans, np.ndarray, np.ndarray, np.ndarray]:
    """对特征做 L2 归一化与 KMeans，返回聚类器、特征、簇标签及所属中心距离。"""
    features = _validate_embeddings(features)
    if not 2 <= n_clusters <= len(features):
        raise ValueError("DeepCluster requires 2 <= n_clusters <= sample count")

    # 后续原地归一化不能改写调用方的特征。
    features = features.copy()
    # 检查聚类特征的非有限值及近零范数，再逐样本做 L2 归一化。
    norms = np.linalg.norm(features, axis=1)
    if not np.isfinite(features).all() or np.any(norms <= 1e-12):
        raise ValueError("DeepCluster preprocessing produced non-finite or zero-norm features")
    features /= norms[:, None]

    # 拟合 KMeans 并生成簇标签，检查是否存在空簇。
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    assignments = kmeans.fit_predict(features).astype(np.int64)
    counts = np.bincount(assignments, minlength=n_clusters)
    if np.any(counts == 0):
        raise ValueError("DeepCluster produced empty clusters; reduce n_clusters or inspect feature collapse")

    # 计算样本到所属簇中心的欧氏距离，确保结果无 NaN/Inf。
    distances = np.linalg.norm(features - kmeans.cluster_centers_[assignments], axis=1)
    if not np.isfinite(distances).all():
        raise ValueError("DeepCluster produced non-finite centroid distances")
    
    return kmeans, features, assignments, distances


class _CosineClassifier(nn.Module):
    """无偏置余弦分类头：对特征与簇原型同时做 L2 归一化，并按固定尺度缩放 logits。"""

    def __init__(self, in_features: int, n_clusters: int, *, scale: float = 10.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.scale = float(scale)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.empty(n_clusters, in_features, dtype=torch.float32))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # 始终在 float32 下完成余弦归一化与缩放 logits，保证 AMP 下数值稳定。
        normalized_inputs = F.normalize(inputs.float(), dim=-1, eps=self.eps)
        normalized_weight = F.normalize(self.weight.float(), dim=-1, eps=self.eps)
        return self.scale * F.linear(normalized_inputs, normalized_weight)


def _compute_cluster_prototypes(
    features: np.ndarray,
    assignments: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """基于当前轮的 L2 归一化特征计算各簇单位均值原型，用于热启动余弦分类头。"""
    prototypes = np.empty((n_clusters, features.shape[1]), dtype=np.float32)
    for cluster_id in range(n_clusters):
        members = features[assignments == cluster_id]
        prototype = members.mean(axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(prototype))
        # 极端情况下簇内方向恰好抵消导致均值为零时，回退至首个成员方向。
        if not np.isfinite(norm) or norm <= 1e-12:
            prototype = members[0].astype(np.float64, copy=False)
            norm = float(np.linalg.norm(prototype))
        prototypes[cluster_id] = (prototype / norm).astype(np.float32)
    return prototypes


def _augment_stft_batch(
    inputs: torch.Tensor,
    *,
    time_roll: bool,
    noise_std: float,
    generator: torch.Generator,
    base_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """仅在训练期施加保真 STFT 增强：沿时间轴（dim=-1）随机循环平移 + 轻量高斯幅值扰动。"""
    augmented = inputs
    gen_device = generator.device
    if time_roll and augmented.shape[-1] > 1:
        # STFT 张量形状为 (B, C, F, T)，仅滚移时间维以保持频段与滤波器滚降位置不变。
        time_bins = augmented.shape[-1]
        if base_idx is None or base_idx.device != augmented.device or base_idx.numel() != time_bins:
            base_idx = torch.arange(time_bins, device=augmented.device)
        shifts = torch.randint(
            0, time_bins, (augmented.shape[0],), device=gen_device, generator=generator,
        )
        if shifts.device != augmented.device:
            shifts = shifts.to(device=augmented.device, non_blocking=True)
        rolled_idx = (base_idx.unsqueeze(0) - shifts.unsqueeze(1)) % time_bins
        gather_idx = rolled_idx[:, None, None, :].expand_as(augmented)
        augmented = torch.gather(augmented, dim=-1, index=gather_idx)
    if noise_std > 0.0:
        # 直接在生成器所在设备采样噪声，CUDA 下免去每步 CPU->GPU 噪声拷贝。
        noise = torch.randn(
            augmented.shape, device=gen_device, dtype=augmented.dtype, generator=generator,
        )
        if noise.device != augmented.device:
            noise = noise.to(device=augmented.device, non_blocking=True)
        if augmented is inputs:
            augmented = (augmented + noise * noise_std).clamp_(-1.0, 1.0)
        else:
            augmented = augmented.add_(noise, alpha=noise_std).clamp_(-1.0, 1.0)
    return augmented


def _train_deepcluster_epoch(
    model: StftCNN,
    inference_loader: DataLoader,
    assignments: np.ndarray,
    cluster_counts: np.ndarray,
    prototypes: np.ndarray,
    encoder_optimizer: torch.optim.Optimizer,
    *,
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
    cached_stft: torch.Tensor | None = None,
    rgb_lut: torch.Tensor | None = None,
) -> tuple[float, float]:
    """在同一套伪标签下用原型热启动的余弦分类头训练若干内层轮次，返回首/末轮平均损失。"""
    sample_weights = torch.from_numpy(1.0 / cluster_counts[assignments])
    targets_cpu = torch.from_numpy(assignments)
    targets_device = targets_cpu.to(device=device, dtype=torch.long) if cached_stft is not None else None

    head = _CosineClassifier(model.latent_dim, len(cluster_counts), scale=cosine_scale)
    # 轮间簇编号无固定语义，每轮按本轮聚类原型热启动余弦分类头，避免随机梯度破坏编码器。
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(prototypes))
    head.to(device)
    # 分类头权重在前向中会做行归一化，不对其施加 weight decay。
    head_optimizer = _make_adamw(
        head.parameters(),
        lr=learning_rate * head_lr_scale,
        weight_decay=0.0,
        device=device,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=amp_dtype)
        if amp_dtype is not None
        else nullcontext()
    )
    model.train()

    batch_size = int(inference_loader.batch_size or 32)
    sample_count = len(inference_loader.dataset)
    base_idx: torch.Tensor | None = None
    if cached_stft is not None and augment_time_roll and cached_stft.shape[-1] > 1:
        base_idx = torch.arange(cached_stft.shape[-1], device=device)

    # CUDA 预加载路径使用双槽位 pinned staging buffer，避免 index_select 产生未锁页临时张量。
    staging_buffers: list[torch.Tensor] | None = None
    copy_events: list[torch.cuda.Event] | None = None
    event_recorded = [False, False]
    if cached_stft is not None and device.type == "cuda" and sample_count > 0:
        staging_buffers = [
            torch.empty(
                (min(batch_size, sample_count), *cached_stft.shape[1:]),
                dtype=cached_stft.dtype,
                pin_memory=True,
            )
            for _ in range(2)
        ]
        copy_events = [torch.cuda.Event() for _ in range(2)]

    inner_losses: list[float] = []
    for inner_epoch in range(1, inner_epochs + 1):
        # 簇间总权重相同；每个内层轮次使用独立派生种子，避免重复抽取完全相同的样本顺序。
        sampling_generator = torch.Generator().manual_seed(epoch_seed * 1000 + inner_epoch)
        augment_generator = _make_device_generator(device, epoch_seed * 10000 + inner_epoch)

        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        trained_count = 0
        progress_desc = f"DeepCluster epoch {epoch} ({inner_epoch}/{inner_epochs})"

        if cached_stft is not None:
            assert targets_device is not None
            sampled_indices = torch.multinomial(
                sample_weights, sample_count, replacement=True, generator=sampling_generator,
            )
            starts = range(0, sample_count, batch_size)
            for step, start in enumerate(tqdm(starts, desc=progress_desc, leave=False)):
                end = min(start + batch_size, sample_count)
                cur_bs = end - start
                batch_idx = sampled_indices[start:end]
                if staging_buffers is not None and copy_events is not None:
                    slot = step & 1
                    if event_recorded[slot]:
                        copy_events[slot].synchronize()
                    buf = staging_buffers[slot][:cur_bs]
                    torch.index_select(cached_stft, 0, batch_idx, out=buf)
                    inputs = buf.to(device, non_blocking=True)
                    copy_events[slot].record()
                    event_recorded[slot] = True
                else:
                    inputs = torch.index_select(cached_stft, 0, batch_idx).to(
                        device, non_blocking=True,
                    )
                if rgb_lut is not None:
                    inputs = _apply_rgb_lut_batch(inputs, rgb_lut)
                inputs = _augment_stft_batch(
                    inputs,
                    time_roll=augment_time_roll,
                    noise_std=augment_noise_std,
                    generator=augment_generator,
                    base_idx=base_idx,
                )
                if use_channels_last:
                    inputs = inputs.to(memory_format=torch.channels_last)
                labels = targets_device[batch_idx.to(device=device, dtype=torch.long, non_blocking=True)]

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

                # 仅在设备端累计，整轮结束后一次性同步并校验有限性，避免逐批强制同步。
                loss_sum.add_(loss.detach().float() * cur_bs)
                trained_count += cur_bs
        else:
            sampler = WeightedRandomSampler(
                sample_weights, sample_count,
                replacement=True, generator=sampling_generator,
            )
            train_loader = DataLoader(
                inference_loader.dataset,
                batch_size=inference_loader.batch_size,
                sampler=sampler,
                num_workers=inference_loader.num_workers,
                pin_memory=inference_loader.pin_memory,
                collate_fn=inference_loader.collate_fn,
                worker_init_fn=inference_loader.worker_init_fn,
            )
            for inputs, indices in tqdm(train_loader, desc=progress_desc, leave=False):
                inputs = inputs.to(device, non_blocking=True)
                if base_idx is None and augment_time_roll and inputs.shape[-1] > 1:
                    base_idx = torch.arange(inputs.shape[-1], device=device)
                inputs = _augment_stft_batch(
                    inputs,
                    time_roll=augment_time_roll,
                    noise_std=augment_noise_std,
                    generator=augment_generator,
                    base_idx=base_idx,
                )
                if use_channels_last:
                    inputs = inputs.to(memory_format=torch.channels_last)
                # 全局索引先在 CPU 上查伪标签，再将当前批次标签移到训练设备。
                labels = targets_cpu[indices.to(device="cpu", dtype=torch.long)].to(
                    device, non_blocking=True,
                )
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

                # 在设备端累计，只在一轮结束时同步平均损失并校验有限性。
                loss_sum.add_(loss.detach().float() * inputs.shape[0])
                trained_count += inputs.shape[0]

        mean_loss = (loss_sum / trained_count).item()
        if not np.isfinite(mean_loss):
            raise ValueError("DeepCluster training produced non-finite loss")
        inner_losses.append(mean_loss)
    return inner_losses[0], inner_losses[-1]


def train_deepcluster(
    model: StftCNN,
    inference_loader: DataLoader,
    *,
    device: torch.device,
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
    
    if epochs <= 0 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("DeepCluster epochs and learning_rate must be positive")
    if inner_epochs <= 0:
        raise ValueError("DeepCluster inner_epochs must be positive")
    if not np.isfinite(head_lr_scale) or head_lr_scale <= 0:
        raise ValueError("DeepCluster head_lr_scale must be positive")
    if not np.isfinite(cosine_scale) or cosine_scale <= 0:
        raise ValueError("DeepCluster cosine_scale must be positive")
    if not np.isfinite(augment_noise_std) or augment_noise_std < 0:
        raise ValueError("DeepCluster augment_noise_std must be non-negative")
    if inference_loader.batch_size is None or inference_loader.drop_last:
        raise ValueError("DeepCluster inference loader requires batch_size and drop_last=False")
    if (
        not isinstance(inference_loader.sampler, SequentialSampler)
        or len(inference_loader.sampler) != len(inference_loader.dataset)
    ):
        raise ValueError("DeepCluster inference loader requires a complete SequentialSampler")

    amp_dtype = _resolve_amp_dtype(device, use_amp)
    # 实测 cuDNN 在单通道轻量 CNN 上仅 bfloat16 受益于 channels_last；fp32/fp16 开启会触发内核退化。
    use_channels_last = device.type == "cuda" and amp_dtype == torch.bfloat16
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    if use_channels_last:
        model.to(device=device, memory_format=torch.channels_last)
    else:
        model.to(device)

    cached_stft, rgb_lut = _get_cached_dataset_tensors(inference_loader.dataset, device)
    encoder_optimizer = _make_adamw(
        model.parameters(), lr=learning_rate, weight_decay=1e-4, device=device,
    )
    history: list[dict] = []
    previous_assignments: np.ndarray | None = None
    sample_count = len(inference_loader.dataset)

    for epoch in range(1, epochs + 1):
        cluster_seed = seed + epoch - 1

        embeddings = _extract_embeddings(
            model,
            inference_loader,
            device=device,
            amp_dtype=amp_dtype,
            use_channels_last=use_channels_last,
            cached_stft=cached_stft,
            rgb_lut=rgb_lut,
        )
        kmeans, features, assignments, _ = _fit_l2_kmeans(
            embeddings, n_clusters=n_clusters, seed=cluster_seed,
        )

        cluster_counts = np.bincount(assignments, minlength=n_clusters)
        prototypes = _compute_cluster_prototypes(features, assignments, n_clusters)
        epoch_seed = seed + epoch
        inner_loss_start, epoch_loss = _train_deepcluster_epoch(
            model, inference_loader, assignments, cluster_counts, prototypes, encoder_optimizer,
            device=device, learning_rate=learning_rate, epoch=epoch, epoch_seed=epoch_seed,
            inner_epochs=inner_epochs, head_lr_scale=head_lr_scale, cosine_scale=cosine_scale,
            augment_time_roll=augment_time_roll, augment_noise_std=augment_noise_std,
            amp_dtype=amp_dtype, use_channels_last=use_channels_last,
            cached_stft=cached_stft, rgb_lut=rgb_lut,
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
    embeddings = _extract_embeddings(
        model,
        inference_loader,
        device=device,
        amp_dtype=amp_dtype,
        use_channels_last=use_channels_last,
        cached_stft=cached_stft,
        rgb_lut=rgb_lut,
    )
    kmeans, features, assignments, distances = _fit_l2_kmeans(
        embeddings, n_clusters=n_clusters, seed=seed + epochs,
    )

    if use_channels_last:
        # 导出前恢复标准连续内存排布，确保 checkpoint 在任意设备上行为一致。
        model.to(memory_format=torch.contiguous_format)
    model.zero_grad(set_to_none=True)
    return DeepClusterResult(
        model=model,
        kmeans=kmeans,
        embeddings=embeddings,
        features=features,
        assignments=assignments,
        distances=distances,
        history=history,
    )
