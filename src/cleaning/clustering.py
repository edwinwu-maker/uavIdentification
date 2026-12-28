"""以聚类伪标签迭代训练 STFT 编码器（基于全量内存预加载张量），保留独立的最终聚类结果。"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from logging import Logger

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from src.cleaning.diagnostics import TrainingDiagnostics, digest, feature_variances
from src.cleaning.training_runtime import (
    TrainingRuntime,
    extract_embeddings,
    make_adamw,
    make_device_generator,
    maybe_compile_model,
    prepare_runtime,
)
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
    final_initial_nmi: float
    final_reassignment_nmi: float
    sampling_trace: dict[str, np.ndarray] | None = None
    stability: dict | None = None
    execution: dict | None = None


def validate_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """校验聚类输入为无塌缩、有限值的二维 float32 矩阵。"""
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("DeepCluster embeddings must be a finite two-dimensional array")
    if embeddings.shape[0] < 2:
        raise ValueError("DeepCluster requires at least two samples")
    if embeddings.shape[1] == 0:
        raise ValueError("DeepCluster requires non-empty features")
    # 双精度累加平方和，避免生成与特征矩阵等大的平方数组。
    sum_squares = np.einsum("ij,ij->", embeddings, embeddings, dtype=np.float64)
    scale = max(float(sum_squares / embeddings.size), 1.0)
    if feature_variances(embeddings).max() <= np.finfo(np.float32).eps * scale:
        raise ValueError("DeepCluster embeddings have collapsed or have negligible variance")
    return embeddings


def _fit_l2_kmeans(
    features: np.ndarray, *, n_clusters: int = 60, seed: int = 42,
) -> tuple[KMeans, np.ndarray, np.ndarray, np.ndarray]:
    """L2 归一化后拟合 KMeans，返回 (kmeans, 归一化特征, 簇标签, 各簇样本数)。"""
    features = validate_embeddings(features).copy()
    if not 2 <= n_clusters <= len(features):
        raise ValueError("DeepCluster requires 2 <= n_clusters <= sample count")

    norms = np.linalg.norm(features, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("DeepCluster preprocessing produced non-finite or zero-norm features")
    features /= norms[:, None]

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    assignments = kmeans.fit_predict(features).astype(np.int64)
    cluster_counts = np.bincount(assignments, minlength=n_clusters)
    if np.any(cluster_counts == 0):
        raise ValueError("DeepCluster produced empty clusters; reduce n_clusters or inspect feature collapse")
    if not np.isfinite(kmeans.cluster_centers_).all():
        raise ValueError("DeepCluster produced non-finite cluster centers")
    return kmeans, features, assignments, cluster_counts


class _CosineClassifier(nn.Module):
    """无偏置余弦分类头：对特征与簇原型同时 L2 归一化并按固定尺度缩放 logits。"""

    def __init__(self, in_features: int, n_clusters: int, *, scale: float = 10.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.scale, self.eps = float(scale), float(eps)
        self.weight = nn.Parameter(torch.empty(n_clusters, in_features, dtype=torch.float32))
        self.register_buffer("_frozen_norm", None, persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        # 始终在 float32 下完成余弦归一化与缩放 logits，保证 AMP 下数值稳定。
        norm_in = F.normalize(inputs.float(), dim=-1, eps=self.eps)
        # 每个外轮新建分类头。冻结时在首次前向的 autocast 环境中归一化一次。
        norm_w = self._frozen_norm
        if self.weight.requires_grad or norm_w is None:
            norm_w = F.normalize(self.weight.float(), dim=-1, eps=self.eps)
            if not self.weight.requires_grad:
                self._frozen_norm = norm_w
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
    """仅训练期增强：时间循环平移并叠加高斯扰动。"""
    augmented = inputs
    gen_device = generator.device
    batch_size, time_bins = inputs.shape[0], inputs.shape[-1]
    if time_roll and time_bins > 1:
        if base_idx is None or base_idx.device != augmented.device or base_idx.numel() != time_bins:
            base_idx = torch.arange(time_bins, device=augmented.device)
        shifts = torch.randint(0, time_bins, (batch_size,), device=gen_device, generator=generator)
        if shifts.device != augmented.device:
            shifts = shifts.to(device=augmented.device, non_blocking=True)
        rolled_idx = (base_idx.unsqueeze(0) - shifts.unsqueeze(1)) % time_bins
        augmented = torch.gather(augmented, dim=-1, index=rolled_idx[:, None, None, :].expand_as(augmented))
    if noise_std > 0.0:
        noise = torch.randn(augmented.shape, device=gen_device, dtype=augmented.dtype, generator=generator)
        if noise.device != augmented.device:
            noise = noise.to(device=augmented.device, non_blocking=True)
        augmented = augmented + noise * noise_std if augmented is inputs else augmented.add_(noise, alpha=noise_std)
        augmented.clamp_(-1.0, 1.0)
    return augmented


def resolve_sampling_alpha(mode: str, alpha: float | None) -> float:
    if mode == "power" and alpha in (0.5, 0.75, 1.0):
        return alpha
    if mode in ("inverse", "inverse-sqrt") and alpha is None:
        return 1.0 if mode == "inverse" else 0.5
    raise ValueError("cluster_sampling: only power requires and accepts --cluster-sampling-alpha (0.5, 0.75, 1)")


@dataclass(frozen=True)
class EpochConfig:
    """各轮共用的训练参数，诊断记录也取自同一份配置。"""

    batch_size: int
    inner_epochs: int
    learning_rate: float
    head_lr_scale: float
    sampling_alpha: float
    cosine_scale: float
    augment_time_roll: bool
    augment_noise_std: float


class _RetryEagerForward(RuntimeError):
    """仅首批编译前向失败且训练状态未变时，允许切回 eager。"""


def _train_deepcluster_epoch(
    model: nn.Module,
    runtime: TrainingRuntime,
    assignments: np.ndarray,
    cluster_counts: np.ndarray,
    prototypes: np.ndarray,
    encoder_optimizer: torch.optim.Optimizer,
    config: EpochConfig,
    *,
    epoch: int,
    epoch_seed: int,
    sequence: list[str] | None,
    allow_compile_retry: bool = False,
) -> tuple[float, float, float, torch.Tensor]:
    """返回首末内轮损失、末内轮伪标签准确率，以及各样本在全部内轮的抽取次数。"""
    device, amp_dtype = runtime.device, runtime.amp_dtype
    sample_count = len(runtime.stft_tensors)
    inner_epochs = config.inner_epochs
    sample_sizes = cluster_counts[assignments]
    # 保留两个历史配置的浮点计算和抽样序列。
    if config.sampling_alpha == 0.5:
        sample_sizes = np.sqrt(sample_sizes)
    elif config.sampling_alpha == 0.75:
        sample_sizes = np.power(sample_sizes, config.sampling_alpha)
    sample_weights = torch.from_numpy(1.0 / sample_sizes)
    draw_counts = torch.zeros(sample_count, dtype=torch.long, device="cpu")
    targets = torch.from_numpy(assignments).to(device=device, dtype=torch.long)

    head = _CosineClassifier(prototypes.shape[1], len(cluster_counts), scale=config.cosine_scale)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(prototypes))
    head.to(device)
    if config.head_lr_scale == 0:
        # 每个外轮重新计算原型，内轮只冻结权重，保留分类损失到编码器的梯度。
        head.weight.requires_grad_(False)
        head_optimizer = None
    else:
        # 分类头权重前向已做行归一化，不施加 weight decay。
        head_optimizer = make_adamw(
            head.parameters(), lr=config.learning_rate * config.head_lr_scale, weight_decay=0.0, device=device,
        )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    model.train()
    # BatchNorm 可能在首次前向抛错前已更新。只在允许回退时保留首批前的参数与缓冲区。
    initial_state = {k: v.clone() for k, v in model.state_dict().items()} if allow_compile_retry else None

    time_bins = runtime.stft_tensors.shape[-1]
    base_idx = torch.arange(time_bins, device=device) if config.augment_time_roll and time_bins > 1 else None
    inner_losses: list[float] = []
    correct = torch.zeros((), device=device, dtype=torch.long)
    for inner_epoch in range(1, inner_epochs + 1):
        sampling_gen = torch.Generator().manual_seed(epoch_seed * 1000 + inner_epoch)
        # 采样和增强使用独立的随机序列。
        aug_generator = make_device_generator(device, epoch_seed * 10000 + inner_epoch)
        sampled_indices = torch.multinomial(sample_weights, sample_count, replacement=True, generator=sampling_gen)
        if sequence is not None:
            sequence.append(digest(sampled_indices))
        draw_counts += torch.bincount(sampled_indices, minlength=sample_count)
        # 整轮采样下标仅约数十 KiB，一次性拷到 GPU 预索引标签，消除每 batch 的非锁页同步拷贝。
        sampled_indices_gpu = sampled_indices.to(device=device, dtype=torch.long)
        epoch_targets = targets[sampled_indices_gpu]
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)

        for start, end, inputs in runtime.batches(
            config.batch_size, desc=f"DeepCluster epoch {epoch} ({inner_epoch}/{inner_epochs})",
            sampled_indices=sampled_indices, sampled_indices_gpu=sampled_indices_gpu,
        ):
            inputs = _augment_stft_batch(
                inputs, time_roll=config.augment_time_roll, noise_std=config.augment_noise_std,
                base_idx=base_idx, generator=aug_generator,
            )
            if runtime.use_channels_last:
                inputs = inputs.to(memory_format=torch.channels_last)
            labels = epoch_targets[start:end]

            mod_batch = runtime.modulation_batch(start, end, sampled_indices, sampled_indices_gpu)

            encoder_optimizer.zero_grad(set_to_none=True)
            if head_optimizer is not None:
                head_optimizer.zero_grad(set_to_none=True)
            with autocast_ctx:
                try:
                    feats = model(inputs) if mod_batch is None else model(inputs, mod_spectrum=mod_batch)
                except (ValueError, torch.cuda.OutOfMemoryError):
                    raise
                except Exception as exc:
                    if not allow_compile_retry:
                        raise
                    if initial_state is not None:
                        current = model.state_dict()
                        if current.keys() == initial_state.keys() and all(
                            torch.equal(v, initial_state[k]) for k, v in current.items()
                        ):
                            raise _RetryEagerForward(str(exc)) from exc
                    raise RuntimeError(
                        f"Compiled training may have updated state, refusing to replay epoch {epoch}: {exc}"
                    ) from exc
                initial_state = None
                logits = head(feats)
                loss = F.cross_entropy(logits, labels)
            if inner_epoch == inner_epochs:
                correct.add_((logits.detach().argmax(dim=1) == labels).sum())
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(encoder_optimizer)
                if head_optimizer is not None:
                    scaler.step(head_optimizer)
                scaler.update()
            else:
                loss.backward()
                encoder_optimizer.step()
                if head_optimizer is not None:
                    head_optimizer.step()

            loss_sum.add_(loss.detach().float() * inputs.shape[0])

        mean_loss = (loss_sum / sample_count).item()
        if not np.isfinite(mean_loss):
            raise ValueError("DeepCluster training produced non-finite loss")
        inner_losses.append(mean_loss)
    return inner_losses[0], inner_losses[-1], correct.item() / sample_count, draw_counts


def _validate_noise_std(augment_noise_std: float) -> None:
    if not np.isfinite(augment_noise_std) or augment_noise_std < 0:
        raise ValueError("augment_noise_std must be finite and non-negative")


def validate_training_schedule(
    *,
    batch_size: int,
    encode_batch_size: int,
    epochs: int,
    inner_epochs: int,
    n_clusters: int,
    learning_rate: float,
    head_lr_scale: float,
    cosine_scale: float,
) -> None:
    """在读取训练数据或分配设备内存前检查轮次、批量与学习率。"""
    if n_clusters < 2:
        raise ValueError("n_clusters must be >= 2")
    if not np.isfinite(head_lr_scale) or head_lr_scale < 0:
        raise ValueError("DeepCluster head_lr_scale must be finite and non-negative")
    for name, val in (
        ("batch_size", batch_size), ("epochs", epochs), ("inner_epochs", inner_epochs),
        ("learning_rate", learning_rate), ("cosine_scale", cosine_scale),
    ):
        if not np.isfinite(val) or val <= 0:
            raise ValueError(f"DeepCluster {name} must be positive")
    if not isinstance(encode_batch_size, int) or encode_batch_size <= 0:
        raise ValueError("DeepCluster encode_batch_size must be a positive integer")


def train_deepcluster(
    model: StftCNN,
    stft_tensors: torch.Tensor | Callable[[], torch.Tensor],
    *,
    device: torch.device,
    batch_size: int = 64,
    encode_batch_size: int = 64,
    epochs: int = 30,
    n_clusters: int = 60,
    learning_rate: float = 1e-4,
    inner_epochs: int = 3,
    cluster_sampling: str = "inverse",
    cluster_sampling_alpha: float | None = None,
    head_lr_scale: float = 5.0,
    cosine_scale: float = 10.0,
    augment_time_roll: bool = True,
    augment_noise_std: float = 0.0,
    use_amp: bool = True,
    seed: int = 42,
    logger: Logger | None = None,
    save_sampling_trace: bool = False,
    stability: dict | None = None,
    deterministic: bool = False,
) -> DeepClusterResult:
    """以预加载 STFT 张量或一次性加载函数为输入，交替执行编码、聚类和训练。"""
    if callable(stft_tensors):
        stft_tensors = stft_tensors()
    if not isinstance(stft_tensors, torch.Tensor) or stft_tensors.ndim != 4 or stft_tensors.shape[0] < 2:
        raise ValueError("DeepCluster stft_tensors must be a 4D tensor (N, C, H, W) with N >= 2")
    sampling_alpha = resolve_sampling_alpha(cluster_sampling, cluster_sampling_alpha)
    _validate_noise_std(augment_noise_std)
    validate_training_schedule(
        batch_size=batch_size, encode_batch_size=encode_batch_size, epochs=epochs,
        inner_epochs=inner_epochs, n_clusters=n_clusters, learning_rate=learning_rate,
        head_lr_scale=head_lr_scale, cosine_scale=cosine_scale,
    )

    runtime = prepare_runtime(
        model, stft_tensors, device=device, use_amp=use_amp, batch_size=batch_size,
        encode_batch_size=encode_batch_size, cluster_sampling=cluster_sampling,
        augment_noise_std=augment_noise_std, deterministic=deterministic, logger=logger,
    )
    use_channels_last = runtime.use_channels_last
    latent_dim = model.latent_dim
    encoder_optimizer = make_adamw(model.parameters(), lr=learning_rate, weight_decay=1e-4, device=device)
    # 编译局部执行引用而保留原始 model，避免 checkpoint state_dict 出现 _orig_mod. 前缀。
    exec_model: nn.Module = model if deterministic else maybe_compile_model(model, device, logger)
    diagnostics = TrainingDiagnostics(
        stft_tensors, epochs=epochs, save_sampling_trace=save_sampling_trace, stability=stability, logger=logger,
    )
    # 诊断已完成原始输入摘要。流式传输时 runtime 自身仍持有 CPU 张量。
    del stft_tensors
    config = EpochConfig(
        batch_size=batch_size, learning_rate=learning_rate, inner_epochs=inner_epochs,
        sampling_alpha=sampling_alpha, head_lr_scale=head_lr_scale, cosine_scale=cosine_scale,
        augment_time_roll=augment_time_roll, augment_noise_std=augment_noise_std,
    )

    try:
        for epoch in range(1, epochs + 1):
            diagnostics.before_epoch(model)
            try:
                embeddings = extract_embeddings(exec_model, runtime, batch_size=encode_batch_size, latent_dim=latent_dim)
            except Exception as exc:
                if exec_model is model or isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                if logger is not None:
                    logger.warning("DeepCluster compiled encode failed (%s), falling back to eager mode", exc)
                exec_model = model
                embeddings = extract_embeddings(exec_model, runtime, batch_size=encode_batch_size, latent_dim=latent_dim)

            kmeans, features, assignments, cluster_counts = _fit_l2_kmeans(
                embeddings, n_clusters=n_clusters, seed=seed + epoch - 1,
            )
            diagnostics.record_clustering(epoch, embeddings, features, kmeans, assignments)
            prototypes = _compute_cluster_prototypes(features, assignments, n_clusters)

            sequence = [] if stability is not None else None
            try:
                metrics = _train_deepcluster_epoch(
                    exec_model, runtime, assignments, cluster_counts, prototypes, encoder_optimizer, config,
                    epoch=epoch, epoch_seed=seed + epoch, sequence=sequence,
                    allow_compile_retry=exec_model is not model and stability is None,
                )
            except _RetryEagerForward as exc:
                if logger is not None:
                    logger.warning("DeepCluster compiled train failed (%s), falling back to eager mode", exc)
                exec_model = model
                metrics = _train_deepcluster_epoch(
                    exec_model, runtime, assignments, cluster_counts, prototypes, encoder_optimizer, config,
                    epoch=epoch, epoch_seed=seed + epoch, sequence=sequence,
                )
            diagnostics.finish_epoch(
                epoch=epoch, model=model, compiled=exec_model is not model, sequence=sequence,
                metrics=metrics, embeddings=embeddings, features=features, kmeans=kmeans,
                assignments=assignments, cluster_counts=cluster_counts, config=config,
            )

        # 最后一轮更新后重新提取和拟合，避免导出前一轮权重对应的旧伪标签。
        embeddings = extract_embeddings(exec_model, runtime, batch_size=encode_batch_size, latent_dim=latent_dim)
        kmeans, features, assignments, _ = _fit_l2_kmeans(
            embeddings, n_clusters=n_clusters, seed=seed + epochs,
        )
        # 仅最终审核需要逐样本距离，训练轮无需构造全量中心差值矩阵。
        distances = np.linalg.norm(features - kmeans.cluster_centers_[assignments], axis=1)
        if not np.isfinite(distances).all():
            raise ValueError("DeepCluster produced non-finite centroid distances")
    finally:
        # 在清空缓存前释放常驻显存缓冲、预计算调制谱和编译引用。
        del runtime, exec_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if use_channels_last:
        model.to(memory_format=torch.contiguous_format)
    model.zero_grad(set_to_none=True)
    final_initial_nmi, final_reassignment_nmi = diagnostics.finish_training(features, kmeans, assignments)
    return DeepClusterResult(
        model, kmeans, embeddings, features, assignments, distances, diagnostics.history,
        final_initial_nmi, final_reassignment_nmi,
        sampling_trace=diagnostics.sampling_trace,
    )
