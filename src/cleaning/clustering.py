"""以聚类伪标签迭代训练 STFT 编码器（基于全量内存预加载张量），保留独立的最终聚类结果。"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from functools import partial
from dataclasses import dataclass
import importlib.util
from logging import Logger

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans, kmeans_plusplus
from threadpoolctl import threadpool_limits
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from tqdm import tqdm

from src.models import StftCNN


@dataclass
class _SphericalFit:
    n_clusters: int
    cluster_centers_: np.ndarray
    inertia_: float


@dataclass
class DeepClusterResult:
    """保存训练后的编码器、特征、聚类结果及训练历史。"""

    model: StftCNN
    kmeans: KMeans | _SphericalFit
    embeddings: np.ndarray
    features: np.ndarray
    assignments: np.ndarray
    distances: np.ndarray
    history: list[dict]
    final_initial_nmi: float
    final_reassignment_nmi: float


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


def _maybe_compile_model(
    model: StftCNN,
    device: torch.device,
    logger: Logger | None,
) -> nn.Module:
    """在具备 Triton 与 Volta+ 架构的 CUDA 上启用 torch.compile；否则静默回退 eager。"""
    if device.type != "cuda" or not hasattr(torch, "compile"):
        return model
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except RuntimeError:
        return model
    if major < 7:
        return model
    # Windows CUDA 往往未安装 Triton，先探测避免 Inductor 在首轮前向报错。
    if importlib.util.find_spec("triton") is None:
        if logger is not None:
            logger.info("DeepCluster torch.compile skipped: triton not available, using eager mode")
        return model
    try:
        compiled = torch.compile(model)
        if logger is not None:
            logger.info("DeepCluster enabled torch.compile (Inductor) for CUDA execution")
        return compiled
    except Exception as exc:
        if logger is not None:
            logger.warning("DeepCluster torch.compile unavailable (%s), falling back to eager mode", exc)
        return model


class _PinnedStagingQueue:
    """CUDA 双槽位 pinned buffer + 独立 copy_stream 异步预取；非 CUDA 直接传输。"""

    def __init__(self, max_batch: int, sample_shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> None:
        self._device, self._slot, self._recorded = device, 0, [False, False]
        enabled = device.type == "cuda" and max_batch > 0
        self._buffers = (
            [torch.empty((max_batch, *sample_shape), dtype=dtype, pin_memory=True) for _ in range(2)]
            if enabled else None
        )
        self._events = [torch.cuda.Event() for _ in range(2)] if enabled else None
        self._copy_stream = torch.cuda.Stream(device=device) if enabled else None

    def enqueue(
        self, source: torch.Tensor, indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.cuda.Event | None]:
        """在独立 copy_stream 发起异步 H2D 拷贝，返回 (目标设备张量, 就绪事件)。"""
        if self._buffers is None or self._events is None or self._copy_stream is None:
            batch = source if indices is None else torch.index_select(source, 0, indices)
            return batch.to(self._device, non_blocking=True), None
        slot, self._slot = self._slot, self._slot ^ 1
        if self._recorded[slot]:
            # 仅等待该槽位上一次 H2D DMA 完成，不阻塞在计算流前反向之后。
            self._events[slot].synchronize()
        batch_len = source.shape[0] if indices is None else indices.shape[0]
        buf = self._buffers[slot][:batch_len]
        if indices is None:
            buf.copy_(source)
        else:
            torch.index_select(source, 0, indices, out=buf)
        with torch.cuda.stream(self._copy_stream):
            tensor = buf.to(self._device, non_blocking=True)
            self._events[slot].record(self._copy_stream)
        self._recorded[slot] = True
        return tensor, self._events[slot]

    def consume(self, tensor: torch.Tensor, event: torch.cuda.Event | None) -> torch.Tensor:
        """在当前计算流上建立对 copy_stream 拷贝完成的 GPU 侧依赖并登记跨流生命周期。"""
        if event is not None and self._device.type == "cuda":
            compute_stream = torch.cuda.current_stream(self._device)
            compute_stream.wait_event(event)
            tensor.record_stream(compute_stream)
        return tensor

    def transfer(self, source: torch.Tensor, indices: torch.Tensor | None = None) -> torch.Tensor:
        tensor, event = self.enqueue(source, indices)
        return self.consume(tensor, event)


@torch.inference_mode()
def _precompute_modulation_spectra(
    model: StftCNN,
    stft_tensors: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    use_channels_last: bool,
) -> torch.Tensor:
    """无噪声扰动时调制谱对时间循环平移严格不变，全量 FP32 预计算一次复用。"""
    sample_count = stft_tensors.shape[0]
    chunk_size = max(batch_size, 128)
    first_batch = stft_tensors[: min(chunk_size, sample_count)].to(device=device, dtype=torch.float32)
    first_spec = model.modulation._modulation_spectrum(first_batch)
    spec_shape = (sample_count, *first_spec.shape[1:])
    spec_nbytes = int(np.prod(spec_shape)) * first_spec.element_size()

    # CUDA 空闲显存充足时直接常驻 GPU（7815 样本仅 ~488 MiB），否则留在 CPU。
    target_device = device
    if device.type == "cuda":
        free_vram, _ = torch.cuda.mem_get_info(device)
        if free_vram < spec_nbytes + 4 * 1024**3:
            target_device = torch.device("cpu")

    spectra = torch.empty(spec_shape, dtype=first_spec.dtype, device=target_device)
    if use_channels_last and target_device.type == "cuda":
        spectra = spectra.to(memory_format=torch.channels_last)
    spectra[: first_spec.shape[0]].copy_(first_spec, non_blocking=(target_device.type == "cuda"))

    for start in range(first_spec.shape[0], sample_count, chunk_size):
        end = min(start + chunk_size, sample_count)
        batch = stft_tensors[start:end].to(device=device, dtype=torch.float32)
        spec = model.modulation._modulation_spectrum(batch)
        spectra[start:end].copy_(spec, non_blocking=(target_device.type == "cuda"))
    return spectra


def _try_pin_dataset_to_cuda(
    stft_tensors: torch.Tensor,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    has_precomputed_mod: bool,
    max_batch: int,
    logger: Logger | None,
) -> torch.Tensor:
    """显存充裕时将数据集常驻 CUDA VRAM，彻底消除每轮 CPU 随机 gather 与 PCIe 传输。"""
    if device.type != "cuda" or stft_tensors.device.type == "cuda":
        return stft_tensors
    # 调制谱已以 FP32 预计算且启用 bf16 AMP 时，主干输入可直接以 bf16 常驻显存（显存减半、数值等价）。
    resident_dtype = (
        torch.bfloat16
        if amp_dtype == torch.bfloat16 and has_precomputed_mod
        else stft_tensors.dtype
    )
    needed_bytes = stft_tensors.numel() * torch.empty((), dtype=resident_dtype).element_size()
    # 按批大小与精度预留激活、梯度、优化器及 cuDNN/Inductor 工作区显存。
    per_sample_act = 64 * 1024 * 1024 if amp_dtype == torch.bfloat16 else 128 * 1024 * 1024
    reserve_bytes = max(4 * 1024**3, max_batch * per_sample_act + 1536 * 1024**2)
    free_vram, total_vram = torch.cuda.mem_get_info(device)
    if free_vram < needed_bytes + reserve_bytes:
        if logger is not None:
            logger.info(
                "DeepCluster streaming STFT via async pinned copy_stream (need %.2f GiB + %.2f GiB reserve, free %.2f / %.2f GiB)",
                needed_bytes / 1024**3, reserve_bytes / 1024**3, free_vram / 1024**3, total_vram / 1024**3,
            )
        return stft_tensors

    gpu_stft = torch.empty(stft_tensors.shape, dtype=resident_dtype, device=device)
    for start in range(0, stft_tensors.shape[0], 256):
        end = min(start + 256, stft_tensors.shape[0])
        gpu_stft[start:end].copy_(stft_tensors[start:end], non_blocking=True)
    torch.cuda.synchronize(device)
    if logger is not None:
        logger.info(
            "DeepCluster pinned full STFT dataset to %s (%s, %.2f GiB)",
            device, resident_dtype, needed_bytes / 1024**3,
        )
    return gpu_stft


@torch.inference_mode()
def _extract_embeddings(
    model: nn.Module,
    stft_tensors: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
    latent_dim: int | None = None,
    amp_dtype: torch.dtype | None = None,
    use_channels_last: bool = False,
    mod_spectra: torch.Tensor | None = None,
    staging: _PinnedStagingQueue | None = None,
) -> np.ndarray:
    """提取全量 CNN 特征并按全局顺序返回；调用后保持 eval 模式。"""
    model.eval()
    sample_count = stft_tensors.shape[0]
    dim = model.latent_dim if latent_dim is None else latent_dim
    embeddings = torch.empty((sample_count, dim), device=device, dtype=torch.float32)
    autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    is_resident = stft_tensors.device == device
    if not is_resident and staging is None:
        staging = _PinnedStagingQueue(min(batch_size, sample_count), stft_tensors.shape[1:], stft_tensors.dtype, device)

    starts = list(range(0, sample_count, batch_size))
    prefetched: tuple[torch.Tensor, torch.cuda.Event | None] | None = None
    if not is_resident and starts:
        assert staging is not None
        prefetched = staging.enqueue(stft_tensors[starts[0] : min(starts[0] + batch_size, sample_count)])

    for step, start in enumerate(tqdm(starts, desc="Encoding STFT", leave=False)):
        end = min(start + batch_size, sample_count)
        if is_resident:
            inputs = stft_tensors[start:end]
        else:
            assert staging is not None and prefetched is not None
            cur_tensor, cur_event = prefetched
            if step + 1 < len(starts):
                next_start = starts[step + 1]
                prefetched = staging.enqueue(stft_tensors[next_start : min(next_start + batch_size, sample_count)])
            else:
                prefetched = None
            inputs = staging.consume(cur_tensor, cur_event)
        if use_channels_last:
            inputs = inputs.to(memory_format=torch.channels_last)

        if mod_spectra is None:
            with autocast_ctx:
                embeddings[start:end] = model(inputs).to(dtype=torch.float32)
        else:
            mod_batch = mod_spectra[start:end]
            if mod_batch.device != device:
                mod_batch = mod_batch.to(device=device, non_blocking=True)
            if use_channels_last:
                mod_batch = mod_batch.to(memory_format=torch.channels_last)
            with autocast_ctx:
                embeddings[start:end] = model(inputs, mod_spectrum=mod_batch).to(dtype=torch.float32)
    return embeddings.cpu().numpy()


def compute_mod_distance_share(
    features: np.ndarray,
    fused_embedding_dim: int,
    mod_embedding_dim: int,
) -> float:
    """计算调制分支在 L2 特征总方差（等价两两平方距离）中的占比。"""
    if mod_embedding_dim <= 0:
        return 0.0
    variance = features.var(axis=0, dtype=np.float64)
    total = float(variance.sum())
    if total <= 0.0:
        return 0.0
    return float(variance[fused_embedding_dim:].sum() / total)


@contextmanager
def stft_embedding_encoder(
    model: nn.Module, *, device: torch.device, batch_size: int, use_amp: bool,
):
    """多个输入块共用编码配置，只在进入和退出时调整模型内存格式。"""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    amp_dtype = _resolve_amp_dtype(device, use_amp)
    use_channels_last = device.type == "cuda" and amp_dtype == torch.bfloat16
    if use_channels_last:
        model.to(device=device, memory_format=torch.channels_last)
    else:
        model.to(device)
    try:
        yield partial(
            _extract_embeddings, model, batch_size=batch_size, device=device,
            amp_dtype=amp_dtype, use_channels_last=use_channels_last,
        )
    finally:
        if use_channels_last:
            model.to(memory_format=torch.contiguous_format)
        if device.type == "cuda":
            torch.cuda.empty_cache()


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


def _unit_features(features: np.ndarray, n_clusters: int) -> np.ndarray:
    features = _validate_embeddings(features).copy()
    if not 2 <= n_clusters <= len(features):
        raise ValueError("DeepCluster requires 2 <= n_clusters <= sample count")

    norms = np.linalg.norm(features, axis=1)
    if not np.isfinite(features).all() or np.any(norms <= 1e-12):
        raise ValueError("DeepCluster preprocessing produced non-finite or zero-norm features")
    features /= norms[:, None]

    return features


def _fit_spherical_kmeans(
    features: np.ndarray, *, n_clusters: int = 60, seed: int = 42,
) -> tuple[_SphericalFit, np.ndarray, np.ndarray, np.ndarray]:
    """球面 Lloyd 迭代，取十次初始化中总余弦相似度最高的收敛解。"""
    features = _unit_features(features, n_clusters)
    rng = np.random.RandomState(seed)
    best = None
    best_score = -np.inf
    # 小矩阵频繁相乘，避免 BLAS 多线程调度开销；退出后恢复原设置。
    with threadpool_limits(limits=1, user_api="blas"):
        for _ in range(10):
            centers, _ = kmeans_plusplus(features, n_clusters, random_state=rng)
            previous = None
            for _ in range(300):
                similarities = features @ centers.T
                labels = similarities.argmax(axis=1)
                if np.array_equal(labels, previous):
                    score = similarities.max(axis=1).sum(dtype=np.float64)
                    if score > best_score:
                        best_score = score
                        best = centers, labels
                    break

                counts = np.bincount(labels, minlength=n_clusters)
                # 空簇或相互抵消的向量使球面均值无定义，放弃该次初始化。
                if counts.min() == 0:
                    break
                starts = np.cumsum(counts) - counts
                ordered = features[np.argsort(labels, kind="stable")]
                sums = np.add.reduceat(ordered, starts, axis=0, dtype=np.float64)
                norms = np.linalg.norm(sums, axis=1)
                if np.any(norms <= 1e-12):
                    break
                centers = (sums / norms[:, None]).astype(features.dtype)
                previous = labels

    if best is None:
        raise ValueError("No converged spherical K-Means fit with non-empty clusters and nonzero centers")
    centers, labels = best
    # 审核继续使用欧氏弦长，保持与原距离字段的契约一致。
    distances = np.linalg.norm(features - centers[labels], axis=1)
    inertia = float(np.sum(distances ** 2, dtype=np.float64))
    return _SphericalFit(n_clusters, centers, inertia), features, labels.astype(np.int64), distances


def _fit_l2_kmeans(
    features: np.ndarray, *, n_clusters: int = 60, seed: int = 42,
) -> tuple[KMeans, np.ndarray, np.ndarray, np.ndarray]:
    """L2 归一化后拟合 KMeans，返回 (kmeans, 归一化特征, 簇标签, 所属中心距离)。"""
    features = _unit_features(features, n_clusters)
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
    noise_std_range: tuple[float, float] | None = None,
    time_mask_prob: float = 0.0,
    time_mask_width: tuple[int, int] = (24, 64),
    mask_generator: torch.Generator | None = None,
    sigma_generator: torch.Generator | None = None,
) -> torch.Tensor:
    """仅训练期增强：时间循环平移、按样本遮挡一段时间，再叠加高斯扰动。"""
    augmented = inputs
    gen_device = generator.device
    batch_size, time_bins = inputs.shape[0], inputs.shape[-1]
    if (time_roll and time_bins > 1) or time_mask_prob > 0.0:
        if base_idx is None or base_idx.device != augmented.device or base_idx.numel() != time_bins:
            base_idx = torch.arange(time_bins, device=augmented.device)
    if time_roll and time_bins > 1:
        shifts = torch.randint(0, time_bins, (batch_size,), device=gen_device, generator=generator)
        if shifts.device != augmented.device:
            shifts = shifts.to(device=augmented.device, non_blocking=True)
        rolled_idx = (base_idx.unsqueeze(0) - shifts.unsqueeze(1)) % time_bins
        augmented = torch.gather(augmented, dim=-1, index=rolled_idx[:, None, None, :].expand_as(augmented))
    if time_mask_prob > 0.0:
        mask_gen = generator if mask_generator is None else mask_generator
        apply, width_draw, start_draw = torch.rand(
            (3, batch_size, 1), device=mask_gen.device, generator=mask_gen,
        ).to(device=inputs.device, non_blocking=True).unbind(0)
        lo, hi = time_mask_width
        widths = lo + (width_draw * (hi - lo + 1)).long()
        starts = (start_draw * (time_bins - widths + 1)).long()
        mask = (apply < time_mask_prob) & (base_idx >= starts) & (base_idx < starts + widths)
        # 所有频行共用不跨边界的时间段，逐行用加噪前的 P20 填充，避免零值制造假能量。
        floor = torch.quantile(augmented.float(), 0.2, dim=-1, keepdim=True).to(dtype=inputs.dtype)
        augmented = torch.where(mask[:, None, None, :], floor, augmented)
    if noise_std > 0.0 or (noise_std_range is not None and noise_std_range[1] > 0.0):
        noise = torch.randn(augmented.shape, device=gen_device, dtype=augmented.dtype, generator=generator)
        if noise.device != augmented.device:
            noise = noise.to(device=augmented.device, non_blocking=True)
        if noise_std_range is not None:
            sigma_gen = generator if sigma_generator is None else sigma_generator
            sigma = torch.empty((batch_size, 1, 1, 1), device=sigma_gen.device).uniform_(
                *noise_std_range, generator=sigma_gen,
            )
            noise.mul_(sigma.to(device=inputs.device, dtype=inputs.dtype, non_blocking=True))
            augmented = augmented + noise if augmented is inputs else augmented.add_(noise)
        else:
            augmented = augmented + noise * noise_std if augmented is inputs else augmented.add_(noise, alpha=noise_std)
        augmented.clamp_(-1.0, 1.0)
    return augmented


def _train_deepcluster_epoch(
    model: nn.Module,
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
    num_views: int = 1,
    auxiliary_heads: list[tuple[np.ndarray, np.ndarray]] | None = None,
    head_losses: list[float] | None = None,
    latent_dim: int | None = None,
    inner_epochs: int = 3,
    cluster_sampling: str = "inverse",
    head_lr_scale: float = 5.0,
    cosine_scale: float = 10.0,
    augment_time_roll: bool = True,
    augment_noise_std: float = 0.0,
    augment_noise_std_range: tuple[float, float] | None = None,
    augment_time_mask_prob: float = 0.0,
    augment_time_mask_width: tuple[int, int] = (24, 64),
    label_smoothing: float = 0.0,
    amp_dtype: torch.dtype | None = None,
    use_channels_last: bool = False,
    mod_spectra: torch.Tensor | None = None,
    staging: _PinnedStagingQueue | None = None,
) -> tuple[float, float, float, float, torch.Tensor]:
    """返回首末内轮损失、末内轮硬 CE 和伪标签准确率，以及各样本在全部内轮的抽取次数。"""
    sample_count = stft_tensors.shape[0]
    sample_sizes = cluster_counts[assignments]
    if cluster_sampling == "inverse-sqrt":
        # 降低极小簇的重复抽取次数，同时保留对小簇的偏重。
        sample_sizes = np.sqrt(sample_sizes)
    sample_weights = torch.from_numpy(1.0 / sample_sizes)
    draw_counts = torch.zeros(sample_count, dtype=torch.long, device="cpu")
    dim = model.latent_dim if latent_dim is None else latent_dim
    heads, targets = [], []
    for partition, centers in [(assignments, prototypes), *(auxiliary_heads or ())]:
        targets.append(torch.as_tensor(partition, device=device, dtype=torch.long))
        classifier = _CosineClassifier(dim, len(centers), scale=cosine_scale)
        classifier.requires_grad_(head_lr_scale != 0)
        with torch.no_grad():
            classifier.weight.copy_(torch.from_numpy(centers))
        heads.append(classifier.to(device))
    head = heads[0]
    if head_lr_scale == 0:
        # 每个外轮重新计算原型，内轮只冻结权重，保留分类损失到编码器的梯度。
        head_optimizer = None
    else:
        # 分类头权重前向已做行归一化，不施加 weight decay。
        head_optimizer = _make_adamw(head.parameters(), lr=learning_rate * head_lr_scale, weight_decay=0.0, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    autocast_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    model.train()

    base_idx = torch.arange(stft_tensors.shape[-1], device=device) if augment_time_roll and stft_tensors.shape[-1] > 1 else None
    is_resident = stft_tensors.device == device
    if not is_resident and staging is None:
        staging = _PinnedStagingQueue(min(batch_size, sample_count), stft_tensors.shape[1:], stft_tensors.dtype, device)
    starts = list(range(0, sample_count, batch_size))

    inner_losses: list[float] = []
    hard_sum = torch.zeros((), device=device, dtype=torch.float32)
    correct = torch.zeros((), device=device, dtype=torch.long)
    for inner_epoch in range(1, inner_epochs + 1):
        sampling_gen = torch.Generator().manual_seed(epoch_seed * 1000 + inner_epoch)
        # 独立随机流保证新增增强不改变原来的平移量和像素噪声序列。
        aug_seed = epoch_seed * 10000 + inner_epoch
        # 视图 A 保留原随机序列，B 使用同一内轮中独立的种子段。
        generators = [
            dict(generator=_make_device_generator(device, seed),
                 mask_generator=_make_device_generator(device, seed + 1000) if augment_time_mask_prob else None,
                 sigma_generator=_make_device_generator(device, seed + 2000) if augment_noise_std_range else None)
            for seed in (aug_seed, aug_seed + 5000)[:num_views]
        ]
        sampled_indices = torch.multinomial(sample_weights, sample_count, replacement=True, generator=sampling_gen)
        draw_counts += torch.bincount(sampled_indices, minlength=sample_count)
        # 整轮采样下标仅约数十 KiB，一次性拷到 GPU 预索引标签，消除每 batch 的非锁页同步拷贝。
        sampled_indices_gpu = sampled_indices.to(device=device, dtype=torch.long)
        epoch_targets = [t[sampled_indices_gpu] for t in targets]
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        if len(heads) > 1:
            per_head_sum = torch.zeros(len(heads), device=device)

        prefetched: tuple[torch.Tensor, torch.cuda.Event | None] | None = None
        if not is_resident and starts:
            assert staging is not None
            prefetched = staging.enqueue(
                stft_tensors, sampled_indices[starts[0] : min(starts[0] + batch_size, sample_count)],
            )

        for step, start in enumerate(tqdm(
            starts, desc=f"DeepCluster epoch {epoch} ({inner_epoch}/{inner_epochs})", leave=False
        )):
            end = min(start + batch_size, sample_count)
            if is_resident:
                inputs = stft_tensors.index_select(0, sampled_indices_gpu[start:end])
            else:
                assert staging is not None and prefetched is not None
                cur_tensor, cur_event = prefetched
                if step + 1 < len(starts):
                    next_start = starts[step + 1]
                    prefetched = staging.enqueue(
                        stft_tensors, sampled_indices[next_start : min(next_start + batch_size, sample_count)],
                    )
                else:
                    prefetched = None
                inputs = staging.consume(cur_tensor, cur_event)

            views = [_augment_stft_batch(
                inputs, time_roll=augment_time_roll, noise_std=augment_noise_std, base_idx=base_idx,
                noise_std_range=augment_noise_std_range, time_mask_prob=augment_time_mask_prob,
                time_mask_width=augment_time_mask_width, **rng,
            ) for rng in generators]
            inputs = views[0] if num_views == 1 else torch.cat(views)
            del views
            if use_channels_last:
                inputs = inputs.to(memory_format=torch.channels_last)
            batch_targets = [t[start:end] for t in epoch_targets]
            if num_views > 1:
                batch_targets = [t.repeat(num_views) for t in batch_targets]
            labels = batch_targets[0]

            mod_batch: torch.Tensor | None = None
            if mod_spectra is not None:
                if mod_spectra.device == device:
                    mod_batch = mod_spectra.index_select(0, sampled_indices_gpu[start:end])
                else:
                    mod_batch = mod_spectra.index_select(0, sampled_indices[start:end]).to(device=device, non_blocking=True)
                if num_views > 1:
                    mod_batch = torch.cat([mod_batch] * num_views)
                if use_channels_last:
                    mod_batch = mod_batch.to(memory_format=torch.channels_last)

            encoder_optimizer.zero_grad(set_to_none=True)
            if head_optimizer is not None:
                head_optimizer.zero_grad(set_to_none=True)
            with autocast_ctx:
                feats = model(inputs) if mod_batch is None else model(inputs, mod_spectrum=mod_batch)
                logits = head(feats)
                primary_loss = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
                loss = primary_loss
                if len(heads) > 1:
                    losses = torch.stack([primary_loss] + [
                        F.cross_entropy(h(feats), y, label_smoothing=label_smoothing)
                        for h, y in zip(heads[1:], batch_targets[1:])
                    ])
                    loss = losses.mean()
                    per_head_sum.add_(losses.detach().float() * labels.numel())
            if inner_epoch == inner_epochs:
                hard = F.cross_entropy(logits.detach().float(), labels) if label_smoothing else primary_loss.detach()
                hard_sum.add_(hard.float() * labels.numel())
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

        view_count = sample_count * num_views
        mean_loss = (loss_sum / view_count).item()
        if not np.isfinite(mean_loss):
            raise ValueError("DeepCluster training produced non-finite loss")
        inner_losses.append(mean_loss)
    if head_losses is not None:
        head_losses[:] = (per_head_sum / view_count).tolist() if len(heads) > 1 else [inner_losses[-1]]
    return inner_losses[0], inner_losses[-1], (hard_sum / view_count).item(), correct.item() / view_count, draw_counts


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


def validate_training_options(
    noise_std: float,
    noise_range: tuple[float, float] | None,
    mask_prob: float,
    mask_width: tuple[int, int],
    label_smoothing: float,
    warmup_epochs: int,
    time_bins: int,
) -> None:
    """命令行预加载前和直接训练调用共用相同的增强与优化参数约束。"""
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("augment_noise_std must be finite and non-negative")
    if noise_range is not None:
        if noise_std:
            raise ValueError("augment_noise_std and augment_noise_std_range are mutually exclusive")
        if len(noise_range) != 2 or not np.isfinite(noise_range).all() or not 0 <= noise_range[0] <= noise_range[1]:
            raise ValueError("augment_noise_std_range requires finite 0 <= MIN <= MAX")
    if not 0 <= mask_prob <= 1:
        raise ValueError("augment_time_mask_prob must be in [0, 1]")
    if (len(mask_width) != 2 or any(type(w) is not int for w in mask_width)
            or not 1 <= mask_width[0] <= mask_width[1] < time_bins):
        raise ValueError("augment_time_mask_width requires integers 1 <= MIN <= MAX < time bins")
    if not 0 <= label_smoothing < 1:
        raise ValueError("label_smoothing must be in [0, 1)")
    if type(warmup_epochs) is not int or warmup_epochs < 0:
        raise ValueError("warmup_epochs must be a non-negative integer")


def train_deepcluster(
    model: StftCNN,
    stft_tensors: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 64,
    encode_batch_size: int = 64,
    epochs: int = 30,
    n_clusters: int = 60,
    kmeans_mode: str = "l2",
    num_views: int = 1,
    prototype_heads: tuple[int, ...] | None = None,
    learning_rate: float = 1e-4,
    inner_epochs: int = 3,
    cluster_sampling: str = "inverse",
    head_lr_scale: float = 5.0,
    cosine_scale: float = 10.0,
    augment_time_roll: bool = True,
    augment_noise_std: float = 0.0,
    augment_noise_std_range: tuple[float, float] | None = None,
    augment_time_mask_prob: float = 0.0,
    augment_time_mask_width: tuple[int, int] = (24, 64),
    label_smoothing: float = 0.0,
    warmup_epochs: int = 0,
    use_amp: bool = True,
    seed: int = 42,
    logger: Logger | None = None,
) -> DeepClusterResult:
    """基于预加载 STFT 张量交替执行编码、聚类伪标签与余弦分类头训练。"""
    if kmeans_mode not in ("l2", "spherical"):
        raise ValueError(f"Unknown kmeans_mode: {kmeans_mode}")
    fit_clusters = _fit_spherical_kmeans if kmeans_mode == "spherical" else _fit_l2_kmeans
    if not isinstance(stft_tensors, torch.Tensor) or stft_tensors.ndim != 4 or stft_tensors.shape[0] < 2:
        raise ValueError("DeepCluster stft_tensors must be a 4D tensor (N, C, H, W) with N >= 2")
    if cluster_sampling not in ("inverse", "inverse-sqrt"):
        raise ValueError(f"Unknown cluster_sampling: {cluster_sampling}")
    validate_training_schedule(
        batch_size=batch_size, encode_batch_size=encode_batch_size, epochs=epochs,
        inner_epochs=inner_epochs, n_clusters=n_clusters, learning_rate=learning_rate,
        head_lr_scale=head_lr_scale, cosine_scale=cosine_scale,
    )
    validate_training_options(
        augment_noise_std, augment_noise_std_range, augment_time_mask_prob, augment_time_mask_width,
        label_smoothing, warmup_epochs, stft_tensors.shape[-1],
    )
    sample_count = stft_tensors.shape[0]
    if type(num_views) is not int or num_views not in (1, 2):
        raise ValueError("num_views must be 1 or 2")
    # 相同 K 可重复；首次匹配的 K 为主头，其余按输入顺序作为辅助头。
    auxiliary_ks = list(prototype_heads) if prototype_heads is not None else []
    if prototype_heads is not None:
        if n_clusters not in auxiliary_ks:
            raise ValueError("prototype_heads must include n_clusters")
        if any(type(k) is not int or not 2 <= k <= sample_count for k in auxiliary_ks):
            raise ValueError("prototype_heads requires 2 <= K <= active sample count")
        auxiliary_ks.remove(n_clusters)
        if head_lr_scale != 0:
            raise ValueError("prototype_heads requires head_lr_scale=0")

    amp_dtype = _resolve_amp_dtype(device, use_amp)
    if logger is not None:
        logger.info(
            "DeepCluster batch_size=%d, encode_batch_size=%d, amp_dtype=%s, cluster_sampling=%s",
            batch_size, encode_batch_size, amp_dtype, cluster_sampling,
        )
    # 实测 cuDNN 在单通道轻量 CNN 上仅 bfloat16 受益于 channels_last；fp32/fp16 会退化。
    use_channels_last = device.type == "cuda" and amp_dtype == torch.bfloat16
    if device.type == "cuda":
        _enable_cuda_tf32()
        torch.backends.cudnn.benchmark = True
    if use_channels_last:
        model.to(device=device, memory_format=torch.channels_last)
    else:
        model.to(device)

    # 增强在设备端展开，只为训练激活预留多视图显存，传输缓冲仍按原始样本数分配。
    staging_batch = min(max(batch_size, encode_batch_size), sample_count)
    max_batch = max(staging_batch, min(batch_size, sample_count) * num_views)
    # 只有纯时间平移可复用原谱；遮挡或加噪时两路必须使用同一个增强视图。
    max_noise = augment_noise_std_range[1] if augment_noise_std_range else augment_noise_std
    mod_spectra: torch.Tensor | None = None
    if max_noise == 0.0 and augment_time_mask_prob == 0.0 and hasattr(model, "modulation"):
        mod_spectra = _precompute_modulation_spectra(
            model, stft_tensors, batch_size=encode_batch_size, device=device, use_channels_last=use_channels_last,
        )
        if logger is not None:
            logger.info(
                "DeepCluster precomputed FP32 modulation spectra on %s (%.1f MiB)",
                mod_spectra.device, mod_spectra.nbytes / (1024 * 1024),
            )

    train_stft = _try_pin_dataset_to_cuda(
        stft_tensors, device=device, amp_dtype=amp_dtype,
        has_precomputed_mod=mod_spectra is not None, max_batch=max_batch, logger=logger,
    )
    # 仅在流式传输路径创建一次锁页双缓冲并跨全部轮次复用，避免重复 cudaHostAlloc。
    staging = (
        None
        if train_stft.device == device
        else _PinnedStagingQueue(staging_batch, train_stft.shape[1:], train_stft.dtype, device)
    )

    encoder_optimizer = _make_adamw(model.parameters(), lr=learning_rate, weight_decay=1e-4, device=device)
    # 编译局部执行引用而保留原始 model，避免 checkpoint state_dict 出现 _orig_mod. 前缀。
    exec_model: nn.Module = _maybe_compile_model(model, device, logger)
    history: list[dict] = []
    initial_assignments: np.ndarray | None = None
    previous_assignments: np.ndarray | None = None
    runtime_kwargs = dict(
        latent_dim=model.latent_dim,
        device=device,
        amp_dtype=amp_dtype,
        use_channels_last=use_channels_last,
        mod_spectra=mod_spectra,
        staging=staging,
    )

    try:
        for epoch in range(1, epochs + 1):
            try:
                embeddings = _extract_embeddings(exec_model, train_stft, batch_size=encode_batch_size, **runtime_kwargs)
            except Exception as exc:
                if exec_model is model or isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                if logger is not None:
                    logger.warning("DeepCluster compiled encode failed (%s), falling back to eager mode", exc)
                exec_model = model
                embeddings = _extract_embeddings(exec_model, train_stft, batch_size=encode_batch_size, **runtime_kwargs)

            primary_seed = seed + epoch - 1
            kmeans, features, assignments, _ = fit_clusters(embeddings, n_clusters=n_clusters, seed=primary_seed)
            cluster_counts = np.bincount(assignments, minlength=n_clusters)
            prototypes = _compute_cluster_prototypes(features, assignments, n_clusters)
            auxiliary_heads = []
            head_losses: list[float] = []
            for index, k in enumerate(auxiliary_ks, start=1):
                # 独立局部种子使同 K 头也能探索不同分区，主头仍决定采样和最终导出。
                _, _, labels, _ = fit_clusters(embeddings, n_clusters=k, seed=primary_seed + 10000 * index)
                auxiliary_heads.append((labels, _compute_cluster_prototypes(features, labels, k)))

            if initial_assignments is None:
                initial_assignments = assignments.copy()
            epoch_lr = learning_rate * min(epoch / warmup_epochs, 1.0) if warmup_epochs else learning_rate
            for group in encoder_optimizer.param_groups:
                group["lr"] = epoch_lr

            train_kwargs = dict(
                batch_size=batch_size, learning_rate=epoch_lr, epoch=epoch, epoch_seed=seed + epoch,
                num_views=num_views, auxiliary_heads=auxiliary_heads, head_losses=head_losses,
                inner_epochs=inner_epochs, cluster_sampling=cluster_sampling,
                head_lr_scale=head_lr_scale, cosine_scale=cosine_scale,
                augment_time_roll=augment_time_roll, augment_noise_std=augment_noise_std,
                augment_noise_std_range=augment_noise_std_range, augment_time_mask_prob=augment_time_mask_prob,
                augment_time_mask_width=augment_time_mask_width, label_smoothing=label_smoothing, **runtime_kwargs,
            )
            try:
                metrics = _train_deepcluster_epoch(
                    exec_model, train_stft, assignments, cluster_counts, prototypes, encoder_optimizer, **train_kwargs,
                )
            except Exception as exc:
                # 多视图显存不足时停止，避免整轮回退重放已经完成的优化步。
                if exec_model is model or isinstance(exc, (ValueError, torch.cuda.OutOfMemoryError)):
                    raise
                if logger is not None:
                    logger.warning("DeepCluster compiled train failed (%s), falling back to eager mode", exc)
                exec_model = model
                metrics = _train_deepcluster_epoch(
                    exec_model, train_stft, assignments, cluster_counts, prototypes, encoder_optimizer, **train_kwargs,
                )
            inner_loss_start, epoch_loss, hard_ce, accuracy, draw_counts = metrics
            seen_count = torch.count_nonzero(draw_counts).item()

            mod_dim = int(getattr(model, "mod_embedding_dim", 0))
            fused_dim = int(getattr(model, "fused_embedding_dim", 0))
            mod_distance_share = compute_mod_distance_share(features, fused_dim, mod_dim)
            epoch_metrics = {
                "epoch": epoch,
                "loss": epoch_loss,
                "hard_ce": hard_ce,
                "pseudo_label_accuracy": accuracy,
                "encoder_lr": epoch_lr,
                "head_lr": epoch_lr * head_lr_scale,
                # 步数截至本轮训练结束，聚类指标对应本轮更新前。
                "optimizer_steps": epoch * inner_epochs * len(range(0, sample_count, batch_size)),
                "initial_nmi": float(normalized_mutual_info_score(initial_assignments, assignments)),
                "inner_loss_start": inner_loss_start,
                "inner_loss_end": epoch_loss,
                "inertia": float(kmeans.inertia_),
                "cluster_counts": cluster_counts.tolist(),
                "min_cluster_size": int(cluster_counts.min()),
                "largest_cluster_fraction": float(cluster_counts.max() / sample_count),
                "sampling_coverage": seen_count / sample_count,
                "max_sample_draws": draw_counts.max().item(),
                "unseen_sample_count": sample_count - seen_count,
                "feature_std_mean": float(embeddings.std(axis=0).mean()),
                "feature_norm_mean": float(np.linalg.norm(embeddings, axis=1).mean()),
                "mod_distance_share": mod_distance_share,
                "reassignment_nmi": None if previous_assignments is None else float(
                    normalized_mutual_info_score(previous_assignments, assignments)
                ),
            }
            if auxiliary_heads:
                head_metrics = []
                for index, (labels, centers) in enumerate([(assignments, prototypes), *auxiliary_heads]):
                    k = len(centers)
                    head_metrics.append({
                        "n_clusters": k,
                        "seed": primary_seed + 10000 * index,
                        "min_cluster_size": int(np.bincount(labels, minlength=k).min()),
                        "loss": head_losses[index],
                        "ari_to_primary": float(adjusted_rand_score(assignments, labels)) if index else 1.0,
                    })
                epoch_metrics["prototype_heads"] = head_metrics
                if logger is not None:
                    logger.info("DeepCluster epoch %d | prototype_heads (primary first): %s", epoch, head_metrics)
            history.append(epoch_metrics)
            previous_assignments = assignments
            if logger is not None:
                mod_suffix = f" | mod_share: {mod_distance_share:.4f}" if mod_dim > 0 else ""
                logger.info(
                    "DeepCluster epoch %d | loss: %.6f -> %.6f | largest_cluster: %.3f | feat_norm: %.3f | NMI: %s"
                    " | hard_ce: %.6f | acc: %.4f | initial_NMI: %.4f | encoder_lr: %g | head_lr: %g"
                    " | sampling_coverage: %.4f | max_sample_draws: %d | unseen_sample_count: %d | min_cluster_size: %d%s",
                    epoch, inner_loss_start, epoch_loss,
                    epoch_metrics["largest_cluster_fraction"], epoch_metrics["feature_norm_mean"],
                    epoch_metrics["reassignment_nmi"], hard_ce, accuracy, epoch_metrics["initial_nmi"],
                    epoch_lr, epoch_metrics["head_lr"],
                    epoch_metrics["sampling_coverage"], epoch_metrics["max_sample_draws"],
                    epoch_metrics["unseen_sample_count"], epoch_metrics["min_cluster_size"],
                    mod_suffix,
                )

        # 最后一轮更新后重新提取和拟合，避免导出前一轮权重对应的旧伪标签。
        embeddings = _extract_embeddings(exec_model, train_stft, batch_size=encode_batch_size, **runtime_kwargs)
        kmeans, features, assignments, distances = fit_clusters(embeddings, n_clusters=n_clusters, seed=seed + epochs)
    finally:
        # 显式释放常驻显存缓冲与预计算调制谱，避免影响后续脚本阶段。
        del train_stft, mod_spectra, staging, exec_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if use_channels_last:
        model.to(memory_format=torch.contiguous_format)
    model.zero_grad(set_to_none=True)
    final_initial_nmi = float(normalized_mutual_info_score(initial_assignments, assignments))
    final_reassignment_nmi = float(normalized_mutual_info_score(previous_assignments, assignments))
    return DeepClusterResult(
        model, kmeans, embeddings, features, assignments, distances, history, final_initial_nmi, final_reassignment_nmi,
    )
