"""以聚类伪标签迭代训练 STFT 编码器，保留独立的最终聚类结果。"""

from __future__ import annotations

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


@torch.inference_mode()
def _extract_embeddings(
    model: StftCNN,
    loader: DataLoader,
    *,
    device: torch.device,
) -> np.ndarray:
    """提取 CNN 特征，按完整数据集的全局索引写回；调用后保持 eval 模式。"""
    model.eval()

    # 预分配矩阵 (样本数, 特征维度)
    embeddings = torch.empty(
        (len(loader.dataset), model.latent_dim), device=device, dtype=torch.float32,
    )

    # input(B, C, 256, 256), indices(B)
    for inputs, indices in tqdm(loader, desc="Encoding STFT", leave=False):
        latent = model(inputs.to(device, non_blocking=True))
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
        normalized_inputs = F.normalize(inputs, dim=-1, eps=self.eps)
        normalized_weight = F.normalize(self.weight, dim=-1, eps=self.eps)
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
) -> torch.Tensor:
    """仅在训练期施加保真 STFT 增强：沿时间轴（dim=-1）随机循环平移 + 轻量高斯幅值扰动。"""
    augmented = inputs
    if time_roll and augmented.shape[-1] > 1:
        # STFT 张量形状为 (B, C, F, T)，仅滚移时间维以保持频段与滤波器滚降位置不变。
        time_bins = augmented.shape[-1]
        base_idx = torch.arange(time_bins, device=augmented.device)
        shifts = torch.randint(0, time_bins, (augmented.shape[0],), generator=generator).to(
            device=augmented.device, non_blocking=True,
        )
        rolled_idx = (base_idx.unsqueeze(0) - shifts.unsqueeze(1)) % time_bins
        gather_idx = rolled_idx[:, None, None, :].expand_as(augmented)
        augmented = torch.gather(augmented, dim=-1, index=gather_idx)
    if noise_std > 0.0:
        # 在 CPU 上按确定性生成器采样噪声再迁移至训练设备，保证跨 CPU/CUDA/MPS 可复现。
        noise = torch.randn(augmented.shape, generator=generator, dtype=augmented.dtype).to(
            device=augmented.device, non_blocking=True,
        )
        augmented = (augmented + noise * noise_std).clamp(-1.0, 1.0)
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
) -> tuple[float, float]:
    """在同一套伪标签下用原型热启动的余弦分类头训练若干内层轮次，返回首/末轮平均损失。"""
    targets = torch.from_numpy(assignments)
    sample_weights = torch.from_numpy(1.0 / cluster_counts[assignments])

    head = _CosineClassifier(model.latent_dim, len(cluster_counts), scale=cosine_scale)
    # 轮间簇编号无固定语义，每轮按本轮聚类原型热启动余弦分类头，避免随机梯度破坏编码器。
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(prototypes))
    head.to(device)
    # 分类头权重在前向中会做行归一化，不对其施加 weight decay。
    head_optimizer = torch.optim.AdamW(
        head.parameters(), lr=learning_rate * head_lr_scale, weight_decay=0.0,
    )
    model.train()

    inner_losses: list[float] = []
    for inner_epoch in range(1, inner_epochs + 1):
        # 簇间总权重相同；每个内层轮次使用独立派生种子，避免重复抽取完全相同的样本顺序。
        sampling_generator = torch.Generator().manual_seed(epoch_seed * 1000 + inner_epoch)
        augment_generator = torch.Generator().manual_seed(epoch_seed * 10000 + inner_epoch)
        sampler = WeightedRandomSampler(
            sample_weights, len(inference_loader.dataset),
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

        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        trained_count = 0
        progress_desc = f"DeepCluster epoch {epoch} ({inner_epoch}/{inner_epochs})"
        for inputs, indices in tqdm(train_loader, desc=progress_desc, leave=False):
            inputs = inputs.to(device, non_blocking=True)
            inputs = _augment_stft_batch(
                inputs,
                time_roll=augment_time_roll,
                noise_std=augment_noise_std,
                generator=augment_generator,
            )
            # 全局索引先在 CPU 上查伪标签，再将当前批次标签移到训练设备。
            labels = targets[indices.to(device="cpu", dtype=torch.long)].to(device, non_blocking=True)
            encoder_optimizer.zero_grad(set_to_none=True)
            head_optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(model(inputs)), labels)
            if not torch.isfinite(loss):
                raise ValueError("DeepCluster training produced non-finite loss")

            loss.backward()
            encoder_optimizer.step()
            head_optimizer.step()

            # 在设备端累计，只在一轮结束时同步平均损失。
            loss_sum.add_(loss.detach() * inputs.shape[0])
            trained_count += inputs.shape[0]
        inner_losses.append((loss_sum / trained_count).item())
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

    model.to(device)
    encoder_optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    history: list[dict] = []
    previous_assignments: np.ndarray | None = None
    sample_count = len(inference_loader.dataset)

    for epoch in range(1, epochs + 1):
        cluster_seed = seed + epoch - 1

        embeddings = _extract_embeddings(model, inference_loader, device=device)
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
    embeddings = _extract_embeddings(model, inference_loader, device=device)
    kmeans, features, assignments, distances = _fit_l2_kmeans(
        embeddings, n_clusters=n_clusters, seed=seed + epochs,
    )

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
