"""记录 DeepCluster 每轮指标、采样轨迹和可选的稳定性诊断。"""

from __future__ import annotations

import hashlib
from logging import Logger
from typing import TYPE_CHECKING

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

if TYPE_CHECKING:
    from src.cleaning.clustering import EpochConfig


def digest(*arrays: np.ndarray | torch.Tensor) -> str:
    hasher = hashlib.sha256()
    for a in arrays:
        if isinstance(a, torch.Tensor):
            a = a.detach().cpu().contiguous().numpy()
        hasher.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return hasher.hexdigest()


def feature_variances(features: np.ndarray) -> np.ndarray:
    """按列分块做双精度方差统计，不为全量特征分配双精度中心化矩阵。"""
    variances = np.empty(features.shape[1], dtype=np.float64)
    for start in range(0, features.shape[1], 32):
        cols = slice(start, start + 32)
        variances[cols] = features[:, cols].var(axis=0, dtype=np.float64)
    return variances


def compute_mod_distance_share(
    features: np.ndarray,
    fused_embedding_dim: int,
    mod_embedding_dim: int,
) -> float:
    """计算调制分支在 L2 特征总方差（等价两两平方距离）中的占比。"""
    if mod_embedding_dim <= 0:
        return 0.0
    variance = feature_variances(features)
    total = float(variance.sum())
    if total <= 0.0:
        return 0.0
    return float(variance[fused_embedding_dim : fused_embedding_dim + mod_embedding_dim].sum() / total)


def _sampling_stats(labels, sizes, draw_counts):
    draws = draw_counts.numpy()
    totals = np.bincount(labels, weights=draws, minlength=len(sizes)).astype(np.int64)
    seen = np.bincount(labels[draws > 0], minlength=len(sizes))
    seen_count = int(seen.sum())
    max_draws = int(draws.max())
    low = np.full(len(sizes), max_draws)
    high = np.zeros_like(low)
    np.minimum.at(low, labels, draws)
    np.maximum.at(high, labels, draws)
    p95, p99 = np.percentile(draws, [95, 99])
    return {
        "sample_draws_p95": float(p95),
        "sample_draws_p99": float(p99),
        "cluster_draw_counts": totals.tolist(),
        "cluster_sampling_coverage": (seen / np.maximum(sizes, 1)).tolist(),
        "max_intra_cluster_draw_gap": int((high - low).max()),
        "avoidable_repeat_count": int((np.minimum(sizes, totals) - seen).sum()),
        "sampling_coverage": seen_count / len(labels),
        "max_sample_draws": max_draws,
        "unseen_sample_count": len(labels) - seen_count,
    }


class TrainingDiagnostics:
    """按训练顺序记录诊断数据，不持有模型或预加载的输入张量。"""

    def __init__(
        self, stft_tensors: torch.Tensor, *, epochs: int, save_sampling_trace: bool,
        stability: dict | None, logger: Logger | None,
    ) -> None:
        self.history: list[dict] = []
        self._logger = logger
        self._initial_assignments: np.ndarray | None = None
        self._previous_assignments: np.ndarray | None = None
        self._stability = stability
        if stability is not None:
            stability["input"] = digest(stft_tensors)
            stability.update({name: [] for name in (
                "before", "raw", "normalized", "centers", "sequence", "after", "compiled",
            )})
        self.sampling_trace: dict[str, np.ndarray] | None = None
        if save_sampling_trace:
            self.sampling_trace = {
                key: np.empty((epochs, len(stft_tensors)), dtype=np.int64)
                for key in ("assignments", "draw_counts")
            }

    def before_epoch(self, model: torch.nn.Module) -> None:
        if self._stability is not None:
            self._stability["before"].append(digest(*model.state_dict().values()))

    def record_clustering(
        self, epoch: int, embeddings: np.ndarray, features: np.ndarray, kmeans: KMeans, assignments: np.ndarray,
    ) -> None:
        stability = self._stability
        if stability is not None:
            stability["raw"].append(digest(embeddings))
            stability["normalized"].append(digest(features))
            stability["centers"].append(kmeans.cluster_centers_.copy())
            if epoch in (1, 2, 3, 5, 10, 15, 20, 25, 30):
                stability[f"features_{epoch}"] = features.copy()
        if self._initial_assignments is None:
            self._initial_assignments = assignments.copy()

    def finish_epoch(
        self, *, epoch: int, model: torch.nn.Module, compiled: bool, sequence: list[str] | None,
        metrics: tuple[float, float, float, torch.Tensor], embeddings: np.ndarray, features: np.ndarray,
        kmeans: KMeans, assignments: np.ndarray, cluster_counts: np.ndarray, config: EpochConfig,
    ) -> None:
        sample_count = len(assignments)
        stability = self._stability
        inner_loss_start, epoch_loss, accuracy, draw_counts = metrics
        if stability is not None:
            stability["sequence"].append(sequence)
            stability["after"].append(digest(*model.state_dict().values()))
            stability["compiled"].append(compiled)

        mod_dim = int(getattr(model, "mod_embedding_dim", 0))
        fused_dim = int(getattr(model, "fused_embedding_dim", 0))
        mod_distance_share = compute_mod_distance_share(features, fused_dim, mod_dim)
        epoch_metrics = {
            "epoch": epoch,
            "loss": epoch_loss,
            "hard_ce": epoch_loss,  # 保留旧报告字段，训练损失即硬标签交叉熵。
            "pseudo_label_accuracy": accuracy,
            "encoder_lr": config.learning_rate,
            "head_lr": config.learning_rate * config.head_lr_scale,
            "head_frozen": config.head_lr_scale == 0,
            "sampling_alpha": config.sampling_alpha,
            # 步数截至本轮训练结束，聚类指标对应本轮更新前。
            "optimizer_steps": epoch * config.inner_epochs * len(range(0, sample_count, config.batch_size)),
            "initial_nmi": float(normalized_mutual_info_score(self._initial_assignments, assignments)),
            "inner_loss_start": inner_loss_start,
            "inner_loss_end": epoch_loss,
            "inertia": float(kmeans.inertia_),
            "cluster_counts": cluster_counts.tolist(),
            "min_cluster_size": int(cluster_counts.min()),
            "largest_cluster_fraction": float(cluster_counts.max() / sample_count),
            **_sampling_stats(assignments, cluster_counts, draw_counts),
            "feature_std_mean": float(embeddings.std(axis=0).mean()),
            "feature_norm_mean": float(np.linalg.norm(embeddings, axis=1).mean()),
            "mod_distance_share": mod_distance_share,
            "reassignment_nmi": None if self._previous_assignments is None else float(
                normalized_mutual_info_score(self._previous_assignments, assignments)
            ),
        }
        # 保存本轮训练使用的伪标签，最后一次重新聚类不参与抽样。
        if self.sampling_trace is not None:
            self.sampling_trace["assignments"][epoch - 1] = assignments
            self.sampling_trace["draw_counts"][epoch - 1] = draw_counts.numpy()
        self.history.append(epoch_metrics)
        self._previous_assignments = assignments
        if self._logger is not None:
            mod_suffix = f" | mod_share: {mod_distance_share:.4f}" if mod_dim > 0 else ""
            self._logger.info(
                "DeepCluster epoch %d | loss: %.6f -> %.6f | largest_cluster: %.3f | feat_norm: %.3f | NMI: %s"
                " | hard_ce: %.6f | acc: %.4f | initial_NMI: %.4f | encoder_lr: %g | head_lr: %g | sampling_alpha: %g | head_frozen: %s"
                " | sampling_coverage: %.4f | max_sample_draws: %d | unseen_sample_count: %d | min_cluster_size: %d%s",
                epoch, inner_loss_start, epoch_loss,
                epoch_metrics["largest_cluster_fraction"], epoch_metrics["feature_norm_mean"],
                epoch_metrics["reassignment_nmi"], epoch_loss, accuracy, epoch_metrics["initial_nmi"],
                config.learning_rate, epoch_metrics["head_lr"], epoch_metrics["sampling_alpha"], epoch_metrics["head_frozen"],
                epoch_metrics["sampling_coverage"], epoch_metrics["max_sample_draws"],
                epoch_metrics["unseen_sample_count"], epoch_metrics["min_cluster_size"],
                mod_suffix,
            )

    def finish_training(
        self, features: np.ndarray, kmeans: KMeans, assignments: np.ndarray,
    ) -> tuple[float, float]:
        """比较最后一次更新后重新拟合的标签与首轮、末轮训练伪标签。"""
        if self._stability is not None:
            self._stability.update(features_final=features, final_centers=kmeans.cluster_centers_, final_labels=assignments)
        final_initial_nmi = float(normalized_mutual_info_score(self._initial_assignments, assignments))
        final_reassignment_nmi = float(normalized_mutual_info_score(self._previous_assignments, assignments))
        return final_initial_nmi, final_reassignment_nmi
