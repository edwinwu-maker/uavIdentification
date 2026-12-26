"""冻结子带特征上的弱监督多实例线性探针。"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, softmax


_TEMPERATURE = 0.25
_SCORE_BATCH_SIZE = 256


def _pool(logits):
    # 平滑最大值减去带数对应的偏移，保证八个相同 logit 汇聚后不变。
    return _TEMPERATURE * (logsumexp(logits / _TEMPERATURE, axis=1) - np.log(logits.shape[1]))


def band_scores(features: np.ndarray, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """返回全部样本的子带分值 [N,8] 和图级概率 [N]。子带分值未独立校准。"""
    return fit_band_probe(features, rows)(features)


def _normalize(features):
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (128, 8) or not np.isfinite(x).all():
        raise ValueError("Expected finite [N,128,8] band features aligned with rows")
    # 全图共用一个子带 L2 范数的均方根，避免逐带归一化抵消 AL 的调制增益。
    scale = np.sqrt(np.sum(x * x, axis=1).mean(axis=1))
    if np.any(scale <= 1e-12):
        raise ValueError("Zero-norm bag")
    return x.transpose(0, 2, 1) / scale[:, None, None]


def fit_band_probe(features: np.ndarray, rows: list[dict]):
    """仅用原始训练样本拟合，返回可对多组干预特征重复评分的固定探针。"""
    x = _normalize(features)
    if len(x) != len(rows):
        raise ValueError("Expected features aligned with rows")
    fit = np.array([r["split"] == "train" for r in rows], dtype=bool)
    labels = [r["signal_class"] for r in rows if r["split"] == "train"]
    if not set(labels) <= {"P1", "P2", "N1"}:
        raise ValueError("Invalid training class")
    y = np.array([label != "N1" for label in labels], dtype=int)
    counts = np.bincount(y, minlength=2)
    if not counts.all():
        raise ValueError("Need both training classes")
    weights = len(y) / (2 * counts[y])
    train = x if fit.all() else x[fit]

    def objective(theta):
        # 用图级标签计算平衡交叉熵，仅对共享线性权重加 L2，偏置不正则化。
        w = theta[:-1]
        logits = train @ w + theta[-1]
        bag = _pool(logits)
        loss = weights @ (np.logaddexp(0, bag) - y * bag) + 0.5 * (w @ w)
        residual = weights * (expit(bag) - y)
        grad = residual[:, None] * softmax(logits / _TEMPERATURE, axis=1)
        return loss, np.r_[np.einsum("nb,nbd->d", grad, train) + w, residual.sum()]

    result = minimize(objective, np.zeros(x.shape[-1] + 1), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(f"MIL probe failed: {result.message}")

    def probe(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # 保留拟合和评分的双精度，只按批展开 [N,128,8]，全量仅保存每条的 8 个 logit。
        batches = max(1, (len(features) + _SCORE_BATCH_SIZE - 1) // _SCORE_BATCH_SIZE)
        logits = np.concatenate([
            _normalize(batch) @ result.x[:-1] for batch in np.array_split(features, batches)
        ])
        logits += result.x[-1]
        return expit(logits), expit(_pool(logits))

    return probe
