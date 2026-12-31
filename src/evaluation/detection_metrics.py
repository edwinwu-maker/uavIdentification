"""100 ms 图传检测的虚警阈值、窗级指标和分来源曲线。"""

from decimal import Decimal
from pathlib import Path

import numpy as np

from src.utils.plot import import_pyplot


SOURCES = ("paired_opposite", "background")


def calibrate_threshold(opposite_scores, background_scores, alpha=0.05) -> float:
    """原始验证集的两个负例来源分别限制虚警，统一使用 score > threshold。"""
    if not 0 <= alpha < 1:
        raise ValueError("alpha must be in [0, 1)")
    thresholds = []
    for scores in (opposite_scores, background_scores):
        scores = np.asarray(scores, dtype=np.float64)
        if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
            raise ValueError("Each negative source needs a non-empty vector of finite scores")
        # 允许 k 次误报，阈值取第 k+1 高，阈值处并列全部判阴。
        k = int(Decimal(str(alpha)) * len(scores))
        thresholds.append(float(np.sort(scores)[-k - 1]))
    return max(thresholds)


def detected(scores, threshold):
    """阈值处并列判阴，适用于单窗分数或整批数组。"""
    return scores > threshold


def binary_metrics(labels, scores, threshold) -> dict:
    """单类子集仅报告计数和有定义的检出率或虚警率。"""
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.ndim != 1 or labels.shape != scores.shape or not np.isin(labels, [0, 1]).all():
        raise ValueError("Expected aligned binary labels and scores")
    if not np.isfinite(threshold) or not np.isfinite(scores).all():
        raise ValueError("Scores and threshold must be finite")

    positive = labels == 1
    hits = detected(scores, threshold)
    tp = int(np.count_nonzero(positive & hits))
    fp = int(np.count_nonzero(~positive & hits))
    fn = int(positive.sum()) - tp
    tn = len(labels) - tp - fp - fn
    pd = tp / (tp + fn) if tp + fn else None
    pfa = fp / (fp + tn) if fp + tn else None
    both = pd is not None and pfa is not None
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": (tp + tn) / len(labels) if both else None,
        "balanced_accuracy": (pd + 1 - pfa) / 2 if both else None,
        "pd": pd, "pfa": pfa,
        "precision": tp / (tp + fp) if both and tp + fp else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if both else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if both else None,
    }


def plot_curves(rows: list[dict], output_dir: Path) -> None:
    """分别输出 R 和估计 SNR 曲线。原始录波作为单独散点，不赋予虚构的 dB 值。"""
    plt = import_pyplot(show=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "all": "All windows", "paired_opposite": "Positives + opposite channel",
        "background": "Positives + T0000", "positive": "All eligible positives",
    }
    metrics = {"accuracy": "Accuracy", "pd": "Detection rate", "pfa": "False alarm rate"}
    models = sorted({r["model"] for r in rows})
    for condition, title in (
        ("ratio", "Recording / added noise power R (dB)"),
        ("snr", "Estimated in-band SNR (dB)"),
    ):
        data = [r for r in rows if r["condition"] == condition]
        levels = sorted({float(r["db"]) for r in data})
        if not levels:
            continue
        originals = [r for r in rows if r["condition"] == "original"]
        data.extend(originals)
        raw = levels[-1] + (levels[-1] - levels[-2] if len(levels) > 1 else 1)
        panels = [
            (source, metric) for source in sources for metric in metrics
            if any(r["source"] == source and r.get(metric) is not None for r in data)
        ]
        if not panels:
            continue
        if condition == "snr" and any(s in SOURCES for s, _ in panels):
            title += "   |   Approximate same-RF matching"
        cols = 2 if len(panels) == 4 else min(len(panels), 3)
        height = (len(panels) + cols - 1) // cols
        fig = plt.figure(figsize=(max(7, 5 * cols), 3 * height + 0.8))
        grid = fig.add_gridspec(height, 6)
        fig.suptitle(title, fontsize=13)
        handles = {}
        for index, (source, metric) in enumerate(panels):
            row, col = divmod(index, cols)
            width = 6 // min(cols, len(panels) - row * cols)
            ax = fig.add_subplot(grid[row, col * width:(col + 1) * width])
            for i, model in enumerate(models):
                series = {
                    r["db"]: r[metric] for r in data
                    if r["source"] == source and r["model"] == model and r.get(metric) is not None
                }
                if not series:
                    continue
                style = dict(color=f"C{i % 10}", marker="os^Dv"[i % 5], markersize=4)
                line, = ax.plot(levels, [series.get(db, np.nan) for db in levels], **style)
                handles[model] = line
                if None in series:
                    ax.plot(raw, series[None], **style)
            ticks = levels + ([raw] if originals else [])
            ax.set_xticks(ticks, [f"{x:g}" if x != raw else "Raw" for x in ticks])
            group = sources[source]
            if condition == "snr" and source in SOURCES:
                group = "Opposite-channel pairs" if source == "paired_opposite" else "T0000 pairs"
            ax.set_title(f"{group}  /  {metrics[metric]}", fontsize=10)
            # 虚警率通常远小于检出率，保留低虚警区间内的变化。
            top = min(1.02, max(0.1, ax.get_ylim()[1])) if metric == "pfa" else 1.02
            ax.set_ylim(-0.02 * top, top)
            ax.grid(alpha=0.25)
        fig.legend(handles.values(), handles.keys(), ncol=min(len(handles), 5), loc="lower center")
        fig.tight_layout(rect=(0, 0.5 / (3 * height + 0.8), 1, 1))
        fig.savefig(output_dir / f"{condition}_curves.png", dpi=150)
        plt.close(fig)
