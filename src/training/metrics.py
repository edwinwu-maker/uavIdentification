import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.utils.plot import import_pyplot


def save_confusion_matrix_image(cm, save_path, title="Confusion Matrix", class_labels=None):
    """保存带计数标注的混淆矩阵 PNG（300 DPI）并释放 Figure。"""
    plt = import_pyplot(show=False)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    class_labels = np.arange(cm.shape[0]) if class_labels is None else np.asarray(class_labels)
    if len(class_labels) != cm.shape[0]:
        raise ValueError("class_labels length must match confusion matrix size")
    ax.set(
        title=title, xlabel="Predicted Label", ylabel="True Label",
        xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]),
        xticklabels=class_labels, yticklabels=class_labels,
    )

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black", fontsize=7)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def compute_metrics(preds, labels):
    """计算 accuracy 及 macro precision/recall/F1（未定义项按 0 处理）。"""
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="macro", zero_division=0),
        "recall": recall_score(labels, preds, average="macro", zero_division=0),
        "f1": f1_score(labels, preds, average="macro", zero_division=0),
    }
