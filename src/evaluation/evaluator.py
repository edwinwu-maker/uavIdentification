import torch
from tqdm import tqdm

_METRIC_BATCHES = 32


def evaluate(model, dataloader, criterion, device, desc="Evaluating", *, return_predictions=False):
    """在关闭梯度的评估模式下计算平均损失与准确率，可选返回预测与真实标签数组。"""
    model.eval()
    loss_sum, count, correct = 0.0, 0, 0
    all_preds, all_labels = [], []
    losses, sizes, hits = [], [], []
    pending_preds, pending_labels = [], []

    def flush():
        nonlocal loss_sum, correct
        if not losses:
            return
        # 分块回传标量，仍按原批次顺序用 Python 浮点数加权，避免改变早停指标。
        for value, size in zip(torch.stack(losses).tolist(), sizes):
            loss_sum += value * size
        correct += sum(torch.stack(hits).tolist())
        if return_predictions:
            all_preds.append(torch.cat(pending_preds).cpu())
            all_labels.append(torch.cat(pending_labels).cpu())
            pending_preds.clear()
            pending_labels.clear()
        losses.clear()
        sizes.clear()
        hits.clear()

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc=desc, leave=False, unit="batch"):
            inputs = inputs.to(device, non_blocking=True)
            if return_predictions:
                pending_labels.append(labels)
            labels = labels.to(device, non_blocking=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            batch_size = inputs.size(0)
            losses.append(loss.reshape(()))
            sizes.append(batch_size)
            count += batch_size
            hits.append((preds == labels).sum())
            if return_predictions:
                pending_preds.append(preds)
            if len(losses) == _METRIC_BATCHES:
                flush()
        flush()

    avg_loss, acc = loss_sum / count, correct / count
    if not return_predictions:
        return avg_loss, acc
    return avg_loss, acc, torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()
