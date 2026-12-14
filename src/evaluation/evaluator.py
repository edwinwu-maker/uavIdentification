import torch
from tqdm import tqdm


def evaluate(model, dataloader, criterion, device, desc="Evaluating", *, return_predictions=False):
    """在关闭梯度的评估模式下计算平均损失与准确率，可选返回预测与真实标签数组。"""
    model.eval()
    loss_sum, count, correct = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc=desc, leave=False, unit="batch"):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            batch_size = inputs.size(0)
            loss_sum += loss.item() * batch_size
            count += batch_size
            correct += (preds == labels).sum().item()
            if return_predictions:
                all_preds.append(preds.cpu())
                all_labels.append(labels.cpu())

    avg_loss, acc = loss_sum / count, correct / count
    if not return_predictions:
        return avg_loss, acc
    return avg_loss, acc, torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()
