from dataclasses import dataclass

import torch
from tqdm import tqdm

from src.evaluation.evaluator import evaluate
from src.training.model_io import save_model

_GPU_LOSS_BATCHES = 32


@dataclass
class TrainResult:
    """最佳验证准确率、实际结束轮次及已保存权重的路径。"""

    best_val_acc: float
    stopped_epoch: int
    model_path: str


def _train_one_epoch(model, train_loader, optimizer, criterion, device, epoch):
    """执行一轮训练，返回按实际样本数加权的平均损失。"""
    model.train()
    loss_sum, count = 0.0, 0
    group_losses = torch.device(device).type in ("cuda", "mps")
    losses, sizes = [], []

    def show_loss(value):
        batch_bar.set_postfix({"batch_loss": f"{value:.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.6f}"})

    def flush():
        nonlocal loss_sum
        # 只延后标量回传，保持每步更新以及 Python 浮点数逐批加权的顺序。
        values = torch.stack(losses).tolist()
        for value, size in zip(values, sizes):
            loss_sum += value * size
        show_loss(values[-1])
        losses.clear()
        sizes.clear()

    with tqdm(total=len(train_loader), desc=f"Epoch {epoch}", leave=False, unit="batch") as batch_bar:
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()

            batch_size = inputs.size(0)
            count += batch_size
            if group_losses:
                losses.append(loss.detach().reshape(()))
                sizes.append(batch_size)
                if len(losses) == _GPU_LOSS_BATCHES:
                    flush()
            else:
                batch_loss = loss.item()
                loss_sum += batch_loss * batch_size
                show_loss(batch_loss)
            batch_bar.update()
        if losses:
            flush()
    return loss_sum / count


def train_model(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    epochs,
    patience,
    model_path_or_name,
    logger=None,
    train_desc="Training Epochs",
    eval_desc="Evaluating",
):
    """执行训练、验证与早停，仅在验证准确率严格提升时保存最佳权重。"""
    best_val_acc = float("-inf")
    patience_counter = 0
    model_path = None
    stopped_epoch = epochs

    with tqdm(total=epochs, desc=train_desc, unit="epoch") as epoch_bar:
        for epoch in range(1, epochs + 1):
            train_loss = _train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device, desc=eval_desc)
            epoch_bar.update(1)
            if logger is not None:
                logger.info("Epoch %3d | train_loss: %.4f | val_loss: %.4f | val_acc: %.4f",
                            epoch, train_loss, val_loss, val_acc)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                model_path = save_model(model.state_dict(), model_path_or_name)
                if logger is not None:
                    logger.info("  -> saved best model (val_acc=%.4f)", val_acc)
            else:
                patience_counter += 1
            if patience_counter >= patience:
                stopped_epoch = epoch
                if logger is not None:
                    logger.info("Early stopping at epoch %d", epoch)
                break

    return TrainResult(
        best_val_acc=best_val_acc,
        stopped_epoch=stopped_epoch,
        model_path="" if model_path is None else str(model_path),
    )
