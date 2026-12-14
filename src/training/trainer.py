from dataclasses import dataclass

from tqdm import tqdm

from src.evaluation.evaluator import evaluate
from src.training.model_io import save_model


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
    with tqdm(train_loader, total=len(train_loader), desc=f"Epoch {epoch}", leave=False, unit="batch") as batch_bar:
        for inputs, labels in batch_bar:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()

            batch_loss, batch_size = loss.item(), inputs.size(0)
            loss_sum += batch_loss * batch_size
            count += batch_size
            batch_bar.set_postfix({"batch_loss": f"{batch_loss:.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.6f}"})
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
