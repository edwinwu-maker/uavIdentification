"""图传检测 IQ 归档及其划分子集的 DataLoader。"""

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.detection_iq_dataset import DetectionIQDataset


def _single_iq_batch(batch):
    # 默认单窗已有 80 MB，增加批次维即可，避免默认 stack 再复制一份。
    iq, label = batch[0]
    return iq.unsqueeze(0), label.unsqueeze(0)


def build_dataloader(
    dataset: Dataset,
    *,
    batch_size: int = 1,
    num_workers: int = 0,
    device: torch.device,
    shuffle: bool,
) -> DataLoader:
    """IQ 默认单窗、单进程读取，多进程时每个 worker 仅预取一批 IQ。"""
    base = dataset
    while isinstance(base, Subset):
        base = base.dataset
    is_iq = isinstance(base, DetectionIQDataset)
    kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "shuffle": shuffle,
    }
    if is_iq and batch_size == 1:
        kwargs["collate_fn"] = _single_iq_batch
    if num_workers > 0:
        if is_iq:
            kwargs["prefetch_factor"] = 1
        kwargs["persistent_workers"] = True
    return DataLoader(dataset, **kwargs)
