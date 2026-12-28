"""监督训练和评估使用的 DataLoader。"""

from itertools import pairwise

import torch
from torch.utils.data import DataLoader, Dataset, Subset, default_convert

from src.data.class_filter import RemappedSubset
from src.data.detection_iq_dataset import DetectionIQDataset
from src.data.h5_dataset import H5FeatureDataset


class _FeatureBatches(Dataset):
    """仅给单进程 DataLoader 提供批量读取，保留原数据集的逐条访问行为。"""

    def __init__(self, dataset, *, shuffle: bool):
        self.dataset = dataset
        self.sequential = not shuffle and (
            not isinstance(dataset, RemappedSubset) or all(i < j for i, j in pairwise(dataset.indices))
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.dataset[index]

    def __getitems__(self, indices):
        ds = self.dataset
        if isinstance(ds, RemappedSubset):
            return ds.subset.dataset._read_batch(
                [ds.indices[i] for i in indices], ds.mapping, sequential=self.sequential,
            )
        return ds._read_batch(indices, sequential=self.sequential)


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
    if num_workers == 0 and (
        isinstance(dataset, H5FeatureDataset)
        or (isinstance(dataset, RemappedSubset) and isinstance(dataset.subset.dataset, H5FeatureDataset))
    ):
        # __getitems__ 已返回完整的特征和标签，避免默认 collate 再 stack 一遍。
        dataset = _FeatureBatches(dataset, shuffle=shuffle)
        kwargs["collate_fn"] = default_convert
    if num_workers > 0:
        kwargs["prefetch_factor"] = 1 if is_iq else 4
        kwargs["persistent_workers"] = True
    return DataLoader(dataset, **kwargs)
