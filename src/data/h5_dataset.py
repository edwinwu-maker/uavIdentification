from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.data.h5_index import build_h5_index
from src.data.h5_schema import read_feature
from src.utils.files import H5FileHandleCache


class H5FeatureDataset(Dataset):
    """按目录加载预计算单通道特征 .h5，统一返回 float32 特征与 int64 标签。"""

    def __init__(self, h5_dir: str, *, feature_key: str) -> None:
        self.h5_dir = h5_dir
        self.feature_key = feature_key
        self.index = build_h5_index(Path(h5_dir), feature_key)
        self._file_cache = H5FileHandleCache()

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.index[idx]
        dataset = self._file_cache.get(sample.path)[self.feature_key]
        feature = read_feature(dataset, sample.row_idx)
        return torch.from_numpy(feature), torch.tensor(sample.label, dtype=torch.int64)

    def close(self) -> None:
        self._file_cache.close()


class StftDataset(H5FeatureDataset):
    """加载预计算 STFT .h5 特征目录（数据集键 /stft）。"""

    def __init__(self, h5_dir: str) -> None:
        super().__init__(h5_dir, feature_key="stft")


class ScfDataset(H5FeatureDataset):
    """加载预计算 SCF/FAM .h5 特征目录（数据集键 /scf）。"""

    def __init__(self, h5_dir: str) -> None:
        super().__init__(h5_dir, feature_key="scf")


def load_feature_dataset(feature: str, h5_dir: str) -> H5FeatureDataset:
    return {"stft": StftDataset, "scf": ScfDataset}[feature](h5_dir)
