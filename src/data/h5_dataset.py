from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.h5_index import _build_h5_index_with_layout
from src.data.h5_schema import read_feature
from src.utils.files import H5FileHandleCache


class H5FeatureDataset(Dataset):
    """按目录加载预计算单通道特征 .h5，统一返回 float32 特征与 int64 标签。"""

    def __init__(self, h5_dir: str, *, feature_key: str) -> None:
        self.h5_dir = h5_dir
        self.feature_key = feature_key
        self.index, self._single_row_files = _build_h5_index_with_layout(Path(h5_dir), feature_key)
        self._file_cache = H5FileHandleCache()
        # 训练和验证共享索引，顺序扫描只保留当前文件，避免改变训练的随机读取策略。
        self._sequential_cache = H5FileHandleCache(rdcc_nbytes=0, max_files=1)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.index[idx]
        dataset = self._file_cache.get(sample.path)[self.feature_key]
        feature = read_feature(dataset, sample.row_idx)
        return torch.from_numpy(feature), torch.tensor(sample.label, dtype=torch.int64)

    def _read_batch(self, indices, mapping=None, *, sequential: bool = False) -> list[torch.Tensor]:
        """按采样顺序直写独立批次，只合并同文件内相邻且递增的行。"""
        samples = [self.index[i] for i in indices]
        labels = [s.label if mapping is None else mapping.to_model(s.label) for s in samples]
        start = 0
        while start < len(samples):
            first = samples[start]
            direct = sequential and first.path in self._single_row_files
            cache = self._sequential_cache if direct else self._file_cache
            dataset = cache.get(first.path)[self.feature_key]
            if start == 0:
                features = np.empty((len(samples), *dataset.shape[1:]), dtype=np.float32)
            end = start + 1
            # 异序 float64 需要先读出原始数据再舍入，逐行限制临时数组大小。
            if dataset.dtype.isnative or dataset.dtype.type != np.float64:
                while (end < len(samples) and samples[end].path == first.path
                       and samples[end].row_idx == first.row_idx + end - start):
                    end += 1
            rows = slice(first.row_idx, first.row_idx + end - start)
            read_feature(dataset, rows, out=features[start:end])
            start = end
        return [torch.from_numpy(features), torch.tensor(labels, dtype=torch.int64)]

    def close(self) -> None:
        self._file_cache.close()
        self._sequential_cache.close()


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
