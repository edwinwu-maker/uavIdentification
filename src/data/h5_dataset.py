import os

import h5py
import torch
from torch.utils.data import Dataset

from src.data.drone_rfa_io import NON_RESEARCH_CLASS_CODES, RESEARCH_LABELS
from src.utils.files import H5FileHandleCache, list_files_by_suffix


def validate_h5_feature_file(
    h5f: h5py.File,
    feature_key: str,
    *,
    dataset_name: str = "Feature",
    expected_spatial_shape: tuple[int, int] | None = None,
) -> tuple[int, tuple[int, ...]]:
    """校验单通道特征 H5 文件的形状 (N, 1, H, W) 及 /rf_channel 合法性，返回 (N, shape)。"""
    h5_path = h5f.filename
    if feature_key not in h5f:
        raise ValueError(f"{dataset_name} H5 file is missing dataset '{feature_key}': {h5_path}")
    shape = h5f[feature_key].shape
    if len(shape) != 4 or shape[1] != 1:
        raise ValueError(
            f"{dataset_name} H5 feature data must have shape (N, 1, H, W), got {shape} in {h5_path}. "
            "Re-run precomputation; legacy dual-channel caches are not supported."
        )
    if expected_spatial_shape is not None and shape[2:] != expected_spatial_shape:
        raise ValueError(
            f"{dataset_name} must have shape (N, 1, {expected_spatial_shape[0]}, {expected_spatial_shape[1]}), "
            f"got {shape} in {h5_path}"
        )
    if "rf_channel" not in h5f:
        raise ValueError(f"{dataset_name} H5 file is missing the rf_channel dataset: {h5_path}. Re-run precomputation.")
    rf_channels = h5f["rf_channel"][:]
    if rf_channels.shape != (shape[0],) or not all(int(ch) in (0, 1) for ch in rf_channels):
        raise ValueError(f"{dataset_name} H5 file has invalid rf_channel values: {h5_path}")
    return shape[0], shape


class H5FeatureDataset(Dataset):
    """按目录加载预计算单通道特征 .h5（支持惰性句柄缓存与多进程序列化）。"""

    def __init__(self, h5_dir: str, *, feature_key: str, dataset_name: str = "H5 feature") -> None:
        if not os.path.isdir(h5_dir):
            raise FileNotFoundError(f"{dataset_name} H5 directory does not exist: {h5_dir}")

        self.h5_dir = h5_dir
        self.feature_key = feature_key
        self.index: list[tuple[str, int, int]] = []
        self._file_cache = H5FileHandleCache()

        for path in list_files_by_suffix(h5_dir, ".h5"):
            if os.path.splitext(os.path.basename(path))[0].split("_")[0] in NON_RESEARCH_CLASS_CODES:
                continue
            with h5py.File(path, "r") as f:
                count, _ = validate_h5_feature_file(f, feature_key, dataset_name=dataset_name)
                labels = f["labels"][:]
                if labels.shape != (count,):
                    raise ValueError(f"{dataset_name} H5 file has invalid labels shape: {path}")
            for row_idx, label in enumerate(labels):
                if int(label) in RESEARCH_LABELS:
                    self.index.append((path, row_idx, int(label)))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        path, row_idx, label = self.index[idx]
        feature = self._file_cache.get(path)[self.feature_key][row_idx]
        return torch.from_numpy(feature), torch.tensor(label, dtype=torch.int64)

    def close(self) -> None:
        self._file_cache.close()


class StftDataset(H5FeatureDataset):
    """加载预计算 STFT .h5 特征目录（数据集键 /stft）。"""

    def __init__(self, h5_dir: str) -> None:
        super().__init__(h5_dir, feature_key="stft", dataset_name="Stft")


class ScfDataset(H5FeatureDataset):
    """加载预计算 SCF/FAM .h5 特征目录（数据集键 /scf）。"""

    def __init__(self, h5_dir: str) -> None:
        super().__init__(h5_dir, feature_key="scf", dataset_name="SCF")
