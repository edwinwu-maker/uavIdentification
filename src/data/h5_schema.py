"""特征 H5 的元数据校验和按需读取。"""

from dataclasses import dataclass

import h5py
import numpy as np

from src.data.drone_rfa_io import rf_channels_from_filename
from src.data.labels import BACKGROUND_LABEL, parse_label


@dataclass(frozen=True)
class H5Metadata:
    labels: np.ndarray
    rf_channels: np.ndarray
    source_indices: np.ndarray | None
    rf_mode: str | None


def read_feature(dataset: h5py.Dataset, selection, *, out: np.ndarray | None = None) -> np.ndarray:
    """按选区读取 float32 特征，可直接写入连续的 float32 缓冲区。"""
    # 异序双精度在 HDF5 中的中点舍入可能与 NumPy 不同，保留原转换方式。
    if not dataset.dtype.isnative and dataset.dtype.type == np.float64:
        data = dataset[selection]
        if out is None:
            return data.astype(np.float32)
        out[...] = data
    elif out is not None:
        dataset.read_direct(out, selection)
    else:
        reader = dataset if dataset.dtype == np.float32 else dataset.astype(np.float32)
        return reader[selection]
    return out


def read_feature_pair(dataset: h5py.Dataset, row0: int, row1: int) -> np.ndarray:
    """保持 RF0、RF1 顺序，直接填充两张图，避免 stack 再复制一份。"""
    maps = np.empty((2, *dataset.shape[2:]), dtype=np.float32)
    read_feature(dataset, (row0, 0), out=maps[0])
    read_feature(dataset, (row1, 0), out=maps[1])
    return maps


def read_h5_metadata(
    h5f: h5py.File, feature: str, *, require_indices: bool = False,
) -> H5Metadata:
    path = h5f.filename
    if feature not in h5f:
        raise ValueError(f"Missing feature '{feature}' in {path}")
    shape = h5f[feature].shape
    if len(shape) != 4 or shape[1] != 1:
        raise ValueError(f"Expected (N, 1, H, W), got {shape} in {path}")

    def integer_data(key: str, expected: tuple[int, ...] = (shape[0],)) -> np.ndarray:
        dataset = h5f.get(key)
        if dataset is None or dataset.shape != expected or dataset.dtype.kind not in "iu":
            raise ValueError(f"Missing or invalid integer data '{key}', expected shape {expected} in {path}")
        return dataset[:]

    labels = integer_data("labels")
    channels = integer_data("rf_channel")
    indices = integer_data("source_sample_idx") if require_indices or "source_sample_idx" in h5f else None
    if indices is not None and np.any(indices < 0):
        raise ValueError(f"Negative source_sample_idx in {path}")
    try:
        label = parse_label(path, include_all_classes=True)
    except KeyError as exc:
        raise ValueError(f"Unknown DroneRFa class in {path}") from exc
    if np.any(labels != label):
        raise ValueError(f"Labels disagree with filename in {path}")
    if not np.isin(channels, (0, 1)).all():
        raise ValueError(f"Invalid rf_channel in {path}")

    mode = h5f.attrs.get("rf_mode")
    if isinstance(mode, bytes):
        mode = mode.decode("utf-8")
    if mode == "independent":
        if indices is None or len(set(zip(channels, indices))) != len(indices):
            raise ValueError(f"Missing or duplicate independent sample identity in {path}")
        if "cleaning_manifest_sha256" not in h5f.attrs or label == BACKGROUND_LABEL:
            if not np.array_equal(np.sort(indices[channels == 0]), np.sort(indices[channels == 1])):
                raise ValueError(f"Missing independent RF partner in {path}")
        elif np.unique(indices).size != len(indices):
            raise ValueError(f"Multiple selected channels for one time slice in {path}")
    elif mode not in (None, "normal", "reverse"):
        raise ValueError(f"Invalid rf_mode={mode!r} in {path}")
    # 背景样本的物理通道不随模式变化，不能用于推断目录的 RF 模式。
    elif label == BACKGROUND_LABEL:
        mode = None
    elif channels.size:
        (normal,) = rf_channels_from_filename(path)
        inferred = "normal" if channels[0] == normal else "reverse"
        if np.any(channels != channels[0]) or mode not in (None, inferred):
            raise ValueError(f"Inconsistent rf_channel and rf_mode={mode!r} in {path}")
        mode = inferred

    if feature == "stft":
        for key, size in zip(("output_freq_bins", "output_time_bins"), shape[2:]):
            if key in h5f.attrs and h5f.attrs[key] != size:
                raise ValueError(f"Inconsistent {key} in {path}")
    if feature == "scf":
        for key, size in zip(("alpha_axis", "f_axis"), shape[2:]):
            if key not in h5f or h5f[key].shape != (size,):
                raise ValueError(f"Missing or invalid {key} in {path}")
    return H5Metadata(labels, channels, indices, mode)


def stft_settings(h5f: h5py.File) -> dict:
    """聚类候选与离线 S2 背景须使用相同的 STFT 参数和输出尺寸。"""
    settings = {"spatial_shape": h5f["stft"].shape[2:]}
    for key in ("sample_length", "n_fft", "win_length", "hop_length"):
        value = h5f.attrs.get(key)
        if value is None:
            raise ValueError(f"Missing {key} in {h5f.filename}. Re-run precomputation.")
        if np.shape(value) != ():
            raise ValueError(f"Invalid {key} in {h5f.filename}")
        settings[key] = value
    return settings
