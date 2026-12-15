"""特征 H5 的元数据读取与校验，不加载特征矩阵。"""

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


def read_h5_metadata(
    h5f: h5py.File, feature: str, *, require_indices: bool = False, allow_dual: bool = False,
) -> H5Metadata:
    path = h5f.filename
    if feature not in h5f:
        raise ValueError(f"Missing feature '{feature}' in {path}")
    shape = h5f[feature].shape
    allowed = (1, 2) if allow_dual else (1,)
    if len(shape) != 4 or shape[1] not in allowed:
        raise ValueError(f"Expected (N, C, H, W) with C in {allowed}, got {shape} in {path}")
    dual = shape[1] == 2

    def integer_data(key: str, expected: tuple[int, ...] = (shape[0],)) -> np.ndarray:
        if key not in h5f or h5f[key].shape != expected or h5f[key].dtype.kind not in "iu":
            raise ValueError(f"Missing or invalid integer data '{key}', expected shape {expected} in {path}")
        return h5f[key][:]

    labels = integer_data("labels")
    channels = integer_data("rf_channel", shape[:2] if dual else (shape[0],))
    indices = integer_data("source_sample_idx") if dual or require_indices or "source_sample_idx" in h5f else None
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
    if dual:
        if mode != "dual" or not np.all(channels == (0, 1)):
            raise ValueError(f"Expected rf_mode=dual and RF0, RF1 in that order in {path}")
        if np.unique(indices).size != shape[0]:
            raise ValueError(f"Duplicate source_sample_idx in {path}")
    elif mode == "independent":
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


def feature_settings(h5f: h5py.File, feature: str) -> dict:
    """只比较影响特征的参数。旧文件的输出尺寸可由矩阵形状确定。"""
    fields = ("n_fft", "win_length", "hop_length") if feature == "stft" else (
        "segment_samples", "segment_hop_samples", "fam_nfft", "fam_hop",
        "alpha_range", "exclude_zero_alpha", "dynamic_range_db", "normalization",
    )
    settings = {"spatial_shape": h5f[feature].shape[2:]}
    for key in ("sample_length", *fields):
        if key not in h5f.attrs:
            raise ValueError(f"Missing {key} in {h5f.filename}. Re-run precomputation.")
        value = h5f.attrs[key]
        if np.shape(value) != ((2,) if key == "alpha_range" else ()):
            raise ValueError(f"Invalid {key} in {h5f.filename}")
        settings[key] = value
    if feature == "scf":
        # 旧版允许显式配置保护带，当前文件省略该属性，固定使用 1 个频点。
        settings["nyquist_guard_bins"] = h5f.attrs.get("nyquist_guard_bins", 1)
        for key in ("alpha_axis", "f_axis"):
            settings[key] = h5f[key][:]
    return settings
