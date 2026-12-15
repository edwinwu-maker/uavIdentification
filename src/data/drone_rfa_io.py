import os
import re
from collections import defaultdict
from collections.abc import Sequence

import h5py
import numpy as np

from src.data.labels import ALL_LABEL_MAPPING, DATASET_CLASS_CODES, LABEL_MAPPING


def signal_code_from_filename(mat_file: str | os.PathLike[str]) -> str | None:
    """从文件名或路径解析四位二进制 S 编码；T0000 背景类返回 None。"""
    stem = os.path.splitext(os.path.basename(os.fspath(mat_file)))[0]
    if stem.split("_")[0] == "T0000":
        return None

    s_tokens = [token for token in stem.split("_") if token.startswith("S")]
    if len(s_tokens) != 1 or re.fullmatch(r"S[01]{4}", s_tokens[0]) is None:
        raise ValueError(
            f"DroneRFa filename must contain exactly one four-bit binary S code: {os.path.basename(os.fspath(mat_file))}"
        )
    return s_tokens[0]


def rf_channels_from_filename(mat_file: str | os.PathLike[str], *, rf_mode: str = "normal") -> tuple[int, ...]:
    """按 S 编码选择 RF 通道，背景文件、dual 和 independent 模式均按 RF0、RF1 顺序读取。"""
    if rf_mode not in ("normal", "reverse", "dual", "independent"):
        raise ValueError(f"Invalid rf_mode: {rf_mode}")
    signal_code = signal_code_from_filename(mat_file)
    if signal_code is None or rf_mode in ("dual", "independent"):
        return (0, 1)
    channel = 0 if int(signal_code[1:], 2) <= 0b0111 else 1
    if rf_mode == "reverse":
        channel = 1 - channel
    return (channel,)


def select_mat_files(
    data_dir: str,
    *,
    max_files: int | None = None,
    files_per_class: int | None = None,
    include_labels: list[int] | tuple[int, ...] | set[int] | None = None,
    include_all_classes: bool = False,
) -> list[str]:
    """稳定选择原始 .mat 文件名；默认仅含 17 个研究类别，include_all_classes=True 时含全部 25 类。"""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Raw data directory does not exist: {data_dir}")

    label_mapping = ALL_LABEL_MAPPING if include_all_classes else LABEL_MAPPING
    allowed_labels = None
    if include_labels is not None:
        allowed_labels = {int(label) for label in include_labels}
        invalid = sorted(allowed_labels.difference(label_mapping.values()))
        if invalid:
            raise ValueError(f"include_labels contains unknown labels: {invalid}")

    mat_files: list[str] = []
    for filename in sorted(os.listdir(data_dir)):
        if not filename.endswith(".mat"):
            continue
        class_code = filename.split("_", 1)[0]
        if class_code in label_mapping:
            if allowed_labels is None or label_mapping[class_code] in allowed_labels:
                mat_files.append(filename)
        elif class_code not in DATASET_CLASS_CODES:
            raise ValueError(f"Unknown class code in .mat file: {class_code}")

    if files_per_class is None:
        return mat_files[:max_files] if max_files is not None else mat_files
    if files_per_class <= 0:
        raise ValueError("files_per_class must be positive")

    grouped: dict[str, list[str]] = defaultdict(list)
    for filename in mat_files:
        grouped[filename.split("_", 1)[0]].append(filename)
    selected: list[str] = []
    for class_code in label_mapping:
        if allowed_labels is not None and label_mapping[class_code] not in allowed_labels:
            continue
        selected.extend(grouped[class_code][:files_per_class])
    return selected


def count_paired_iq_samples(src: h5py.File, *, sample_length: int) -> int:
    """双通道按原始点数校验，避免整除切片长度后掩盖两路的长度差异。"""
    if sample_length <= 0:
        raise ValueError("sample_length must be positive")
    keys = ("RF0_I", "RF0_Q", "RF1_I", "RF1_Q")
    for key in keys:
        if key not in src or not isinstance(src[key], h5py.Dataset) or src[key].ndim != 2 or src[key].shape[0] != 1:
            raise ValueError(f"Missing or invalid {key} in {src.filename}, expected shape (1, L)")
    lengths = {key: src[key].shape[1] for key in keys}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Inconsistent IQ lengths in {src.filename}: {lengths}")
    count = lengths["RF0_I"] // sample_length
    if count == 0:
        raise ValueError(f"No complete paired IQ samples in {src.filename} for sample_length={sample_length}")
    return count


def count_iq_samples(
    src: h5py.File,
    *,
    rf_channel: int,
    sample_length: int,
    max_samples: int | None = None,
) -> int:
    """计算所选 RF 通道的完整定长 IQ 样本数。"""
    if rf_channel not in (0, 1):
        raise ValueError(f"rf_channel must be 0 or 1, got {rf_channel}")
    num_samples = int(src[f"RF{rf_channel}_I"].shape[1]) // sample_length
    return min(num_samples, max_samples) if max_samples is not None else num_samples


def read_iq_samples(
    h5_file: h5py.File,
    *,
    rf_channel: int,
    sample_length: int,
    start_sample_idx: int,
    end_sample_idx: int,
) -> np.ndarray:
    """按样本区间读取 .mat(HDF5) 中的 IQ 数据，返回 (B, 1, sample_length) complex64 数组。"""
    if rf_channel not in (0, 1):
        raise ValueError(f"rf_channel must be 0 or 1, got {rf_channel}")
    num_samples = end_sample_idx - start_sample_idx
    start_pt = start_sample_idx * sample_length
    end_pt = end_sample_idx * sample_length

    iq_samples = np.empty((num_samples, 1, sample_length), dtype=np.complex64)
    iq_samples[:, 0, :].real = h5_file[f"RF{rf_channel}_I"][0, start_pt:end_pt].reshape(num_samples, sample_length)
    iq_samples[:, 0, :].imag = h5_file[f"RF{rf_channel}_Q"][0, start_pt:end_pt].reshape(num_samples, sample_length)
    return iq_samples


def read_selected_iq_samples(
    h5_file: h5py.File,
    *,
    rf_channel: int,
    sample_length: int,
    sample_indices: Sequence[int],
) -> np.ndarray:
    """仅读取指定严格递增 sample_indices 的 IQ 片段，合并连续区间以减少 HDF5 切片。"""
    if not sample_indices:
        raise ValueError("sample_indices must be non-empty")
    indices = [int(idx) for idx in sample_indices]
    if indices[0] < 0 or any(curr <= prev for prev, curr in zip(indices, indices[1:])):
        raise ValueError(f"sample_indices must be strictly increasing non-negative ints: {indices}")

    runs: list[tuple[int, int]] = []
    run_start, run_end = indices[0], indices[0] + 1
    for idx in indices[1:]:
        if idx == run_end:
            run_end += 1
        else:
            runs.append((run_start, run_end))
            run_start, run_end = idx, idx + 1
    runs.append((run_start, run_end))

    chunks = [
        read_iq_samples(
            h5_file,
            rf_channel=rf_channel,
            sample_length=sample_length,
            start_sample_idx=start,
            end_sample_idx=end,
        )
        for start, end in runs
    ]
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
