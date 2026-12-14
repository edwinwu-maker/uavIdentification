import os
import re
from collections import defaultdict

import h5py
import numpy as np

DRONE_CLASS_CODES = tuple(f"T{label:04b}" for label in range(17))
CONTROLLER_CLASS_CODES = tuple(f"T{label:b}" for label in range(17, 25))
ALL_LABEL_MAPPING = {
    class_code: label
    for label, class_code in enumerate((*DRONE_CLASS_CODES, *CONTROLLER_CLASS_CODES))
}
DATASET_CLASS_CODES = frozenset(ALL_LABEL_MAPPING)
# 保留全部 17 类（T0000 背景与 T0001-T10000 无人机），仅排除 T10001-T11000 飞控器；
# T0001 与其他低质量类统一进入 DeepCluster 清洗流程判定去留。
EXCLUDED_CLASS_CODES: frozenset[str] = frozenset()
NUM_ORIGINAL_CLASSES = len(DRONE_CLASS_CODES)
# 保留 T 编码的原始整数标签；连续模型标签由 ClassMapping 生成。
LABEL_MAPPING = {
    class_code: label for label, class_code in enumerate(DRONE_CLASS_CODES)
    if class_code not in EXCLUDED_CLASS_CODES
}
NON_RESEARCH_CLASS_CODES = frozenset(DATASET_CLASS_CODES - frozenset(LABEL_MAPPING))
RESEARCH_LABELS = tuple(LABEL_MAPPING.values())


def parse_label(mat_file: str, *, include_all_classes: bool = False) -> int:
    """从 DroneRFa 文件名解析原始整数类别标签（如 T0010 -> 2）；include_all_classes=True 时支持全部 25 类。"""
    drone_code = os.path.basename(mat_file).split("_")[0]
    mapping = ALL_LABEL_MAPPING if include_all_classes else LABEL_MAPPING
    return mapping[drone_code]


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
    """按 S 编码选择 RF 通道，reverse 仅反转非背景文件，背景始终按 RF0、RF1 顺序读取。"""
    if rf_mode not in ("normal", "reverse"):
        raise ValueError(f"Invalid rf_mode: {rf_mode}")
    signal_code = signal_code_from_filename(mat_file)
    if signal_code is None:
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
    """稳定选择原始 .mat 文件名；默认仅含 16 个研究类别，include_all_classes=True 时含全部 25 类。"""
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
