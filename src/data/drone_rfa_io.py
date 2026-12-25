import os
import re
import sys
import zlib
from collections import defaultdict
from collections.abc import Sequence

import h5py
import numpy as np

from src.data.labels import ALL_LABEL_MAPPING, DATASET_CLASS_CODES, LABEL_MAPPING


DEFAULT_SAMPLE_RATE = 100e6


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
    """按 S 编码选择 RF 通道，背景文件和 independent 模式均按 RF0、RF1 顺序读取。"""
    if rf_mode not in ("normal", "reverse", "independent"):
        raise ValueError(f"Invalid rf_mode: {rf_mode}")
    signal_code = signal_code_from_filename(mat_file)
    if signal_code is None or rf_mode == "independent":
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


def _can_read_chunks(ds: h5py.Dataset) -> bool:
    # 直接读取会绕过所有 HDF5 过滤器，只支持仅含 deflate 的普通数值数据。
    return (
        ds.ndim == 2 and ds.shape[0] == 1 and ds.chunks is not None and ds.chunks[0] == 1
        and ds.dtype.kind in "fiu" and ds.compression == "gzip"
        and ds.id.get_create_plist().get_nfilters() == 1
        and ds.id.get_type().equal(h5py.h5t.py_create(ds.dtype))
        and hasattr(ds.id, "read_direct_chunk") and hasattr(ds.id, "get_chunk_info_by_coord")
    )


def _prefetch_chunk_range(ds: h5py.Dataset, start: int, end: int) -> None:
    # macOS 多进程交错读取时，数千次小块读取会反复等待磁盘。
    # 只预热相邻块的文件缓存，解码仍由 read_direct_chunk 按真实偏移完成。
    if ds.file.driver != "sec2":
        return
    width = ds.chunks[1]
    first = ds.id.get_chunk_info_by_coord((0, start // width * width))
    last = ds.id.get_chunk_info_by_coord((0, (end - 1) // width * width))
    if first.byte_offset is None or last.byte_offset is None:
        return
    offset = first.byte_offset
    stop = last.byte_offset + last.size
    if stop - offset > (end - start) * ds.dtype.itemsize:
        return
    fd = ds.file.id.get_vfd_handle()
    while offset < stop:
        size = len(os.pread(fd, min(stop - offset, 4 * 1024 * 1024), offset))
        if not size:
            raise OSError(f"Unexpected EOF in {ds.file.filename} at {offset}")
        offset += size


def read_iq_component(
    ds: h5py.Dataset, start: int, dest: np.ndarray, *, iq_reader: str, prefetch: bool = False,
) -> None:
    """将单个 I 或 Q 区间读入一维缓冲区，保留精度时应使用与源相同的 dtype。"""
    end = start + dest.size
    if start < 0 or end > ds.shape[1]:
        raise ValueError(f"IQ range exceeds {ds.name} in {ds.file.filename}")
    if iq_reader != "auto" or not _can_read_chunks(ds):
        if dest.flags.c_contiguous and dest.dtype == ds.dtype:
            ds.read_direct(dest, np.s_[0, start:end])
        else:
            # 预处理的 complex64 实部、虚部是非连续视图。
            dest[:] = ds[0, start:end]
        return
    if prefetch and sys.platform == "darwin":
        _prefetch_chunk_range(ds, start, end)

    # 样本边界通常不与 chunk 对齐，只复制两者交集。mask 为 1 表示该块跳过了压缩。
    width = ds.chunks[1]
    for pos in range(start // width * width, end, width):
        try:
            mask, data = ds.id.read_direct_chunk((0, pos))
        except (OSError, RuntimeError):
            # 仅未分配块回退读取填充值，避免每批扫描整个文件的 chunk 索引。
            if ds.id.get_chunk_info_by_coord((0, pos)).byte_offset is not None:
                raise
            dest[:] = ds[0, start:end]
            return
        if mask:
            dest[:] = ds[0, start:end]
            return
        try:
            raw = zlib.decompress(data)
        except zlib.error as exc:
            raise ValueError(f"Invalid gzip chunk in {ds.file.filename} {ds.name} at {pos}: {exc}") from exc
        if len(raw) != width * ds.dtype.itemsize:
            raise ValueError(f"Unexpected chunk length in {ds.file.filename} {ds.name} at {pos}")
        left, right = max(start, pos), min(end, pos + width)
        dest[left - start:right - start] = np.frombuffer(raw, ds.dtype)[left - pos:right - pos]


def read_selected_iq_samples(
    h5_file: h5py.File,
    *,
    rf_channel: int,
    sample_length: int,
    sample_indices: Sequence[int],
    iq_reader: str = "h5py",
    out: np.ndarray | None = None,
) -> np.ndarray:
    """合并严格递增索引中的连续区间；auto 尝试直接解压，可写入预分配的 complex64 缓冲区。"""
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

    if rf_channel not in (0, 1) or iq_reader not in ("h5py", "auto"):
        raise ValueError("Invalid RF channel or IQ reader")
    if out is None and iq_reader == "h5py" and len(runs) == 1:
        return read_iq_samples(
            h5_file, rf_channel=rf_channel, sample_length=sample_length,
            start_sample_idx=runs[0][0], end_sample_idx=runs[0][1],
        )
    shape = (len(indices), 1, sample_length)
    prefetch = out is not None
    if out is None:
        out = np.empty(shape, dtype=np.complex64)
    elif out.shape != shape or out.dtype != np.complex64 or not out.flags.c_contiguous:
        raise ValueError(f"Expected contiguous complex64 output of shape {shape}")

    for suffix, component in (("I", out.real), ("Q", out.imag)):
        ds = h5_file[f"RF{rf_channel}_{suffix}"]
        flat = component.reshape(-1)
        offset = 0
        for start, end in runs:
            size = (end - start) * sample_length
            read_iq_component(ds, start * sample_length, flat[offset:offset + size],
                              iq_reader=iq_reader, prefetch=prefetch)
            offset += size
    return out
