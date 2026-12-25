"""STFT 深度聚类的 clean 样本索引与全量 RAM 预加载预处理。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from tqdm import tqdm

from src.data.h5_index import H5Sample, build_h5_index, research_h5_files
from src.data.h5_schema import feature_settings, read_h5_metadata
from src.data.labels import BACKGROUND_LABEL
from src.preprocess.stft import clip_scale_and_pool_stft

# 达到文件数阈值时启用多进程并行读盘与 CPU 原地池化（面向数千个小 H5 文件）。
_PARALLEL_PRELOAD_MIN_FILES = 64
_MAX_PRELOAD_WORKERS = 8
_SHM_HEADROOM_BYTES = 256 * 1024 * 1024

_WORKER_CACHED: torch.Tensor | None = None
_WORKER_OUT_SIZE: tuple[int, int] = (256, 256)
_WORKER_BATCH_SIZE: int = 64


def scan_clean_stft_h5(data_dir: str | Path, *, labels: Collection[int] | None = None) -> list[H5Sample]:
    root = Path(data_dir).expanduser().resolve()
    samples = build_h5_index(root, "stft", clustering=True, include_labels=labels)
    if not samples:
        raise ValueError(f"No clean T0001-T10000 STFT samples found in {root}")
    return samples


def select_uav_samples(
    data_dir: str | Path, *, labels: Collection[int], rf_channel: int, n_clusters: int,
) -> list[H5Sample]:
    """按索引顺序选择单通道无人机候选，保持训练和离线重聚类的指纹一致。"""
    samples = [
        sample for sample in scan_clean_stft_h5(data_dir, labels=labels)
        if sample.label in labels and sample.rf_channel == rf_channel
    ]
    if len(samples) < n_clusters:
        raise ValueError("Selected samples must cover n-clusters")
    return samples


def select_bg_samples(
    data_dir: str | Path, *, rf_channel: int, uav_reference_path: str | Path,
) -> list[H5Sample]:
    """单独读取离线 S2 所需的 T0000，背景不参与训练和候选数据指纹。"""
    root = Path(data_dir).expanduser().resolve()
    paths = [path for path in research_h5_files(root) if path.stem.split("_")[0] == "T0000"]
    if not paths:
        raise ValueError(f"No T0000*.h5 background files found in {root}")

    # 参考文件来自已通过聚类尺寸及特征参数校验的 UAV 索引。
    with h5py.File(uav_reference_path, "r", rdcc_nbytes=0) as h5f:
        reference = feature_settings(h5f, "stft")
        reference["rf_mode"] = read_h5_metadata(h5f, "stft", require_indices=True).rf_mode

    samples: list[H5Sample] = []
    for path in paths:
        with h5py.File(path, "r", rdcc_nbytes=0) as h5f:
            meta = read_h5_metadata(h5f, "stft", require_indices=True)
            settings = feature_settings(h5f, "stft")
            if meta.rf_mode != "independent":
                raise ValueError(f"Background H5 must use rf_mode='independent', got {meta.rf_mode!r}: {path}")
            if "cleaning_manifest_sha256" in h5f.attrs:
                raise ValueError(f"Expected uncleaned independent candidates for background H5: {path}")
        settings["rf_mode"] = meta.rf_mode
        for key, expected in reference.items():
            if not np.array_equal(settings[key], expected):
                raise ValueError(
                    f"Inconsistent background H5 {key}: {uav_reference_path} = {expected}, {path} = {settings[key]}"
                )
        samples.extend(
            H5Sample(str(path), row, BACKGROUND_LABEL, rf_channel, int(meta.source_indices[row]))
            for row, label in enumerate(meta.labels)
            if int(label) == BACKGROUND_LABEL and int(meta.rf_channels[row]) == rf_channel
        )
    if len(samples) < 2:
        raise ValueError(
            f"Background suppression requires at least 2 T0000 samples on rf_channel={rf_channel}, "
            f"found {len(samples)} in {root}"
        )
    return samples


def _is_contiguous_range(indices: list[int]) -> bool:
    return bool(indices) and all(b == a + 1 for a, b in zip(indices, indices[1:]))


def _read_h5_rows(dataset: h5py.Dataset, row_indices: list[int]) -> np.ndarray:
    """优先连续切片读取 HDF5 行，不连续时使用有序索引。"""
    if _is_contiguous_range(row_indices):
        return dataset[row_indices[0] : row_indices[-1] + 1]
    unique_rows = sorted(set(row_indices))
    if len(unique_rows) == len(row_indices):
        return dataset[row_indices]
    unique_data = dataset[unique_rows]
    row_to_pos = {row: pos for pos, row in enumerate(unique_rows)}
    return unique_data[[row_to_pos[row] for row in row_indices]]


def _has_enough_shm(nbytes: int) -> bool:
    """Linux 容器的 /dev/shm 常默认偏小，启用共享内存多进程前先检查可用空间。"""
    if sys.platform != "linux":
        return True
    try:
        stat = os.statvfs("/dev/shm")
    except OSError:
        return False
    return stat.f_bavail * stat.f_frsize >= nbytes + _SHM_HEADROOM_BYTES


def _load_entries_into_tensor(
    cached: torch.Tensor,
    path: str,
    entries: list[tuple[int, int]],
    *,
    out_size: tuple[int, int],
    batch_size: int,
) -> int:
    """读取单个 H5 的目标行并在 CPU 上原地截断缩放池化，直写目标张量。"""
    entries_sorted = sorted(entries, key=lambda item: item[1])
    # 每行只读取一次，关闭 chunk cache 避免数千文件无谓分配缓存。
    with h5py.File(path, "r", rdcc_nbytes=0) as h5f:
        stft_ds = h5f["stft"]
        for start in range(0, len(entries_sorted), batch_size):
            chunk = entries_sorted[start : start + batch_size]
            sample_indices = [item[0] for item in chunk]
            raw_np = _read_h5_rows(stft_ds, [item[1] for item in chunk])
            with torch.inference_mode():
                batch = torch.from_numpy(np.array(raw_np, dtype=np.float32, copy=False))
                pooled = clip_scale_and_pool_stft(batch, out_size, inplace=True)
            if _is_contiguous_range(sample_indices):
                cached[sample_indices[0] : sample_indices[-1] + 1] = pooled
            else:
                cached[sample_indices] = pooled
    return len(entries_sorted)


def _init_preload_worker(cached: torch.Tensor, out_size: tuple[int, int], batch_size: int) -> None:
    """初始化 spawn 子进程：限制单线程避免 OpenMP 线程风暴，绑定共享内存张量。"""
    global _WORKER_CACHED, _WORKER_OUT_SIZE, _WORKER_BATCH_SIZE
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    _WORKER_CACHED = cached
    _WORKER_OUT_SIZE = out_size
    _WORKER_BATCH_SIZE = batch_size


def _preload_worker_chunk(file_items: list[tuple[str, list[tuple[int, int]]]]) -> int:
    assert _WORKER_CACHED is not None
    loaded = 0
    for path, entries in file_items:
        loaded += _load_entries_into_tensor(
            _WORKER_CACHED,
            path,
            entries,
            out_size=_WORKER_OUT_SIZE,
            batch_size=_WORKER_BATCH_SIZE,
        )
    return loaded


def preload_pooled_stft(
    samples: Sequence[H5Sample],
    *,
    output_size: int | tuple[int, int] = 256,
    device: torch.device | str | None = None,
    batch_size: int = 64,
    num_workers: int | None = None,
) -> torch.Tensor:
    """按 H5 文件预加载并池化全部 STFT 到内存，返回 (N, 1, 频率, 时间) float32 张量。"""
    del device  # CPU 原地池化配合多进程预读可省去全量 H2D/D2H 往返与逐文件同步。
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    out_f, out_t = (output_size, output_size) if isinstance(output_size, int) else output_size
    cached = torch.empty((len(samples), 1, out_f, out_t), dtype=torch.float32)
    if not samples:
        return cached

    by_path: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for sample_idx, sample in enumerate(samples):
        by_path[sample.path].append((sample_idx, sample.row_idx))
    file_items = list(by_path.items())

    workers = (
        min(_MAX_PRELOAD_WORKERS, max(1, os.cpu_count() or 1))
        if num_workers is None
        else max(1, num_workers)
    )
    use_parallel = (
        workers > 1
        and len(file_items) >= _PARALLEL_PRELOAD_MIN_FILES
        and _has_enough_shm(cached.nbytes)
    )

    if use_parallel:
        try:
            cached.share_memory_()
        except RuntimeError:
            use_parallel = False

    with tqdm(total=len(samples), desc="Preloading STFT", leave=False) as progress:
        if use_parallel:
            # 将数千小文件合并为粗粒度任务分片，既减少 IPC 调度开销又能平滑刷新进度条。
            task_count = min(len(file_items), workers * 8)
            chunk_size = (len(file_items) + task_count - 1) // task_count
            chunks = [file_items[i : i + chunk_size] for i in range(0, len(file_items), chunk_size)]
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=min(workers, len(chunks)),
                mp_context=ctx,
                initializer=_init_preload_worker,
                initargs=(cached, (out_f, out_t), batch_size),
            ) as pool:
                futures = [pool.submit(_preload_worker_chunk, chunk) for chunk in chunks]
                for future in as_completed(futures):
                    progress.update(future.result())
        else:
            for path, entries in file_items:
                loaded = _load_entries_into_tensor(
                    cached, path, entries, out_size=(out_f, out_t), batch_size=batch_size,
                )
                progress.update(loaded)
    return cached
