"""监督学习与聚类共享的 H5 样本索引。"""

from __future__ import annotations

from collections.abc import Collection
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
import os
from pathlib import Path

import h5py
import numpy as np

from src.data.h5_schema import feature_settings, read_h5_metadata
from src.data.labels import BACKGROUND_LABEL, NON_RESEARCH_CLASS_CODES, parse_label
from src.utils.files import list_files_by_suffix

# 仅在超千级小文件目录才启用 spawn 进程池，避免 ~500 文件时被进程启动耗时反超（尤其 Windows）。
_PARALLEL_SCAN_THRESHOLD = 1024
_MAX_H5_WORKERS = 8
# 聚类模型使用 512×512 输入，较大尺寸经 2×2 平均池化。
_CLUSTERING_STFT_SHAPES = ((512, 512), (1024, 1024))


@dataclass(frozen=True)
class H5Sample:
    path: str
    row_idx: int
    label: int
    rf_channel: int
    source_sample_idx: int | None


def research_h5_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"H5 directory does not exist: {root}")
    paths = map(Path, list_files_by_suffix(root, ".h5"))
    return [path for path in paths if path.stem.split("_")[0] not in NON_RESEARCH_CLASS_CODES]


def _scan_h5_file(path: Path, feature: str, clustering: bool) -> tuple[Path, dict, list[H5Sample], bool]:
    """读取单个 H5 文件的元数据与样本列表（不加载特征矩阵，关闭 chunk cache 省内存）。"""
    with h5py.File(path, "r", rdcc_nbytes=0) as h5f:
        meta = read_h5_metadata(h5f, feature, require_indices=clustering)
        settings = feature_settings(h5f, feature)
        # 存储布局只决定读取策略，不参与跨文件特征参数一致性检查。
        single_row_chunks = False
        if not clustering:
            ds = h5f[feature]
            single_row_chunks = (
                ds.dtype == np.float32 and ds.chunks == (1, *ds.shape[1:])
                and ds.id.get_create_plist().get_nfilters() == 0
            )
        if meta.rf_mode == "independent":
            cleaned = "cleaning_manifest_sha256" in h5f.attrs
            if cleaned == clustering:
                raise ValueError(f"Expected independent candidates for clustering and cleaned data for training: {path}")
            if cleaned:
                settings["cleaning_manifest_sha256"] = h5f.attrs["cleaning_manifest_sha256"]
    if clustering and settings["spatial_shape"] not in _CLUSTERING_STFT_SHAPES:
        h, w = settings["spatial_shape"]
        allowed = ", ".join(f"{f}x{t}" for f, t in _CLUSTERING_STFT_SHAPES)
        raise ValueError(f"Expected {allowed} STFT in {path}, got {h}x{w}")
    if meta.rf_mode is not None:
        settings["rf_mode"] = meta.rf_mode

    filename = str(path)
    file_samples = [
        H5Sample(
            filename,
            row,
            int(label),
            int(meta.rf_channels[row]),
            None if meta.source_indices is None else int(meta.source_indices[row]),
        )
        for row, label in enumerate(meta.labels)
    ]
    return path, settings, file_samples, single_row_chunks


def _h5_worker_count(num_workers: int | None) -> int:
    if num_workers is None:
        return min(_MAX_H5_WORKERS, max(1, os.cpu_count() or 1))
    return max(1, num_workers)


def _file_chunks(items: list, target: int) -> list[list]:
    """按目标任务数切分文件，保持原有顺序。"""
    size = max(1, (len(items) + target - 1) // target)
    return [items[i : i + size] for i in range(0, len(items), size)]


def _scan_h5_chunk(args: tuple[list[Path], str, bool]) -> list[tuple[Path, dict, list[H5Sample], bool]]:
    paths, feature, clustering = args
    return [_scan_h5_file(path, feature, clustering) for path in paths]


def build_h5_index(
    root: Path,
    feature: str,
    *,
    clustering: bool = False,
    include_labels: Collection[int] | None = None,
    num_workers: int | None = None,
) -> list[H5Sample]:
    samples, _ = _build_h5_index_with_layout(
        root, feature, clustering=clustering, include_labels=include_labels, num_workers=num_workers,
    )
    return samples


def _build_h5_index_with_layout(
    root: Path,
    feature: str,
    *,
    clustering: bool = False,
    include_labels: Collection[int] | None = None,
    num_workers: int | None = None,
) -> tuple[list[H5Sample], set[str]]:
    allowed_labels = None if include_labels is None else set(include_labels)
    candidate_paths: list[Path] = []
    for path in research_h5_files(root):
        if clustering or allowed_labels is not None:
            file_label = parse_label(path.name)
            if clustering and file_label == BACKGROUND_LABEL:
                continue
            if allowed_labels is not None and file_label not in allowed_labels:
                continue
        candidate_paths.append(path)

    if not candidate_paths:
        return [], set()

    workers = _h5_worker_count(num_workers)
    if workers > 1 and len(candidate_paths) >= _PARALLEL_SCAN_THRESHOLD:
        chunks = [(paths, feature, clustering) for paths in _file_chunks(candidate_paths, workers * 4)]
        # 使用 spawn 避免与已导入的 HDF5/CUDA 状态发生 fork 冲突（兼容 Linux/Windows）。
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(workers, len(chunks)), mp_context=ctx) as pool:
            scanned = [item for chunk_res in pool.map(_scan_h5_chunk, chunks) for item in chunk_res]
    else:
        scanned = [_scan_h5_file(path, feature, clustering) for path in candidate_paths]

    samples: list[H5Sample] = []
    single_row_files = set()
    reference: dict = {}
    for path, settings, file_samples, single_row_chunks in scanned:
        if single_row_chunks:
            single_row_files.add(str(path))
        for key, value in settings.items():
            source, expected = reference.setdefault(key, (path, value))
            if not np.array_equal(value, expected):
                raise ValueError(
                    f"Inconsistent H5 {key}: {source} = {expected}, {path} = {value}"
                )
        samples.extend(file_samples)
    return samples, single_row_files
