"""STFT 深度聚类的 clean 样本索引与全量 RAM 预加载预处理。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

from src.data.h5_index import H5Sample, build_h5_index
from src.preprocess.stft import clip_scale_and_pool_stft


def scan_clean_stft_h5(data_dir: str) -> list[H5Sample]:
    root = Path(data_dir).expanduser().resolve()
    samples = build_h5_index(root, "stft", clustering=True)
    if not samples:
        raise ValueError(f"No clean T0001-T10000 STFT samples found in {root}")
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


def preload_pooled_stft(
    samples: Sequence[H5Sample],
    *,
    output_size: int | tuple[int, int] = 256,
    device: torch.device | str | None = None,
    batch_size: int = 64,
) -> torch.Tensor:
    """按 H5 文件顺序预加载并池化全部 STFT 到内存，返回 (N, 1, 频率, 时间) float32 张量。"""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    out_f, out_t = (output_size, output_size) if isinstance(output_size, int) else output_size
    cached = torch.empty((len(samples), 1, out_f, out_t), dtype=torch.float32)
    if not samples:
        return cached

    pool_device = torch.device(device) if device is not None else torch.device("cpu")
    by_path: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for sample_idx, sample in enumerate(samples):
        by_path[sample.path].append((sample_idx, sample.row_idx))

    with tqdm(total=len(samples), desc="Preloading STFT", leave=False) as progress:
        for path, entries in by_path.items():
            entries.sort(key=lambda item: item[1])
            with h5py.File(path, "r") as h5f:
                stft_ds = h5f["stft"]
                src_h, src_w = stft_ds.shape[-2], stft_ds.shape[-1]
                # MPS 的 adaptive_avg_pool2d 仅支持整除尺寸，非整除时回退 CPU 池化。
                use_device = (
                    torch.device("cpu")
                    if pool_device.type == "mps" and (src_h % out_f != 0 or src_w % out_t != 0)
                    else pool_device
                )
                for start in range(0, len(entries), batch_size):
                    chunk = entries[start : start + batch_size]
                    sample_indices = [item[0] for item in chunk]
                    raw_np = _read_h5_rows(stft_ds, [item[1] for item in chunk])
                    with torch.inference_mode():
                        batch = torch.from_numpy(np.asarray(raw_np))
                        if use_device.type != "cpu":
                            batch = batch.to(device=use_device)
                        pooled = clip_scale_and_pool_stft(batch, (out_f, out_t))
                        if pooled.device.type != "cpu":
                            pooled = pooled.cpu()
                    if _is_contiguous_range(sample_indices):
                        cached[sample_indices[0] : sample_indices[-1] + 1] = pooled
                    else:
                        cached[sample_indices] = pooled
                    progress.update(len(chunk))
    return cached
