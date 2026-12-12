"""STFT 深度聚类的 clean 样本索引与全量 RAM 预加载预处理。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

from src.data.drone_rfa_io import NON_RESEARCH_CLASS_CODES, RESEARCH_LABELS
from src.data.h5_dataset import validate_h5_feature_file
from src.preprocess.stft import clip_scale_and_pool_stft

REQUIRED_SAMPLE_DATASETS = ("stft", "labels", "source_sample_idx", "rf_channel")


@dataclass(frozen=True)
class StftClusterSample:
    """不可变的单个 clean STFT 样本索引。"""

    path: str
    row_idx: int
    label: int
    rf_channel: int
    source_sample_idx: int


def scan_clean_stft_h5(data_dir: str) -> list[StftClusterSample]:
    """索引 T0010-T10000 的 clean STFT，排除背景、T0001 及飞控器。"""
    root = Path(data_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"STFT H5 directory does not exist: {root}")

    samples: list[StftClusterSample] = []
    for path in sorted(root.glob("*.h5")):
        if path.stem.split("_")[0] in NON_RESEARCH_CLASS_CODES:
            continue
        with h5py.File(path, "r") as h5f:
            missing = [name for name in REQUIRED_SAMPLE_DATASETS if name not in h5f]
            if missing:
                raise ValueError(f"Missing datasets {missing} in {path}")
            count, _ = validate_h5_feature_file(
                h5f, "stft", dataset_name="STFT", expected_spatial_shape=(1024, 1024)
            )
            for name in ("labels", "source_sample_idx"):
                if h5f[name].shape[:1] != (count,):
                    raise ValueError(f"Dataset '{name}' has invalid length in {path}")

            labels = h5f["labels"][:]
            rf_channels = h5f["rf_channel"][:]
            source_indices = h5f["source_sample_idx"][:]
            invalid_labels = sorted({int(v) for v in labels if not 0 <= int(v) <= 16})
            if invalid_labels:
                raise ValueError(f"Invalid DroneRFa labels {invalid_labels} in {path}")

            resolved_path = str(path.resolve())
            for row_idx, raw_label in enumerate(labels):
                label = int(raw_label)
                if label != 0 and label in RESEARCH_LABELS:
                    samples.append(StftClusterSample(
                        resolved_path, row_idx, label, int(rf_channels[row_idx]), int(source_indices[row_idx])
                    ))
    if not samples:
        raise ValueError(f"No clean T0010-T10000 STFT samples found in {root}")
    return samples


def make_jet_rgb_lut() -> torch.Tensor:
    """构造固定 256 色 jet RGB 查找表并缩放至 [-1, 1]，形状 (256, 3)。"""
    from matplotlib import colormaps

    colors = colormaps["jet"](np.linspace(0.0, 1.0, 256))[:, :3]
    return torch.from_numpy(colors.astype(np.float32)).mul(2.0).sub(1.0)


def apply_rgb_lut(stft: torch.Tensor, rgb_lut: torch.Tensor) -> torch.Tensor:
    """将 [-1, 1] 单通道 STFT（(1, H, W) 或 (B, 1, H, W)）按 256 色查找表映射为 RGB。"""
    if stft.ndim not in (3, 4) or stft.shape[-3] != 1:
        raise ValueError(f"Expected STFT with shape (1, H, W) or (B, 1, H, W), got {tuple(stft.shape)}")
    color_indices = ((stft.squeeze(-3) + 1.0) * 128.0).long().clamp_(0, 255)
    return rgb_lut[color_indices].movedim(-1, -3).contiguous()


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
    samples: Sequence[StftClusterSample],
    *,
    output_size: int = 256,
    device: torch.device | str | None = None,
    batch_size: int = 64,
) -> torch.Tensor:
    """按 H5 文件顺序一次性预加载并池化全部 STFT 到内存，返回 (N, 1, output_size, output_size) float32 张量。"""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    cached = torch.empty((len(samples), 1, output_size, output_size), dtype=torch.float32)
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
                    if pool_device.type == "mps" and (src_h % output_size != 0 or src_w % output_size != 0)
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
                        pooled = clip_scale_and_pool_stft(batch, output_size)
                        if pooled.device.type != "cpu":
                            pooled = pooled.cpu()
                    if _is_contiguous_range(sample_indices):
                        cached[sample_indices[0] : sample_indices[-1] + 1] = pooled
                    else:
                        cached[sample_indices] = pooled
                    progress.update(len(chunk))
    return cached
