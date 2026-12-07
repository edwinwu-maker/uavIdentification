"""STFT 深度聚类的 clean 样本索引与模型输入预处理。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm import tqdm

from src.data.drone_rfa_io import EXCLUDED_CLASS_CODES, RESEARCH_LABELS
from src.preprocess.stft import clip_scale_and_pool_stft

REQUIRED_SAMPLE_DATASETS = (
    "stft",
    "labels",
    "source_sample_idx",
    "rf_channel",
)


@dataclass(frozen=True)
class StftClusterSample:
    """不可变的单个 clean STFT 样本索引，保存位置、类别及来源信息。"""

    path: str               # 存储 STFT 特征的 H5 文件绝对路径。
    row_idx: int            # H5 中 stft 数据集的样本行索引，从 0 开始。
    label: int              # 原始 DroneRFa 整数类别标签，未重映射为模型标签。
    rf_channel: int         # 原始 IQ 数据所属的 RF 通道编号，取 0 或 1。
    source_sample_idx: int  # 所选 RF 通道内原始定长 IQ 样本编号，从 0 开始，可与 row_idx 不同。


def scan_clean_stft_h5(data_dir: str) -> list[StftClusterSample]:
    """索引 T0010-T10000 的 clean STFT，排除背景和 T0001。"""

    root = Path(data_dir).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"STFT H5 directory does not exist: {root}")

    samples: list[StftClusterSample] = []
    for path in sorted(root.glob("*.h5")):
        if path.stem.split("_")[0] in EXCLUDED_CLASS_CODES:
            continue
        with h5py.File(path, "r") as h5f:
            missing = [name for name in REQUIRED_SAMPLE_DATASETS if name not in h5f]
            if missing:
                raise ValueError(f"Missing datasets {missing} in {path}")
            shape = h5f["stft"].shape
            if len(shape) != 4 or shape[1:] != (1, 1024, 1024):
                raise ValueError(
                    f"STFT must have shape (N, 1, 1024, 1024), got {shape} in {path}"
                )
            count = shape[0]
            for name in REQUIRED_SAMPLE_DATASETS[1:]:
                if h5f[name].shape[:1] != (count,):
                    raise ValueError(f"Dataset '{name}' has invalid length in {path}")

            labels = h5f["labels"][:]
            rf_channels = h5f["rf_channel"][:]
            source_indices = h5f["source_sample_idx"][:]
            invalid_labels = sorted({int(value) for value in labels if not 0 <= int(value) <= 16})
            if invalid_labels:
                raise ValueError(f"Invalid DroneRFa labels {invalid_labels} in {path}")
            if not all(int(value) in (0, 1) for value in rf_channels):
                raise ValueError(f"Invalid rf_channel values in {path}")

            for row_idx, label in enumerate(labels):
                label = int(label)
                if label == 0 or label not in RESEARCH_LABELS:
                    continue
                samples.append(
                    StftClusterSample(
                        path=str(path.resolve()),
                        row_idx=row_idx,
                        label=label,
                        rf_channel=int(rf_channels[row_idx]),
                        source_sample_idx=int(source_indices[row_idx]),
                    )
                )
    if not samples:
        raise ValueError(f"No clean T0010-T10000 STFT samples found in {root}")
    return samples


class CleanStftClusteringDataset(Dataset):
    """Lazily load clean UAV STFT rows and return stable global indices."""

    def __init__(self, samples: list[StftClusterSample], *, output_size: int = 256,
                 input_mode: str = "stft") -> None:
        if input_mode not in ("stft", "rgb"):
            raise ValueError("input_mode must be stft or rgb")
        self.samples = samples
        self.output_size = output_size
        self.input_mode = input_mode
        self.rgb_lut: torch.Tensor | None = None
        if input_mode == "rgb":
            from matplotlib import colormaps

            # 固定 256 色 jet 查找表，只保留 RGB，并统一缩放至 [-1, 1]。
            colors = colormaps["jet"](np.linspace(0.0, 1.0, 256))[:, :3]
            self.rgb_lut = torch.from_numpy(colors.astype(np.float32)).mul(2.0).sub(1.0)
        self.cached_stft: torch.Tensor | None = None
        self.files: dict[str, h5py.File] = {}

    def preload(
        self,
        *,
        device: torch.device | str | None = None,
        batch_size: int = 64,
    ) -> torch.Tensor:
        """按 H5 文件顺序一次性预加载并池化全部 STFT 到内存，避免多轮训练重复随机读盘。"""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.cached_stft is not None:
            return self.cached_stft

        cached = torch.empty(
            (len(self.samples), 1, self.output_size, self.output_size),
            dtype=torch.float32,
        )
        if not self.samples:
            self.cached_stft = cached
            return cached

        pool_device = torch.device(device) if device is not None else torch.device("cpu")
        # 按源 H5 路径分组，确保每个文件只打开一次并按行号顺序读取。
        by_path: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for sample_idx, sample in enumerate(self.samples):
            by_path[sample.path].append((sample_idx, sample.row_idx))

        with tqdm(total=len(self.samples), desc="Preloading STFT", leave=False) as progress:
            for path, entries in by_path.items():
                entries.sort(key=lambda item: item[1])
                with h5py.File(path, "r") as h5f:
                    stft_ds = h5f["stft"]
                    src_h, src_w = stft_ds.shape[-2], stft_ds.shape[-1]
                    # MPS 的 adaptive_avg_pool2d 仅支持整除尺寸，非整除时回退 CPU 池化。
                    use_device = pool_device
                    if use_device.type == "mps" and (
                        src_h % self.output_size != 0 or src_w % self.output_size != 0
                    ):
                        use_device = torch.device("cpu")

                    for start in range(0, len(entries), batch_size):
                        chunk = entries[start : start + batch_size]
                        sample_indices = [item[0] for item in chunk]
                        row_indices = [item[1] for item in chunk]

                        raw_np = self._read_h5_rows(stft_ds, row_indices)
                        with torch.inference_mode():
                            batch = torch.from_numpy(np.asarray(raw_np))
                            if use_device.type != "cpu":
                                batch = batch.to(device=use_device)
                            if not torch.isfinite(batch).all():
                                raise ValueError("STFT contains non-finite values")
                            batch = batch.to(dtype=torch.float32).clamp_(-5.0, 5.0).div_(5.0)
                            pooled = F.adaptive_avg_pool2d(
                                batch, (self.output_size, self.output_size),
                            )
                            if pooled.device.type != "cpu":
                                pooled = pooled.cpu()

                        if self._is_contiguous_range(sample_indices):
                            cached[sample_indices[0] : sample_indices[-1] + 1] = pooled
                        else:
                            cached[sample_indices] = pooled
                        progress.update(len(chunk))

        self.close()
        self.cached_stft = cached
        return cached

    @staticmethod
    def _is_contiguous_range(indices: list[int]) -> bool:
        return bool(indices) and all(b == a + 1 for a, b in zip(indices, indices[1:]))

    @classmethod
    def _read_h5_rows(cls, dataset: h5py.Dataset, row_indices: list[int]) -> np.ndarray:
        """优先用连续切片读取 HDF5 行，不连续时再使用有序索引。"""
        if cls._is_contiguous_range(row_indices):
            return dataset[row_indices[0] : row_indices[-1] + 1]
        unique_rows = sorted(set(row_indices))
        if len(unique_rows) == len(row_indices):
            return dataset[row_indices]
        unique_data = dataset[unique_rows]
        row_to_pos = {row: pos for pos, row in enumerate(unique_rows)}
        return unique_data[[row_to_pos[row] for row in row_indices]]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        if self.cached_stft is not None:
            value = self.cached_stft[index]
        else:
            sample = self.samples[index]
            h5f = self._get_file(sample.path)
            value = torch.from_numpy(h5f["stft"][sample.row_idx])
            value = clip_scale_and_pool_stft(value, self.output_size)
        if self.input_mode == "rgb":
            assert self.rgb_lut is not None
            # 两种模式先做相同池化；仅增加颜色映射，不引入绘图边框或改变坐标方向。
            color_indices = ((value.squeeze(0) + 1.0) * 128.0).long().clamp(0, 255)
            value = self.rgb_lut[color_indices].permute(2, 0, 1).contiguous()
        return value, index

    def _get_file(self, path: str) -> h5py.File:
        if path not in self.files:
            self.files[path] = h5py.File(path, "r", rdcc_nbytes=64 * 1024 * 1024)
        return self.files[path]

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["files"] = {}
        return state

    def close(self) -> None:
        for h5f in self.files.values():
            h5f.close()
        self.files.clear()
