"""按 export_detection_iq.py 的清单懒加载单通道图传检测 IQ。"""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from src.cleaning.manifest import iter_validated_physical_csv, parse_int_field
from src.data.labels import BACKGROUND_LABEL
from src.utils.files import H5FileHandleCache


@dataclass(frozen=True)
class DetectionIQSample:
    path: Path
    output_row_idx: int
    source_file: str
    source_sample_idx: int
    rf_channel: int
    original_label: int
    detection_label: int
    negative_source: str | None


def _read_manifest(root: Path, *, positive: bool) -> list[DetectionIQSample]:
    path = root / "manifest.csv"
    columns = {"output_file", "output_row_idx", "source_file", "source_sample_idx", "rf_channel", "original_label"}
    if not positive:
        columns.update(("detection_label", "negative_source"))
    rows = iter_validated_physical_csv(
        path, required_columns=columns, label="IQ manifest", validate_drone_filename=True,
        rf_mode="independent", allowed_suffixes=frozenset({".mat"}),
    )
    samples = []
    detection_label = int(positive)
    for line, row, source, label, channel, idx, key in rows:
        assert label is not None  # validate_drone_filename 已校验 T 编码。
        row_idx = parse_int_field(row["output_row_idx"], "output_row_idx", line, str(path))
        if row_idx < 0 or row["output_file"] != f"T{label:04b}/{key[0]}.h5":
            raise ValueError(f"Invalid IQ output location in {path} row {line}")
        # 旧正样本清单没有二分类标签。对侧负样本和正样本具有相同的原始 T 编码。
        background = label == BACKGROUND_LABEL
        negative_source = None if positive else ("background" if background else "paired_opposite")
        if (
            (positive and background) or not (row["original_label"] or "").strip()
            or row.get("detection_label", "1") != str(detection_label)
            or row.get("negative_source") != negative_source
        ):
            raise ValueError(f"Invalid IQ label or negative_source in {path} row {line}")
        samples.append(DetectionIQSample(
            root / row["output_file"], row_idx, source, idx, channel, label, detection_label, negative_source,
        ))
    return samples


def _check_file(path: Path, samples: list[DetectionIQSample]) -> tuple[int, float, str]:
    """只读文件属性和小型索引列，按归档行号核对 CSV，允许清单重新排序。"""
    samples.sort(key=lambda s: s.output_row_idx)
    first = samples[0]
    with h5py.File(path, "r", rdcc_nbytes=0) as h5:
        attrs = h5.attrs
        sample_type = "positive" if first.detection_label else "negative"
        if (
            not attrs.get("complete") or attrs.get("source_file") != first.source_file
            or attrs.get("sample_type", "positive") != sample_type
            or attrs.get("detection_label", 1) != first.detection_label
            or attrs.get("negative_source") != first.negative_source
        ):
            raise ValueError(f"Inconsistent IQ source or sample type: {path}")
        length = int(attrs["sample_length"])
        for key in ("I", "Q"):
            ds = h5.get(key)
            if ds is None or length <= 0 or ds.shape != (len(samples), length) or ds.dtype.kind not in "fiu":
                raise ValueError(f"Missing or invalid {key} dataset: {path}")
        if any(s.output_row_idx != i for i, s in enumerate(samples)):
            raise ValueError(f"Missing or duplicate output_row_idx: {path}")
        for key, values in (
            ("labels", [s.original_label for s in samples]),
            ("rf_channel", [s.rf_channel for s in samples]),
            ("source_sample_idx", [s.source_sample_idx for s in samples]),
        ):
            if not np.array_equal(h5[key][:], values):
                raise ValueError(f"IQ manifest disagrees with {key}: {path}")
        return length, float(attrs["sample_rate"]), attrs["cleaning_manifest_sha256"]


class DetectionIQDataset(Dataset):
    """先正后负，归档内保持 CSV 顺序。仅传正样本目录可单独检查已有归档。"""

    def __init__(self, positive_dir: str | Path, negative_dir: str | Path | None = None) -> None:
        self.index = _read_manifest(Path(positive_dir).expanduser().resolve(), positive=True)
        if negative_dir is not None:
            self.index.extend(_read_manifest(Path(negative_dir).expanduser().resolve(), positive=False))

        by_file = defaultdict(list)
        seen = set()
        for sample in self.index:
            key = (sample.source_file, sample.rf_channel, sample.source_sample_idx)
            if key in seen:
                raise ValueError(f"Duplicate physical IQ sample: {key}")
            seen.add(key)
            by_file[sample.path].append(sample)
        reference = None
        for path, samples in by_file.items():
            settings = _check_file(path, samples)
            if reference is not None and settings != reference:
                raise ValueError(f"Inconsistent IQ sample length, rate or cleaning manifest: {path}")
            reference = settings
        assert reference is not None  # 清单读取时已拒绝空文件。
        self.sample_length, self.sample_rate, self.cleaning_manifest_sha256 = reference
        self._file_cache = H5FileHandleCache(rdcc_nbytes=0, max_files=8)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.index[idx]
        h5 = self._file_cache.get(sample.path)
        # 每个分量直接写入连续的 float32 行，避免分配完整的源精度切片。
        iq = np.empty((2, self.sample_length), dtype=np.float32)
        for i, key in enumerate(("I", "Q")):
            h5[key].read_direct(iq[i], np.s_[sample.output_row_idx, :])
        return torch.from_numpy(iq), torch.tensor(sample.detection_label, dtype=torch.int64)

    def close(self) -> None:
        self._file_cache.close()
