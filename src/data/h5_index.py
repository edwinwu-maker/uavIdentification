"""监督学习与聚类共享的 H5 样本索引。"""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from src.data.h5_schema import feature_settings, read_h5_metadata
from src.data.labels import BACKGROUND_LABEL, NON_RESEARCH_CLASS_CODES, parse_label
from src.utils.files import list_files_by_suffix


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


def build_h5_index(root: Path, feature: str, *, clustering: bool = False) -> list[H5Sample]:
    samples = []
    reference = {}
    for path in research_h5_files(root):
        if clustering and parse_label(path.name) == BACKGROUND_LABEL:
            continue
        with h5py.File(path, "r") as h5f:
            meta = read_h5_metadata(h5f, feature, require_indices=clustering)
            settings = feature_settings(h5f, feature)
            if meta.rf_mode == "independent":
                cleaned = "cleaning_manifest_sha256" in h5f.attrs
                if cleaned == clustering:
                    raise ValueError(f"Expected independent candidates for clustering and cleaned data for training: {path}")
                if cleaned:
                    settings["cleaning_manifest_sha256"] = h5f.attrs["cleaning_manifest_sha256"]
        if clustering and settings["spatial_shape"] != (1024, 1024):
            raise ValueError(f"Expected 1024x1024 STFT in {path}")
        if meta.rf_mode is not None:
            settings["rf_mode"] = meta.rf_mode
        for key, value in settings.items():
            source, expected = reference.setdefault(key, (path, value))
            if not np.array_equal(value, expected):
                raise ValueError(
                    f"Inconsistent H5 {key}: {source} = {expected}, {path} = {value}"
                )

        filename = str(path)
        for row, label in enumerate(meta.labels):
            idx = None if meta.source_indices is None else int(meta.source_indices[row])
            samples.append(H5Sample(filename, row, int(label), int(meta.rf_channels[row]), idx))
    return samples
