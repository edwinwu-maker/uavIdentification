"""加载、校验并应用 DeepCluster 清洗清单，按 (file_id, rf_channel, source_sample_idx) 过滤原始 IQ。"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from src.data.deepcluster_constants import DECISIONS
from src.data.drone_rfa_io import (
    SampleRecord,
    parse_label,
    read_iq_samples,
    rf_channels_from_filename,
)
from src.utils.files import compute_file_sha256

REQUIRED_MANIFEST_COLUMNS = frozenset(("source_file", "rf_channel", "source_sample_idx", "decision"))
SUPPORTED_SOURCE_SUFFIXES = frozenset((".h5", ".mat"))


def _parse_int_field(value: object, field: str, row_num: int) -> int:
    text = str(value).strip()
    if not text:
        raise ValueError(f"Missing integer field '{field}' in cleaning manifest row {row_num}")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid integer field '{field}'={value!r} in cleaning manifest row {row_num}"
        ) from exc


@dataclass(frozen=True)
class CleaningManifest:
    """已校验的 DeepCluster 清洗清单，用于按 file_id 与通道筛选保留 IQ 样本。"""

    path: Path
    sha256: str
    keep_indices_by_file_channel: Mapping[str, Mapping[int, tuple[int, ...]]]
    max_index_by_file_channel: Mapping[str, Mapping[int, int]]
    manifest_file_ids: frozenset[str]
    file_labels: Mapping[str, int]
    decision_counts: Mapping[str, int]

    def keep_file_ids(self, *, include_labels: set[int] | None = None) -> set[str]:
        """返回满足类别筛选且至少包含一条 keep 样本的 file_id 集合。"""
        result: set[str] = set()
        for file_id, channels in self.keep_indices_by_file_channel.items():
            if not any(channels.values()):
                continue
            if include_labels is not None and self.file_labels[file_id] not in include_labels:
                continue
            result.add(file_id)
        return result

    def selected_indices_for_file(
        self,
        mat_name: str,
        channel_sample_counts: Mapping[int, int],
    ) -> dict[int, list[int]]:
        """校验单文件通道与样本范围，返回按通道顺序排列的 keep 原始样本索引列表。"""
        file_id = Path(mat_name).stem
        if file_id not in self.manifest_file_ids:
            raise ValueError(f"Source file is not present in cleaning manifest: {mat_name}")

        manifest_max_by_channel = self.max_index_by_file_channel.get(file_id, {})
        for rf_channel, max_sample_idx in manifest_max_by_channel.items():
            if rf_channel not in channel_sample_counts:
                raise ValueError(
                    f"Cleaning manifest references unexpected RF{rf_channel} for {mat_name}"
                )
            available_samples = channel_sample_counts[rf_channel]
            if max_sample_idx >= available_samples:
                raise ValueError(
                    f"Cleaning manifest source_sample_idx={max_sample_idx} out of range for "
                    f"{mat_name} RF{rf_channel} (available={available_samples}; check --sample-length)"
                )

        keep_by_channel = self.keep_indices_by_file_channel.get(file_id, {})
        return {
            rf_channel: list(keep_by_channel.get(rf_channel, ()))
            for rf_channel in channel_sample_counts
        }

    def filter_sample_records(
        self,
        records: Sequence[SampleRecord],
        *,
        require_all_files_listed: bool = True,
    ) -> list[SampleRecord]:
        """按清单过滤 SampleRecord 序列，仅保留 decision == keep 的记录并保持原有顺序。"""
        record_file_ids: set[str] = set()
        available_max_by_file_channel: dict[tuple[str, int], int] = {}
        for record in records:
            file_id = Path(record.path).stem
            record_file_ids.add(file_id)
            key = (file_id, int(record.rf_channel))
            previous = available_max_by_file_channel.get(key, -1)
            if record.sample_idx > previous:
                available_max_by_file_channel[key] = int(record.sample_idx)

        if require_all_files_listed:
            missing = sorted(record_file_ids - self.manifest_file_ids)
            if missing:
                raise ValueError(
                    f"Test files missing from cleaning manifest ({len(missing)}): {missing[:5]}"
                )

        # 核验清单中的最大样本索引未超出当前 .mat 切分长度，防止 --sample-length 错配。
        for file_id in sorted(record_file_ids & self.manifest_file_ids):
            for rf_channel, max_manifest_idx in self.max_index_by_file_channel.get(file_id, {}).items():
                key = (file_id, rf_channel)
                if key not in available_max_by_file_channel:
                    raise ValueError(
                        f"Cleaning manifest references RF{rf_channel} absent from records for {file_id}"
                    )
                if max_manifest_idx > available_max_by_file_channel[key]:
                    raise ValueError(
                        f"Cleaning manifest source_sample_idx={max_manifest_idx} exceeds available "
                        f"samples for {file_id} RF{rf_channel} "
                        f"(max={available_max_by_file_channel[key]}; check --sample-length)"
                    )

        keep_lookup = {
            (file_id, rf_channel): frozenset(indices)
            for file_id in record_file_ids
            for rf_channel, indices in self.keep_indices_by_file_channel.get(file_id, {}).items()
            if indices
        }
        return [
            record
            for record in records
            if record.sample_idx in keep_lookup.get((Path(record.path).stem, int(record.rf_channel)), ())
        ]


def load_cleaning_manifest(manifest_path: str | Path) -> CleaningManifest:
    """读取并严格校验 deepcluster_cleaning_manifest.csv。"""
    path = Path(manifest_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Cleaning manifest does not exist: {path}")

    keep_lists: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    max_indices: dict[str, dict[int, int]] = defaultdict(dict)
    manifest_file_ids: set[str] = set()
    file_labels: dict[str, int] = {}
    decision_counts: Counter[str] = Counter()
    seen_keys: set[tuple[str, int, int]] = set()

    with path.open(newline="", encoding="utf-8-sig") as file_obj:
        reader = csv.DictReader(file_obj)
        fieldnames = set(reader.fieldnames or ())
        missing_columns = sorted(REQUIRED_MANIFEST_COLUMNS - fieldnames)
        if missing_columns:
            raise ValueError(
                f"Cleaning manifest is missing required columns {missing_columns}: {path}"
            )
        has_original_label = "original_label" in fieldnames

        for row_num, row in enumerate(reader, start=2):
            source_file = str(row.get("source_file", "")).strip()
            if (
                not source_file
                or "/" in source_file
                or "\\" in source_file
                or source_file in (".", "..")
                or Path(source_file).name != source_file
            ):
                raise ValueError(
                    f"source_file must be a pure basename in cleaning manifest row {row_num}: {source_file!r}"
                )
            suffix = Path(source_file).suffix.lower()
            if suffix not in SUPPORTED_SOURCE_SUFFIXES:
                raise ValueError(
                    f"Unsupported source_file suffix in cleaning manifest row {row_num}: {source_file!r}"
                )

            try:
                expected_label = parse_label(source_file)
                allowed_channels = rf_channels_from_filename(source_file)
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"Invalid DroneRFa source_file in cleaning manifest row {row_num}: {source_file!r}"
                ) from exc

            if has_original_label and str(row.get("original_label", "")).strip() != "":
                original_label = _parse_int_field(row["original_label"], "original_label", row_num)
                if original_label != expected_label:
                    raise ValueError(
                        f"original_label={original_label} does not match filename label "
                        f"{expected_label} in cleaning manifest row {row_num}: {source_file}"
                    )

            rf_channel = _parse_int_field(row["rf_channel"], "rf_channel", row_num)
            if rf_channel not in (0, 1) or rf_channel not in allowed_channels:
                raise ValueError(
                    f"Invalid rf_channel={rf_channel} for {source_file} in cleaning manifest row {row_num}"
                )

            sample_idx = _parse_int_field(row["source_sample_idx"], "source_sample_idx", row_num)
            if sample_idx < 0:
                raise ValueError(
                    f"Negative source_sample_idx={sample_idx} in cleaning manifest row {row_num}"
                )

            decision = str(row.get("decision", "")).strip().lower()
            if decision not in DECISIONS:
                raise ValueError(
                    f"Invalid decision={decision!r} in cleaning manifest row {row_num}"
                )

            file_id = Path(source_file).stem
            key = (file_id, rf_channel, sample_idx)
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate sample identity {key} in cleaning manifest row {row_num}"
                )
            seen_keys.add(key)

            manifest_file_ids.add(file_id)
            file_labels[file_id] = expected_label
            decision_counts[decision] += 1
            previous_max = max_indices[file_id].get(rf_channel, -1)
            if sample_idx > previous_max:
                max_indices[file_id][rf_channel] = sample_idx
            if decision == "keep":
                keep_lists[file_id][rf_channel].append(sample_idx)

    if not seen_keys:
        raise ValueError(f"Cleaning manifest is empty: {path}")
    if decision_counts["keep"] == 0:
        raise ValueError(f"Cleaning manifest contains no 'keep' samples: {path}")

    frozen_keep = {
        file_id: {
            rf_channel: tuple(sorted(indices))
            for rf_channel, indices in sorted(channels.items())
        }
        for file_id, channels in keep_lists.items()
    }
    frozen_max = {
        file_id: dict(sorted(channels.items()))
        for file_id, channels in max_indices.items()
    }
    return CleaningManifest(
        path=path.resolve(),
        sha256=compute_file_sha256(path),
        keep_indices_by_file_channel=frozen_keep,
        max_index_by_file_channel=frozen_max,
        manifest_file_ids=frozenset(manifest_file_ids),
        file_labels=file_labels,
        decision_counts={action: int(decision_counts[action]) for action in sorted(DECISIONS)},
    )


def read_selected_iq_samples(
    h5_file: h5py.File,
    *,
    rf_channel: int,
    sample_length: int,
    sample_indices: Sequence[int],
) -> np.ndarray:
    """仅读取指定升序 sample_indices 的 IQ 片段；合并连续区间以减少 HDF5 切片次数。"""
    if not sample_indices:
        raise ValueError("sample_indices must be non-empty")
    indices = [int(idx) for idx in sample_indices]
    if indices[0] < 0 or any(curr <= prev for prev, curr in zip(indices, indices[1:])):
        raise ValueError(f"sample_indices must be strictly increasing non-negative ints: {indices}")

    # 将连续索引合并成 [start, end) 区间，避免读取被丢弃的中间样本。
    runs: list[tuple[int, int]] = []
    run_start = indices[0]
    run_end = indices[0] + 1
    for idx in indices[1:]:
        if idx == run_end:
            run_end += 1
        else:
            runs.append((run_start, run_end))
            run_start = idx
            run_end = idx + 1
    runs.append((run_start, run_end))

    if len(runs) == 1:
        start, end = runs[0]
        return read_iq_samples(
            h5_file,
            rf_channel=rf_channel,
            sample_length=sample_length,
            start_sample_idx=start,
            end_sample_idx=end,
        )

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
    return np.concatenate(chunks, axis=0)
