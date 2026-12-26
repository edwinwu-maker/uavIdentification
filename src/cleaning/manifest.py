"""DeepCluster 清洗常量、公共 CSV/身份校验工具，以及清洗清单加载与样本筛选。"""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from src.data.drone_rfa_io import rf_channels_from_filename
from src.data.labels import parse_label
from src.utils.files import compute_file_sha256

# 来源身份字段，顺序固定；不含 cluster_id，避免重聚类后影响逐样本审核复用。
SOURCE_IDENTITY_FIELDS = (
    "source_file",
    "source_row_idx",
    "original_label",
    "rf_channel",
    "source_sample_idx",
)
MANUAL_LABELS = ("video", "other", "uncertain")
MANUAL_LABEL_SET = frozenset(MANUAL_LABELS)
MANUAL_LABEL_DECISIONS = {"video": "keep", "other": "drop", "uncertain": "quarantine"}
DECISIONS = frozenset(("keep", "drop", "quarantine"))

REQUIRED_MANIFEST_COLUMNS = frozenset(("source_file", "rf_channel", "source_sample_idx", "decision"))
SUPPORTED_SOURCE_SUFFIXES = frozenset((".h5", ".mat"))


def parse_int_field(value: object, field: str, row_num: int, source_name: str = "cleaning manifest") -> int:
    """解析非空整数字段，缺失或格式错误时附带来源与行号抛错。"""
    text = str(value).strip()
    if not text:
        raise ValueError(f"Missing integer field '{field}' in {source_name} row {row_num}")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid integer field '{field}'={value!r} in {source_name} row {row_num}") from exc


def validate_source_filename(raw_name: object, row_num: int, source_name: str = "cleaning manifest") -> str:
    """校验 source_file 为纯文件名（不含路径分隔符或特殊目录名）。"""
    filename = str(raw_name).strip()
    if not filename or "/" in filename or "\\" in filename or filename in (".", "..") or Path(filename).name != filename:
        raise ValueError(f"source_file must be a pure basename in {source_name} row {row_num}: {filename!r}")
    return filename


def parse_review_boolean(value: str | bool | int, field: str) -> bool:
    """严格解析审核布尔字段（仅接受 true/false/1/0/空串）。"""
    text = str(value).strip().lower()
    if text not in ("", "true", "false", "1", "0"):
        raise ValueError(f"Invalid {field}: {value}")
    return text in ("true", "1")


def parse_manual_label(value: object, *, context: str = "") -> str:
    """归一化并校验 manual_label（允许空串或 video/other/uncertain）。"""
    label = str(value).strip().lower()
    if label and label not in MANUAL_LABEL_SET:
        suffix = f" in {context}" if context else ""
        raise ValueError(f"Invalid manual_label={label!r}{suffix}; expected video/other/uncertain or empty")
    return label


def validate_separate_dirs(source_root: Path, dest_root: Path) -> None:
    """确保输出目录与数据目录互不包含。"""
    if dest_root == source_root or source_root in dest_root.parents or dest_root in source_root.parents:
        raise ValueError("output-dir and data-dir must be separate directories")


def physical_sample_key(source_file: str, rf_channel: int, source_sample_idx: int) -> tuple[str, int, int]:
    """用 (file_id, rf_channel, source_sample_idx) 唯一标识物理 IQ 样本。"""
    return (Path(source_file).stem, int(rf_channel), int(source_sample_idx))


def iter_validated_physical_csv(
    path: Path,
    *,
    required_columns: Iterable[str],
    label: str,
    validate_drone_filename: bool = False,
    rf_mode: str = "normal",
    allowed_suffixes: frozenset[str] | None = None,
    allow_empty: bool = False,
) -> Iterator[tuple[int, dict[str, str], str, int | None, int, int, tuple[str, int, int]]]:
    """读取并逐行校验含物理样本身份的 CSV，产出 (行号, 原始行, source_file, expected_label, rf_channel, sample_idx, key)。"""
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    required = frozenset(required_columns)
    seen_any = False
    with path.open(newline="", encoding="utf-8-sig") as file_obj:
        reader = csv.DictReader(file_obj)
        fieldnames = set(reader.fieldnames or ())
        missing = sorted(required - fieldnames)
        if missing:
            raise ValueError(f"{label} is missing required columns {missing}: {path}")
        has_original_label = "original_label" in fieldnames
        for row_num, row in enumerate(reader, start=2):
            seen_any = True
            source_file = validate_source_filename(row.get("source_file", ""), row_num, path.name)
            if allowed_suffixes is not None and Path(source_file).suffix.lower() not in allowed_suffixes:
                raise ValueError(f"Unsupported source_file suffix in {path.name} row {row_num}: {source_file!r}")
            expected_label: int | None = None
            allowed_channels: tuple[int, ...] = (0, 1)
            if validate_drone_filename:
                try:
                    expected_label = parse_label(source_file)
                    allowed_channels = rf_channels_from_filename(source_file, rf_mode=rf_mode)
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"Invalid DroneRFa source_file in {path.name} row {row_num}: {source_file!r}") from exc
                if has_original_label and str(row.get("original_label", "")).strip() != "":
                    original_label = parse_int_field(row["original_label"], "original_label", row_num, path.name)
                    if original_label != expected_label:
                        raise ValueError(
                            f"original_label={original_label} mismatches filename label {expected_label} "
                            f"in {path.name} row {row_num}"
                        )
            rf_channel = parse_int_field(row.get("rf_channel", ""), "rf_channel", row_num, path.name)
            if rf_channel not in allowed_channels:
                expected = " or ".join(f"RF{ch}" for ch in allowed_channels)
                raise ValueError(
                    f"Invalid rf_channel={rf_channel} for {source_file} in {path.name} row {row_num} "
                    f"(rf_mode={rf_mode}, expected {expected})"
                )
            sample_idx = parse_int_field(row.get("source_sample_idx", ""), "source_sample_idx", row_num, path.name)
            if sample_idx < 0:
                raise ValueError(f"Negative source_sample_idx={sample_idx} in {path.name} row {row_num}")
            yield row_num, row, source_file, expected_label, rf_channel, sample_idx, physical_sample_key(
                source_file, rf_channel, sample_idx
            )
    if not seen_any and not allow_empty:
        raise ValueError(f"{label} is empty: {path}")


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
    sample_length: int | None = None
    drop_keys: frozenset[tuple[str, int, int]] = frozenset()

    def keep_file_ids(self, *, include_labels: set[int] | None = None) -> set[str]:
        """返回满足类别筛选且至少包含一条 keep 样本的 file_id 集合。"""
        return {
            file_id
            for file_id, channels in self.keep_indices_by_file_channel.items()
            if any(channels.values()) and (include_labels is None or self.file_labels[file_id] in include_labels)
        }

    def selected_indices_for_file(
        self,
        mat_name: str,
        channel_sample_counts: Mapping[int, int],
    ) -> dict[int, list[int]]:
        """校验单文件通道与样本范围，返回各通道保留的原始样本索引列表。"""
        file_id = Path(mat_name).stem
        if file_id not in self.manifest_file_ids:
            raise ValueError(f"Source file is not present in cleaning manifest: {mat_name}")

        for rf_channel, max_sample_idx in self.max_index_by_file_channel.get(file_id, {}).items():
            if rf_channel not in channel_sample_counts:
                raise ValueError(f"Cleaning manifest references unexpected RF{rf_channel} for {mat_name}")
            available = channel_sample_counts[rf_channel]
            if max_sample_idx >= available:
                raise ValueError(
                    f"Cleaning manifest source_sample_idx={max_sample_idx} out of range for "
                    f"{mat_name} RF{rf_channel} (available={available}; check --sample-length)"
                )

        keep_by_channel = self.keep_indices_by_file_channel.get(file_id, {})
        return {rf_channel: list(keep_by_channel.get(rf_channel, ())) for rf_channel in channel_sample_counts}


def load_cleaning_manifest(
    manifest_path: str | Path, *, rf_mode: str = "normal", sample_length: int | None = None,
) -> CleaningManifest:
    """读取并严格校验 deepcluster_cleaning_manifest.csv。"""
    path = Path(manifest_path).expanduser()
    keep_lists: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    max_indices: dict[str, dict[int, int]] = defaultdict(dict)
    manifest_file_ids: set[str] = set()
    file_labels: dict[str, int] = {}
    decision_counts: Counter[str] = Counter()
    seen_keys: set[tuple[str, int, int]] = set()
    drop_keys: set[tuple[str, int, int]] = set()

    selected = set()
    unselected = set()
    for row_num, row, _source_file, expected_label, rf_channel, sample_idx, key in iter_validated_physical_csv(
        path,
        required_columns=REQUIRED_MANIFEST_COLUMNS,
        label="Cleaning manifest",
        validate_drone_filename=True,
        rf_mode=rf_mode,
        allowed_suffixes=SUPPORTED_SOURCE_SUFFIXES,
    ):
        decision = str(row.get("decision", "")).strip().lower()
        if rf_mode == "independent":
            length = parse_int_field(row.get("sample_length", ""), "sample_length", row_num, path.name)
            if sample_length is None:
                sample_length = length
            if length <= 0 or length != sample_length:
                raise ValueError(f"Inconsistent sample_length in {path}")
            if expected_label == 0 and decision != "keep":
                raise ValueError("Background must keep both channels")
            if decision == "not_selected":
                unselected.add((key[0], sample_idx))
            if expected_label and decision == "keep":
                pair = key[0], sample_idx
                if pair in selected:
                    raise ValueError(f"Multiple selected channels for {pair}")
                selected.add(pair)
        if decision not in DECISIONS and not (rf_mode == "independent" and decision == "not_selected"):
            raise ValueError(f"Invalid decision={decision!r} in {path.name} row {row_num}")
        if key in seen_keys:
            raise ValueError(f"Duplicate sample identity {key} in {path.name} row {row_num}")
        seen_keys.add(key)

        file_id = key[0]
        manifest_file_ids.add(file_id)
        assert expected_label is not None
        file_labels[file_id] = expected_label
        decision_counts[decision] += 1
        if sample_idx > max_indices[file_id].get(rf_channel, -1):
            max_indices[file_id][rf_channel] = sample_idx
        if decision == "keep":
            keep_lists[file_id][rf_channel].append(sample_idx)
        elif decision == "drop":
            drop_keys.add(key)

    if unselected - selected:
        raise ValueError("not_selected requires a kept partner")
    if rf_mode == "independent" and any((fid, 1 - ch, idx) not in seen_keys for fid, ch, idx in seen_keys):
        raise ValueError("Missing RF partner in independent manifest")
    if decision_counts["keep"] == 0:
        raise ValueError(f"Cleaning manifest contains no 'keep' samples: {path}")

    return CleaningManifest(
        path=path.resolve(),
        sha256=compute_file_sha256(path),
        keep_indices_by_file_channel={
            fid: {ch: tuple(sorted(idxs)) for ch, idxs in sorted(chs.items())}
            for fid, chs in keep_lists.items()
        },
        max_index_by_file_channel={fid: dict(sorted(chs.items())) for fid, chs in max_indices.items()},
        manifest_file_ids=frozenset(manifest_file_ids),
        file_labels=file_labels,
        decision_counts={action: int(decision_counts[action]) for action in sorted(DECISIONS.union(decision_counts))},
        sample_length=sample_length,
        drop_keys=frozenset(drop_keys),
    )
