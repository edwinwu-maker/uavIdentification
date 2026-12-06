"""独立于 DeepCluster 训练的清洗盲审抽样与效果评估模块。"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np

from src.data.deepcluster_constants import DECISIONS, MANUAL_LABELS
from src.data.deepcluster_export import parse_review_boolean
from src.data.deepcluster_review import save_stft_review_image
from src.data.drone_rfa_io import RESEARCH_LABELS, parse_label, rf_channels_from_filename
from src.data.stft_clustering import scan_clean_stft_h5
from src.utils.files import compute_file_sha256, write_csv, write_json

DEFAULT_AUDIT_LABELS = (4, 6, 8, 10, 11, 12, 13, 14, 15, 16)
DEFAULT_AUDIT_RF_CHANNELS = (0, 1)
MANUAL_LABEL_SET = frozenset(MANUAL_LABELS)
AUDIT_CSV_FIELDS = (
    "display_id",
    "review_id",
    "image_path",
    "source_file",
    "source_row_idx",
    "original_label",
    "rf_channel",
    "source_sample_idx",
    "manual_label",
)
REQUIRED_AUDIT_COLUMNS = frozenset(("source_file", "rf_channel", "source_sample_idx", "manual_label"))
REQUIRED_MANIFEST_COLUMNS = frozenset(("source_file", "rf_channel", "source_sample_idx", "decision"))
REQUIRED_EXCLUDE_COLUMNS = frozenset(("source_file", "rf_channel", "source_sample_idx"))


def _parse_int(value: object, field: str, row_num: int, source_name: str) -> int:
    text = str(value).strip()
    if not text:
        raise ValueError(f"Missing integer field '{field}' in {source_name} row {row_num}")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(
            f"Invalid integer field '{field}'={value!r} in {source_name} row {row_num}"
        ) from exc


def _validate_source_filename(raw_name: object, row_num: int, source_name: str) -> str:
    filename = str(raw_name).strip()
    if (
        not filename
        or "/" in filename
        or "\\" in filename
        or filename in (".", "..")
        or Path(filename).name != filename
    ):
        raise ValueError(
            f"source_file must be a pure basename in {source_name} row {row_num}: {filename!r}"
        )
    return filename


def _physical_key(source_file: str, rf_channel: int, source_sample_idx: int) -> tuple[str, int, int]:
    """用 (file_id, rf_channel, source_sample_idx) 唯一标识物理 IQ 样本，脱离具体运行索引。"""
    return (Path(source_file).stem, int(rf_channel), int(source_sample_idx))


def _load_excluded_review_keys(exclude_review_csvs: Sequence[str | Path]) -> set[tuple[str, int, int]]:
    excluded: set[tuple[str, int, int]] = set()
    for raw_path in exclude_review_csvs:
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Exclude review CSV does not exist: {path}")
        with path.open(newline="", encoding="utf-8-sig") as file_obj:
            reader = csv.DictReader(file_obj)
            fieldnames = set(reader.fieldnames or ())
            missing = sorted(REQUIRED_EXCLUDE_COLUMNS - fieldnames)
            if missing:
                raise ValueError(f"Exclude review CSV is missing columns {missing}: {path}")
            for row_num, row in enumerate(reader, start=2):
                source_file = _validate_source_filename(row.get("source_file", ""), row_num, path.name)
                rf_channel = _parse_int(row.get("rf_channel", ""), "rf_channel", row_num, path.name)
                sample_idx = _parse_int(
                    row.get("source_sample_idx", ""), "source_sample_idx", row_num, path.name
                )
                if rf_channel not in (0, 1) or sample_idx < 0:
                    raise ValueError(
                        f"Invalid sample identity in {path.name} row {row_num}: "
                        f"rf_channel={rf_channel}, source_sample_idx={sample_idx}"
                    )
                excluded.add(_physical_key(source_file, rf_channel, sample_idx))
    return excluded


def sample_cleaning_audit_set(
    *,
    data_dir: str | Path,
    output_dir: str | Path,
    labels: Sequence[int] = DEFAULT_AUDIT_LABELS,
    rf_channels: Sequence[int] = DEFAULT_AUDIT_RF_CHANNELS,
    per_stratum: int = 15,
    seed: int = 42,
    exclude_review_csvs: Sequence[str | Path] | None = None,
) -> dict[str, object]:
    """按 (original_label, rf_channel) 分层随机盲抽独立审计集并写出 audit.csv 与盲审 PNG。"""
    if per_stratum <= 0:
        raise ValueError("per_stratum must be positive")
    label_list = sorted({int(label) for label in labels})
    if not label_list or any(label == 0 or label not in RESEARCH_LABELS for label in label_list):
        raise ValueError(f"labels must be non-empty UAV research labels (2..16), got {label_list}")
    channel_list = sorted({int(ch) for ch in rf_channels})
    if not channel_list or not set(channel_list).issubset({0, 1}):
        raise ValueError(f"rf_channels must be a non-empty subset of (0, 1), got {channel_list}")

    source_root = Path(data_dir).expanduser().resolve()
    dest_root = Path(output_dir).expanduser().resolve()
    if dest_root == source_root or source_root in dest_root.parents or dest_root in source_root.parents:
        raise ValueError("output-dir and data-dir must be separate directories")
    if (dest_root / "audit.csv").exists() or (dest_root / "audit_images").exists():
        raise FileExistsError(
            f"Refusing to overwrite existing audit benchmark in {dest_root}"
        )

    exclude_paths = [Path(p).expanduser().resolve() for p in (exclude_review_csvs or ())]
    excluded_keys = _load_excluded_review_keys(exclude_paths)

    label_set = set(label_list)
    channel_set = set(channel_list)
    all_samples = scan_clean_stft_h5(source_root)
    strata: dict[tuple[int, int], list] = defaultdict(list)
    excluded_hits = 0
    for sample in all_samples:
        if sample.label not in label_set or sample.rf_channel not in channel_set:
            continue
        key = _physical_key(Path(sample.path).name, sample.rf_channel, sample.source_sample_idx)
        if key in excluded_keys:
            excluded_hits += 1
            continue
        strata[(sample.label, sample.rf_channel)].append(sample)

    if not strata:
        raise ValueError("No candidate samples available after label/channel/exclude filtering")

    rng = np.random.default_rng(seed)
    selected_samples = []
    per_stratum_counts: dict[str, dict[str, int]] = {}
    for label, rf_channel in sorted(strata):
        candidates = sorted(
            strata[(label, rf_channel)],
            key=lambda item: (Path(item.path).name, item.row_idx),
        )
        chosen_positions = sorted(rng.permutation(len(candidates))[:per_stratum].tolist())
        chosen = [candidates[pos] for pos in chosen_positions]
        selected_samples.extend(chosen)
        per_stratum_counts[f"T{label:04b}_RF{rf_channel}"] = {
            "label": label,
            "rf_channel": rf_channel,
            "candidate_count": len(candidates),
            "sampled_count": len(chosen),
        }

    # 按分层结果确定性写出盲审图片；仅显示 A000001 短编号，避免先入为主。
    image_dir = dest_root / "audit_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    audit_rows: list[dict[str, object]] = []
    with ExitStack() as stack:
        handles: dict[str, h5py.File] = {}
        for number, sample in enumerate(selected_samples, start=1):
            source_file = Path(sample.path).name
            key_tuple = (
                source_file,
                str(sample.row_idx),
                str(sample.label),
                str(sample.rf_channel),
                str(sample.source_sample_idx),
            )
            review_id = "A" + hashlib.sha256(json.dumps(key_tuple).encode("utf-8")).hexdigest()[:16]
            display_id = f"A{number:06d}"
            rel_image_path = (Path("audit_images") / f"{display_id}_{review_id}.png").as_posix()
            if sample.path not in handles:
                handles[sample.path] = stack.enter_context(h5py.File(sample.path, "r"))
            save_stft_review_image(
                handles[sample.path]["stft"][sample.row_idx, 0],
                display_id,
                dest_root / rel_image_path,
            )
            audit_rows.append({
                "display_id": display_id,
                "review_id": review_id,
                "image_path": rel_image_path,
                "source_file": source_file,
                "source_row_idx": sample.row_idx,
                "original_label": sample.label,
                "rf_channel": sample.rf_channel,
                "source_sample_idx": sample.source_sample_idx,
                "manual_label": "",
            })

    write_csv(dest_root / "audit.csv", audit_rows, AUDIT_CSV_FIELDS)
    report: dict[str, object] = {
        "review_type": "held_out_cleaning_audit_sampling",
        "data_dir": str(source_root),
        "output_dir": str(dest_root),
        "labels": label_list,
        "rf_channels": channel_list,
        "per_stratum": per_stratum,
        "seed": seed,
        "exclude_review_csvs": [str(p) for p in exclude_paths],
        "excluded_review_key_count": len(excluded_keys),
        "excluded_candidate_hits": excluded_hits,
        "total_candidate_count": sum(item["candidate_count"] for item in per_stratum_counts.values()),
        "sampled_count": len(audit_rows),
        "per_stratum_counts": per_stratum_counts,
        "manual_labels": list(MANUAL_LABELS),
    }
    write_json(dest_root / "audit_sampling_report.json", report)
    return report


def compute_audit_rates(rows: Sequence[Mapping[str, object]]) -> dict[str, float | None]:
    """计算独立盲审标签与清洗处置之间的比例指标。"""
    videos = [row for row in rows if row["audit_label"] == "video"]
    negatives = [row for row in rows if row["audit_label"] == "other"]
    definite_drops = [row for row in videos + negatives if row["decision"] == "drop"]
    return {
        "video_retention": sum(row["decision"] == "keep" for row in videos) / len(videos) if videos else None,
        "video_false_drop_rate": sum(row["decision"] == "drop" for row in videos) / len(videos) if videos else None,
        "video_quarantine_rate": sum(row["decision"] == "quarantine" for row in videos) / len(videos) if videos else None,
        "nonvideo_drop_recall": sum(row["decision"] == "drop" for row in negatives) / len(negatives) if negatives else None,
        "drop_precision": sum(row["audit_label"] != "video" for row in definite_drops) / len(definite_drops) if definite_drops else None,
        "quarantine_rate": sum(row["decision"] == "quarantine" for row in rows) / len(rows) if rows else None,
    }


def _summarize_audit_group(
    reviewed: Sequence[Mapping[str, object]],
    audit_count: int,
    *,
    bootstrap_samples: int,
    seed: int,
    include_ci: bool,
    include_error_samples: bool,
) -> dict[str, object]:
    rates = compute_audit_rates(reviewed)
    groups: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in reviewed:
        groups[str(row["source_file"])].append(row)

    summary: dict[str, object] = {
        "audit_count": audit_count,
        "labeled_count": len(reviewed),
        "source_file_count": len(groups),
        "label_counts": dict(Counter(row["audit_label"] for row in reviewed)),
        "label_decisions": {
            label: dict(Counter(row["decision"] for row in reviewed if row["audit_label"] == label))
            for label in sorted(MANUAL_LABELS)
        },
        **rates,
    }
    if include_ci:
        intervals: dict[str, list[float] | None] = {key: None for key in rates}
        if len(groups) >= 2 and bootstrap_samples:
            files = sorted(groups)
            rng = np.random.default_rng(seed)
            values: dict[str, list[float]] = defaultdict(list)
            for _ in range(bootstrap_samples):
                sample = [row for index in rng.integers(len(files), size=len(files)) for row in groups[files[index]]]
                for key, value in compute_audit_rates(sample).items():
                    if value is not None:
                        values[key].append(value)
            for key, samples in values.items():
                intervals[key] = np.quantile(samples, (0.025, 0.975)).tolist()
        summary["file_bootstrap_ci95"] = intervals
        summary["bootstrap_samples"] = bootstrap_samples
        summary["bootstrap_seed"] = seed

    if include_error_samples:
        def _pack_sample(row: Mapping[str, object]) -> dict[str, object]:
            return {
                "display_id": str(row.get("display_id", "")),
                "source_file": str(row["source_file"]),
                "original_label": int(row["original_label"]),
                "rf_channel": int(row["rf_channel"]),
                "source_sample_idx": int(row["source_sample_idx"]),
                "work_dir": str(row.get("work_dir", "")),
                "decision_reason": str(row.get("decision_reason", "")),
            }

        summary["false_dropped_video_samples"] = [
            _pack_sample(row) for row in reviewed if row["audit_label"] == "video" and row["decision"] == "drop"
        ]
        summary["quarantined_video_samples"] = [
            _pack_sample(row) for row in reviewed if row["audit_label"] == "video" and row["decision"] == "quarantine"
        ]
    return summary


def _load_audit_csv(audit_path: Path) -> list[dict[str, object]]:
    if not audit_path.is_file():
        raise FileNotFoundError(f"Audit CSV does not exist: {audit_path}")
    rows: list[dict[str, object]] = []
    seen_keys: set[tuple[str, int, int]] = set()
    with audit_path.open(newline="", encoding="utf-8-sig") as file_obj:
        reader = csv.DictReader(file_obj)
        fieldnames = set(reader.fieldnames or ())
        missing = sorted(REQUIRED_AUDIT_COLUMNS - fieldnames)
        if missing:
            raise ValueError(f"Audit CSV is missing required columns {missing}: {audit_path}")
        has_original_label = "original_label" in fieldnames
        for row_num, row in enumerate(reader, start=2):
            source_file = _validate_source_filename(row.get("source_file", ""), row_num, audit_path.name)
            try:
                expected_label = parse_label(source_file)
                allowed_channels = rf_channels_from_filename(source_file)
            except (KeyError, ValueError) as exc:
                raise ValueError(
                    f"Invalid DroneRFa source_file in {audit_path.name} row {row_num}: {source_file!r}"
                ) from exc
            if has_original_label and str(row.get("original_label", "")).strip() != "":
                original_label = _parse_int(row["original_label"], "original_label", row_num, audit_path.name)
                if original_label != expected_label:
                    raise ValueError(
                        f"original_label={original_label} mismatches filename label {expected_label} "
                        f"in {audit_path.name} row {row_num}"
                    )
            rf_channel = _parse_int(row["rf_channel"], "rf_channel", row_num, audit_path.name)
            if rf_channel not in (0, 1) or rf_channel not in allowed_channels:
                raise ValueError(
                    f"Invalid rf_channel={rf_channel} for {source_file} in {audit_path.name} row {row_num}"
                )
            sample_idx = _parse_int(row["source_sample_idx"], "source_sample_idx", row_num, audit_path.name)
            if sample_idx < 0:
                raise ValueError(f"Negative source_sample_idx={sample_idx} in {audit_path.name} row {row_num}")
            manual_label = str(row.get("manual_label", "")).strip().lower()
            if manual_label and manual_label not in MANUAL_LABEL_SET:
                raise ValueError(
                    f"Invalid manual_label={manual_label!r} in {audit_path.name} row {row_num}; "
                    "expected video/other/uncertain or empty"
                )
            key = _physical_key(source_file, rf_channel, sample_idx)
            if key in seen_keys:
                raise ValueError(f"Duplicate audit sample identity {key} in {audit_path.name} row {row_num}")
            seen_keys.add(key)
            rows.append({
                "key": key,
                "display_id": str(row.get("display_id", "")).strip(),
                "source_file": source_file,
                "original_label": expected_label,
                "rf_channel": rf_channel,
                "source_sample_idx": sample_idx,
                "manual_label": manual_label,
            })
    if not rows:
        raise ValueError(f"Audit CSV is empty: {audit_path}")
    return rows


def _load_manifest_lookup(manifest_path: Path) -> dict[tuple[str, int, int], dict[str, object]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Cleaning manifest does not exist: {manifest_path}")
    lookup: dict[tuple[str, int, int], dict[str, object]] = {}
    with manifest_path.open(newline="", encoding="utf-8-sig") as file_obj:
        reader = csv.DictReader(file_obj)
        fieldnames = set(reader.fieldnames or ())
        missing = sorted(REQUIRED_MANIFEST_COLUMNS - fieldnames)
        if missing:
            raise ValueError(
                f"Cleaning manifest is missing required columns {missing}: {manifest_path}"
            )
        for row_num, row in enumerate(reader, start=2):
            source_file = _validate_source_filename(row.get("source_file", ""), row_num, manifest_path.name)
            rf_channel = _parse_int(row["rf_channel"], "rf_channel", row_num, manifest_path.name)
            sample_idx = _parse_int(
                row["source_sample_idx"], "source_sample_idx", row_num, manifest_path.name
            )
            if rf_channel not in (0, 1) or sample_idx < 0:
                raise ValueError(
                    f"Invalid sample identity in {manifest_path.name} row {row_num}: "
                    f"rf_channel={rf_channel}, source_sample_idx={sample_idx}"
                )
            decision = str(row.get("decision", "")).strip().lower()
            if decision not in DECISIONS:
                raise ValueError(
                    f"Invalid decision={decision!r} in {manifest_path.name} row {row_num}"
                )
            key = _physical_key(source_file, rf_channel, sample_idx)
            if key in lookup:
                raise ValueError(f"Duplicate sample identity {key} in {manifest_path.name} row {row_num}")
            lookup[key] = {
                "source_file": source_file,
                "decision": decision,
                "decision_reason": str(row.get("decision_reason", "")).strip(),
                "work_dir": str(row.get("work_dir", "")).strip(),
                "sample_reviewed": parse_review_boolean(row.get("sample_reviewed", ""), "sample_reviewed"),
            }
    if not lookup:
        raise ValueError(f"Cleaning manifest is empty: {manifest_path}")
    return lookup


def evaluate_cleaning_audit(
    *,
    audit_csv: str | Path,
    cleaning_manifest: str | Path,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """用固定盲审基准表评估清洗清单，输出总体、按通道和按类别的清洗质量报告。"""
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be non-negative")
    audit_path = Path(audit_csv).expanduser().resolve()
    manifest_path = Path(cleaning_manifest).expanduser().resolve()

    audit_rows = _load_audit_csv(audit_path)
    manifest_lookup = _load_manifest_lookup(manifest_path)

    missing_keys = [row["key"] for row in audit_rows if row["key"] not in manifest_lookup]
    if missing_keys:
        raise ValueError(
            f"Audit samples missing from cleaning manifest ({len(missing_keys)}): {missing_keys[:5]}"
        )

    # 严格拦截开发审核集与盲审集重叠，确保评估指标无泄漏。
    overlap_keys = [row["key"] for row in audit_rows if manifest_lookup[row["key"]]["sample_reviewed"]]
    if overlap_keys:
        raise ValueError(
            f"Development/audit overlap detected ({len(overlap_keys)} samples): {overlap_keys[:5]}"
        )

    matched_all: list[dict[str, object]] = []
    reviewed_labeled: list[dict[str, object]] = []
    for row in audit_rows:
        manifest_entry = manifest_lookup[row["key"]]
        merged = {
            "display_id": row["display_id"],
            "source_file": row["source_file"],
            "original_label": row["original_label"],
            "rf_channel": row["rf_channel"],
            "source_sample_idx": row["source_sample_idx"],
            "audit_label": row["manual_label"],
            "decision": manifest_entry["decision"],
            "decision_reason": manifest_entry["decision_reason"],
            "work_dir": manifest_entry["work_dir"],
        }
        matched_all.append(merged)
        if row["manual_label"]:
            reviewed_labeled.append(merged)

    overall = _summarize_audit_group(
        reviewed_labeled,
        len(matched_all),
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        include_ci=True,
        include_error_samples=True,
    )

    per_rf_channel: dict[str, dict[str, object]] = {}
    for rf_channel in sorted({int(row["rf_channel"]) for row in matched_all}):
        ch_all = [row for row in matched_all if int(row["rf_channel"]) == rf_channel]
        ch_labeled = [row for row in reviewed_labeled if int(row["rf_channel"]) == rf_channel]
        per_rf_channel[str(rf_channel)] = _summarize_audit_group(
            ch_labeled,
            len(ch_all),
            bootstrap_samples=bootstrap_samples,
            seed=seed,
            include_ci=True,
            include_error_samples=True,
        )

    per_class: dict[str, dict[str, object]] = {}
    for label in sorted({int(row["original_label"]) for row in matched_all}):
        cls_all = [row for row in matched_all if int(row["original_label"]) == label]
        cls_labeled = [row for row in reviewed_labeled if int(row["original_label"]) == label]
        per_class[str(label)] = _summarize_audit_group(
            cls_labeled,
            len(cls_all),
            bootstrap_samples=bootstrap_samples,
            seed=seed,
            include_ci=False,
            include_error_samples=False,
        )

    return {
        "review_type": "held_out_cleaning_audit",
        "audit_csv": str(audit_path),
        "audit_csv_sha256": compute_file_sha256(audit_path),
        "cleaning_manifest": str(manifest_path),
        "cleaning_manifest_sha256": compute_file_sha256(manifest_path),
        **overall,
        "per_rf_channel": per_rf_channel,
        "per_class": per_class,
    }
