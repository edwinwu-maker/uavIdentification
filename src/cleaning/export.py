"""按人工确认处置生成 DeepCluster 清洗清单与统计。"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import h5py

from src.cleaning.manifest import (
    DECISIONS,
    MANUAL_LABEL_DECISIONS,
    SOURCE_IDENTITY_FIELDS,
    parse_review_boolean,
)
from src.cleaning.pairs import select_pairs
from src.cleaning.review import hash_json_payload, iter_file_sha256, source_identity_to_key, validate_sample_review_row
from src.data.h5_index import research_h5_files
from src.data.h5_schema import read_h5_metadata
from src.data.labels import RESEARCH_LABELS, parse_label

IDENTITY_FIELDS = (*SOURCE_IDENTITY_FIELDS, "cluster_id")
MANIFEST_CORE_FIELDS = (
    "work_dir",
    "sample_index",
    "source_file",
    "source_row_idx",
    "original_label",
    "rf_channel",
    "source_sample_idx",
    "cluster_id",
    "manual_label",
    "sample_reviewed",
    "decision",
    "decision_reason",
)


def resolve_deepcluster_decisions(
    assignment_rows: Iterable[Mapping[str, object]],
    cluster_review_rows: Iterable[Mapping[str, object]],
    sample_review_rows: Iterable[Mapping[str, object]],
) -> list[dict[str, object]]:
    """合并聚类分配与人工审核，严格校验并生成逐样本最终处置（已确认单样本优先于整簇）。"""
    assignments: dict[int, dict[str, object]] = {}
    identities: set[tuple[str, int]] = set()
    cluster_counts: Counter[int] = Counter()
    for original in assignment_rows:
        row = dict(original)
        index = int(row["sample_index"])
        if index < 0 or index in assignments:
            raise ValueError("Duplicate or negative sample_index")
        filename = str(row["source_file"])
        if not filename or filename != Path(filename).name or filename in (".", ".."):
            raise ValueError("source_file must be a basename")
        for field in IDENTITY_FIELDS[1:]:
            row[field] = int(row[field])
        if (
            row["original_label"] not in RESEARCH_LABELS
            or row["original_label"] == 0
            or row["rf_channel"] not in (0, 1)
            or row["source_row_idx"] < 0
            or row["source_sample_idx"] < 0
            or row["cluster_id"] < 0
        ):
            raise ValueError(f"Invalid assignment identity: sample_index={index}")
        identity = (filename, int(row["source_row_idx"]))
        if identity in identities:
            raise ValueError(f"Duplicate source row: {identity}")
        identities.add(identity)
        row["sample_index"] = index
        assignments[index] = row
        cluster_counts[int(row["cluster_id"])] += 1
    if not assignments or set(assignments) != set(range(len(assignments))):
        raise ValueError("sample_index must cover 0..N-1")

    cluster_actions: dict[int, tuple[str, str]] = {}
    for row in cluster_review_rows:
        cluster = int(row["cluster_id"])
        if cluster not in cluster_counts or cluster in cluster_actions:
            raise ValueError(f"Unknown or duplicate reviewed cluster: {cluster}")
        if int(row["cluster_size"]) != cluster_counts[cluster]:
            raise ValueError(f"Cluster size mismatch: {cluster}")
        action = str(row.get("decision", "")).strip().lower()
        if action and action not in DECISIONS:
            raise ValueError(f"Invalid decision: {action}")
        confirmed = parse_review_boolean(row.get("confirmed", ""), "confirmed")
        mixed = parse_review_boolean(row.get("mixed", ""), "mixed")
        if mixed:
            if action in ("keep", "drop"):
                raise ValueError(
                    f"Mixed cluster {cluster} cannot have decision={action!r}; set decision=quarantine or mixed=false"
                )
            cluster_actions[cluster] = ("quarantine", "mixed_cluster")
        elif confirmed:
            if not action:
                raise ValueError(f"Confirmed cluster {cluster} requires non-empty decision")
            cluster_actions[cluster] = (action, "confirmed_cluster")
        else:
            if action in ("keep", "drop"):
                raise ValueError(
                    f"Unconfirmed cluster {cluster} cannot have decision={action!r}; set confirmed=true or decision=quarantine"
                )
            cluster_actions[cluster] = ("quarantine", "unconfirmed_cluster")
    missing_clusters = sorted(set(cluster_counts) - set(cluster_actions))
    if missing_clusters:
        raise ValueError(f"Missing clusters in cluster_review: {missing_clusters}")

    sample_reviews: dict[int, tuple[str, str]] = {}
    for row in sample_review_rows:
        index = int(row["sample_index"])
        if index not in assignments:
            raise ValueError(f"Unknown review sample_index: {index}")
        for field in IDENTITY_FIELDS:
            actual, expected = row.get(field), assignments[index][field]
            if actual is None or (str(actual) != str(expected) if field == "source_file" else int(actual) != int(expected)):
                raise ValueError(f"Review identity mismatch: sample_index={index}, field={field}")
        if index in sample_reviews:
            raise ValueError(f"Duplicate sample review: {index}")
        label, confirmed = validate_sample_review_row(row, context=str(index))
        sample_reviews[index] = (label, MANUAL_LABEL_DECISIONS[label] if confirmed else "")

    rows = []
    for index in range(len(assignments)):
        row = assignments[index]
        action, reason = cluster_actions[int(row["cluster_id"])]
        manual_label, override = sample_reviews.get(index, ("", ""))
        if override:
            action, reason = override, "confirmed_sample_override"
        rows.append({
            **row,
            "manual_label": manual_label,
            "sample_reviewed": index in sample_reviews,
            "decision": action,
            "decision_reason": reason,
        })
    return rows


def _validate_run_training_report(
    source_root: Path,
    run_name: str,
    run_files: set[str],
    decision_rows: Sequence[Mapping[str, object]],
    training_report: Mapping[str, object],
    sha256_cache: dict[str, str],
) -> None:
    """核验单个运行目录的训练指纹、源文件集合、样本身份序列与源 H5 SHA-256。"""
    payload = training_report["fingerprint_payload"]
    if hash_json_payload(payload) != training_report["dataset_fingerprint"]:
        raise ValueError(f"Training dataset fingerprint is inconsistent: {run_name}")
    expected_files = {row["source_file"]: row["sha256"] for row in payload["files"]}
    if len(expected_files) != len(payload["files"]) or set(expected_files) != run_files:
        raise ValueError(f"Assignments do not match training source files: {run_name}")
    expected_samples = [source_identity_to_key(row) for row in payload["samples"]]
    actual_samples = [
        source_identity_to_key(row)
        for row in sorted(decision_rows, key=lambda item: int(item["sample_index"]))
    ]
    if expected_samples != actual_samples:
        raise ValueError(f"Assignments do not match training sample identities: {run_name}")
    missing = [source_root / name for name in expected_files if name not in sha256_cache]
    digests = iter_file_sha256(missing)
    for filename, expected_hash in expected_files.items():
        if filename not in sha256_cache:
            sha256_cache[filename] = next(digests)
        if sha256_cache[filename] != expected_hash:
            raise ValueError(f"Source H5 content changed since training: {filename}")


def summarize_deepcluster_manifest(
    manifest: Sequence[Mapping[str, object]],
    source_paths: Sequence[Path],
    excluded_files: list[str],
) -> dict[str, object]:
    """按总体、类别、源文件、RF 通道和距离编码汇总清洗处置统计。"""
    totals = Counter()
    class_counts = defaultdict(Counter)
    class_files = defaultdict(lambda: defaultdict(set))
    by_file = defaultdict(Counter, {path.name: Counter() for path in source_paths})
    by_channel, by_distance = defaultdict(Counter), defaultdict(Counter)
    for row in manifest:
        label, filename, action = int(row["original_label"]), row["source_file"], row["decision"]
        totals[action] += 1
        class_counts[label][action] += 1
        class_files[label][action].add(filename)
        by_file[str(filename)][action] += 1
        by_channel[str(row["rf_channel"])][action] += 1

    # 直接按文件汇总距离，缺失或有歧义的编码归入 unknown。
    for filename, counts in by_file.items():
        if counts:
            codes = [part for part in Path(filename).stem.split("_") if part in ("D00", "D01", "D10")]
            by_distance[codes[0] if len(codes) == 1 else "unknown"].update(counts)

    actions = sorted(DECISIONS.union(totals))
    per_class = {}
    for label, counts in sorted(class_counts.items()):
        files = class_files[label]
        per_class[str(label)] = {
            "sample_counts": dict(counts),
            "source_file_counts": {action: len(files.get(action, ())) for action in actions},
            "source_file_count": len(set().union(*files.values())),
        }

    def breakdown(groups):
        result = {}
        for key, counts in sorted(groups.items()):
            count = sum(counts.values())
            result[key] = {
                "sample_count": count,
                "decision_counts": {action: counts[action] for action in actions},
                "keep_rate": counts["keep"] / count if count else None,
            }
        return result

    return {
        "decision_counts": dict(totals),
        "source_file_count": len(source_paths),
        "excluded_source_files": excluded_files,
        "per_class": per_class,
        "per_source_file": breakdown(by_file),
        "per_rf_channel": breakdown(by_channel),
        "per_distance": breakdown(by_distance),
    }


def _prepare_reviewed_rows(
    source_root: Path,
    all_source_paths: Sequence[Path],
    work_dir_runs: Sequence[Mapping[str, object]],
    passthrough_labels: set[int],
) -> defaultdict[str, list[dict[str, object]]]:
    """跨目录校验样本唯一性与各路训练指纹，按源文件汇总独立的候选处置副本。"""
    by_file: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    seen_run_names: set[str] = set()
    seen_source_rows: set[tuple[str, int]] = set()
    seen_channel_samples: set[tuple[str, int, int]] = set()
    reviewed_labels: set[int] = set()
    prepared_runs: list[tuple[str, set[str], list[Mapping[str, object]], Mapping[str, object] | None]] = []

    for run in work_dir_runs:
        run_name = str(run["name"])
        if not run_name or run_name in seen_run_names:
            raise ValueError(f"Invalid or duplicate work_dir name: {run_name!r}")
        seen_run_names.add(run_name)

        decision_rows = list(run["decision_rows"])
        if not decision_rows:
            raise ValueError(f"Empty decision_rows in work_dir run: {run_name}")
        run_files: set[str] = set()
        for original in decision_rows:
            row = dict(original)
            if row["decision"] not in DECISIONS:
                raise ValueError(f"Invalid decision: {row['decision']}")
            source_file = str(row["source_file"])
            row_key = (source_file, int(row["source_row_idx"]))
            if row_key in seen_source_rows:
                raise ValueError(f"Duplicate source row across work_dirs: {row_key}")
            seen_source_rows.add(row_key)
            sample_key = (source_file, int(row["rf_channel"]), int(row["source_sample_idx"]))
            if sample_key in seen_channel_samples:
                raise ValueError(f"Duplicate channel sample across work_dirs: {sample_key}")
            seen_channel_samples.add(sample_key)
            row["work_dir"] = run_name
            by_file[source_file].append(row)
            run_files.add(source_file)
            reviewed_labels.add(int(row["original_label"]))
        prepared_runs.append((run_name, run_files, decision_rows, run.get("training_report")))

    overlap_labels = sorted(passthrough_labels & reviewed_labels)
    if overlap_labels:
        raise ValueError(f"Passthrough labels overlap with reviewed classes: {overlap_labels}")

    unknown = set(by_file) - {path.name for path in all_source_paths}
    if unknown:
        raise ValueError(f"Assignments reference missing source files: {sorted(unknown)}")

    # 共享源文件哈希缓存，避免双通道共用的大型 H5 文件重复计算 SHA-256。
    sha256_cache: dict[str, str] = {}
    for run_name, run_files, decision_rows, training_report in prepared_runs:
        if training_report is not None:
            _validate_run_training_report(source_root, run_name, run_files, decision_rows, training_report, sha256_cache)
    return by_file


def _validate_source_rows(
    source_paths: Sequence[Path],
    by_file: defaultdict[str, list[dict[str, object]]],
    passthrough_labels: set[int],
    excluded_files: Sequence[str],
) -> int | None:
    """仅用 H5 元数据核对样本并补齐直通行，返回 independent 模式的统一切片长度。"""
    independent = None
    sample_length = None
    for path in source_paths:
        with h5py.File(path, "r") as source:
            meta = read_h5_metadata(source, "stft", require_indices=True)
            if independent is None:
                independent = meta.rf_mode == "independent"
            if independent != (meta.rf_mode == "independent"):
                raise ValueError("Cannot mix independent and legacy files")
            if independent:
                if passthrough_labels or excluded_files or "cleaning_manifest_sha256" in source.attrs:
                    raise ValueError("Independent export requires full candidate coverage without UAV passthrough")
                length = int(source.attrs["sample_length"])
                if sample_length is not None and length != sample_length:
                    raise ValueError("Inconsistent candidate sample_length")
                sample_length = length
            count = len(meta.labels)
            label = parse_label(path.name)
            labels_arr, rf_channels, sample_indices = meta.labels, meta.rf_channels, meta.source_indices
            rows = by_file[path.name]
            if label == 0 or label in passthrough_labels:
                if rows:
                    msg = "T0000 must not appear in assignments" if label == 0 else f"Passthrough class {label} must not appear in assignments: {path.name}"
                    raise ValueError(msg)
                reason = "t0000_passthrough" if label == 0 else "passthrough_class"
                for idx in range(count):
                    rows.append({
                        "work_dir": "",
                        "sample_index": "",
                        "source_file": path.name,
                        "source_row_idx": idx,
                        "original_label": label,
                        "rf_channel": int(rf_channels[idx]),
                        "source_sample_idx": int(sample_indices[idx]),
                        "cluster_id": "",
                        "manual_label": "",
                        "sample_reviewed": False,
                        "decision": "keep",
                        "decision_reason": reason,
                    })
                continue
            # 校验时直接排成清单所需的源行顺序，不再另建行号集合。
            rows.sort(key=lambda row: int(row["source_row_idx"]))
            if len(rows) != count or any(int(row["source_row_idx"]) != i for i, row in enumerate(rows)):
                raise ValueError(f"Assignments must cover every UAV source row once: {path.name}")
            for idx, row in enumerate(rows):
                for field, arr in (("original_label", labels_arr), ("rf_channel", rf_channels), ("source_sample_idx", sample_indices)):
                    if int(row[field]) != int(arr[idx]):
                        raise ValueError(f"Source identity mismatch: {path.name}, row={idx}, field={field}")
    return sample_length


def _assemble_manifest(
    source_paths: Sequence[Path],
    by_file: Mapping[str, list[dict[str, object]]],
    sample_length: int | None,
    pair_review: str | Path | None,
) -> tuple[list[dict[str, object]], dict | None]:
    """按源文件和行号排列，应用双路择优，再按核心列和首次出现的扩展列写入。"""
    raw_manifest = [row for path in source_paths for row in by_file[path.name]]
    conflicts = None
    if sample_length is not None:
        for row in raw_manifest:
            row["sample_length"] = sample_length
        conflicts = select_pairs(raw_manifest, pair_review)
    elif pair_review is not None:
        raise ValueError("--pair-review requires independent candidates")
    extra_fields = [f for f in dict.fromkeys(k for row in raw_manifest for k in row) if f not in MANIFEST_CORE_FIELDS]
    fields = [*MANIFEST_CORE_FIELDS, *extra_fields]
    return [{field: row.get(field, "") for field in fields} for row in raw_manifest], conflicts


def build_reviewed_deepcluster_manifest(
    *,
    data_dir: str | Path,
    work_dir_runs: Sequence[Mapping[str, object]],
    pair_review: str | Path | None = None,
    passthrough_labels: Iterable[int] | None = None,
    pair_conflicts: dict | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """校验并生成清洗清单与统计。传入空字典可接收已校验的双路冲突，用于生成复核表。"""
    if not work_dir_runs:
        raise ValueError("work_dir_runs must not be empty")

    source_root = Path(data_dir).expanduser().resolve()
    all_source_paths = research_h5_files(source_root)
    if not all_source_paths:
        raise ValueError(f"No source H5 found in {source_root}")

    passthrough: set[int] = set()
    if passthrough_labels is not None:
        for raw_label in passthrough_labels:
            if isinstance(raw_label, bool) or int(raw_label) == 0 or int(raw_label) not in RESEARCH_LABELS:
                raise ValueError(f"Invalid passthrough label: {raw_label}")
            passthrough.add(int(raw_label))

    by_file = _prepare_reviewed_rows(source_root, all_source_paths, work_dir_runs, passthrough)
    labels = {p.name: parse_label(p.name) for p in all_source_paths}
    missing_passthrough = sorted(passthrough.difference(labels.values()))
    if missing_passthrough:
        raise ValueError(f"Requested passthrough labels have no source H5 files: {missing_passthrough}")

    source_paths = []
    excluded_files = []
    for path in all_source_paths:
        if path.name in by_file or labels[path.name] == 0 or labels[path.name] in passthrough:
            source_paths.append(path)
        else:
            excluded_files.append(path.name)

    sample_length = _validate_source_rows(source_paths, by_file, passthrough, excluded_files)
    manifest, conflicts = _assemble_manifest(source_paths, by_file, sample_length, pair_review)
    if pair_conflicts is not None:
        pair_conflicts.clear()
        pair_conflicts.update(conflicts or {})
    return manifest, {
        **summarize_deepcluster_manifest(manifest, source_paths, excluded_files),
        "passthrough_labels": sorted(passthrough),
    }
