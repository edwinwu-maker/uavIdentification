"""按人工确认处置生成 DeepCluster 清洗清单与统计；独立审核只计算指标。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import h5py
import numpy as np

from src.data.deepcluster_constants import DECISIONS, MANUAL_LABEL_DECISIONS, MANUAL_LABELS as REVIEW_MANUAL_LABELS, SOURCE_IDENTITY_FIELDS
from src.data.drone_rfa_io import EXCLUDED_CLASS_CODES, RESEARCH_LABELS, parse_label
from src.utils.files import compute_file_sha256

MANUAL_LABELS = frozenset(REVIEW_MANUAL_LABELS)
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


def parse_review_boolean(value: str | bool | int, field: str) -> bool:
    """解析审核记录中的布尔字段。

    输入：CSV 字符串或布尔/整数值 value，以及用于报错的字段名 field。
    输出：bool；true/1 为真，false/0/空字符串为假，忽略大小写和首尾空白。
    其他值抛出 ValueError，不按 Python 的一般真值规则转换。
    """
    text = str(value).strip().lower()  # 将输入转为字符串，去除首尾空白并统一为小写。
    if text not in ("", "true", "false", "1", "0"):
        raise ValueError(f"Invalid {field}: {value}")
    return text in ("true", "1")


def parse_review_decision(row: Mapping[str, object]) -> str:
    """解析审核记录的 decision 字段，忽略大小写和首尾空白。

    输入：审核记录映射 row，可包含 decision 及其他字段。
    输出：keep/drop/quarantine；字段缺失或空白时返回空字符串，其他值抛出 ValueError。
    """
    action = str(row.get("decision", "")).strip().lower()
    if action and action not in DECISIONS:
        raise ValueError(f"Invalid decision: {action}")
    return action


def match_review_to_assignment(
    row: Mapping[str, object],
    assignments: Mapping[int, Mapping[str, object]],
) -> int:
    """核对审核记录与聚类分配的身份及人工标签，返回匹配的全局样本索引。

    输入：审核记录 row，以及以整数 sample_index 为键的聚类分配记录 assignments。
    输出：int 样本索引；未知索引、身份不匹配或非法人工标签均抛出 ValueError。
    身份匹配包括来源字段与 cluster_id；数值字段按整数比较，文件名按字符串比较。
    """
    index = int(row["sample_index"])
    if index not in assignments:
        raise ValueError(f"Unknown review sample_index: {index}")
    for field in IDENTITY_FIELDS:
        actual = row.get(field)
        expected = assignments[index][field]
        if actual is None or (str(actual) != str(expected) if field == "source_file" else int(actual) != int(expected)):
            raise ValueError(f"Review identity mismatch: sample_index={index}, field={field}")
    label = str(row.get("manual_label", "")).strip().lower()
    if label and label not in MANUAL_LABELS:
        raise ValueError(f"Invalid manual_label: {label}; convert manually to video/other/uncertain")
    return index


def resolve_deepcluster_decisions(
    assignment_rows: Iterable[Mapping[str, object]],
    cluster_review_rows: Iterable[Mapping[str, object]],
    sample_review_rows: Iterable[Mapping[str, object]],
) -> list[dict[str, object]]:
    """合并聚类分配与人工审核，生成每个样本的最终处置。

    输入：聚类分配记录 assignment_rows、整簇审核记录 cluster_review_rows、
    逐样本审核记录 sample_review_rows；均为可迭代的字段映射，支持 CSV 字符串值。
    输出：按 sample_index 排列的记录列表，保留分配字段并补充人工标签、审核状态、处置及原因。
    未确认的簇默认隔离；混合簇禁止整簇处置，已确认单样本标签映射的处置优先。
    """
    assignments = {}
    identities = set()
    cluster_counts = Counter()
    for original in assignment_rows:
        row = dict(original)
        index = int(row["sample_index"])
        if index < 0 or index in assignments:
            raise ValueError("Duplicate or negative sample_index")
        filename = row["source_file"]
        if not filename or filename != Path(filename).name or filename in (".", ".."):
            raise ValueError("source_file must be a basename")
        for field in IDENTITY_FIELDS[1:]:
            row[field] = int(row[field])
        if (row["original_label"] not in RESEARCH_LABELS or row["original_label"] == 0
                or row["rf_channel"] not in (0, 1) or row["source_row_idx"] < 0
                or row["source_sample_idx"] < 0 or row["cluster_id"] < 0):
            raise ValueError(f"Invalid assignment identity: sample_index={index}")
        identity = (filename, row["source_row_idx"])
        if identity in identities:
            raise ValueError(f"Duplicate source row: {identity}")
        identities.add(identity)
        row["sample_index"] = index
        assignments[index] = row
        cluster_counts[row["cluster_id"]] += 1
    if not assignments or set(assignments) != set(range(len(assignments))):
        raise ValueError("sample_index must cover 0..N-1")

    cluster_actions = {}
    for row in cluster_review_rows:
        cluster = int(row["cluster_id"])
        if cluster not in cluster_counts or cluster in cluster_actions:
            raise ValueError(f"Unknown or duplicate reviewed cluster: {cluster}")
        if int(row["cluster_size"]) != cluster_counts[cluster]:
            raise ValueError(f"Cluster size mismatch: {cluster}")
        action = parse_review_decision(row)
        confirmed = parse_review_boolean(row.get("confirmed", ""), "confirmed")
        mixed = parse_review_boolean(row.get("mixed", ""), "mixed")
        if mixed:
            cluster_actions[cluster] = ("quarantine", "mixed_cluster")
        elif confirmed and action:
            cluster_actions[cluster] = (action, "confirmed_cluster")
        else:
            cluster_actions[cluster] = ("quarantine", "unconfirmed_cluster")

    sample_reviews = {}
    for row in sample_review_rows:
        index = match_review_to_assignment(row, assignments)
        if index in sample_reviews:
            raise ValueError(f"Duplicate sample review: {index}")
        if "decision" in row:
            raise ValueError("Legacy sample_review decision field; remove it and manually convert to manual_label/confirmed")
        label = str(row.get("manual_label", "")).strip().lower()
        confirmed = parse_review_boolean(row.get("confirmed", ""), "confirmed")
        if confirmed and not label:
            raise ValueError(f"Confirmed sample requires manual_label: {index}")
        sample_reviews[index] = (row, MANUAL_LABEL_DECISIONS[label] if confirmed else "")

    rows = []
    for index in range(len(assignments)):
        row = assignments[index]
        action, reason = cluster_actions.get(row["cluster_id"], ("quarantine", "unreviewed_cluster"))
        review, override = sample_reviews.get(index, ({}, ""))
        if override:
            action, reason = override, "confirmed_sample_override"
        rows.append({**row, "manual_label": str(review.get("manual_label", "")).strip().lower(),
                     "sample_reviewed": index in sample_reviews, "decision": action, "decision_reason": reason})
    return rows


def compute_audit_rates(rows: Sequence[Mapping[str, object]]) -> dict[str, float | None]:
    """计算独立审计标签与最终处置之间的比例指标，不修改处置记录。

    输入：含 audit_label 和 decision 字段的记录序列 rows，可携带其他样本信息。
    输出：视频保留/误删/隔离率、非视频删除召回率、删除精确率及总体隔离率；无分母时为 None。
    负类仅包含 other；删除精确率仅计 video/other，
    总体隔离率统计全部已标注记录，包括 uncertain。
    """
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


def _validate_audit_rows(
    decision_rows: Iterable[Mapping[str, object]],
    audit_rows: Sequence[Mapping[str, object]],
    *,
    work_dir_name: str | None = None,
) -> tuple[list[dict[str, object]], list[tuple[str, int]]]:
    """核验单个运行目录的审计记录与处置记录身份，返回带标签样本及物理行键。"""
    assignments = {int(row["sample_index"]): row for row in decision_rows}
    reviewed: list[dict[str, object]] = []
    seen: set[int] = set()
    physical_rows: list[tuple[str, int]] = []
    for row in audit_rows:
        index = match_review_to_assignment(row, assignments)
        if index in seen or assignments[index].get("sample_reviewed", False):
            raise ValueError(f"Duplicate audit or development/audit overlap: {index}")
        seen.add(index)
        matched = assignments[index]
        physical_rows.append((str(matched["source_file"]), int(matched["source_row_idx"])))
        label = str(row.get("manual_label", "")).strip().lower()
        if label:
            entry = {**matched, "audit_label": label}
            if work_dir_name is not None:
                entry["work_dir"] = work_dir_name
            reviewed.append(entry)
    return reviewed, physical_rows


def _summarize_audit_rows(
    reviewed: Sequence[Mapping[str, object]],
    audit_count: int,
    *,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """汇总已核验的审计标签记录并计算按源文件 bootstrap 的 95% 置信区间。"""
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be non-negative")
    rates = compute_audit_rates(reviewed)
    groups = defaultdict(list)
    for row in reviewed:
        groups[row["source_file"]].append(row)
    intervals = {key: None for key in rates}
    if len(groups) >= 2 and bootstrap_samples:
        files = sorted(groups)
        rng = np.random.default_rng(seed)
        values = defaultdict(list)
        for _ in range(bootstrap_samples):
            sample = [row for index in rng.integers(len(files), size=len(files)) for row in groups[files[index]]]
            for key, value in compute_audit_rates(sample).items():
                if value is not None:
                    values[key].append(value)
        for key, samples in values.items():
            intervals[key] = np.quantile(samples, (0.025, 0.975)).tolist()
    return {
        "review_type": "held_out_sample_audit",
        "audit_count": audit_count,
        "labeled_count": len(reviewed),
        "source_file_count": len(groups),
        "label_counts": dict(Counter(row["audit_label"] for row in reviewed)),
        "label_decisions": {
            label: dict(Counter(row["decision"] for row in reviewed if row["audit_label"] == label))
            for label in sorted(MANUAL_LABELS)
        },
        **rates,
        "file_bootstrap_ci95": intervals,
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": seed,
        "false_dropped_video_indices": [
            row["sample_index"] for row in reviewed if row["audit_label"] == "video" and row["decision"] == "drop"
        ],
        "quarantined_video_indices": [
            row["sample_index"] for row in reviewed if row["audit_label"] == "video" and row["decision"] == "quarantine"
        ],
    }


def compute_deepcluster_audit_report(
    decision_rows: Iterable[Mapping[str, object]],
    audit_rows: Sequence[Mapping[str, object]],
    *,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """核验独立审计记录并计算报告，审计标签不改变已有处置。

    输入：含样本身份、decision 和可选 sample_reviewed 的处置记录 decision_rows，
    含同一身份及可选 manual_label 的审计序列 audit_rows、重采样次数 bootstrap_samples 和 seed。
    输出：含审核计数、比例指标、按源文件 bootstrap 的 95% 置信区间及误删/隔离视频索引的字典。
    空标签仅计入审计总数；重复审计或与开发审核重叠时抛错。
    有标签记录少于两个源文件或重采样次数为零时，置信区间为 None。
    """
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be non-negative")
    reviewed, _ = _validate_audit_rows(decision_rows, audit_rows)
    return _summarize_audit_rows(reviewed, len(audit_rows), bootstrap_samples=bootstrap_samples, seed=seed)


def compute_combined_deepcluster_audit_report(
    work_dir_runs: Sequence[Mapping[str, object]],
    *,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    """核验多个 DeepCluster 运行目录的独立审计记录，返回全局合并报告与分目录报告。

    输入：非空运行序列 work_dir_runs，每项须包含 name、decision_rows、audit_rows；
    以及重采样次数 bootstrap_samples 和随机种子 seed。
    输出：(combined_report, per_work_dir_reports)。单目录时 combined_report 与
    compute_deepcluster_audit_report 结构一致；多目录时合并全部已标注样本计算全局指标与
    按源文件 bootstrap 95% 置信区间，并附加带 work_dir 定位的误删/隔离视频样本列表。
    """
    if not work_dir_runs:
        raise ValueError("work_dir_runs must not be empty")
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be non-negative")

    per_work_dir_reports: dict[str, dict[str, object]] = {}
    all_reviewed: list[dict[str, object]] = []
    seen_physical_rows: set[tuple[str, int]] = set()
    total_audit_count = 0

    for run in work_dir_runs:
        name = str(run["name"])
        if not name or name in per_work_dir_reports:
            raise ValueError(f"Invalid or duplicate work_dir name: {name!r}")
        audit_rows = list(run["audit_rows"])
        reviewed, physical_rows = _validate_audit_rows(
            run["decision_rows"],
            audit_rows,
            work_dir_name=name,
        )
        # 跨运行目录不允许对同一源文件的同一物理行重复审计，避免全局指标重复计数。
        for key in physical_rows:
            if key in seen_physical_rows:
                raise ValueError(f"Duplicate audited source row across work_dirs: {key}")
            seen_physical_rows.add(key)
        per_work_dir_reports[name] = _summarize_audit_rows(
            reviewed,
            len(audit_rows),
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        all_reviewed.extend(reviewed)
        total_audit_count += len(audit_rows)

    if len(work_dir_runs) == 1:
        single_name = next(iter(per_work_dir_reports))
        return dict(per_work_dir_reports[single_name]), per_work_dir_reports

    combined_report = _summarize_audit_rows(
        all_reviewed,
        total_audit_count,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )
    combined_report["false_dropped_video_samples"] = [
        {
            "work_dir": str(row["work_dir"]),
            "sample_index": int(row["sample_index"]),
            "source_file": str(row["source_file"]),
            "source_sample_idx": int(row["source_sample_idx"]),
        }
        for row in all_reviewed
        if row["audit_label"] == "video" and row["decision"] == "drop"
    ]
    combined_report["quarantined_video_samples"] = [
        {
            "work_dir": str(row["work_dir"]),
            "sample_index": int(row["sample_index"]),
            "source_file": str(row["source_file"]),
            "source_sample_idx": int(row["source_sample_idx"]),
        }
        for row in all_reviewed
        if row["audit_label"] == "video" and row["decision"] == "quarantine"
    ]
    return combined_report, per_work_dir_reports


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
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if hashlib.sha256(encoded).hexdigest() != training_report["dataset_fingerprint"]:
        raise ValueError(f"Training dataset fingerprint is inconsistent: {run_name}")
    expected_files = {row["source_file"]: row["sha256"] for row in payload["files"]}
    if len(expected_files) != len(payload["files"]) or set(expected_files) != run_files:
        raise ValueError(f"Assignments do not match training source files: {run_name}")
    identity_fields = IDENTITY_FIELDS[:-1]
    expected_samples = [tuple(str(row[field]) for field in identity_fields) for row in payload["samples"]]
    actual_samples = [
        tuple(str(row[field]) for field in identity_fields)
        for row in sorted(decision_rows, key=lambda row: int(row["sample_index"]))
    ]
    if expected_samples != actual_samples:
        raise ValueError(f"Assignments do not match training sample identities: {run_name}")
    for filename, expected_hash in expected_files.items():
        actual_hash = sha256_cache.get(filename)
        if actual_hash is None:
            actual_hash = compute_file_sha256(source_root / filename)
            sha256_cache[filename] = actual_hash
        if actual_hash != expected_hash:
            raise ValueError(f"Source H5 content changed since training: {filename}")


def summarize_deepcluster_manifest(
    manifest: Sequence[Mapping[str, object]],
    source_paths: Sequence[Path],
    excluded_files: list[str],
) -> dict[str, object]:
    """汇总 DeepCluster 处置清单，不修改输入记录。

    输入：含 original_label、source_file、rf_channel、decision 等字段的清单序列 manifest，
    已纳入导出的源文件路径序列 source_paths，以及排除文件名列表 excluded_files。
    输出：包含总体处置数、源文件数、排除名单，以及按类别/源文件/RF 通道/距离分组的统计字典。
    空源文件保留在源文件统计中，keep_rate 为 None；距离编码缺失或不唯一时归入 unknown。
    """
    per_class = {}
    for label in sorted({int(row["original_label"]) for row in manifest}):
        rows = [row for row in manifest if int(row["original_label"]) == label]
        per_class[str(label)] = {
            "sample_counts": dict(Counter(row["decision"] for row in rows)),
            "source_file_counts": {action: len({row["source_file"] for row in rows if row["decision"] == action})
                                   for action in sorted(DECISIONS)},
            "source_file_count": len({row["source_file"] for row in rows}),
        }
    grouped = {"per_source_file": defaultdict(Counter), "per_rf_channel": defaultdict(Counter),
               "per_distance": defaultdict(Counter)}
    for path in source_paths:
        grouped["per_source_file"][path.name] = Counter()
    for row in manifest:
        # 只解析明确、唯一的距离编码；缺失或有歧义的文件归入 unknown。
        distances = [part for part in Path(row["source_file"]).stem.split("_") if part in ("D00", "D01", "D10")]
        distance = distances[0] if len(distances) == 1 else "unknown"
        for name, key in (("per_source_file", row["source_file"]), ("per_rf_channel", str(row["rf_channel"])),
                          ("per_distance", distance)):
            grouped[name][key][row["decision"]] += 1
    breakdowns = {
        name: {key: {"sample_count": sum(counts.values()),
                     "decision_counts": {action: counts[action] for action in sorted(DECISIONS)},
                     "keep_rate": counts["keep"] / sum(counts.values()) if counts else None}
               for key, counts in sorted(groups.items())}
        for name, groups in grouped.items()
    }
    return {"decision_counts": dict(Counter(row["decision"] for row in manifest)),
            "source_file_count": len(source_paths), "excluded_source_files": excluded_files,
            "per_class": per_class, **breakdowns}


def build_reviewed_deepcluster_manifest(
    *,
    data_dir: str | Path,
    work_dir_runs: Sequence[Mapping[str, object]],
    passthrough_labels: Iterable[int] | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """校验多运行目录审核结果与源 H5 元数据，生成轻量清洗清单与统计（不复制 STFT 数据）。

    输入：原始 STFT H5 目录 data_dir、非空运行序列 work_dir_runs（每项含 name、decision_rows
    与可选 training_report），以及可选直通保留的原始 UAV 类别标签 passthrough_labels。
    输出：(manifest, statistics)；manifest 不含 output_file/output_row_idx，按源文件路径及
    source_row_idx 确定性排序，T0000 与 passthrough_labels 自动作为 keep 直通写入。
    """
    if not work_dir_runs:
        raise ValueError("work_dir_runs must not be empty")

    source_root = Path(data_dir).expanduser().resolve()
    all_source_paths = [
        path for path in sorted(source_root.glob("*.h5"))
        if path.stem.split("_")[0] not in EXCLUDED_CLASS_CODES
    ]
    if not all_source_paths:
        raise ValueError(f"No source H5 found in {source_root}")

    sorted_passthrough_labels: list[int] = []
    if passthrough_labels is not None:
        normalized: set[int] = set()
        for raw_label in passthrough_labels:
            if isinstance(raw_label, bool):
                raise ValueError(f"Invalid passthrough label: {raw_label}")
            label = int(raw_label)
            if label == 0 or label not in RESEARCH_LABELS:
                raise ValueError(f"Invalid passthrough label: {label}")
            normalized.add(label)
        sorted_passthrough_labels = sorted(normalized)
    passthrough_label_set = set(sorted_passthrough_labels)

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
            source_row_idx = int(row["source_row_idx"])
            original_label = int(row["original_label"])
            rf_channel = int(row["rf_channel"])
            source_sample_idx = int(row["source_sample_idx"])

            row_key = (source_file, source_row_idx)
            if row_key in seen_source_rows:
                raise ValueError(f"Duplicate source row across work_dirs: {row_key}")
            seen_source_rows.add(row_key)

            sample_key = (source_file, rf_channel, source_sample_idx)
            if sample_key in seen_channel_samples:
                raise ValueError(f"Duplicate channel sample across work_dirs: {sample_key}")
            seen_channel_samples.add(sample_key)

            row["work_dir"] = run_name
            by_file[source_file].append(row)
            run_files.add(source_file)
            reviewed_labels.add(original_label)

        prepared_runs.append((run_name, run_files, decision_rows, run.get("training_report")))

    overlap_labels = sorted(passthrough_label_set & reviewed_labels)
    if overlap_labels:
        raise ValueError(f"Passthrough labels overlap with reviewed classes: {overlap_labels}")

    selected_files = set(by_file)
    all_source_names = {path.name for path in all_source_paths}
    unknown = selected_files - all_source_names
    if unknown:
        raise ValueError(f"Assignments reference missing source files: {sorted(unknown)}")

    # 共享源文件哈希缓存，避免双通道共用的大型 H5 文件重复计算 SHA-256。
    sha256_cache: dict[str, str] = {}
    for run_name, run_files, decision_rows, training_report in prepared_runs:
        if training_report is not None:
            _validate_run_training_report(
                source_root, run_name, run_files, decision_rows, training_report, sha256_cache
            )

    matched_passthrough_labels = {
        parse_label(path.name)
        for path in all_source_paths
        if parse_label(path.name) in passthrough_label_set
    }
    missing_passthrough = sorted(passthrough_label_set - matched_passthrough_labels)
    if missing_passthrough:
        raise ValueError(f"Requested passthrough labels have no source H5 files: {missing_passthrough}")

    source_paths = [
        path
        for path in all_source_paths
        if path.name in selected_files
        or parse_label(path.name) == 0
        or parse_label(path.name) in passthrough_label_set
    ]
    excluded_files = [path.name for path in all_source_paths if path not in source_paths]

    # 仅读取源 H5 元数据与形状做身份校验，不读取 stft[:] 像素数据。
    for path in source_paths:
        with h5py.File(path, "r") as source:
            count = source["stft"].shape[0]
            label = parse_label(path.name)
            for field in ("labels", "rf_channel", "source_sample_idx"):
                if source[field].shape != (count,):
                    raise ValueError(f"Invalid source dataset {field}: {path}")
            labels_arr = source["labels"][:]
            rf_channels = source["rf_channel"][:]
            sample_indices = source["source_sample_idx"][:]
            if set(int(value) for value in labels_arr) - {label}:
                raise ValueError(f"Source label mismatch: {path}")
            rows = by_file[path.name]
            if label == 0:
                if rows:
                    raise ValueError("T0000 must not appear in assignments")
                for index in range(count):
                    rows.append({
                        "work_dir": "",
                        "sample_index": "",
                        "source_file": path.name,
                        "source_row_idx": index,
                        "original_label": 0,
                        "rf_channel": int(rf_channels[index]),
                        "source_sample_idx": int(sample_indices[index]),
                        "cluster_id": "",
                        "manual_label": "",
                        "sample_reviewed": False,
                        "decision": "keep",
                        "decision_reason": "t0000_passthrough",
                    })
                continue
            if label in passthrough_label_set:
                if rows:
                    raise ValueError(f"Passthrough class {label} must not appear in assignments: {path.name}")
                for index in range(count):
                    rows.append({
                        "work_dir": "",
                        "sample_index": "",
                        "source_file": path.name,
                        "source_row_idx": index,
                        "original_label": label,
                        "rf_channel": int(rf_channels[index]),
                        "source_sample_idx": int(sample_indices[index]),
                        "cluster_id": "",
                        "manual_label": "",
                        "sample_reviewed": False,
                        "decision": "keep",
                        "decision_reason": "passthrough_class",
                    })
                continue
            indices = [int(row["source_row_idx"]) for row in rows]
            if len(indices) != count or set(indices) != set(range(count)):
                raise ValueError(f"Assignments must cover every UAV source row once: {path.name}")
            for row in rows:
                index = int(row["source_row_idx"])
                if int(row["original_label"]) != int(labels_arr[index]):
                    raise ValueError(f"Source identity mismatch: {path.name}, row={index}, field=original_label")
                if int(row["rf_channel"]) != int(rf_channels[index]):
                    raise ValueError(f"Source identity mismatch: {path.name}, row={index}, field=rf_channel")
                if int(row["source_sample_idx"]) != int(sample_indices[index]):
                    raise ValueError(f"Source identity mismatch: {path.name}, row={index}, field=source_sample_idx")

    raw_manifest = [
        row
        for path in source_paths
        for row in sorted(by_file[path.name], key=lambda item: int(item["source_row_idx"]))
    ]
    extra_fields = [
        field
        for field in dict.fromkeys(field for row in raw_manifest for field in row)
        if field not in MANIFEST_CORE_FIELDS
    ]
    fields = [*MANIFEST_CORE_FIELDS, *extra_fields]
    manifest = [{field: row.get(field, "") for field in fields} for row in raw_manifest]
    return manifest, {
        **summarize_deepcluster_manifest(manifest, source_paths, excluded_files),
        "passthrough_labels": sorted_passthrough_labels,
    }
