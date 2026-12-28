"""独立于 DeepCluster 训练的清洗盲审抽样与效果评估模块。"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from src.cleaning.manifest import (
    DECISIONS,
    MANUAL_LABELS,
    REQUIRED_MANIFEST_COLUMNS,
    SOURCE_IDENTITY_FIELDS,
    iter_validated_physical_csv,
    parse_manual_label,
    parse_review_boolean,
    physical_sample_key,
    validate_separate_dirs,
)
from src.cleaning.dataset import scan_clean_stft_h5
from src.cleaning.review import make_review_id, source_identity_to_key, stft_sample_to_identity
from src.data.drone_rfa_io import rf_channels_from_filename, signal_code_from_filename
from src.data.h5_schema import read_feature
from src.data.labels import DEFAULT_CLEANING_LABELS, UAV_LABELS
from src.utils.files import H5FileHandleCache, compute_file_sha256, write_csv, write_json
from src.utils.plot import StftReviewPlotter

DEFAULT_AUDIT_LABELS = DEFAULT_CLEANING_LABELS
DEFAULT_AUDIT_RF_CHANNELS = (0, 1)
AUDIT_CSV_FIELDS = (
    "display_id",
    "review_id",
    "image_path",
    *SOURCE_IDENTITY_FIELDS,
    "manual_label",
)
REQUIRED_AUDIT_COLUMNS = frozenset(("source_file", "rf_channel", "source_sample_idx", "manual_label"))
REQUIRED_EXCLUDE_COLUMNS = frozenset(("source_file", "rf_channel", "source_sample_idx"))


def _load_excluded_review_keys(exclude_review_csvs: Sequence[str | Path]) -> set[tuple[str, int, int]]:
    excluded: set[tuple[str, int, int]] = set()
    for raw_path in exclude_review_csvs:
        for *_, key in iter_validated_physical_csv(
            Path(raw_path).expanduser(),
            required_columns=REQUIRED_EXCLUDE_COLUMNS,
            label="Exclude review CSV",
            allow_empty=True,
        ):
            excluded.add(key)
    return excluded


def _render_audit_images(source_root: Path, dest_root: Path, rows: list[dict]) -> None:
    """按文件集中读取，按已确定的盲审顺序发布，避免文件时间透露样本配对关系。"""
    workers = min(8, os.cpu_count() or 1)
    pending = deque()
    with TemporaryDirectory(dir=dest_root) as staging:
        with (
            H5FileHandleCache(rdcc_nbytes=0, max_files=1) as cache,
            StftReviewPlotter() as plotter,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            # H5 只在主线程读取，限制同时持有的原始 STFT 数量。
            for row in sorted(rows, key=lambda r: (r["source_file"], r["source_row_idx"])):
                dataset = cache.get(source_root / row["source_file"])["stft"]
                raw = read_feature(dataset, (row["source_row_idx"], 0))
                target = Path(staging) / row["image_path"]
                pending.append(pool.submit(plotter.save, raw, target, title=row["display_id"]))
                if len(pending) >= 2 * workers:
                    pending.popleft().result()
            for future in pending:
                future.result()

        (dest_root / "audit_images").mkdir()
        for row in rows:
            source = Path(staging) / row["image_path"]
            shutil.copyfile(source, dest_root / row["image_path"])
            source.unlink()


def sample_cleaning_audit_set(
    *,
    data_dir: str | Path,
    output_dir: str | Path,
    labels: Sequence[int] = DEFAULT_AUDIT_LABELS,
    rf_channels: Sequence[int] = DEFAULT_AUDIT_RF_CHANNELS,
    per_stratum: int = 15,
    seed: int = 42,
    paired: bool = False,
    exclude_review_csvs: Sequence[str | Path] | None = None,
) -> dict[str, object]:
    """按类别与通道分层盲抽；配对模式按类别、距离和 S 高位抽取完整时间片。"""
    if per_stratum <= 0:
        raise ValueError("per_stratum must be positive")
    label_list = sorted({int(label) for label in labels})
    if not label_list or any(label not in UAV_LABELS for label in label_list):
        raise ValueError(f"labels must be non-empty UAV research labels (1..16), got {label_list}")
    channel_list = sorted({int(ch) for ch in rf_channels})
    if not channel_list or not set(channel_list).issubset({0, 1}):
        raise ValueError(f"rf_channels must be a non-empty subset of (0, 1), got {channel_list}")

    source_root = Path(data_dir).expanduser().resolve()
    dest_root = Path(output_dir).expanduser().resolve()
    validate_separate_dirs(source_root, dest_root)
    if (dest_root / "audit.csv").exists() or (dest_root / "audit_images").exists():
        raise FileExistsError(f"Refusing to overwrite existing audit benchmark in {dest_root}")

    exclude_paths = [Path(p).expanduser().resolve() for p in (exclude_review_csvs or ())]
    excluded_keys = _load_excluded_review_keys(exclude_paths)

    label_set, channel_set = set(label_list), set(channel_list)
    if paired and channel_list != [0, 1]:
        raise ValueError("Paired audit requires both channels")
    strata = defaultdict(list)
    excluded_hits = 0
    partners = {}
    for sample in scan_clean_stft_h5(source_root):
        if sample.label not in label_set or sample.rf_channel not in channel_set:
            continue
        path = Path(sample.path)
        key = physical_sample_key(path.name, sample.rf_channel, sample.source_sample_idx)
        if key in excluded_keys or (paired and (key[0], 1 - key[1], key[2]) in excluded_keys):
            excluded_hits += 1
            continue
        if paired:
            partners.setdefault((path.name, sample.source_sample_idx), []).append(sample)
        else:
            strata[f"T{sample.label:04b}_RF{sample.rf_channel}"].append([sample])
    for (name, idx), pair in partners.items():
        if sorted(s.rf_channel for s in pair) != [0, 1]:
            raise ValueError(f"Missing partner for {name} slice {idx}")
        code = signal_code_from_filename(name)
        strata[f"T{pair[0].label:04b}_{_distance(name)}_S{code[1]}"].append(pair)
    if not strata:
        raise ValueError("No candidate samples available after label/channel/exclude filtering")

    rng = np.random.default_rng(seed)
    selected_samples = []
    per_stratum_counts = {}
    for group, candidates in sorted(strata.items(), key=lambda item: (item[1][0][0].label, item[0])):
        chosen = [candidates[pos] for pos in sorted(rng.permutation(len(candidates))[:per_stratum].tolist())]
        selected_samples.extend(sample for unit in chosen for sample in unit)
        first = candidates[0][0]
        per_stratum_counts[group] = {
            "label": first.label,
            "rf_channel": None if paired else first.rf_channel,
            "candidate_count": len(candidates),
            "sampled_count": len(chosen),
        }
    if paired:
        rng.shuffle(selected_samples)

    # 按分层结果确定性写出盲审图片；仅显示 A000001 短编号，避免先入为主。
    dest_root.mkdir(parents=True, exist_ok=True)
    audit_rows: list[dict[str, object]] = []
    for number, sample in enumerate(selected_samples, start=1):
        identity = stft_sample_to_identity(sample)
        review_id = make_review_id("A", source_identity_to_key(identity))
        display_id = f"A{number:06d}"
        audit_rows.append({
            "display_id": display_id,
            "review_id": review_id,
            "image_path": f"audit_images/{display_id}_{review_id}.png",
            **identity,
            "manual_label": "",
        })
    _render_audit_images(source_root, dest_root, audit_rows)
    if paired:
        for row in audit_rows:
            row["paired"] = True
    fields = (*AUDIT_CSV_FIELDS, "paired") if paired else AUDIT_CSV_FIELDS
    write_csv(dest_root / "audit.csv", audit_rows, fields)
    report: dict[str, object] = {
        "review_type": "held_out_cleaning_audit_sampling",
        "paired": paired,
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


def _audit_counts(rows):
    """按文件汇总可相加的计数。无法判断的样本只计入总量和总体隔离率。"""
    labels = Counter(row["audit_label"] for row in rows)
    decisions = Counter((row["audit_label"], row["decision"]) for row in rows)
    return (
        len(rows), labels["video"], labels["other"],
        decisions["video", "keep"], decisions["video", "drop"], decisions["video", "quarantine"],
        decisions["other", "drop"], sum(row["decision"] == "quarantine" for row in rows),
    )


def _audit_rates(counts):
    total, videos, negatives, kept, dropped, isolated, rejected, quarantined = counts
    definite_drops = dropped + rejected
    return {
        "video_retention": kept / videos if videos else None,
        "video_false_drop_rate": dropped / videos if videos else None,
        "video_quarantine_rate": isolated / videos if videos else None,
        "nonvideo_drop_recall": rejected / negatives if negatives else None,
        "drop_precision": rejected / definite_drops if definite_drops else None,
        "quarantine_rate": quarantined / total if total else None,
    }


def compute_audit_rates(rows: Sequence[Mapping[str, object]]) -> dict[str, float | None]:
    """计算独立盲审标签与清洗处置之间的比例指标。"""
    return _audit_rates(_audit_counts(rows))


def _summarize_audit_group(
    rows: Sequence[Mapping[str, object]],
    *,
    bootstrap_samples: int,
    seed: int,
    detailed: bool = True,
) -> dict[str, object]:
    reviewed = [row for row in rows if row["audit_label"]]
    rates = compute_audit_rates(reviewed)
    groups: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for row in reviewed:
        groups[str(row["source_file"])].append(row)

    summary: dict[str, object] = {
        "audit_count": len(rows),
        "labeled_count": len(reviewed),
        "source_file_count": len(groups),
        "label_counts": dict(Counter(row["audit_label"] for row in reviewed)),
        "label_decisions": {
            label: dict(Counter(row["decision"] for row in reviewed if row["audit_label"] == label))
            for label in sorted(MANUAL_LABELS)
        },
        **rates,
    }
    if detailed:
        intervals: dict[str, list[float] | None] = {key: None for key in rates}
        if len(groups) >= 2 and bootstrap_samples:
            # 保持文件排序和逐轮随机抽样顺序，按抽中次数加总，避免重复展开样本。
            counts = np.asarray([_audit_counts(groups[name]) for name in sorted(groups)], dtype=np.int64)
            rng = np.random.default_rng(seed)
            values: dict[str, list[float]] = defaultdict(list)
            for _ in range(bootstrap_samples):
                indices = rng.integers(len(counts), size=len(counts))
                for key, value in _audit_rates(counts[indices].sum(axis=0).tolist()).items():
                    if value is not None:
                        values[key].append(value)
            for key, samples in values.items():
                intervals[key] = np.quantile(samples, (0.025, 0.975)).tolist()
        summary["file_bootstrap_ci95"] = intervals
        summary["bootstrap_samples"] = bootstrap_samples
        summary["bootstrap_seed"] = seed

        fields = ("display_id", "source_file", "original_label", "rf_channel", "source_sample_idx", "work_dir", "decision_reason")
        for decision, key in (("drop", "false_dropped_video_samples"), ("quarantine", "quarantined_video_samples")):
            summary[key] = [
                {field: row[field] for field in fields}
                for row in reviewed if row["audit_label"] == "video" and row["decision"] == decision
            ]
    return summary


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

    audit_rows: dict[tuple[str, int, int], dict[str, object]] = {}
    paired = None
    for row_num, row, source_file, expected_label, rf_channel, sample_idx, key in iter_validated_physical_csv(
        audit_path, required_columns=REQUIRED_AUDIT_COLUMNS, label="Audit CSV", validate_drone_filename=True, rf_mode="independent"
    ):
        is_pair = parse_review_boolean(row.get("paired", ""), "paired")
        if paired is not None and is_pair != paired:
            raise ValueError("Mixed audit modes")
        paired = is_pair
        if not paired and rf_channel not in rf_channels_from_filename(source_file):
            raise ValueError(f"Unexpected RF channel in {source_file}")
        manual_label = parse_manual_label(row.get("manual_label", ""), context=f"{audit_path.name} row {row_num}")
        if key in audit_rows:
            raise ValueError(f"Duplicate audit sample identity {key} in {audit_path.name} row {row_num}")
        assert expected_label is not None
        audit_rows[key] = {
            "display_id": str(row.get("display_id", "")).strip(),
            "source_file": source_file,
            "original_label": expected_label,
            "rf_channel": rf_channel,
            "source_sample_idx": sample_idx,
            "audit_label": manual_label,
        }

    manifest_lookup: dict[tuple[str, int, int], dict[str, object]] = {}
    for row_num, row, _source_file, _label, _ch, _idx, key in iter_validated_physical_csv(
        manifest_path, required_columns=REQUIRED_MANIFEST_COLUMNS, label="Cleaning manifest"
    ):
        decision = str(row.get("decision", "")).strip().lower()
        if decision not in DECISIONS and not (paired and decision == "not_selected"):
            raise ValueError(f"Invalid decision={decision!r} in {manifest_path.name} row {row_num}")
        if key in manifest_lookup:
            raise ValueError(f"Duplicate sample identity {key} in {manifest_path.name} row {row_num}")
        manifest_lookup[key] = {
            "decision": decision,
            "decision_reason": str(row.get("decision_reason", "")).strip(),
            "work_dir": str(row.get("work_dir", "")).strip(),
            "sample_reviewed": parse_review_boolean(row.get("sample_reviewed", ""), "sample_reviewed"),
        }

    missing_keys = [key for key in audit_rows if key not in manifest_lookup]
    if missing_keys:
        raise ValueError(f"Audit samples missing from cleaning manifest ({len(missing_keys)}): {missing_keys[:5]}")

    # 严格拦截开发审核集与盲审集重叠，确保评估指标无泄漏。
    overlap_keys = [key for key in audit_rows if manifest_lookup[key]["sample_reviewed"]]
    if overlap_keys:
        raise ValueError(f"Development/audit overlap detected ({len(overlap_keys)} samples): {overlap_keys[:5]}")

    matched_all = [{**row, **manifest_lookup[key]} for key, row in audit_rows.items()]

    def grouped(field: str, *, detailed: bool) -> dict[str, dict[str, object]]:
        groups = defaultdict(list)
        for row in matched_all:
            groups[int(row[field])].append(row)
        return {
            str(key): _summarize_audit_group(groups[key], bootstrap_samples=bootstrap_samples, seed=seed, detailed=detailed)
            for key in sorted(groups)
        }

    return {
        **({"paired": _paired_report(matched_all)} if paired else {}),
        "review_type": "held_out_cleaning_audit",
        "audit_csv": str(audit_path),
        "audit_csv_sha256": compute_file_sha256(audit_path),
        "cleaning_manifest": str(manifest_path),
        "cleaning_manifest_sha256": compute_file_sha256(manifest_path),
        **_summarize_audit_group(matched_all, bootstrap_samples=bootstrap_samples, seed=seed),
        "per_rf_channel": grouped("rf_channel", detailed=True),
        "per_class": grouped("original_label", detailed=False),
    }


def _distance(filename):
    return next((t for t in Path(filename).stem.split("_") if t in ("D00", "D01", "D10")), "unknown")


def _paired_report(rows):
    """同一批盲审时间片上模拟两种 S 规则，并按最终清单统计找回和漏选。"""
    pairs = defaultdict(dict)
    for row in rows:
        pairs[row["source_file"], row["source_sample_idx"]][row["rf_channel"]] = row

    groups = defaultdict(Counter)
    unique_channels = defaultdict(set)
    single_counts = Counter()
    for (name, idx), pair in pairs.items():
        if set(pair) != {0, 1}:
            raise ValueError(f"Incomplete audit pair: {name} {idx}")
        kept = [ch for ch in pair if pair[ch]["decision"] == "keep"]
        if len(kept) > 1:
            raise ValueError(f"Multiple selected channels: {name} {idx}")
        normal, = rf_channels_from_filename(name)
        labels = [pair[ch]["audit_label"] for ch in (normal, 1 - normal)]
        counts = Counter(total=1)
        if any(label not in ("video", "other") for label in labels):
            counts["uncertain_or_blank"] += 1
        else:
            valid = [label == "video" for label in labels]
            if all(valid):
                counts["both"] += 1
            elif any(valid):
                counts["normal_only" if valid[0] else "reverse_only"] += 1
            else:
                counts["neither"] += 1
            if sum(valid) == 1:
                single_counts[name] += 1
                unique_channels[name].add(normal if valid[0] else 1 - normal)
            if kept:
                counts["selected"] += 1
                if pair[kept[0]]["audit_label"] == "video":
                    counts["correct"] += 1
                    counts["recovered"] += int(not valid[0])
            elif any(valid):
                counts["quarantined" if any(r["decision"] == "quarantine" for r in pair.values()) else "dropped"] += 1
        for key in ("overall", f"T{pair[0]['original_label']:04b}", _distance(name), signal_code_from_filename(name)[:2]):
            groups[key].update(counts)

    report = {}
    for group, c in groups.items():
        videos = c["both"] + c["normal_only"] + c["reverse_only"]
        report[group] = {
            **c, "video_pairs": videos,
            "normal_miss_rate": c["reverse_only"] / videos if videos else None,
            "reverse_miss_rate": c["normal_only"] / videos if videos else None,
            "retention": c["correct"] / videos if videos else None,
            "precision": c["correct"] / c["selected"] if c["selected"] else None,
        }
    switched = sorted(k for k, v in unique_channels.items() if len(v) == 2)
    report["files_with_both_single_channel_outcomes"] = switched
    comparable = sum(n >= 2 for n in single_counts.values())
    report["files_with_multiple_single_channel_slices"] = comparable
    report["observed_switch_fraction"] = len(switched) / comparable if comparable else None
    return report
