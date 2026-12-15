"""独立于 DeepCluster 训练的清洗盲审抽样与效果评估模块。"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from src.cleaning.manifest import (
    DECISIONS,
    MANUAL_LABELS,
    REQUIRED_MANIFEST_COLUMNS,
    iter_validated_physical_csv,
    parse_manual_label,
    parse_review_boolean,
    physical_sample_key,
    validate_separate_dirs,
)
from src.cleaning.dataset import scan_clean_stft_h5
from src.cleaning.review import make_review_id
from src.data.drone_rfa_io import rf_channels_from_filename, signal_code_from_filename
from src.data.labels import DEFAULT_CLEANING_LABELS, UAV_LABELS
from src.utils.files import H5FileHandleCache, compute_file_sha256, write_csv, write_json
from src.utils.plot import StftReviewPlotter

DEFAULT_AUDIT_LABELS = DEFAULT_CLEANING_LABELS
DEFAULT_AUDIT_RF_CHANNELS = (0, 1)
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
    (dest_root / "audit_images").mkdir(parents=True, exist_ok=True)
    audit_rows: list[dict[str, object]] = []
    with H5FileHandleCache() as h5_cache, StftReviewPlotter() as plotter:
        for number, sample in enumerate(selected_samples, start=1):
            source_file = Path(sample.path).name
            review_id = make_review_id(
                "A", (source_file, str(sample.row_idx), str(sample.label), str(sample.rf_channel), str(sample.source_sample_idx))
            )
            display_id = f"A{number:06d}"
            rel_image_path = (Path("audit_images") / f"{display_id}_{review_id}.png").as_posix()
            plotter.save(h5_cache.get(sample.path)["stft"][sample.row_idx, 0], dest_root / rel_image_path, title=display_id)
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
                sample = [row for idx in rng.integers(len(files), size=len(files)) for row in groups[files[idx]]]
                for key, value in compute_audit_rates(sample).items():
                    if value is not None:
                        values[key].append(value)
            for key, samples in values.items():
                intervals[key] = np.quantile(samples, (0.025, 0.975)).tolist()
        summary["file_bootstrap_ci95"] = intervals
        summary["bootstrap_samples"] = bootstrap_samples
        summary["bootstrap_seed"] = seed

    if include_error_samples:
        pack = lambda r: {
            "display_id": str(r.get("display_id", "")),
            "source_file": str(r["source_file"]),
            "original_label": int(r["original_label"]),
            "rf_channel": int(r["rf_channel"]),
            "source_sample_idx": int(r["source_sample_idx"]),
            "work_dir": str(r.get("work_dir", "")),
            "decision_reason": str(r.get("decision_reason", "")),
        }
        summary["false_dropped_video_samples"] = [pack(r) for r in reviewed if r["audit_label"] == "video" and r["decision"] == "drop"]
        summary["quarantined_video_samples"] = [pack(r) for r in reviewed if r["audit_label"] == "video" and r["decision"] == "quarantine"]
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

    audit_rows: list[dict[str, object]] = []
    seen_audit: set[tuple[str, int, int]] = set()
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
        if key in seen_audit:
            raise ValueError(f"Duplicate audit sample identity {key} in {audit_path.name} row {row_num}")
        seen_audit.add(key)
        assert expected_label is not None
        audit_rows.append({
            "key": key,
            "display_id": str(row.get("display_id", "")).strip(),
            "source_file": source_file,
            "original_label": expected_label,
            "rf_channel": rf_channel,
            "source_sample_idx": sample_idx,
            "manual_label": manual_label,
        })

    manifest_lookup: dict[tuple[str, int, int], dict[str, object]] = {}
    for row_num, row, source_file, _label, _ch, _idx, key in iter_validated_physical_csv(
        manifest_path, required_columns=REQUIRED_MANIFEST_COLUMNS, label="Cleaning manifest"
    ):
        decision = str(row.get("decision", "")).strip().lower()
        if decision not in DECISIONS and not (paired and decision == "not_selected"):
            raise ValueError(f"Invalid decision={decision!r} in {manifest_path.name} row {row_num}")
        if key in manifest_lookup:
            raise ValueError(f"Duplicate sample identity {key} in {manifest_path.name} row {row_num}")
        manifest_lookup[key] = {
            "source_file": source_file,
            "decision": decision,
            "decision_reason": str(row.get("decision_reason", "")).strip(),
            "work_dir": str(row.get("work_dir", "")).strip(),
            "sample_reviewed": parse_review_boolean(row.get("sample_reviewed", ""), "sample_reviewed"),
        }

    missing_keys = [row["key"] for row in audit_rows if row["key"] not in manifest_lookup]
    if missing_keys:
        raise ValueError(f"Audit samples missing from cleaning manifest ({len(missing_keys)}): {missing_keys[:5]}")

    # 严格拦截开发审核集与盲审集重叠，确保评估指标无泄漏。
    overlap_keys = [row["key"] for row in audit_rows if manifest_lookup[row["key"]]["sample_reviewed"]]
    if overlap_keys:
        raise ValueError(f"Development/audit overlap detected ({len(overlap_keys)} samples): {overlap_keys[:5]}")

    matched_all = [
        {
            "display_id": row["display_id"],
            "source_file": row["source_file"],
            "original_label": row["original_label"],
            "rf_channel": row["rf_channel"],
            "source_sample_idx": row["source_sample_idx"],
            "audit_label": row["manual_label"],
            "decision": manifest_lookup[row["key"]]["decision"],
            "decision_reason": manifest_lookup[row["key"]]["decision_reason"],
            "work_dir": manifest_lookup[row["key"]]["work_dir"],
        }
        for row in audit_rows
    ]
    reviewed_labeled = [row for row in matched_all if row["audit_label"]]

    overall = _summarize_audit_group(
        reviewed_labeled, len(matched_all), bootstrap_samples=bootstrap_samples, seed=seed,
        include_ci=True, include_error_samples=True,
    )
    per_rf_channel = {
        str(ch): _summarize_audit_group(
            [r for r in reviewed_labeled if int(r["rf_channel"]) == ch],
            sum(int(r["rf_channel"]) == ch for r in matched_all),
            bootstrap_samples=bootstrap_samples, seed=seed, include_ci=True, include_error_samples=True,
        )
        for ch in sorted({int(r["rf_channel"]) for r in matched_all})
    }
    per_class = {
        str(lbl): _summarize_audit_group(
            [r for r in reviewed_labeled if int(r["original_label"]) == lbl],
            sum(int(r["original_label"]) == lbl for r in matched_all),
            bootstrap_samples=bootstrap_samples, seed=seed, include_ci=False, include_error_samples=False,
        )
        for lbl in sorted({int(r["original_label"]) for r in matched_all})
    }

    return {
        **({"paired": _paired_report(matched_all)} if paired else {}),
        "review_type": "held_out_cleaning_audit",
        "audit_csv": str(audit_path),
        "audit_csv_sha256": compute_file_sha256(audit_path),
        "cleaning_manifest": str(manifest_path),
        "cleaning_manifest_sha256": compute_file_sha256(manifest_path),
        **overall,
        "per_rf_channel": per_rf_channel,
        "per_class": per_class,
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
