"""无监督 DeepCluster 粗分簇 + 冻结子带 MIL 双探针（F4 / F3_gain）精筛与保护闭环。"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import csv
import hashlib
import json
from pathlib import Path
from random import Random
import shutil

import numpy as np
import torch

from src.cleaning.dataset import preload_pooled_stft, scan_clean_stft_h5
from src.cleaning.export import resolve_deepcluster_decisions
from src.cleaning.manifest import (
    MANUAL_LABEL_SET,
    SOURCE_IDENTITY_FIELDS,
    parse_review_boolean,
    validate_separate_dirs,
)
from src.cleaning.review import hash_json_payload, make_review_id, source_identity_to_key
from src.cleaning.signal_band_probe import fit_band_probe
from src.cleaning.signal_features import extract_features, load_model
from src.cleaning.signal_images import render_signal_images
from src.cleaning.signal_review_html import write_review_html
from src.data.drone_rfa_io import signal_code_from_filename
from src.utils.files import compute_file_sha256, read_csv_records, write_csv, write_json

PROBE_CLASSES = ("P1", "P2", "N1")
PROBE_ATTRIBUTES = ("weak", "wifi", "hopping", "burst")
LEGACY_FIELDS = ("blind_id", "signal_class", "video_bin_low", "video_bin_high", "notes")
REVIEW_FIELDS = ("blind_id", "signal_class", *PROBE_ATTRIBUTES, "video_bin_low", "video_bin_high", "notes")
LEGACY_CLASSES = {
    "P1": ("P1", ()), "P2": ("P1", ("weak",)), "P3": ("P2", ("wifi",)),
    "N1": ("N1", ("wifi",)), "N2": ("N1", ("burst",)), "N3": ("N2", ()),
    "N4": ("N1", ("hopping",)), "N5": ("N1", ("hopping", "wifi")), "uncertain": ("U", ()),
}

REQUIRED_WORK_DIR_FILES = (
    "deepcluster.pt",
    "deepcluster_assignments.csv",
    "cluster_review.csv",
    "sample_review.csv",
    "training_report.json",
)
CANDIDATE_REVIEW_FIELDS = ("blind_id", "manual_label", "notes")
CLUSTER_REVIEW_FIELDS = (
    "cluster_id",
    "cluster_size",
    "sheet_path",
    "decision",
    "confirmed",
    "mixed",
    "review_note",
)


def _sample_files(files: dict[str, list[dict[str, str]]], count: int, seed: int) -> list[dict[str, str]]:
    """按 (T类别, 距离D, S首位) 分层固定文件 train/test 归属，再跨文件轮流抽取样本。"""
    rng = Random(seed)
    strata: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for name in sorted(files):
        tokens = Path(name).stem.split("_")
        distance = next((t for t in tokens if t.startswith("D")), "NA")
        strata[(tokens[0], distance, signal_code_from_filename(name)[1])].append(name)

    queues = {}
    for group, names in strata.items():
        rng.shuffle(names)
        n_test = max(1, round(len(names) * 0.3)) if len(names) > 1 else 0
        for i, name in enumerate(names):
            rng.shuffle(files[name])
            for row in files[name]:
                row["split"] = "test" if i < n_test else "train"
        # 先覆盖不同采集文件，再从同一文件抽下一条。
        queue = []
        while names:
            order = names.copy()
            rng.shuffle(order)
            for name in order:
                queue.append(files[name].pop())
                if not files[name]:
                    names.remove(name)
        queues[group] = iter(queue)

    selected = []
    while queues and len(selected) < count:
        order = list(queues)
        rng.shuffle(order)
        for group in order:
            row = next(queues[group], None)
            if row is None:
                del queues[group]
            else:
                selected.append(row)
                if len(selected) == count:
                    break
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} eligible samples for requested {count}")
    rng.shuffle(selected)
    return selected


def _normalize_review(row: dict[str, str]) -> dict[str, str]:
    """校验并归一化探针盲审行（兼容新旧两版 P1/P2/N1/N2/U 表头）。"""
    legacy = set(row) == set(LEGACY_FIELDS)
    if (not legacy and set(row) != set(REVIEW_FIELDS)) or None in row.values():
        raise ValueError(f"Expected fields {REVIEW_FIELDS} or {LEGACY_FIELDS}")
    bid, cls = row["blind_id"], row["signal_class"]
    if legacy:
        if cls not in LEGACY_CLASSES:
            raise ValueError(f"{bid}: missing or invalid legacy signal_class")
        row["legacy_class"] = cls
        cls, flags = LEGACY_CLASSES[cls]
        row["signal_class"] = cls
        row.update({key: "1" if key in flags else "0" for key in PROBE_ATTRIBUTES})
    if cls not in (*PROBE_CLASSES, "N2", "U"):
        raise ValueError(f"{bid}: missing or invalid signal_class")
    for key in PROBE_ATTRIBUTES:
        row[key] = row[key] or ("1" if key == "wifi" and cls == "P2" else "0")
        if row[key] not in ("0", "1"):
            raise ValueError(f"{bid}: invalid {key}")
    if cls in ("P1", "P2") and row["wifi"] != ("1" if cls == "P2" else "0"):
        raise ValueError(f"{bid}: wifi inconsistent with {cls}")
    if not cls.startswith("P") and row["weak"] == "1":
        raise ValueError(f"{bid}: weak requires a video signal")
    if cls == "N2" and any(row[key] == "1" for key in PROBE_ATTRIBUTES):
        raise ValueError(f"{bid}: N2 cannot have signal attributes")
    lo, hi = row["video_bin_low"], row["video_bin_high"]
    if (lo or hi) and not (cls.startswith("P") and lo.isdecimal() and hi.isdecimal()
                           and 0 <= int(lo) <= int(hi) <= 511):
        raise ValueError(f"{bid}: invalid video frequency bins")
    return row


def _read_csv_strict(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header: {path}")
        if len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Duplicate CSV columns in {path}")
        return list(reader)


def _load_and_validate_work_dir(work_dir: Path) -> tuple[int, list[dict[str, str]], list[dict[str, str]], dict[str, str]]:
    """校验单通道 D2_D3 v1 目录的核心产物并返回 (rf_channel, assignments, clusters, hashes)。"""
    missing = [name for name in REQUIRED_WORK_DIR_FILES if not (work_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing DeepCluster artifacts in {work_dir}: {missing}")
    assignments = read_csv_records(work_dir / "deepcluster_assignments.csv")
    if not assignments:
        raise ValueError(f"Empty assignments in {work_dir}")
    channels = {int(row["rf_channel"]) for row in assignments}
    if len(channels) != 1 or next(iter(channels)) not in (0, 1):
        raise ValueError(f"Expected single-channel rf_channel in {{0, 1}}, got {sorted(channels)}")
    rf_channel = next(iter(channels))
    for i, row in enumerate(assignments):
        if int(row["sample_index"]) != i:
            raise ValueError(f"Assignments must be ordered 0..N-1, mismatch at row {i}")
    clusters = read_csv_records(work_dir / "cluster_review.csv")
    # 加载一次模型核对单通道与 D2_D3 v1 契约，避免准备阶段遗留不兼容权重。
    load_model(work_dir / "deepcluster.pt", "cpu", expected_rf_channel=rf_channel)
    hashes = {
        "model_sha256": compute_file_sha256(work_dir / "deepcluster.pt"),
        "assignments_sha256": compute_file_sha256(work_dir / "deepcluster_assignments.csv"),
        "training_report_sha256": compute_file_sha256(work_dir / "training_report.json"),
    }
    return rf_channel, assignments, clusters, hashes


def _validate_feature_source(
    work_dir: Path,
    feature_work_dir: Path,
    rf_channel: int,
    assignments: Sequence[Mapping[str, str]],
    hashes: Mapping[str, str],
) -> dict[str, str]:
    """跨目录时核对两份训练指纹及逐行身份，不使用特征目录的簇号和审核结论。"""
    if feature_work_dir == work_dir:
        return {f"feature_{key}": value for key, value in hashes.items()}

    feature_model = feature_work_dir / "deepcluster.pt"
    feature_csv = feature_work_dir / "deepcluster_assignments.csv"
    load_model(feature_model, "cpu", expected_rf_channel=rf_channel)
    identities = [source_identity_to_key(row) for row in assignments]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate sample identity in review assignments")
    feature_rows = read_csv_records(feature_csv)
    if len(feature_rows) != len(identities) or any(
        int(row["sample_index"]) != i or source_identity_to_key(row) != identities[i]
        for i, row in enumerate(feature_rows)
    ):
        raise ValueError("Feature assignments must match review sample identities and order")

    fingerprints = []
    for directory in (work_dir, feature_work_dir):
        report = json.loads((directory / "training_report.json").read_text(encoding="utf-8"))
        fingerprint = report.get("dataset_fingerprint")
        payload = report.get("fingerprint_payload")
        checkpoint = torch.load(directory / "deepcluster.pt", map_location="cpu", weights_only=True)
        if not fingerprint or not payload or hash_json_payload(payload) != fingerprint or (
            checkpoint.get("dataset_fingerprint") != fingerprint
        ):
            raise ValueError(f"Checkpoint or training report dataset fingerprint mismatch: {directory}")
        if [source_identity_to_key(row) for row in payload["samples"]] != identities:
            raise ValueError(f"Training report sample identities or order mismatch: {directory}")
        fingerprints.append(fingerprint)
    if fingerprints[0] != fingerprints[1]:
        raise ValueError("Feature and review dataset fingerprints differ")
    return {
        "dataset_fingerprint": fingerprints[0],
        "feature_model_sha256": compute_file_sha256(feature_model),
        "feature_assignments_sha256": compute_file_sha256(feature_csv),
        "feature_training_report_sha256": compute_file_sha256(feature_work_dir / "training_report.json"),
    }


def _align_h5_samples(data_dir: Path, assignments: Sequence[Mapping[str, str]], rf_channel: int):
    """按五项样本身份将 assignments 对齐到 data_dir 中的 H5Sample 列表。"""
    labels = sorted({int(row["original_label"]) for row in assignments})
    lookup = {}
    for sample in scan_clean_stft_h5(str(data_dir), labels=labels):
        if sample.rf_channel != rf_channel:
            continue
        key = (
            Path(sample.path).name,
            str(sample.row_idx),
            str(sample.label),
            str(sample.rf_channel),
            str(sample.source_sample_idx),
        )
        if key in lookup:
            raise ValueError(f"Duplicate H5 sample identity in {data_dir}: {key}")
        lookup[key] = sample
    aligned = []
    for row in assignments:
        key = source_identity_to_key(row)
        sample = lookup.get(key)
        if sample is None:
            raise ValueError(f"Assignment sample not found in {data_dir}: {key}")
        aligned.append(sample)
    return aligned


def _validate_cluster_reviews(
    work_dir: Path, clusters: Sequence[Mapping[str, str]], *, require_complete: bool,
) -> dict[int, str]:
    """固定簇由训练报告指定，仅允许逐样本覆写。普通会话沿用原来的审核要求。"""
    report = json.loads((work_dir / "training_report.json").read_text(encoding="utf-8"))
    meta = report.get("training_summary", {}).get("stage2_filtering", {})
    if meta.get("mode") != "mixed-only":
        if require_complete and not any(parse_review_boolean(r.get("confirmed", ""), "confirmed") for r in clusters):
            raise ValueError("cluster_review.csv has no confirmed clusters; finish cluster review before fit-and-propose")
        return {}

    by_id = {int(row["cluster_id"]): row for row in clusters}
    original = {int(row["cluster_id"]): row for row in read_csv_records(work_dir / "cluster_review.csv")}
    locked = {}
    for action in ("keep", "drop"):
        cid = meta[f"fixed_{action}_cluster_id"]
        if cid is None:
            continue
        for row in (original.get(cid), by_id.get(cid)):
            if (
                row is None or row.get("decision", "").strip().lower() != action
                or not parse_review_boolean(row.get("confirmed", ""), "confirmed")
                or parse_review_boolean(row.get("mixed", ""), "mixed")
            ):
                raise ValueError(f"Locked cluster C{cid:02d} must remain confirmed {action}")
        if by_id[cid].get("review_note", "") != original[cid].get("review_note", ""):
            raise ValueError(f"Locked cluster C{cid:02d} review_note changed")
        locked[cid] = action

    if require_complete:
        pending = [
            f"C{cid:02d}" for cid in range(meta["train_cluster_count"])
            if cid not in by_id or not by_id[cid].get("decision", "").strip()
            or not parse_review_boolean(by_id[cid].get("confirmed", ""), "confirmed")
        ]
        if pending:
            raise ValueError(f"Unconfirmed Stage-2 clusters: {', '.join(pending)}")
    return locked


def _write_cluster_review_page(output_dir: Path, work_dir: Path, clusters: Sequence[Mapping[str, str]], rf_channel: int) -> Path:
    """复用 DeepCluster 簇联系表，生成兼容任意通道的离线簇粗审 HTML。"""
    locked = _validate_cluster_reviews(work_dir, clusters, require_complete=False)
    sheets_dir = output_dir / "cluster_review_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    sheets = []
    for row in sorted(clusters, key=lambda item: int(item["cluster_id"])):
        cid, size = int(row["cluster_id"]), int(row["cluster_size"])
        rel = f"cluster_review_sheets/cluster_{cid:02d}_n{size}.png"
        src = work_dir / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing cluster sheet: {src}")
        shutil.copyfile(src, output_dir / rel)
        initial = ""
        if parse_review_boolean(row.get("confirmed", ""), "confirmed"):
            initial = "mixed" if parse_review_boolean(row.get("mixed", ""), "mixed") else row["decision"].strip().lower()
        sheets.append([cid, size, rel, initial, row.get("review_note", ""), cid in locked])
    if not sheets:
        raise ValueError("No clusters available for cluster review page")
    # 备注可能包含 HTML 片段，且初始审核变化后不应复用旧缓存。
    data = json.dumps(sheets).replace("<", r"\u003c")
    storage_key = f"probe-cluster-ch{rf_channel}-{work_dir.name}-" + hashlib.sha256(data.encode()).hexdigest()[:16]
    html = (
        _CLUSTER_PAGE
        .replace("__TITLE__", f"CH{rf_channel} · {work_dir.name} 簇级粗审")
        .replace("__PREFIX__", f"CH{rf_channel}")
        .replace("__KEY__", json.dumps(storage_key))
        .replace("__FIRST__", sheets[0][2])
        .replace("__DATA__", data)
    )
    page_path = output_dir / "cluster_review.html"
    page_path.write_text(html, encoding="utf-8")
    return page_path


def _write_probe_review_pack(
    data_dir: Path,
    pack_dir: Path,
    rows: list[dict[str, str]],
    *,
    rf_channel: int,
    seed: int,
) -> None:
    """写出探针训练用 P1/P2/N1 盲审包（复刻阶段一分层盲审格式，支持 CH0/CH1）。"""
    hashes = {name: compute_file_sha256(data_dir / name) for name in sorted({r["source_file"] for r in rows})}
    for row in rows:
        row["blind_id"] = make_review_id(
            "B",
            [str(seed), hashes[row["source_file"]], *(str(row[k]) for k in SOURCE_IDENTITY_FIELDS)],
        )
    private = pack_dir / "private"
    public = pack_dir / "public"
    write_json(private / "files.json", hashes)
    write_csv(private / "mapping.csv", rows, tuple(rows[0]))
    write_csv(public / "labels.csv", [{"blind_id": r["blind_id"]} for r in rows], REVIEW_FIELDS)
    render_signal_images(data_dir, public, rows, expected_rf_channel=rf_channel)
    write_review_html(public, [r["blind_id"] for r in rows])
    if rf_channel != 0:
        page = public / "review.html"
        page.write_text(page.read_text(encoding="utf-8").replace("CH0", f"CH{rf_channel}"), encoding="utf-8")


def _write_candidate_review_pack(
    data_dir: Path,
    pack_dir: Path,
    candidates: list[dict[str, object]],
    *,
    rf_channel: int,
    seed: int,
) -> list[dict[str, object]]:
    """为 Drop 保护与 Mixed 精筛触发样本生成离线盲审页（标签直接对齐 video/other/uncertain）。"""
    ordered = [dict(row) for row in candidates]
    Random(seed).shuffle(ordered)
    hashes = {name: compute_file_sha256(data_dir / name) for name in sorted({str(r["source_file"]) for r in ordered})}
    for row in ordered:
        row["blind_id"] = make_review_id(
            "C",
            [str(seed), hashes[str(row["source_file"])], *(str(row[k]) for k in SOURCE_IDENTITY_FIELDS)],
        )
    private = pack_dir / "private"
    public = pack_dir / "public"
    write_json(private / "files.json", hashes)
    write_csv(private / "mapping.csv", ordered, tuple(ordered[0]))
    write_csv(public / "labels.csv", [{"blind_id": r["blind_id"]} for r in ordered], CANDIDATE_REVIEW_FIELDS)
    render_signal_images(data_dir, public, ordered, expected_rf_channel=rf_channel)

    ids = [str(row["blind_id"]) for row in ordered]
    ids_json = json.dumps(ids, ensure_ascii=True).replace("<", r"\u003c")
    key = hashlib.sha256(ids_json.encode("utf-8")).hexdigest()[:24]
    html = (
        _CANDIDATE_PAGE
        .replace("__TITLE__", f"CH{rf_channel} 探针精筛与保护盲审")
        .replace("__KEY__", key)
        .replace("__IDS__", ids_json)
        .replace("__FIRST__", ids[0])
    )
    (public / "review.html").write_text(html, encoding="utf-8")
    return ordered


def prepare_session(
    *,
    work_dir: str | Path,
    data_dir: str | Path,
    output_dir: str | Path,
    feature_work_dir: str | Path | None = None,
    count: int = 180,
    seed: int = 42,
) -> dict[str, object]:
    """为单通道 DeepCluster 目录生成簇级粗审页与探针训练分层盲审包。"""
    work_path = Path(work_dir).expanduser().resolve()
    feature_path = Path(feature_work_dir).expanduser().resolve() if feature_work_dir is not None else work_path
    data_path = Path(data_dir).expanduser().resolve()
    out_path = Path(output_dir).expanduser().resolve()
    validate_separate_dirs(data_path, out_path)
    if feature_path != work_path:
        validate_separate_dirs(feature_path, out_path)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing session directory: {out_path}")
    if count < 0:
        raise ValueError("count must be non-negative")

    rf_channel, assignments, clusters, hashes = _load_and_validate_work_dir(work_path)
    hashes.update(_validate_feature_source(work_path, feature_path, rf_channel, assignments, hashes))
    _align_h5_samples(data_path, assignments, rf_channel)
    if count > len(assignments):
        raise ValueError(f"Requested count={count} exceeds available samples ({len(assignments)})")

    selected: list[dict[str, str]] = []
    if count > 0:
        files: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in assignments:
            files[row["source_file"]].append({
                "sample_index": str(row["sample_index"]),
                **{field: str(row[field]) for field in SOURCE_IDENTITY_FIELDS},
            })
        selected = _sample_files(files, count, seed)

    out_path.mkdir(parents=True)
    _write_cluster_review_page(out_path / "cluster_review", work_path, clusters, rf_channel)
    if selected:
        _write_probe_review_pack(data_path, out_path / "probe_labels", selected, rf_channel=rf_channel, seed=seed)

    session = {
        "work_dir": str(work_path),
        "feature_work_dir": str(feature_path),
        "data_dir": str(data_path),
        "rf_channel": rf_channel,
        "sample_count": len(assignments),
        "cluster_count": len(clusters),
        "probe_sample_count": count,
        "seed": seed,
        "split_counts": dict(Counter(row["split"] for row in selected)),
        "selected_files": len({row["source_file"] for row in selected}),
        **hashes,
    }
    write_json(out_path / "session.json", session)
    return session


def _load_or_extract_band_features(
    *,
    feature_work_dir: Path,
    data_dir: Path,
    assignments: Sequence[Mapping[str, str]],
    rf_channel: int,
    hashes: Mapping[str, str],
    cache_path: Path,
    device: str,
    batch_size: int,
    chunk_size: int,
) -> tuple[str, np.ndarray, np.ndarray]:
    """冻结 D2_D3 v1 骨干，提取或复用全量样本的 F4 与调制子带（F3_gain 优先，回退 F3）。"""
    # 单目录保留原有缓存格式。跨目录按实际编码器和审核侧行顺序绑定，允许重复调阈值。
    cache_inputs = {
        "model": hashes["feature_model_sha256"], "assignments": hashes["assignments_sha256"], "rf_channel": rf_channel,
    }
    if "dataset_fingerprint" in hashes:
        cache_inputs["dataset_fingerprint"] = hashes["dataset_fingerprint"]
    fingerprint = json.dumps(cache_inputs, sort_keys=True)
    if cache_path.is_file():
        with np.load(cache_path) as saved:
            if saved["fingerprint"].item() != fingerprint:
                raise ValueError(f"Feature cache fingerprint mismatch: {cache_path}")
            return str(saved["mod_layer"].item()), saved["F4"], saved["mod"]

    model = load_model(feature_work_dir / "deepcluster.pt", device, expected_rf_channel=rf_channel)
    mod_layer = "F3_gain" if (model.periodicity_alpha > 0 and model.periodicity_target == "modulation") else "F3"
    samples = _align_h5_samples(data_dir, assignments, rf_channel)

    f4_chunks: list[np.ndarray] = []
    mod_chunks: list[np.ndarray] = []
    for start in range(0, len(samples), chunk_size):
        tensor = preload_pooled_stft(samples[start : start + chunk_size], output_size=512, num_workers=1)
        for batch in tensor.split(batch_size):
            raw: dict[str, torch.Tensor] = {}
            extract_features(model, batch.to(device), raw_bands=raw)
            f4_chunks.append(raw["F4"].cpu().numpy().astype(np.float32, copy=True))
            mod_chunks.append(raw[mod_layer].cpu().numpy().astype(np.float32, copy=True))
    f4_all = np.concatenate(f4_chunks, axis=0)
    mod_all = np.concatenate(mod_chunks, axis=0)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("xb") as stream:
        np.savez(stream, fingerprint=fingerprint, mod_layer=mod_layer, F4=f4_all, mod=mod_all)
    return mod_layer, f4_all, mod_all


def _load_probe_labels(
    probe_labels_path: Path,
    session_dir: Path,
    assignments: Sequence[Mapping[str, str]],
    data_dir: Path,
    rf_channel: int,
) -> list[dict[str, object]]:
    """加载探针标注，同时兼容盲审页导出 CSV（blind_id）与已合并的 usable.csv（五项身份）。"""
    rows = _read_csv_strict(probe_labels_path)
    if not rows:
        raise ValueError(f"Empty probe labels CSV: {probe_labels_path}")
    columns = set(rows[0])
    index_by_identity = {source_identity_to_key(row): int(row["sample_index"]) for row in assignments}

    usable: list[dict[str, object]] = []
    if columns == set(REVIEW_FIELDS) or columns == set(LEGACY_FIELDS):
        private = session_dir / "probe_labels" / "private"
        if not (private / "mapping.csv").is_file():
            raise FileNotFoundError(
                f"Session has no probe_labels mapping ({private / 'mapping.csv'}); provide an identity-keyed usable.csv"
            )
        mapping = _read_csv_strict(private / "mapping.csv")
        expected_hashes = json.loads((private / "files.json").read_text(encoding="utf-8"))
        for filename, expected_hash in expected_hashes.items():
            if compute_file_sha256(data_dir / filename) != expected_hash:
                raise ValueError(f"Probe H5 changed since sampling: {filename}")
        by_blind = {row["blind_id"]: row for row in mapping}
        seen = set()
        for raw in rows:
            normalized = _normalize_review(dict(raw))
            bid = normalized["blind_id"]
            if bid not in by_blind or bid in seen:
                raise ValueError(f"Unknown or duplicate blind_id in probe labels: {bid}")
            seen.add(bid)
            cls = normalized["signal_class"]
            if cls == "U":
                continue
            src = by_blind[bid]
            idx = index_by_identity.get(source_identity_to_key(src))
            if idx is None:
                raise ValueError(f"Probe label sample not in assignments: {bid}")
            usable.append({
                "sample_index": idx,
                "split": src["split"],
                "signal_class": "N1" if cls == "N2" else cls,
                "review_class": cls,
            })
        if len(seen) != len(by_blind):
            raise ValueError(f"Incomplete probe labels: got {len(seen)}/{len(by_blind)}")
    elif set(SOURCE_IDENTITY_FIELDS) | {"signal_class", "split"} <= columns:
        seen_idx = set()
        for row in rows:
            if int(row["rf_channel"]) != rf_channel:
                raise ValueError(f"Probe label rf_channel mismatch: expected {rf_channel}, got {row['rf_channel']}")
            cls = row["signal_class"].strip()
            if cls == "U":
                continue
            if cls not in ("P1", "P2", "N1", "N2"):
                raise ValueError(f"Invalid signal_class in probe labels: {cls!r}")
            split = row["split"].strip()
            if split not in ("train", "test"):
                continue
            idx = index_by_identity.get(source_identity_to_key(row))
            if idx is None:
                raise ValueError(f"Probe label sample not found in assignments: {source_identity_to_key(row)}")
            if idx in seen_idx:
                raise ValueError(f"Duplicate probe label sample_index: {idx}")
            seen_idx.add(idx)
            usable.append({
                "sample_index": idx,
                "split": split,
                "signal_class": "N1" if cls == "N2" else cls,
                "review_class": cls,
            })
    else:
        raise ValueError(
            "Unsupported probe labels schema; expected blind review CSV or usable CSV with identity + signal_class + split"
        )

    if not any(row["split"] == "train" for row in usable):
        raise ValueError("No usable train rows in probe labels")
    return usable


def _eval_probe_metrics(
    rows: Sequence[Mapping[str, object]],
    f4_scores: np.ndarray,
    mod_scores: np.ndarray,
    *,
    f4_threshold: float,
    mod_threshold: float,
    mod_layer: str,
) -> dict[str, dict[str, float | int | None]]:
    """计算测试集上单探针与联合门控的 P1/P2 检出率、N1 误报率与平衡准确率。"""
    test_rows = [row for row in rows if row["split"] == "test"]
    if not test_rows:
        return {}
    indices = np.array([int(row["sample_index"]) for row in test_rows], dtype=np.int64)
    classes = [str(row["signal_class"]) for row in test_rows]
    preds = {
        "F4": f4_scores[indices] >= f4_threshold,
        mod_layer: mod_scores[indices] >= mod_threshold,
        f"F4_or_{mod_layer}": (f4_scores[indices] >= f4_threshold) | (mod_scores[indices] >= mod_threshold),
    }
    report: dict[str, dict[str, float | int | None]] = {}
    for name, hit in preds.items():
        p1_idx = [i for i, c in enumerate(classes) if c == "P1"]
        p2_idx = [i for i, c in enumerate(classes) if c == "P2"]
        pos_idx = [i for i, c in enumerate(classes) if c in ("P1", "P2")]
        neg_idx = [i for i, c in enumerate(classes) if c == "N1"]
        pos_hits = int(sum(bool(hit[i]) for i in pos_idx))
        neg_hits = int(sum(bool(hit[i]) for i in neg_idx))
        tpr = pos_hits / len(pos_idx) if pos_idx else None
        fpr = neg_hits / len(neg_idx) if neg_idx else None
        report[name] = {
            "p1_hits": int(sum(bool(hit[i]) for i in p1_idx)),
            "p1_total": len(p1_idx),
            "p2_hits": int(sum(bool(hit[i]) for i in p2_idx)),
            "p2_total": len(p2_idx),
            "n1_false_positives": neg_hits,
            "n1_total": len(neg_idx),
            "balanced_accuracy": (0.5 * (tpr + (1.0 - fpr))) if (tpr is not None and fpr is not None) else None,
        }
    return report


def _render_proposal_report(summary: Mapping[str, object]) -> str:
    lines = [
        f"# CH{summary['rf_channel']} 冻结子带 MIL 探针精筛与保护提案",
        "",
        f"- 审核目录：`{summary['work_dir']}`",
        f"- 特征目录：`{summary['feature_work_dir']}`",
        f"- 特征模型 SHA-256：`{summary['feature_model_sha256']}`",
        f"- 审核分配表 SHA-256：`{summary['assignments_sha256']}`",
        f"- 探针双分支：`F4` + `{summary['mod_layer']}`（阈值：`F4 >= {summary['f4_threshold']}` OR `{summary['mod_layer']} >= {summary['mod_threshold']}`）",
        f"- 样本总数：{summary['sample_count']}（基线处置：{summary['base_decision_counts']}）",
        f"- 触发候选复核总数：**{summary['candidate_count']}**（Drop 误删保护 {summary['drop_protection_count']}，Mixed/Quarantine 精筛 {summary['mixed_rescue_count']}）",
        f"- 各审核簇候选数：{summary['candidate_by_cluster']}",
        "",
    ]
    metrics = summary["probe_test_metrics"]
    if metrics:
        lines.extend([
            "## 探针测试集指标",
            "",
            "| 探针 | P1 检出 | P2 检出 | N1 误报 | 平衡准确率 |",
            "| --- | --- | --- | --- | --- |",
        ])
        for name, item in metrics.items():
            bal = f"{item['balanced_accuracy'] * 100:.1f}%" if item["balanced_accuracy"] is not None else "—"
            lines.append(
                f"| {name} | {item['p1_hits']}/{item['p1_total']} | {item['p2_hits']}/{item['p2_total']} "
                f"| {item['n1_false_positives']}/{item['n1_total']} | {bal} |"
            )
        lines.append("")
    if summary["candidate_count"] > 0:
        lines.extend([
            "## 下一步人工复核",
            "",
            "1. 打开 `candidate_review/public/review.html`，对候选样本逐张确认 `video / other / uncertain` 并导出 `candidate_review.csv`。",
            "2. 运行 `scripts/refine_deepcluster_probe.py apply` 将复核结果合入标准 `cluster_review.csv` 与 `sample_review.csv`。",
        ])
    else:
        lines.extend([
            "## 下一步",
            "",
            "本轮未触发新的候选复核样本，可直接运行 `scripts/refine_deepcluster_probe.py apply` 输出标准审核表。",
        ])
    return "\n".join(lines) + "\n"


def fit_and_propose(
    *,
    session_dir: str | Path,
    cluster_review_path: str | Path,
    probe_labels_path: str | Path,
    output_dir: str | Path | None = None,
    f4_threshold: float = 0.5,
    mod_threshold: float = 0.5,
    device: str = "cpu",
    batch_size: int = 8,
    chunk_size: int = 256,
    seed: int = 42,
) -> dict[str, object]:
    """拟合 F4 与 F3_gain/F3 双子带 MIL 探针，并生成 Drop 保护与 Mixed 精筛人工复核包。"""
    session_path = Path(session_dir).expanduser().resolve()
    session = json.loads((session_path / "session.json").read_text(encoding="utf-8"))
    work_path = Path(session["work_dir"]).resolve()
    feature_path = Path(session.get("feature_work_dir", work_path)).resolve()
    data_path = Path(session["data_dir"]).resolve()
    out_path = Path(output_dir).expanduser().resolve() if output_dir else (session_path / "proposal")
    validate_separate_dirs(data_path, out_path)
    if feature_path != work_path:
        validate_separate_dirs(feature_path, out_path)
        validate_separate_dirs(feature_path, session_path)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing proposal directory: {out_path}")
    if not (0.0 <= f4_threshold <= 1.0 and 0.0 <= mod_threshold <= 1.0):
        raise ValueError("Thresholds must be within [0, 1]")

    rf_channel, assignments, _, hashes = _load_and_validate_work_dir(work_path)
    if rf_channel != int(session["rf_channel"]) or any(session.get(key) != value for key, value in hashes.items()):
        raise ValueError("Work directory artifacts changed since prepare-probe")
    feature_hashes = _validate_feature_source(work_path, feature_path, rf_channel, assignments, hashes)
    if "feature_work_dir" in session and any(session.get(key) != value for key, value in feature_hashes.items()):
        raise ValueError("Feature directory artifacts changed since prepare-probe")
    hashes.update(feature_hashes)

    cluster_csv = Path(cluster_review_path).expanduser().resolve()
    # 浏览器导出的结论可能不同于原目录，分别固定提案输入和回写前的文件版本。
    work_cluster_hash = compute_file_sha256(work_path / "cluster_review.csv")
    work_sample_hash = compute_file_sha256(work_path / "sample_review.csv")
    cluster_rows = _read_csv_strict(cluster_csv)
    _validate_cluster_reviews(work_path, cluster_rows, require_complete=True)
    existing_sample_reviews = read_csv_records(work_path / "sample_review.csv")
    base_decisions = resolve_deepcluster_decisions(assignments, cluster_rows, existing_sample_reviews)

    probe_csv = Path(probe_labels_path).expanduser().resolve()
    usable_labels = _load_probe_labels(probe_csv, session_path, assignments, data_path, rf_channel)

    mod_layer, f4_feats, mod_feats = _load_or_extract_band_features(
        feature_work_dir=feature_path,
        data_dir=data_path,
        assignments=assignments,
        rf_channel=rf_channel,
        hashes=hashes,
        cache_path=session_path / "band_features.npz",
        device=device,
        batch_size=batch_size,
        chunk_size=chunk_size,
    )

    label_indices = np.array([int(row["sample_index"]) for row in usable_labels], dtype=np.int64)
    f4_probe = fit_band_probe(f4_feats[label_indices], usable_labels)
    mod_probe = fit_band_probe(mod_feats[label_indices], usable_labels)

    f4_bands, f4_bags = f4_probe(f4_feats)
    mod_bands, mod_bags = mod_probe(mod_feats)
    test_metrics = _eval_probe_metrics(
        usable_labels,
        f4_bags,
        mod_bags,
        f4_threshold=f4_threshold,
        mod_threshold=mod_threshold,
        mod_layer=mod_layer,
    )

    score_rows: list[dict[str, object]] = []
    candidates: list[dict[str, object]] = []
    for i, base in enumerate(base_decisions):
        f4_score = float(f4_bags[i])
        mod_score = float(mod_bags[i])
        f4_hit = f4_score >= f4_threshold
        mod_hit = mod_score >= mod_threshold
        joint_hit = f4_hit or mod_hit
        sources = [name for name, hit in (("F4", f4_hit), (mod_layer, mod_hit)) if hit]
        trigger_source = "+".join(sources)

        # 已人工确认的单样本覆盖不重复送审，只对未确认覆盖的 Drop/Quarantine 样本触发保护或精筛。
        candidate_role = ""
        if base["decision_reason"] != "confirmed_sample_override" and joint_hit:
            if base["decision"] == "drop":
                candidate_role = "probe_drop_protection"
            elif base["decision"] == "quarantine":
                candidate_role = "probe_mixed_rescue"

        record = {
            "sample_index": int(base["sample_index"]),
            **{field: base[field] for field in SOURCE_IDENTITY_FIELDS},
            "cluster_id": int(base["cluster_id"]),
            "base_decision": str(base["decision"]),
            "base_reason": str(base["decision_reason"]),
            "f4_score": f4_score,
            "f4_top_band": int(f4_bands[i].argmax()),
            "mod_score": mod_score,
            "mod_top_band": int(mod_bands[i].argmax()),
            "mod_peak": float(mod_bands[i].max()),
            "joint_hit": int(joint_hit),
            "trigger_source": trigger_source,
            "candidate_role": candidate_role,
        }
        score_rows.append(record)
        if candidate_role:
            candidates.append(record)

    out_path.mkdir(parents=True)
    # 特征提取期间外部 CSV 可能被重新导出，快照只使用本次评分读取的记录。
    write_csv(out_path / "cluster_review_snapshot.csv", cluster_rows, tuple(cluster_rows[0]))
    write_csv(out_path / "probe_scores.csv", score_rows, tuple(score_rows[0]))
    if candidates:
        _write_candidate_review_pack(data_path, out_path / "candidate_review", candidates, rf_channel=rf_channel, seed=seed)

    role_counts = Counter(str(row["candidate_role"]) for row in candidates)
    summary = {
        "session_dir": str(session_path),
        "work_dir": str(work_path),
        "feature_work_dir": str(feature_path),
        "data_dir": str(data_path),
        "rf_channel": rf_channel,
        "sample_count": len(assignments),
        "mod_layer": mod_layer,
        "f4_threshold": f4_threshold,
        "mod_threshold": mod_threshold,
        "probe_train_count": sum(1 for row in usable_labels if row["split"] == "train"),
        "probe_test_count": sum(1 for row in usable_labels if row["split"] == "test"),
        "probe_test_metrics": test_metrics,
        "base_decision_counts": dict(Counter(str(row["decision"]) for row in base_decisions)),
        "candidate_count": len(candidates),
        "drop_protection_count": role_counts.get("probe_drop_protection", 0),
        "mixed_rescue_count": role_counts.get("probe_mixed_rescue", 0),
        "candidate_by_cluster": dict(sorted(Counter(str(row["cluster_id"]) for row in candidates).items(), key=lambda kv: int(kv[0]))),
        "cluster_review_sha256": compute_file_sha256(out_path / "cluster_review_snapshot.csv"),
        "work_cluster_review_sha256": work_cluster_hash,
        "work_sample_review_sha256": work_sample_hash,
        "probe_labels_sha256": compute_file_sha256(probe_csv),
        **hashes,
    }
    write_json(out_path / "proposal.json", summary)
    (out_path / "report.md").write_text(_render_proposal_report(summary), encoding="utf-8")
    return summary


def apply_reviews(
    *,
    proposal_dir: str | Path,
    candidate_review_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    write_work_dir: bool = False,
) -> dict[str, object]:
    """校验候选复核结果并合并产出标准 cluster_review.csv / sample_review.csv。"""
    prop_path = Path(proposal_dir).expanduser().resolve()
    proposal = json.loads((prop_path / "proposal.json").read_text(encoding="utf-8"))
    work_path = Path(proposal["work_dir"]).resolve()
    data_path = Path(proposal["data_dir"]).resolve()
    out_path = Path(output_dir).expanduser().resolve() if output_dir else (prop_path / "applied")
    validate_separate_dirs(data_path, out_path)
    feature_path = Path(proposal.get("feature_work_dir", work_path)).resolve()
    if feature_path != work_path:
        validate_separate_dirs(feature_path, out_path)
        if write_work_dir:
            validate_separate_dirs(feature_path, work_path)
    if out_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing applied directory: {out_path}")

    rf_channel, assignments, _, hashes = _load_and_validate_work_dir(work_path)
    if rf_channel != int(proposal["rf_channel"]) or any(proposal.get(key) != value for key, value in hashes.items()):
        raise ValueError("Work directory artifacts changed since fit-and-propose")
    snapshot_path = prop_path / "cluster_review_snapshot.csv"
    if compute_file_sha256(snapshot_path) != proposal["cluster_review_sha256"]:
        raise ValueError("cluster_review_snapshot.csv fingerprint mismatch")
    cluster_rows = _read_csv_strict(snapshot_path)
    _validate_cluster_reviews(work_path, cluster_rows, require_complete=True)

    existing_samples = read_csv_records(work_path / "sample_review.csv")
    existing_fields = list(existing_samples[0]) if existing_samples else [
        "display_id", "review_id", "image_path", "review_role", *assignments[0], "manual_label", "confirmed",
    ]
    before_decisions = resolve_deepcluster_decisions(assignments, cluster_rows, existing_samples)

    reviewed_by_index: dict[int, tuple[str, str]] = {}
    expected_candidates = int(proposal["candidate_count"])
    if expected_candidates > 0:
        if candidate_review_path is None:
            raise ValueError(f"Proposal has {expected_candidates} candidates; --candidate-review is required")
        private = prop_path / "candidate_review" / "private"
        mapping_rows = _read_csv_strict(private / "mapping.csv")
        by_blind = {row["blind_id"]: row for row in mapping_rows}
        review_rows = _read_csv_strict(Path(candidate_review_path).expanduser().resolve())
        if not review_rows or set(review_rows[0]) < {"blind_id", "manual_label"}:
            raise ValueError("candidate_review.csv must contain blind_id and manual_label columns")
        seen = set()
        for row in review_rows:
            bid = row["blind_id"].strip()
            if bid not in by_blind or bid in seen:
                raise ValueError(f"Unknown or duplicate blind_id in candidate_review.csv: {bid}")
            seen.add(bid)
            label = row["manual_label"].strip().lower()
            if label not in MANUAL_LABEL_SET:
                raise ValueError(f"Missing or invalid manual_label for {bid}: {label!r}")
            src = by_blind[bid]
            reviewed_by_index[int(src["sample_index"])] = (label, str(src["candidate_role"]))
        if len(seen) != len(by_blind):
            raise ValueError(f"Incomplete candidate review: got {len(seen)}/{len(by_blind)}")
    elif candidate_review_path is not None:
        raise ValueError("Proposal has 0 candidates; omit --candidate-review")

    merged_samples = [dict(row) for row in existing_samples]
    existing_pos = {int(row["sample_index"]): pos for pos, row in enumerate(merged_samples)}
    existing_probe_seqs = [
        int(str(row.get("display_id", ""))[1:])
        for row in merged_samples
        if str(row.get("display_id", "")).startswith("P") and str(row.get("display_id", ""))[1:].isdecimal()
    ]
    updated_existing = 0
    appended_new = 0
    next_seq = max(existing_probe_seqs, default=0) + 1
    for idx in sorted(reviewed_by_index):
        label, role = reviewed_by_index[idx]
        if idx in existing_pos:
            target = merged_samples[existing_pos[idx]]
            target["manual_label"] = label
            target["confirmed"] = "true"
            updated_existing += 1
        else:
            assignment = assignments[idx]
            key = source_identity_to_key(assignment)
            new_row = {
                "display_id": f"P{next_seq:06d}",
                "review_id": make_review_id("P", key),
                "image_path": "",
                "review_role": role,
                **assignment,
                "manual_label": label,
                "confirmed": "true",
            }
            next_seq += 1
            merged_samples.append({field: new_row.get(field, "") for field in existing_fields})
            appended_new += 1

    # 合并后立即走正式 resolve_deepcluster_decisions 严格校验，确保可直接对接 export_deepcluster_manifest.py。
    after_decisions = resolve_deepcluster_decisions(assignments, cluster_rows, merged_samples)

    if write_work_dir:
        for stem in ("cluster_review", "sample_review"):
            expected = proposal.get(f"work_{stem}_sha256")
            if expected is not None and compute_file_sha256(work_path / f"{stem}.csv") != expected:
                raise ValueError(f"{stem}.csv changed since fit-and-propose; regenerate the proposal before writing")

    out_path.mkdir(parents=True)
    cluster_fields = tuple(cluster_rows[0]) if cluster_rows else CLUSTER_REVIEW_FIELDS
    write_csv(out_path / "cluster_review.csv", cluster_rows, cluster_fields)
    write_csv(out_path / "sample_review.csv", merged_samples, existing_fields)

    if write_work_dir:
        for name, target_rows, target_fields in (
            ("cluster_review.csv", cluster_rows, cluster_fields),
            ("sample_review.csv", merged_samples, existing_fields),
        ):
            dest = work_path / name
            backup = work_path / f"{name}.pre_probe.bak"
            if dest.is_file() and not backup.exists():
                shutil.copyfile(dest, backup)
            write_csv(dest, target_rows, target_fields)

    role_label_counts = Counter(f"{role}:{label}" for label, role in reviewed_by_index.values())
    summary = {
        "proposal_dir": str(prop_path),
        "work_dir": str(work_path),
        "output_dir": str(out_path),
        "wrote_work_dir": bool(write_work_dir),
        "reviewed_candidates": len(reviewed_by_index),
        "updated_existing_sample_rows": updated_existing,
        "appended_new_sample_rows": appended_new,
        "candidate_label_breakdown": dict(sorted(role_label_counts.items())),
        "before_decision_counts": dict(Counter(str(row["decision"]) for row in before_decisions)),
        "after_decision_counts": dict(Counter(str(row["decision"]) for row in after_decisions)),
    }
    write_json(out_path / "apply_summary.json", summary)
    return summary


_CLUSTER_PAGE = r"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>__TITLE__</title>
<style>
body{font:16px system-ui;color:#163342;margin:0;background:#f4f7f8}
header{position:sticky;top:0;background:white;padding:12px;line-height:2.5;border-bottom:1px solid #d8e2e4}
button{padding:7px 12px;margin:2px;border:1px solid #91a4ac;border-radius:5px;cursor:pointer;background:white}
.active{background:#12645b;color:white}button:disabled{cursor:not-allowed}img{display:block;width:100%}span{color:#176157}
</style>
<header><b id="status"></b> <button onclick="move(-1)">←</button><button onclick="move(1)">→</button>
<button onclick="save()">导出 cluster_review.csv</button> <span id="msg"></span><br>
<button data-v="keep">1 保留图传</button><button data-v="drop">2 剔除非图传</button>
<button data-v="mixed">3 混合簇</button><button data-v="quarantine">4 无法判断</button>
<button data-v="">0 待审</button>　混合或无法判断均隔离，后续由双探针精筛。点击图片查看原图。<div id="note"></div></header>
<a id="link" target="_blank"><img id="sheet" src="__FIRST__" alt="簇图加载失败，请检查同目录 cluster_review_sheets"></a>
<script>
const rows=__DATA__, key=__KEY__;
const answers={};
let i=0;
const el=id=>document.getElementById(id), buttons=document.querySelectorAll('[data-v]');
let cached={};
try{cached=JSON.parse(localStorage.getItem(key)||'{}')||{}}catch{el('msg').textContent='缓存不可用，请及时导出'}
for(const [id,,,initial,,locked] of rows){
 answers[id]=!locked&&['','keep','drop','mixed','quarantine'].includes(cached[id])?cached[id]:initial;
}
function show(){
 const [id,n,src,,note,locked]=rows[i], done=rows.filter(r=>answers[r[0]]).length;
 el('status').textContent='__PREFIX__ / C'+String(id).padStart(2,'0')+' · '+n+' 张　'+(i+1)+' / '+rows.length+'　已审 '+done;
 el('note').textContent=(locked?'整簇结论已锁定，仅允许逐样本覆写。 ':'')+note;
 el('sheet').src=el('link').href=src;
 buttons.forEach(b=>{b.disabled=locked;b.classList.toggle('active',b.dataset.v===answers[id])});
}
function move(d){i=Math.max(0,Math.min(rows.length-1,i+d));show();window.scrollTo(0,0)}
function choose(v){
 if(rows[i][5])return;
 answers[rows[i][0]]=v;
 try{localStorage.setItem(key,JSON.stringify(answers))}catch{el('msg').textContent='缓存不可用，请及时导出'}
 move(v?1:0)
}
buttons.forEach(b=>b.onclick=()=>choose(b.dataset.v));
document.onkeydown=e=>{
 if(e.repeat||e.ctrlKey||e.metaKey||e.altKey)return;
 if(e.key==='ArrowRight'||e.key==='ArrowLeft')move(e.key==='ArrowRight'?1:-1);
 if(/^[0-4]$/.test(e.key))choose(['','keep','drop','mixed','quarantine'][+e.key]);
};
function save(){
 const lines=['cluster_id,cluster_size,sheet_path,decision,confirmed,mixed,review_note'];
 for(const [id,n,path,initial,note,locked] of rows){
  const v=locked?initial:answers[id];
  const quotedNote='"'+note.replace(/"/g,'""')+'"';
  lines.push([id,n,path,!v||v==='mixed'?'quarantine':v,!!v,v==='mixed',quotedNote].join(','));
 }
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([lines.join('\r\n')],{type:'text/csv'}));
 a.download='cluster_review.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
show();
</script></html>"""


_CANDIDATE_PAGE = r"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:20px;max-width:1320px;background:#f3f6f7;color:#163342;font:16px/1.6 system-ui}
header,nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}h1{font-size:21px;margin:0 auto 0 0}
main{display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:16px;margin-top:16px}
section,aside{background:white;border:1px solid #d8e2e4;border-radius:12px;padding:16px}
img{display:block;width:100%;max-height:75vh;object-fit:contain}
button,textarea{font:inherit;color:inherit;padding:6px 12px;background:white;border:1px solid #b5c7ce;border-radius:7px}
button{cursor:pointer}button:disabled{opacity:.4}button:hover{border-color:#006e63}
button[aria-pressed=true],#save{color:white;background:#006e63}#choices button{display:block;text-align:left;width:100%;margin:8px 0}
textarea,progress{width:100%;accent-color:#006e63}small{display:block;color:#506977}#warning{color:#ad361f}
@media(max-width:850px){main{grid-template-columns:1fr}}
</style>
<header><h1>__TITLE__</h1>
<button id="load">导入 CSV</button><input type="file" hidden id="file" accept=".csv">
<button id="save">导出 candidate_review.csv</button></header>
<main><section><nav><button id="prev">← 上一张</button><button id="next">下一张 →</button>
<button id="pending">下一个未审</button><b id="position"></b></nav>
<img id="image" src="images/__FIRST__.png" alt="请检查同目录下的 images 文件夹">
<small>横轴为频率，纵轴为时间。按 1/2/3/0 键标注后自动前进，左右键翻页，回车跳至未审。</small></section>
<aside><b id="count"></b><progress id="bar"></progress>
<div id="choices"></div>
<label><small>备注（可选）</small><textarea id="notes" rows="2"></textarea></label>
<small>1 video：清晰可用图传（含受扰仍清晰）→ keep；2 other：非图传或不可用低质图传 → drop；3 uncertain：无法判断 → quarantine。</small>
<p id="warning" role="alert"></p></aside></main>
<script>
'use strict';
const ids=__IDS__, key='candidate-__KEY__', el=id=>document.getElementById(id);
const codes=['','video','other','uncertain'], names=['清除当前标注','video（保留可用图传）','other（剔除非图传/低质）','uncertain（无法判断/隔离）'];
let state=ids.map(()=>({label:'',notes:''})), pos=0;
try{const s=JSON.parse(localStorage.getItem(key));if(Array.isArray(s)&&s.length===ids.length)state=s}catch{el('warning').textContent='缓存不可用，请及时导出'}
function persist(){try{localStorage.setItem(key,JSON.stringify(state))}catch{el('warning').textContent='缓存不可用，请及时导出'}}
function show(i){
 pos=Math.max(0,Math.min(i,ids.length-1));
 el('image').src='images/'+ids[pos]+'.png';
 el('position').textContent=(pos+1)+' / '+ids.length+' · '+ids[pos];
 el('notes').value=state[pos].notes||'';
 const done=state.filter(r=>r.label).length;
 el('count').textContent=(done===ids.length?'已完成，请导出 ':'已审 ')+done+' / '+ids.length;
 el('bar').value=done/ids.length;
 el('prev').disabled=pos===0;el('next').disabled=pos===ids.length-1;el('pending').disabled=done===ids.length;
 for(const b of el('choices').children)b.setAttribute('aria-pressed',String(b.dataset.code===state[pos].label));
}
function mark(n){state[pos].label=codes[n];persist();show(pos+(n?1:0))}
for(const n of [1,2,3,0]){
 const b=document.createElement('button');b.dataset.code=codes[n];b.textContent=n+'　'+names[n];
 b.onclick=()=>mark(n);el('choices').append(b);
}
el('notes').oninput=()=>{state[pos].notes=el('notes').value;persist()};
el('prev').onclick=()=>show(pos-1);el('next').onclick=()=>show(pos+1);
el('pending').onclick=()=>{const i=state.findIndex((r,k)=>k>pos&&!r.label);show(i>=0?i:state.findIndex(r=>!r.label))};
document.onkeydown=e=>{
 if(e.repeat||e.altKey||e.metaKey||e.ctrlKey||document.activeElement===el('notes'))return;
 if(/^[0-3]$/.test(e.key))mark(+e.key);
 else if(e.key==='ArrowRight')show(pos+1);
 else if(e.key==='ArrowLeft')show(pos-1);
 else if(e.key==='Enter'){e.preventDefault();el('pending').click()}
};
function esc(v){return /[",\r\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v}
el('save').onclick=()=>{
 const lines=['blind_id,manual_label,notes',...ids.map((id,i)=>[id,state[i].label,esc(state[i].notes||'')].join(','))];
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([lines.join('\r\n')],{type:'text/csv'}));
 a.download='candidate_review.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
};
el('load').onclick=()=>el('file').click();
el('file').onchange=async e=>{
 const f=e.target.files[0];if(!f)return;
 const text=(await f.text()).replace(/^\uFEFF/,'').trim().split(/\r?\n/);
 const head=text.shift().split(',');
 const bi=head.indexOf('blind_id'),li=head.indexOf('manual_label'),ni=head.indexOf('notes');
 if(bi<0||li<0){el('warning').textContent='CSV 缺少 blind_id 或 manual_label 列';return}
 const byId=Object.fromEntries(ids.map((id,k)=>[id,k]));
 for(const line of text){
  const parts=line.split(',');const k=byId[parts[bi]];
  if(k!==undefined&&codes.includes(parts[li]||'')){state[k]={label:parts[li]||'',notes:ni>=0?parts.slice(ni).join(','):''}}
 }
 persist();show(pos);el('warning').textContent='已导入 '+f.name;
};
show();
</script></html>"""
