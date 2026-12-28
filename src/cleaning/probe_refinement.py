"""DeepCluster 混合簇逐审和可选的双探针误删保护。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import csv
import json
from pathlib import Path
from random import Random
import shutil

import numpy as np
import torch

from src.cleaning.dataset import preload_pooled_stft, scan_clean_stft_h5
from src.cleaning.export import resolve_deepcluster_decisions
from src.cleaning.manifest import MANUAL_LABEL_SET, SOURCE_IDENTITY_FIELDS, parse_review_boolean, validate_separate_dirs
from src.cleaning.review import (
    compute_dataset_fingerprint, hash_json_payload, iter_file_sha256, make_review_id, source_identity_to_key,
    stft_sample_to_identity, validate_sample_review_row,
)
from src.cleaning.signal_band_probe import fit_band_probe
from src.cleaning.signal_features import load_model
from src.cleaning.signal_images import render_signal_images
from src.cleaning.signal_review_html import write_review_html
from src.models import StftCNN
from src.utils.files import compute_file_sha256, temporary_output, write_csv, write_json

PROBE_CLASSES = ("P1", "P2", "N1")
REVIEW_STEMS = ("cluster_review", "sample_review")
# CUDA 实机验收前保留逐批回传，独立测试时才开启整块回传。
_BATCH_CUDA_PROBE_TRANSFERS = False


def _read_csv_strict(path: Path, required: Sequence[str] = ()) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Empty or duplicate CSV columns in {path}")
        if missing := set(required).difference(reader.fieldnames):
            raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Malformed CSV row in {path}")
    return rows


def _output_path(data_dir: Path, output_dir: str | Path) -> Path:
    path = Path(output_dir).expanduser().resolve()
    validate_separate_dirs(data_dir, path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {path}")
    return path


def _work_inputs(work: Path, expected: dict | None = None):
    """首轮只检查训练产物和分配顺序，只有显式启动误删保护才加载模型。"""
    hashes = {
        "model_sha256": compute_file_sha256(work / "deepcluster.pt"),
        "assignments_sha256": compute_file_sha256(work / "deepcluster_assignments.csv"),
        "training_report_sha256": compute_file_sha256(work / "training_report.json"),
    }
    rows = _read_csv_strict(work / "deepcluster_assignments.csv", ("sample_index", *SOURCE_IDENTITY_FIELDS, "cluster_id"))
    channels = {int(row["rf_channel"]) for row in rows}
    if channels not in ({0}, {1}):
        raise ValueError(f"Expected single-channel assignments in {work}")
    if any(int(row["sample_index"]) != i for i, row in enumerate(rows)):
        raise ValueError("Assignments must be ordered 0..N-1")
    hashes["rf_channel"] = channels.pop()
    if expected is not None and any(expected.get(k) != v for k, v in hashes.items()):
        raise ValueError("Work directory artifacts changed since proposal")
    return rows, hashes


def _verified_samples(work: Path, data: Path, rows, channel: int):
    """复用训练指纹中的有序身份和 H5 哈希，同时为缓存和盲号提供数据版本。"""
    labels = {int(r["original_label"]) for r in rows}
    lookup = {
        source_identity_to_key(stft_sample_to_identity(s)): s
        for s in scan_clean_stft_h5(data, labels=labels) if s.rf_channel == channel
    }
    try:
        samples = [lookup[source_identity_to_key(row)] for row in rows]
    except KeyError as exc:
        raise ValueError(f"Assignment sample not found in {data}: {exc}") from exc
    fingerprint, payload = compute_dataset_fingerprint(samples, input_size=(512, 512))
    report = json.loads((work / "training_report.json").read_text(encoding="utf-8"))
    if fingerprint != report["dataset_fingerprint"]:
        raise ValueError("Source H5 or sample identity fingerprint mismatch")
    return samples, fingerprint, {f["source_file"]: f["sha256"] for f in payload["files"]}


def _table_paths(directory: Path, suffix: str = "") -> dict[str, Path]:
    return {stem: directory / f"{stem}{suffix}.csv" for stem in REVIEW_STEMS}


def _hash_tables(paths):
    return {stem: compute_file_sha256(path) for stem, path in paths.items()}


def _new_proposal(stage, work, data, seed, artifacts, tables):
    # 工作目录和本轮输入可能不同。前者用于回写冲突检查，后者用于固定实际审核内容。
    targets = _table_paths(work)
    hashes = _hash_tables(targets)
    return {
        "stage": stage, "work_dir": str(work), "data_dir": str(data), "seed": seed, **artifacts,
        "work_sha256": hashes, "review_sha256": hashes if tables == targets else _hash_tables(tables),
        "review_sources": {k: str(v) for k, v in tables.items()},
    }


def _load_proposal(path: Path):
    proposal = json.loads((path / "proposal.json").read_text(encoding="utf-8"))
    if proposal.get("stage") not in ("mixed", "drop"):
        raise ValueError("Unsupported proposal. Start a new review with prepare-mixed")
    work, data = Path(proposal["work_dir"]), Path(proposal["data_dir"])
    assignments, artifacts = _work_inputs(work, proposal)
    snapshots = _table_paths(path, "_snapshot")
    if _hash_tables(snapshots) != proposal["review_sha256"]:
        raise ValueError("Review snapshot fingerprint mismatch")
    return proposal, work, data, assignments, artifacts, snapshots


def _write_proposal(output: Path, proposal: dict, decisions, candidates, files, *, scores=None):
    """混合簇和 Drop 使用同一种离线审核包。公开部分只包含盲号和图片。"""
    output.mkdir(parents=True)
    for stem, source in proposal["review_sources"].items():
        dest = output / f"{stem}_snapshot.csv"
        shutil.copyfile(source, dest)
        if compute_file_sha256(dest) != proposal["review_sha256"][stem]:
            raise ValueError(f"{source} changed while preparing review")
    proposal.update({
        "sample_count": len(decisions), "candidate_count": len(candidates),
        "base_decision_counts": dict(Counter(r["decision"] for r in decisions)),
        "candidate_by_cluster": dict(sorted(Counter(str(r["cluster_id"]) for r in candidates).items())),
    })
    if scores is not None:
        write_csv(output / "probe_scores.csv", scores, tuple(scores[0]))
        proposal["drop_protection_count"] = len(candidates)
    if candidates:
        seed, channel = proposal["seed"], proposal["rf_channel"]
        rows = [dict(r) for r in candidates]
        Random(seed).shuffle(rows)
        hashes = {name: files[name] for name in sorted({r["source_file"] for r in rows})}
        for row in rows:
            row["blind_id"] = make_review_id("C", [str(seed), hashes[row["source_file"]], *source_identity_to_key(row)])
        pack = output / "candidate_review"
        public, private = pack / "public", pack / "private"
        write_json(private / "files.json", hashes)
        write_csv(private / "mapping.csv", rows, tuple(rows[0]))
        proposal["mapping_sha256"] = compute_file_sha256(private / "mapping.csv")
        ids = [r["blind_id"] for r in rows]
        write_csv(public / "labels.csv", [{"blind_id": bid} for bid in ids], ("blind_id", "manual_label", "notes"))
        render_signal_images(Path(proposal["data_dir"]), public, rows, expected_rf_channel=channel)
        write_review_html(public, ids, rf_channel=channel)
    write_json(output / "proposal.json", proposal)
    return proposal


def prepare_mixed(
    *, work_dir: str | Path, data_dir: str | Path, output_dir: str | Path,
    cluster_review_path: str | Path | None = None, seed: int = 42,
) -> dict[str, object]:
    """全量列出混合簇中尚无单样本确认的记录，不筛选其他隔离样本。"""
    work, data = Path(work_dir).expanduser().resolve(), Path(data_dir).expanduser().resolve()
    output = _output_path(data, output_dir)
    assignments, artifacts = _work_inputs(work)
    tables = _table_paths(work)
    if cluster_review_path is not None:
        tables["cluster_review"] = Path(cluster_review_path).expanduser().resolve()
    proposal = _new_proposal("mixed", work, data, seed, artifacts, tables)
    clusters, samples = map(_read_csv_strict, tables.values())
    decisions = resolve_deepcluster_decisions(assignments, clusters, samples)
    if not any(parse_review_boolean(r.get(key, ""), key) for r in clusters for key in ("confirmed", "mixed")):
        raise ValueError("No confirmed clusters. Finish cluster review before prepare-mixed")
    # sample_reviewed 也包含未确认的拼图代表，只有已确认的单样本才应跳过。
    candidates = [dict(assignments[row["sample_index"]], candidate_role="mixed")
                  for row in decisions if row["decision_reason"] == "mixed_cluster"]
    _, _, files = _verified_samples(work, data, assignments, artifacts["rf_channel"])
    return _write_proposal(output, proposal, decisions, candidates, files)


def _probe_transfer_buffer(device: str, rows: int) -> torch.Tensor | None:
    if _BATCH_CUDA_PROBE_TRANSFERS and torch.device(device).type == "cuda":
        return torch.empty((2, rows, 128, 8), dtype=torch.float32, device=device)
    return None


def _load_or_extract_band_features(
    model: StftCNN, samples, cache_path: Path, fingerprint: str, device: str, batch_size: int, chunk_size: int,
) -> tuple[str, np.ndarray, np.ndarray]:
    """冻结 D2_D3 v1 骨干，提取或复用全量样本的 F4 与调制子带（F3_gain 优先，回退 F3）。"""
    if not model.use_modulation:
        raise ValueError("Dual probes require a model with use_modulation=True")
    mod_layer = "F3_gain" if (model.periodicity_alpha > 0 and model.periodicity_target == "modulation") else "F3"
    shape = (len(samples), 128, 8)
    if cache_path.is_file():
        with np.load(cache_path) as saved:
            if saved["fingerprint"].item() != fingerprint or saved["mod_layer"].item() != mod_layer:
                raise ValueError(f"Feature cache fingerprint mismatch: {cache_path}")
            f4, mod = saved["F4"], saved["mod"]
            if f4.shape != shape or mod.shape != shape:
                raise ValueError(f"Feature cache shape mismatch: {cache_path}")
            return mod_layer, f4, mod

    model.to(device)
    # 两路子带都是 [N, 128, 8]。按前向顺序直接写入，避免暂存所有批次再拼接。
    f4_all = np.empty(shape, dtype=np.float32)
    mod_all = np.empty_like(f4_all)
    offset = 0

    def capture(_module, args, output):
        nonlocal offset
        end = offset + len(output)
        # D2_D3 v1 的融合输入后半段是已应用增益的调制子带。
        mod = args[0].chunk(2, dim=1)[1]
        if buffer is None:
            f4_all[offset:end] = output.cpu().numpy()
            mod_all[offset:end] = mod.cpu().numpy()
        else:
            # hook 使用全局样本偏移，设备缓冲区只覆盖当前块。
            rows = slice(offset - start, end - start)
            buffer[0, rows].copy_(output)
            buffer[1, rows].copy_(mod)
        offset = end

    with torch.inference_mode(), model.mil_head.fusion.register_forward_hook(capture):
        for start in range(0, len(samples), chunk_size):
            tensor = preload_pooled_stft(samples[start : start + chunk_size], output_size=512, num_workers=1)
            buffer = _probe_transfer_buffer(device, len(tensor))
            for batch in tensor.split(batch_size):
                model(batch.to(device))
            if buffer is not None:
                if offset != start + len(tensor):
                    raise ValueError(f"Expected {start + len(tensor)} probe features, got {offset}")
                f4_all[start:offset], mod_all[start:offset] = buffer.cpu().numpy()
            # batch 是整块张量的视图，下一块预加载前一并释放。
            del batch, tensor, buffer
    if offset != len(samples):
        raise ValueError(f"Expected {len(samples)} probe features, got {offset}")

    with cache_path.open("xb") as stream:
        np.savez(stream, fingerprint=fingerprint, mod_layer=mod_layer, F4=f4_all, mod=mod_all)
    return mod_layer, f4_all, mod_all


def _load_probe_labels(
    path: Path | None, decisions: Sequence[Mapping[str, object]], rf_channel: int,
) -> list[dict[str, object]]:
    """默认只复用已确认的开发审核标签。外部 usable.csv 独立提供训练与测试划分。"""
    if path is None:
        # P1/N1 仅作二分类编码，普通审核没有 Wi-Fi 细分类或独立测试划分。
        classes = {"video": "P1", "other": "N1"}
        return [
            {"sample_index": row["sample_index"], "split": "train", "signal_class": classes[row["manual_label"]]}
            for row in decisions
            if row["decision_reason"] == "confirmed_sample_override" and row["manual_label"] in classes
        ]

    rows = _read_csv_strict(path, (*SOURCE_IDENTITY_FIELDS, "signal_class", "split"))
    by_identity = {source_identity_to_key(row): row["sample_index"] for row in decisions}
    usable = []
    for row in rows:
        if int(row["rf_channel"]) != rf_channel:
            raise ValueError(f"Probe label rf_channel mismatch: expected {rf_channel}, got {row['rf_channel']}")
        cls, split = row["signal_class"].strip(), row["split"].strip()
        if cls not in (*PROBE_CLASSES, "N2", "U"):
            raise ValueError(f"Invalid signal_class in probe labels: {cls!r}")
        if cls == "U" or split not in ("train", "test"):
            continue
        key = source_identity_to_key(row)
        idx = by_identity.pop(key, None)
        if idx is None:
            raise ValueError(f"Unknown or duplicate probe label sample: {key}")
        usable.append({"sample_index": idx, "split": split, "signal_class": "N1" if cls == "N2" else cls})
    return usable


def _eval_probe_metrics(rows, f4_hits: np.ndarray, mod_hits: np.ndarray, mod_layer: str) -> dict:
    """仅使用外部 test 标注，类别不全时不计算平衡准确率。"""
    test = [(r["sample_index"], r["signal_class"]) for r in rows if r["split"] == "test"]
    if not test:
        return {}
    totals = Counter(cls for _, cls in test)
    positives = totals["P1"] + totals["P2"]
    report = {}
    for name, hits in (("F4", f4_hits), (mod_layer, mod_hits), (f"F4_or_{mod_layer}", f4_hits | mod_hits)):
        found = Counter(cls for idx, cls in test if hits[idx])
        balanced = None
        if positives and totals["N1"]:
            recall = (found["P1"] + found["P2"]) / positives
            balanced = 0.5 * (recall + (1 - found["N1"] / totals["N1"]))
        report[name] = {
            "p1_hits": found["P1"], "p1_total": totals["P1"],
            "p2_hits": found["P2"], "p2_total": totals["P2"],
            "n1_false_positives": found["N1"], "n1_total": totals["N1"],
            "balanced_accuracy": balanced,
        }
    return report


def _score_drops(decisions, labels, features, f4_threshold, mod_threshold):
    """对全量样本评分，仅将双探针中任一命中的整簇剔除样本送审。"""
    mod_layer, f4_feats, mod_feats = features
    training = [row for row in labels if row["split"] == "train"]
    indices = np.asarray([row["sample_index"] for row in training], dtype=np.int64)

    def score(features, threshold):
        probe = fit_band_probe(features[indices], training)
        bands, scores = probe(features)
        return bands, scores, scores >= threshold

    f4_bands, f4_bags, f4_hits = score(f4_feats, f4_threshold)
    mod_bands, mod_bags, mod_hits = score(mod_feats, mod_threshold)
    metrics = {
        "mod_layer": mod_layer, "f4_threshold": f4_threshold, "mod_threshold": mod_threshold,
        "probe_train_count": len(training), "probe_test_count": len(labels) - len(training),
        "probe_test_metrics": _eval_probe_metrics(labels, f4_hits, mod_hits, mod_layer),
    }

    score_rows, candidates = [], []
    for i, base in enumerate(decisions):
        hits = (("F4", f4_hits[i]), (mod_layer, mod_hits[i]))
        joint_hit = f4_hits[i] or mod_hits[i]
        send = joint_hit and base["decision"] == "drop" and base["decision_reason"] == "confirmed_cluster"
        record = {
            **{field: base[field] for field in ("sample_index", *SOURCE_IDENTITY_FIELDS, "cluster_id")},
            "base_decision": base["decision"],
            "base_reason": base["decision_reason"],
            "f4_score": float(f4_bags[i]),
            "f4_top_band": int(f4_bands[i].argmax()),
            "mod_score": float(mod_bags[i]),
            "mod_top_band": int(mod_bands[i].argmax()),
            "mod_peak": float(mod_bands[i].max()),
            "joint_hit": int(joint_hit),
            "trigger_source": "+".join(name for name, hit in hits if hit),
            "candidate_role": "probe_drop_protection" if send else "",
        }
        score_rows.append(record)
        if send:
            candidates.append(record)
    return score_rows, candidates, metrics


def fit_and_propose(
    *,
    session_dir: str | Path,
    review_dir: str | Path | None = None,
    probe_labels_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    f4_threshold: float = 0.5,
    mod_threshold: float = 0.5,
    device: str = "cpu",
    batch_size: int = 8,
    chunk_size: int = 256,
    seed: int = 42,
) -> dict[str, object]:
    """显式开启误删保护，使用已合并的混合簇审核表进行评分和后续回写。"""
    if not (0 <= f4_threshold <= 1 and 0 <= mod_threshold <= 1):
        raise ValueError("Thresholds must be within [0, 1]")
    if batch_size <= 0 or chunk_size <= 0:
        raise ValueError("batch_size and chunk_size must be positive")
    session = Path(session_dir).expanduser().resolve()
    mixed, work, data, assignments, artifacts, snapshots = _load_proposal(session)
    if mixed["stage"] != "mixed":
        raise ValueError("--session-dir must point to a prepare-mixed directory")
    output = _output_path(data, output_dir or session / "proposal")
    applied = Path(review_dir).expanduser().resolve() if review_dir else session / "applied"
    if review_dir or applied.exists():
        tables = _table_paths(applied)
    elif not mixed["candidate_count"]:
        tables = snapshots
    else:
        raise ValueError("Apply mixed reviews first or provide --review-dir")

    proposal = _new_proposal("drop", work, data, seed, artifacts, tables)
    if proposal["work_sha256"] not in (mixed["work_sha256"], proposal["review_sha256"]):
        raise ValueError("Work directory review tables changed since prepare-mixed")
    clusters = _read_csv_strict(tables["cluster_review"])
    if clusters != _read_csv_strict(snapshots["cluster_review"]):
        raise ValueError("Cluster review changed since prepare-mixed")
    decisions = resolve_deepcluster_decisions(assignments, clusters, _read_csv_strict(tables["sample_review"]))
    if any(r["decision_reason"] == "mixed_cluster" for r in decisions):
        raise ValueError("Incomplete mixed review. Apply all mixed labels before fit-and-propose")
    for row in _read_csv_strict(snapshots["sample_review"]):
        label, confirmed = validate_sample_review_row(row)
        current = decisions[int(row["sample_index"])]
        if confirmed and (current["decision_reason"] != "confirmed_sample_override" or current["manual_label"] != label):
            raise ValueError(f"Previously confirmed sample changed: {row['sample_index']}")

    channel = artifacts["rf_channel"]
    path = Path(probe_labels_path).expanduser().resolve() if probe_labels_path is not None else None
    proposal["probe_label_source"] = "sample_review.csv" if path is None else "usable.csv"
    if path is not None:
        proposal["probe_labels_sha256"] = compute_file_sha256(path)
    labels = _load_probe_labels(path, decisions, channel)
    classes = {row["signal_class"] for row in labels if row["split"] == "train"}
    if "N1" not in classes or not classes.intersection(("P1", "P2")):
        raise ValueError("探针训练需要 video 和 other 两类已确认标签，请补标、提供 usable.csv 或跳过误删保护")

    samples, fingerprint, files = _verified_samples(work, data, assignments, channel)
    model = load_model(work / "deepcluster.pt", "cpu", expected_rf_channel=channel)
    features = _load_or_extract_band_features(
        model, samples, session / "band_features.npz", hash_json_payload([artifacts, fingerprint]),
        device, batch_size, chunk_size,
    )
    scores, candidates, metrics = _score_drops(decisions, labels, features, f4_threshold, mod_threshold)
    return _write_proposal(output, {**proposal, **metrics}, decisions, candidates, files, scores=scores)


def _reviewed_labels(path, proposal, review_csv, decisions, data):
    """拒绝缺失、重复、跨批次盲号和映射错位，不允许改写已确认的单样本。"""
    count = proposal["candidate_count"]
    if not count:
        if review_csv is not None:
            raise ValueError("Proposal has 0 candidates; omit --candidate-review")
        return {}
    if review_csv is None:
        raise ValueError(f"Proposal has {count} candidates; --candidate-review is required")
    private = path / "candidate_review" / "private"
    mapping = private / "mapping.csv"
    if compute_file_sha256(mapping) != proposal["mapping_sha256"]:
        raise ValueError("Candidate mapping fingerprint mismatch")
    rows = _read_csv_strict(mapping)
    by_blind = {r["blind_id"]: r for r in rows}
    if len(rows) != count or len(by_blind) != count:
        raise ValueError("Invalid candidate mapping size or duplicate blind_id")
    files = json.loads((private / "files.json").read_text(encoding="utf-8"))
    names = sorted({row["source_file"] for row in rows})
    if dict(zip(names, iter_file_sha256([data / name for name in names]))) != files:
        raise ValueError("Candidate H5 fingerprint mismatch")

    reviews = _read_csv_strict(Path(review_csv).expanduser(), ("blind_id", "manual_label"))
    labels = {}
    for review in reviews:
        bid, label = review["blind_id"].strip(), review["manual_label"].strip().lower()
        row = by_blind.pop(bid, None)
        if row is None:
            raise ValueError(f"Unknown or duplicate blind_id in candidate_review.csv: {bid}")
        if label not in MANUAL_LABEL_SET:
            raise ValueError(f"Missing or invalid manual_label for {bid}: {label!r}")
        idx = int(row["sample_index"])
        if idx in labels or not 0 <= idx < len(decisions):
            raise ValueError(f"Invalid candidate sample_index: {idx}")
        base = decisions[idx]
        eligible = (base["decision_reason"] == "mixed_cluster" if proposal["stage"] == "mixed"
                    else base["decision_reason"] == "confirmed_cluster" and base["decision"] == "drop")
        if (not eligible or source_identity_to_key(row) != source_identity_to_key(base)
                or int(row["cluster_id"]) != base["cluster_id"]):
            raise ValueError(f"Candidate identity or decision mismatch: {bid}")
        labels[idx] = label
    if by_blind:
        raise ValueError(f"Incomplete candidate review: got {len(labels)}/{count}")
    return labels


def apply_reviews(
    *,
    proposal_dir: str | Path,
    candidate_review_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    write_work_dir: bool = False,
) -> dict[str, object]:
    """统一合并两类审核包，只有显式回写时才修改原工作目录。"""
    path = Path(proposal_dir).expanduser().resolve()
    proposal, work, data, assignments, _, snapshots = _load_proposal(path)
    output = _output_path(data, output_dir or path / "applied")
    sources = {stem: Path(name) for stem, name in proposal["review_sources"].items()}
    if _hash_tables(sources) != proposal["review_sha256"]:
        raise ValueError("Review input changed since proposal")
    clusters = _read_csv_strict(snapshots["cluster_review"])
    samples = _read_csv_strict(snapshots["sample_review"], ("sample_index", "manual_label", "confirmed"))
    decisions = resolve_deepcluster_decisions(assignments, clusters, samples)
    labels = _reviewed_labels(path, proposal, candidate_review_path, decisions, data)
    role = "mixed" if proposal["stage"] == "mixed" else "probe_drop_protection"
    if samples:
        fields = list(samples[0])
    else:
        with snapshots["sample_review"].open(encoding="utf-8-sig", newline="") as stream:
            fields = next(csv.reader(stream))
    # 已有代表行只改标注，新增行按样本序号追加，延续当前 P 编号。
    by_index = {int(row["sample_index"]): row for row in samples}
    ids = [row.get("display_id", "") for row in samples]
    seq = max((int(k[1:]) for k in ids if k.startswith("P") and k[1:].isdecimal()), default=0)
    before_size = len(samples)
    for idx, label in sorted(labels.items()):
        if idx in by_index:
            by_index[idx].update(manual_label=label, confirmed="true")
        else:
            seq += 1
            row = assignments[idx]
            new = {**row, "display_id": f"P{seq:06d}", "review_id": make_review_id("P", source_identity_to_key(row)),
                   "image_path": "", "review_role": role, "manual_label": label, "confirmed": "true"}
            samples.append({key: new.get(key, "") for key in fields})
    merged = resolve_deepcluster_decisions(assignments, clusters, samples) if labels else decisions
    appended = len(samples) - before_size
    targets = _table_paths(work)
    if write_work_dir and _hash_tables(targets) != proposal["work_sha256"]:
        raise ValueError("Work directory review tables changed since proposal. Regenerate before writing")
    output.mkdir(parents=True)
    shutil.copyfile(snapshots["cluster_review"], output / "cluster_review.csv")
    if labels:
        write_csv(output / "sample_review.csv", samples, fields)
    else:
        shutil.copyfile(snapshots["sample_review"], output / "sample_review.csv")
    if write_work_dir:
        for dest in targets.values():
            backup = work / f"{dest.name}.pre_probe.bak"
            if not backup.exists():
                shutil.copyfile(dest, backup)
        for dest in targets.values():
            with temporary_output(dest) as tmp:
                shutil.copyfile(output / dest.name, tmp)
    summary = {
        "proposal_dir": str(path), "work_dir": str(work), "output_dir": str(output),
        "wrote_work_dir": write_work_dir, "reviewed_candidates": len(labels),
        "updated_existing_sample_rows": len(labels) - appended, "appended_new_sample_rows": appended,
        "candidate_label_breakdown": dict(Counter(f"{role}:{label}" for label in labels.values())),
        "before_decision_counts": dict(Counter(r["decision"] for r in decisions)),
        "after_decision_counts": dict(Counter(r["decision"] for r in merged)),
    }
    write_json(output / "apply_summary.json", summary)
    return summary
