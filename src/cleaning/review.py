"""DeepCluster 的样本身份、内容指纹与开发审核材料。"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import time
from typing import TYPE_CHECKING

import numpy as np

from src.cleaning.manifest import (
    MANUAL_LABELS,
    SOURCE_IDENTITY_FIELDS,
    parse_manual_label,
    parse_review_boolean,
)
from src.utils.files import H5FileHandleCache, compute_file_sha256, read_csv_records, write_csv
from src.utils.plot import ClusterReviewSheetPlotter, StftReviewPlotter, quantize_stft_review_indices

if TYPE_CHECKING:
    from logging import Logger

    from src.data.h5_index import H5Sample

PREPROCESSING = {"input_size": 256, "clip_range": [-5.0, 5.0], "scale_divisor": 5.0}
SHEET_ROLES = ClusterReviewSheetPlotter.ROLES
SHEET_COLS = ClusterReviewSheetPlotter.COLS
_MAX_IO_WORKERS = 8


def stft_sample_to_identity(sample: H5Sample) -> dict[str, str | int]:
    """提取用于审核复用和数据指纹的来源身份。"""
    return {
        "source_file": Path(sample.path).name,
        "source_row_idx": sample.row_idx,
        "original_label": sample.label,
        "rf_channel": sample.rf_channel,
        "source_sample_idx": sample.source_sample_idx,
    }


def source_identity_to_key(row: Mapping[str, object]) -> tuple[str, ...]:
    """将含五项来源身份字段的记录转为字符串元组键。"""
    return tuple(str(row[field]) for field in SOURCE_IDENTITY_FIELDS)


def hash_json_payload(payload: object) -> str:
    """对 JSON 可序列化对象做规范化 SHA-256 哈希。"""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def make_review_id(prefix: str, key: Sequence[str]) -> str:
    """由来源身份元组派生稳定的短审核 ID（前缀 + 16 位十六进制哈希）。"""
    return prefix + hashlib.sha256(json.dumps(tuple(key)).encode("utf-8")).hexdigest()[:16]


def validate_sample_review_row(row: Mapping[str, object], *, context: str = "") -> tuple[str, bool]:
    """校验逐样本审核记录，返回归一化后的 (manual_label, confirmed)。"""
    if "decision" in row:
        raise ValueError("Legacy sample_review decision field; remove it and manually convert to manual_label/confirmed")
    label = parse_manual_label(row.get("manual_label", ""), context=context)
    confirmed = parse_review_boolean(row.get("confirmed", ""), "confirmed")
    if confirmed and not label:
        raise ValueError(f"Confirmed sample requires manual_label{f': {context}' if context else ''}")
    return label, confirmed


def compute_dataset_fingerprint(
    samples: Sequence[H5Sample],
    logger: Logger | None = None,
    *,
    input_size: tuple[int, int] = (256, 256),
) -> tuple[str, dict[str, object]]:
    """计算源文件内容、有序样本身份与预处理配置的联合 SHA-256 指纹。"""
    unique_paths = sorted({sample.path for sample in samples})
    start = time.perf_counter()
    if logger is not None:
        logger.info("Fingerprinting %d source H5 files...", len(unique_paths))

    workers = min(_MAX_IO_WORKERS, max(1, os.cpu_count() or 1), max(1, len(unique_paths)))
    if workers > 1 and len(unique_paths) > 1:
        # file_digest 在 C 层释放 GIL，多线程可同时并行 SHA-256 与磁盘 I/O。
        with ThreadPoolExecutor(max_workers=workers) as pool:
            digests = list(pool.map(compute_file_sha256, unique_paths))
    else:
        digests = [compute_file_sha256(path) for path in unique_paths]

    files = [
        {"source_file": Path(filename).name, "sha256": digest}
        for filename, digest in zip(unique_paths, digests)
    ]
    if logger is not None:
        logger.info("Fingerprinted %d source H5 files in %.2fs", len(unique_paths), time.perf_counter() - start)
    # 历史 256×256 指纹使用整数 256，只有其他尺寸写入 [频率, 时间]。
    preprocessing = PREPROCESSING.copy()
    if input_size != (256, 256):
        preprocessing["input_size"] = list(input_size)
    payload = {
        "files": files,
        "samples": [stft_sample_to_identity(sample) for sample in samples],
        "preprocessing": preprocessing,
    }
    return hash_json_payload(payload), payload


def save_cluster_review_sheet(
    cluster_id: int,
    cluster_size: int,
    cluster_distances: np.ndarray,
    role_samples: Mapping[str, Sequence[tuple[np.ndarray, str, float]]],
    output_path: Path,
) -> None:
    """将单个簇的 center/boundary/random 代表样本拼为 3x4 盲审总览图。"""
    with ClusterReviewSheetPlotter() as plotter:
        plotter.save(cluster_id, cluster_size, cluster_distances, role_samples, output_path)


def validate_review_fingerprint(work_dir: Path, fingerprint: str, *, required: bool = True) -> bool:
    """显式复用时要求指纹一致，同目录自动复用时允许跳过缺失或不匹配的报告。"""
    report_path = work_dir / "training_report.json"
    if not report_path.exists():
        if required:
            raise FileNotFoundError(f"Missing review training report: {report_path}")
        return False
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("dataset_fingerprint") != fingerprint:
        if required:
            raise ValueError("Cannot reuse reviews from a different dataset fingerprint")
        return False
    return True


def _load_previous_reviews(work_dir: Path, fingerprint: str, *, required: bool = False) -> list[dict[str, str]]:
    """按数据指纹读取可复用的历史开发样本审核记录。"""
    if not validate_review_fingerprint(work_dir, fingerprint, required=required):
        return []
    return read_csv_records(work_dir / "sample_review.csv", optional=True)


def _group_indices_by_cluster(labels: np.ndarray) -> dict[int, np.ndarray]:
    """单次遍历按簇号分组样本下标，保持每簇内原下标升序。"""
    order = np.argsort(labels, kind="stable")
    sorted_labels = labels[order]
    unique_clusters, split_idx = np.unique(sorted_labels, return_index=True)
    groups = np.split(order.astype(np.int64, copy=False), split_idx[1:])
    return {int(cid): group for cid, group in zip(unique_clusters, groups)}


def _select_review_samples(
    labels: np.ndarray,
    distances: np.ndarray,
    identities: Mapping[tuple[str, ...], int],
    old_samples: Mapping[tuple[str, ...], Mapping[str, str]],
    *,
    seed: int,
    cluster_indices: Mapping[int, np.ndarray] | None = None,
) -> list[tuple[int, str]]:
    """选择每簇 center/boundary/random 代表样本，并保留已标注的历史审核样本。"""
    rng = np.random.default_rng(seed)
    selections: list[tuple[int, str]] = []
    by_cluster = _group_indices_by_cluster(labels) if cluster_indices is None else cluster_indices
    for cluster_id in sorted(by_cluster):
        candidates = by_cluster[cluster_id]
        available = set(candidates.tolist())
        for role, order in (
            ("center", candidates[np.argsort(distances[candidates], kind="stable")]),
            ("boundary", candidates[np.argsort(-distances[candidates], kind="stable")]),
        ):
            chosen = [int(idx) for idx in order if int(idx) in available][:SHEET_COLS]
            selections.extend((idx, role) for idx in chosen)
            available.difference_update(chosen)
        selections.extend((int(idx), "random") for idx in rng.permutation(sorted(available))[:SHEET_COLS])
    development = {idx for idx, _ in selections}
    # 跨目录对照也重新生成旧样本图片，避免复用路径失效。
    for key, previous in old_samples.items():
        idx = identities[key]
        if idx not in development and previous.get("manual_label", ""):
            selections.append((idx, "previous_review"))
    return selections


def _quantize_and_save_single_review(
    plotter: StftReviewPlotter,
    raw_stft: np.ndarray,
    save_path: Path,
    display_id: str,
) -> tuple[np.ndarray, tuple[int, int]]:
    """在工作线程完成单图量化与保存，并返回复用的 uint8 索引与原始 STFT 形状。"""
    idx = quantize_stft_review_indices(raw_stft)
    plotter.save_indices(idx, save_path, title=display_id)
    return idx, (int(raw_stft.shape[0]), int(raw_stft.shape[1]))


@dataclass
class ReviewResult:
    """审核使用全量结果，含未参与 KMeans 拟合的人工排除簇。"""

    features: np.ndarray
    assignments: np.ndarray
    distances: np.ndarray


def write_deepcluster_review(
    work_dir: str | Path,
    samples: Sequence[H5Sample],
    result: ReviewResult,
    *,
    fingerprint: str,
    seed: int = 42,
    reuse_review_dir: str | Path | None = None,
    previous_samples: list[dict[str, str]] | None = None,
    preset_cluster_reviews: Mapping[int, Mapping[str, str]] | None = None,
) -> dict[str, object]:
    """生成簇与样本开发复核材料，复用逐样本审核并重置整簇处置确认（可为指定簇预填处置）。"""
    work_dir = Path(work_dir)
    review_dir = Path(reuse_review_dir).expanduser() if reuse_review_dir is not None else work_dir
    if previous_samples is None:
        previous_samples = _load_previous_reviews(review_dir, fingerprint, required=reuse_review_dir is not None)

    identities = {source_identity_to_key(stft_sample_to_identity(s)): i for i, s in enumerate(samples)}
    old_samples = {source_identity_to_key(row): row for row in previous_samples}
    if len(old_samples) != len(previous_samples):
        raise ValueError("Previous reviews contain duplicate sample identities")
    if any(key not in identities for key in old_samples):
        raise ValueError("Previous review identities do not match the dataset fingerprint")
    for row in previous_samples:
        row["manual_label"], _ = validate_sample_review_row(row)

    labels = np.asarray(result.assignments)
    distances = np.asarray(result.distances, dtype=np.float64)
    assignments = [
        {
            "sample_index": idx,
            **stft_sample_to_identity(sample),
            "source_path": sample.path,
            "cluster_id": int(labels[idx]),
            "centroid_distance": float(distances[idx]),
        }
        for idx, sample in enumerate(samples)
    ]
    cluster_indices = _group_indices_by_cluster(labels)
    selections = _select_review_samples(
        labels, distances, identities, old_samples, seed=seed, cluster_indices=cluster_indices,
    )

    review_fields = ("display_id", "review_id", "image_path", "review_role", *assignments[0], "manual_label")
    development_rows = []
    counts = Counter(int(label) for label in labels)
    (work_dir / "deepcluster_review_images").mkdir(parents=True, exist_ok=True)
    sheet_dir = work_dir / "cluster_review_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    # 清理旧拼图，避免同目录重跑后残留过时簇号或簇大小文件。
    for stale_sheet in sheet_dir.glob("cluster_*.png"):
        stale_sheet.unlink()

    # 先按原顺序确定所有审核编号与 CSV 记录，再按簇单次读盘并行渲染单图和拼图。
    cluster_tasks: dict[int, dict[str, list[tuple[H5Sample, Path, str, float]]]] = {
        cid: defaultdict(list) for cid in sorted(counts)
    }
    extra_tasks: list[tuple[H5Sample, Path, str]] = []
    for number, (idx, role) in enumerate(selections, start=1):
        assignment = assignments[idx]
        key = source_identity_to_key(assignment)
        review_id = make_review_id("D", key)
        display_id = f"S{number:06d}"
        image_path = Path("deepcluster_review_images") / f"{display_id}_{review_id}.png"
        sample = samples[idx]
        if role in SHEET_ROLES:
            cluster_tasks[int(assignment["cluster_id"])][role].append(
                (sample, work_dir / image_path, display_id, float(assignment["centroid_distance"]))
            )
        else:
            extra_tasks.append((sample, work_dir / image_path, display_id))
        previous = old_samples.get(key, {})
        development_rows.append({
            "display_id": display_id,
            "review_id": review_id,
            "image_path": image_path.as_posix(),
            "review_role": role,
            **assignment,
            "manual_label": previous.get("manual_label", ""),
            "confirmed": previous.get("confirmed", "false"),
        })

    sheet_paths: dict[int, str] = {}
    render_workers = min(_MAX_IO_WORKERS, max(1, os.cpu_count() or 1))
    max_pending_sheets = render_workers * 2
    pending_sheets: deque[Future[None]] = deque()
    # 主线程统一读 H5（避免 h5py 并发锁争用且限制句柄上限防 EMFILE），
    # 线程池并行执行 NumPy 量化 + PIL 缩放 + PNG 压缩（均释放 GIL）。
    with (
        H5FileHandleCache(rdcc_nbytes=0, max_files=64) as h5_cache,
        StftReviewPlotter() as plotter,
        ClusterReviewSheetPlotter() as sheet_plotter,
        ThreadPoolExecutor(max_workers=render_workers) as pool,
    ):
        for cluster_id in sorted(counts):
            cluster_size = counts[cluster_id]
            sheet_rel = Path("cluster_review_sheets") / f"cluster_{cluster_id:02d}_n{cluster_size}.png"
            role_futures: dict[str, list[tuple[Future[tuple[np.ndarray, tuple[int, int]]], str, float]]] = {}
            for role in SHEET_ROLES:
                items = cluster_tasks[cluster_id].get(role, ())
                futures_for_role = []
                for sample, save_path, display_id, distance in items:
                    raw = h5_cache.get(sample.path)["stft"][sample.row_idx, 0]
                    fut = pool.submit(_quantize_and_save_single_review, plotter, raw, save_path, display_id)
                    futures_for_role.append((fut, display_id, distance))
                role_futures[role] = futures_for_role

            # 等待本簇 <=12 张单图完成量化，直接复用其 uint8 索引拼装 3x4 簇总览图。
            slots: list[tuple[np.ndarray, str, float] | None] = []
            slot_shapes: list[tuple[int, int] | None] = []
            for role in SHEET_ROLES:
                role_items = role_futures[role][:SHEET_COLS]
                for fut, display_id, distance in role_items:
                    idx_arr, orig_shape = fut.result()
                    slots.append((idx_arr, display_id, distance))
                    slot_shapes.append(orig_shape)
                for fut, _, _ in role_futures[role][SHEET_COLS:]:
                    fut.result()
                pad = SHEET_COLS - len(role_items)
                slots.extend([None] * pad)
                slot_shapes.extend([None] * pad)

            # 若新簇尺寸变化需要重建静态底图，先排空在途拼图任务确保底图只读安全。
            if sheet_plotter.needs_layout_rebuild(slot_shapes):
                while pending_sheets:
                    pending_sheets.popleft().result()
            has_samples = sheet_plotter.ensure_layout(slot_shapes)
            cluster_distances = distances[cluster_indices[cluster_id]]
            pending_sheets.append(
                pool.submit(
                    sheet_plotter.save_prequantized,
                    cluster_id, cluster_size, cluster_distances, slots, has_samples, work_dir / sheet_rel,
                )
            )
            while len(pending_sheets) >= max_pending_sheets:
                pending_sheets.popleft().result()
            sheet_paths[cluster_id] = sheet_rel.as_posix()

        # 复用历史样本的额外单图同样用有界队列并行渲染。
        pending_extra: deque[Future[None]] = deque()
        for sample, save_path, display_id in extra_tasks:
            raw = h5_cache.get(sample.path)["stft"][sample.row_idx, 0]
            pending_extra.append(pool.submit(plotter.save, raw, save_path, title=display_id))
            while len(pending_extra) >= max_pending_sheets:
                pending_extra.popleft().result()

        while pending_sheets:
            pending_sheets.popleft().result()
        while pending_extra:
            pending_extra.popleft().result()

    presets = preset_cluster_reviews or {}
    clusters = []
    for cid in sorted(counts):
        preset = presets.get(cid, {})
        clusters.append({
            "cluster_id": cid,
            "cluster_size": counts[cid],
            "sheet_path": sheet_paths[cid],
            "decision": preset.get("decision", "quarantine"),
            "confirmed": preset.get("confirmed", "false"),
            "mixed": preset.get("mixed", "false"),
            "review_note": preset.get("review_note", ""),
        })
    write_csv(work_dir / "deepcluster_assignments.csv", assignments, assignments[0])
    write_csv(work_dir / "cluster_review.csv", clusters, clusters[0])
    write_csv(work_dir / "sample_review.csv", development_rows, (*review_fields, "confirmed"))
    return {
        "development_count": len(development_rows),
        "cluster_sheet_count": len(sheet_paths),
        "manual_labels": list(MANUAL_LABELS),
        "sample_review_reused": bool(previous_samples),
        "boundary_selection": "largest_assigned_centroid_distance",
    }
