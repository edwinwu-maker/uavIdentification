"""DeepCluster 的样本身份、内容指纹与开发审核材料。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.cleaning.manifest import (
    MANUAL_LABELS,
    SOURCE_IDENTITY_FIELDS,
    parse_manual_label,
    parse_review_boolean,
)
from src.utils.files import H5FileHandleCache, compute_file_sha256, read_csv_records, write_csv
from src.utils.plot import StftReviewPlotter, import_pyplot

if TYPE_CHECKING:
    from logging import Logger

    from src.data.h5_index import H5Sample
    from src.cleaning.clustering import DeepClusterResult

PREPROCESSING = {"input_size": 256, "clip_range": [-5.0, 5.0], "scale_divisor": 5.0}
SHEET_ROLES = ("center", "boundary", "random")
SHEET_COLS = 4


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
    files = []
    for filename in sorted({sample.path for sample in samples}):
        if logger is not None:
            logger.info("Fingerprinting source H5: %s", filename)
        files.append({"source_file": Path(filename).name, "sha256": compute_file_sha256(filename)})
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
    plt = import_pyplot(show=False)
    nrows = len(SHEET_ROLES)
    fig, axes = plt.subplots(nrows, SHEET_COLS, figsize=(16, 9), constrained_layout=True)
    try:
        last_image = None
        for row_idx, role in enumerate(SHEET_ROLES):
            items = role_samples.get(role, ())[:SHEET_COLS]
            for col_idx in range(SHEET_COLS):
                ax = axes[row_idx, col_idx]
                if col_idx >= len(items):
                    ax.axis("off")
                    continue
                stft, display_id, distance = items[col_idx]
                last_image = ax.imshow(
                    stft.T, origin="lower", aspect="auto", cmap="jet", vmin=-3.0, vmax=3.0,
                )
                ax.set_title(f"{display_id} | {role} | d={distance:.3f}", fontsize=9)
                if col_idx == 0:
                    ax.set_ylabel(f"{role}\nTime bin", fontsize=9)
                else:
                    ax.set_yticklabels([])
                if row_idx == nrows - 1:
                    ax.set_xlabel("Frequency bin", fontsize=9)
                else:
                    ax.set_xticklabels([])
        if last_image is not None:
            fig.colorbar(last_image, ax=axes, shrink=0.85, pad=0.01, label="Normalized power (z-score)")
        p50, p90 = np.percentile(cluster_distances, [50, 90])
        fig.suptitle(
            f"cluster_id={cluster_id} | size={cluster_size} | "
            f"dist p50={p50:.3f}, p90={p90:.3f}, max={float(np.max(cluster_distances)):.3f}",
            fontsize=12,
        )
        fig.savefig(output_path, dpi=120)
    finally:
        plt.close(fig)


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


def _select_review_samples(
    labels: np.ndarray,
    distances: np.ndarray,
    identities: Mapping[tuple[str, ...], int],
    old_samples: Mapping[tuple[str, ...], Mapping[str, str]],
    *,
    seed: int,
) -> list[tuple[int, str]]:
    """选择每簇 center/boundary/random 代表样本，并保留已标注的历史审核样本。"""
    rng = np.random.default_rng(seed)
    selections: list[tuple[int, str]] = []
    for cluster_id in sorted(set(labels.tolist())):
        candidates = np.flatnonzero(labels == cluster_id).astype(np.int64, copy=False)
        available = set(candidates.tolist())
        for role, order in (
            ("center", candidates[np.argsort(distances[candidates], kind="stable")]),
            ("boundary", candidates[np.argsort(-distances[candidates], kind="stable")]),
        ):
            chosen = [int(idx) for idx in order if int(idx) in available][:4]
            selections.extend((idx, role) for idx in chosen)
            available.difference_update(chosen)
        selections.extend((int(idx), "random") for idx in rng.permutation(sorted(available))[:4])
    development = {idx for idx, _ in selections}
    # 跨目录对照也重新生成旧样本图片，避免复用路径失效。
    for key, previous in old_samples.items():
        idx = identities[key]
        if idx not in development and previous.get("manual_label", ""):
            selections.append((idx, "previous_review"))
    return selections


def write_deepcluster_review(
    work_dir: str | Path,
    samples: Sequence[H5Sample],
    result: DeepClusterResult,
    *,
    fingerprint: str,
    seed: int = 42,
    reuse_review_dir: str | Path | None = None,
) -> dict[str, object]:
    """生成簇与样本开发复核材料，复用逐样本审核并重置整簇处置确认。"""
    work_dir = Path(work_dir)
    review_dir = Path(reuse_review_dir).expanduser() if reuse_review_dir is not None else work_dir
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
    selections = _select_review_samples(labels, distances, identities, old_samples, seed=seed)

    review_fields = ("display_id", "review_id", "image_path", "review_role", *assignments[0], "manual_label")
    development_rows = []
    counts = Counter(int(label) for label in labels)
    (work_dir / "deepcluster_review_images").mkdir(parents=True, exist_ok=True)
    sheet_dir = work_dir / "cluster_review_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    # 清理旧拼图，避免同目录重跑后残留过时簇号或簇大小文件。
    for stale_sheet in sheet_dir.glob("cluster_*.png"):
        stale_sheet.unlink()

    sheet_entries: dict[int, dict[str, list[tuple[H5Sample, str, float]]]] = {
        cid: defaultdict(list) for cid in sorted(counts)
    }
    sheet_paths: dict[int, str] = {}
    with H5FileHandleCache() as h5_cache, StftReviewPlotter() as plotter:
        for number, (idx, role) in enumerate(selections, start=1):
            assignment = assignments[idx]
            key = source_identity_to_key(assignment)
            review_id = make_review_id("D", key)
            display_id = f"S{number:06d}"
            image_path = Path("deepcluster_review_images") / f"{display_id}_{review_id}.png"
            sample = samples[idx]
            plotter.save(h5_cache.get(sample.path)["stft"][sample.row_idx, 0], work_dir / image_path, title=display_id)
            if role in SHEET_ROLES:
                sheet_entries[int(assignment["cluster_id"])][role].append(
                    (sample, display_id, float(assignment["centroid_distance"]))
                )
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

        # 按簇逐个读取 STFT 生成 3x4 拼图，保持单簇级峰值内存占用。
        for cluster_id in sorted(counts):
            cluster_size = counts[cluster_id]
            sheet_rel = Path("cluster_review_sheets") / f"cluster_{cluster_id:02d}_n{cluster_size}.png"
            role_samples = {
                role: [
                    (h5_cache.get(sample.path)["stft"][sample.row_idx, 0], display_id, distance)
                    for sample, display_id, distance in sheet_entries[cluster_id].get(role, ())
                ]
                for role in SHEET_ROLES
            }
            save_cluster_review_sheet(
                cluster_id, cluster_size, distances[labels == cluster_id], role_samples, work_dir / sheet_rel
            )
            sheet_paths[cluster_id] = sheet_rel.as_posix()

    clusters = [
        {
            "cluster_id": cid,
            "cluster_size": counts[cid],
            "sheet_path": sheet_paths[cid],
            "decision": "quarantine",
            "confirmed": "false",
            "mixed": "false",
            "review_note": "",
        }
        for cid in sorted(counts)
    ]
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
