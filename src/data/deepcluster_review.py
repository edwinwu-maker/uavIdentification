"""DeepCluster 的样本身份、内容指纹与开发审核材料。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from src.data.deepcluster_constants import MANUAL_LABELS, SOURCE_IDENTITY_FIELDS
from src.utils.files import compute_file_sha256, read_optional_csv_records, write_csv
from src.utils.plot import import_pyplot

if TYPE_CHECKING:
    from logging import Logger

    from src.data.stft_clustering import StftClusterSample
    from src.training.deepcluster import DeepClusterResult

IDENTITY_FIELDS = SOURCE_IDENTITY_FIELDS
PREPROCESSING = {"input_size": 256, "clip_range": [-5.0, 5.0], "scale_divisor": 5.0}
SHEET_ROLES = ("center", "boundary", "random")
SHEET_COLS = 4

def stft_sample_to_identity(sample: StftClusterSample) -> dict[str, str | int]:
    """提取用于审核复用和数据指纹的来源身份。"""
    
    return {"source_file": Path(sample.path).name,
            "source_row_idx": sample.row_idx,
            "original_label": sample.label,
            "rf_channel": sample.rf_channel,
            "source_sample_idx": sample.source_sample_idx}

def source_identity_to_key(row: Mapping[str, object]) -> tuple[str, ...]:
    """将含五项来源身份字段的记录转为字符串元组键，用于匹配审核记录。

    输入：身份字典或含额外字段的 CSV/聚类记录；输出按 IDENTITY_FIELDS 顺序排列，忽略额外字段。
    """
    return tuple(str(row[field]) for field in IDENTITY_FIELDS)

def compute_dataset_fingerprint(
    samples: Sequence[StftClusterSample],
    logger: Logger | None = None,
) -> tuple[str, dict[str, object]]:
    """计算源文件内容与有序样本身份的联合指纹，用于核验审核复用。

    输入：有序 StftClusterSample 序列 samples，以及可选的 logging.Logger。
    输出：(SHA-256 十六进制字符串, payload 字典)；payload 含文件哈希、样本身份和预处理参数。
    """
    files = []
    for filename in sorted({sample.path for sample in samples}):
        if logger is not None:
            logger.info("Fingerprinting source H5: %s", filename)
        files.append({"source_file": Path(filename).name, "sha256": compute_file_sha256(filename)})
    payload = {"files": files, "samples": [stft_sample_to_identity(sample) for sample in samples],
               "preprocessing": PREPROCESSING}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), payload

def save_stft_review_image(stft: np.ndarray, display_id: str, output_path: Path) -> None:
    """将单个 STFT 样本保存为仅显示审核编号的盲审 PNG，始终释放 Figure。

    输入：二维 STFT 数组 stft（np.ndarray）、显示编号 display_id（str）、目标路径 output_path（Path）。
    输出：返回 None；将转置后的 STFT 写入指定 PNG 文件。
    """
    plt = import_pyplot(show=False)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    try:
        image = ax.imshow(
            stft.T,
            origin="lower",
            aspect="auto",
            cmap="jet",
            vmin=-3.0,
            vmax=3.0,
        )
        ax.set_title(display_id)
        ax.set_xlabel("Frequency bin")
        ax.set_ylabel("Time bin")
        fig.colorbar(image, ax=ax, label="Normalized power (z-score)")
        fig.savefig(output_path, dpi=120)
    finally:
        plt.close(fig)


def save_cluster_review_sheet(
    cluster_id: int,
    cluster_size: int,
    cluster_distances: np.ndarray,
    role_samples: Mapping[str, Sequence[tuple[np.ndarray, str, float]]],
    output_path: Path,
) -> None:
    """将单个簇的 center/boundary/random 代表样本拼为 3x4 盲审总览图。

    总览图只显示簇编号、簇大小、质心距离分位数和样本 display_id，
    不显示原始类别或文件名，始终释放 Figure。
    """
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
                    stft.T,
                    origin="lower",
                    aspect="auto",
                    cmap="jet",
                    vmin=-3.0,
                    vmax=3.0,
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
        dmax = float(np.max(cluster_distances))
        fig.suptitle(
            f"cluster_id={cluster_id} | size={cluster_size} | "
            f"dist p50={p50:.3f}, p90={p90:.3f}, max={dmax:.3f}",
            fontsize=12,
        )
        fig.savefig(output_path, dpi=120)
    finally:
        plt.close(fig)

def load_previous_reviews(
    work_dir: Path,
    fingerprint: str,
    *,
    required: bool = False,
) -> list[dict[str, str]]:
    """按数据指纹读取可复用的开发样本审核记录。

    输入：历史目录 work_dir（Path）、当前数据指纹 fingerprint（str）和校验要求 required（bool）。
    输出：开发审核记录列表，记录为 CSV 字符串字典；缺失 sample_review.csv 时返回空列表。
    报告缺失或指纹不匹配时，required=True 抛错，否则返回空列表。
    """
    report_path = work_dir / "training_report.json"
    if not report_path.exists():
        if required:
            raise FileNotFoundError(f"Missing review training report: {report_path}")
        return []
    with report_path.open(encoding="utf-8") as source:
        report = json.load(source)
    if report.get("dataset_fingerprint") != fingerprint:
        if required:
            raise ValueError("Cannot reuse reviews from a different dataset fingerprint")
        return []
    return read_optional_csv_records(work_dir / "sample_review.csv")

def select_review_samples(
    samples: Sequence[StftClusterSample],
    labels: np.ndarray,
    distances: np.ndarray,
    identities: Mapping[tuple[str, ...], int],
    old_samples: Mapping[tuple[str, ...], Mapping[str, str]],
    *,
    seed: int,
) -> list[tuple[int, str]]:
    """选择簇中心、边界和随机开发样本，并保留已标注的历史审核样本。

    输入：有序 StftClusterSample 序列 samples、与其对齐的 (N,) 数组 labels/distances、
    身份元组到全局索引的映射 identities、以身份元组为键的历史 CSV 记录 old_samples，
    以及随机种子 seed。
    输出：开发选样列表 [(全局索引, 角色)]。
    仅计算索引；保留簇顺序、稳定排序和随机数消耗顺序。
    """
    rng = np.random.default_rng(seed)
    selections: list[tuple[int, str]] = []
    for cluster_id in sorted(set(labels.tolist())):
        candidates = np.flatnonzero(labels == cluster_id).astype(np.int64, copy=False)
        available = set(candidates.tolist())
        for role, order in (("center", candidates[np.argsort(distances[candidates], kind="stable")]),
                            ("boundary", candidates[np.argsort(-distances[candidates], kind="stable")])):
            # 边界使用到所属中心的远距离样本，作为人工审查的困难样本。
            chosen = [int(index) for index in order if int(index) in available][:4]
            selections.extend((index, role) for index in chosen)
            available.difference_update(chosen)
        random_indices = rng.permutation(sorted(available))[:4]
        selections.extend((int(index), "random") for index in random_indices)
    development = {index for index, _ in selections}
    # 跨目录对照也重新生成旧样本图片，避免复用的路径指向不存在的目标文件。
    for key, previous in old_samples.items():
        index = identities[key]
        if index not in development and previous.get("manual_label", ""):
            selections.append((index, "previous_review"))
    return selections

def write_deepcluster_review(
    work_dir: str | Path,
    samples: Sequence[StftClusterSample],
    result: DeepClusterResult,
    *,
    fingerprint: str,
    seed: int = 42,
    reuse_review_dir: str | Path | None = None,
) -> dict[str, object]:
    """生成簇与样本开发复核材料，保留逐样本审核并重置整簇处置确认。

    输入：工作目录 work_dir（str/Path）、有序 StftClusterSample 序列 samples、
    逐样本 assignments/distances 与 samples 对齐的 DeepClusterResult，以及数据指纹 fingerprint、
    随机种子 seed 和可选复用目录 reuse_review_dir（str/Path）。
    输出：dict[str, object]，含开发样本数、人工标签取值、复用状态与边界选样说明；
    同时写出 assignments、cluster_review、sample_review 三份 CSV 和开发复核 PNG。
    """
    work_dir = Path(work_dir)
    review_dir = Path(reuse_review_dir).expanduser() if reuse_review_dir is not None else work_dir
    previous_samples = load_previous_reviews(
        review_dir, fingerprint, required=reuse_review_dir is not None)
    identities = {source_identity_to_key(stft_sample_to_identity(sample)): index for index, sample in enumerate(samples)}
    old_samples = {source_identity_to_key(row): row for row in previous_samples}
    if len(old_samples) != len(previous_samples):
        raise ValueError("Previous reviews contain duplicate sample identities")
    if any(key not in identities for key in old_samples):
        raise ValueError("Previous review identities do not match the dataset fingerprint")
    for row in previous_samples:
        if "decision" in row:
            raise ValueError("Legacy sample_review decision field; remove it and manually convert to manual_label/confirmed")
        if str(row.get("confirmed", "")).strip().lower() in ("true", "1") and not str(row.get("manual_label", "")).strip():
            raise ValueError("Confirmed sample requires manual_label")
        row["manual_label"] = str(row.get("manual_label", "")).strip().lower()
        if row["manual_label"] not in ("", *MANUAL_LABELS):
            raise ValueError("Invalid previous manual_label; convert manually to video/other/uncertain")

    assignments = []
    labels = np.asarray(result.assignments)
    distances = np.asarray(result.distances, dtype=np.float64)
    for index, sample in enumerate(samples):
        assignments.append({"sample_index": index, **stft_sample_to_identity(sample), "source_path": sample.path,
                            "cluster_id": int(labels[index]),
                            "centroid_distance": float(distances[index])})
    selections = select_review_samples(
        samples, labels, distances, identities, old_samples, seed=seed)

    review_fields = ("display_id", "review_id", "image_path", "review_role", *assignments[0], "manual_label")
    development_rows = []
    counts = Counter(int(label) for label in labels)
    image_dir = work_dir / "deepcluster_review_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    sheet_dir = work_dir / "cluster_review_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    # 清理旧拼图，避免同目录重跑后残留旧簇号或旧簇大小的过时拼图。
    for stale_sheet in sheet_dir.glob("cluster_*.png"):
        stale_sheet.unlink()

    sheet_entries: dict[int, dict[str, list[tuple[StftClusterSample, str, float]]]] = {
        cluster_id: defaultdict(list) for cluster_id in sorted(counts)
    }
    sheet_paths: dict[int, str] = {}
    with ExitStack() as stack:
        handles = {}
        # 短编号仅用于本轮审核，跨轮复用仍按来源身份匹配。
        for number, (index, role) in enumerate(selections, start=1):
            assignment = assignments[index]
            key = source_identity_to_key(assignment)
            review_id = "D" + hashlib.sha256(json.dumps(key).encode("utf-8")).hexdigest()[:16]
            display_id = f"S{number:06d}"
            image_path = Path("deepcluster_review_images") / f"{display_id}_{review_id}.png"
            sample = samples[index]
            if sample.path not in handles:
                handles[sample.path] = stack.enter_context(h5py.File(sample.path, "r"))
            save_stft_review_image(handles[sample.path]["stft"][sample.row_idx, 0],
                                   display_id, work_dir / image_path)
            if role in SHEET_ROLES:
                sheet_entries[int(assignment["cluster_id"])][role].append(
                    (sample, display_id, float(assignment["centroid_distance"]))
                )
            previous = old_samples.get(key, {})
            row = {"display_id": display_id, "review_id": review_id,
                   "image_path": image_path.as_posix(), "review_role": role,
                   **assignment, "manual_label": previous.get("manual_label", ""),
                   "confirmed": previous.get("confirmed", "false")}
            development_rows.append(row)

        # 按簇逐个读取 STFT 生成 3x4 拼图，保持单簇级峰值内存占用。
        for cluster_id in sorted(counts):
            cluster_size = counts[cluster_id]
            sheet_rel = Path("cluster_review_sheets") / f"cluster_{cluster_id:02d}_n{cluster_size}.png"
            role_samples = {
                role: [
                    (handles[sample.path]["stft"][sample.row_idx, 0], display_id, distance)
                    for sample, display_id, distance in sheet_entries[cluster_id].get(role, ())
                ]
                for role in SHEET_ROLES
            }
            cluster_distances = distances[labels == cluster_id]
            save_cluster_review_sheet(
                cluster_id,
                cluster_size,
                cluster_distances,
                role_samples,
                work_dir / sheet_rel,
            )
            sheet_paths[cluster_id] = sheet_rel.as_posix()

    clusters = [{"cluster_id": cluster_id, "cluster_size": counts[cluster_id],
                 "sheet_path": sheet_paths[cluster_id],
                 "decision": "quarantine", "confirmed": "false", "mixed": "false", "review_note": ""}
                for cluster_id in sorted(counts)]
    write_csv(work_dir / "deepcluster_assignments.csv", assignments, assignments[0])
    write_csv(work_dir / "cluster_review.csv", clusters, clusters[0])
    write_csv(work_dir / "sample_review.csv", development_rows, (*review_fields, "confirmed"))
    return {"development_count": len(development_rows),
            "cluster_sheet_count": len(sheet_paths),
            "manual_labels": list(MANUAL_LABELS),
            "sample_review_reused": bool(previous_samples),
            "boundary_selection": "largest_assigned_centroid_distance"}
