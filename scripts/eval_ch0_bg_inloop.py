"""CH0 训练期循环内 T0000 背景抑制（S2 / 阻尼 S1）与离线基准统一对照评测。

Usage:
  ~/venv-3.12/bin/python scripts/eval_ch0_bg_inloop.py --check-env --data-dir ~/dataSet/DroneRFa_stft_512_512
  ~/venv-3.12/bin/python scripts/eval_ch0_bg_inloop.py --offline-only --data-dir ~/dataSet/DroneRFa_stft_512_512 --root outputs/CH0_bg_inloop_offline_check --device mps
  /home/wurixin/venv-3.10/bin/python scripts/eval_ch0_bg_inloop.py --root outputs/CH0_AL_bg_inloop_screen_XXXXXXXX --data-dir /mnt/ssd/wurixin/DroneRFa_stft_512_512 --device cuda:0
  /home/wurixin/venv-3.10/bin/python scripts/eval_ch0_bg_inloop.py --root outputs/CH0_AL_bg_inloop_screen_XXXXXXXX --data-dir /mnt/ssd/wurixin/DroneRFa_stft_512_512 --device cuda:0 --confirm
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import mean, median
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import h5py
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import torch
import torch.nn.functional as F

from src.cleaning.clustering import apply_background_transform_numpy, fit_background_transform
from src.cleaning.dataset import preload_pooled_stft
from src.cleaning.review import source_identity_to_key, validate_sample_review_row
from src.cleaning.signal_features import extract_features, load_model
from src.data.h5_index import H5Sample, build_h5_index, research_h5_files
from src.data.h5_schema import read_h5_metadata
from src.data.labels import BACKGROUND_LABEL, parse_label
from src.models import StftCNN
from src.utils.device import default_device, resolve_device
from src.utils.files import read_csv_records, write_json


BASELINE_DIR = Path("outputs/CH0_AL_f512_t512_K60_ep30_seed43")
PROBE_DIR = Path("outputs/CH0_AL_probe")
DEFAULT_B0_DIR = Path("outputs/CH0_AL_freeze_screen_gu6TtUBW")
DEFAULT_OFFLINE_ROOT = Path("outputs/CH0_bg_inloop_offline_check")
HARD_CSV = Path("outputs/CH0_C0/hard_samples.csv")
STAGE5_CSV = Path("outputs/D2_D3_diagnostics/stage5_e5/evaluation_20261221_102709/reviewed.csv")
STAGE7_CSV = Path("outputs/D2_D3_diagnostics/stage7_quality/evaluation_20261221_111907_353007/reviewed.csv")

N_CLUSTERS = 60
KMEANS_OFFSETS = (30, 31, 32, 33, 34)
DIAG_LAYERS = ("F3_gain", "F4", "F5", "F6", "F7")

# 离线与在线背景变换参数（与训练内核严格一致）
S2_WHITEN_ETA = 0.60
S1D_SUBSPACE_RANK = 16
S1D_DAMPED_EPS = 0.15

ONLINE_GROUPS = (
    {"name": "inloop_s2_a", "family": "s2", "baseline_row": "B0_off_S2", "apply": "kmeans-only"},
    {"name": "inloop_s2_b", "family": "s2", "baseline_row": "B0_off_S2", "apply": "kmeans-and-head"},
    {"name": "inloop_s1d_a", "family": "s1d", "baseline_row": "B0_off_S1d", "apply": "kmeans-only"},
    {"name": "inloop_s1d_b", "family": "s1d", "baseline_row": "B0_off_S1d", "apply": "kmeans-and-head"},
)


def _l2_normalize_f64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x64, axis=1, keepdims=True)
    if np.any(norms <= 1e-12) or not np.isfinite(norms).all():
        raise ValueError("特征中存在零范数或非有限值")
    return x64 / norms


def _l2_normalize_f32(x: np.ndarray) -> np.ndarray:
    return _l2_normalize_f64(x).astype(np.float32)


def apply_bg_transform(uav_f7: np.ndarray, bg_f7: np.ndarray, family: str) -> np.ndarray:
    """复用核心背景变换，对 384 维 F7 施加 S2 (eta=0.60) 或阻尼 S1 (r=16, eps=0.15) 并返回单位 L2 特征。"""
    if family == "raw":
        return _l2_normalize_f32(uav_f7)
    if family == "s2":
        tf = fit_background_transform(bg_f7, mode="whiten", whiten_eta=S2_WHITEN_ETA)
        return apply_background_transform_numpy(uav_f7, tf)
    if family == "s1d":
        tf = fit_background_transform(
            bg_f7,
            mode="damped-subspace",
            subspace_rank=S1D_SUBSPACE_RANK,
            damped_eps=S1D_DAMPED_EPS,
        )
        return apply_background_transform_numpy(uav_f7, tf)
    raise ValueError(f"未知背景变换族: {family}")


def scan_uav_and_bg_samples(data_dir: Path) -> tuple[list[H5Sample], list[H5Sample], int]:
    """扫描 CH0 全量 7,815 条 UAV 样本与 T0000 背景样本。"""
    uav_samples = [
        s for s in build_h5_index(data_dir, "stft", clustering=True, include_labels=list(range(1, 17)))
        if s.rf_channel == 0
    ]
    if len(uav_samples) != 7815:
        raise ValueError(f"{data_dir} 中 CH0 UAV 样本数应为 7815，实际为 {len(uav_samples)}")

    # 直接读取 T0000*.h5 元数据，兼容 independent 未清洗目录（避免 clustering=False 的 cleaned 断言）。
    t0_files = [
        path for path in research_h5_files(data_dir)
        if parse_label(path.name) == BACKGROUND_LABEL
    ]
    if not t0_files:
        raise FileNotFoundError(f"{data_dir} 下未找到 T0000*.h5 背景文件")

    bg_samples: list[H5Sample] = []
    for path in t0_files:
        with h5py.File(path, "r", rdcc_nbytes=0) as h5f:
            meta = read_h5_metadata(h5f, "stft", require_indices=False)
        for row, (label, ch) in enumerate(zip(meta.labels, meta.rf_channels)):
            if int(label) == BACKGROUND_LABEL and int(ch) == 0:
                src_idx = None if meta.source_indices is None else int(meta.source_indices[row])
                bg_samples.append(H5Sample(str(path), row, int(label), int(ch), src_idx))
    if not bg_samples:
        raise ValueError(f"{data_dir} 中未找到 T0000 CH0 背景样本")
    return uav_samples, bg_samples, len(t0_files)


def _align_rows(
    rows: list[dict[str, str]],
    key5_to_idx: dict[tuple[str, ...], int],
    key3_to_idx: dict[tuple[str, ...], int],
) -> list[tuple[int, dict[str, str]]]:
    """优先按五字段来源身份对齐，缺失或行号差异时回退三字段。"""
    aligned: list[tuple[int, dict[str, str]]] = []
    for row in rows:
        k5 = source_identity_to_key(row)
        k3 = (str(row["source_file"]), str(row["rf_channel"]), str(row["source_sample_idx"]))
        if k5 in key5_to_idx:
            aligned.append((key5_to_idx[k5], row))
        elif k3 in key3_to_idx:
            aligned.append((key3_to_idx[k3], row))
    return aligned


def load_eval_annotations(uav_samples: list[H5Sample]) -> dict:
    """加载 273 固定开发集、困难样本对及可选独立评测集与安全审计标签。"""
    uav_keys = [
        (Path(s.path).name, str(s.row_idx), str(s.label), str(s.rf_channel), str(s.source_sample_idx))
        for s in uav_samples
    ]
    key5_to_idx = {k: i for i, k in enumerate(uav_keys)}
    key3_to_idx = {(k[0], k[3], k[4]): i for i, k in enumerate(uav_keys)}
    if len(key5_to_idx) != 7815:
        raise ValueError("UAV CH0 样本五字段身份存在重复")

    # 1. 历史基线簇分配（用于 C46 划分与 273 自检）
    base_assign_path = BASELINE_DIR / "deepcluster_assignments.csv"
    base_sample_rev_path = BASELINE_DIR / "sample_review.csv"
    probe_mapping_path = PROBE_DIR / "probe_labels/private/mapping.csv"
    probe_review_path = PROBE_DIR / "signal_review.csv"
    for p in (base_assign_path, base_sample_rev_path, probe_mapping_path, probe_review_path):
        if not p.is_file():
            raise FileNotFoundError(f"缺少历史固定评估必需文件: {p}")

    base_assign_rows = read_csv_records(base_assign_path)
    base_cluster = {key5_to_idx[source_identity_to_key(r)]: int(r["cluster_id"]) for r in base_assign_rows}
    if len(base_cluster) != 7815:
        raise ValueError("历史基线 deepcluster_assignments.csv 应包含 7815 条样本")

    sample_rev_map: dict[int, str] = {}
    for row in read_csv_records(base_sample_rev_path):
        label, confirmed = validate_sample_review_row(row)
        if confirmed:
            sample_rev_map[key5_to_idx[source_identity_to_key(row)]] = label

    # 2. 探针盲审（133 train + 47 test）并构建固定 273 开发集（严格对齐 eval_ch0_freeze.py）
    mapping = read_csv_records(probe_mapping_path)
    reviews = read_csv_records(probe_review_path)
    by_id = {row["blind_id"]: row for row in reviews}
    if (
        len(by_id) != 180
        or len(by_id) != len(reviews)
        or by_id.keys() != {row["blind_id"] for row in mapping}
        or len({source_identity_to_key(row) for row in mapping}) != 180
        or Counter(row["split"] for row in mapping) != {"train": 133, "test": 47}
    ):
        raise ValueError("探针盲审 ID 或训练与测试划分不匹配")

    dev_labels_map: dict[int, str] = {}
    held_out_idx: set[int] = set()
    probe_test_items: list[dict] = []
    for row in mapping:
        idx = key5_to_idx[source_identity_to_key(row)]
        cls = by_id[row["blind_id"]]["signal_class"]
        if row["split"] == "test":
            held_out_idx.add(idx)
            if cls != "U":
                probe_test_items.append({
                    "idx": idx,
                    "binary": 1 if cls in ("P1", "P2") else 0,
                    "signal_class": cls,
                })
            continue
        if cls != "U":
            dev_labels_map[idx] = {"P1": "video", "P2": "video", "N1": "other", "N2": "other"}[cls]

    for idx, label in sample_rev_map.items():
        if label == "uncertain" or idx in held_out_idx:
            continue
        if dev_labels_map.setdefault(idx, label) != label:
            raise ValueError(f"逐样本审核与探针标签冲突: idx={idx}")

    if Counter(dev_labels_map.values()) != {"video": 169, "other": 104}:
        raise ValueError(f"CH0 固定开发集应为 169 video + 104 other，实际为 {Counter(dev_labels_map.values())}")

    # 校验历史基线自检数字（与 eval_ch0_freeze.py 一致）
    hist_groups = defaultdict(Counter)
    for idx, label in dev_labels_map.items():
        hist_groups[base_cluster[idx]][label] += 1
    hist_e = sum(min(c["video"], c["other"]) for c in hist_groups.values())
    hist_x = sum(c["video"] * c["other"] for c in hist_groups.values())
    hist_pairs = sum(c.total() * (c.total() - 1) // 2 for c in hist_groups.values())
    hist_mixed = sum(1 for c in hist_groups.values() if len(c) == 2)
    if (hist_e, hist_x, hist_pairs, hist_mixed) != (14, 209, 4170, 7):
        raise ValueError(f"CH0 历史基线自检失败: {(hist_e, hist_x, hist_pairs, hist_mixed)}")

    dev_indices = np.array(sorted(dev_labels_map), dtype=np.int64)
    dev_labels = np.array([1 if dev_labels_map[int(i)] == "video" else 0 for i in dev_indices], dtype=np.int64)
    c46_video_mask = np.array(
        [dev_labels[pos] == 1 and base_cluster[int(idx)] == 46 for pos, idx in enumerate(dev_indices)],
        dtype=bool,
    )
    rest_video_mask = (dev_labels == 1) & (~c46_video_mask)

    # 3. 困难样本 24 条 / 95 对（缺失时优雅降级）
    hard_pairs: set[tuple[int, int]] | None = None
    hard_indices: np.ndarray | None = None
    if HARD_CSV.is_file():
        hard_rows = read_csv_records(HARD_CSV)
        hard_video = [key5_to_idx[source_identity_to_key(r)] for r in hard_rows if r["label"] == "video"]
        hard_other = [key5_to_idx[source_identity_to_key(r)] for r in hard_rows if r["label"] == "other"]
        hard_pairs = {(min(v, o), max(v, o)) for v in hard_video for o in hard_other}
        hard_indices = np.array(sorted(hard_video + hard_other), dtype=np.int64)

    # 4. 可选：Stage-1 7,387 keep/drop（优先 BASELINE_DIR/cluster_review.csv，回退 PROBE_DIR/cluster_review.csv）
    cluster_review_path = BASELINE_DIR / "cluster_review.csv"
    if not cluster_review_path.is_file():
        cluster_review_path = PROBE_DIR / "cluster_review.csv"
    stage1_decision: np.ndarray | None = None
    stage1_kd_indices: np.ndarray | None = None
    stage1_kd_labels: np.ndarray | None = None
    if cluster_review_path.is_file():
        cluster_dec = {int(r["cluster_id"]): r["decision"] for r in read_csv_records(cluster_review_path)}
        s1_arr = np.empty(7815, dtype=object)
        for i in range(7815):
            if i in sample_rev_map:
                s1_arr[i] = {"video": "keep", "other": "drop", "uncertain": "quarantine"}[sample_rev_map[i]]
            else:
                s1_arr[i] = cluster_dec[base_cluster[i]]
        stage1_decision = s1_arr
        stage1_kd_indices = np.where((s1_arr == "keep") | (s1_arr == "drop"))[0].astype(np.int64)
        stage1_kd_labels = np.array([1 if s1_arr[i] == "keep" else 0 for i in stage1_kd_indices], dtype=np.int64)

    # 5. 可选：stage5_e5 196
    stage5_items: list[dict] | None = None
    if STAGE5_CSV.is_file():
        aligned_s5 = _align_rows(read_csv_records(STAGE5_CSV), key5_to_idx, key3_to_idx)
        stage5_items = []
        for idx, row in aligned_s5:
            cls = row["signal_class"]
            if cls == "U":
                continue
            stage5_items.append({
                "idx": idx,
                "binary": 1 if cls in ("P1", "P2") else 0,
                "signal_class": cls,
                "cohort": row.get("cohort", ""),
            })

    # 6. 可选：stage7_quality 290 (+ Q2/Q3/Q4)
    stage7_bin_items: list[dict] | None = None
    stage7_q_indices: dict[str, np.ndarray] | None = None
    if STAGE7_CSV.is_file():
        aligned_s7 = _align_rows(read_csv_records(STAGE7_CSV), key5_to_idx, key3_to_idx)
        stage7_bin_items = []
        by_q: dict[str, list[int]] = defaultdict(list)
        for idx, row in aligned_s7:
            q = row["quality"]
            if q == "U":
                continue
            by_q[q].append(idx)
            if q in ("Q1", "Q2", "Q4"):
                stage7_bin_items.append({
                    "idx": idx,
                    "binary": 1 if q in ("Q1", "Q2") else 0,
                    "quality": q,
                })
        stage7_q_indices = {q: np.array(sorted(idxs), dtype=np.int64) for q, idxs in by_q.items()}

    # 7. 可选：ind501（仅当 probe_test + stage5 + stage7 均齐备时组成完整 501 独立集）
    ind501_indices: np.ndarray | None = None
    ind501_labels: np.ndarray | None = None
    if stage5_items is not None and stage7_bin_items is not None:
        ind_map: dict[int, int] = {}
        for source in (probe_test_items, stage5_items, stage7_bin_items):
            for item in source:
                idx = int(item["idx"])
                if idx in dev_labels_map:
                    continue
                prev = ind_map.setdefault(idx, int(item["binary"]))
                if prev != int(item["binary"]):
                    raise ValueError(f"独立盲审集标签冲突: idx={idx}")
        ind501_indices = np.array(sorted(ind_map), dtype=np.int64)
        ind501_labels = np.array([ind_map[int(i)] for i in ind501_indices], dtype=np.int64)

    # 8. T0100 (original_label == 4)
    t0100_indices = np.array([i for i, s in enumerate(uav_samples) if s.label == 4], dtype=np.int64)

    availability = {
        "hard_samples": hard_pairs is not None,
        "stage1_7387": stage1_decision is not None,
        "probe_test_47": len(probe_test_items) > 0,
        "stage5_all_196": stage5_items is not None,
        "stage7_290": stage7_bin_items is not None,
        "ind501": ind501_indices is not None,
        "t0100": len(t0100_indices) > 0,
    }

    return {
        "uav_keys": uav_keys,
        "base_cluster": base_cluster,
        "dev_indices": dev_indices,
        "dev_labels": dev_labels,
        "dev_labels_map": dev_labels_map,
        "c46_video_mask": c46_video_mask,
        "rest_video_mask": rest_video_mask,
        "hard_pairs": hard_pairs,
        "hard_indices": hard_indices,
        "stage1_decision": stage1_decision,
        "stage1_kd_indices": stage1_kd_indices,
        "stage1_kd_labels": stage1_kd_labels,
        "probe_test_indices": np.array([x["idx"] for x in probe_test_items], dtype=np.int64),
        "probe_test_labels": np.array([x["binary"] for x in probe_test_items], dtype=np.int64),
        "stage5_indices": None if stage5_items is None else np.array([x["idx"] for x in stage5_items], dtype=np.int64),
        "stage5_labels": None if stage5_items is None else np.array([x["binary"] for x in stage5_items], dtype=np.int64),
        "stage7_indices": None if stage7_bin_items is None else np.array([x["idx"] for x in stage7_bin_items], dtype=np.int64),
        "stage7_labels": None if stage7_bin_items is None else np.array([x["binary"] for x in stage7_bin_items], dtype=np.int64),
        "stage7_q_indices": stage7_q_indices,
        "ind501_indices": ind501_indices,
        "ind501_labels": ind501_labels,
        "t0100_indices": t0100_indices,
        "availability": availability,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def _extract_model_features(
    ckpt_path: Path,
    *,
    cache_dir: Path,
    device: torch.device,
    batch_size: int,
    dev_indices: np.ndarray,
    expected_uav_count: int,
    expected_bg_count: int,
    tensor_loader,
) -> dict[str, np.ndarray]:
    """干净 FP32 提取模型 UAV F7、T0000 F7 及 273 开发集逐层特征，按权重 SHA256 缓存。"""
    sha = _file_sha256(ckpt_path)
    cache_path = cache_dir / f"{sha}.npz"
    required_keys = {"uav_f7", "bg_f7", *(f"dev_{layer}" for layer in DIAG_LAYERS)}
    if cache_path.is_file():
        with np.load(cache_path) as saved:
            if (
                required_keys.issubset(saved.files)
                and saved["uav_f7"].shape == (expected_uav_count, 384)
                and saved["bg_f7"].shape == (expected_bg_count, 384)
                and saved["dev_F7"].shape == (len(dev_indices), 384)
            ):
                return {k: saved[k].astype(np.float32, copy=True) for k in required_keys}

    uav_tensors, bg_tensors = tensor_loader()
    model = load_model(ckpt_path, device, expected_rf_channel=0)

    def _encode_f7(tensors: torch.Tensor) -> np.ndarray:
        n = tensors.shape[0]
        out = np.empty((n, model.latent_dim), dtype=np.float32)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = tensors[start:end].to(device=device, dtype=torch.float32)
            emb = model(batch)
            out[start:end] = F.normalize(emb.float(), dim=1, eps=1e-12).cpu().numpy()
        return out

    uav_f7 = _encode_f7(uav_tensors)
    bg_f7 = _encode_f7(bg_tensors)

    # 仅对 273 条开发集样本调用 extract_features 抽取逐层诊断表征，节省显存与缓存体积。
    dev_idx_tensor = torch.from_numpy(dev_indices)
    dev_inputs = uav_tensors.index_select(0, dev_idx_tensor)
    dev_chunks: dict[str, list[np.ndarray]] = {layer: [] for layer in DIAG_LAYERS}
    for start in range(0, len(dev_indices), batch_size):
        end = min(start + batch_size, len(dev_indices))
        batch = dev_inputs[start:end].to(device=device, dtype=torch.float32)
        feats = extract_features(model, batch)
        for layer in DIAG_LAYERS:
            if layer not in feats:
                raise KeyError(f"模型 {ckpt_path} 前向未返回诊断层 {layer}")
            dev_chunks[layer].append(feats[layer].detach().float().cpu().numpy())

    result = {"uav_f7": uav_f7, "bg_f7": bg_f7}
    for layer in DIAG_LAYERS:
        result[f"dev_{layer}"] = np.concatenate(dev_chunks[layer], axis=0).astype(np.float32, copy=False)

    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_dir / f"{sha}.{os.getpid()}.tmp.npz"
    np.savez(tmp_path, **result)
    tmp_path.replace(cache_path)

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
    return result


def eval_dev_clustering(assignments: np.ndarray, data: dict) -> tuple[dict, set[tuple[int, int]]]:
    """273 固定开发集聚类评测指标。"""
    dev_idx = data["dev_indices"]
    dev_lbl = data["dev_labels"]
    c46_mask = data["c46_video_mask"]
    rest_mask = data["rest_video_mask"]
    hard_pairs = data["hard_pairs"]

    dev_c = assignments[dev_idx]
    by_c: dict[int, list[int]] = defaultdict(list)
    for pos, cid in enumerate(dev_c):
        by_c[int(cid)].append(pos)

    e_cnt = x_cnt = pairs = vv = vv46 = vv_rest = mixed = 0
    cross_set: set[tuple[int, int]] = set()
    for positions in by_c.values():
        v_pos = [p for p in positions if dev_lbl[p] == 1]
        o_pos = [p for p in positions if dev_lbl[p] == 0]
        nv, no = len(v_pos), len(o_pos)
        nt = nv + no
        e_cnt += min(nv, no)
        x_cnt += nv * no
        pairs += nt * (nt - 1) // 2
        vv += nv * (nv - 1) // 2
        n46 = sum(1 for p in v_pos if c46_mask[p])
        nrest = sum(1 for p in v_pos if rest_mask[p])
        vv46 += n46 * (n46 - 1) // 2
        vv_rest += nrest * (nrest - 1) // 2
        if nv > 0 and no > 0:
            mixed += 1
            for vp in v_pos:
                vi = int(dev_idx[vp])
                for op in o_pos:
                    oi = int(dev_idx[op])
                    cross_set.add((min(vi, oi), max(vi, oi)))

    counts = np.bincount(assignments, minlength=N_CLUSTERS)
    return {
        "E": int(e_cnt),
        "purity": float(1.0 - e_cnt / len(dev_idx)),
        "X": int(x_cnt),
        "hard_X": None if hard_pairs is None else int(len(cross_set & hard_pairs)),
        "pairs": int(pairs),
        "R": float(x_cnt / pairs) if pairs > 0 else 0.0,
        "VV": int(vv),
        "VV46": int(vv46),
        "VV_rest": int(vv_rest),
        "mixed_clusters": int(mixed),
        "min_size": int(counts.min()),
        "max_size": int(counts.max()),
        "max_frac": float(counts.max() / len(assignments)),
    }, cross_set


def eval_binary_set(assignments: np.ndarray, indices: np.ndarray, labels: np.ndarray) -> dict:
    """任意二分类评测集的聚类指标（含 V_in_O / O_in_V 错分方向拆解）。"""
    by_c: dict[int, list[int]] = defaultdict(list)
    for pos, cid in enumerate(assignments[indices]):
        by_c[int(cid)].append(pos)

    e_cnt = x_cnt = v_in_o = o_in_v = mixed = 0
    for positions in by_c.values():
        nv = sum(1 for p in positions if labels[p] == 1)
        no = len(positions) - nv
        if nv > 0 and no > 0:
            mixed += 1
            e_cnt += min(nv, no)
            x_cnt += nv * no
            if nv < no:
                v_in_o += nv
            else:
                o_in_v += no
    return {
        "n": int(len(indices)),
        "E": int(e_cnt),
        "X": int(x_cnt),
        "V_in_O": int(v_in_o),
        "O_in_V": int(o_in_v),
        "purity": float(1.0 - e_cnt / len(indices)) if len(indices) else 0.0,
        "mixed_clusters": int(mixed),
    }


def eval_knn_purity(
    feats: np.ndarray,
    query_indices: np.ndarray,
    query_labels: np.ndarray,
    ref_indices: np.ndarray,
    ref_labels: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """计算 query 在 ref 池中排除自身后的 k-NN 同类纯度。"""
    q = _l2_normalize_f64(feats[query_indices])
    r = _l2_normalize_f64(feats[ref_indices])
    sim = q @ r.T
    ref_pos = {int(idx): pos for pos, idx in enumerate(ref_indices)}
    for qi, qidx in enumerate(query_indices):
        pos = ref_pos.get(int(qidx))
        if pos is not None:
            sim[qi, pos] = -np.inf
    kk = min(k, len(ref_indices) - 1)
    top_idx = np.argpartition(-sim, kk, axis=1)[:, :kk]
    return (ref_labels[top_idx] == query_labels[:, None]).mean(axis=1)


def eval_layer_diagnostics(
    dev_layer_feats: np.ndarray,
    dev_labels: np.ndarray,
    hard_pos: np.ndarray | None,
    k: int = 5,
) -> dict[str, dict[str, float] | None]:
    """复刻 CH0_C0 逐层诊断：273 参考集下的 5-NN 纯度与异同类平均余弦距离间隔（other5 - same5）。"""
    normed = _l2_normalize_f64(dev_layer_feats)
    dist = 1.0 - (normed @ normed.T)
    n = len(dev_labels)
    same_mask = dev_labels[:, None] == dev_labels[None, :]
    np.fill_diagonal(same_mask, False)
    other_mask = dev_labels[:, None] != dev_labels[None, :]

    margins = np.empty(n, dtype=np.float64)
    purities = np.empty(n, dtype=np.float64)
    for i in range(n):
        d_same = np.sort(dist[i, same_mask[i]])[:k]
        d_other = np.sort(dist[i, other_mask[i]])[:k]
        margins[i] = float(d_other.mean() - d_same.mean())
        row_d = dist[i].copy()
        row_d[i] = np.inf
        nn_idx = np.argpartition(row_d, k)[:k]
        purities[i] = float((dev_labels[nn_idx] == dev_labels[i]).mean())

    out: dict[str, dict[str, float] | None] = {
        "dev273": {"purity5": float(purities.mean()), "margin5": float(margins.mean())},
        "hard24": None,
    }
    if hard_pos is not None and len(hard_pos) > 0:
        out["hard24"] = {
            "purity5": float(purities[hard_pos].mean()),
            "margin5": float(margins[hard_pos].mean()),
        }
    return out


def eval_optional_safety(assignments: np.ndarray, feats: np.ndarray | None, data: dict) -> dict:
    """计算可选独立盲审集、Stage-1 7,387 与 T0100 污染审计指标。"""
    out: dict[str, object] = {}
    counts = np.bincount(assignments, minlength=N_CLUSTERS)

    # 1. Stage-1 7,387 keep/drop 全局错配与显著混杂簇（minor >= 1 且占比 >= 5%）
    keep_c: np.ndarray | None = None
    drop_c: np.ndarray | None = None
    if data["stage1_decision"] is not None:
        s1_dec = data["stage1_decision"]
        keep_c = np.bincount(assignments[s1_dec == "keep"], minlength=N_CLUSTERS)
        drop_c = np.bincount(assignments[s1_dec == "drop"], minlength=N_CLUSTERS)
        kd_tot = keep_c + drop_c
        minor_c = np.minimum(keep_c, drop_c)
        minor_frac = np.where(kd_tot > 0, minor_c / np.maximum(kd_tot, 1), 0.0)
        sig_mixed = (minor_c >= 1) & (minor_frac >= 0.05)
        out["stage1_7387"] = {
            "E": int(minor_c.sum()),
            "purity": float(1.0 - minor_c.sum() / len(data["stage1_kd_indices"])),
            "sig_mixed_clusters": int(sig_mixed.sum()),
            "sig_mixed_samples": int(counts[sig_mixed].sum()),
        }

    # 2. probe_test_47 / stage5_all_196 / stage7_290 / ind501
    for name, idx_key, lbl_key in (
        ("probe_test_47", "probe_test_indices", "probe_test_labels"),
        ("stage5_all_196", "stage5_indices", "stage5_labels"),
        ("stage7_290", "stage7_indices", "stage7_labels"),
        ("ind501", "ind501_indices", "ind501_labels"),
    ):
        idxs = data[idx_key]
        lbls = data[lbl_key]
        if idxs is None or lbls is None or len(idxs) == 0:
            continue
        metrics = eval_binary_set(assignments, idxs, lbls)
        if feats is not None:
            metrics["nn5"] = float(eval_knn_purity(feats, idxs, lbls, idxs, lbls, k=5).mean())
        out[name] = metrics

    # 3. stage7 Q2/Q3 落入 Stage-1 drop 簇、Q4 落入 Stage-1 keep 簇
    if data["stage7_q_indices"] is not None and keep_c is not None and drop_c is not None:
        drop_dom = drop_c > keep_c
        keep_dom = keep_c > drop_c
        q_idx = data["stage7_q_indices"]
        q2 = q_idx.get("Q2", np.empty(0, dtype=np.int64))
        q3 = q_idx.get("Q3", np.empty(0, dtype=np.int64))
        q4 = q_idx.get("Q4", np.empty(0, dtype=np.int64))
        out["stage7_quality_flow"] = {
            "Q2_in_drop": int(sum(1 for i in q2 if drop_dom[assignments[i]])),
            "Q2_total": int(len(q2)),
            "Q3_in_drop": int(sum(1 for i in q3 if drop_dom[assignments[i]])),
            "Q3_total": int(len(q3)),
            "Q4_in_keep": int(sum(1 for i in q4 if keep_dom[assignments[i]])),
            "Q4_total": int(len(q4)),
        }

    # 4. T0100 (label=4) 落入 Stage-1 keep 主导簇与含 dev273 video 簇计数
    t0100_idx = data["t0100_indices"]
    dev_v_idx = data["dev_indices"][data["dev_labels"] == 1]
    dev_v_by_c = np.bincount(assignments[dev_v_idx], minlength=N_CLUSTERS)
    t0100_by_c = np.bincount(assignments[t0100_idx], minlength=N_CLUSTERS)
    t0100_res = {
        "total": int(len(t0100_idx)),
        "in_dev_video_clusters": int(t0100_by_c[dev_v_by_c > 0].sum()),
        "dev_video_clusters_with_t0100": int(((dev_v_by_c > 0) & (t0100_by_c > 0)).sum()),
        "in_stage1_keep_clusters": None,
        "stage1_keep_clusters_with_t0100": None,
    }
    if keep_c is not None and drop_c is not None:
        keep_dom = keep_c > drop_c
        t0100_res["in_stage1_keep_clusters"] = int(t0100_by_c[keep_dom].sum())
        t0100_res["stage1_keep_clusters_with_t0100"] = int((keep_dom & (t0100_by_c > 0)).sum())
    out["t0100"] = t0100_res
    return out


def summarize_training_report(model_dir: Path) -> dict[str, float | None]:
    """从训练目录读取 training_report.json 中的关键训练动态指标。"""
    report_path = model_dir / "training_report.json"
    if not report_path.is_file():
        return {
            "last5_reassignment_nmi": None,
            "last_hard_ce": None,
            "last_pseudo_label_accuracy": None,
            "mod_distance_share": None,
            "bg_effective_rank": None,
            "training_seconds": None,
        }
    report = json.loads(report_path.read_text(encoding="utf-8"))
    history = report.get("history") or []
    summary = report.get("training_summary") or {}
    last = history[-1] if history else {}
    nmis = [row["reassignment_nmi"] for row in history[-5:] if row.get("reassignment_nmi") is not None]
    bg_meta = report.get("bg_suppression") if isinstance(report.get("bg_suppression"), dict) else {}
    bg_rank = bg_meta.get("bg_effective_rank")
    if bg_rank is None:
        bg_rank = summary.get("bg_effective_rank")
    if bg_rank is None:
        bg_rank = last.get("bg_effective_rank")
    return {
        "last5_reassignment_nmi": float(mean(nmis)) if nmis else None,
        "last_hard_ce": None if last.get("hard_ce") is None else float(last["hard_ce"]),
        "last_pseudo_label_accuracy": (
            None if last.get("pseudo_label_accuracy") is None else float(last["pseudo_label_accuracy"])
        ),
        "mod_distance_share": (
            None if summary.get("mod_distance_share") is None else float(summary["mod_distance_share"])
        ),
        "bg_effective_rank": None if bg_rank is None else float(bg_rank),
        "training_seconds": (
            None if summary.get("training_seconds") is None else float(summary["training_seconds"])
        ),
    }


def _stat_mean_worst(values: list[float | None], *, higher_is_worse: bool) -> dict[str, float] | None:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    return {
        "mean": float(mean(clean)),
        "min": float(min(clean)),
        "max": float(max(clean)),
        "worst": float(max(clean) if higher_is_worse else min(clean)),
    }


def evaluate_entry(
    entry_name: str,
    feats_by_seed: dict[int, np.ndarray],
    seeds: tuple[int, ...],
    data: dict,
) -> dict:
    """对单个评测条目在给定编码器种子与 5 个 KMeans 偏移上完成全量评测。"""
    dev_idx = data["dev_indices"]
    dev_lbl = data["dev_labels"]
    idx_to_pos = {int(i): pos for pos, i in enumerate(dev_idx)}
    hard_pos = (
        None if data["hard_indices"] is None
        else np.array([idx_to_pos[int(i)] for i in data["hard_indices"]], dtype=np.int64)
    )

    # 1. 确定性特征近邻指标（不依赖 KMeans 种子）
    dev_5nn_by_seed: dict[int, float] = {}
    hard_5nn_by_seed: dict[int, float] = {}
    opt_5nn_by_seed: dict[str, dict[int, float]] = defaultdict(dict)
    for seed in seeds:
        feats = feats_by_seed[seed]
        p_dev = eval_knn_purity(feats, dev_idx, dev_lbl, dev_idx, dev_lbl, k=5)
        dev_5nn_by_seed[seed] = float(p_dev.mean())
        if hard_pos is not None:
            hard_5nn_by_seed[seed] = float(p_dev[hard_pos].mean())
        for ds_name, idx_k, lbl_k in (
            ("probe_test_47", "probe_test_indices", "probe_test_labels"),
            ("stage5_all_196", "stage5_indices", "stage5_labels"),
            ("stage7_290", "stage7_indices", "stage7_labels"),
            ("ind501", "ind501_indices", "ind501_labels"),
        ):
            idxs, lbls = data[idx_k], data[lbl_k]
            if idxs is not None and lbls is not None and len(idxs) > 0:
                opt_5nn_by_seed[ds_name][seed] = float(eval_knn_purity(feats, idxs, lbls, idxs, lbls, k=5).mean())

    # 2. 5 个 KMeans 偏移（seed+30..34）
    by_offset: dict[int, dict] = {}
    per_seed_offsets: dict[int, list[dict]] = {s: [] for s in seeds}
    for offset in KMEANS_OFFSETS:
        per_seed_dev: dict[int, dict] = {}
        per_seed_opt: dict[int, dict] = {}
        cross_sets: list[set[tuple[int, int]]] = []
        assigns_by_seed: dict[int, np.ndarray] = {}
        for seed in seeds:
            feats = feats_by_seed[seed]
            km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=seed + offset).fit(feats)
            assigns = km.labels_.astype(np.int64)
            assigns_by_seed[seed] = assigns
            dev_m, cset = eval_dev_clustering(assigns, data)
            opt_m = eval_optional_safety(assigns, None, data)
            for ds_name, nn_map in opt_5nn_by_seed.items():
                if ds_name in opt_m and seed in nn_map:
                    opt_m[ds_name]["nn5"] = nn_map[seed]
            per_seed_dev[seed] = dev_m
            per_seed_opt[seed] = opt_m
            cross_sets.append(cset)
            per_seed_offsets[seed].append({"offset": offset, "dev": dev_m, "optional": opt_m})

        # 汇总当前 offset 下全部已评估种子的聚合指标（单种子时即该种子本身，三种子时为三者合计/极值）
        agg_dev: dict[str, object] = {
            "E": int(sum(per_seed_dev[s]["E"] for s in seeds)),
            "X": int(sum(per_seed_dev[s]["X"] for s in seeds)),
            "hard_X": (
                None if data["hard_pairs"] is None
                else int(sum(per_seed_dev[s]["hard_X"] for s in seeds))
            ),
            "VV": int(sum(per_seed_dev[s]["VV"] for s in seeds)),
            "VV46": int(sum(per_seed_dev[s]["VV46"] for s in seeds)),
            "VV_rest": int(sum(per_seed_dev[s]["VV_rest"] for s in seeds)),
            "min_size": int(min(per_seed_dev[s]["min_size"] for s in seeds)),
            "max_frac": float(max(per_seed_dev[s]["max_frac"] for s in seeds)),
            "mixed_clusters": int(sum(per_seed_dev[s]["mixed_clusters"] for s in seeds)),
        }
        if len(seeds) > 1:
            p_set = set.intersection(*cross_sets)
            ari_pairs = {
                f"{a}/{b}": float(adjusted_rand_score(assigns_by_seed[a], assigns_by_seed[b]))
                for a, b in combinations(seeds, 2)
            }
            agg_dev["persistent_X"] = int(len(p_set))
            agg_dev["ari_pairs"] = ari_pairs
            agg_dev["ari_median"] = float(median(ari_pairs.values()))
        else:
            agg_dev["persistent_X"] = None
            agg_dev["ari_pairs"] = None
            agg_dev["ari_median"] = None

        # 汇总当前 offset 下的可选安全指标（单种子为原值，三种子为合计/均值，口径与前期报告一致）
        agg_opt = _aggregate_optional_across_seeds(per_seed_opt, seeds)
        by_offset[offset] = {
            "offset": offset,
            "dev": agg_dev,
            "optional": agg_opt,
            "per_seed_dev": {str(s): per_seed_dev[s] for s in seeds},
        }

    # 3. 5-KMeans 汇总（均值 & 最差值）
    dev_metric_specs = (
        ("E", True), ("X", True), ("hard_X", True),
        ("VV", False), ("VV46", False), ("VV_rest", False),
        ("min_size", False), ("max_frac", True),
    )
    dev_5km = {
        k: _stat_mean_worst([by_offset[o]["dev"][k] for o in KMEANS_OFFSETS], higher_is_worse=w)
        for k, w in dev_metric_specs
    }
    if len(seeds) > 1:
        dev_5km["persistent_X"] = _stat_mean_worst(
            [by_offset[o]["dev"]["persistent_X"] for o in KMEANS_OFFSETS], higher_is_worse=True,
        )
        dev_5km["ari_median"] = _stat_mean_worst(
            [by_offset[o]["dev"]["ari_median"] for o in KMEANS_OFFSETS], higher_is_worse=False,
        )

    opt_5km = _summarize_optional_5km([by_offset[o]["optional"] for o in KMEANS_OFFSETS])
    per_seed_summary = {}
    for seed in seeds:
        per_seed_summary[str(seed)] = {
            "dev_5km": {
                k: _stat_mean_worst([row["dev"][k] for row in per_seed_offsets[seed]], higher_is_worse=w)
                for k, w in dev_metric_specs
            },
            "default_30": per_seed_offsets[seed][0]["dev"],
            "dev_5nn": dev_5nn_by_seed[seed],
            "hard_5nn": hard_5nn_by_seed.get(seed),
        }

    return {
        "name": entry_name,
        "seeds": list(seeds),
        "dev_5km": dev_5km,
        "dev_default_30": by_offset[30]["dev"],
        "dev_5nn": float(mean(dev_5nn_by_seed.values())),
        "hard_5nn": float(mean(hard_5nn_by_seed.values())) if hard_5nn_by_seed else None,
        "optional_5km": opt_5km,
        "optional_default_30": by_offset[30]["optional"],
        "per_seed": per_seed_summary,
    }


def _aggregate_optional_across_seeds(per_seed_opt: dict[int, dict], seeds: tuple[int, ...]) -> dict:
    """将同一 KMeans offset 下多种子的可选指标聚合为合计/均值。"""
    sample = per_seed_opt[seeds[0]]
    out: dict[str, object] = {}
    if "stage1_7387" in sample:
        out["stage1_7387"] = {
            "E_mean": float(mean(per_seed_opt[s]["stage1_7387"]["E"] for s in seeds)),
            "purity_mean": float(mean(per_seed_opt[s]["stage1_7387"]["purity"] for s in seeds)),
            "sig_mixed_clusters_mean": float(mean(per_seed_opt[s]["stage1_7387"]["sig_mixed_clusters"] for s in seeds)),
            "sig_mixed_samples_mean": float(mean(per_seed_opt[s]["stage1_7387"]["sig_mixed_samples"] for s in seeds)),
        }
    for ds in ("probe_test_47", "stage5_all_196", "stage7_290", "ind501"):
        if ds not in sample:
            continue
        nn_vals = [per_seed_opt[s][ds]["nn5"] for s in seeds if "nn5" in per_seed_opt[s][ds]]
        out[ds] = {
            "n_per_seed": int(sample[ds]["n"]),
            "E": int(sum(per_seed_opt[s][ds]["E"] for s in seeds)),
            "X": int(sum(per_seed_opt[s][ds]["X"] for s in seeds)),
            "V_in_O": int(sum(per_seed_opt[s][ds]["V_in_O"] for s in seeds)),
            "O_in_V": int(sum(per_seed_opt[s][ds]["O_in_V"] for s in seeds)),
            "purity": float(mean(per_seed_opt[s][ds]["purity"] for s in seeds)),
            "nn5": float(mean(nn_vals)) if nn_vals else None,
        }
    if "stage7_quality_flow" in sample:
        out["stage7_quality_flow"] = {
            "Q2_in_drop": int(sum(per_seed_opt[s]["stage7_quality_flow"]["Q2_in_drop"] for s in seeds)),
            "Q2_total": int(sum(per_seed_opt[s]["stage7_quality_flow"]["Q2_total"] for s in seeds)),
            "Q3_in_drop": int(sum(per_seed_opt[s]["stage7_quality_flow"]["Q3_in_drop"] for s in seeds)),
            "Q3_total": int(sum(per_seed_opt[s]["stage7_quality_flow"]["Q3_total"] for s in seeds)),
            "Q4_in_keep": int(sum(per_seed_opt[s]["stage7_quality_flow"]["Q4_in_keep"] for s in seeds)),
            "Q4_total": int(sum(per_seed_opt[s]["stage7_quality_flow"]["Q4_total"] for s in seeds)),
        }
    if "t0100" in sample:
        has_s1 = sample["t0100"]["in_stage1_keep_clusters"] is not None
        out["t0100"] = {
            "total": int(sample["t0100"]["total"]),
            "in_dev_video_clusters_mean": float(mean(per_seed_opt[s]["t0100"]["in_dev_video_clusters"] for s in seeds)),
            "in_stage1_keep_clusters_mean": (
                float(mean(per_seed_opt[s]["t0100"]["in_stage1_keep_clusters"] for s in seeds)) if has_s1 else None
            ),
        }
    return out


def _summarize_optional_5km(opt_list: list[dict]) -> dict:
    """在 5 个 KMeans 偏移上汇总可选独立集与安全审计均值。"""
    sample = opt_list[0]
    out: dict[str, object] = {}
    if "stage1_7387" in sample:
        out["stage1_7387"] = {
            k: float(mean(item["stage1_7387"][k] for item in opt_list))
            for k in ("E_mean", "purity_mean", "sig_mixed_clusters_mean", "sig_mixed_samples_mean")
        }
    for ds in ("probe_test_47", "stage5_all_196", "stage7_290", "ind501"):
        if ds not in sample:
            continue
        out[ds] = {
            "n_per_seed": sample[ds]["n_per_seed"],
            "E": float(mean(item[ds]["E"] for item in opt_list)),
            "X": float(mean(item[ds]["X"] for item in opt_list)),
            "V_in_O": float(mean(item[ds]["V_in_O"] for item in opt_list)),
            "O_in_V": float(mean(item[ds]["O_in_V"] for item in opt_list)),
            "purity": float(mean(item[ds]["purity"] for item in opt_list)),
            "nn5": sample[ds]["nn5"],
        }
    if "stage7_quality_flow" in sample:
        out["stage7_quality_flow"] = {
            "Q2_in_drop": float(mean(item["stage7_quality_flow"]["Q2_in_drop"] for item in opt_list)),
            "Q2_total": sample["stage7_quality_flow"]["Q2_total"],
            "Q3_in_drop": float(mean(item["stage7_quality_flow"]["Q3_in_drop"] for item in opt_list)),
            "Q3_total": sample["stage7_quality_flow"]["Q3_total"],
            "Q4_in_keep": float(mean(item["stage7_quality_flow"]["Q4_in_keep"] for item in opt_list)),
            "Q4_total": sample["stage7_quality_flow"]["Q4_total"],
        }
    if "t0100" in sample:
        has_s1 = sample["t0100"]["in_stage1_keep_clusters_mean"] is not None
        out["t0100"] = {
            "total": sample["t0100"]["total"],
            "in_dev_video_clusters_mean": float(mean(item["t0100"]["in_dev_video_clusters_mean"] for item in opt_list)),
            "in_stage1_keep_clusters_mean": (
                float(mean(item["t0100"]["in_stage1_keep_clusters_mean"] for item in opt_list)) if has_s1 else None
            ),
        }
    return out


def evaluate_gate(entry: dict, baseline: dict, family: str) -> dict:
    """按 Go/No-Go 规则对照同系离线基准判定单行结果是否通过。"""
    eps = 1e-9
    e_cur, e_base = entry["dev_5km"]["E"]["mean"], baseline["dev_5km"]["E"]["mean"]
    x_cur, x_base = entry["dev_5km"]["X"]["mean"], baseline["dev_5km"]["X"]["mean"]
    vv_cur, vv_base = entry["dev_5km"]["VV"]["mean"], baseline["dev_5km"]["VV"]["mean"]
    min_cur = entry["dev_5km"]["min_size"]["worst"]
    min_base = baseline["dev_5km"]["min_size"]["worst"]

    dev_ex_ok = (e_cur < e_base - eps) or (e_cur <= e_base + eps and x_cur <= 0.90 * x_base + eps)
    dev_vv_ok = vv_cur >= vv_base - eps
    if family == "s1d":
        health_ok = min_cur >= 15.0 - eps
    else:
        health_ok = (min_cur >= min_base - eps) or (min_cur >= 10.0 - eps)

    reasons: list[str] = []
    if not dev_ex_ok:
        reasons.append(f"dev E/X 未优于基准 (E={e_cur:.2f} vs {e_base:.2f}, X={x_cur:.1f} vs {x_base:.1f})")
    if not dev_vv_ok:
        reasons.append(f"VV 下降 ({vv_cur:.1f} < {vv_base:.1f})")
    if not health_ok:
        reasons.append(f"最差最小簇偏小 ({min_cur:.0f} vs base {min_base:.0f})")

    # 可选独立集门控（基于 5-KMeans 均值，与离线基准同口径比较）
    ind_checked = "ind501" in entry["optional_5km"] and "ind501" in baseline["optional_5km"]
    ind_ok = True
    if ind_checked:
        ind_cur = entry["optional_5km"]["ind501"]
        ind_base = baseline["optional_5km"]["ind501"]
        if ind_cur["E"] > ind_base["E"] + eps:
            ind_ok = False
            reasons.append(f"ind501 E 升高 ({ind_cur['E']:.2f} > {ind_base['E']:.2f})")
        if ind_cur["O_in_V"] > ind_base["O_in_V"] + eps:
            ind_ok = False
            reasons.append(f"ind501 O_in_V 升高 ({ind_cur['O_in_V']:.2f} > {ind_base['O_in_V']:.2f})")
        if "stage7_quality_flow" in entry["optional_5km"] and "stage7_quality_flow" in baseline["optional_5km"]:
            q2_cur = entry["optional_5km"]["stage7_quality_flow"]["Q2_in_drop"]
            q2_base = baseline["optional_5km"]["stage7_quality_flow"]["Q2_in_drop"]
            if q2_cur > q2_base + eps:
                ind_ok = False
                reasons.append(f"Q2_in_drop 升高 ({q2_cur:.2f} > {q2_base:.2f})")

    passed = dev_ex_ok and dev_vv_ok and health_ok and ind_ok
    return {
        "baseline": baseline["name"],
        "family": family,
        "dev_E_X_ok": dev_ex_ok,
        "dev_VV_ok": dev_vv_ok,
        "cluster_health_ok": health_ok,
        "ind501_checked": ind_checked,
        "ind501_ok": ind_ok,
        "passed": passed,
        "reasons": reasons,
    }


def _fmt_mw(stat: dict[str, float] | None, digits: int = 1, pct: bool = False) -> str:
    if stat is None:
        return "N/A"
    if pct:
        return f"{stat['mean'] * 100:.2f}% [{stat['worst'] * 100:.2f}%]"
    return f"{stat['mean']:.{digits}f} [{stat['worst']:.{digits}f}]"


def _fmt_opt_float(val: float | None, fmt: str = ".2f") -> str:
    return "-" if val is None else format(val, fmt)


def render_markdown(result: dict) -> str:
    """生成结构化的中文 Markdown 对照报告。"""
    meta = result["meta"]
    entries = result["entries"]
    gates = result["gates"]
    avail = result["availability"]
    confirm = meta["confirm"]

    lines: list[str] = [
        "# CH0 循环内背景抑制与离线基准对照评测报告",
        "",
        f"- 模式：`{'离线基准自检' if meta['offline_only'] else ('三编码器种子复验' if confirm else '单种子初筛')}` | "
        f"种子：`{meta['seeds']}` | 设备：`{meta['device']}`",
        f"- 数据目录：`{meta['data_dir']}`（UAV CH0 = 7,815，T0000 CH0 = {meta['bg_sample_count']} / {meta['bg_file_count']} 文件）",
        f"- B0 基准目录：`{meta['b0_dir']}` | KMeans：K=60，每种子 5 偏移 `seed+30..34`",
        f"- 变换参数：`S2` 收缩白化 `eta={S2_WHITEN_ETA:.2f}`；`S1d` 阻尼子空间 `r={S1D_SUBSPACE_RANK}, eps={S1D_DAMPED_EPS:.2f}`",
        f"- 评测集可用性：`hard24={avail['hard_samples']}`，`Stage1-7387={avail['stage1_7387']}`，"
        f"`probe_test_47={avail['probe_test_47']}`，`stage5_196={avail['stage5_all_196']}`，"
        f"`stage7_290={avail['stage7_290']}`，`ind501={avail['ind501']}`",
        "",
    ]

    if not meta["offline_only"]:
        verdict = f"通过组别：{', '.join(result['passed_groups'])}" if result["any_passed"] else "无在线组通过 Go/No-Go 门控"
        lines.extend([f"**Go / No-Go 总结**：`any_passed={result['any_passed']}`（{verdict}）", ""])

    # 1. 273 开发集核心对照表（5-KMeans 均值 [最差]）
    lines.extend([
        "## 1. 273 固定开发集对照（5-KMeans 均值 [最差]）",
        "",
    ])
    header = "| 条目 | E | X | 困难 X | VV | C46 | 其余 | 最小簇 | 最大簇占比 | 273-5NN | 困难-5NN |"
    sep = "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    if confirm:
        header += " 持续 X | ARI 中位 |"
        sep += " ---: | ---: |"
    if not meta["offline_only"]:
        header += " 门控 |"
        sep += " --- |"
    lines.extend([header, sep])

    for name, row in entries.items():
        d5 = row["dev_5km"]
        cells = [
            name,
            _fmt_mw(d5["E"], 2),
            _fmt_mw(d5["X"], 1),
            _fmt_mw(d5["hard_X"], 1),
            _fmt_mw(d5["VV"], 0),
            _fmt_mw(d5["VV46"], 0),
            _fmt_mw(d5["VV_rest"], 0),
            _fmt_mw(d5["min_size"], 1),
            _fmt_mw(d5["max_frac"], 2, pct=True),
            f"{row['dev_5nn'] * 100:.2f}%",
            "N/A" if row["hard_5nn"] is None else f"{row['hard_5nn'] * 100:.2f}%",
        ]
        if confirm:
            cells.extend([
                _fmt_mw(d5.get("persistent_X"), 2),
                _fmt_mw(d5.get("ari_median"), 4),
            ])
        if not meta["offline_only"]:
            if name in gates:
                g = gates[name]
                cells.append("PASS" if g["passed"] else "FAIL")
            else:
                cells.append("baseline")
        lines.append("| " + " | ".join(cells) + " |")

    # 附：默认偏移 seed+30 快照（便于直接核对历史单偏移数字）
    lines.extend([
        "",
        "### 1-b. 默认偏移 `seed+30` 快照",
        "",
        "| 条目 | E | X | 困难 X | VV | C46 | 其余 | 最小簇 | 最大簇占比 |" + (" 持续 X | ARI 中位 |" if confirm else ""),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |" + (" ---: | ---: |" if confirm else ""),
    ])
    for name, row in entries.items():
        d30 = row["dev_default_30"]
        cells = [
            name,
            str(d30["E"]),
            str(d30["X"]),
            "N/A" if d30["hard_X"] is None else str(d30["hard_X"]),
            str(d30["VV"]),
            str(d30["VV46"]),
            str(d30["VV_rest"]),
            str(d30["min_size"]),
            f"{d30['max_frac'] * 100:.2f}%",
        ]
        if confirm:
            cells.extend([
                "-" if d30["persistent_X"] is None else str(d30["persistent_X"]),
                "-" if d30["ari_median"] is None else f"{d30['ari_median']:.4f}",
            ])
        lines.append("| " + " | ".join(cells) + " |")

    # 2. 独立盲审集与安全审计
    lines.extend(["", "## 2. 独立盲审集、Stage-1 7,387 与 T0100 安全审计（5-KMeans 均值 / `seed+30`）", ""])
    skipped = [k for k in ("stage1_7387", "stage5_all_196", "stage7_290", "ind501") if not avail[k]]
    if skipped:
        lines.extend([f"> 本地缺少部分可选标注文件，已自动跳过：`{', '.join(skipped)}`。", ""])

    opt_cols = ["条目"]
    if avail["ind501"]:
        opt_cols.extend(["ind501 E/X (Vo/Ov)", "ind501-5NN"])
    if avail["probe_test_47"]:
        opt_cols.append("probe47 E/X")
    if avail["stage5_all_196"]:
        opt_cols.append("stage5_196 E/X")
    if avail["stage7_290"]:
        opt_cols.append("stage7_290 E/X")
    if avail["stage7_290"] and avail["stage1_7387"]:
        opt_cols.extend(["Q2→drop", "Q3→drop", "Q4→keep"])
    if avail["stage1_7387"]:
        opt_cols.extend(["S1-7387 错配", "显著混杂样本"])
    opt_cols.extend(["T0100→devV簇", "T0100→S1 keep簇"])
    lines.append("| " + " | ".join(opt_cols) + " |")
    lines.append("| " + " | ".join(["---"] + ["---:"] * (len(opt_cols) - 1)) + " |")

    for name, row in entries.items():
        o5 = row["optional_5km"]
        o30 = row["optional_default_30"]
        cells = [name]
        if avail["ind501"]:
            m5, m30 = o5["ind501"], o30["ind501"]
            cells.append(f"{m5['E']:.1f}/{m5['X']:.1f} ({m5['V_in_O']:.1f}/{m5['O_in_V']:.1f}); s30:{m30['E']}/{m30['X']}")
            cells.append(f"{m5['nn5'] * 100:.2f}%")
        if avail["probe_test_47"]:
            m5 = o5["probe_test_47"]
            cells.append(f"{m5['E']:.1f}/{m5['X']:.1f}")
        if avail["stage5_all_196"]:
            m5 = o5["stage5_all_196"]
            cells.append(f"{m5['E']:.1f}/{m5['X']:.1f}")
        if avail["stage7_290"]:
            m5 = o5["stage7_290"]
            cells.append(f"{m5['E']:.1f}/{m5['X']:.1f}")
        if avail["stage7_290"] and avail["stage1_7387"]:
            q5 = o5["stage7_quality_flow"]
            cells.extend([
                f"{q5['Q2_in_drop']:.1f}/{q5['Q2_total']}",
                f"{q5['Q3_in_drop']:.1f}/{q5['Q3_total']}",
                f"{q5['Q4_in_keep']:.1f}/{q5['Q4_total']}",
            ])
        if avail["stage1_7387"]:
            s5 = o5["stage1_7387"]
            cells.extend([f"{s5['E_mean']:.1f}", f"{s5['sig_mixed_samples_mean']:.0f}"])
        t5 = o5["t0100"]
        cells.extend([
            f"{t5['in_dev_video_clusters_mean']:.1f}/{t5['total']}",
            "-" if t5["in_stage1_keep_clusters_mean"] is None else f"{t5['in_stage1_keep_clusters_mean']:.1f}/{t5['total']}",
        ])
        lines.append("| " + " | ".join(cells) + " |")

    # 3. 逐层表征诊断（复刻 CH0_C0）
    lines.extend([
        "",
        "## 3. 逐层表征诊断（273 参考集，5-NN 纯度与异同类余弦距离间隔 `other5 - same5`）",
        "",
        "| 模型 | 层 | 273 纯度 | 273 间隔 | 困难24 纯度 | 困难24 间隔 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for model_name, layer_map in result["layer_diagnostics"].items():
        for layer_name, stats in layer_map.items():
            d273 = stats["dev273"]
            h24 = stats["hard24"]
            h24_purity = "N/A" if h24 is None else f"{h24['purity5'] * 100:.2f}%"
            h24_margin = "N/A" if h24 is None else f"{h24['margin5']:.4f}"
            lines.append(
                f"| {model_name} | {layer_name} | {d273['purity5'] * 100:.2f}% | {d273['margin5']:.4f} | "
                f"{h24_purity} | {h24_margin} |"
            )

    # 4. 训练动态摘要
    lines.extend([
        "",
        "## 4. 训练动态摘要",
        "",
        "| 模型 | 末五轮 NMI | 末轮硬 CE | 末轮伪标签准确率 | 调制距离占比 | 背景有效秩 | 训练秒数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for model_name, dyn in result["training_dynamics"].items():
        acc_str = "-" if dyn["last_pseudo_label_accuracy"] is None else f"{dyn['last_pseudo_label_accuracy'] * 100:.2f}%"
        mod_str = "-" if dyn["mod_distance_share"] is None else f"{dyn['mod_distance_share'] * 100:.2f}%"
        lines.append(
            f"| {model_name} | {_fmt_opt_float(dyn['last5_reassignment_nmi'], '.5f')} | "
            f"{_fmt_opt_float(dyn['last_hard_ce'], '.5f')} | {acc_str} | {mod_str} | "
            f"{_fmt_opt_float(dyn['bg_effective_rank'], '.2f')} | "
            f"{_fmt_opt_float(dyn['training_seconds'], '.1f')} |"
        )

    # 5. Go / No-Go 门控明细
    if gates:
        lines.extend([
            "",
            "## 5. Go / No-Go 自动判定明细",
            "",
            "| 条目 | 对照基准 | dev E/X | VV | 簇健康 | 独立集 | 结论 | 未通过原因 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for name, g in gates.items():
            ind_str = ("PASS" if g["ind501_ok"] else "FAIL") if g["ind501_checked"] else "SKIP"
            lines.append(
                f"| {name} | {g['baseline']} | {'PASS' if g['dev_E_X_ok'] else 'FAIL'} | "
                f"{'PASS' if g['dev_VV_ok'] else 'FAIL'} | {'PASS' if g['cluster_health_ok'] else 'FAIL'} | "
                f"{ind_str} | **{'PASS' if g['passed'] else 'FAIL'}** | {'; '.join(g['reasons']) or '-'} |"
            )

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=None, help="实验根目录（含 inloop_*_seed*，offline-only 可省略）")
    parser.add_argument("--data-dir", type=Path, default=None, help="STFT H5 数据目录（含 T0000*.h5 与 UAV H5）")
    parser.add_argument("--b0-dir", type=Path, default=DEFAULT_B0_DIR, help="离线 B0 冻结原型目录")
    parser.add_argument("--device", type=str, default=default_device(), help="特征提取计算设备")
    parser.add_argument("--batch-size", type=int, default=64, help="特征提取批大小")
    parser.add_argument("--confirm", action="store_true", help="评估 seed 42/43/44 三种子复验并汇报跨种子 ARI")
    parser.add_argument("--offline-only", action="store_true", help="仅评测离线基准 B0_raw / B0_off_S2 / B0_off_S1d")
    parser.add_argument("--check-env", action="store_true", help="仅校验历史标签、B0 权重与 T0000 文件后退出")
    args = parser.parse_args(argv)

    if args.batch_size <= 0:
        parser.error("--batch-size 必须为正整数")
    if args.data_dir is None:
        if args.check_env:
            args.data_dir = Path(os.environ.get("DATA_DIR", "/mnt/ssd/wurixin/DroneRFa_stft_512_512"))
        else:
            parser.error("必须指定 --data-dir")
    args.data_dir = args.data_dir.expanduser().resolve()
    args.b0_dir = args.b0_dir.expanduser()
    if args.root is None:
        if args.offline_only:
            args.root = DEFAULT_OFFLINE_ROOT
        elif not args.check_env:
            parser.error("必须指定 --root（除非使用 --offline-only 或 --check-env）")
    else:
        args.root = args.root.expanduser()
    return args


def _check_environment(args: argparse.Namespace) -> None:
    seeds = (42, 43, 44) if args.confirm else (43,)
    uav_samples, bg_samples, bg_file_count = scan_uav_and_bg_samples(args.data_dir)
    data = load_eval_annotations(uav_samples)
    for s in seeds:
        ckpt = args.b0_dir / f"frozen_seed{s}/deepcluster.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"缺少 B0 基准权重: {ckpt}")
    print(
        f"[check-env OK] data_dir={args.data_dir} | UAV_CH0={len(uav_samples)} | "
        f"T0000_CH0={len(bg_samples)} ({bg_file_count} files) | "
        f"B0_seeds={list(seeds)} | availability={data['availability']}"
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.check_env:
        _check_environment(args)
        return

    seeds = (42, 43, 44) if args.confirm else (43,)
    device = resolve_device(args.device)
    uav_samples, bg_samples, bg_file_count = scan_uav_and_bg_samples(args.data_dir)
    data = load_eval_annotations(uav_samples)

    args.root.mkdir(parents=True, exist_ok=True)
    cache_dir = args.root / "eval_cache"

    # 延迟预加载 STFT：若全部模型命中 eval_cache 则无需读盘，实现秒级复跑。
    loaded_tensors: tuple[torch.Tensor, torch.Tensor] | None = None

    def _get_tensors() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal loaded_tensors
        if loaded_tensors is None:
            print(f"预加载 STFT 张量：UAV={len(uav_samples)}，T0000={len(bg_samples)} ...")
            uav_t = preload_pooled_stft(uav_samples, output_size=StftCNN.input_size)
            bg_t = preload_pooled_stft(bg_samples, output_size=StftCNN.input_size, num_workers=1)
            loaded_tensors = (uav_t, bg_t)
        return loaded_tensors

    # 1. 提取 B0 模型特征（离线基准始终评估）
    b0_feats: dict[int, dict[str, np.ndarray]] = {}
    b0_dirs: dict[int, Path] = {}
    for s in seeds:
        mdir = args.b0_dir / f"frozen_seed{s}"
        ckpt = mdir / "deepcluster.pt"
        if not ckpt.is_file():
            raise FileNotFoundError(f"缺少 B0 基准权重: {ckpt}")
        b0_dirs[s] = mdir
        b0_feats[s] = _extract_model_features(
            ckpt,
            cache_dir=cache_dir,
            device=device,
            batch_size=args.batch_size,
            dev_indices=data["dev_indices"],
            expected_uav_count=len(uav_samples),
            expected_bg_count=len(bg_samples),
            tensor_loader=_get_tensors,
        )

    # 2. 发现并提取存在的在线模型特征
    online_models: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    online_dirs: dict[str, dict[int, Path]] = {}
    online_seeds_map: dict[str, tuple[int, ...]] = {}
    if not args.offline_only:
        for grp in ONLINE_GROUPS:
            gname = grp["name"]
            present_seeds = tuple(s for s in seeds if (args.root / f"{gname}_seed{s}/deepcluster.pt").is_file())
            if not present_seeds:
                continue
            # 复验模式下若某组因初筛未通过而仅有 seed43，跳过三种子复验聚合避免混比。
            if args.confirm and present_seeds != seeds:
                print(f"[提示] 复验模式下 {gname} 仅存在种子 {list(present_seeds)}，跳过三种子聚合")
                continue
            online_seeds_map[gname] = present_seeds
            online_models[gname] = {}
            online_dirs[gname] = {}
            for s in present_seeds:
                mdir = args.root / f"{gname}_seed{s}"
                online_dirs[gname][s] = mdir
                online_models[gname][s] = _extract_model_features(
                    mdir / "deepcluster.pt",
                    cache_dir=cache_dir,
                    device=device,
                    batch_size=args.batch_size,
                    dev_indices=data["dev_indices"],
                    expected_uav_count=len(uav_samples),
                    expected_bg_count=len(bg_samples),
                    tensor_loader=_get_tensors,
                )

    # 3. 2x2 完整评测条目
    entries: dict[str, dict] = {}
    b0_raw_f = {s: apply_bg_transform(b0_feats[s]["uav_f7"], b0_feats[s]["bg_f7"], "raw") for s in seeds}
    b0_s2_f = {s: apply_bg_transform(b0_feats[s]["uav_f7"], b0_feats[s]["bg_f7"], "s2") for s in seeds}
    b0_s1d_f = {s: apply_bg_transform(b0_feats[s]["uav_f7"], b0_feats[s]["bg_f7"], "s1d") for s in seeds}

    entries["B0_raw"] = evaluate_entry("B0_raw", b0_raw_f, seeds, data)
    entries["B0_off_S2"] = evaluate_entry("B0_off_S2", b0_s2_f, seeds, data)
    entries["B0_off_S1d"] = evaluate_entry("B0_off_S1d", b0_s1d_f, seeds, data)

    online_trans_f: dict[str, dict[int, np.ndarray]] = {}
    for grp in ONLINE_GROUPS:
        gname = grp["name"]
        if gname not in online_models:
            continue
        gseeds = online_seeds_map[gname]
        fam = grp["family"]
        raw_f = {s: apply_bg_transform(online_models[gname][s]["uav_f7"], online_models[gname][s]["bg_f7"], "raw") for s in gseeds}
        trans_f = {s: apply_bg_transform(online_models[gname][s]["uav_f7"], online_models[gname][s]["bg_f7"], fam) for s in gseeds}
        online_trans_f[gname] = trans_f
        entries[f"{gname}_raw"] = evaluate_entry(f"{gname}_raw", raw_f, gseeds, data)
        entries[f"{gname}_trans"] = evaluate_entry(f"{gname}_trans", trans_f, gseeds, data)

    # 4. 逐层表征诊断（按编码器种子求均值）
    idx_to_pos = {int(i): pos for pos, i in enumerate(data["dev_indices"])}
    hard_pos = (
        None if data["hard_indices"] is None
        else np.array([idx_to_pos[int(i)] for i in data["hard_indices"]], dtype=np.int64)
    )

    def _agg_layer_diag(layer_feats_by_seed: dict[int, np.ndarray], model_seeds: tuple[int, ...]) -> dict:
        per = [eval_layer_diagnostics(layer_feats_by_seed[s], data["dev_labels"], hard_pos) for s in model_seeds]
        out: dict[str, dict[str, float] | None] = {
            "dev273": {
                "purity5": float(mean(p["dev273"]["purity5"] for p in per)),
                "margin5": float(mean(p["dev273"]["margin5"] for p in per)),
            },
            "hard24": None,
        }
        if per[0]["hard24"] is not None:
            out["hard24"] = {
                "purity5": float(mean(p["hard24"]["purity5"] for p in per)),
                "margin5": float(mean(p["hard24"]["margin5"] for p in per)),
            }
        return out

    layer_diagnostics: dict[str, dict[str, dict]] = {}
    b0_layers: dict[str, dict] = {}
    for layer in DIAG_LAYERS:
        b0_layers[layer] = _agg_layer_diag({s: b0_feats[s][f"dev_{layer}"] for s in seeds}, seeds)
    b0_layers["F7_S2"] = _agg_layer_diag({s: b0_s2_f[s][data["dev_indices"]] for s in seeds}, seeds)
    b0_layers["F7_S1d"] = _agg_layer_diag({s: b0_s1d_f[s][data["dev_indices"]] for s in seeds}, seeds)
    layer_diagnostics["B0"] = b0_layers

    for grp in ONLINE_GROUPS:
        gname = grp["name"]
        if gname not in online_models:
            continue
        gseeds = online_seeds_map[gname]
        glayers: dict[str, dict] = {}
        for layer in DIAG_LAYERS:
            glayers[layer] = _agg_layer_diag({s: online_models[gname][s][f"dev_{layer}"] for s in gseeds}, gseeds)
        glayers["F7_trans"] = _agg_layer_diag({s: online_trans_f[gname][s][data["dev_indices"]] for s in gseeds}, gseeds)
        layer_diagnostics[gname] = glayers

    # 5. 训练动态摘要（多种子取均值）
    def _agg_dynamics(dirs: dict[int, Path]) -> dict[str, float | None]:
        items = [summarize_training_report(d) for d in dirs.values()]
        keys = (
            "last5_reassignment_nmi", "last_hard_ce", "last_pseudo_label_accuracy",
            "mod_distance_share", "bg_effective_rank", "training_seconds",
        )
        out: dict[str, float | None] = {}
        for k in keys:
            vals = [it[k] for it in items if it[k] is not None]
            out[k] = float(mean(vals)) if vals else None
        return out

    training_dynamics: dict[str, dict[str, float | None]] = {"B0": _agg_dynamics(b0_dirs)}
    for grp in ONLINE_GROUPS:
        gname = grp["name"]
        if gname in online_dirs:
            training_dynamics[gname] = _agg_dynamics(online_dirs[gname])

    # 6. Go / No-Go 自动判定
    gates: dict[str, dict] = {}
    passed_groups: list[str] = []
    for grp in ONLINE_GROUPS:
        gname = grp["name"]
        if gname not in online_models:
            continue
        base_entry = entries[grp["baseline_row"]]
        group_passed = False
        for suffix in ("raw", "trans"):
            ename = f"{gname}_{suffix}"
            gate = evaluate_gate(entries[ename], base_entry, grp["family"])
            gates[ename] = gate
            if gate["passed"]:
                group_passed = True
        if group_passed:
            passed_groups.append(gname)

    result = {
        "meta": {
            "root": str(args.root),
            "data_dir": str(args.data_dir),
            "b0_dir": str(args.b0_dir),
            "device": str(device),
            "seeds": list(seeds),
            "confirm": bool(args.confirm),
            "offline_only": bool(args.offline_only),
            "uav_sample_count": len(uav_samples),
            "bg_sample_count": len(bg_samples),
            "bg_file_count": bg_file_count,
            "s2_whiten_eta": S2_WHITEN_ETA,
            "s1d_subspace_rank": S1D_SUBSPACE_RANK,
            "s1d_damped_eps": S1D_DAMPED_EPS,
        },
        "availability": data["availability"],
        "any_passed": bool(passed_groups),
        "passed_groups": passed_groups,
        "entries": entries,
        "gates": gates,
        "layer_diagnostics": layer_diagnostics,
        "training_dynamics": training_dynamics,
    }

    report = render_markdown(result)
    write_json(args.root / "comparison.json", result)
    (args.root / "comparison.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
