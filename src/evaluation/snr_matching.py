"""实录 SNR 的同 RF 近似对照。V2 没有逐文件中心频率和接收增益。"""

import csv
import json
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.cleaning.review import iter_file_sha256
from src.utils.files import compute_file_sha256, write_csv
from .detection_metrics import SOURCES
from .snr_dataset import sample_key
from .snr_estimation import Grid, HOP, N_FFT, SAMPLE_EPS, band_bins, frame_runs, power_prefix, prefix_power, spectrum
from .snr_parallel import run_jobs

MAX_DELTA_DB = 1.0
DELTA_EPS = 1e-12
PAIR_FIELDS = ("source", "rf_channel", "delta_db", "positive_file", "positive_idx", "negative_file", "negative_idx")
PAIR_FILE = "approximate_pairs.csv"


def _queries(grid, positives):
    bounds = [band_bins(grid, p["band_hz"]) for p in positives]
    columns = sorted({c for band in bounds for c in band})
    index = {c: i for i, c in enumerate(columns)}
    queries = [(p["source_file"], float(p["p_off"]), index[lo], index[hi], frame_runs(grid, p["off_s"]))
               for p, (lo, hi) in zip(positives, bounds)]
    return columns, queries


def _cost_column(data, job):
    candidate, columns, queries, penalty = job
    spec = spectrum(data.read_iq(candidate), data.sample_rate)
    prefix = power_prefix(spec, columns)
    costs = np.full(len(queries), penalty, dtype=np.float64)
    for i, (source_file, reference, lo, hi, runs) in enumerate(queries):
        if candidate["source_file"] == source_file:
            continue
        power = prefix_power(prefix, lo, hi, runs)
        if power > 0:
            delta = abs(10 * math.log10(reference / power))
            if delta <= MAX_DELTA_DB + DELTA_EPS:
                costs[i] = delta
    return costs


def match_negatives(positives: list[dict], negatives: list[dict], data, *, pool=None) -> list[dict]:
    """每类负例独立做一对一匹配，先最大化配对数，再最小化总本底差。"""
    rows = positives + negatives
    if len({r["split"] for r in rows}) > 1:
        raise ValueError("Cannot match across data splits")
    if len({sample_key(r) for r in rows}) != len(rows):
        raise ValueError("Duplicate physical sample in matching data")
    if any(int(r["detection_label"]) != 1 for r in positives) or any(
        int(r["detection_label"]) != 0 or r["negative_source"] not in SOURCES for r in negatives
    ):
        raise ValueError("Invalid label or negative source for matching")

    matches = []
    # 固定矩阵行列顺序，等价最优解不随 CSV 排列变化。
    for rf in sorted({int(r["rf_channel"]) for r in positives}):
        pos = sorted((r for r in positives if int(r["rf_channel"]) == rf), key=sample_key)
        grid = Grid(data.sample_rate, data.dataset.sample_length)
        columns, queries = _queries(grid, pos)
        for source in SOURCES:
            neg = sorted((r for r in negatives if int(r["rf_channel"]) == rf
                          and r["negative_source"] == source), key=sample_key)
            if not neg:
                continue
            # 一条无效边的代价超过全部有效边的总和，矩阵仍在主进程统一求解。
            penalty = min(len(pos), len(neg)) * MAX_DELTA_DB + 1
            jobs = [(candidate, columns, queries, penalty) for candidate in neg]
            costs = run_jobs(data, _cost_column, jobs, f"匹配 RF{rf} {source}", pool)
            cost = np.column_stack(costs)
            ii, jj = linear_sum_assignment(cost)
            for i, j in zip(ii, jj):
                if cost[i, j] < penalty:
                    matches.append(dict(positive=pos[i], negative=neg[j], delta_db=float(cost[i, j])))
    return matches


def pairing_metadata(data, manifest, negatives):
    # 负例分配依赖全部候选。即使未配对的归档发生变化，也需要重新求解。
    files = {r["source_file"]: data.dataset.index[data.indices[sample_key(r)]].path for r in negatives}
    return dict(
        matching="approximate_same_rf_1db", pairing_version=1,
        pairing_params=dict(sample_rate=data.sample_rate, n_samples=data.dataset.sample_length,
                            n_fft=N_FFT, hop=HOP, window="periodic_hann", power="two_sided_linear",
                            sample_eps=SAMPLE_EPS, max_delta_db=MAX_DELTA_DB, delta_eps=DELTA_EPS),
        manifest_sha256=compute_file_sha256(manifest), split_sha256=data.split_sha256,
        negative_h5_sha256=dict(zip(files, iter_file_sha256(list(files.values())))),
    )


def write_pairs(output, pairs):
    rows = []
    for p in pairs:
        a, b = p["positive"], p["negative"]
        rows.append(dict(source=b["negative_source"], rf_channel=a["rf_channel"], delta_db=p["delta_db"],
                         positive_file=a["source_file"], positive_idx=a["source_sample_idx"],
                         negative_file=b["source_file"], negative_idx=b["source_sample_idx"]))
    write_csv(output / PAIR_FILE, rows, PAIR_FIELDS)
    return compute_file_sha256(output / PAIR_FILE)


def _read_pairs(directory, metadata, positives, negatives):
    info = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    path = directory / PAIR_FILE
    expected = dict(metadata, experiment="snr", eligible=len(positives), pairs_sha256=compute_file_sha256(path))
    if not isinstance(info, dict):
        raise ValueError("invalid summary.json")
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f"{key} mismatch")

    pos = {sample_key(r): r for r in positives}
    neg = {sample_key(r): r for r in negatives}
    used = set()
    counts = dict.fromkeys(SOURCES, 0)
    pairs = []
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != list(PAIR_FIELDS):
            raise ValueError("invalid pair CSV header")
        for row in reader:
            source, rf = row["source"], int(row["rf_channel"])
            a = row["positive_file"], int(row["positive_idx"]), rf
            b = row["negative_file"], int(row["negative_idx"]), rf
            delta = float(row["delta_db"])
            if (None in row or source not in SOURCES or a not in pos or b not in neg
                    or neg[b]["negative_source"] != source or a[0] == b[0] or (source, a) in used
                    or not 0 <= delta <= MAX_DELTA_DB + DELTA_EPS):
                raise ValueError(f"invalid pair at line {reader.line_num}")
            used.add((source, a))
            counts[source] += 1
            pairs.append(dict(positive=pos[a], negative=neg.pop(b), delta_db=delta))
    if counts != info.get("matched"):
        raise ValueError("matched counts mismatch")
    return pairs


def reuse_pairs(directory, metadata, positives, negatives):
    try:
        return _read_pairs(directory, metadata, positives, negatives)
    except (OSError, ValueError, TypeError, csv.Error) as exc:
        raise ValueError(f"配对校验失败，请去掉 --reuse-pairs-from 重新匹配：{exc}") from exc
