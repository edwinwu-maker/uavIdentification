r"""按原始 MAT 划分本轮冻结的图传检测 IQ，整对排除清洗盲审。在仓库根目录运行：

data=~/Desktop/DroneRFa_detection_iq
python scripts/split_detection_iq.py --positive-dir "$data/positive" --negative-dir "$data/negative" \
  --audit-csv outputs/S2_A1_seed43_760_oc5c/audit/audit.csv \
  --output-dir outputs/splits/detection_iq_seed42
"""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cleaning.manifest import iter_validated_physical_csv, validate_separate_dirs
from src.data.detection_iq_dataset import DetectionIQDataset, DetectionIQSample
from src.data.detection_iq_splits import SPLIT_NAMES, iq_sample_record, load_detection_iq_splits
from src.data.labels import BACKGROUND_LABEL
from src.utils.files import compute_file_sha256, write_csv, write_json


SEED = 42
RATIOS = np.array([0.6, 0.2, 0.2])
# 固定本轮各距离按 6:2:2 取整时的余数归属，顺序为 train、val、test。
DISTANCE_COUNTS = {
    "D00": (879, 294, 293),
    "D01": (591, 197, 197),
    "D10": (398, 132, 132),
    "unknown": (591, 197, 198),
}
POSITIVE_RF_COUNTS = {0: (1338, 446, 446), 1: (1121, 374, 374)}


@dataclass(frozen=True)
class Source:
    source_file: str
    original_label: int
    distance: str
    positive_rf: int | None
    pairs: int

    @property
    def stratum(self) -> str:
        if self.positive_rf is None:
            return "background"
        return f"T{self.original_label:04b}/{self.distance}/RF{self.positive_rf}"


def _audit_pairs(path: Path) -> set[tuple[str, int]]:
    # 只取物理身份，原盲审的 .h5 与 IQ 清单中的 .mat 按文件主名对齐。
    channels = defaultdict(set)
    for *_, (file_id, ch, idx) in iter_validated_physical_csv(
        path, required_columns=("source_file", "rf_channel", "source_sample_idx"), label="Cleaning audit",
    ):
        pair = file_id, idx
        if ch in channels[pair]:
            raise ValueError(f"Duplicate audit channel: {pair}, RF{ch}")
        channels[pair].add(ch)
    if any(value != {0, 1} for value in channels.values()):
        raise ValueError("Expected paired RF0/RF1 cleaning audit")
    return set(channels)


def _collect_sources(index: list[DetectionIQSample], audit: set[tuple[str, int]]):
    by_file = defaultdict(lambda: defaultdict(list))
    for sample in index:
        by_file[sample.source_file][sample.source_sample_idx].append(sample)

    sources, kept, excluded = [], [], []
    for name, slices in sorted(by_file.items()):
        file_id = Path(name).stem
        label = next(iter(slices.values()))[0].original_label
        background = label == BACKGROUND_LABEL
        channels = set()
        count = 0
        for idx, pair in sorted(slices.items()):
            pair.sort(key=lambda s: s.rf_channel)
            if (
                [s.rf_channel for s in pair] != [0, 1]
                or sum(s.detection_label for s in pair) != (0 if background else 1)
            ):
                raise ValueError(f"Invalid IQ pair: {name}, slice {idx}")
            if (file_id, idx) in audit:
                excluded.extend(pair)
                continue
            kept.extend(pair)
            count += 1
            channels.update(s.rf_channel for s in pair if s.detection_label)

        if not count or (not background and len(channels) != 1):
            raise ValueError(f"Empty source or multiple positive RF channels after audit exclusion: {name}")
        # 仅从文件名提取距离。通道来自正样本的物理索引，背景不参与距离分层。
        distance = next((t for t in file_id.split("_") if t in ("D00", "D01", "D10")), "unknown")
        sources.append(Source(name, label, "" if background else distance, next(iter(channels), None), count))
    return sources, kept, excluded


def _assign_files(sources: list[Source]) -> dict[str, str]:
    """本轮 V2 配额。每列代表一个 MAT，三组二元变量依次对应 train、val、test。"""
    n = len(sources)
    order = np.random.default_rng(SEED).permutation(n)
    files = [sources[i] for i in order]
    labels = np.array([f.original_label for f in files])
    distances = np.array([f.distance for f in files])
    rf = np.array([f.positive_rf if f.positive_rf is not None else -1 for f in files])
    strata = np.array([f.stratum for f in files])
    pairs = np.array([f.pairs for f in files])
    bg = labels == BACKGROUND_LABEL
    uav = ~bg
    if (
        (n, bg.sum(), pairs[uav].sum(), pairs[bg].sum()) != (341, 16, 4099, 230)
        or len(set(labels[uav])) != 14 or len(set(zip(labels[uav], distances[uav]))) != 24
        or len(set(strata[uav])) != 40
    ):
        raise ValueError("IQ archive does not match the frozen V2 file, pair or stratum counts")

    rows = [np.tile(np.eye(n), (1, 3))]
    lower, upper = [1] * n, [1] * n

    def constrain(weights, low, high=None):
        rows.append(np.kron(np.eye(3), weights))
        lower.extend(low)
        upper.extend(low if high is None else high)

    def proportional(weights, tolerance=0):
        target = weights.sum() * RATIOS
        if tolerance:
            # 先取整，避免恰好位于整数边界的配额受浮点误差影响。
            constrain(weights, np.ceil(target - tolerance - 1e-7), np.floor(target + tolerance + 1e-7))
        else:
            constrain(weights, np.maximum(1, np.floor(target)), np.ceil(target))

    constrain(uav, [195, 65, 65])
    constrain(bg, [10, 3, 3])
    # 背景每对都是两条负样本。验证、测试各 44 对，训练保留所有录波长度。
    constrain(pairs * bg, [142, 44, 44])
    for length in np.unique(pairs[bg]):
        mask = bg & (pairs == length)
        constrain(mask, [1, 0, 0], [mask.sum()] * 3)

    for key in sorted(set(strata[uav])):
        mask = strata == key
        if key == "T1011/unknown/RF1":
            # 只有两个文件，优先保留训练与独立测试覆盖。
            constrain(mask, [1, 0, 1])
            constrain(pairs * mask, [15, 0, 13])
        elif key == "T1001/D10/RF1":
            constrain(mask, [1, 1, 1])
            constrain(pairs * mask, [5, 1, 2])
        else:
            proportional(mask)

    for label in sorted(set(labels[uav])):
        mask = labels == label
        proportional(mask)
        proportional(pairs * mask, tolerance=3)
    for label, distance in sorted(set(zip(labels[uav], distances[uav]))):
        proportional((labels == label) & (distances == distance))
    for distance, ch in sorted(set(zip(distances[uav], rf[uav]))):
        weights = pairs * ((distances == distance) & (rf == ch))
        proportional(weights, tolerance=0.02 * weights.sum())
    for distance, counts in DISTANCE_COUNTS.items():
        mask = distances == distance
        proportional(mask)
        constrain(pairs * mask, counts)
    # 整对分配后两路总行数天然相等，需单独平衡正样本通道。
    for ch, counts in POSITIVE_RF_COUNTS.items():
        proportional(rf == ch)
        constrain(pairs * (rf == ch), counts)

    # 仅求满足所有配额的可行解。对侧负样本随正样本整文件移动。
    matrix = csr_matrix(np.vstack(rows))
    result = milp(
        np.zeros(3 * n), integrality=1, bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, lower, upper),
    )
    if not result.success:
        raise ValueError(f"Cannot satisfy frozen IQ split constraints: {result.message}")
    solution = np.rint(result.x).astype(int)
    totals = matrix @ solution
    if np.any(totals < lower) or np.any(totals > upper):
        raise ValueError("Rounded IQ split violates constraints")
    choices = solution.reshape(3, n).argmax(axis=0)
    return {f.source_file: SPLIT_NAMES[i] for f, i in zip(files, choices)}


def _split_stats(files: list[Source]) -> dict:
    positives = [f for f in files if f.positive_rf is not None]
    background = 2 * sum(f.pairs for f in files if f.positive_rf is None)
    by_model, by_distance, by_rf, by_distance_rf = Counter(), Counter(), Counter(), Counter()
    for f in positives:
        by_model[f"T{f.original_label:04b}"] += f.pairs
        by_distance[f.distance] += f.pairs
        by_rf[f"RF{f.positive_rf}"] += f.pairs
        by_distance_rf[f"{f.distance}/RF{f.positive_rf}"] += f.pairs
    count = sum(by_model.values())
    return {
        "num_files": len(files), "uav_files": len(positives), "background_files": len(files) - len(positives),
        "num_samples": 2 * count + background, "positive": count, "paired_opposite": count, "background": background,
        "positive_by_model": by_model, "positive_by_distance": by_distance, "positive_by_rf": by_rf,
        "positive_by_distance_rf": by_distance_rf,
        "uav_files_by_stratum": Counter(f.stratum for f in positives),
    }


def _write_split(root, dataset, sources, kept, excluded, assignments, input_sha256):
    files = [
        dict(source_file=f.source_file, original_label=f.original_label, distance=f.distance,
             positive_rf_channel=f.positive_rf, pairs=f.pairs, split=assignments[f.source_file])
        for f in sources
    ]
    samples = [dict(iq_sample_record(s), split=assignments[s.source_file]) for s in kept]
    audit = [iq_sample_record(s) for s in excluded]
    hashes = {}
    for name, records in (("file_split.csv", files), ("sample_split.csv", samples), ("excluded_audit.csv", audit)):
        write_csv(root / name, records, records[0].keys())
        hashes[name] = compute_file_sha256(root / name)

    summary = {
        "seed": SEED, "ratios": dict(zip(SPLIT_NAMES, RATIOS.tolist())),
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "sample_length": dataset.sample_length, "sample_rate": dataset.sample_rate,
        "input_sha256": input_sha256, "output_sha256": hashes,
        "archive_samples": len(dataset), "excluded_audit_pairs": len(excluded) // 2,
        "total": _split_stats(sources),
        "splits": {
            name: _split_stats([f for f in sources if assignments[f.source_file] == name])
            for name in SPLIT_NAMES
        },
    }
    all_strata = summary["total"]["uav_files_by_stratum"].keys()
    for stats in summary["splits"].values():
        stats["missing_uav_strata"] = sorted(all_strata - stats["uav_files_by_stratum"].keys())
    write_json(root / "split_summary.json", summary)
    # 发布前走一次真实加载路径，核对每个归档行及盲审排除范围。
    load_detection_iq_splits(dataset, root)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="生成固定 seed 42 的图传检测 IQ 划分（V2）")
    parser.add_argument("--positive-dir", type=Path, required=True, help="图传正样本归档目录")
    parser.add_argument("--negative-dir", type=Path, required=True, help="背景和对侧负样本归档目录")
    parser.add_argument("--audit-csv", type=Path, required=True, help="原独立双路盲审 audit.csv")
    parser.add_argument("--output-dir", type=Path, required=True, help="新建的划分目录，不覆盖已有结果")
    args = parser.parse_args(argv)
    positive, negative, audit_path, output = (
        p.expanduser().resolve() for p in (args.positive_dir, args.negative_dir, args.audit_csv, args.output_dir)
    )
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite IQ split: {output}")
    for path in (positive, negative):
        validate_separate_dirs(path, output)
    audit = _audit_pairs(audit_path)
    with closing(DetectionIQDataset(positive, negative)) as dataset:
        sources, kept, excluded = _collect_sources(dataset.index, audit)
        if len(audit) != 998 or len(excluded) != 2 * 627:
            raise ValueError("Expected 998 audit pairs with 627 pairs in the IQ archive")
        inputs = {
            "positive_manifest": compute_file_sha256(positive / "manifest.csv"),
            "negative_manifest": compute_file_sha256(negative / "manifest.csv"),
            "audit": compute_file_sha256(audit_path),
            "cleaning_manifest": dataset.cleaning_manifest_sha256,
        }
        assignments = _assign_files(sources)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            pending = Path(tmp) / "split"
            _write_split(pending, dataset, sources, kept, excluded, assignments, inputs)
            pending.rename(output)
    print(f"{output} | {len(sources)} 个 MAT | 排除 {len(excluded) // 2} 对盲审 | 保留 {len(kept)} 条")


if __name__ == "__main__":
    main()
