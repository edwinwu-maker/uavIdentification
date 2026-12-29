"""读回冻结的图传检测 IQ 划分，按物理样本身份映射到当前归档索引。"""

import json
from pathlib import Path

from torch.utils.data import Subset

from src.data.detection_iq_dataset import DetectionIQDataset, DetectionIQSample
from src.utils.files import compute_file_sha256, read_csv_records

SPLIT_NAMES = ("train", "val", "test")


def iq_sample_record(sample: DetectionIQSample) -> dict[str, str]:
    """正负目录可能有同名 H5，保留二分类标签和相对路径，允许整体迁移归档。"""
    return {
        "source_file": sample.source_file,
        "source_sample_idx": str(sample.source_sample_idx),
        "rf_channel": str(sample.rf_channel),
        "original_label": str(sample.original_label),
        "detection_label": str(sample.detection_label),
        "negative_source": sample.negative_source or "",
        "output_file": f"{sample.path.parent.name}/{sample.path.name}",
        "output_row_idx": str(sample.output_row_idx),
    }


def load_detection_iq_splits(
    dataset: DetectionIQDataset, split_dir: str | Path,
) -> tuple[Subset, Subset, Subset]:
    """校验三份清单，返回共享同一 IQ 归档的 train、val、test，排除盲审整对。"""
    root = Path(split_dir).expanduser()
    summary = json.loads((root / "split_summary.json").read_text(encoding="utf-8"))
    if (
        summary["input_sha256"]["cleaning_manifest"] != dataset.cleaning_manifest_sha256
        or summary["sample_length"] != dataset.sample_length
        or summary["sample_rate"] != dataset.sample_rate
    ):
        raise ValueError("IQ archive and frozen split use different cleaning manifests or sampling settings")
    for name in ("file_split.csv", "sample_split.csv", "excluded_audit.csv"):
        if compute_file_sha256(root / name) != summary["output_sha256"][name]:
            raise ValueError(f"Frozen IQ split checksum mismatch: {name}")

    by_file = {}
    for row in read_csv_records(root / "file_split.csv"):
        source, split = row["source_file"], row["split"]
        if source in by_file or split not in SPLIT_NAMES:
            raise ValueError(f"Invalid IQ file assignment: {source} -> {split}")
        by_file[source] = split

    # IQ 归档允许重排 manifest.csv，不能用生成划分时的全局行号定位样本。
    remaining = {
        (s.source_file, s.source_sample_idx, s.rf_channel): i for i, s in enumerate(dataset.index)
    }
    indices = {name: [] for name in SPLIT_NAMES}
    excluded = set()
    assigned = set()
    for name in ("excluded_audit.csv", "sample_split.csv"):
        for row in read_csv_records(root / name):
            source, idx = row["source_file"], int(row["source_sample_idx"])
            key = source, idx, int(row["rf_channel"])
            i = remaining.pop(key, None)
            split = row.pop("split", None)
            if i is None or iq_sample_record(dataset.index[i]) != row:
                raise ValueError(f"Duplicate or mismatched IQ sample in {name}: {key}")
            if name == "excluded_audit.csv":
                excluded.add((source, idx))
                continue
            if (source, idx) in excluded or split not in indices or by_file.get(source) != split:
                raise ValueError(f"Audit overlap or conflicting IQ split: {key}")
            assigned.add(source)
            indices[split].append(i)

    if remaining or assigned != by_file.keys() or not all(indices.values()):
        raise ValueError("Incomplete IQ split or archive")
    if len(excluded) != summary["excluded_audit_pairs"] or any(
        len(indices[name]) != summary["splits"][name]["num_samples"] for name in SPLIT_NAMES
    ):
        raise ValueError("IQ split counts do not match the summary")
    return tuple(Subset(dataset, indices[name]) for name in SPLIT_NAMES)
