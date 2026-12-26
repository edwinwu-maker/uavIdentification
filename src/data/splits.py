import csv
import os
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset

from src.utils.files import write_csv

__all__ = ["load_test_file_ids", "load_test_subset", "prepare_training_split"]

SPLIT_NAMES = ("train", "val", "test")


def _shuffled_files_by_class(file_labels: dict[str, int], seed: int) -> list[tuple[int, list[str]]]:
    """按类别分组，并使用 seed + label 对每类文件做确定性随机排序。"""
    grouped: dict[int, list[str]] = defaultdict(list)
    for file_id, label in file_labels.items():
        grouped[label].append(file_id)
    result: list[tuple[int, list[str]]] = []
    for label in sorted(grouped):
        file_ids = sorted(grouped[label])
        generator = torch.Generator().manual_seed(seed + label)
        order = torch.randperm(len(file_ids), generator=generator).tolist()
        result.append((label, [file_ids[i] for i in order]))
    return result


def _compute_file_split_counts(file_count: int, *, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    """计算单类的 (train, val, test) 文件数，确保三者均至少为 1。"""
    if file_count < 3:
        raise ValueError("File-level split requires at least 3 files per class")
    train_count = max(1, int(file_count * train_ratio))
    val_count = max(1, int(file_count * val_ratio))
    if train_count + val_count >= file_count:
        train_count, val_count = file_count - 2, 1
    return train_count, val_count, file_count - train_count - val_count


def _build_file_split(
    file_labels: dict[str, int],
    *,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, str]:
    """按类别随机划分文件到 train/val/test，固定 seed 可复现。"""
    split_by_file: dict[str, str] = {}
    for _label, file_ids in _shuffled_files_by_class(file_labels, seed):
        train_count, val_count, _ = _compute_file_split_counts(
            len(file_ids), train_ratio=train_ratio, val_ratio=val_ratio
        )
        val_end = train_count + val_count
        split_by_file.update(dict.fromkeys(file_ids[:train_count], "train"))
        split_by_file.update(dict.fromkeys(file_ids[train_count:val_end], "val"))
        split_by_file.update(dict.fromkeys(file_ids[val_end:], "test"))
    return split_by_file


def _select_files_per_class(
    file_labels: dict[str, int],
    *,
    files_per_class: int | None,
    seed: int,
) -> dict[str, int]:
    """按类别随机抽取指定数量文件；files_per_class 为 None 时返回全部。"""
    if files_per_class is None:
        return dict(file_labels)
    if files_per_class <= 0:
        raise ValueError("files_per_class must be positive")
    selected: dict[str, int] = {}
    for label, file_ids in _shuffled_files_by_class(file_labels, seed):
        if len(file_ids) < files_per_class:
            raise ValueError(f"Class {label} has {len(file_ids)} files, but files_per_class={files_per_class}")
        selected.update(dict.fromkeys(file_ids[:files_per_class], label))
    return selected


def _load_file_split_manifest(
    manifest_path: str | os.PathLike[str],
    file_labels: dict[str, int],
    *,
    files_per_class: int | None,
    include_labels: set[int] | None = None,
) -> dict[str, str]:
    """读取并严格校验已有 CSV manifest，可选按类别筛选。"""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Split manifest does not exist: {path}")

    file_id_to_split: dict[str, str] = {}
    manifest_labels: dict[str, int] = {}
    with path.open(newline="", encoding="utf-8") as file_obj:
        reader = csv.DictReader(file_obj)
        if reader.fieldnames is None or not {"file_id", "label", "split"}.issubset(reader.fieldnames):
            raise ValueError("Split manifest must contain columns: file_id, label, split")
        for row in reader:
            file_id, split_name = row["file_id"], row["split"]
            if split_name not in SPLIT_NAMES:
                raise ValueError(f"Unknown split '{split_name}' for file {file_id}")
            if file_id in file_id_to_split:
                raise ValueError(f"Duplicate file_id in split manifest: {file_id}")
            file_id_to_split[file_id] = split_name
            manifest_labels[file_id] = int(row["label"])

    if not file_id_to_split:
        raise ValueError(f"Split manifest is empty: {path}")

    missing = sorted(set(file_id_to_split) - set(file_labels))
    if missing:
        raise ValueError(f"Split manifest contains files missing from the dataset: {missing[:5]}")
    mismatched = sorted(fid for fid, lbl in manifest_labels.items() if file_labels[fid] != lbl)
    if mismatched:
        raise ValueError(f"Split manifest labels do not match the dataset: {mismatched[:5]}")

    dataset_labels = set(file_labels.values())
    if include_labels is not None:
        dataset_labels &= include_labels
        file_id_to_split = {fid: sp for fid, sp in file_id_to_split.items() if manifest_labels[fid] in include_labels}
        manifest_labels = {fid: lbl for fid, lbl in manifest_labels.items() if lbl in include_labels}

    manifest_label_set = set(manifest_labels.values())
    if manifest_label_set != dataset_labels:
        raise ValueError(
            "Split manifest class labels do not match the dataset: "
            f"missing={sorted(dataset_labels - manifest_label_set)}, "
            f"extra={sorted(manifest_label_set - dataset_labels)}"
        )

    grouped_splits: dict[int, set[str]] = defaultdict(set)
    for file_id, split_name in file_id_to_split.items():
        grouped_splits[manifest_labels[file_id]].add(split_name)
    incomplete = {
        lbl: sorted(set(SPLIT_NAMES) - grouped_splits[lbl])
        for lbl in sorted(dataset_labels)
        if grouped_splits[lbl] != set(SPLIT_NAMES)
    }
    if incomplete:
        raise ValueError(f"Each class in the split manifest must contain train, val, and test files: {incomplete}")

    if files_per_class is not None:
        grouped_counts = Counter(manifest_labels.values())
        invalid = {
            lbl: grouped_counts[lbl] for lbl in sorted(set(file_labels.values()))
            if grouped_counts[lbl] != files_per_class
        }
        if invalid:
            raise ValueError(f"Split manifest file counts do not match files_per_class={files_per_class}: {invalid}")
    return file_id_to_split


def _collect_file_labels(path_labels: Iterable[tuple[str, int]]) -> tuple[list[str], dict[str, int]]:
    """按样本顺序记录文件 ID，每个路径仅解析一次，同时校验同文件标签一致。"""
    ids_by_path: dict[str, str] = {}
    file_ids, file_labels = [], {}
    for path, label in path_labels:
        if path not in ids_by_path:
            ids_by_path[path] = Path(path).stem
        file_id = ids_by_path[path]
        if file_labels.setdefault(file_id, label) != label:
            raise ValueError(f"File has multiple labels: {file_id}")
        file_ids.append(file_id)
    return file_ids, file_labels


def prepare_training_split(
    dataset: Dataset,
    *,
    manifest_path: str | os.PathLike[str],
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
    files_per_class: int | None = None,
) -> tuple[Subset, Subset, Subset]:
    """按 H5 源文件创建或复用 CSV manifest，返回 (train, val, test) Subset。"""
    file_ids, file_labels = _collect_file_labels((entry.path, entry.label) for entry in dataset.index)
    if Path(manifest_path).is_file():
        split_by_file = _load_file_split_manifest(manifest_path, file_labels, files_per_class=files_per_class)
    else:
        selected = _select_files_per_class(file_labels, files_per_class=files_per_class, seed=seed)
        split_by_file = _build_file_split(selected, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed)
        rows = [{"file_id": fid, "label": selected[fid], "split": split_by_file[fid]} for fid in sorted(selected)]
        write_csv(manifest_path, rows, ["file_id", "label", "split"])

    indices = {name: [] for name in SPLIT_NAMES}
    for idx, file_id in enumerate(file_ids):
        split_name = split_by_file.get(file_id)
        if split_name is not None:
            indices[split_name].append(idx)
    return Subset(dataset, indices["train"]), Subset(dataset, indices["val"]), Subset(dataset, indices["test"])


def load_test_file_ids(
    path_labels: list[tuple[str, int]],
    *,
    manifest_path: str | os.PathLike[str],
    include_labels: list[int] | tuple[int, ...] | set[int] | None = None,
) -> set[str]:
    """严格读取已有 manifest，返回测试集 file_id 集合。"""
    _, file_labels = _collect_file_labels(path_labels)
    split_by_file = _load_file_split_manifest(
        manifest_path, file_labels, files_per_class=None,
        include_labels=None if include_labels is None else set(include_labels),
    )
    return {fid for fid, split_name in split_by_file.items() if split_name == "test"}


def load_test_subset(dataset: Dataset, *, manifest_path: str | os.PathLike[str]) -> Subset:
    """严格按已有 manifest 返回预计算特征测试子集。"""
    file_ids, file_labels = _collect_file_labels((entry.path, entry.label) for entry in dataset.index)
    split_by_file = _load_file_split_manifest(manifest_path, file_labels, files_per_class=None)
    test_indices = [idx for idx, fid in enumerate(file_ids) if split_by_file.get(fid) == "test"]
    if not test_indices:
        raise ValueError("No test samples available from the split manifest")
    return Subset(dataset, test_indices)
