"""Utilities for training on a selected subset of the original classes."""

from dataclasses import dataclass

from torch.utils.data import Dataset

from src.data.labels import RESEARCH_LABELS


@dataclass(frozen=True)
class ClassMapping:
    """原始标签与连续模型标签之间的映射。"""

    original_labels: tuple[int, ...]

    @property
    def num_classes(self) -> int:
        return len(self.original_labels)

    def to_model(self, original_label: int) -> int:
        try:
            return self.original_labels.index(int(original_label))
        except ValueError as exc:
            raise ValueError(f"Original label is excluded: {original_label}") from exc


def build_class_mapping(num_classes: int, excluded_labels: list[int] | tuple[int, ...] | None) -> ClassMapping:
    """从原始标签空间选择研究类别，再应用额外的类别排除。"""
    excluded = set(excluded_labels or ())
    invalid = sorted(label for label in excluded if label < 0 or label >= num_classes)
    if invalid:
        raise ValueError(f"Excluded labels are outside [0, {num_classes - 1}]: {invalid}")
    original_labels = tuple(
        label for label in range(num_classes)
        if label in RESEARCH_LABELS and label not in excluded
    )
    if len(original_labels) < 2:
        raise ValueError("At least two classes must remain after exclusion")
    return ClassMapping(original_labels=original_labels)


class RemappedSubset(Dataset):
    """过滤 Subset 中的类别，并把保留标签映射为连续编号。"""

    def __init__(self, subset, mapping: ClassMapping) -> None:
        self.subset = subset
        self.mapping = mapping
        allowed = set(mapping.original_labels)
        self.indices = [
            index
            for index in subset.indices
            if subset.dataset.index[index].label in allowed
        ]
        if not self.indices:
            raise ValueError("No samples remain after class exclusion")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        feature, original_label = self.subset.dataset[self.indices[index]]
        return feature, original_label.new_tensor(self.mapping.to_model(original_label.item()))
