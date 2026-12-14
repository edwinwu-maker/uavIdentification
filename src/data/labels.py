"""DroneRFa 类别编码和原始标签。"""

import os

BACKGROUND_LABEL = 0
UAV_LABELS = tuple(range(1, 17))
CONTROLLER_LABELS = tuple(range(17, 25))
DEFAULT_CLEANING_LABELS = (1, 4, 6, 8, 10, 11, 12, 13, 14, 15, 16)

DRONE_CLASS_CODES = tuple(f"T{label:04b}" for label in (BACKGROUND_LABEL, *UAV_LABELS))
CONTROLLER_CLASS_CODES = tuple(f"T{label:b}" for label in CONTROLLER_LABELS)
ALL_LABEL_MAPPING = {
    class_code: label
    for label, class_code in enumerate((*DRONE_CLASS_CODES, *CONTROLLER_CLASS_CODES))
}
DATASET_CLASS_CODES = frozenset(ALL_LABEL_MAPPING)
# 保留全部 17 类（T0000 背景与 T0001-T10000 无人机），仅排除 T10001-T11000 飞控器；
# T0001 与其他低质量类统一进入 DeepCluster 清洗流程判定去留。
EXCLUDED_CLASS_CODES: frozenset[str] = frozenset()
NUM_ORIGINAL_CLASSES = len(DRONE_CLASS_CODES)
# 保留 T 编码的原始整数标签；连续模型标签由 ClassMapping 生成。
LABEL_MAPPING = {
    class_code: label for label, class_code in enumerate(DRONE_CLASS_CODES)
    if class_code not in EXCLUDED_CLASS_CODES
}
NON_RESEARCH_CLASS_CODES = frozenset(DATASET_CLASS_CODES - frozenset(LABEL_MAPPING))
RESEARCH_LABELS = tuple(LABEL_MAPPING.values())


def parse_label(mat_file: str, *, include_all_classes: bool = False) -> int:
    """从 DroneRFa 文件名解析原始整数类别标签（如 T0010 -> 2）；include_all_classes=True 时支持全部 25 类。"""
    drone_code = os.path.basename(mat_file).split("_")[0]
    mapping = ALL_LABEL_MAPPING if include_all_classes else LABEL_MAPPING
    return mapping[drone_code]
