"""STFT 与 SCF/FAM 工作流共享的特征配置、公共 CLI 参数及 DataLoader 构造工具。"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Type

import torch
from torch.utils.data import DataLoader, Dataset

from src.data.class_filter import add_exclusion_suffix
from src.data.h5_dataset import ScfDataset, StftDataset
from src.utils.device import default_device
from src.utils.paths import default_raw_data_dir


@dataclass(frozen=True)
class FeatureConfig:
    """单种特征的数据集类、默认路径和输出文件名配置。"""

    name: str
    dataset_class: Type[Dataset]
    default_data_dir: str
    model_name: str
    cm_array_name: str
    cm_image_name: str


def get_feature_config(feature: str) -> FeatureConfig:
    """按特征标识（stft 或 scf）返回对应配置。"""
    parent = Path(default_raw_data_dir()).parent
    specs = {
        "stft": FeatureConfig(
            name="stft",
            dataset_class=StftDataset,
            default_data_dir=str(parent / "DroneRFa_stft_16class_h5"),
            model_name="best_stft_16class_model.pth",
            cm_array_name="stft_16class_confusion_matrix.npy",
            cm_image_name="stft_16class_confusion_matrix.png",
        ),
        "scf": FeatureConfig(
            name="scf",
            dataset_class=ScfDataset,
            default_data_dir=str(parent / "DroneRFa_scf_16class_h5"),
            model_name="best_scf_16class_model.pth",
            cm_array_name="scf_16class_confusion_matrix.npy",
            cm_image_name="scf_16class_confusion_matrix.png",
        ),
    }
    if feature not in specs:
        raise ValueError(f"Unsupported feature {feature!r}; choose one of: {', '.join(sorted(specs))}")
    return specs[feature]


def add_common_train_eval_args(parser: argparse.ArgumentParser, *, default_batch_size: int = 64) -> None:
    """为 train.py 与 evaluate.py 注册共享命令行参数。"""
    parser.add_argument("--feature", type=str, default="stft", choices=("stft", "scf"))
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing feature .h5 files")
    parser.add_argument("--model-path", type=str, default=None, help="Model weights path or name")
    parser.add_argument("--batch-size", type=int, default=default_batch_size)
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 = main process only)")
    parser.add_argument("--device", type=str, default=default_device(), help="Device, e.g. 'cuda:0', 'mps', 'cpu'")
    parser.add_argument("--split-manifest", type=str, required=True, help="CSV manifest for file-level splitting")
    parser.add_argument("--exclude-labels", type=int, nargs="*", default=None,
                        help="Original class labels to exclude, e.g. --exclude-labels 10 11")


def resolve_common_feature_paths(args: argparse.Namespace) -> FeatureConfig:
    """按所选特征与排除类别补齐 data_dir、model_path 与 split_manifest。"""
    config = get_feature_config(args.feature)
    args.data_dir = os.path.expanduser(args.data_dir) if args.data_dir is not None else config.default_data_dir
    args.model_path = (
        os.path.expanduser(args.model_path)
        if args.model_path is not None
        else add_exclusion_suffix(config.model_name, args.exclude_labels)
    )
    args.split_manifest = os.path.expanduser(args.split_manifest)
    return config


def build_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    shuffle: bool,
) -> DataLoader:
    """构造统一的 PyTorch DataLoader；多进程时自动启用预取与常驻工作进程。"""
    kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "shuffle": shuffle,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = 4
        kwargs["persistent_workers"] = True
    return DataLoader(dataset, **kwargs)
