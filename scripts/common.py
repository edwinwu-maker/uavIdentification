"""监督训练与评估的公共参数及默认路径解析。"""

import argparse
import os

from src.utils.device import default_device
from src.utils.paths import FeaturePaths, add_exclusion_suffix, default_h5_dir, feature_paths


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


def resolve_common_feature_paths(args: argparse.Namespace) -> FeaturePaths:
    """按所选特征与排除类别补齐 data_dir、model_path 与 split_manifest。"""
    config = feature_paths(args.feature)
    args.data_dir = os.path.expanduser(args.data_dir) if args.data_dir is not None else default_h5_dir(args.feature)
    args.model_path = (
        os.path.expanduser(args.model_path)
        if args.model_path is not None
        else add_exclusion_suffix(config.model_name, args.exclude_labels)
    )
    args.split_manifest = os.path.expanduser(args.split_manifest)
    return config
