"""监督训练与评估的公共参数、路径和数据加载。"""

import argparse
from contextlib import closing, contextmanager
import os
from pathlib import Path

from src.data.class_filter import RemappedSubset, build_class_mapping
from src.data.h5_dataset import load_feature_dataset
from src.data.labels import NUM_ORIGINAL_CLASSES
from src.data.loader import build_dataloader
from src.data.splits import load_test_subset, prepare_training_split
from src.utils.device import default_device, setup_device
from src.utils.logger import logger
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


@contextmanager
def feature_loaders(args: argparse.Namespace, *, training: bool):
    """训练可创建文件划分，评估只读已有测试集。退出时统一释放 H5 句柄。"""
    device = setup_device(args.device, logger)
    with closing(load_feature_dataset(args.feature, args.data_dir)) as dataset:
        logger.info("Loaded %d %s samples from %d .h5 files in %s",
                    len(dataset), args.feature, len({s.path for s in dataset.index}), args.data_dir)
        if training:
            reused = Path(args.split_manifest).is_file()
            splits = prepare_training_split(dataset, manifest_path=args.split_manifest, files_per_class=args.files_per_class)
        else:
            splits = (load_test_subset(dataset, manifest_path=args.split_manifest),)

        mapping = build_class_mapping(NUM_ORIGINAL_CLASSES, args.exclude_labels)
        subsets = [RemappedSubset(split, mapping) for split in splits]
        logger.info("Class mapping (model -> original): %s", mapping.original_labels)
        present = {dataset.index[i].label for ds in subsets for i in ds.indices}
        missing = sorted(set(mapping.original_labels) - present)
        if missing:
            logger.warning("Selected data contains labels %s, missing model labels %s", sorted(present), missing)
        files = [len({dataset.index[i].path for i in ds.indices}) for ds in subsets]
        if training:
            logger.info("Split manifest %s: %s", "reused" if reused else "created", args.split_manifest)
            logger.info("Split - train: %d, val: %d, test: %d", *map(len, subsets))
            logger.info("Selected %d files - train: %d, val: %d, test: %d", sum(files), *files)
            # 测试集只参与划分校验及统计，不进入训练。
            subsets = subsets[:2]
        else:
            logger.info("Loaded test split from %s: %d files, %d samples", args.split_manifest, files[0], len(subsets[0]))

        loaders = [
            build_dataloader(ds, batch_size=args.batch_size, num_workers=args.num_workers, device=device,
                             shuffle=training and i == 0)
            for i, ds in enumerate(subsets)
        ]
        yield device, mapping, loaders
