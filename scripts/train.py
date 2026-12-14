"""Train ResNet on pre-computed DroneRFa features.

Usage:
  python scripts/train.py --feature stft --data-dir ~/Desktop/dataset/DroneRFa_stft_16class_h5 --split-manifest outputs/splits/full_16class_seed42.csv --batch-size 64
  python scripts/train.py --feature scf --data-dir ~/Desktop/dataset/DroneRFa_scf_16class_h5 --split-manifest outputs/splits/full_16class_seed42.csv --batch-size 64
  python scripts/train.py --feature scf --data-dir ... --files-per-class 12 --split-manifest outputs/splits/random12_seed42.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn

from scripts.common import add_common_train_eval_args, resolve_common_feature_paths
from src.data.class_filter import RemappedSubset, build_class_mapping
from src.data.h5_dataset import load_feature_dataset
from src.data.labels import NUM_ORIGINAL_CLASSES
from src.data.loader import build_dataloader
from src.data.splits import prepare_training_split
from src.models import DroneRFaResNet18
from src.training.trainer import train_model
from src.utils.device import setup_device
from src.utils.logger import log_current_command, logger

BATCH_SIZE = 64
LEARNING_RATE = 0.001
TRAIN_RATIO = 0.6
VAL_RATIO = 0.2
PATIENCE = 10
SPLIT_SEED = 42


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet on pre-computed DroneRFa features", allow_abbrev=False)
    add_common_train_eval_args(parser, default_batch_size=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--files-per-class", type=int, default=None,
                        help="Randomly select this many source files per class before file-level splitting")
    args = parser.parse_args(argv)
    resolve_common_feature_paths(args)
    return args


def main() -> None:
    args = parse_args()
    log_current_command(logger)
    device = setup_device(args.device, logger)

    dataset = load_feature_dataset(args.feature, args.data_dir)
    try:
        logger.info("Loaded %d %s samples from %d .h5 files in %s",
                    len(dataset), args.feature, len({s.path for s in dataset.index}), args.data_dir)

        manifest_exists = Path(args.split_manifest).is_file()
        train_ds, val_ds, test_ds = prepare_training_split(
            dataset,
            manifest_path=args.split_manifest,
            train_ratio=TRAIN_RATIO,
            val_ratio=VAL_RATIO,
            seed=SPLIT_SEED,
            files_per_class=args.files_per_class,
        )

        mapping = build_class_mapping(NUM_ORIGINAL_CLASSES, args.exclude_labels)
        train_ds, val_ds, test_ds = (RemappedSubset(ds, mapping) for ds in (train_ds, val_ds, test_ds))
        logger.info("Class mapping (model -> original): %s", mapping.original_labels)
        logger.info("Split manifest %s: %s", "reused" if manifest_exists else "created", args.split_manifest)
        logger.info("Split - train: %d, val: %d, test: %d", len(train_ds), len(val_ds), len(test_ds))
        file_counts = [len({dataset.index[i].path for i in ds.indices}) for ds in (train_ds, val_ds, test_ds)]
        logger.info("Selected %d files - train: %d, val: %d, test: %d", sum(file_counts), *file_counts)

        train_loader = build_dataloader(
            train_ds, batch_size=args.batch_size, num_workers=args.num_workers, device=device, shuffle=True
        )
        val_loader = build_dataloader(
            val_ds, batch_size=args.batch_size, num_workers=args.num_workers, device=device, shuffle=False
        )

        model = DroneRFaResNet18(num_classes=mapping.num_classes).to(device)
        result = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=torch.optim.Adam(model.parameters(), lr=args.lr),
            criterion=nn.CrossEntropyLoss(),
            device=device,
            epochs=args.epochs,
            patience=args.patience,
            model_path_or_name=args.model_path,
            logger=logger,
        )
        logger.info("Training complete. Best val_acc: %.4f", result.best_val_acc)
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
