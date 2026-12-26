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

from scripts.common import add_common_train_eval_args, feature_loaders, resolve_common_feature_paths
from src.models import DroneRFaResNet18
from src.training.trainer import train_model
from src.utils.logger import log_current_command, logger

LEARNING_RATE = 0.001
PATIENCE = 10


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet on pre-computed DroneRFa features", allow_abbrev=False)
    add_common_train_eval_args(parser)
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
    with feature_loaders(args, training=True) as (device, mapping, loaders):
        train_loader, val_loader = loaders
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


if __name__ == "__main__":
    main()
