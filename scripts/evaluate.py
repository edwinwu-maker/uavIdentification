"""Evaluate ResNet on pre-computed DroneRFa features.

Usage:
  python scripts/evaluate.py --feature stft --data-dir ~/Desktop/dataset/DroneRFa_stft_16class_h5 --model-path outputs/models/best_stft_16class_model.pth --split-manifest outputs/splits/full_16class_seed42.csv
  python scripts/evaluate.py --feature scf --data-dir ~/Desktop/dataset/DroneRFa_scf_16class_h5 --model-path outputs/models/best_scf_16class_model.pth --split-manifest outputs/splits/full_16class_seed42.csv
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from scripts.common import add_common_train_eval_args, resolve_common_feature_paths
from src.data.class_filter import RemappedSubset, build_class_mapping
from src.data.h5_dataset import load_feature_dataset
from src.data.labels import NUM_ORIGINAL_CLASSES
from src.data.loader import build_dataloader
from src.data.splits import load_test_subset
from src.evaluation.evaluator import evaluate
from src.evaluation.metrics import compute_metrics, save_confusion_matrix_image
from src.models import DroneRFaResNet18
from src.training.model_io import load_model
from src.utils.device import setup_device
from src.utils.logger import log_current_command, logger
from src.utils.paths import add_exclusion_suffix, feature_paths, figures_dir, metrics_dir

BATCH_SIZE = 64


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ResNet on pre-computed DroneRFa features", allow_abbrev=False)
    add_common_train_eval_args(parser, default_batch_size=BATCH_SIZE)
    parser.add_argument("--cm-image-path", type=str, default=None, help="Path to save confusion matrix image")
    args = parser.parse_args(argv)
    config = resolve_common_feature_paths(args)
    args.cm_image_path = (
        os.path.expanduser(args.cm_image_path)
        if args.cm_image_path is not None
        else add_exclusion_suffix(figures_dir() / config.cm_image_name, args.exclude_labels)
    )
    return args


def main() -> None:
    args = parse_args()
    log_current_command(logger)
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("batch-size must be positive and num-workers must be non-negative")
    if not Path(args.split_manifest).is_file():
        raise FileNotFoundError(f"Split manifest does not exist: {args.split_manifest}")

    device = setup_device(args.device, logger)
    dataset = load_feature_dataset(args.feature, args.data_dir)
    try:
        logger.info("Loaded %d %s samples from %d .h5 files in %s",
                    len(dataset), args.feature, len({s.path for s in dataset.index}), args.data_dir)

        test_ds = load_test_subset(dataset, manifest_path=args.split_manifest)
        mapping = build_class_mapping(NUM_ORIGINAL_CLASSES, args.exclude_labels)
        test_ds = RemappedSubset(test_ds, mapping)
        logger.info("Class mapping (model -> original): %s", mapping.original_labels)
        logger.info(
            "Loaded test split from %s: %d files, %d samples",
            args.split_manifest, len({dataset.index[i].path for i in test_ds.indices}), len(test_ds),
        )

        test_loader = build_dataloader(
            test_ds, batch_size=args.batch_size, num_workers=args.num_workers, device=device, shuffle=False
        )
        model = DroneRFaResNet18(num_classes=mapping.num_classes).to(device)
        logger.info("Loading model from %s", args.model_path)
        model.load_state_dict(load_model(args.model_path, map_location=device))

        test_loss, _test_acc, preds, labels = evaluate(
            model, test_loader, nn.CrossEntropyLoss(), device, desc="Testing", return_predictions=True
        )
        metrics = compute_metrics(preds, labels)
        logger.info("=" * 55)
        logger.info("%s Test Results: Acc=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | Loss=%.4f",
                    args.feature.upper(), metrics["accuracy"], metrics["precision"],
                    metrics["recall"], metrics["f1"], test_loss)
        logger.info("=" * 55)

        cm = confusion_matrix(labels, preds, labels=range(mapping.num_classes))
        metric_path = metrics_dir()
        metric_path.mkdir(parents=True, exist_ok=True)
        cm_path = Path(add_exclusion_suffix(metric_path / feature_paths(args.feature).cm_array_name, args.exclude_labels))
        np.save(cm_path, cm)
        logger.info("Confusion matrix saved to %s", cm_path)

        cm_image_path = Path(args.cm_image_path)
        cm_image_path.parent.mkdir(parents=True, exist_ok=True)
        save_confusion_matrix_image(cm, cm_image_path, class_labels=mapping.original_labels)
        logger.info("Confusion matrix image saved to %s", cm_image_path)
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
