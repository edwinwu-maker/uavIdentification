"""服务器运行 CH0 BYOL V2 和四组冻结聚类，无需审核标签。

Usage:
  bash scripts/run_ch0_byol.sh
  python scripts/train_stft_ssl.py --data-dir /path/to/stft_h5 --work-dir outputs/CH0_BYOL_test --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.cleaning.clustering import _fit_l2_kmeans
from src.cleaning.dataset import preload_pooled_stft, scan_clean_stft_h5
from src.cleaning.review import compute_dataset_fingerprint, source_identity_to_key
from src.cleaning.signal_features import extract_features, load_model
from src.cleaning.ssl_pretrain import pretrain
from src.models import StftCNN
from src.utils.device import resolve_device, set_random_seed
from src.utils.files import compute_file_sha256, read_csv_records, write_csv, write_json


AL = dict(mod_tau=0.15, stft_time_topk=4, periodicity_alpha=1.0,
          periodicity_target="modulation", mod_embedding_beta=0.5)
SEEDS = (72, 73, 74)


def prepare(data_dir, baseline):
    report = json.loads((baseline / "training_report.json").read_text())
    weights = baseline / "deepcluster.pt"
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    load_model(weights, "cpu")
    if any(checkpoint[k] != v for k, v in AL.items()):
        raise ValueError("Expected CH0 AL architecture")
    samples = [s for s in scan_clean_stft_h5(data_dir, labels=range(1, 17))
               if s.rf_channel == 0 and 1 <= s.label <= 16]
    fingerprint, payload = compute_dataset_fingerprint(samples, input_size=StftCNN.input_size)
    if len(samples) != 7815 or fingerprint != report["dataset_fingerprint"] or (
        fingerprint != checkpoint["dataset_fingerprint"]
    ):
        raise ValueError("CH0 dataset or baseline fingerprint mismatch")
    identities = payload["samples"]
    original = read_csv_records(baseline / "deepcluster_assignments.csv")
    for i, (identity, row) in enumerate(zip(identities, original, strict=True)):
        if int(row["sample_index"]) != i or source_identity_to_key(identity) != source_identity_to_key(row):
            raise ValueError(f"AL assignment misaligned at sample {i}")
    # 仅沿用模型加载所需字段，避免把 AL 的簇中心和训练记录写进新权重。
    fields = ("input_mode", "input_size", "in_channels", "stem_type", "pool_type", "use_modulation",
              "latent_dim", "fused_embedding_dim", "mod_embedding_dim", "model_variant", "model_type",
              "feature_transform", "clip_range", "scale_divisor", "dataset_fingerprint")
    metadata = {k: checkpoint[k] for k in fields}
    metadata.update(AL, parameters=dict(AL, rf_channels=[0]))
    return samples, identities, metadata


def export_group(name, weights, inputs, root, device, batch_size):
    print(f"提取 {name} 冻结特征", flush=True)
    model = load_model(weights, device)
    layers = ("F2", "F3", "F3_gain", "F4", "F5")
    if name == "A0":
        layers += ("F7",)
    parts = {k: [] for k in layers}
    for batch in inputs.split(batch_size):
        features = extract_features(model, batch.to(device))
        for key in parts:
            parts[key].append(features[key].float().cpu().numpy())
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise FloatingPointError(f"Non-finite features in {name}")
    np.savez(root / "features" / f"{name}.npz", **arrays)
    for layer in (("F5", "F7") if name == "A0" else ("F5",)):
        clusters = {}
        for seed in SEEDS:
            print(f"{name} {layer} K=60 seed={seed}", flush=True)
            clusters[str(seed)] = _fit_l2_kmeans(arrays[layer], n_clusters=60, seed=seed)[2]
        group = name if layer == "F5" else "A0_F7"
        np.savez(root / "clusters" / f"{group}.npz", **clusters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/CH0_AL_f512_t512_K60_ep30_seed43"))
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    root = args.work_dir
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if root.exists() and any(p.name != "train.log" for p in root.iterdir()):
        parser.error("work-dir must be new or empty")
    (root / "features").mkdir(parents=True)
    (root / "clusters").mkdir()
    samples, identities, metadata = prepare(args.data_dir, args.baseline_dir)
    write_csv(root / "samples.csv", identities, identities[0].keys())
    inputs = preload_pooled_stft(samples, output_size=StftCNN.input_size)
    set_random_seed(args.seed)
    encoder = StftCNN(**AL)
    weights = {"R0": root / "random_encoder.pt", "A0": args.baseline_dir / "deepcluster.pt",
               "B0": root / "byol_encoder.pt"}
    torch.save(dict(metadata, algorithm="random", model_state_dict=encoder.state_dict()), weights["R0"])
    pretrain(encoder, inputs, root / "training_metrics.csv", device=device,
             epochs=args.epochs, batch_size=args.batch_size, seed=args.seed)
    torch.save(dict(metadata, algorithm="byol_v2", representation_layer="F5", feature_dim=320,
                    model_state_dict=encoder.cpu().state_dict()), weights["B0"])
    for name, path in weights.items():
        export_group(name, path, inputs, root, device, args.batch_size)
    files = {str(p.relative_to(root)): compute_file_sha256(p) for p in root.rglob("*")
             if p.is_file() and p.name != "train.log"}
    write_json(root / "experiment.json", {
        "dataset_fingerprint": metadata["dataset_fingerprint"], "backbone": AL,
        "baseline": str(weights["A0"]), "baseline_sha256": compute_file_sha256(weights["A0"]),
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size, "device": str(device),
        "algorithm": "byol_v2", "representation_layer": "F5", "feature_dim": 320,
        "cluster_layers": {"A0_F7": "F7", "A0": "F5", "R0": "F5", "B0": "F5"},
        "amp": device.type == "cuda", "lr": 3e-4, "weight_decay": 1e-4,
        "warmup_epochs": 5, "min_lr": 1e-6, "ema": [0.99, 1.0], "time_roll": True,
        "mask_prob": 0.6, "mask_width": [24, 64], "noise_std_range": [0.01, 0.05],
        "cluster_seeds": SEEDS, "k": 60, "n_init": 10, "sha256": files,
    })
    (root / "DONE").write_text(compute_file_sha256(root / "experiment.json") + "\n")


if __name__ == "__main__":
    main()
