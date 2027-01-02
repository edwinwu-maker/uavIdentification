"""按物理配对组批，在线计算 STFT，训练并校准 V2 图传检测器。"""

from contextlib import closing
import math
import random
import time

import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import __version__ as torchvision_version
from tqdm import tqdm

from src.cleaning.training_runtime import training_clock
from src.data.detection_iq_dataset import DetectionIQDataset
from src.data.detection_iq_splits import load_detection_iq_splits
from src.data.detection_sampler import iter_pair_batches
from src.evaluation.detection_metrics import SOURCES, calibrate_threshold
from src.evaluation.snr_evaluation import ALPHA
from src.models.detector import ResNet18Detector
from src.preprocess.detection_features import AWGN_RATIOS_DB, STFT_CONFIG, detection_stft, training_views
from src.training.detection_losses import supervised_contrastive_loss
from src.utils.device import default_device, resolve_device, set_random_seed
from src.utils.files import compute_file_sha256, temporary_output, write_csv, write_json
from src.utils.plot import import_pyplot


def _training_batches(train, args, epoch):
    batches = iter_pair_batches(train, args.pairs_per_batch, args.seed, epoch)
    # 转为归档索引。微批读取与网络组批都沿用此顺序，禁止单独洗牌。
    selected = []
    seen = set()
    for batch in batches:
        indices = [train.indices[i] for i in batch]
        if args.smoke_test:
            has_background = any(train.dataset.index[i].negative_source == "background" for i in indices)
            if has_background in seen:
                continue
            seen.add(has_background)
        selected.append(indices)
        if args.smoke_test and len(seen) == 2:
            break
    if args.smoke_test and len(seen) != 2:
        raise ValueError("Smoke test requires batches with and without background")
    return selected


def _validation_indices(val, smoke):
    if not smoke:
        return val.indices
    # 两路正例及其对侧，加一对背景，来自三个不同 MAT。
    samples = val.dataset.index
    by_key = {(samples[i].source_file, samples[i].source_sample_idx, samples[i].rf_channel): i
              for i in val.indices}
    indices = []
    for channel in (0, 1, None):
        for i in val.indices:
            s = samples[i]
            if (channel is None and s.negative_source == "background") or (
                    s.detection_label and s.rf_channel == channel):
                indices.extend((i, by_key[s.source_file, s.source_sample_idx, 1 - s.rf_channel]))
                break
        else:
            raise ValueError("Missing validation pairs for smoke test")
    return indices


def _train_epoch(model, optimizer, loader, batches, args, epoch, device):
    model.train()
    contrast = args.method in ("m3", "m4")
    dual = args.method != "m1"
    start = training_clock(device)
    micro = args.iq_batch_size
    # 持久 worker 只负责读取 IQ。每轮在主进程更新 batch_sampler，不跨逻辑批拼接尾块。
    loader.batch_sampler[:] = [batch[i:i + micro] for batch in batches for i in range(0, len(batch), micro)]
    stream = iter(loader)
    total = torch.zeros(3, device=device)
    wait_s = feature_s = 0.0
    for batch in tqdm(batches, desc=f"{args.method} epoch {epoch}/{args.epochs}"):
        optimizer.zero_grad(set_to_none=True)
        samples = [loader.dataset.index[i] for i in batch]
        parts = []
        before = training_clock(device)
        waited = 0.0
        for i in range(0, len(batch), micro):
            tick = time.perf_counter()
            iq, _ = next(stream)
            waited += time.perf_counter() - tick
            iq = iq.to(device, non_blocking=True)
            if dual:
                parts.append(training_views(iq, samples[i:i + micro], sample_rate=loader.dataset.sample_rate,
                                            seed=args.seed, epoch=epoch))
            else:
                parts.append(detection_stft(iq))
            del iq

        inputs = torch.cat(parts)
        del parts
        labels = torch.tensor([s.detection_label for s in samples], device=device)
        if dual:
            labels = labels.repeat_interleave(2)
        background = None
        if args.method == "m4":
            background = torch.tensor([s.negative_source == "background" for s in samples],
                                      device=device).repeat_interleave(2)
        wait_s += waited
        feature_s += training_clock(device) - before - waited

        # 两个视图同批前向，确保一次更新只累计一次 BN 统计量。
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.amp == "bf16"):
            logits, z = model(inputs, project=contrast)
        bce = F.binary_cross_entropy_with_logits(logits.float(), labels.float())
        supcon = supervised_contrastive_loss(
            z, labels, temperature=args.temperature, is_background=background,
        ) if contrast else bce.new_zeros(())
        loss = bce + args.contrast_weight * supcon
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss in epoch {epoch}")
        loss.backward()
        if args.smoke_test:
            gradients = [p.grad for p in model.parameters() if p.requires_grad]
            if any(g is None for g in gradients) or not torch.stack([g.isfinite().all() for g in gradients]).all():
                raise FloatingPointError("Missing or nonfinite gradient")
        optimizer.step()
        total += torch.stack((loss, bce, supcon)).detach()
        del inputs, logits, z, loss, bce, supcon
    seconds = training_clock(device) - start
    loss, bce, supcon = (total / len(batches)).tolist()
    return dict(train_loss=loss, train_bce=bce, train_supcon=supcon, steps=len(batches),
                train_s=seconds, iq_wait_s=wait_s, feature_s=feature_s,
                windows_per_s=sum(map(len, batches)) / seconds)


@torch.inference_mode()
def _validate(model, loader, indices, device):
    model.eval()
    # 与正式推理一致，逐窗 FP32 原始视图；不在验证集使用增强或对比项。
    loader.batch_sampler[:] = [[i] for i in indices]
    rows = []
    for i, (iq, _) in zip(indices, tqdm(loader, desc="val", leave=False), strict=True):
        s = loader.dataset.index[i]
        logits, _ = model(detection_stft(iq.to(device, non_blocking=True)))
        rows.append(dict(source_file=s.source_file, source_sample_idx=s.source_sample_idx,
                         rf_channel=s.rf_channel, detection_label=s.detection_label,
                         negative_source=s.negative_source or "", score=logits.item()))
    scores = [r["score"] for r in rows]
    labels = [r["detection_label"] for r in rows]
    bce = F.binary_cross_entropy_with_logits(torch.tensor(scores), torch.tensor(labels).float()).item()
    if not math.isfinite(bce):
        raise FloatingPointError("Nonfinite validation loss")
    return rows, dict(val_bce=bce, val_auc=float(roc_auc_score(labels, scores)))


def _save(path, payload):
    with temporary_output(path) as pending:
        torch.save(payload, pending)


def _update_stopping(stopping, args, epoch, val_bce):
    if args.early_stopping:
        # 参照值只在明显改善时更新，让多次微小改善可以累积。最佳权重另按绝对最小值选取。
        reference = stopping["reference_bce"]
        if reference is None or val_bce < reference - args.min_delta:
            stopping.update(reference_bce=val_bce, bad_epochs=0)
        else:
            stopping["bad_epochs"] += 1
        if epoch >= args.min_epochs and stopping["bad_epochs"] >= args.patience:
            stopping["stop_reason"] = "early_stopping"
    if epoch == args.epochs:
        stopping["stop_reason"] = "max_epochs"


def _plot(history, output, best_epoch):
    plt = import_pyplot(show=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    epochs = [r["epoch"] for r in history]
    for ax, keys in zip(axes, (("train_bce", "val_bce"), ("train_loss", "train_supcon"), ("val_auc",))):
        for key in keys:
            ax.plot(epochs, [r[key] for r in history], ".-", label=key)
        ax.axvline(epochs[-1], color="0.5", linestyle=":", label=f"Stop {epochs[-1]}")
        ax.axvline(best_epoch, color="tab:green", linestyle="--", label=f"Best {best_epoch}")
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.savefig(output / "training_curves.png", dpi=150)
    plt.close(fig)


def _run(args, device, dataset):
    train, val, _ = load_detection_iq_splits(dataset, args.split_dir)
    validation = _validation_indices(val, args.smoke_test)
    output = args.output_dir
    meta = dict(format_version=1, model="resnet18", method=args.method, seed=args.seed,
                smoke_test=args.smoke_test, preprocessing=STFT_CONFIG, alpha=ALPHA,
                sample_rate=dataset.sample_rate, sample_length=dataset.sample_length,
                split_sha256=compute_file_sha256(args.split_dir / "split_summary.json"))
    config = dict(meta, device=str(device), amp=args.amp, epochs=args.epochs, lr=args.lr,
                  early_stopping=args.early_stopping, min_lr=args.min_lr,
                  awgn_ratios_db=list(AWGN_RATIOS_DB) if args.method != "m1" else [],
                  weight_decay=args.weight_decay, temperature=args.temperature,
                  contrast_weight=args.contrast_weight, pairs_per_batch=args.pairs_per_batch,
                  iq_batch_size=args.iq_batch_size, num_workers=args.num_workers)
    if args.early_stopping:
        config.update(min_epochs=args.min_epochs, patience=args.patience, min_delta=args.min_delta)
    model = ResNet18Detector(with_projector=args.method in ("m3", "m4")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    history, best = [], None
    stopping = dict(reference_bce=None, bad_epochs=0, stop_reason=None)
    if args.resume:
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=True)
        # 旧检查点只支持固定轮次，余弦退火下限为 0。
        saved_config = {"early_stopping": False, "min_lr": 0.0, **state["config"]}
        if saved_config != config:
            raise ValueError("Resume requires the same split, training parameters and device")
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best = state["history"], state["best"]
        if "early_stopping" in state:
            stopping = state["early_stopping"]
        elif len(history) == args.epochs:
            stopping["stop_reason"] = "max_epochs"
        # 最后一轮可能在写完 last.pt、尚未写入 CSV 或导出模型时中断。
        if stopping["stop_reason"]:
            write_csv(output / "history.csv", history, history[0].keys())
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["device_rng"], device)
        elif device.type == "mps":
            torch.mps.set_rng_state(state["device_rng"])
        del state
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "config.json", dict(
            config, iq_root=str(args.iq_root), split_dir=str(args.split_dir),
            torch=str(torch.__version__), torchvision=torchvision_version, cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        ))

    loader = DataLoader(dataset, batch_sampler=[], num_workers=args.num_workers,
                        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
                        prefetch_factor=1 if args.num_workers else None,
                        generator=torch.Generator().manual_seed(args.seed))
    for epoch in range(len(history) + 1, args.epochs + 1):
        if stopping["stop_reason"] is not None:
            break
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        batches = _training_batches(train, args, epoch)
        lr = optimizer.param_groups[0]["lr"]
        stats = _train_epoch(model, optimizer, loader, batches, args, epoch, device)
        start = training_clock(device)
        _, metrics = _validate(model, loader, validation, device)
        row = dict(epoch=epoch, lr=lr, **stats, **metrics, val_s=training_clock(device) - start)
        if device.type == "cuda":
            row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        if best is None or row["val_bce"] < best["val_bce"]:
            # last.pt 自含最佳权重，单文件即可从完整轮次恢复。推理不需要投影头。
            best = dict(meta, epoch=epoch, val_bce=row["val_bce"],
                        state_dict={k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()
                                    if not k.startswith("projector.")})
        _update_stopping(stopping, args, epoch, row["val_bce"])
        if args.early_stopping:
            row.update(reference_bce=stopping["reference_bce"], bad_epochs=stopping["bad_epochs"])
        history.append(row)
        scheduler.step()
        device_rng = None
        if device.type == "cuda":
            device_rng = torch.cuda.get_rng_state(device)
        elif device.type == "mps":
            device_rng = torch.mps.get_rng_state()
        _save(output / "last.pt", dict(config=config, epoch=epoch, history=history, best=best,
                                      early_stopping=stopping,
                                      state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                                      scheduler=scheduler.state_dict(), python_rng=random.getstate(),
                                      torch_rng=torch.get_rng_state(), device_rng=device_rng))
        write_csv(output / "history.csv", history, history[0].keys())
        patience = f" patience={stopping['bad_epochs']}/{args.patience}" if args.early_stopping else ""
        print(f"epoch {epoch}/{args.epochs}: train={stats['train_loss']:.5f} train_bce={stats['train_bce']:.5f} "
              f"val_bce={row['val_bce']:.5f} val_auc={row['val_auc']:.5f} best={best['epoch']}{patience}", flush=True)

    print(f"{stopping['stop_reason']} at epoch {len(history)}, restoring best epoch {best['epoch']}", flush=True)
    del scheduler, optimizer, model
    detector = ResNet18Detector()
    detector.load_state_dict(best["state_dict"])
    # 先固定最佳轮次，再仅用原始验证负例校准一次工作点。
    rows, metrics = _validate(detector.to(device), loader, validation, device)
    groups = {s: [r["score"] for r in rows if r["negative_source"] == s] for s in SOURCES}
    threshold = calibrate_threshold(*groups.values(), alpha=ALPHA)
    sources = {s: dict(fp=sum(v > threshold for v in values), n=len(values)) for s, values in groups.items()}
    best.update(threshold=threshold, config=config)
    _save(output / "best.pt", best)
    write_csv(output / "validation_scores.csv", rows, rows[0].keys())
    _plot(history, output, best["epoch"])
    write_json(output / "summary.json", dict(meta, best_epoch=best["epoch"], **metrics, threshold=threshold,
                                             early_stopping=args.early_stopping, max_epochs=args.epochs,
                                             stopped_epoch=len(history), stop_reason=stopping["stop_reason"],
                                             best_val_bce=best["val_bce"], total_steps=sum(r["steps"] for r in history),
                                             validation=sources, decision="score > threshold"))


def train_detection(args):
    if args.output_dir.exists() and not args.resume:
        raise FileExistsError(f"Refusing to overwrite: {args.output_dir}")
    device = resolve_device(args.device or default_device())
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    if args.num_workers is None:
        args.num_workers = 4 if device.type == "cuda" else 0
    if args.amp is None:
        args.amp = "bf16" if device.type == "cuda" else "off"
    if args.amp == "bf16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 training requires a compatible CUDA GPU; use --amp off")
    set_random_seed(args.seed)
    with closing(DetectionIQDataset(args.iq_root / "positive", args.iq_root / "negative")) as dataset:
        _run(args, device, dataset)
