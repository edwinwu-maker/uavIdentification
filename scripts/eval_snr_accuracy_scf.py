"""Evaluate SCF ResNet robustness under synthetic SNR levels.

Usage:
  python scripts/eval_snr_accuracy_scf.py --split-manifest outputs/splits/full.csv \
    --model-path outputs/models/scf_100ms.pth --snrs -15 -10 \
    --output-csv outputs/metrics/scf_100ms.csv --output-png outputs/figures/scf_100ms.png \
    --output-cm-prefix scf_100ms_cm
  python scripts/eval_snr_accuracy_scf.py --data-dir E:/dataSet/DroneRFa --snrs -10 0 10 --alpha-max 0.2 --split-manifest outputs/splits/full.csv
  python scripts/eval_snr_accuracy_scf.py --split-manifest outputs/splits/select12.csv \
    --predictions-csv outputs/metrics/select12_scf_predictions.csv \
    --per-file-csv outputs/metrics/select12_scf_per_file.csv

"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from tqdm import tqdm

from src.data.drone_rfa_io import (
    NUM_ORIGINAL_CLASSES,
    build_sample_index,
    list_mat_file_labels,
    read_iq_samples,
)
from src.data.splits import load_test_file_ids
from src.data.class_filter import add_exclusion_suffix, build_class_mapping
from src.evaluation.snr_accuracy import (
    add_awgn_for_snr,
    format_snr_for_filename,
    make_record_loader,
    save_snr_accuracy_csv,
    save_snr_accuracy_plot,
    save_snr_confusion_matrix,
    save_prediction_diagnostics,
)
from src.models import DroneRFaResNet18
from src.preprocess.scf import (
    DEFAULT_DYNAMIC_RANGE_DB,
    DEFAULT_FAM_HOP,
    DEFAULT_FAM_NFFT,
    DEFAULT_NYQUIST_GUARD_BINS,
    DEFAULT_PAIR_CHUNK_SIZE,
    DEFAULT_SAMPLE_LENGTH,
    DEFAULT_SCF_ALPHA_BINS,
    DEFAULT_SCF_ALPHA_MAX,
    DEFAULT_SCF_F_BINS,
    compute_scf,
)
from src.training.model_io import load_model
from src.utils.cli import log_current_command
from src.utils.device import default_device
from src.utils.files import H5FileHandleCache
from src.utils.logger import logger
from src.utils.paths import default_raw_data_dir, model_dir, figures_dir, metrics_dir

DEFAULT_SNRS = [-15, -10, -7.5, -5, -2.5, 0, 2.5, 5, 7.5, 10]
DEFAULT_SEGMENT_HOP_SAMPLES = None
DEFAULT_F_BINS = DEFAULT_SCF_F_BINS
DEFAULT_ALPHA_BINS = DEFAULT_SCF_ALPHA_BINS
DEFAULT_BATCH_SIZE = 1
DEFAULT_SEED = 42
DEFAULT_MODEL_NAME = "best_scf_16class_model.pth"
DEFAULT_OUTPUT_CSV = metrics_dir() / "scf_16class_snr_accuracy.csv"
DEFAULT_OUTPUT_PNG = figures_dir() / "scf_16class_snr_accuracy.png"
DEFAULT_OUTPUT_CM_PREFIX = "scf_16class_snr_confusion_matrix"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SCF SNR-accuracy curve on raw DroneRFa IQ files", allow_abbrev=False)
    parser.add_argument("--data-dir", type=str, default=default_raw_data_dir(),
                        help="Directory containing raw .mat files")
    parser.add_argument("--model-path", type=str, default=str(model_dir() / DEFAULT_MODEL_NAME),
                        help="Path to the trained SCF model weights")
    parser.add_argument("--output-csv", type=str, default=str(DEFAULT_OUTPUT_CSV),
                        help="CSV path for SNR results")
    parser.add_argument("--output-png", type=str, default=str(DEFAULT_OUTPUT_PNG),
                        help="PNG path for SNR curve")
    parser.add_argument("--output-cm-prefix", type=str, default=DEFAULT_OUTPUT_CM_PREFIX,
                        help="Filename prefix for per-SNR confusion matrices in outputs/metrics and outputs/figures")
    parser.add_argument("--device", type=str, default=default_device(),
                        help="Device, e.g. 'cuda:0', 'mps', or 'cpu'")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--snrs", type=float, nargs="+", default=DEFAULT_SNRS)
    parser.add_argument("--sample-length", type=int, default=DEFAULT_SAMPLE_LENGTH,
                        help="Number of IQ points per SCF sample (default: %(default)s, 100 ms at 100 MHz)")
    parser.add_argument("--segment-samples", type=int, default=None,
                        help="IQ points per FAM segment (default: full --sample-length)")
    parser.add_argument("--segment-hop-samples", type=int, default=DEFAULT_SEGMENT_HOP_SAMPLES)
    parser.add_argument("--f-bins", type=int, default=DEFAULT_F_BINS)
    parser.add_argument("--alpha-bins", type=int, default=DEFAULT_ALPHA_BINS)
    parser.add_argument("--pair-chunk-size", type=int, default=DEFAULT_PAIR_CHUNK_SIZE,
                        help="Number of (k, l) channel pairs per torch batch (default: %(default)s)")
    parser.add_argument("--fam-nfft", type=int, default=DEFAULT_FAM_NFFT)
    parser.add_argument("--fam-hop", type=int, default=DEFAULT_FAM_HOP)
    parser.add_argument("--alpha-max", type=float, default=DEFAULT_SCF_ALPHA_MAX,
                        help="Half-width of normalized cyclic frequency range [-alpha_max, alpha_max]")
    parser.add_argument("--keep-zero-alpha", action="store_true",
                        help="Keep exact alpha=0 stationary PSD points instead of excluding them")
    parser.add_argument("--nyquist-guard-bins", type=int, default=DEFAULT_NYQUIST_GUARD_BINS,
                        help="Number of circular FFT channels adjacent to Nyquist excluded on each side (default: %(default)s)")
    parser.add_argument("--dynamic-range-db", type=float, default=DEFAULT_DYNAMIC_RANGE_DB,
                        help="Relative peak dB dynamic range for SCF amplitude compression")
    parser.add_argument("--max-samples-per-file", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--split-manifest", type=str, required=True,
                        help="Existing CSV manifest generated by scripts/train.py")
    parser.add_argument("--predictions-csv", type=str, default=None,
                        help="Optional CSV path for per-sample predictions")
    parser.add_argument("--per-file-csv", type=str, default=None,
                        help="Optional CSV path for per-SNR, per-file metrics")
    parser.add_argument("--exclude-labels", type=int, nargs="*", default=None,
                        help="Original class labels excluded during training")
    args = parser.parse_args(argv)
    if args.segment_samples is None:
        args.segment_samples = args.sample_length
    if not (0.0 < args.alpha_max <= 1.0):
        parser.error("--alpha-max must be in (0, 1]")
    if args.nyquist_guard_bins < 0:
        parser.error("--nyquist-guard-bins must be non-negative")
    if args.dynamic_range_db <= 0:
        parser.error("--dynamic-range-db must be positive")

    # 仅为默认路径追加类别排除后缀，自定义输出命名保持原样。
    if args.exclude_labels:
        if args.model_path == str(model_dir() / DEFAULT_MODEL_NAME):
            args.model_path = add_exclusion_suffix(args.model_path, args.exclude_labels)
        if args.output_csv == str(DEFAULT_OUTPUT_CSV):
            args.output_csv = add_exclusion_suffix(args.output_csv, args.exclude_labels)
        if args.output_png == str(DEFAULT_OUTPUT_PNG):
            args.output_png = add_exclusion_suffix(args.output_png, args.exclude_labels)
        if args.output_cm_prefix == DEFAULT_OUTPUT_CM_PREFIX:
            args.output_cm_prefix = add_exclusion_suffix(args.output_cm_prefix, args.exclude_labels)
    return args


def main() -> None:
    args = parse_args()
    log_current_command(logger)

    # 复用训练生成的文件级划分，再按保留类别建立评估样本索引。
    if not Path(args.split_manifest).is_file():
        raise FileNotFoundError(f"Split manifest does not exist: {args.split_manifest}")
    mapping = build_class_mapping(NUM_ORIGINAL_CLASSES, args.exclude_labels)
    allowed_labels = set(mapping.original_labels)
    path_labels = list_mat_file_labels(args.data_dir)
    test_file_ids = load_test_file_ids(
        path_labels,
        manifest_path=args.split_manifest,
        include_labels=allowed_labels,
    )
    test_records = build_sample_index(
        args.data_dir,
        sample_length=args.sample_length,
        max_samples_per_file=args.max_samples_per_file,
        file_ids=test_file_ids,
    )
    test_records = [record for record in test_records if record.label in allowed_labels]
    # 总样本上限作用于类别过滤后的稳定记录顺序。
    if args.max_samples is not None:
        test_records = test_records[:args.max_samples]
    if not test_records:
        raise ValueError("No test samples available after manifest filtering")

    logger.info(
        "Loaded test split from %s: %d files, %d samples",
        args.split_manifest,
        len(test_file_ids),
        len(test_records),
    )

    # 初始化设备和分类模型，输出维数与连续标签映射一致。
    torch_device = torch.device(args.device)
    if torch_device.type == "cuda":
        torch.cuda.set_device(torch_device)

    logger.info("Class mapping (model -> original): %s", mapping.original_labels)
    model = DroneRFaResNet18(num_classes=mapping.num_classes).to(torch_device)
    logger.info("Loading model from %s", args.model_path)
    state_dict = load_model(args.model_path, map_location=torch_device)
    model.load_state_dict(state_dict)
    model.eval()

    file_cache = H5FileHandleCache()
    try:
        rows: list[dict[str, object]] = []
        prediction_rows: list[dict[str, object]] = []
        # 按给定 SNR 顺序评估；各 SNR 重置同一种子，保持噪声抽样可比。
        for snr_db in tqdm(args.snrs, desc="SNR", unit="snr"):
            rng = np.random.default_rng(args.seed)
            num_correct = 0
            num_samples = 0
            all_labels: list[int] = []
            all_preds: list[int] = []

            with torch.inference_mode():
                # 记录按顺序分批，HDF5 读取和噪声生成均留在主进程。
                test_loader = make_record_loader(test_records, batch_size=args.batch_size)
                for batch_records in tqdm(
                    test_loader,
                    total=len(test_loader),
                    desc=f"SNR {snr_db} dB",
                    unit="batch",
                    leave=False,
                ):
                    scf_batch = []
                    labels = []
                    for record in batch_records:
                        # 依据记录中的 RF 通道读取单条 IQ，并在特征计算前加入 AWGN。
                        iq = read_iq_samples(
                            file_cache.get(record.path),
                            rf_channel=record.rf_channel,
                            sample_length=args.sample_length,
                            start_sample_idx=record.sample_idx,
                            end_sample_idx=record.sample_idx + 1,
                        )[0]
                        noisy_iq = add_awgn_for_snr(iq, snr_db, rng)
                        noisy_iq = torch.as_tensor(noisy_iq, dtype=torch.complex64, device=args.device)
                        # 单通道 IQ (1, L) 转为 (L,)，计算 dB 压缩 SCF 并执行主定义域 z-score。
                        signal = noisy_iq[0]
                        scf, _, _ = compute_scf(
                            signal,
                            segment_samples=args.segment_samples,
                            segment_hop_samples=args.segment_hop_samples,
                            f_bins=args.f_bins,
                            alpha_bins=args.alpha_bins,
                            device=args.device,
                            pair_chunk_size=args.pair_chunk_size,
                            fam_nfft=args.fam_nfft,
                            fam_hop=args.fam_hop,
                            alpha_range=(-args.alpha_max, args.alpha_max),
                            exclude_zero_alpha=not args.keep_zero_alpha,
                            nyquist_guard_bins=args.nyquist_guard_bins,
                            dynamic_range_db=args.dynamic_range_db,
                        )
                        scf_batch.append(scf)
                        labels.append(mapping.to_model(record.label))

                    # 堆叠为 (B, 1, H, W)，在 inference_mode 下完成分类。
                    inputs = torch.stack(scf_batch, dim=0).to(torch_device)
                    logits = model(inputs)
                    preds = torch.argmax(logits, dim=1).cpu().numpy()
                    labels_np = np.asarray(labels, dtype=np.int64)
                    num_correct += int(np.sum(preds == labels_np))
                    num_samples += len(labels_np)
                    all_labels.extend(labels_np.tolist())
                    all_preds.extend(preds.tolist())
                    # 同时保留模型连续标签与原始标签，供后续诊断定位。
                    for record, label, pred in zip(batch_records, labels_np, preds):
                        prediction_rows.append({
                            "snr_db": float(snr_db),
                            "source_file": Path(record.path).name,
                            "sample_idx": int(record.sample_idx),
                            "rf_channel": int(record.rf_channel),
                            "true_label": int(label),
                            "pred_label": int(pred),
                            "original_true_label": int(mapping.to_original(label)),
                            "original_pred_label": int(mapping.to_original(pred)),
                            "correct": int(label == pred),
                        })

            # 每个 SNR 保存完整类别矩阵，坐标轴使用对应的原始标签。
            accuracy = float(num_correct / num_samples) if num_samples else 0.0
            snr_name = format_snr_for_filename(float(snr_db))
            cm = confusion_matrix(all_labels, all_preds, labels=range(mapping.num_classes))
            cm_npy = metrics_dir() / f"{args.output_cm_prefix}_snr_{snr_name}.npy"
            cm_png = figures_dir() / f"{args.output_cm_prefix}_snr_{snr_name}.png"
            save_snr_confusion_matrix(
                cm,
                cm_npy,
                cm_png,
                title=f"SCF Confusion Matrix ({snr_db:g} dB)",
                class_labels=mapping.original_labels,
            )
            rows.append(
                {
                    "snr_db": float(snr_db),
                    "num_samples": int(num_samples),
                    "num_correct": int(num_correct),
                    "accuracy": accuracy,
                }
            )
            logger.info("SNR %s dB: %d/%d = %.4f", snr_db, num_correct, num_samples, accuracy)
            logger.info("SNR %s dB confusion matrix saved to %s and %s", snr_db, cm_npy, cm_png)

        # 汇总 SNR 准确率曲线，并按需导出逐样本与逐文件诊断。
        save_snr_accuracy_csv(rows, args.output_csv)
        save_snr_accuracy_plot(rows, args.output_png, title="SCF SNR-Accuracy Curve")
        save_prediction_diagnostics(
            prediction_rows,
            predictions_csv=args.predictions_csv,
            per_file_csv=args.per_file_csv,
        )
        logger.info("Saved CSV to %s", args.output_csv)
        logger.info("Saved plot to %s", args.output_png)
    finally:
        # 正常结束或任一步骤失败时，都关闭缓存的 H5 句柄。
        file_cache.close()


if __name__ == "__main__":
    main()
