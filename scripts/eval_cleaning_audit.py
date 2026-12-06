"""独立的数据清洗盲审抽样与效果评估脚本（与 DeepCluster 训练解耦）。

Usage:
  # 1. 一次性按 (original_label, rf_channel) 分层盲抽固定审计基准集与 PNG，避开已有开发审核样本
  python scripts/eval_cleaning_audit.py sample \
    --data-dir E:/dataSet/droneRFa_raw_stft \
    --output-dir outputs/cleaning_audit_benchmark \
    --per-stratum 15 \
    --exclude-review-csv outputs/stft_deepcluster_ch0_cosine_aug_ep30x3_cluster12/sample_review.csv outputs/stft_deepcluster_ch1_cosine_aug_ep30x3_cluster16/sample_review.csv

  # 2. 人工标注 audit.csv 的 manual_label（video/other/uncertain）后，评估任意清洗清单
  python scripts/eval_cleaning_audit.py evaluate \
    --audit-csv outputs/cleaning_audit_benchmark/audit.csv \
    --cleaning-manifest outputs/deepcluster_cleaning_16class/deepcluster_cleaning_manifest.csv \
    --output-json outputs/deepcluster_cleaning_16class/cleaning_audit_report.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.cleaning_audit import (
    DEFAULT_AUDIT_LABELS,
    DEFAULT_AUDIT_RF_CHANNELS,
    evaluate_cleaning_audit,
    sample_cleaning_audit_set,
)
from src.utils.cli import log_current_command
from src.utils.files import write_json
from src.utils.logger import logger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample a standalone blind audit benchmark and evaluate cleaning manifests",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sample_parser = subparsers.add_parser(
        "sample",
        help="Stratified-sample a fixed blind audit set and render blind STFT PNGs",
    )
    sample_parser.add_argument("--data-dir", required=True, help="Original clean STFT H5 directory")
    sample_parser.add_argument(
        "--output-dir",
        required=True,
        help="Output directory for audit.csv, audit_images/, and audit_sampling_report.json",
    )
    sample_parser.add_argument(
        "--labels",
        nargs="+",
        type=int,
        default=list(DEFAULT_AUDIT_LABELS),
        help="Original UAV labels to sample (default: 10 low-quality classes)",
    )
    sample_parser.add_argument(
        "--rf-channels",
        nargs="+",
        type=int,
        choices=DEFAULT_AUDIT_RF_CHANNELS,
        default=list(DEFAULT_AUDIT_RF_CHANNELS),
        help="RF channels to include (default: 0 1)",
    )
    sample_parser.add_argument(
        "--per-stratum",
        type=int,
        default=15,
        help="Maximum samples per (original_label, rf_channel) stratum (default: 15)",
    )
    sample_parser.add_argument("--seed", type=int, default=42, help="Sampling random seed")
    sample_parser.add_argument(
        "--exclude-review-csv",
        nargs="+",
        default=None,
        help="Optional sample_review.csv path(s) whose samples are excluded to prevent leakage",
    )

    eval_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate a cleaning manifest CSV against a labeled blind audit CSV",
    )
    eval_parser.add_argument("--audit-csv", required=True, help="Labeled blind audit.csv path")
    eval_parser.add_argument(
        "--cleaning-manifest",
        required=True,
        help="Cleaning manifest CSV path (e.g. deepcluster_cleaning_manifest.csv)",
    )
    eval_parser.add_argument(
        "--output-json",
        default=None,
        help="Output JSON report path (default: <cleaning-manifest-dir>/cleaning_audit_report.json)",
    )
    eval_parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=1000,
        help="Number of file-level bootstrap resamples for 95%% CI (0 disables; default: 1000)",
    )
    eval_parser.add_argument("--seed", type=int, default=42, help="Bootstrap random seed")

    return parser.parse_args(argv)


def _format_rate(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)

    if args.command == "sample":
        report = sample_cleaning_audit_set(
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            labels=args.labels,
            rf_channels=args.rf_channels,
            per_stratum=args.per_stratum,
            seed=args.seed,
            exclude_review_csvs=args.exclude_review_csv,
        )
        logger.info(
            "Sampled %d blind audit images across %d strata into %s (excluded %d overlapping candidates)",
            report["sampled_count"],
            len(report["per_stratum_counts"]),
            report["output_dir"],
            report["excluded_candidate_hits"],
        )
        return

    report = evaluate_cleaning_audit(
        audit_csv=args.audit_csv,
        cleaning_manifest=args.cleaning_manifest,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else Path(args.cleaning_manifest).expanduser().resolve().parent / "cleaning_audit_report.json"
    )
    output_json.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_json, report)
    logger.info(
        "Audit evaluation saved to %s | labeled=%d/%d | video_retention=%s | "
        "video_false_drop=%s | nonvideo_drop_recall=%s | drop_precision=%s | quarantine_rate=%s",
        output_json,
        report["labeled_count"],
        report["audit_count"],
        _format_rate(report["video_retention"]),
        _format_rate(report["video_false_drop_rate"]),
        _format_rate(report["nonvideo_drop_recall"]),
        _format_rate(report["drop_precision"]),
        _format_rate(report["quarantine_rate"]),
    )


if __name__ == "__main__":
    main()
