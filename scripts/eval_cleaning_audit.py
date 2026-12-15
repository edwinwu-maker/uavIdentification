"""独立的数据清洗盲审抽样与效果评估脚本（与 DeepCluster 训练解耦）。

Usage:
  python scripts/eval_cleaning_audit.py sample --paired --data-dir ... --output-dir audit --exclude-review-csv rf0/sample_review.csv rf1/sample_review.csv
  python scripts/eval_cleaning_audit.py sample --data-dir ... --output-dir outputs/cleaning_audit_benchmark --per-stratum 15 --exclude-review-csv .../sample_review.csv
  python scripts/eval_cleaning_audit.py evaluate --audit-csv outputs/cleaning_audit_benchmark/audit.csv --cleaning-manifest .../deepcluster_cleaning_manifest.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cleaning.audit import (
    DEFAULT_AUDIT_LABELS,
    DEFAULT_AUDIT_RF_CHANNELS,
    evaluate_cleaning_audit,
    sample_cleaning_audit_set,
)
from src.data.labels import UAV_LABELS
from src.utils.files import write_json
from src.utils.logger import log_current_command, logger


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample a standalone blind audit benchmark and evaluate cleaning manifests")
    subparsers = parser.add_subparsers(dest="command", required=True)

    sp = subparsers.add_parser("sample", help="Stratified-sample a fixed blind audit set and render blind STFT PNGs")
    sp.add_argument("--data-dir", required=True, help="Original clean STFT H5 directory")
    sp.add_argument("--output-dir", required=True, help="Output directory for audit.csv and audit_images/")
    sp.add_argument("--paired", action="store_true", help="Sample pairs by UAV, distance and S group (default all UAVs)")
    sp.add_argument("--labels", nargs="+", type=int,
                    help="Original UAV labels to sample (default: 11 low-quality classes)")
    sp.add_argument("--rf-channels", nargs="+", type=int, choices=DEFAULT_AUDIT_RF_CHANNELS,
                    default=list(DEFAULT_AUDIT_RF_CHANNELS), help="RF channels to include (default: 0 1)")
    sp.add_argument("--per-stratum", type=int, default=15, help="Max samples or pairs per stratum")
    sp.add_argument("--seed", type=int, default=42, help="Sampling random seed")
    sp.add_argument("--exclude-review-csv", nargs="+", default=None,
                    help="Optional sample_review.csv path(s) to exclude for leakage prevention")

    ep = subparsers.add_parser("evaluate", help="Evaluate a cleaning manifest CSV against a labeled blind audit CSV")
    ep.add_argument("--audit-csv", required=True, help="Labeled blind audit.csv path")
    ep.add_argument("--cleaning-manifest", required=True, help="Cleaning manifest CSV path")
    ep.add_argument("--output-json", default=None,
                    help="Output JSON report path (default: <manifest-dir>/cleaning_audit_report.json)")
    ep.add_argument("--bootstrap-samples", type=int, default=1000, help="File-level bootstrap resamples (0 disables)")
    ep.add_argument("--seed", type=int, default=42, help="Bootstrap random seed")
    return parser.parse_args(argv)


def _fmt(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)

    if args.command == "sample":
        report = sample_cleaning_audit_set(
            data_dir=args.data_dir, output_dir=args.output_dir,
            labels=args.labels or (UAV_LABELS if args.paired else DEFAULT_AUDIT_LABELS), paired=args.paired,
            rf_channels=args.rf_channels, per_stratum=args.per_stratum,
            seed=args.seed, exclude_review_csvs=args.exclude_review_csv,
        )
        logger.info(
            "Sampled %d blind audit images across %d strata into %s (excluded %d overlapping candidates)",
            report["sampled_count"], len(report["per_stratum_counts"]),
            report["output_dir"], report["excluded_candidate_hits"],
        )
        return

    report = evaluate_cleaning_audit(
        audit_csv=args.audit_csv, cleaning_manifest=args.cleaning_manifest,
        bootstrap_samples=args.bootstrap_samples, seed=args.seed,
    )
    output_json = (
        Path(args.output_json).expanduser().resolve()
        if args.output_json
        else Path(args.cleaning_manifest).expanduser().resolve().parent / "cleaning_audit_report.json"
    )
    write_json(output_json, report)
    logger.info(
        "Audit saved to %s | labeled=%d/%d | video_retention=%s | video_false_drop=%s | "
        "nonvideo_drop_recall=%s | drop_precision=%s | quarantine_rate=%s",
        output_json, report["labeled_count"], report["audit_count"],
        _fmt(report["video_retention"]), _fmt(report["video_false_drop_rate"]),
        _fmt(report["nonvideo_drop_recall"]), _fmt(report["drop_precision"]), _fmt(report["quarantine_rate"]),
    )


if __name__ == "__main__":
    main()
