"""按人工确认结果轻量导出 DeepCluster 清洗清单、审计报告与决策 t-SNE 图（不复制 H5 数据）。

Usage:
  python scripts/export_deepcluster_manifest.py --data-dir ... --work-dir outputs/stft_deepcluster --output-dir ...
  python scripts/export_deepcluster_manifest.py --data-dir ... --work-dir outputs/stft_deepcluster_ch0 outputs/stft_deepcluster_ch1 --passthrough-labels 2 3 5 7 9 --output-dir ...
  ~/Desktop/venv/bin/python scripts/export_deepcluster_manifest.py --data-dir ... --work-dir outputs/stft_deepcluster_ch0 outputs/stft_deepcluster_ch1 --passthrough-labels 2 3 5 7 9 --output-dir ...

填写 cluster_review.csv 的 decision/confirmed/mixed，或 sample_review.csv 的
manual_label/confirmed（video→keep、other→drop、uncertain→quarantine）；audit.csv 的 manual_label 仅用于独立评价，不改变任何决定。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.deepcluster_export import (
    build_reviewed_deepcluster_manifest,
    compute_combined_deepcluster_audit_report,
    resolve_deepcluster_decisions,
)
from src.data.deepcluster_visualization import read_deepcluster_tsne, write_deepcluster_decision_plot
from src.utils.cli import log_current_command
from src.utils.files import compute_file_sha256, read_csv_records, write_json, write_manifest
from src.utils.logger import logger

REQUIRED_ARTIFACTS = (
    ("assignments", "deepcluster_assignments.csv"),
    ("cluster_review", "cluster_review.csv"),
    ("sample_review", "sample_review.csv"),
    ("audit", "audit.csv"),
    ("training_report", "training_report.json"),
    ("model", "deepcluster.pt"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export lightweight DeepCluster cleaning manifest, audit report, and decision t-SNE plots",
    )
    parser.add_argument("--data-dir", required=True, help="Original clean STFT H5 directory")
    parser.add_argument(
        "--work-dir",
        nargs="+",
        default=["outputs/stft_deepcluster"],
        help="One or more DeepCluster work directories",
    )
    parser.add_argument(
        "--passthrough-labels",
        type=int,
        nargs="*",
        default=None,
        help="Optional original UAV class labels to passthrough as keep (e.g. 2 3 5 7 9)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="New output directory for manifest, report, and decision t-SNE plots",
    )
    return parser.parse_args(argv)


def _validate_directories(data_dir: str, output_dir: str, raw_work_dirs: list[str]) -> tuple[Path, Path, list[Path]]:
    source_root = Path(data_dir).expanduser().resolve()
    destination_root = Path(output_dir).expanduser().resolve()
    if destination_root == source_root or source_root in destination_root.parents or destination_root in source_root.parents:
        raise ValueError("output-dir and data-dir must be separate directories")
    if destination_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {destination_root}")

    work_dirs = [Path(item).expanduser().resolve() for item in raw_work_dirs]
    if len(set(work_dirs)) != len(work_dirs):
        raise ValueError("Duplicate --work-dir paths are not allowed")
    work_dir_names = [path.name for path in work_dirs]
    if any(not name for name in work_dir_names):
        raise ValueError("Each --work-dir path must have a non-empty directory name")
    if len(work_dirs) > 1 and len(set(work_dir_names)) != len(work_dir_names):
        raise ValueError("Duplicate --work-dir directory names are not allowed")
    return source_root, destination_root, work_dirs


def _load_work_dir_run(work_dir: Path) -> dict[str, object]:
    paths = {name: work_dir / filename for name, filename in REQUIRED_ARTIFACTS}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Required DeepCluster artifact does not exist: {path}")
    training_report = json.loads(paths["training_report"].read_text(encoding="utf-8"))
    decisions = resolve_deepcluster_decisions(
        read_csv_records(paths["assignments"]),
        read_csv_records(paths["cluster_review"]),
        read_csv_records(paths["sample_review"]),
    )
    audit_rows = read_csv_records(paths["audit"])
    # 先核对 t-SNE 坐标身份，确保所有校验通过后再创建输出目录。
    coordinates = read_deepcluster_tsne(work_dir, decisions)
    if coordinates is not None:
        paths["tsne"] = work_dir / "deepcluster_tsne.csv"
    else:
        logger.info("No DeepCluster t-SNE artifact in %s; exporting without its decision plot", work_dir)
    hashes = {name: compute_file_sha256(path) for name, path in paths.items()}
    return {
        "name": work_dir.name,
        "path": work_dir,
        "decision_rows": decisions,
        "audit_rows": audit_rows,
        "training_report": training_report,
        "coordinates": coordinates,
        "input_sha256": hashes,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)
    source_root, output_dir, work_dirs = _validate_directories(args.data_dir, args.output_dir, args.work_dir)

    runs = [_load_work_dir_run(work_dir) for work_dir in work_dirs]
    combined_audit, per_work_dir_audits = compute_combined_deepcluster_audit_report(runs)
    manifest, statistics = build_reviewed_deepcluster_manifest(
        data_dir=source_root,
        work_dir_runs=runs,
        passthrough_labels=args.passthrough_labels,
    )

    # 全部身份、指纹、审计与源 H5 元数据校验通过后再创建输出目录并写文件。
    output_dir.mkdir(parents=True)
    write_manifest(output_dir / "deepcluster_cleaning_manifest.csv", manifest)

    if len(runs) == 1:
        run = runs[0]
        if run["coordinates"] is None:
            tsne_single: dict[str, object] = {
                "status": "unavailable",
                "reason": "missing_training_coordinates",
                "files": [],
            }
        else:
            tsne_single = write_deepcluster_decision_plot(output_dir, run["coordinates"], run["decision_rows"])
            tsne_single["projection"] = run["training_report"].get("tsne", {})
        per_work_dir_tsne = {run["name"]: tsne_single}
        top_tsne: dict[str, object] = tsne_single
        top_input_sha256: dict[str, object] = run["input_sha256"]
        top_dataset_fingerprint: object = run["training_report"]["dataset_fingerprint"]
    else:
        per_work_dir_tsne = {}
        for run in runs:
            run_name = str(run["name"])
            if run["coordinates"] is None:
                run_tsne: dict[str, object] = {
                    "status": "unavailable",
                    "reason": "missing_training_coordinates",
                    "files": [],
                }
            else:
                run_tsne = write_deepcluster_decision_plot(
                    output_dir / "tsne" / run_name,
                    run["coordinates"],
                    run["decision_rows"],
                )
                run_tsne["files"] = [f"tsne/{run_name}/{filename}" for filename in run_tsne["files"]]
                run_tsne["projection"] = run["training_report"].get("tsne", {})
            per_work_dir_tsne[run_name] = run_tsne
        top_tsne = per_work_dir_tsne
        top_input_sha256 = {str(run["name"]): run["input_sha256"] for run in runs}
        top_dataset_fingerprint = {
            str(run["name"]): run["training_report"]["dataset_fingerprint"] for run in runs
        }

    work_dirs_report = {
        str(run["name"]): {
            "path": str(run["path"]),
            "input_sha256": run["input_sha256"],
            "dataset_fingerprint": run["training_report"]["dataset_fingerprint"],
            "audit": per_work_dir_audits[str(run["name"])],
            "tsne": per_work_dir_tsne[str(run["name"])],
        }
        for run in runs
    }

    write_json(
        output_dir / "deepcluster_cleaning_report.json",
        {
            "analysis_mode": "deepcluster",
            "status": "exported",
            "input_sha256": top_input_sha256,
            "dataset_fingerprint": top_dataset_fingerprint,
            "work_dirs": work_dirs_report,
            "output_dir": str(output_dir),
            "audit": combined_audit,
            "tsne": top_tsne,
            **statistics,
        },
    )
    logger.info("DeepCluster manifest saved to %s | decisions: %s", output_dir, statistics["decision_counts"])


if __name__ == "__main__":
    main()
