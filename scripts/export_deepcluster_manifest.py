"""按人工确认结果轻量导出 DeepCluster 清洗清单、统计报告与决策 t-SNE 图（不复制 H5 数据）。

Usage:
  python scripts/export_deepcluster_manifest.py --data-dir ... --work-dir rf0 rf1 --pair-review draft/pair_review.csv --output-dir final
  python scripts/export_deepcluster_manifest.py --data-dir ... --work-dir outputs/stft_deepcluster --output-dir ...
  python scripts/export_deepcluster_manifest.py --data-dir ... --work-dir outputs/stft_deepcluster_ch0 outputs/stft_deepcluster_ch1 --passthrough-labels 2 3 5 7 9 --output-dir ...
  ~/Desktop/venv/bin/python scripts/export_deepcluster_manifest.py --data-dir ... --work-dir outputs/stft_deepcluster_ch0 outputs/stft_deepcluster_ch1 --passthrough-labels 2 3 5 7 9 --output-dir ...

填写 cluster_review.csv 的 decision/confirmed/mixed，或 sample_review.csv 的
manual_label/confirmed（video→keep、other→drop、uncertain→quarantine）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.cleaning.export import build_reviewed_deepcluster_manifest, resolve_deepcluster_decisions
from src.cleaning.pairs import write_pair_reviews
from src.cleaning.manifest import validate_separate_dirs
from src.cleaning.visualization import read_deepcluster_tsne, write_deepcluster_decision_plot
from src.utils.files import compute_file_sha256, read_csv_records, write_csv, write_json
from src.utils.logger import log_current_command, logger

REQUIRED_ARTIFACTS = (
    ("assignments", "deepcluster_assignments.csv"),
    ("cluster_review", "cluster_review.csv"),
    ("sample_review", "sample_review.csv"),
    ("training_report", "training_report.json"),
    ("model", "deepcluster.pt"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export lightweight DeepCluster cleaning manifest, retention statistics, and decision t-SNE plots",
    )
    parser.add_argument("--data-dir", required=True, help="Original clean STFT H5 directory")
    parser.add_argument("--work-dir", nargs="+", default=["outputs/stft_deepcluster"],
                        help="One or more DeepCluster work directories")
    parser.add_argument("--passthrough-labels", type=int, nargs="*", default=None,
                        help="Optional original UAV class labels to passthrough as keep (e.g. 2 3 5 7 9)")
    parser.add_argument("--pair-review", type=Path, help="Reviewed independent pair_review.csv")
    parser.add_argument("--output-dir", required=True,
                        help="New output directory for manifest, report, and decision t-SNE plots")
    return parser.parse_args(argv)


def _validate_directories(data_dir: str, output_dir: str, raw_work_dirs: list[str]) -> tuple[Path, Path, list[Path]]:
    source_root = Path(data_dir).expanduser().resolve()
    destination_root = Path(output_dir).expanduser().resolve()
    validate_separate_dirs(source_root, destination_root)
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
    # 先核对 t-SNE 坐标身份，确保所有校验通过后再创建输出目录。
    coordinates = read_deepcluster_tsne(work_dir, decisions)
    if coordinates is not None:
        paths["tsne"] = work_dir / "deepcluster_tsne.csv"
    else:
        logger.info("No DeepCluster t-SNE artifact in %s; exporting without its decision plot", work_dir)
    return {
        "name": work_dir.name,
        "path": work_dir,
        "decision_rows": decisions,
        "training_report": training_report,
        "coordinates": coordinates,
        "input_sha256": {name: compute_file_sha256(path) for name, path in paths.items()},
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    log_current_command(logger)
    source_root, output_dir, work_dirs = _validate_directories(args.data_dir, args.output_dir, args.work_dir)

    runs = [_load_work_dir_run(work_dir) for work_dir in work_dirs]
    manifest, statistics = build_reviewed_deepcluster_manifest(
        data_dir=source_root, work_dir_runs=runs, pair_review=args.pair_review, passthrough_labels=args.passthrough_labels,
    )
    if not manifest:
        raise ValueError("Cannot write an empty cleaning manifest")

    # 全部身份、指纹与源 H5 元数据校验通过后再创建输出目录并写文件。
    output_dir.mkdir(parents=True)
    write_csv(output_dir / "deepcluster_cleaning_manifest.csv", manifest, list(manifest[0]))

    if "candidate_decision" in manifest[0]:
        statistics.update(write_pair_reviews(source_root, output_dir, manifest))
        statistics["pair_review_sha256"] = compute_file_sha256(args.pair_review) if args.pair_review else None

    multi_run = len(runs) > 1
    per_work_dir_tsne: dict[str, dict[str, object]] = {}
    for run in runs:
        run_name = str(run["name"])
        if run["coordinates"] is None:
            run_tsne: dict[str, object] = {
                "status": "unavailable",
                "reason": "missing_training_coordinates",
                "files": [],
            }
        else:
            plot_dir = output_dir / "tsne" / run_name if multi_run else output_dir
            run_tsne = write_deepcluster_decision_plot(plot_dir, run["coordinates"], run["decision_rows"])
            if multi_run:
                run_tsne["files"] = [f"tsne/{run_name}/{filename}" for filename in run_tsne["files"]]
            run_tsne["projection"] = run["training_report"].get("tsne", {})
        per_work_dir_tsne[run_name] = run_tsne

    work_dirs_report = {
        str(run["name"]): {
            "path": str(run["path"]),
            "input_sha256": run["input_sha256"],
            "dataset_fingerprint": run["training_report"]["dataset_fingerprint"],
            "tsne": per_work_dir_tsne[str(run["name"])],
        }
        for run in runs
    }
    first = runs[0]
    write_json(
        output_dir / "deepcluster_cleaning_report.json",
        {
            "analysis_mode": "deepcluster",
            "status": "exported",
            "input_sha256": {str(r["name"]): r["input_sha256"] for r in runs} if multi_run else first["input_sha256"],
            "dataset_fingerprint": (
                {str(r["name"]): r["training_report"]["dataset_fingerprint"] for r in runs}
                if multi_run
                else first["training_report"]["dataset_fingerprint"]
            ),
            "work_dirs": work_dirs_report,
            "output_dir": str(output_dir),
            "tsne": per_work_dir_tsne if multi_run else per_work_dir_tsne[str(first["name"])],
            **statistics,
        },
    )
    logger.info("DeepCluster manifest saved to %s | decisions: %s", output_dir, statistics["decision_counts"])


if __name__ == "__main__":
    main()
