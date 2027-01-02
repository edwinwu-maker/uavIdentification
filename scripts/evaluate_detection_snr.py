r"""图传 SNR 工具。在仓库根目录用 macOS ~/venv-3.12 或 Windows droneRFa 环境运行。

python scripts/evaluate_detection_snr.py validate --output-dir outputs/snr/validation
python scripts/evaluate_detection_snr.py pilot --workers 4 --output-dir outputs/snr/pilot_manual_v1
python scripts/evaluate_detection_snr.py finalize --package outputs/snr/pilot_manual_v1 \
    --review-csv ~/Downloads/manual_review.csv --workers 4 --output-dir outputs/snr/pilot_manual_final
python scripts/evaluate_detection_snr.py compare --baseline outputs/snr/pilot_final_v4_b8b4b297 \
    --manual outputs/snr/pilot_manual_final --output-dir outputs/snr/pilot_comparison
python scripts/evaluate_detection_snr.py prepare --split test --workers 4 --output-dir outputs/snr/test_review
python scripts/evaluate_detection_snr.py finalize --package outputs/snr/test_review \
    --review-csv review.csv --workers 4 --output-dir outputs/snr/test_final
python scripts/evaluate_detection_snr.py evaluate --experiment snr --workers 4 \
    --manifest outputs/snr/test_final/snr_manifest.csv --output-dir outputs/snr/test_snr
python scripts/evaluate_detection_snr.py evaluate --experiment ratio --workers 4 --output-dir outputs/snr/test_ratio

python scripts/evaluate_detection_snr.py evaluate --experiment original --iq-root /path/to/DroneRFa_detection_iq \
    --checkpoint outputs/detection/resnet18/m3_seed42/best.pt --device cuda:0 \
    --manifest outputs/snr/test_final/snr_manifest.csv --output-dir outputs/snr/m3_original
python scripts/evaluate_detection_snr.py evaluate --experiment snr --predictor my_detector:predict_score \
    --manifest outputs/snr/test_final/snr_manifest.csv --reuse-pairs-from outputs/snr/test_snr \
    --output-dir outputs/snr/model_snr

默认单进程。--workers 仅并行公共处理和内置 energy，自定义模型在主进程逐窗调用。
pilot 只准备训练试验包。正式 test 审核应在训练试验复核、估计规则冻结之后运行。
"""

import argparse
from contextlib import closing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.detection_iq_dataset import DetectionIQDataset
from src.data.detection_iq_splits import SPLIT_NAMES
from src.evaluation.snr_dataset import EvaluationData, finalize, prepare


def _workers(value):
    count = int(value)
    if count < 1 or (sys.platform == "win32" and count > 61):
        raise argparse.ArgumentTypeError("进程数至少为 1，Windows 最多 61")
    return count


def _arguments(argv):
    parser = argparse.ArgumentParser(description="图传 SNR 估计、复核、校准与检测评估")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("pilot", "每个训练分层抽一窗制作纯人工盲审包"), ("prepare", "制作指定划分的正例纯人工盲审包"),
        ("finalize", "按已审核的时频选区复算正式功率"), ("validate", "合成 IQ 算法验证，无需归档"),
        ("compare", "配对比较旧版和纯人工训练试验复算结果"),
        ("evaluate", "原始验证集定阈值，测试集按条件评估"),
    ):
        sub = commands.add_parser(name, help=description, description=description)
        sub.add_argument("--output-dir", type=Path, required=name != "pilot",
                         default=Path("outputs/snr/pilot_manual_v1"), help="新建结果目录，拒绝覆盖")
        if name == "compare":
            sub.add_argument("--baseline", type=Path, required=True, help="V4 训练试验复算结果目录")
            sub.add_argument("--manual", type=Path, required=True, help="纯人工训练试验复算结果目录")
        elif name != "validate":
            sub.add_argument("--workers", type=_workers, default=1, help="公共数据处理和内置 energy 进程数，默认 1")
            sub.add_argument("--iq-root", type=Path, default=Path("~/Desktop/DroneRFa_detection_iq"),
                             help="含 positive 和 negative 的 IQ 归档根目录")
            sub.add_argument("--split-dir", type=Path, default=Path("outputs/splits/detection_iq_seed42"))
        if name == "pilot":
            sub.set_defaults(split="train")
        if name == "prepare":
            sub.add_argument("--split", choices=SPLIT_NAMES, required=True)
        if name == "finalize":
            sub.add_argument("--package", type=Path, required=True, help="含 public 和 private 的审核包根目录")
            sub.add_argument("--review-csv", type=Path, required=True, help="审核页导出的完整 CSV")
        if name == "evaluate":
            sub.add_argument("--experiment", choices=("original", "ratio", "snr"), required=True)
            sub.add_argument("--manifest", type=Path, help="正式测试集复算清单，snr 必填，original/ratio 可选以统计自然 SNR 分箱")
            sub.add_argument("--reuse-pairs-from", type=Path, help="仅 snr 可指定以前的评估目录，校验后复用配对")
            model = sub.add_mutually_exclusive_group()
            model.add_argument("--predictor", help="energy（默认）或项目中的 Python 模块名:评分函数名")
            model.add_argument("--checkpoint", type=Path, help="图传检测器 best.pt，复核并沿用冻结阈值")
            sub.add_argument("--device", help="仅 --checkpoint 可指定推理设备，如 cpu、mps 或 cuda:0")
        if name in ("evaluate", "validate"):
            sub.add_argument("--seed", type=int, default=42, help="独立于训练的噪声种子")
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        if args.experiment == "snr" and not args.manifest:
            parser.error("--manifest is required for --experiment snr")
        if args.reuse_pairs_from and args.experiment != "snr":
            parser.error("--reuse-pairs-from requires --experiment snr")
        if args.checkpoint is None:
            if args.device is not None:
                parser.error("--device requires --checkpoint")
            if args.predictor is None:
                args.predictor = "energy"
    return args


def main(argv=None):
    args = _arguments(argv)
    output = args.output_dir.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite SNR results: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    passed = True
    with TemporaryDirectory(dir=output.parent) as tmp:
        pending = Path(tmp) / "result"
        pending.mkdir()
        if args.command == "validate":
            from src.evaluation.snr_validation import validate
            report = validate(pending, seed=args.seed)
            passed = report["passed"]
            print(report)
        elif args.command == "compare":
            from src.evaluation.snr_comparison import compare
            compare(args.baseline.expanduser(), args.manual.expanduser(), pending)
        else:
            root = args.iq_root.expanduser()
            with closing(DetectionIQDataset(root / "positive", root / "negative")) as dataset:
                data = EvaluationData(dataset, args.split_dir.expanduser())
                if args.command in ("pilot", "prepare"):
                    prepare(data, args.split, args.command == "pilot", pending, workers=args.workers)
                elif args.command == "finalize":
                    finalize(data, args.package.expanduser(), args.review_csv.expanduser(), pending, workers=args.workers)
                else:
                    from src.evaluation.snr_evaluation import evaluate
                    evaluate(data, args.experiment, args.predictor, pending, seed=args.seed,
                             checkpoint=args.checkpoint, device=args.device,
                             manifest=args.manifest.expanduser() if args.manifest else None, workers=args.workers,
                             reuse_pairs_from=args.reuse_pairs_from.expanduser() if args.reuse_pairs_from else None)
        pending.rename(output)
    print(output / "public/review.html" if args.command in ("pilot", "prepare") else output)
    if not passed:
        raise SystemExit("Synthetic validation failed. See validation.json")


if __name__ == "__main__":
    main()
