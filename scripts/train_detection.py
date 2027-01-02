r"""单通道 ResNet-18 图传检测。请在仓库根目录运行。

python scripts/train_detection.py --method m3 --device cuda:0 --amp bf16 \
    --early-stopping --epochs 60 --min-epochs 20 --patience 10 --min-delta 1e-4 --min-lr 1e-6 \
    --iq-root /path/to/DroneRFa_detection_iq --output-dir outputs/detection/resnet18/m3_es_seed42
python scripts/train_detection.py --method m4 --smoke-test --pairs-per-batch 3 \
    --output-dir outputs/detection/resnet18/smoke_m4
# 中断后用相同参数和目录，加 --resume 从 last.pt 恢复。
"""

import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description="V2 图传检测：原窗 BCE / 双视图 BCE / SupCon / 来源掩码 SupCon")
    parser.add_argument("--method", required=True, choices=("m1", "m2", "m3", "m4"))
    parser.add_argument("--iq-root", type=Path, default=Path("~/Desktop/DroneRFa_detection_iq"))
    parser.add_argument("--split-dir", type=Path, default=Path("outputs/splits/detection_iq_seed42"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", help="默认依次选择 CUDA、MPS、CPU")
    parser.add_argument("--amp", choices=("bf16", "off"), help="CUDA 默认 bf16，其他设备默认 off")
    parser.add_argument("--pairs-per-batch", type=int, choices=(3, 9, 17), default=17)
    parser.add_argument("--iq-batch-size", type=int, default=2, help="一次取多少个物理窗计算 STFT")
    parser.add_argument("--num-workers", type=int, help="CUDA 默认 4，其他设备默认 0")
    parser.add_argument("--epochs", type=int, help="默认固定 30 轮，开启早停后默认最多 60 轮")
    parser.add_argument("--early-stopping", action="store_true", help="按原始验证窗的平均 BCE 早停")
    parser.add_argument("--min-epochs", type=int, default=20, help="最早允许停止的轮次，默认 20")
    parser.add_argument("--patience", type=int, default=10, help="连续无明显改善的轮数，默认 10")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="BCE 降幅严格超过此值才重置计数，默认 1e-4")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--min-lr", type=float, help="余弦退火最低学习率，默认 0，开启早停后默认 1e-6")
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--contrast-weight", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true", help="仅训练两轮，每轮两批，验证六窗，禁止正式评估")
    parser.add_argument("--resume", action="store_true", help="从同一输出目录的 last.pt 恢复，需保持训练参数不变")
    args = parser.parse_args(argv)
    if args.epochs is None:
        args.epochs = 60 if args.early_stopping else 30
    if args.min_lr is None:
        args.min_lr = 1e-6 if args.early_stopping else 0.0
    if args.smoke_test:
        if args.early_stopping:
            parser.error("--smoke-test 与 --early-stopping 不能同时使用")
        args.epochs = 2
    if args.early_stopping and not 1 <= args.min_epochs <= args.epochs:
        parser.error("开启早停时 min-epochs 必须介于 1 和 epochs 之间")
    if args.patience < 1 or args.min_lr > args.lr:
        parser.error("patience 必须为正，min-lr 不能超过 lr")
    if args.epochs <= 0 or not 1 <= args.iq_batch_size <= 2 * args.pairs_per_batch:
        parser.error("epochs 必须为正，iq-batch-size 应介于 1 和每批物理窗数之间")
    if (args.num_workers is not None and args.num_workers < 0) or not 0 <= args.seed < 2**32:
        parser.error("num-workers 不能为负，seed 应为无符号 32 位整数")
    for name in ("lr", "min_lr", "min_delta", "temperature", "contrast_weight", "weight_decay"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or (value == 0 and name in ("lr", "temperature")):
            parser.error(f"无效的 {name}: {value}")
    for name in ("iq_root", "split_dir", "output_dir"):
        setattr(args, name, getattr(args, name).expanduser().resolve())
    return args


def main(argv=None):
    args = _arguments(argv)
    from src.training.detection_trainer import train_detection

    train_detection(args)
    print(args.output_dir / "summary.json")


if __name__ == "__main__":
    main()
