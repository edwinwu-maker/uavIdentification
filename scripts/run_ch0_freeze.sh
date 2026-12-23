#!/usr/bin/env bash
# 服务器仓库根目录执行 bash scripts/run_ch0_freeze.sh，复验用 bash scripts/run_ch0_freeze.sh confirm <初筛目录>。
set -euo pipefail

PY=${PY:-/home/wurixin/venv-3.10/bin/python}
DATA_DIR=${DATA_DIR:-/mnt/ssd/wurixin/DroneRFa_stft_512_512}
DEVICE=${DEVICE:-cuda:0}
[[ -d "$DATA_DIR" ]] || { echo "找不到数据目录 $DATA_DIR" >&2; exit 1; }
train=scripts/train_stft_deepcluster.py
evaluate=scripts/eval_ch0_freeze.py
if [[ $# -eq 0 || ( $# -eq 1 && $1 == screen ) ]]; then
    seeds=(43)
    mkdir -p outputs
    root=$(mktemp -d outputs/CH0_AL_freeze_screen_XXXXXXXX)
    eval_args=(--root "$root")
elif [[ $# -eq 2 && $1 == confirm ]]; then
    seeds=(42 44)
    root=$2
    "$PY" -c 'import json, sys
from pathlib import Path
decision = json.loads((Path(sys.argv[1]) / "comparison.json").read_text())["decisions"]["43"]
if not decision.startswith(("优先复验", "建议复验")):
    sys.exit("初筛未通过，跳过复验")' "$root"
    eval_args=(--root "$root" --confirm)
else
    echo "用法: bash scripts/run_ch0_freeze.sh [screen | confirm <初筛目录>]" >&2
    exit 2
fi

echo "实验目录 $root"
# 开始长训练前校验历史人工标签以及固定评估集。
"$PY" -c 'from scripts.eval_ch0_freeze import _reference; _reference()'
for seed in "${seeds[@]}"; do
    for mode in trainable frozen; do
        scale=5
        if [[ $mode == frozen ]]; then scale=0; fi
        dir="$root/${mode}_seed$seed"
        mkdir "$dir"
        echo "开始训练 $dir"
        "$PY" -u "$train" \
            --data-dir "$DATA_DIR" --work-dir "$dir" --rf-channels 0 --labels {1..16} \
            --device "$DEVICE" --amp --batch-size 64 --encode-batch-size 64 \
            --epochs 30 --inner-epochs 3 --n-clusters 60 --seed "$seed" \
            --cluster-sampling inverse-sqrt --learning-rate 1e-4 --head-lr-scale "$scale" --cosine-scale 10 \
            --mod-tau 0.15 --stft-time-topk 4 --periodicity-alpha 1 \
            --periodicity-target modulation --mod-embedding-beta 0.5 \
            --augment-time-roll --augment-noise-std 0.01 --augment-time-mask-prob 0 \
            --label-smoothing 0 --warmup-epochs 0 2>&1 | tee "$dir/train.log"
    done
done
"$PY" "$evaluate" "${eval_args[@]}"
