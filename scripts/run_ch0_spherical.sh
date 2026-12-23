#!/usr/bin/env bash
# 服务器仓库根目录执行 bash scripts/run_ch0_spherical.sh，复验用 bash scripts/run_ch0_spherical.sh confirm <初筛目录>。
set -euo pipefail

PY=${PY:-/home/wurixin/venv-3.10/bin/python}
DATA_DIR=${DATA_DIR:-/mnt/ssd/wurixin/DroneRFa_stft_512_512}
DEVICE=${DEVICE:-cuda:0}
[[ -d "$DATA_DIR" ]] || { echo "找不到数据目录 $DATA_DIR" >&2; exit 1; }
if [[ $# -eq 0 || ( $# -eq 1 && $1 == screen ) ]]; then
    seeds=(43)
    mkdir -p outputs
    root=$(mktemp -d outputs/CH0_AL_spherical_screen_XXXXXXXX)
    eval_args=(--root "$root")
elif [[ $# -eq 2 && $1 == confirm ]]; then
    seeds=(42 44)
    root=$2
    [[ -f "$root/spherical_seed43/training_report.json" ]] || { echo "缺少初筛结果" >&2; exit 1; }
    eval_args=(--root "$root" --confirm)
else
    echo "用法: bash scripts/run_ch0_spherical.sh [screen | confirm <初筛目录>]" >&2
    exit 2
fi

echo "实验目录 $root"
evaluate=scripts/eval_ch0_spherical.py
"$PY" "$evaluate" "${eval_args[@]}" --check-baseline
for seed in "${seeds[@]}"; do
    dir="$root/spherical_seed$seed"
    mkdir "$dir"
    "$PY" -u scripts/train_stft_deepcluster.py \
        --data-dir "$DATA_DIR" --work-dir "$dir" --rf-channels 0 --labels {1..16} \
        --device "$DEVICE" --amp --batch-size 64 --encode-batch-size 64 \
        --epochs 30 --inner-epochs 3 --n-clusters 60 --seed "$seed" --kmeans-mode spherical \
        --cluster-sampling inverse-sqrt --learning-rate 1e-4 --head-lr-scale 0 --cosine-scale 10 \
        --mod-tau 0.15 --stft-time-topk 4 --periodicity-alpha 1 \
        --periodicity-target modulation --mod-embedding-beta 0.5 \
        --augment-time-roll --augment-noise-std 0.01 --augment-time-mask-prob 0 \
        --label-smoothing 0 --warmup-epochs 0 2>&1 | tee "$dir/train.log"
done
"$PY" "$evaluate" "${eval_args[@]}"
