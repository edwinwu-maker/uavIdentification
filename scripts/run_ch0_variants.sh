#!/usr/bin/env bash
# 在服务器仓库根目录运行 bash scripts/run_ch0_variants.sh，复验用 bash scripts/run_ch0_variants.sh confirm <初筛目录>。
set -euo pipefail

PY=${PY:-/home/wurixin/venv-3.10/bin/python}
DATA_DIR=${DATA_DIR:-/mnt/ssd/wurixin/DroneRFa_stft_512_512}
DEVICE=${DEVICE:-cuda:0}
[[ -d "$DATA_DIR" ]] || { echo "找不到数据目录 $DATA_DIR" >&2; exit 1; }
if [[ $# -eq 0 || ( $# -eq 1 && $1 == screen ) ]]; then
    seeds=(43)
    mkdir -p outputs
    root=$(mktemp -d outputs/CH0_AL_variants_screen_XXXXXXXX)
    eval_args=(--root "$root")
elif [[ $# -eq 2 && $1 == confirm ]]; then
    seeds=(42 44)
    root=$2
    eval_args=(--root "$root" --confirm)
else
    echo "用法: bash scripts/run_ch0_variants.sh [screen | confirm <初筛目录>]" >&2
    exit 2
fi

echo "实验目录 $root"
evaluate=scripts/eval_ch0_variants.py
# 复验前从初筛 CSV 重新计算入选组，避免受旧比较报告干扰。
selected=$("$PY" "$evaluate" "${eval_args[@]}" --check-baseline)
read -r -a variants <<< "$selected"
for name in "${variants[@]}"; do
    case "$name" in
        C1) extra=(--num-views 2) ;;
        D1) extra=(--prototype-heads 60 60 60) ;;
        D2) extra=(--prototype-heads 40 60 80) ;;
        *) echo "未知组别 $name" >&2; exit 1 ;;
    esac
    for seed in "${seeds[@]}"; do
        dir="$root/${name}_seed$seed"
        mkdir "$dir"
        echo "训练 $dir"
        "$PY" -u scripts/train_stft_deepcluster.py \
            --data-dir "$DATA_DIR" --work-dir "$dir" --rf-channels 0 --labels {1..16} \
            --device "$DEVICE" --amp --batch-size 64 --encode-batch-size 64 \
            --epochs 30 --inner-epochs 3 --n-clusters 60 --seed "$seed" --kmeans-mode l2 \
            --cluster-sampling inverse-sqrt --learning-rate 1e-4 --head-lr-scale 0 --cosine-scale 10 \
            --mod-tau 0.15 --stft-time-topk 4 --periodicity-alpha 1 \
            --periodicity-target modulation --mod-embedding-beta 0.5 \
            --augment-time-roll --augment-noise-std 0.01 --augment-time-mask-prob 0 \
            --label-smoothing 0 --warmup-epochs 0 "${extra[@]}" 2>&1 | tee "$dir/train.log"
    done
done
"$PY" "$evaluate" "${eval_args[@]}"
