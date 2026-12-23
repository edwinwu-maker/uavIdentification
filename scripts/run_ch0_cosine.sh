#!/usr/bin/env bash
# 服务器仓库根目录执行 bash scripts/run_ch0_cosine.sh
# 初筛通过后执行 bash scripts/run_ch0_cosine.sh confirm <初筛目录>
set -euo pipefail
PY=${PY:-/home/wurixin/venv-3.10/bin/python}
DATA_DIR=${DATA_DIR:-/mnt/ssd/wurixin/DroneRFa_stft_512_512}
[[ -d "$DATA_DIR" ]] || { echo "找不到数据目录 $DATA_DIR" >&2; exit 1; }

if [[ $# -eq 0 || ( $# -eq 1 && $1 == screen ) ]]; then
    seeds=(43)
    mkdir -p outputs
    root=$(mktemp -d outputs/CH0_AL_cosine_screen_XXXXXXXX)
    args=(--root "$root")
elif [[ $# -eq 2 && $1 == confirm && -d $2 ]]; then
    seeds=(42 44)
    root=$2
    args=(--root "$root" --confirm)
else
    echo "用法: bash scripts/run_ch0_cosine.sh [screen | confirm <初筛目录>]" >&2
    exit 2
fi

echo "实验目录 $root"
"$PY" scripts/eval_ch0_cosine.py "${args[@]}" --check-only
for seed in "${seeds[@]}"; do
    dir="$root/cosine_seed$seed"
    mkdir "$dir"
    "$PY" -u scripts/train_stft_deepcluster.py \
        --data-dir "$DATA_DIR" --work-dir "$dir" --rf-channels 0 --labels {1..16} \
        --device cuda:0 --amp --batch-size 64 --encode-batch-size 64 \
        --epochs 30 --inner-epochs 3 --n-clusters 60 --seed "$seed" \
        --cluster-sampling inverse-sqrt --learning-rate 1e-4 --head-lr-scale 0 --cosine-scale 10 \
        --mod-tau 0.15 --stft-time-topk 4 --periodicity-alpha 1 \
        --periodicity-target modulation --mod-embedding-beta 0.5 \
        --augment-time-roll --augment-noise-std 0.01 --augment-time-mask-prob 0 \
        --label-smoothing 0 --warmup-epochs 0 --num-views 1 --lr-schedule cosine 2>&1 | tee "$dir/train.log"
done
"$PY" scripts/eval_ch0_cosine.py "${args[@]}"
