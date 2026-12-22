#!/usr/bin/env bash
# 仓库根目录执行 bash scripts/run_ch1_sampling.sh [screen|confirm]。
# screen 用 seed 43 初筛，confirm 用 seed 42 和 44 复验。可通过 PY、DATA_DIR、DEVICE 覆盖服务器配置。
set -euo pipefail

stage=${1:-screen}
if [[ $# -gt 1 || ( "$stage" != screen && "$stage" != confirm ) ]]; then
    echo "用法: bash scripts/run_ch1_sampling.sh [screen|confirm]" >&2
    exit 2
fi
seeds=(43)
if [[ "$stage" == confirm ]]; then
    seeds=(42 44)
fi

PY=${PY:-/home/wurixin/venv-3.10/bin/python}
DATA_DIR=${DATA_DIR:-/mnt/ssd/wurixin/DroneRFa_stft_512_512}
DEVICE=${DEVICE:-cuda:0}
train=scripts/train_stft_deepcluster.py
[[ -f "$train" ]] || { echo "请在仓库根目录运行" >&2; exit 1; }
command -v "$PY" >/dev/null || { echo "找不到 Python 可执行文件 $PY" >&2; exit 1; }
[[ -d "$DATA_DIR" ]] || { echo "找不到数据目录 $DATA_DIR" >&2; exit 1; }
help_text=$("$PY" "$train" --help)
[[ "$help_text" == *--cluster-sampling* ]] || { echo "训练入口缺少 --cluster-sampling，请先更新代码" >&2; exit 1; }

mkdir -p outputs
root=$(mktemp -d "outputs/CH1_AL_K40_${stage}_XXXXXXXX")
echo "实验目录 $root"
for seed in "${seeds[@]}"; do
    # 同一 seed 的两组仅改变簇采样权重，保持原 CH1 AL K40 配置。
    for sampling in inverse inverse-sqrt; do
        dir="$root/${sampling}_seed${seed}"
        mkdir "$dir"
        echo "开始训练 $dir"
        "$PY" -u "$train" \
            --data-dir "$DATA_DIR" --work-dir "$dir" --rf-channels 1 --labels {1..16} \
            --device "$DEVICE" --amp --batch-size 64 --encode-batch-size 64 \
            --epochs 30 --inner-epochs 3 --n-clusters 40 --seed "$seed" \
            --cluster-sampling "$sampling" --learning-rate 1e-4 --head-lr-scale 5 --cosine-scale 10 \
            --mod-tau 0.15 --stft-time-topk 4 --periodicity-alpha 1 \
            --periodicity-target modulation --mod-embedding-beta 0.5 \
            --augment-time-roll --augment-noise-std 0.01 --augment-time-mask-prob 0 \
            --label-smoothing 0 --warmup-epochs 0 2>&1 | tee "$dir/train.log"
    done
done
echo "实验完成 $root"
