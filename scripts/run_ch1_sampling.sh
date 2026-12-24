#!/usr/bin/env bash
# 仓库根目录执行 bash scripts/run_ch1_sampling.sh [screen|confirm|power-screen|schedule-screen|redundancy-audit|stability-screen|reproducibility-screen]。
# screen 用 seed 43 初筛，confirm 用 seed 42 和 44 复验。可通过 PY、DATA_DIR、DEVICE 覆盖服务器配置。
# power-screen 仅训练 B0/B2/B1/B3，BASELINES 可指定历史 A0/A1 根目录。
# schedule-screen 训练 C0–C3，可用 B0_DIR 指定已有 B0 训练目录。
set -euo pipefail

stage=${1:-screen}
if [[ $# -gt 1 || ( "$stage" != screen && "$stage" != confirm && "$stage" != power-screen && "$stage" != schedule-screen && "$stage" != redundancy-audit && "$stage" != stability-screen && "$stage" != reproducibility-screen ) ]]; then
    echo "用法: bash scripts/run_ch1_sampling.sh [screen|confirm|power-screen|schedule-screen|redundancy-audit|stability-screen|reproducibility-screen]" >&2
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

runs=(inverse inverse-sqrt)
if [[ "$stage" == stability-screen || "$stage" == reproducibility-screen ]]; then
    [[ "$help_text" == *--save-stability-trace* ]] || { echo "请更新训练脚本"; exit 1; }
    runs=(S0A_default S0B_default S1A_deterministic S1B_deterministic)
    strict_env=(OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8)
    if [[ "$stage" == reproducibility-screen ]]; then
        [[ "$help_text" == *kmeans-single* ]] || { echo "训练入口缺少 kmeans-single"; exit 1; }
        seeds=(43 42 44)
        runs=(S2A_kmeans-single S2B_kmeans-single)
    else
        env "${strict_env[@]}" "$PY" scripts/analyze_ch1_stability.py preflight --device "$DEVICE"
    fi
elif [[ "$stage" == redundancy-audit ]]; then
    [[ "$help_text" == *--save-sampling-trace* ]] || { echo "请更新采样记录功能"; exit 1; }
    runs=(R0_power075_trace)
elif [[ "$stage" == schedule-screen ]]; then
    [[ "$help_text" == *--head-freeze-epochs* && -f scripts/eval_ch1_sampling.py ]] || {
        echo "请更新调度训练与评估脚本" >&2; exit 1;
    }
    runs=(C0_dynamic C1_freeze5 C2_dynamic_freeze5 C3_freeze_all)
elif [[ "$stage" == power-screen ]]; then
    [[ "$help_text" == *--cluster-sampling-policy* && -f scripts/eval_ch1_sampling.py ]] || {
        echo "请更新采样训练与评估脚本" >&2; exit 1;
    }
    runs=(B0_power075_replacement B2_power075_cyclic B1_power050_cyclic B3_power100_cyclic)
fi

mkdir -p outputs
root=$(mktemp -d "outputs/CH1_AL_K40_${stage//-/_}_XXXXXXXX")
echo "实验目录 $root"
for seed in "${seeds[@]}"; do
    if [[ "$stage" == reproducibility-screen && "$seed" != 43 ]]; then
        if [[ "$seed" == 42 ]]; then
            "$PY" scripts/analyze_ch1_boundary.py decide "$root"
            mode=$(cat "$root/selected_mode.txt")
            runs=("S3A_$mode")
        else
            runs=("S3B_$mode")
        fi
    fi
    for sampling in "${runs[@]}"; do
        options=(--cluster-sampling "$sampling")
        head_scale=5
        runner=("$PY")
        if [[ "$stage" == stability-screen || "$stage" == reproducibility-screen ]]; then
            options=(--cluster-sampling power --cluster-sampling-alpha 0.75 --cluster-sampling-policy replacement
                     --execution-mode "${sampling##*_}" --save-stability-trace)
            if [[ "$sampling" == *_deterministic ]]; then runner=(env "${strict_env[@]}" "$PY"); fi
        elif [[ "$stage" == redundancy-audit ]]; then
            options=(--cluster-sampling power --cluster-sampling-alpha 0.75 --cluster-sampling-policy replacement --save-sampling-trace)
        elif [[ "$stage" == schedule-screen ]]; then
            options=(--cluster-sampling power --cluster-sampling-alpha 0.75 --cluster-sampling-policy replacement)
            if [[ "$sampling" == *dynamic* ]]; then
                options+=(--cluster-sampling-start-alpha 0.5 --cluster-sampling-start-epochs 5)
            fi
            case "$sampling" in
                *_freeze5) options+=(--head-freeze-epochs 5) ;;
                *_freeze_all) head_scale=0 ;;
            esac
        elif [[ "$stage" == power-screen ]]; then
            case "$sampling" in
                *_power075_*) alpha=0.75 ;;
                *_power050_*) alpha=0.5 ;;
                *_power100_*) alpha=1.0 ;;
            esac
            options=(--cluster-sampling power --cluster-sampling-alpha "$alpha" --cluster-sampling-policy "${sampling##*_}")
        fi
        dir="$root/${sampling}_seed${seed}"
        mkdir "$dir"
        echo "开始训练 $dir"
        "${runner[@]}" -u "$train" \
            --data-dir "$DATA_DIR" --work-dir "$dir" --rf-channels 1 --labels {1..16} \
            --device "$DEVICE" --amp --batch-size 64 --encode-batch-size 64 \
            --epochs 30 --inner-epochs 3 --n-clusters 40 --seed "$seed" \
            "${options[@]}" --learning-rate 1e-4 --head-lr-scale "$head_scale" --cosine-scale 10 \
            --mod-tau 0.15 --stft-time-topk 4 --periodicity-alpha 1 \
            --periodicity-target modulation --mod-embedding-beta 0.5 \
            --augment-time-roll --augment-noise-std 0.01 --augment-time-mask-prob 0 \
            --label-smoothing 0 --warmup-epochs 0 2>&1 | tee "$dir/train.log"
    done
done
if [[ "$stage" == stability-screen ]]; then
    "$PY" scripts/analyze_ch1_stability.py replay "$root"
elif [[ "$stage" == schedule-screen ]]; then
    "$PY" scripts/eval_ch1_sampling.py "$root" --schedule-screen --allow-missing-reference \
        --b0-dir "${B0_DIR:-outputs/CH1_AL_K40_power_screen_LQFSHHBG/B0_power075_replacement_seed43}"
elif [[ "$stage" == power-screen ]]; then
    "$PY" scripts/eval_ch1_sampling.py "$root" --power-screen --allow-missing-reference \
        --baselines "${BASELINES:-outputs/CH1_AL_K40_screen_HGTYDapZ}"
    touch "$root/DONE"
fi
echo "实验完成 $root"
