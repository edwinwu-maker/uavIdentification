#!/usr/bin/env bash
# 在仓库根目录执行 bash scripts/run_round9.sh，可用 PY 和 DATA_DIR 覆盖服务器路径。
set -euo pipefail

if [[ ${1:-} != --worker ]]; then
    PY=${PY:-/home/wurixin/venv-3.10/bin/python}
    DATA_DIR=${DATA_DIR:-/mnt/ssd/wurixin/DroneRFa_stft}
    [[ -f scripts/train_stft_deepcluster.py ]] || { echo "请在仓库根目录运行" >&2; exit 1; }
    [[ -x "$PY" ]] || { echo "找不到 Python 可执行文件 $PY" >&2; exit 1; }
    [[ -d "$DATA_DIR" ]] || { echo "找不到数据目录 $DATA_DIR" >&2; exit 1; }

    ROOT="outputs/D2_D3_v1_ch0_f512_t512_ep30_round9_$(date +%Y%m%d_%H%M%S)"
    mkdir -p outputs
    mkdir "$ROOT"
    cp "$0" "$ROOT/run.sh"
    nohup bash "$ROOT/run.sh" --worker "$ROOT" "$PY" "$DATA_DIR" >"$ROOT/all.log" 2>&1 </dev/null &
    echo "$!" >"$ROOT/run.pid"
    echo "已启动 Round 9，PID $!"
    echo "tail -f $ROOT/all.log"
    exit 0
fi

ROOT=$2
PY=$3
DATA_DIR=$4
FAILED=0
START=$(date +%s)

run_exp() {
    local name=$1 inner=$2 scale=$3 begin status
    shift 3
    local dir="$ROOT/$name"
    begin=$(date +%s)
    echo "START  $name  $(date '+%F %T')"
    # 单组失败后继续下一组。pipefail 让训练失败能穿过 tee 返回。
    if mkdir "$dir" && "$PY" -u scripts/train_stft_deepcluster.py \
        --data-dir "$DATA_DIR" --work-dir "$dir" --rf-channels 0 --device cuda:0 --amp \
        --labels {1..16} --batch-size 64 --encode-batch-size 64 \
        --epochs 30 --inner-epochs "$inner" --n-clusters 60 \
        --learning-rate 1e-4 --head-lr-scale 5 --cosine-scale "$scale" \
        --augment-time-roll --mod-tau 0.15 --seed 42 \
        --stft-time-topk 1 --periodicity-alpha 0 --mod-embedding-beta 0 "$@" 2>&1 | tee "$dir/train.log"
    then
        status=SUCCESS
    else
        status=FAILED
        FAILED=$((FAILED + 1))
    fi
    echo "$status  $name  $(( $(date +%s) - begin ))s" | tee -a "$ROOT/summary.txt"
}

# 以 03_C 为基线，依次传入实验名、inner_epochs、cosine_scale 和各组增强或训练参数。
run_exp 39_AM_A0_baseline      3 10 --augment-noise-std 0.010
run_exp 40_AN_A1_inner1        1 10 --augment-noise-std 0.010
run_exp 41_AO_A2_noise030      3 10 --augment-noise-std 0.030
run_exp 42_AP_A3_noise_uniform 3 10 --augment-noise-std-range 0 0.05
run_exp 43_AQ_A4_time_mask     3 10 --augment-noise-std 0.010 --augment-time-mask-prob 0.7 --augment-time-mask-width 24 64
run_exp 44_AR_A5_smoothing     3 10 --augment-noise-std 0.010 --label-smoothing 0.1
run_exp 45_AS_A6_scale7        3  7 --augment-noise-std 0.010
run_exp 46_AT_A7_warmup5       3 10 --augment-noise-std 0.010 --warmup-epochs 5

echo "ROUND 9 FINISHED  SUCCESS $((8 - FAILED))/8  FAILED $FAILED/8  TOTAL $(( $(date +%s) - START ))s"
if (( FAILED > 0 )); then
    touch "$ROOT/FAILED"
    exit 1
fi
touch "$ROOT/DONE"
