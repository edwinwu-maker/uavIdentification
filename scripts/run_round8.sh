#!/usr/bin/env bash
# 在仓库根目录执行 bash scripts/run_round8.sh，可用 PY 和 DATA_DIR 覆盖服务器路径。
set -euo pipefail

if [[ ${1:-} != --worker ]]; then
    PY=${PY:-/home/wurixin/venv-3.10/bin/python}
    DATA_DIR=${DATA_DIR:-/mnt/ssd/wurixin/DroneRFa_stft}
    [[ -f scripts/train_stft_deepcluster.py ]] || { echo "请在仓库根目录运行" >&2; exit 1; }
    [[ -x "$PY" ]] || { echo "找不到 Python 可执行文件 $PY" >&2; exit 1; }
    [[ -d "$DATA_DIR" ]] || { echo "找不到数据目录 $DATA_DIR" >&2; exit 1; }

    ROOT="outputs/D2_D3_v1_ch0_f512_t512_ep30_round8_$(date +%Y%m%d_%H%M%S)"
    mkdir -p outputs
    mkdir "$ROOT"
    cp "$0" "$ROOT/run.sh"
    nohup bash "$ROOT/run.sh" --worker "$ROOT" "$PY" "$DATA_DIR" >"$ROOT/all.log" 2>&1 </dev/null &
    echo "$!" >"$ROOT/run.pid"
    echo "已启动 Round 8，PID $!"
    echo "tail -f $ROOT/all.log"
    exit 0
fi

ROOT=$2
PY=$3
DATA_DIR=$4
FAILED=0
START=$(date +%s)

run_exp() {
    local id=$1 alpha=$2 beta=$3 begin status
    local name="${id}_topk4_alpha${alpha}_beta${beta}_noise0.010_tau0.15_seed43"
    local dir="$ROOT/$name"
    begin=$(date +%s)
    echo "START  $name  $(date '+%F %T')"
    # 单组失败后继续下一组。pipefail 让训练失败能穿过 tee 返回。
    if mkdir "$dir" && "$PY" -u scripts/train_stft_deepcluster.py \
        --data-dir "$DATA_DIR" --work-dir "$dir" --rf-channels 0 --device cuda:0 --amp \
        --labels {1..16} --batch-size 64 --encode-batch-size 64 \
        --epochs 30 --inner-epochs 3 --n-clusters 60 \
        --learning-rate 1e-4 --head-lr-scale 5 --cosine-scale 10 \
        --augment-time-roll --augment-noise-std 0.010 --mod-tau 0.15 --seed 43 \
        --stft-time-topk 4 --periodicity-alpha "$alpha" --periodicity-target modulation --mod-embedding-beta "$beta" 2>&1 | tee "$dir/train.log"
    then
        status=SUCCESS
    else
        status=FAILED
        FAILED=$((FAILED + 1))
    fi
    echo "$status  $name  $(( $(date +%s) - begin ))s" | tee -a "$ROOT/summary.txt"
}

run_exp 34_AH 0.0 0.25
run_exp 35_AI 0.0 0.50
run_exp 36_AJ 0.0 1.00
run_exp 37_AK 1.0 0.25
run_exp 38_AL 1.0 0.50

echo "ROUND 8 FINISHED  SUCCESS $((5 - FAILED))/5  FAILED $FAILED/5  TOTAL $(( $(date +%s) - START ))s"
if (( FAILED > 0 )); then
    touch "$ROOT/FAILED"
    exit 1
fi
touch "$ROOT/DONE"
