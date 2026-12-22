#!/usr/bin/env bash
# 服务器仓库根目录执行 bash scripts/run_ch0_byol.sh
set -euo pipefail
PY=${PY:-/home/wurixin/venv-3.10/bin/python}
DATA_DIR=${DATA_DIR:-/mnt/ssd/wurixin/DroneRFa_stft_512_512}
DEVICE=${DEVICE:-cuda:0}
BASELINE_DIR=${BASELINE_DIR:-outputs/CH0_AL_f512_t512_K60_ep30_seed43}
mkdir -p outputs
root="outputs/CH0_BYOL_V2_seed43_$(date +%Y%m%d_%H%M%S)"
mkdir "$root"
echo "实验目录 $root"
"$PY" -u scripts/train_stft_ssl.py --data-dir "$DATA_DIR" --baseline-dir "$BASELINE_DIR" \
    --device "$DEVICE" --work-dir "$root" --batch-size 64 --epochs 50 --seed 43 2>&1 | tee "$root/train.log"
echo "训练已完成。单独补图可运行 $PY scripts/export_byol_review.py --run-dir $root --data-dir $DATA_DIR"
"$PY" -u scripts/export_byol_review.py --run-dir "$root" --data-dir "$DATA_DIR"
echo "请将 $root 整个目录复制回本地，再运行"
echo "~/venv-3.12/bin/python scripts/eval_ch0_byol.py --run-dir $root"
