#!/usr/bin/env bash
# 仓库根目录执行 bash scripts/run_ch1_ablation.sh [screen|confirm|all]
set -euo pipefail
case "${1:-all}" in
    screen) seeds=(43) ;;
    confirm) seeds=(42 44) ;;
    all) seeds=(43 42 44) ;;
    *) echo "用法 bash scripts/run_ch1_ablation.sh [screen|confirm|all]" >&2; exit 2 ;;
esac
PY=${PY:-/home/wurixin/venv-3.10/bin/python}
DATA_DIR=${DATA_DIR:-/mnt/ssd/wurixin/DroneRFa_stft_512_512}
DEVICE=${DEVICE:-cuda:0}
train="${CH1_CODE:-.}/scripts/train_stft_deepcluster.py"
[[ -d "$DATA_DIR" ]] || { echo "找不到数据目录 $DATA_DIR" >&2; exit 1; }
help_text=$("$PY" "$train" --help)
[[ "$help_text" == *--no-modulation* ]] || { echo "请同步训练代码" >&2; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p outputs
root=$(mktemp -d outputs/CH1_K40_ablation_XXXXXXXX)
echo "结果目录 $root"
echo 'run,dim,nmi,largest_cluster_fraction,min_cluster_size,mod_distance_share' > "$root/summary.csv"
for seed in "${seeds[@]}"; do
    for group in A0 A1 A2; do
        case "$group" in
            A0) options=(--periodicity-alpha 1 --mod-embedding-beta 0.5) ;;
            A1) options=(--periodicity-alpha 1 --mod-embedding-beta 0) ;;
            A2) options=(--no-modulation --periodicity-alpha 0 --mod-embedding-beta 0) ;;
        esac
        dir="$root/${group}_seed${seed}"
        mkdir "$dir"
        echo "开始训练 $dir"
        "$PY" -u "$train" --data-dir "$DATA_DIR" --work-dir "$dir" --rf-channels 1 --labels {1..16} \
            --device "$DEVICE" --amp --batch-size 64 --encode-batch-size 64 \
            --epochs 30 --inner-epochs 3 --n-clusters 40 --seed "$seed" \
            --cluster-sampling power --cluster-sampling-alpha 0.75 --cluster-sampling-policy replacement \
            --execution-mode deterministic --save-stability-trace \
            --learning-rate 1e-4 --head-lr-scale 5 --cosine-scale 10 \
            --mod-tau 0.15 --stft-time-topk 4 --periodicity-target modulation "${options[@]}" \
            --augment-time-roll --augment-noise-std 0.01 --augment-time-mask-prob 0 \
            --label-smoothing 0 --warmup-epochs 0 2>&1 | tee "$dir/train.log"
        "$PY" - "$dir" <<'PY' | tee -a "$root/summary.csv"
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
report = json.loads((run / "training_report.json").read_text())
s = report["training_summary"]
print(run.name, report["latent_dim"], s["final_reassignment_nmi"], s["final_largest_cluster_fraction"],
      s["final_min_cluster_size"], s["mod_distance_share"], sep=",")
PY
    done
done
touch "$root/DONE"
echo "实验完成 $root/summary.csv"
