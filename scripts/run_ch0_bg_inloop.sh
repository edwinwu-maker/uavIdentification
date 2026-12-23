#!/usr/bin/env bash
# 服务器仓库根目录执行：
#   初筛（seed=43，4 组在线实验 + 评估）：bash scripts/run_ch0_bg_inloop.sh [screen]
#   复验（seed=42,44，仅补跑初筛通过组）：bash scripts/run_ch0_bg_inloop.sh confirm <初筛目录>
# 可通过环境变量覆盖：PY、DATA_DIR、DEVICE、B0_DIR。
set -euo pipefail

PY=${PY:-/home/wurixin/venv-3.10/bin/python}
DATA_DIR=${DATA_DIR:-/mnt/ssd/wurixin/DroneRFa_stft_512_512}
DEVICE=${DEVICE:-cuda:0}
B0_DIR=${B0_DIR:-outputs/CH0_AL_freeze_screen_gu6TtUBW}

train=scripts/train_stft_deepcluster.py
evaluate=scripts/eval_ch0_bg_inloop.py

[[ -d "$DATA_DIR" ]] || { echo "找不到数据目录 $DATA_DIR" >&2; exit 1; }
[[ -f "$B0_DIR/frozen_seed43/deepcluster.pt" ]] || {
    echo "找不到离线基准权重 $B0_DIR/frozen_seed43/deepcluster.pt" >&2
    exit 1
}

if [[ $# -eq 0 || ( $# -eq 1 && $1 == screen ) ]]; then
    mode=screen
    seeds=(43)
    groups=(inloop_s2_a inloop_s2_b inloop_s1d_a inloop_s1d_b)
    mkdir -p outputs
    root=$(mktemp -d outputs/CH0_AL_bg_inloop_screen_XXXXXXXX)
    check_args=(--check-env --data-dir "$DATA_DIR" --b0-dir "$B0_DIR")
    eval_args=(--root "$root" --data-dir "$DATA_DIR" --b0-dir "$B0_DIR" --device "$DEVICE")
elif [[ $# -eq 2 && $1 == confirm ]]; then
    mode=confirm
    seeds=(42 44)
    root=$2
    [[ -f "$root/comparison.json" ]] || { echo "找不到初筛报告 $root/comparison.json" >&2; exit 1; }
    # 读取初筛 Go/No-Go 结果，仅补跑通过的组以节省算力。
    groups=()
    while IFS= read -r g; do
        [[ -n "$g" ]] && groups+=("$g")
    done < <(
        "$PY" -c 'import json, sys
from pathlib import Path
data = json.loads((Path(sys.argv[1]) / "comparison.json").read_text(encoding="utf-8"))
if not data.get("any_passed"):
    sys.exit("初筛未通过（any_passed=False），跳过复验")
passed = data.get("passed_groups") or []
if not passed:
    sys.exit("初筛 passed_groups 为空，跳过复验")
for name in passed:
    print(name)' "$root"
    )
    for s in 42 44; do
        [[ -f "$B0_DIR/frozen_seed$s/deepcluster.pt" ]] || {
            echo "复验缺少离线基准权重 $B0_DIR/frozen_seed$s/deepcluster.pt" >&2
            exit 1
        }
    done
    check_args=(--check-env --confirm --data-dir "$DATA_DIR" --b0-dir "$B0_DIR")
    eval_args=(--root "$root" --data-dir "$DATA_DIR" --b0-dir "$B0_DIR" --device "$DEVICE" --confirm)
else
    echo "用法: bash scripts/run_ch0_bg_inloop.sh [screen | confirm <初筛目录>]" >&2
    exit 2
fi

echo "实验模式: $mode | 目录: $root | 待跑组别: ${groups[*]} | 种子: ${seeds[*]}"

# 长训练前快速校验数据目录中的 T0000*.h5、历史固定评估集及 B0 基准权重。
t0_count=$(find "$DATA_DIR" -type f -name 'T0000*.h5' | wc -l | tr -d ' ')
[[ "$t0_count" -gt 0 ]] || { echo "数据目录 $DATA_DIR 下未找到 T0000*.h5 背景文件" >&2; exit 1; }
"$PY" "$evaluate" "${check_args[@]}"

for seed in "${seeds[@]}"; do
    for group in "${groups[@]}"; do
        case "$group" in
            inloop_s2_a)
                bg_args=(--bg-suppression-mode whiten --bg-whiten-eta 0.60 --bg-inloop-apply kmeans-only)
                ;;
            inloop_s2_b)
                bg_args=(--bg-suppression-mode whiten --bg-whiten-eta 0.60 --bg-inloop-apply kmeans-and-head)
                ;;
            inloop_s1d_a)
                bg_args=(--bg-suppression-mode damped-subspace --bg-subspace-rank 16 --bg-damped-eps 0.15 --bg-inloop-apply kmeans-only)
                ;;
            inloop_s1d_b)
                bg_args=(--bg-suppression-mode damped-subspace --bg-subspace-rank 16 --bg-damped-eps 0.15 --bg-inloop-apply kmeans-and-head)
                ;;
            *)
                echo "未知实验组名: $group" >&2
                exit 2
                ;;
        esac

        dir="$root/${group}_seed$seed"
        mkdir "$dir"
        echo "开始训练 $dir (${bg_args[*]})"
        "$PY" -u "$train" \
            --data-dir "$DATA_DIR" --work-dir "$dir" --rf-channels 0 --labels {1..16} \
            --device "$DEVICE" --amp --batch-size 64 --encode-batch-size 64 \
            --epochs 30 --inner-epochs 3 --n-clusters 60 --seed "$seed" \
            --cluster-sampling inverse-sqrt --learning-rate 1e-4 --head-lr-scale 0 --cosine-scale 10 \
            --mod-tau 0.15 --stft-time-topk 4 --periodicity-alpha 1 \
            --periodicity-target modulation --mod-embedding-beta 0.5 \
            --augment-time-roll --augment-noise-std 0.01 --augment-time-mask-prob 0 \
            --label-smoothing 0 --warmup-epochs 0 \
            "${bg_args[@]}" 2>&1 | tee "$dir/train.log"
    done
done

echo "开始统一对照评估..."
"$PY" "$evaluate" "${eval_args[@]}"
