#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 4 )); then
    echo "usage: $0 DATASET_LABEL SPLIT_DIR SMILE_ROOT [OUT_DIR]" >&2
    exit 2
fi

dataset_label="$1"
split_dir="$2"
smile_root="$3"
out_dir="${4:-outputs/jitter_reference/${dataset_label}}"

# Frozen SPEAR weighted-sum jitter reference: W&B run 19p0z4sr.
# Only the layer mixture and 512-unit GELU probe are optimized.
command=(uv run ssl-probe train
    --dataset "${dataset_label}"
    --train-manifest "${split_dir}/train.csv"
    --val-manifest "${split_dir}/val.csv"
    --smile-root "${smile_root}"
    --encoder spear --encoder-kwargs '{"layer":null}'
    --batch-mode frames --layer-fusion weighted-sum
    --target jitter --target-normalization standardize
    --context-size 7 --hidden-dim 512 --nonlinearity gelu
    --frame-batch-size 256
    --inference-frame-budget "${INFERENCE_FRAME_BUDGET:-2560}"
    --lr 0.001 --weight-decay 0.0001 --warmup 0.05
    --max-steps "${MAX_STEPS:-10000}"
    --val-check-interval "${VAL_CHECK_INTERVAL:-2000}"
    --seed 115 --experiment-label reference-19p0z4sr
    --out-dir "${out_dir}"
)
printf 'command:'
printf ' %q' "${command[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" != "1" ]]; then
    exec "${command[@]}"
fi
