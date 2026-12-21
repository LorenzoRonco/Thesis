#!/bin/bash
# Ablation: validstats con stats calcolate dopo il clamp a [0, 1] (--stats_clamp), come fa già il percorso face_local.
# Separa il guadagno di --face_local dalla correzione delle stats di z. Seed da SEEDS (default 42 43 44).
cd "$(dirname "$0")/../.."
for SEED in ${SEEDS:-42 43 44}; do
  SEED=$SEED EXTRA="--aug_fix_mask --stats_valid_only --stats_clamp" RUNS="l127_validstats_clamp:landmarks_l127:0.0" \
    scripts/experiments/run_layouts.sh
done
RUNS=l127_validstats_clamp scripts/experiments/run_eval_bs1.sh
