#!/bin/bash
# Warmup più corto (--warmup_steps 1000, default 4000) sul best attuale (face_local); seed da SEEDS (default 42 43 44).
# Ipotesi: i seed "lenti" si separano a ~step 200-300, in pieno warmup (vedi docs/experiments.md).
cd "$(dirname "$0")/../.."
for SEED in ${SEEDS:-42 43 44}; do
  SEED=$SEED EXTRA="--aug_fix_mask --stats_valid_only --face_local --warmup_steps 1000" RUNS="l127_validstats_facelocal_wu1000:landmarks_l127:0.0" \
    scripts/experiments/run_layouts.sh
done
