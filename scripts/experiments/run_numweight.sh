#!/bin/bash
# Loss CE pesata sulle glosse numeriche (--number_weight 2.0) sul best attuale (face_local); seed da SEEDS (default 42 43 44).
# Motivazione: fase 0, i numeri sono gli errori di glossa più costosi in BLEU (docs/experiments.md).
cd "$(dirname "$0")/../.."
for SEED in ${SEEDS:-42 43 44}; do
  SEED=$SEED EXTRA="--aug_fix_mask --stats_valid_only --face_local --number_weight ${W:-2.0}" RUNS="l127_validstats_facelocal_num${W:-2.0}:landmarks_l127:0.0" \
    scripts/experiments/run_layouts.sh
done
