#!/bin/bash
# face_local + --keep_z: clamp solo su x/y, z grezza (oggi z è quasi sempre 0 dopo il clamp; per le mani è relativa al polso).
# Valutazione pipeline con batch 8 (storico) e batch 1 (protocollo corretto). Seed da SEEDS (default 42 43 44).
cd "$(dirname "$0")/../.."
for SEED in ${SEEDS:-42 43 44}; do
  SEED=$SEED EXTRA="--aug_fix_mask --stats_valid_only --face_local --keep_z" RUNS="l127_validstats_facelocal_keepz:landmarks_l127:0.0" \
    scripts/experiments/run_layouts.sh
done
RUNS=l127_validstats_facelocal_keepz scripts/experiments/run_eval_bs1.sh
