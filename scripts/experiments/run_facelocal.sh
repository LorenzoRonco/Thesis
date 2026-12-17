#!/bin/bash
# Viso in coordinate locali (--face_local) sul best attuale (layout 127, no flip, fix_mask, validstats); seed da SEEDS (default 42 43).
# Senza --bucket_seed_from_seed: confronto pulito con phoenix_l127_noflip_validstats_s42/_s43 (unica differenza --face_local).
cd "$(dirname "$0")/../.."
for SEED in ${SEEDS:-42 43}; do
  SEED=$SEED EXTRA="--aug_fix_mask --stats_valid_only --face_local" RUNS="l127_validstats_facelocal:landmarks_l127:0.0" \
    scripts/experiments/run_layouts.sh
done
