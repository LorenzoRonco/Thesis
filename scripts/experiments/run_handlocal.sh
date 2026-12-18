#!/bin/bash
# Mani in coordinate locali (--hand_local) sul best attuale (face_local); seed da SEEDS (default 42 43 44).
# Senza --bucket_seed_from_seed: confronto pulito con phoenix_l127_validstats_facelocal_s* (unica differenza --hand_local).
cd "$(dirname "$0")/../.."
for SEED in ${SEEDS:-42 43 44}; do
  SEED=$SEED EXTRA="--aug_fix_mask --stats_valid_only --face_local --hand_local" RUNS="l127_validstats_handlocal:landmarks_l127:0.0" \
    scripts/experiments/run_layouts.sh
done
