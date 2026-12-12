#!/bin/bash
# Layout 127 senza flip con la maschera di padding corretta dopo frame drop/speed (--aug_fix_mask), seed 42 e 43.
cd "$(dirname "$0")/../.."
for SEED in 42 43; do
  SEED=$SEED EXTRA=--aug_fix_mask RUNS="l127_noflip_fixmask:landmarks_l127:0.0" scripts/experiments/run_layouts.sh
done
