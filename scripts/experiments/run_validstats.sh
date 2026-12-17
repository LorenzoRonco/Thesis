#!/bin/bash
# Layout 127 senza flip + maschera corretta + stats di normalizzazione solo sui punti rilevati (--stats_valid_only),
# seed da SEEDS (default 42 43). Confronto diretto con run_fixmask.sh (unica differenza: --stats_valid_only).
cd "$(dirname "$0")/../.."
for SEED in ${SEEDS:-42 43}; do
  SEED=$SEED EXTRA="--aug_fix_mask --stats_valid_only" RUNS="l127_noflip_validstats:landmarks_l127:0.0" scripts/experiments/run_layouts.sh
done
