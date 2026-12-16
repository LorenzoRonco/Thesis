#!/bin/bash
# ARCHIVIATO, non più usato: weight decay 1e-2 (neutro); tenuto solo per riprodurre i risultati in docs/experiments.md.
# Weight decay 1e-2 (default 1e-4) sul migliore attuale, solo seed 42 (screening). Confronto: validstats_s42 dev 20.65 / 20.63.
cd "$(dirname "$0")/../.."
SEED=${SEED:-42} EXTRA="--aug_fix_mask --stats_valid_only --weight_decay 1e-2" RUNS="l127_validstats_wd1e-2:landmarks_l127:0.0" scripts/experiments/run_layouts.sh
