#!/bin/bash
# ARCHIVIATO, non più usato: presence flags e lambda_ctc (neutri/peggiori); tenuto solo per riprodurre i risultati in docs/experiments.md.
# Base: layout 127, no flip, --aug_fix_mask --stats_valid_only (run_validstats.sh, lambda_ctc 0.7).
# 1) + --presence_flags, seed 42 e 43.  2) lambda_ctc 0.4 e 1.0, solo seed 42 (screening; il migliore va confermato col 43).
cd "$(dirname "$0")/../.."
BASE="--aug_fix_mask --stats_valid_only"
for SEED in 42 43; do
  SEED=$SEED EXTRA="$BASE --presence_flags" RUNS="l127_validstats_presence:landmarks_l127:0.0" scripts/experiments/run_layouts.sh
done
for C in 0.4 1.0; do
  SEED=42 EXTRA="$BASE --lambda_ctc $C" RUNS="l127_validstats_ctc$C:landmarks_l127:0.0" scripts/experiments/run_layouts.sh
done
