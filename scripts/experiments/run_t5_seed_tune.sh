#!/bin/bash
# ARCHIVIATO, non più usato: griglia di decoding mT5 (non trasferisce al test); tenuto solo per riprodurre i risultati in docs/experiments.md.
# Secondo seed di mT5-small + taratura della decodifica sul dev per entrambi i seed.
set -e
cd "$(dirname "$0")/../.." && mkdir -p logs
PY=.venv/bin/python
[ -f outputs/stage2_mt5-small_s43/results.json ] || \
  $PY -u -m transformer_only.train_stage2_t5 --model google/mt5-small --seed 43 --output_dir outputs/stage2_mt5-small_s43 > logs/train_s2_mt5-small_s43.log 2>&1
for d in stage2_mt5-small stage2_mt5-small_s43; do
  $PY -u -m transformer_only.tune_decoding_t5 --model_dir outputs/$d > logs/tune_$d.log 2>&1
done
grep -h "^\[T5\]" logs/train_s2_mt5-small_s43.log; grep -H "^\[TUNE\]" logs/tune_stage2_mt5-small*.log
