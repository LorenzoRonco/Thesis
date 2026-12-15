#!/bin/bash
# Oracolo N-best sul dev per il best attuale (2 seed Stage 1, mT5 s42). Uso: setsid nohup bash scripts/experiments/run_nbest.sh &
set -e
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
for S in 42 43; do
  R=outputs/phoenix_l127_noflip_validstats_s$S
  $PY -u -m transformer_only.evaluate --mode pipeline --nbest 8 \
    --checkpoint $R/best.pt --stage1_dir $R --stage2_t5 outputs/stage2_mt5-small/best \
    --val_csv dataset/PHOENIX-2014-T.dev.corpus.csv --landmarks_dir dataset/landmarks_l127_dev \
    --train_csv dataset/PHOENIX-2014-T.train.corpus.csv --train_landmarks_dir dataset/landmarks_l127_train \
    --save_hyps outputs/analysis/nbest_dev_s$S.json > logs/nbest_dev_s$S.log 2>&1
  grep -H "WER gloss\|BLEU-4" logs/nbest_dev_s$S.log
done
$PY -u scripts/analysis_nbest.py outputs/analysis/nbest_dev_s42.json outputs/analysis/nbest_dev_s43.json > logs/nbest_analysis.log 2>&1
