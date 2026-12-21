#!/bin/bash
# Valutazione pipeline con --batch_size 1: niente padding, che con GroupNorm nella CNN temporale cambia le feature
# (docs/experiments.md). RUNS = nomi senza seed, es. "l127_validstats_facelocal"; seed da SEEDS (default 42 43 44).
cd "$(dirname "$0")/../.." && mkdir -p logs
for R in $RUNS; do for SEED in ${SEEDS:-42 43 44}; do for m in mt5-small mt5-small_s43; do for s in dev test; do
  log=logs/eval_bs1_${R}_s${SEED}_${m}_$s.log
  grep -q "BLEU-4" $log 2>/dev/null || .venv/bin/python -u -m transformer_only.evaluate --mode pipeline --batch_size 1 \
    --checkpoint outputs/phoenix_${R}_s$SEED/best.pt --stage1_dir outputs/phoenix_${R}_s$SEED --stage2_t5 outputs/stage2_$m/best \
    --val_csv dataset/PHOENIX-2014-T.$s.corpus.csv --landmarks_dir dataset/landmarks_l127_$s \
    --train_csv dataset/PHOENIX-2014-T.train.corpus.csv > $log 2>&1
done; done; done; done
grep -H "WER gloss\|BLEU-4" logs/eval_bs1_*.log
