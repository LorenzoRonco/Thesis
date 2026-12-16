#!/bin/bash
# ARCHIVIATO, non più usato: rescoring CTC sul best attuale (neutro); tenuto solo per riprodurre i risultati in docs/experiments.md.
# Rescoring CTC (--ctc_weight) sul migliore attuale (phoenix_l127_noflip_validstats s42/s43), mT5 s42/s43, solo dev.
cd "$(dirname "$0")/../.." && mkdir -p logs
for w in 0.2 0.4 0.7; do for S in 42 43; do for m in mt5-small mt5-small_s43; do
  R=outputs/phoenix_l127_noflip_validstats_s$S
  .venv/bin/python -m transformer_only.evaluate --mode pipeline --ctc_weight $w \
    --checkpoint $R/best.pt --stage1_dir $R --stage2_t5 outputs/stage2_$m/best \
    --val_csv dataset/PHOENIX-2014-T.dev.corpus.csv --landmarks_dir dataset/landmarks_l127_dev \
    --train_csv dataset/PHOENIX-2014-T.train.corpus.csv --train_landmarks_dir dataset/landmarks_l127_train \
    > logs/ctc_sweep_best_s${S}_${m}_w$w.log 2>&1
done; done; done
grep -H "WER gloss\|BLEU-4" logs/ctc_sweep_best_*.log
