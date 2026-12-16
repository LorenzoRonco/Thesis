#!/bin/bash
# ARCHIVIATO, non più usato: sweep del rescoring CTC su phoenix_det (neutro); tenuto solo per riprodurre i risultati in docs/experiments.md.
# Sweep del peso CTC scelto sulla BLEU della pipeline completa (landmark → glosse → mT5), solo dev.
cd "$(dirname "$0")/../.." && mkdir -p logs
run() { .venv/bin/python -m transformer_only.evaluate --mode pipeline --ctc_weight $1 \
  --checkpoint outputs/phoenix_det/best.pt --stage1_dir outputs/phoenix_det \
  --stage2_t5 outputs/stage2_mt5-small/best \
  --val_csv dataset/PHOENIX-2014-T.dev.corpus.csv --landmarks_dir dataset/landmarks_dev \
  --train_csv dataset/PHOENIX-2014-T.train.corpus.csv --train_landmarks_dir dataset/landmarks_train \
  > logs/ctc_sweep_bleu_dev_w$1.log 2>&1; }
for pair in "0.1 0.2" "0.3 0.4" "0.5 0.6" "0.8 0.9"; do
  set -- $pair; run $1 & run $2 & wait
done
grep -H "BLEU-4" logs/ctc_sweep_bleu_dev_w*.log
