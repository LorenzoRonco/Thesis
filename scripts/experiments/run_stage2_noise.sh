#!/bin/bash
# ARCHIVIATO, non più usato: Stage 2 custom con rumore sulle glosse (peggiore); tenuto solo per riprodurre i risultati in docs/experiments.md.
set -e
cd "$(dirname "$0")/../.." && mkdir -p logs
PY=.venv/bin/python
VAL=outputs/phoenix_run1/dev_pred_gloss.csv
$PY -u -m transformer_only.train_stage2 --stage1_dir outputs/phoenix_run1 --val_csv $VAL --output_dir outputs/phoenix_stage2_clean > logs/train_stage2_clean.log 2>&1
$PY -u -m transformer_only.train_stage2 --stage1_dir outputs/phoenix_run1 --val_csv $VAL --output_dir outputs/phoenix_stage2_noise --gloss_noise 0.29 0.07 0.07 > logs/train_stage2_noise.log 2>&1
for run in clean noise; do for s in dev test; do
  $PY -u -m transformer_only.evaluate --mode pipeline --checkpoint outputs/phoenix_run1/best.pt \
    --stage2_checkpoint outputs/phoenix_stage2_$run/best.pt --stage2_dir outputs/phoenix_stage2_$run --stage1_dir outputs/phoenix_run1 \
    --val_csv dataset/PHOENIX-2014-T.$s.corpus.csv --landmarks_dir dataset/landmarks_$s \
    --train_csv dataset/PHOENIX-2014-T.train.corpus.csv --train_landmarks_dir dataset/landmarks_train > logs/eval_pipeline_${run}_$s.log 2>&1
done; done
grep -H "BLEU-4" logs/eval_pipeline_clean_*.log logs/eval_pipeline_noise_*.log
