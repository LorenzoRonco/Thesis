#!/bin/bash
set -e
cd "$(dirname "$0")/../.." && mkdir -p logs
PY=.venv/bin/python
$PY -u -m transformer_only.train_stage2 --stage1_dir outputs/phoenix_run1 > logs/train_stage2.log 2>&1
COMMON="--train_csv dataset/PHOENIX-2014-T.train.corpus.csv --train_landmarks_dir dataset/landmarks_train --stage1_dir outputs/phoenix_run1 --stage2_dir outputs/phoenix_stage2"
for split in dev test; do
  CSV=dataset/PHOENIX-2014-T.$split.corpus.csv; LM=dataset/landmarks_$split
  $PY -u -m transformer_only.evaluate --mode stage1 --checkpoint outputs/phoenix_run1/best.pt --val_csv $CSV --landmarks_dir $LM $COMMON > logs/eval_stage1_$split.log 2>&1
  $PY -u -m transformer_only.evaluate --mode stage2 --val_csv $CSV $COMMON > logs/eval_stage2_$split.log 2>&1
  $PY -u -m transformer_only.evaluate --mode pipeline --checkpoint outputs/phoenix_run1/best.pt --stage2_checkpoint outputs/phoenix_stage2/best.pt --val_csv $CSV --landmarks_dir $LM $COMMON > logs/eval_pipeline_$split.log 2>&1
done
echo ALL_DONE
