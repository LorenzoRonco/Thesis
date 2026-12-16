#!/bin/bash
# ARCHIVIATO, non più usato: Stage 2 custom con cross-validation (peggiore); tenuto solo per riprodurre i risultati in docs/experiments.md.
# Cross-validation a 5 fold per lo Stage 2 + riaddestramento deterministico completo.
set -e
cd "$(dirname "$0")/../.." && mkdir -p logs
PY=.venv/bin/python
CV=outputs/cv
DET=outputs/phoenix_det
TRAIN=dataset/PHOENIX-2014-T.train.corpus.csv
P=${P:-2}   # 3 in parallelo va in OOM su 12 GB
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1) Stage 1: 5 fold + modello completo, P in parallelo sulla GPU
s1() {
  if [ "$1" = full ]; then out=$DET; tr=$TRAIN; else out=$CV/fold$1; tr=$CV/fold$1_train.csv; fi
  [ -f $out/last.pt ] && return 0
  $PY -u -m transformer_only.train --train_csv $tr --output_dir $out > logs/train_s1_$1.log 2>&1
}
export -f s1; export PY CV DET TRAIN
printf "%s\n" full 0 1 2 3 4 | xargs -P $P -I{} bash -c 's1 {}'

# 2) Glosse predette: held-out di ogni fold (stats dal train del fold), dev e test dal modello completo
ev1() { # stage1_dir train_csv eval_csv landmarks_dir out_json
  $PY -u -m transformer_only.evaluate --mode stage1 --checkpoint $1/best.pt --stage1_dir $1 \
    --train_csv $2 --train_landmarks_dir dataset/landmarks_train --val_csv $3 --landmarks_dir $4 --save_hyps $5
}
for i in 0 1 2 3 4; do
  ev1 $CV/fold$i $CV/fold${i}_train.csv $CV/fold${i}_heldout.csv dataset/landmarks_train $CV/fold${i}_hyps.json > logs/eval_s1_fold$i.log 2>&1
  $PY -m transformer_only.cv_folds replace $CV/fold${i}_heldout.csv $CV/fold${i}_hyps.json $CV/fold${i}_pred.csv
done
for s in dev test; do
  ev1 $DET $TRAIN dataset/PHOENIX-2014-T.$s.corpus.csv dataset/landmarks_$s $DET/${s}_hyps.json > logs/eval_s1_det_$s.log 2>&1
done
$PY -m transformer_only.cv_folds replace dataset/PHOENIX-2014-T.dev.corpus.csv $DET/dev_hyps.json $DET/dev_pred_gloss.csv
{ head -1 $TRAIN; tail -n +2 -q $CV/fold?_pred.csv; } > $CV/train_pred.csv
{ cat $TRAIN; tail -n +2 -q $CV/fold?_pred.csv; } > $CV/train_gold_plus_pred.csv

# 3) Stage 2: glosse corrette / solo predette / corrette + predette; epoca scelta su glosse predette del dev
s2() {
  case $1 in clean) tr=$TRAIN;; pred) tr=$CV/train_pred.csv;; mix) tr=$CV/train_gold_plus_pred.csv;; esac
  $PY -u -m transformer_only.train_stage2 --stage1_dir $DET --train_csv $tr --val_csv $DET/dev_pred_gloss.csv \
    --output_dir outputs/phoenix_det_stage2_$1 > logs/train_s2_det_$1.log 2>&1
}
export -f s2
printf "%s\n" clean pred mix | xargs -P $P -I{} bash -c 's2 {}'

# 4) Pipeline completa
for run in clean pred mix; do for s in dev test; do
  $PY -u -m transformer_only.evaluate --mode pipeline --checkpoint $DET/best.pt --stage1_dir $DET \
    --stage2_checkpoint outputs/phoenix_det_stage2_$run/best.pt --stage2_dir outputs/phoenix_det_stage2_$run \
    --val_csv dataset/PHOENIX-2014-T.$s.corpus.csv --landmarks_dir dataset/landmarks_$s \
    --train_csv $TRAIN --train_landmarks_dir dataset/landmarks_train > logs/eval_pipeline_det_${run}_$s.log 2>&1
done; done
grep -H "WER\|BLEU-4" logs/eval_s1_det_*.log logs/eval_pipeline_det_*.log
