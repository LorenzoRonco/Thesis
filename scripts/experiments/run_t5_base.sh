#!/bin/bash
# Stage 2 più grande: mT5-base, stesso setup di mT5-small (run_t5.sh), poi pipeline dev+test con il best Stage 1 (2 seed).
# Niente expandable_segments: con il driver NVIDIA non riavviato fa crashare NVML. Uso: SEED=42 [TAG=reg EXTRA="--dropout 0.2 ..."] setsid nohup bash ... &
set -e
cd "$(dirname "$0")/../.." && mkdir -p logs
SEED=${SEED:-42}; N=mt5-base${TAG:+_$TAG}_s$SEED; O=outputs/stage2_$N; PY=.venv/bin/python
[ -f $O/results.json ] || $PY -u -m transformer_only.train_stage2_t5 --model google/mt5-base --output_dir $O --seed $SEED \
  --optim adafactor --micro_batch_size 4 --eval_batch_size 8 $EXTRA > logs/train_s2_$N.log 2>&1
for S1 in 42 43; do for s in dev test; do
  R=outputs/phoenix_l127_noflip_validstats_s$S1
  $PY -u -m transformer_only.evaluate --mode pipeline \
    --checkpoint $R/best.pt --stage1_dir $R --stage2_t5 $O/best \
    --val_csv dataset/PHOENIX-2014-T.$s.corpus.csv --landmarks_dir dataset/landmarks_l127_$s \
    --train_csv dataset/PHOENIX-2014-T.train.corpus.csv --train_landmarks_dir dataset/landmarks_l127_train \
    > logs/eval_pipeline_validstats_s${S1}_${N}_$s.log 2>&1
done; done
grep -H "WER gloss\|BLEU-4" logs/eval_pipeline_validstats_s*_${N}_*.log
