#!/bin/bash
# Layout 127 (stile Google) con e senza specchiamento delle frasi, stessa estrazione e stesso seed.
# Richiede dataset/landmarks_raw_* (scripts/experiments/extract_raw.sh).
set -e
cd "$(dirname "$0")/../.." && mkdir -p logs
PY=.venv/bin/python
SEED=${SEED:-42}

for L in 127; do for s in train dev test; do
  [ -d dataset/landmarks_l${L}_$s ] || $PY -m transformer_only.raw_layouts $L dataset/landmarks_raw_$s dataset/landmarks_l${L}_$s
done; done

s1() {  # nome hflip_prob
  out=outputs/phoenix_$1_s$SEED
  [ -f $out/last.pt ] && return 0
  $PY -u -m transformer_only.train --seed $SEED --output_dir $out --hflip_prob $2 \
    --train_landmarks_dir dataset/landmarks_l127_train --val_landmarks_dir dataset/landmarks_l127_dev > logs/train_s1_$1_s$SEED.log 2>&1
}
# uno alla volta: in parallelo servirebbe expandable_segments (rotto con driver/NVML disallineati)
s1 l127 0.5
s1 l127_noflip 0.0

for R in l127 l127_noflip; do L=127; for m in mt5-small mt5-small_s43; do for s in dev test; do
  $PY -u -m transformer_only.evaluate --mode pipeline \
    --checkpoint outputs/phoenix_${R}_s$SEED/best.pt --stage1_dir outputs/phoenix_${R}_s$SEED --stage2_t5 outputs/stage2_$m/best \
    --val_csv dataset/PHOENIX-2014-T.$s.corpus.csv --landmarks_dir dataset/landmarks_l${L}_$s \
    --train_csv dataset/PHOENIX-2014-T.train.corpus.csv --train_landmarks_dir dataset/landmarks_l${L}_train \
    > logs/eval_pipeline_${R}_s${SEED}_${m}_$s.log 2>&1
done; done; done
grep -H "WER gloss\|BLEU-4" logs/eval_pipeline_l*_s${SEED}_*.log
