#!/bin/bash
# Stage 1 con layout di landmark diversi, con e senza specchiamento delle frasi, + valutazione pipeline.
# RUNS = "nome:cartella_landmark:hflip_prob ..." (cartella dataset/<prefisso>_{train,dev,test}).
# Il layout 127 richiede dataset/landmarks_raw_* (scripts/experiments/extract_raw.sh).
#   SEED=43 RUNS="l127_noflip:landmarks_l127:0.0" scripts/experiments/run_layouts.sh
set -e
cd "$(dirname "$0")/../.." && mkdir -p logs
PY=.venv/bin/python
SEED=${SEED:-42}
RUNS=${RUNS:-"l127:landmarks_l127:0.5 l127_noflip:landmarks_l127:0.0"}
# EXTRA: flag aggiuntivi per train.py (es. EXTRA=--aug_fix_mask)

for s in train dev test; do
  [ -d dataset/landmarks_l127_$s ] || $PY -m transformer_only.raw_layouts 127 dataset/landmarks_raw_$s dataset/landmarks_l127_$s
done

# uno alla volta: in parallelo servirebbe expandable_segments (rotto con driver/NVML disallineati)
# run concluso = epoch_metrics.csv arriva all'ultima epoca del config (last.pt si cancella a fine training: 500 MB a run)
finished() { [ -f $1/epoch_metrics.csv ] && [ "$(tail -1 $1/epoch_metrics.csv | cut -d, -f1)" = "$(grep -o '"epochs": [0-9]*' $1/config.json | grep -o '[0-9]*$')" ]; }
for run in $RUNS; do IFS=: read R D F <<< "$run"
  out=outputs/phoenix_${R}_s$SEED
  finished $out || $PY -u -m transformer_only.train --seed $SEED --output_dir $out --hflip_prob $F \
    --train_landmarks_dir dataset/${D}_train --val_landmarks_dir dataset/${D}_dev $EXTRA > logs/train_s1_${R}_s$SEED.log 2>&1
  rm -f $out/last.pt
done

for run in $RUNS; do IFS=: read R D F <<< "$run"; for m in mt5-small mt5-small_s43; do for s in dev test; do
  $PY -u -m transformer_only.evaluate --mode pipeline \
    --checkpoint outputs/phoenix_${R}_s$SEED/best.pt --stage1_dir outputs/phoenix_${R}_s$SEED --stage2_t5 outputs/stage2_$m/best \
    --val_csv dataset/PHOENIX-2014-T.$s.corpus.csv --landmarks_dir dataset/${D}_$s \
    --train_csv dataset/PHOENIX-2014-T.train.corpus.csv --train_landmarks_dir dataset/${D}_train \
    > logs/eval_pipeline_${R}_s${SEED}_${m}_$s.log 2>&1
done; done; grep -H "WER gloss\|BLEU-4" logs/eval_pipeline_${R}_s${SEED}_*.log; done
