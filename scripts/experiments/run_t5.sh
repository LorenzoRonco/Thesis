#!/bin/bash
# Stage 2 pre-addestrato: mT5-small vs ByT5-small, stesso budget, epoca scelta su glosse predette del dev.
set -e
cd "$(dirname "$0")/../.." && mkdir -p logs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in mt5-small byt5-small; do
  [ -f outputs/stage2_$m/results.json ] && continue
  mb=16; [ $m = byt5-small ] && mb=4   # ByT5: sequenze 4x più lunghe, batch 16 va in OOM
  .venv/bin/python -u -m transformer_only.train_stage2_t5 --model google/$m --output_dir outputs/stage2_$m --micro_batch_size $mb --eval_batch_size $mb > logs/train_s2_$m.log 2>&1
done
grep -h "^\[T5\]" logs/train_s2_mt5-small.log logs/train_s2_byt5-small.log
