#!/bin/bash
# Estrazione completa (553 punti MediaPipe per frame) di train/dev/test in parallelo. Riprende da dove si è fermata.
cd "$(dirname "$0")/../.." && mkdir -p logs
N=${N:-24}
for split in dev test train; do
  for i in $(seq 0 $((N-1))); do
    .venv/bin/python scripts/extract_landmarks.py --split $split --data-dir dataset/video/$split --raw \
      --shard $i/$N --output-dir dataset/landmarks_raw_$split > logs/extract_raw_${split}_$i.log 2>&1 &
  done
  wait
done
for split in dev test train; do echo "$split: $(ls dataset/landmarks_raw_$split | wc -l) file"; done
grep -l "Failed          : [1-9]" logs/extract_raw_*.log
