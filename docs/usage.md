# Usage: Training and Evaluation Commands

All commands are run from the repository root. The examples use the default PHOENIX-2014-T paths.

The system has two stages:

- **Stage 1** – `SignLanguageTransformer`: landmarks → glosses
- **Stage 2** – glosses → German translation: either the custom `GlossToTextTransformer`
  or a fine-tuned pre-trained **mT5-small** (current best, see [experiments.md](experiments.md))

---

## 1. Landmark extraction

```bash
python scripts/extract_landmarks.py --split train --output-dir dataset/landmarks_train
python scripts/extract_landmarks.py --split dev   --output-dir dataset/landmarks_dev
python scripts/extract_landmarks.py --split test  --output-dir dataset/landmarks_test
```

Optional checks:

```bash
python scripts/inspect_landmarks.py --dir dataset/landmarks_dev   # statistics / validation of the .npy files
python scripts/visualize_landmarks.py --split dev
```

## 2. Training

```bash
# Stage 1 (landmarks → glosses), output in outputs/phoenix_run1
python -m transformer_only.train

# Stage 2 (glosses → text), output in outputs/phoenix_stage2
python -m transformer_only.train_stage2 --stage1_dir outputs/phoenix_run1
```

Both scripts accept CLI overrides such as `--epochs`, `--lr`, `--batch_size`, `--seed` and
`--output_dir` (see `--help`). The current best Stage 1 is `outputs/phoenix_det`:

```bash
python -m transformer_only.train --output_dir outputs/phoenix_det
```

### Stage 2 with mT5 (current best)

Fine-tunes on gold glosses (lowercased); the epoch is selected on **dev glosses predicted by Stage 1**,
so validation BLEU is already pipeline BLEU. The predicted-gloss CSVs are produced with
`evaluate --save_hyps` + `cv_folds replace` (see `scripts/experiments/run_cv.sh`).

```bash
python -m transformer_only.train_stage2_t5 --model google/mt5-small --output_dir outputs/stage2_mt5-small \
  --val_csv outputs/phoenix_det/dev_pred_gloss.csv
# ByT5 needs gradient accumulation on a 12 GB GPU:
python -m transformer_only.train_stage2_t5 --model google/byt5-small --micro_batch_size 4 --output_dir outputs/stage2_byt5-small
# Decoding grid (beam × length penalty) chosen on dev, writes outputs/stage2_mt5-small/decoding.json:
python -m transformer_only.tune_decoding_t5 --model_dir outputs/stage2_mt5-small
```

### Hand-gap interpolation (optional preprocessing)

Fills interior gaps ≤ 10 frames where MediaPipe lost a hand (edges and long gaps stay 0).
Train and evaluate with the interpolated directories everywhere (including `--train_landmarks_dir`,
which is used for normalisation stats):

```bash
for s in train dev test; do python -m transformer_only.interp_hands dataset/landmarks_$s dataset/landmarks_interp_$s; done
```

## 3. Evaluation

[`transformer_only/evaluate.py`](../transformer_only/evaluate.py) supports three modes.

### Stage 1 only (landmarks → glosses, metric: WER)

```bash
python -m transformer_only.evaluate --mode stage1 \
  --checkpoint outputs/phoenix_run1/best.pt \
  --val_csv dataset/PHOENIX-2014-T.dev.corpus.csv \
  --landmarks_dir dataset/landmarks_dev \
  --train_csv dataset/PHOENIX-2014-T.train.corpus.csv \
  --train_landmarks_dir dataset/landmarks_train \
  --stage1_dir outputs/phoenix_run1
```

### Stage 2 only with gold glosses (upper bound, metric: BLEU-4)

```bash
python -m transformer_only.evaluate --mode stage2 \
  --val_csv dataset/PHOENIX-2014-T.dev.corpus.csv \
  --stage1_dir outputs/phoenix_run1 \
  --stage2_dir outputs/phoenix_stage2
```

### Full pipeline (landmarks → glosses → text, metric: BLEU-4)

This is the main end-to-end result: landmarks → Stage 1 beam-search glosses → Stage 2.
Gold glosses are used only as WER references.

Current best (Stage 1 `phoenix_det` + mT5-small, test BLEU-4 20.02):

```bash
python -m transformer_only.evaluate --mode pipeline \
  --checkpoint outputs/phoenix_det/best.pt --stage1_dir outputs/phoenix_det \
  --stage2_t5 outputs/stage2_mt5-small/best \
  --val_csv dataset/PHOENIX-2014-T.test.corpus.csv --landmarks_dir dataset/landmarks_test \
  --train_csv dataset/PHOENIX-2014-T.train.corpus.csv --train_landmarks_dir dataset/landmarks_train
```

With the custom Stage 2 instead (omit `--stage2_t5`):

```bash
python -m transformer_only.evaluate --mode pipeline \
  --checkpoint outputs/phoenix_run1/best.pt \
  --stage2_checkpoint outputs/phoenix_stage2/best.pt \
  --val_csv dataset/PHOENIX-2014-T.dev.corpus.csv \
  --landmarks_dir dataset/landmarks_dev \
  --train_csv dataset/PHOENIX-2014-T.train.corpus.csv \
  --train_landmarks_dir dataset/landmarks_train \
  --stage1_dir outputs/phoenix_run1 \
  --stage2_dir outputs/phoenix_stage2
```

### Extra evaluation flags

| Flag | Effect |
|---|---|
| `--stage2_t5 <dir>` | pipeline: use a HF seq2seq model (mT5/ByT5) as Stage 2, beam 4 / lp 1.0 (hard-coded) |
| `--ctc_weight w` | Stage 1 beam: rescore final hypotheses (+ the greedy CTC path) with `(1-w)·logP_dec + w·logP_ctc`. Default 0 = decoder only |
| `--save_hyps file.json` | dump `{"hyps", "refs"}` in CSV order (stage1 mode: glosses) |

### Cross-validation helpers

```bash
python -m transformer_only.cv_folds split --out_dir outputs/cv            # fold{i}_train.csv / fold{i}_heldout.csv
python -m transformer_only.cv_folds replace CSV HYPS_JSON OUT_CSV         # orth := predicted glosses
```

## 4. Experiment scripts

`scripts/experiments/*.sh` reproduce the runs in [experiments.md](experiments.md). They run from the
repo root, write logs to `logs/` and skip runs whose outputs already exist. Stage 1 trainings:
at most 2 in parallel on a 12 GB GPU (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`).

## 5. Diagnostics

```bash
# CTC vs. decoder greedy decoding on a stage-1 checkpoint
python transformer_only/ctc_diagnostics_standalone.py \
  --checkpoint outputs/phoenix_run1/best.pt \
  --config outputs/phoenix_run1/config.json \
  --tokenizer_path outputs/phoenix_run1/tokenizer.json \
  --val_csv dataset/PHOENIX-2014-T.dev.corpus.csv \
  --landmarks_dir dataset/landmarks_dev
```

For cross-attention heatmaps see [attention_debugging.md](attention_debugging.md).
