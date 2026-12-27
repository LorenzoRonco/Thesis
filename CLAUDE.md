## Project

Master's thesis: sign language translation on PHOENIX-2014-T from MediaPipe landmarks, as a
Sign2Gloss2Text cascade. Stage 1 (`transformer_only/train.py`): landmarks → glosses
(Transformer encoder-decoder + CTC head). Stage 2: glosses → German, either the custom
`train_stage2.py` or a fine-tuned mT5 (`train_stage2_t5.py`, current best).

- Commands, flags and scripts: `docs/usage.md`. Results, failed attempts and lessons: `docs/experiments.md` — read it before proposing experiments.
- Current best: Stage 1 layout 127, `--hflip_prob 0 --aug_fix_mask --stats_valid_only --face_local` (`outputs/phoenix_l127_validstats_facelocal_s42`, `_s43`, `_s44`, data `dataset/landmarks_l127_*`) + mT5-small `outputs/stage2_mt5-small/best` → pipeline BLEU-4 dev 21.13 / test 21.52 (mean over 3×2 seeds; without `--face_local`: 20.35 / 20.80). With `evaluate.py --batch_size 1` (no padding, correct protocol, see experiments): dev 21.25 / test 21.70. Original baseline `outputs/phoenix_det`: test 20.02.
- `dataset/`, `outputs/`, `logs/` are gitignored: on a fresh machine data and checkpoints must be re-extracted/retrained (`scripts/extract_landmarks.py`, `scripts/experiments/`).

## Rules

- **Everything deterministic.** `set_global_seed` (in `train_stage2.py`) sets `CUBLAS_WORKSPACE_CONFIG` and `torch.use_deterministic_algorithms(True)`; CTC loss/scoring runs on CPU; shuffling via seeded `torch.Generator`. New code must keep runs bitwise reproducible.
- **Evaluate the full pipeline** (`evaluate.py --mode pipeline`: landmarks → predicted glosses → Stage 2). Gold-gloss numbers are only an upper bound. Gloss WER alone is not a reliable proxy for BLEU (see experiments).
- **Select on dev, evaluate test once.** Compare with ≥ 2 seeds: seed noise is ≈ 0.8 test BLEU.
- New flags default to the previous behaviour, so old checkpoints and numbers stay reproducible.

## Environment

- `.venv` (Python 3.10, torch, `transformers`; see `requirements.txt`); run modules as `.venv/bin/python -m transformer_only.<module>` from the repo root.
- Single RTX 3060 12 GB: at most 2 Stage 1 trainings in parallel (3 → OOM), with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. mT5-small training ≈ 10.5 GB. Stage 1 training ≈ 2–3 h; pipeline eval on test ≈ 5 min.
- Launch long trainings detached (`setsid nohup ... &`) so they survive the session.
- Tests are plain assert scripts: `.venv/bin/python tests/test_<name>.py`.
- The user writes in Italian; code comments are in Italian.

## Agent skills

### Issue tracker

Issues live in GitHub Issues of LorenzoRonco/Thesis (via `gh`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
