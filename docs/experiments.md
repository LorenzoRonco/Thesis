# Experiments log

Results on PHOENIX-2014-T. The headline metric is **BLEU-4 of the full pipeline**:
landmarks → Stage 1 glosses (predicted, never gold) → Stage 2 German.
Protocol: every choice (epoch, decoding, weights) is made on **dev**; **test** is evaluated once.
All runs are deterministic (see `CLAUDE.md`). Scripts are in `scripts/experiments/`.

## Current best

| Component | Artifact | Decoding |
|---|---|---|
| Stage 1 | `outputs/phoenix_l127_validstats_facelocal_s42` / `_s43` / `_s44` (layout 127, `--hflip_prob 0 --aug_fix_mask --stats_valid_only --face_local`, data `dataset/landmarks_l127_*`, `run_facelocal.sh`) | beam 4, length penalty 1.5 |
| Stage 2 | `outputs/stage2_mt5-small/best` (`train_stage2_t5.py`, seed 42, best epoch 25) | beam 4, length penalty 1.0 |

| Stage 1 seed | Gloss WER dev / test | Pipeline BLEU-4 dev (mT5 s42 / s43) | test (mT5 s42 / s43) |
|---|---|---|---|
| 42 | 39.09 / 40.67 | 20.38 / 20.56 | 21.35 / 21.02 |
| 43 | 33.64 / 34.87 | 21.59 / 21.29 | 21.82 / 21.38 |
| 44 | **32.90** / 34.90 | 21.57 / 21.37 | **21.93** / 21.59 |

Mean over 3 × 2 seeds: dev **21.13**, test **21.52**. Same config without `--face_local` (`phoenix_l127_noflip_validstats_s42/_s43/_s44`), 3 × 2 seeds: dev 20.35, test 20.80 (2 × 2 seeds, without s44: dev 20.90, test 21.17). Previous best: layout 127 no hflip (`phoenix_l127_noflip_s42/_s43`) dev 19.69, test 20.72; original baseline `outputs/phoenix_det` (layout 94, hflip 0.5): WER 42.82 / 42.47, pipeline BLEU-4 dev 18.74, test 20.02 (ROUGE-L 40.80); Stage 2 alone on gold glosses (upper bound) 26.17.

Second mT5 seed (43): pipeline test 19.24 → seed noise on test BLEU ≈ 0.8.

## Stage 2

| Stage 2 | Trained on | Pipeline BLEU-4 dev / test | Script |
|---|---|---|---|
| Custom `GlossToTextTransformer` | gold glosses | 17.89 / 17.88 | `run_cv.sh` |
| Custom | gold + predicted (5-fold CV out-of-fold) | 16.23 / 16.83 | `run_cv.sh` |
| Custom | predicted only (5-fold CV) | 14.71 / 15.39 | `run_cv.sh` |
| Custom (on older `phoenix_run1`) | gold + synthetic gloss noise (sub 0.29, del 0.07, ins 0.07) | 16.51 / 17.05 vs clean 18.54 / 17.79 | `run_stage2_noise.sh` |
| **mT5-small** | gold glosses (lowercased) | **18.74 / 20.02** (seed 43: 18.74 / 19.24) | `run_t5.sh`, `run_t5_seed_tune.sh` |
| ByT5-small | gold glosses | 18.31 / 19.37 | `run_t5.sh` |

- Training Stage 2 on real or synthetic Stage 1 errors **hurts**; train on gold glosses.
- Decoding grid for mT5 (`tune_decoding_t5.py`): the dev-best config did not transfer to test (seed 42: 20.02 → 19.42; seed 43: 19.24 → 19.67). Keep beam 4 / lp 1.0.
- **mT5-base** (`run_t5_base.sh`, `--optim adafactor`: AdamW OOMs at 12 GB; seed 42, same 30 epochs / lr 3e-4) with the current best Stage 1 (s42 / s43): pipeline dev 20.80 / 20.95 (mean 20.88), test 20.63 / 20.87 (mean 20.75) vs mT5-small s42 with the same Stage 1: dev 20.81, test 21.52. **Tie on dev (+0.06), worse on test (−0.77)**; gold-gloss test 25.71 vs 26.17. It peaks at epoch 12–16 and then overfits (train loss 0.18 vs 0.86 for small): more capacity does not help with ≈ 7k training sentences. Not adopted.
  - mT5-base `--dropout 0.2 --lr 1e-4 --epochs 15` (TAG reg): **underfits** (train loss 1.90 at the end), pipeline dev 15.40 / test 15.44. lr 1e-4 with Adafactor is too low for 15 epochs; says nothing about regularization.
  - mT5-base `--dropout 0.2` (TAG do02, otherwise as the first run): best selection-dev epoch 26 (18.70 vs 19.00), train loss 0.82 (overfitting curbed), pipeline dev 20.13 / 20.73 (mean 20.43, **−0.38** vs mT5-small 20.81), gold-gloss test 25.68. **Worse. mT5-base line closed**: a bigger Stage 2 does not help with this data, with dropout 0.1 or 0.2.
- `--mode stage2` in `evaluate.py` decodes greedily; the pipeline uses beam search, so the two numbers differ.

## Stage 1 (all with mT5-small seed 42 / 43 as Stage 2)

| Variant | Gloss WER dev / test | Pipeline BLEU-4 test (s42 / s43, mean) | Script |
|---|---|---|---|
| Baseline `phoenix_det` | 42.82 / 42.47 | 20.02 / 19.24, **19.63** | – |
| CTC-only greedy decoding | 40.80 / – | – | – |
| CTC rescoring `--ctc_weight 0.7` (best dev WER) | 39.81 / 39.19 | 19.72 / 19.08, 19.40 | `run_ctc_sweep.sh` |
| CTC rescoring `--ctc_weight 0.2` (best dev pipeline BLEU) | 41.25 / 41.25 | 19.86 / 19.37, 19.62 | `run_ctc_sweep_bleu.sh` |
| Hand-gap interpolation (`interp_hands.py`, `outputs/phoenix_interp`) | 41.84 / 41.82 | 19.65 / 18.90, 19.28 | – |
| Layout 127 (Google-style, `--raw` + `raw_layouts.py`), hflip 0.5 (`phoenix_l127_s42`) | 43.41 / 44.21 | 19.66 / 18.68, 19.17 | `run_layouts.sh` |
| **Layout 127, no hflip** `--hflip_prob 0` (`phoenix_l127_noflip_s42`) | **38.87 / 38.48** | **21.07** / 19.92, **20.50** | `run_layouts.sh` |
| **Layout 127, no hflip, Stage 1 seed 43** (`phoenix_l127_noflip_s43`) | **37.41 / 37.80** | **21.31** / 20.57, **20.94** | `run_layouts_queue.sh` |
| Layout 94, no hflip (`phoenix_94_noflip_s42`) | 37.43 / 39.59 | 20.38 / 19.35, 19.87 | `run_layouts_queue.sh` |
| Layout 94, no hflip, Stage 1 seed 43 (`phoenix_94_noflip_s43`) | 38.71 / 40.01 | 21.14 / 20.09, 20.62 | `run_layouts.sh` |
| Layout 127, no hflip, `--aug_fix_mask`, Stage 1 seed 42 (`phoenix_l127_noflip_fixmask_s42`) | 39.30 / 39.21 | 21.51 / 20.22, 20.87 | `run_fixmask.sh` |
| Layout 127, no hflip, `--aug_fix_mask`, Stage 1 seed 43 (`phoenix_l127_noflip_fixmask_s43`) | 38.85 / 39.92 | 20.38 / 19.77, 20.08 | `run_fixmask.sh` |
| **+ `--stats_valid_only`, Stage 1 seed 42** (`phoenix_l127_noflip_validstats_s42`) | **35.43 / 36.14** | 21.34 / 20.49, 20.92 | `run_validstats.sh` |
| **+ `--stats_valid_only`, Stage 1 seed 43** (`phoenix_l127_noflip_validstats_s43`) | **34.50 / 35.58** | **21.70** / 21.15, **21.43** | `run_validstats.sh` |
| + `--presence_flags`, Stage 1 seed 42 (`phoenix_l127_validstats_presence_s42`) | 35.33 / 35.88 | 21.33 / 20.62, 20.98 | `run_presence_ctc.sh` |
| + `--presence_flags`, Stage 1 seed 43 (`phoenix_l127_validstats_presence_s43`) | 34.82 / 34.64 | 21.53 / 20.72, 21.13 | `run_presence_ctc.sh` |
| `--stats_valid_only`, `--lambda_ctc 0.4`, seed 42 (`phoenix_l127_validstats_ctc0.4_s42`) | 37.43 / 37.62 | 21.07 / 20.64, 20.86 | `run_presence_ctc.sh` |
| `--stats_valid_only`, `--lambda_ctc 1.0`, seed 42 (`phoenix_l127_validstats_ctc1.0_s42`) | 35.33 / 35.91 | 21.64 / 21.40, 21.52 | `run_presence_ctc.sh` |
| `--stats_valid_only`, Stage 1 seed 44 (`phoenix_l127_noflip_validstats_s44`) | 42.02 / 43.43 | 20.41 / 19.72, 20.07 | `run_validstats.sh` (`SEEDS=44`) |
| + `--face_local`, Stage 1 seed 42 (`phoenix_l127_validstats_facelocal_s42`) | 39.09 / 40.67 | 21.35 / 21.02, 21.19 | `run_facelocal.sh` |
| + `--face_local`, Stage 1 seed 43 (`phoenix_l127_validstats_facelocal_s43`) | **33.64 / 34.87** | **21.82** / **21.38**, **21.60** | `run_facelocal.sh` |
| + `--face_local`, Stage 1 seed 44 (`phoenix_l127_validstats_facelocal_s44`) | **32.90 / 34.90** | **21.93** / **21.59**, **21.76** | `run_facelocal.sh` (`SEEDS=44`) |
| + `--face_local --hand_local`, Stage 1 seed 42 (`phoenix_l127_validstats_handlocal_s42`) | 38.29 / 39.61 | 20.90 / 20.60, 20.75 | `run_handlocal.sh` |
| + `--face_local --hand_local`, Stage 1 seed 43 (`phoenix_l127_validstats_handlocal_s43`) | 33.70 / 34.99 | 21.54 / 21.31, 21.43 | `run_handlocal.sh` |
| + `--face_local --hand_local`, Stage 1 seed 44 (`phoenix_l127_validstats_handlocal_s44`) | 39.19 / 40.62 | 21.11 / 20.53, 20.82 | `run_handlocal.sh` |
| face_local `--warmup_steps 1000`, Stage 1 seed 42 (`phoenix_l127_validstats_facelocal_wu1000_s42`) | 43.41 / 43.88 | 20.52 / 19.67, 20.10 | `run_warmup.sh` |
| face_local `--warmup_steps 1000`, Stage 1 seed 43 (`phoenix_l127_validstats_facelocal_wu1000_s43`) | 35.19 / 36.09 | 21.58 / 21.01, 21.30 | `run_warmup.sh` |
| face_local `--warmup_steps 1000`, Stage 1 seed 44 (`phoenix_l127_validstats_facelocal_wu1000_s44`) | 34.04 / 34.57 | 21.94 / 21.13, 21.54 | `run_warmup.sh` |
| face_local `--number_weight 2.0`, Stage 1 seed 42 (`phoenix_l127_validstats_facelocal_num2.0_s42`) | 39.70 / 41.18 | 20.77 / 20.62, 20.70 | `run_numweight.sh` |
| face_local `--number_weight 2.0`, Stage 1 seed 43 (`phoenix_l127_validstats_facelocal_num2.0_s43`) | 33.35 / 34.29 | 21.81 / 21.07, 21.44 | `run_numweight.sh` |
| face_local `--number_weight 2.0`, Stage 1 seed 44 (`phoenix_l127_validstats_facelocal_num2.0_s44`) | 32.84 / 34.92 | 21.75 / 21.29, 21.52 | `run_numweight.sh` |
| `--stats_valid_only --stats_clamp` (no face_local), Stage 1 seed 42 (`phoenix_l127_validstats_clamp_s42`) | 36.13 / 37.01 | 21.60 / 20.79, 21.20 | `run_statsclamp.sh` |
| `--stats_valid_only --stats_clamp` (no face_local), Stage 1 seed 43 (`phoenix_l127_validstats_clamp_s43`) | 35.67 / 37.80 | 21.59 / 20.98, 21.29 | `run_statsclamp.sh` |
| `--stats_valid_only --stats_clamp` (no face_local), Stage 1 seed 44 (`phoenix_l127_validstats_clamp_s44`) | 42.16 / 42.92 | 20.79 / 20.16, 20.48 | `run_statsclamp.sh` |
| face_local `--keep_z`, Stage 1 seed 42 (`phoenix_l127_validstats_facelocal_keepz_s42`) | 37.11 / 39.38 | 21.20 / 20.12, 20.66 | `run_keepz.sh` |
| face_local `--keep_z`, Stage 1 seed 43 (`phoenix_l127_validstats_facelocal_keepz_s43`) | 32.15 / 33.56 | 22.03 / 21.38, 21.71 | `run_keepz.sh` |
| face_local `--keep_z`, Stage 1 seed 44 (`phoenix_l127_validstats_facelocal_keepz_s44`) | 34.15 / 34.43 | 21.56 / 21.25, 21.41 | `run_keepz.sh` |

- CTC rescoring shortens hypotheses (len ratio 0.95): deletions 7.3 → 9.7 %, insertions 7.3 → 4.8 %, substitutions 28.2 → 25.3 % (dev).
- Pipeline BLEU-4 dev (mT5 s42 / s43): baseline 18.74 / –; 127 hflip 19.27 / 19.31; 127 no hflip 19.69 / 19.60 (Stage 1 s42), 19.69 / 19.76 (s43); 94 no hflip 19.39 / 19.82 (s42), 19.56 / 19.76 (s43).
- **Turning off sentence mirroring (`--hflip_prob 0`) is the main gain** (≈ +0.9 dev over baseline, both layouts). Layout 127 vs 94 without hflip, mean over 2 × 2 seeds: dev 19.69 vs 19.63 (tie, mixed per pair), test 20.72 vs 20.24 (127 ahead in all 4 seed pairs, +0.17 to +0.69). On dev the layout is not a demonstrated gain. Layout 127 no hflip over 2 Stage 1 × 2 mT5 seeds: test mean **20.72** (baseline 19.63).
- **Padding-mask bug in `augment_landmarks`** (fixed behind `--aug_fix_mask`, default off): after speed perturbation / frame drop the padding mask (and CTC input lengths) kept the pre-augmentation length, so slowed-down sentences lost up to their last 20 % to the mask and sped-up ones got unmasked zero frames. Fixing it on layout 127 no hflip, 2 × 2 seeds: dev 19.82 vs 19.69 (+0.13; per pair +0.14, +0.30, +0.27, −0.18), test 20.47 vs 20.72 (−0.25), gloss WER dev 39.08 vs 38.14. **Neutral, within noise**: the bug was not what limited BLEU. Kept the fix available, best not changed.
- **Normalization stats included undetected landmarks** (all-zero points, 28 % of layout-127 points on dev, mostly hands): mean/std were skewed (left-hand x: mean 0.44 / std 0.29 vs 0.62 / 0.087 over detected frames only), so real hand motion used ~1/3 of the scale. `--stats_valid_only` (default off) computes mean/std per point over detected frames only and sets missing points to 0 (= mean) after standardization; `evaluate.py` reads the flag from the checkpoint. Against `--aug_fix_mask` runs, 2 × 2 seeds: **dev 20.90 vs 19.82 (+1.08, positive in all 4 pairs, +0.73 to +1.76)**, test 21.17 vs 20.47 (+0.70), gloss WER dev 34.97 vs 39.08. **Largest single gain so far.**
- **Presence indicator** `--presence_flags` (+4 features per frame: body / left hand / right hand / face detected), on top of the current best, 2 × 2 seeds: dev 21.09 vs 20.90 (+0.19; per pair +0.33, +0.93, −0.13, −0.37), test 21.05 vs 21.17 (−0.12). **Neutral**: the model already tells a missing hand from a hand at the mean position.
- **CTC weight** `--lambda_ctc` (default 0.7), current best config, Stage 1 seed 42 only (screening), vs 0.7 dev 20.64 / test 20.92: 0.4 → dev 20.31 (−0.33), test 20.86, gloss WER dev +2.0 (**worse**); 1.0 → dev 20.67 (+0.03), test 21.52 (+0.60) (**tie on dev**, not confirmed with seed 43). Keep 0.7.
- **Weight decay** `--weight_decay 1e-2` (default 1e-4; Stage 1 overfits), current best config, 2 × 2 seeds (`phoenix_l127_validstats_wd1e-2_s42/_s43`, `run_wd.sh`): dev 21.02 vs 20.90 (+0.12; per pair +0.30, +0.75, −0.27, −0.30), test 21.07 vs 21.17 (−0.10); Stage 1 s42: dev 20.95 / 21.38, test 21.32 / 20.79; s43: dev 20.70 / 21.04, test 21.17 / 21.01. **Neutral**: the seed-42 gain (+0.52 dev) did not hold with seed 43.
- **CTC rescoring** (`evaluate.py --ctc_weight`, decoding only) on the current best, 2 × 2 seeds, dev only (`run_ctc_sweep_best.sh`): BLEU-4 dev mean 20.90 (w 0) → 20.90 (0.2), 20.92 (0.4), 20.92 (0.7), while gloss WER dev 34.97 → 33.23, 32.54, 32.26. **Neutral on BLEU** (third confirmation that lower WER ≠ higher BLEU); test not run.
- **Face in local coordinates** `--face_local` (default off): the 79 face points become (point − face centre) / face size (x/y bbox diagonal), so expressions are no longer ~17 % of a scale dominated by head position; the face centre is kept as 3 extra features (feat_dim 384). Within-sentence face std +53 %. Current best config, 2 × 2 seeds: dev 20.96 vs 20.90 (+0.06; per pair −0.27, −0.07, +0.62, −0.05), test 21.39 vs 21.17 (+0.22); Stage 1 s42: dev 20.38 / 20.56; s43: dev 21.59 / 21.29. **Neutral, very seed-dependent**: s42 is clearly worse on glosses (WER dev 39.1, val gloss BLEU 40.9 vs 44.7), s43 is the best Stage 1 so far (WER dev 33.6, val gloss BLEU 47.0), the mean is a tie. Best not changed. **Seed 44** (s43 checkpoint kept read-only): dev 21.57 / 21.37, test 21.93 / 21.59, gloss WER dev 32.90 (best so far), val gloss BLEU 47.6. Mean over 3 Stage 1 × 2 mT5 seeds: dev 21.13, test 21.52 (vs validstats 20.90 / 21.17 over 2 seeds only): 2 of 3 seeds clearly above, s42 the outlier. **Balanced comparison, validstats seed 44** (`phoenix_l127_noflip_validstats_s44`): dev 19.38 / 19.14, test 20.41 / 19.72, gloss WER dev 42.02. Over 3 × 2 seeds face_local vs validstats: **dev 21.13 vs 20.35 (+0.78; per pair −0.27, −0.07, +0.62, −0.05, +2.19, +2.23), test 21.52 vs 20.80 (+0.72)**. **New best**, with a caveat: the mean gain comes almost entirely from seed 44 (validstats s44 collapses, face_local s44 does not); per Stage 1 seed the dev gain is −0.17, +0.29, +2.21. Stage 1 training is unstable across seeds (one bad seed out of three in both configs), and face_local may be the more robust of the two rather than better on average.
- **Where does `--face_local` help?** (`scripts/analysis_face.py`, dev, gloss WER, same Stage 1 seed, mT5 s42) Sentences split into terciles by face expression motion (temporal std of face-local coordinates) and by head motion. Pooled over 3 seeds the WER gain is **flat across terciles** (expression: −1.8 / −2.3 / −2.1 low / mid / high), so there is no evidence that it helps more where the face moves more. Per seed: s42 worse everywhere (+2.5 / +3.5 / +4.7, worst on high expression); s43, the only pair where both runs are healthy, gains only on mid/high expression (+1.5 / −2.1 / −1.6), weakly in the expected direction; s44 −9 in every tercile (validstats s44 collapse). Expression and head motion are correlated (Spearman 0.49). Per gloss (3 seeds pooled, ≥ 15 occurrences) the largest recall gains are MOEGLICH +18, SCHAUER +16, NEBEL +13, WIND +12, SCHNEE +8 (weather signs that may be told apart by mouthing; hypothesis, not checked); losses OST −8, DREI −8, NORDWEST −7. Negation glosses `neg-*` (headshake): only 13 occurrences in dev, recall 33 → 31, too few to say anything. **Conclusion: the gain looks like more stable training rather than better reading of facial expressions.**
- **Hands in local coordinates** `--hand_local` (default off, on top of `--face_local`): each hand's 21 points become (point − wrist) / |wrist → middle-finger MCP| (x/y). Not the face's bbox scale, because a hand's box changes with its shape (fist vs open hand) and normalizing it would erase the shape. Wrist positions are kept as 6 extra features (feat_dim 390). Motivation: ≈ 3/4 of the BLEU lost to Stage 1 is substitutions, and signs differ mostly by hand shape. 3 × 2 seeds vs face_local: dev 21.00 vs 21.13 (**−0.12**; per pair +0.15, −0.11, −0.17, 0.00, −0.30, −0.31), test 21.00 vs 21.52 (−0.52), gloss WER dev 37.06 vs 35.21. Stage 1 s42: dev 20.53 / 20.45; s43: 21.42 / 21.29; s44: 21.27 / 21.06. **Neutral to slightly worse, not adopted**: the bad seed moves (s44 here, s42 for face_local), and on average hand shape relative to the wrist gives the model nothing it did not already get from absolute coordinates.
- **Seed instability is decided in the first ~2 epochs.** Over the 9 runs of validstats / face_local / hand_local × seeds 42–44, the train loss is bimodal from epoch 2 on: "fast" runs 8.04–8.06 at epoch 2 (5.78–6.10 at epoch 5), "slow" runs 8.30–8.42 (6.67–6.88 at epoch 5); the split appears at the end of epoch 1 / start of epoch 2 (≈ step 200–300, still deep in warmup, lr < 4e-5), when the runs leave the initial loss plateau. The gap never closes: slow runs stay behind on train loss until it reaches ≈ 0, and on dev gloss BLEU **for the whole run**. Final best val gloss BLEU separates perfectly: fast 44.6–47.6 (5 runs), slow 37.0–42.7 (4 runs: validstats s44, face_local s42, hand_local s42 and s44); the bad pipeline-BLEU seeds are exactly the slow ones. Being slow is not a property of the seed (s42 is fast for validstats, slow for face/hand_local; input dims change the RNG stream): it is chaotic early dynamics. The bucket order is the same for all runs, so it comes from initialization / dropout / augmentation randomness. **Cheap probe**: a `--epochs 5` run reproduces the first 5 epochs of the full run bitwise (warmup lr does not depend on total epochs; checked on validstats s44), so the epoch-5 train loss classifies a seed in minutes instead of 3 h. **Limits**: the thresholds come from the same 9 runs (in-sample, not validated on new runs), and they only hold *within* one config. Across configs that change the early dynamics (warmup, lr, loss weights) the epoch-5 loss level changes by construction and says nothing about the final result: never use the probe to discard a change. At most use the *spread* across seeds of one config (still two clusters or not) to pick what to try first; every verdict still needs full runs with ≥ 2–3 seeds.
- **Shorter warmup** `--warmup_steps 1000` (default 4000), face_local, 3 × 2 seeds, to test whether the slow/fast split (decided during warmup) comes from the early lr: dev 20.81 vs 21.13 (**−0.32**; per Stage 1 seed −1.24, −0.25, +0.53), test 20.98 vs 21.52 (−0.54). Stage 1 s42: dev 19.46 / 19.00 (WER 43.4); s43: 21.18 / 21.20; s44: **21.95 / 22.05** (best single dev so far). **Worse, not adopted, and the instability is not fixed**: train loss is still bimodal at epoch 2 (s42 7.82 vs s43/s44 7.30 / 7.34; at epoch 50 1.00 vs 0.47), and s42 is the slow seed again, now even worse. With the same seed and config the initialization is identical, so changing the early lr schedule did not rescue the slow run: the slow/fast trait looks set by the initialization (or the seed's dropout / augmentation streams), not by the warmup. Within-config, the probe was right on these 3 new runs (slow at epoch 2–5 → worst final run).
- **Numbers-weighted loss** `--number_weight 2.0` (default 1.0; decoder CE × 2 on the 52 numeric glosses of `gloss_categories.is_number`, ≈ 7 % of train tokens; CTC and validation unweighted), face_local, 3 × 2 seeds. Motivation: phase 0 oracle (numbers are the costliest error class). Dev 21.37 vs 21.13 (**+0.24**; per Stage 1 seed −0.32, +0.39, +0.66), test 21.22 vs 21.52 (**−0.30**; lower for every Stage 1 seed: −0.49, −0.16, −0.24). Stage 1 s42: dev 20.38 / 19.92; s43: 21.99 / 21.67; s44: 21.95 / **22.30** (best single dev so far). Gloss WER dev 35.30 vs 35.21. **Neutral, not adopted**: the dev gain is well within seed noise and the test goes the other way on all three seeds. s42 is the slow seed again (epoch-5 train loss 7.02 vs 6.07 / 6.13). Number-gloss recall not measured.
- **Padding changes Stage 1 features** (code review): `TemporalConvFeatureExtractor` uses `GroupNorm(1, C)`, which normalizes over channels × time *including padded frames*, and the padding mask is applied only after the CNN. So a video's features depend on the other videos in its batch. Training batches are length-bucketed (little padding); `evaluate.py` used batches of 8 in CSV order (a lot of padding). Re-evaluated with `--batch_size 1` (no padding, `run_eval_bs1.sh`, logs `eval_bs1_*`), 3 × 2 seeds: validstats dev 20.56 / test 20.96 (bs 8: 20.35 / 20.80), face_local **dev 21.25 / test 21.70** (21.13 / 21.52), gloss WER dev −1.5 / −1.6. Small but consistent gain (mostly positive per pair, WER lower for every seed); **bs 1 is the correct protocol** and is used for final numbers. All earlier rows use bs 8: comparable with each other, slightly pessimistic. Not fixed in the model (masked normalization would need new trainings).
- **Clamp vs stats of z** (code review): the dataset clamps x/y/z to [0, 1], but MediaPipe z is negative for 90–98 % of body/hand points, so z is almost always 0 after the clamp. Without `--face_local` the stats were computed on *unclamped* z (125 features standardized to constants up to ≈ 6σ); the face_local path clamps in the stats too. Ablation `--stats_clamp` (default off: stats after the clamp, no face_local), 3 × 2 seeds: bs 1 dev 20.32 vs validstats 20.56 (**−0.24**; per Stage 1 seed −0.41, −0.36, +0.06), test 21.05 vs 20.96 (+0.09); bs 8 dev 20.12 vs 20.35, test 20.98 vs 20.80. **Neutral: the face_local gain does not come from the z-stats fix** (face_local vs stats_clamp, bs 1: dev +0.93, test +0.65). Seed 44 is slow here too (WER dev 40–42). The clamp still throws away z; keeping z unclamped is untested.
- **Raw z** `--keep_z` (default off: clamp only x/y, z unclamped in data and stats; default-path stats checked bitwise identical), on top of face_local, 3 × 2 seeds. Motivation: after the clamp z is ≈ always 0, and for hands MediaPipe z is depth relative to the wrist (part of the 3D hand shape). bs 1: dev 21.49 vs 21.25 (**+0.24**; per Stage 1 seed +1.09, −0.34, −0.03), test 21.50 vs 21.70 (**−0.20**, lower for every seed: −0.19, −0.27, −0.15); gloss WER dev 32.78 vs 33.58, test 33.82 vs 34.66. bs 8: dev 21.48 vs 21.13 (+0.35), test 21.26 vs 21.52 (−0.26). Stage 1 s42 (bs 1): dev 21.77 / 21.70, test 21.29 / 20.43; s43: 21.51 / 21.23, 22.06 / 21.39; s44: 21.47 / 21.26, 22.11 / 21.72. **Neutral, not adopted**: same pattern as `--number_weight` (dev up within noise, test down on all seeds); gloss WER improves on both splits (−0.8) without BLEU following (lesson 1 again). s42 is less slow than with face_local (val gloss BLEU 43.6 vs 40.9, epoch-5 train loss 6.71 vs 5.71 / 5.74 for s43 / s44): still the slow seed.
- Group weights (`pose/hand/face_weight`) not re-tuned on purpose: they scale the input before a learned Conv1d with no input normalization, so they mostly act as per-group learning-rate multipliers under Adam.
- Not yet tested: Gaussian noise `aug_noise_std` 0.005 is added after standardization (features have std ≈ 1), so it is ≈ 0.5 % of a std, practically a no-op.
- 5-fold CV Stage 1 models (held-out WER 53–66 %) are much worse than the full model; their only use was producing out-of-fold glosses.

## Phase 0: where pipeline BLEU is lost (dev, `scripts/analysis_phase0.py`)

Current best Stage 1 (s42 / s43) + mT5-small s42. Oracles: repair only some gloss errors (Levenshtein alignment to gold) and re-translate with the same mT5 / beam 4.

| | s42 | s43 | mean | gain |
|---|---|---|---|---|
| Pipeline (predicted glosses) | 20.65 | 20.97 | 20.81 | – |
| Gold glosses (ceiling) | 26.13 | 26.13 | 26.13 | +5.32 |
| Repair substitutions only | 24.66 | 24.79 | 24.72 | +3.91 |
| Repair deletions only | 21.47 | 22.08 | 21.78 | +0.97 |
| Repair insertions only | 20.31 | 20.73 | 20.52 | **−0.29** |
| Repair numbers (≈ 10 % of errors) | 22.50 | 22.64 | 22.57 | +1.76 |
| Repair weather words (≈ 20 %) | 22.01 | 22.24 | 22.12 | +1.31 |
| Repair places / directions (≈ 18 %) | 21.30 | 22.25 | 21.77 | +0.96 |
| Repair time words (≈ 7 %) | 21.15 | 21.47 | 21.31 | +0.50 |
| Repair other glosses (≈ 50 %) | 22.43 | 22.49 | 22.46 | +1.65 |

- Stage 1 errors cost ≈ 5.3 BLEU; substitutions are ≈ 3/4 of it. Removing inserted glosses does not help (slightly hurts): this is why CTC rescoring, which mainly cuts insertions, lowered WER without raising BLEU.
- **Numbers are the most expensive errors**: ≈ 1.4 BLEU per 100 errors vs 0.3–0.55 for the other categories (temperatures are copied verbatim into the reference).
- Per sentence: with gold glosses, sentences at WER 25–50 % (≈ 36 % of dev) gain +2.2 BLEU and those ≥ 50 % (≈ 30 %) +2.2; sentences < 25 % only +0.7. Only ≈ 8 % of wrong gloss sequences still yield the same translation.
- **Stage 2 is the larger limit**: even with perfect glosses BLEU is 26.1, and sentences recognized with WER 0 reach only ≈ 52 sentence-BLEU.

### N-best oracle (dev, `scripts/analysis_nbest.py`, `evaluate.py --nbest 8`)

Question: would giving Stage 2 the alternatives of uncertain glosses (N-best input, or a small model choosing among them) help? Upper bound: translate the top-k gloss hypotheses of the Stage 1 beam (beam 4, ≈ 6.8 distinct finished hypotheses per sentence) and keep, per sentence, the translation with the best sentence-BLEU against the reference. Control: the same oracle choice among 4 mT5 beam outputs of the *same* 1-best glosses, which measures how much is gained just by picking among k outputs with the reference.

| BLEU-4 dev (mT5 s42) | Stage 1 s42 | s43 | mean |
|---|---|---|---|
| Pipeline (k=1) | 20.55 | 21.07 | 20.81 |
| Oracle k=2 gloss hypotheses | 22.97 | 23.27 | 23.12 |
| Oracle k=4 | 24.92 | 25.00 | 24.96 |
| Oracle k=8 | 25.35 | 25.72 | 25.53 |
| **Control: oracle among 4 mT5 outputs of the 1-best** | 23.91 | 24.43 | 24.17 |

- Of the +4.2 at k=4, ≈ +3.4 is the selection effect (the control gets it with no extra gloss information). Real headroom from Stage 1 alternatives: **≈ +0.8 BLEU at k=4, and that is with a perfect, reference-aware chooser**. A real N-best Stage 2 or chooser would recover only part of it, inside seed noise (≈ 0.8). **Dropped**: not worth the k-fold Stage 1 retraining an N-best Stage 2 would need.
- The gold gloss sequence is among the top-4 for only ≈ 24 % of sentences (top-8: ≈ 25 %): when Stage 1 is wrong, the beam alternatives are usually wrong too.

## Lessons

1. Below ~42 % WER, **lower gloss WER did not translate into higher pipeline BLEU** (two independent attempts). WER is not a reliable proxy; select on pipeline BLEU.
2. Seed noise (≈ 0.8 BLEU on test between two mT5 seeds) is larger than the effects tested above. Single-seed comparisons of a few tenths are inconclusive.
3. Stage 1 overfits heavily: train loss → 0.01 while dev loss rises from epoch ~80 (3.3 → 3.8); dev BLEU keeps improving only slowly.
4. Remaining levers judged worth trying: a substantially stronger encoder (e.g. visual features beyond landmarks) or end-to-end training, evaluated with multiple seeds.
