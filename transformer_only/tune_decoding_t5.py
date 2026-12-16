# ARCHIVIATO, non più usato: griglia di decoding mT5 (non trasferisce al test); tenuto solo per riprodurre i risultati in docs/experiments.md.
"""Taratura di beam size e length penalty di uno stage 2 T5, scelta SOLO sul dev (glosse predette).

Il test si valuta una volta sola, con la configurazione scelta. Esempio:
  python -m transformer_only.tune_decoding_t5 --model_dir outputs/stage2_mt5-small
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from transformer_only.train_stage2 import set_global_seed
from transformer_only.train_stage2_t5 import score

ap = argparse.ArgumentParser()
ap.add_argument("--model_dir", required=True)
ap.add_argument("--val_csv", default="outputs/phoenix_det/dev_pred_gloss.csv")
ap.add_argument("--eval_csv", nargs="+", default=["outputs/phoenix_det/test_pred_gloss.csv",
                                                  "dataset/PHOENIX-2014-T.test.corpus.csv"])
ap.add_argument("--beams", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8])
ap.add_argument("--length_penalties", type=float, nargs="+", default=[0.6, 0.8, 1.0, 1.2, 1.5, 2.0])
ap.add_argument("--eval_batch_size", type=int, default=32)
a = ap.parse_args()

set_global_seed(42)
tok = AutoTokenizer.from_pretrained(Path(a.model_dir) / "best")
model = AutoModelForSeq2SeqLM.from_pretrained(Path(a.model_dir) / "best").cuda()
cfg = lambda b, lp: SimpleNamespace(beam_size=b, length_penalty=lp, max_len=256, eval_batch_size=a.eval_batch_size)

grid = []
for b in a.beams:
    for lp in (a.length_penalties if b > 1 else [1.0]):   # con beam 1 la length penalty non ha effetto
        s, _ = score(model, tok, a.val_csv, cfg(b, lp))
        grid.append({"beam": b, "length_penalty": lp, **s})
        print(f"beam={b} lp={lp:.1f}  dev BLEU-4={s['bleu_4']:.2f} ROUGE-L={s['rouge_l_f']:.2f}", flush=True)

best = max(grid, key=lambda g: g["bleu_4"])
print(f"[TUNE] scelta sul dev: beam={best['beam']} lp={best['length_penalty']} BLEU-4={best['bleu_4']:.2f}")
results = {"grid": grid, "best": best}
for path in a.eval_csv:
    s, _ = score(model, tok, path, cfg(best["beam"], best["length_penalty"]))
    results[path] = s
    print(f"[TUNE] {path}: BLEU-4={s['bleu_4']:.2f} ROUGE-L={s['rouge_l_f']:.2f}")
json.dump(results, open(Path(a.model_dir) / "decoding.json", "w"), indent=2)
