# ARCHIVIATO, non più usato: test del rumore sulle glosse dello Stage 2 custom (scartato); tenuto solo per riprodurre i risultati in docs/experiments.md.
"""Self-check del rumore sulle glosse dello Stage 2. Esegui: .venv/bin/python tests/test_gloss_noise.py"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.train_stage2 import GlossTranslationDataset

ds = object.__new__(GlossTranslationDataset)
ds._noise_pool = [100, 101, 102]
ids = list(range(10, 20))
random.seed(0)

ds.gloss_noise = (0.0, 0.0, 0.0)
assert ds._corrupt(ids) == ids, "senza rumore le glosse restano uguali"

ds.gloss_noise = (1.0, 0.0, 0.0)
out = ds._corrupt(ids)
assert len(out) == len(ids) and set(out) <= {100, 101, 102}, "p_sub=1 sostituisce tutto"

ds.gloss_noise = (0.0, 1.0, 0.0)
assert ds._corrupt(ids) == ids, "se cancella tutto tiene l'originale (mai sequenza vuota)"

ds.gloss_noise = (0.0, 0.0, 1.0)
assert len(ds._corrupt(ids)) == 2 * len(ids), "p_ins=1 inserisce dopo ogni gloss"

ds.gloss_noise = (0.29, 0.07, 0.07)
n_in = n_out = kept = 0
for _ in range(2000):
    out = ds._corrupt(ids)
    n_in += len(ids); n_out += len(out); kept += sum(t in ids for t in out)
assert abs(kept / n_in - 0.64) < 0.02, kept / n_in        # 1 - p_sub - p_del
assert abs(n_out / n_in - 1.00) < 0.02, n_out / n_in      # 1 - p_del + p_ins
print("gloss noise ok")
