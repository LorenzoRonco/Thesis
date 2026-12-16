# ARCHIVIATO, non più usato: test di interp_hands.py (scartato); tenuto solo per riprodurre i risultati in docs/experiments.md.
"""Self-check dell'interpolazione delle mani. Esegui: .venv/bin/python tests/test_interp_hands.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.interp_hands import interpolate_gaps

a = np.zeros((10, 94, 4), dtype=np.float32)
a[:, :17] = 0.5                                  # posa sempre presente
for t in (1, 4, 9):
    a[t, 17:38] = t                              # mano sx rilevata ai frame 1, 4, 9

out = interpolate_gaps(a, max_gap=3)
assert np.allclose(out[[2, 3], 17:38, 0].mean(1), [2, 3]), "buco corto interpolato linearmente"
assert np.abs(out[5:9, 17:38]).sum() == 0, "buco più lungo di max_gap resta a 0"
assert np.abs(out[0, 17:38]).sum() == 0, "il bordo iniziale resta a 0"
assert np.abs(out[:, 38:59]).sum() == 0, "mano mai rilevata resta a 0"
assert np.array_equal(out[:, :17], a[:, :17]) and np.array_equal(a[2, 17:38], np.zeros((21, 4))), \
    "posa intatta e input non modificato"
print("interp hands ok")
