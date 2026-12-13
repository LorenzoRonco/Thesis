"""Self-check di _compute_landmark_stats(valid_only). Esegui: .venv/bin/python tests/test_stats.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.data.phoenix_loader import _compute_landmark_stats

d = Path(tempfile.mkdtemp())
a = np.zeros((4, 2, 4), np.float32)
a[:, 0, :3] = [[0.2, 0.4, 0.1], [0.4, 0.6, 0.3], [0.2, 0.4, 0.1], [0.4, 0.6, 0.3]]   # punto 0 sempre rilevato
a[:2, 1, :3] = [[0.5, 0.5, 0.5], [0.7, 0.7, 0.7]]                                      # punto 1 mancante in 2 frame su 4
np.save(d / "a.npy", a)
s = [{"npy_path": str(d / "a.npy")}]
m0, s0 = _compute_landmark_stats(s)
m1, s1 = _compute_landmark_stats(s, valid_only=True)
assert np.allclose(m0[:3], m1[:3]) and np.allclose(s0[:3], s1[:3]), "punto sempre presente: identico"
assert np.allclose(m1[3:], 0.6) and np.allclose(s1[3:], 0.1), "punto 1: solo i frame rilevati"
assert np.allclose(m0[3:], 0.3), "default storico: zeri inclusi"
print("stats ok")
