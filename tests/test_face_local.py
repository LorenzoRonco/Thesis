"""Self-check di face_local e delle stats con face_local_coords. Esegui: .venv/bin/python tests/test_face_local.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.data.phoenix_loader import _compute_landmark_stats, face_local, layout_slices

rng = np.random.default_rng(0)
N = 127
fs = layout_slices(N)[3]
F = fs.stop - fs.start
shape = rng.uniform(-0.05, 0.05, (F, 3)).astype(np.float32)   # forma del viso attorno al centro

lm = np.zeros((3, N, 3), np.float32)
lm[:, :fs.start] = rng.uniform(0.1, 0.9, (3, fs.start, 3))
lm[0, fs] = 0.5 + shape                   # viso al centro
lm[1, fs] = 0.3 + 2.0 * shape             # stesso viso spostato e grande il doppio
lm[1, fs.start + 5] = 0.0                 # un punto del viso non rilevato
# frame 2: viso assente

out, center = face_local(lm)
assert np.array_equal(out[:, :fs.start], lm[:, :fs.start]), "corpo e mani invariati"
keep = [i for i in range(F) if i != 5]
a, b = out[0, fs][keep], out[1, fs][keep]
# il punto mancante sposta un po' centro e box: la forma resta quasi uguale, a scala costante
assert np.allclose(a - a.mean(0), (b - b.mean(0)) * (np.ptp(a[:, :2], 0).max() / np.ptp(b[:, :2], 0).max()), atol=1e-2)
assert out[1, fs.start + 5].tolist() == [0, 0, 0], "punto mancante resta 0"
assert np.allclose(center[0], (0.5 + shape).mean(0), atol=1e-6)
assert (out[2, fs] == 0).all() and (center[2] == 0).all(), "frame senza viso: tutto 0"
assert np.isfinite(out).all()

d = Path(tempfile.mkdtemp())
raw = np.concatenate([lm, np.ones((3, N, 1), np.float32)], -1)   # su disco: x, y, z, confidence
np.save(d / "a.npy", raw)
m, s = _compute_landmark_stats([{"npy_path": str(d / "a.npy")}], valid_only=True, face_local_coords=True)
assert m.shape == (N * 3 + 3,) and np.isfinite(m).all() and np.isfinite(s).all()
assert np.allclose(m[-3:], center[:2].mean(0), atol=1e-6), "stats del centro solo sui frame con il viso"
print("face_local ok")

# ── Mani (hand_local): centro = polso (0), scala = polso→nocca del medio (9) ──
from transformer_only.data.phoenix_loader import local_parts  # noqa: E402

_, ls, rs, _ = layout_slices(N)
hand = rng.uniform(-0.05, 0.05, (21, 3)).astype(np.float32)
hand[0] = 0.0                                   # polso nell'origine della forma
hand[9, :2] = [0.0, 0.04]                       # polso→nocca del medio lungo 0.04
fist = hand.copy()
fist[[8, 12, 16, 20]] *= 0.3                    # dita chiuse: box più piccolo, stessa scala polso→nocca
lm2 = lm.copy()
lm2[0, ls] = 0.4 + hand
lm2[1, ls] = 0.6 + 1.5 * hand                   # stessa mano spostata e più vicina alla camera
lm2[2, ls] = 0.4 + fist
lm2[:, rs] = 0.0                                # mano dx mai rilevata
out2, cen2, parts = local_parts(lm2, face=True, hands=True)
assert parts == [fs, ls, rs] and cen2.shape == (3, 9)
assert np.allclose(out2[:, fs], out[:, fs]) and np.allclose(cen2[:, :3], center), "viso come face_local"
assert np.allclose(out2[0, ls], out2[1, ls], atol=1e-5), "forma invariante a posizione e scala"
assert np.allclose(out2[0, ls][0], 0) and np.allclose(cen2[0, 3:6], 0.4), "polso = centro"
assert not np.allclose(out2[2, ls], out2[0, ls]), "pugno e mano aperta restano diversi"
assert (out2[:, rs] == 0).all() and (cen2[:, 6:] == 0).all(), "mano assente: tutto 0"
assert np.array_equal(out2[:, :ls.start], lm2[:, :ls.start]), "corpo invariato"
np.save(d / "b.npy", np.concatenate([lm2, np.ones((3, N, 1), np.float32)], -1))
m2, _ = _compute_landmark_stats([{"npy_path": str(d / "b.npy")}], valid_only=True,
                                face_local_coords=True, hand_local_coords=True)
assert m2.shape == (N * 3 + 9,) and np.isfinite(m2).all()
assert np.allclose(m2[-6:-3], cen2[:, 3:6].mean(0), atol=1e-6) and np.allclose(m2[-3:], 0), "stats dei polsi"
print("hand_local ok")
