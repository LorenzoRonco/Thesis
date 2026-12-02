"""Self-check del flip orizzontale. Esegui: .venv/bin/python tests/test_hflip.py"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.data.phoenix_loader import HFLIP_PERM, hflip_landmarks

lm = torch.rand(5, 94, 3)
lm[:, 38:59] = 0.0                     # mano destra non rilevata

out = hflip_landmarks(lm)

assert sorted(HFLIP_PERM) == list(range(94)), "la permutazione deve essere biiettiva"
assert torch.allclose(hflip_landmarks(out), lm), "due flip devono restituire l'originale"
assert torch.equal(out[:, 17:38], torch.zeros(5, 21, 3)), "mano assente resta a 0 (ora nello slot sinistro)"
assert torch.allclose(out[:, 38:59, 0], 1 - lm[:, 17:38, 0]), "mano sinistra → slot destro con x specchiata"
assert torch.equal(out[:, 38:59, 1:], lm[:, 17:38, 1:]), "y e z invariati"
assert torch.allclose(out[:, 0, 0], 1 - lm[:, 0, 0]), "il naso resta al suo posto"
assert torch.allclose(out[:, 12, 0], 1 - lm[:, 11, 0]), "spalla sinistra ↔ destra"
print("hflip ok")
