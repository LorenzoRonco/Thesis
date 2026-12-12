"""Self-check di augment_landmarks: le lunghezze restituite coprono i frame aumentati. Esegui: .venv/bin/python tests/test_augment.py"""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.train import augment_landmarks

torch.manual_seed(0); random.seed(0)
lens0 = torch.tensor([40, 25, 10])
mask = torch.arange(50)[None] >= lens0[:, None]
src = torch.randn(3, 50, 6).abs() + 1          # frame reali mai nulli
src[mask] = 0
for speed in [(0.8, 0.8), (1.2, 1.2), (1.0, 1.0)]:
    out, lens = augment_landmarks(src, mask, noise_std=0, speed_min=speed[0], speed_max=speed[1], frame_drop=0.3)
    for b in range(3):
        assert out[b, :lens[b]].abs().sum(-1).gt(0).all() and not out[b, lens[b]:].any(), (speed, b)
_, lens = augment_landmarks(src, mask, noise_std=0, speed_min=0.8, speed_max=0.8, frame_drop=0)
assert torch.equal(lens, torch.tensor([50, 31, 12])), "rallentando la sequenza si allunga oltre la vecchia maschera (clip a T)"
assert torch.equal((~mask).sum(1), lens0), "la maschera in ingresso non viene modificata"
print("augment ok")
