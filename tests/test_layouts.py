"""Self-check dei layout 94/127. Esegui: .venv/bin/python tests/test_layouts.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.data.phoenix_loader import FACE_127, HFLIP_PERM_127, POSE_127, hflip_landmarks, layout_slices
from transformer_only.raw_layouts import to_94, to_127

assert len(POSE_127) + 42 + len(FACE_127) == 127 and len(set(FACE_127)) == len(FACE_127)
assert sorted(HFLIP_PERM_127) == list(range(127)), "permutazione biiettiva"
assert all(HFLIP_PERM_127[HFLIP_PERM_127[i]] == i for i in range(127)), "il flip è un'involuzione"
lm = torch.rand(5, 127, 3)
assert torch.allclose(hflip_landmarks(hflip_landmarks(lm)), lm), "due flip = identità"
assert layout_slices(127) == (slice(0, 6), slice(6, 27), slice(27, 48), slice(48, 127))
assert layout_slices(94) == (slice(0, 17), slice(17, 38), slice(38, 59), slice(59, 94))

raw = np.random.rand(3, 553, 4).astype(np.float32)
raw[1, 75:] = 0                                            # viso non rilevato nel frame 1
assert to_127(raw).shape == (3, 127, 4) and np.array_equal(to_127(raw)[:, 6:48], raw[:, 33:75])
assert np.array_equal(to_127(raw)[:, 48], raw[:, 75 + 61]), "il viso parte dalle labbra (61)"
o = to_94(raw)
assert o.shape == (3, 94, 4) and np.array_equal(o[:, :17], raw[:, :17]) and np.array_equal(o[:, 17:59], raw[:, 33:75])
assert not o[1, 59:].any() and o[0, 59:].all(), "viso assente → 0, presente → medie"
print("layouts ok")
