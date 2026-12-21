"""Self-check di is_number e della CE pesata (--number_weight). Esegui: .venv/bin/python tests/test_number_weight.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.gloss_categories import is_number  # noqa: E402
from transformer_only.train import _compute_loss  # noqa: E402

assert all(is_number(g) for g in ("ZWANZIG", "minus", "DREI", "ZWEITE", "NEUNZEHNTE", "PLUS", "NULL"))
assert not any(is_number(g) for g in ("MITTE", "KUESTE", "LEUTE", "LEIPZIG", "LETZTE", "MORGEN", "REGEN", "IX"))

torch.manual_seed(0)
B, L, V, pad = 2, 5, 7, 0
logits = torch.randn(B, L, V)
tgt = torch.tensor([[3, 4, 5, 6, 0], [4, 4, 0, 0, 0]])
batch = {"tgt_output": tgt, "tgt_out_key_padding_mask": tgt == pad}
model = SimpleNamespace(pad_id=pad)

base = _compute_loss(model, batch, (logits,)).ce_loss
same = _compute_loss(model, batch, (logits,), token_weight=torch.ones(V)).ce_loss
assert torch.allclose(base, same, atol=1e-6), "pesi tutti 1 = CE standard"

w = torch.ones(V)
w[4] = 3.0
ce = torch.nn.functional.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), ignore_index=pad, reduction="none")
expect = (ce * w[tgt.reshape(-1)]).sum() / 6
assert torch.allclose(_compute_loss(model, batch, (logits,), token_weight=w).ce_loss, expect, atol=1e-6)
assert _compute_loss(model, batch, (logits,), token_weight=w).ce_loss > base, "più peso a token con loss > 0"
print("number_weight ok")
