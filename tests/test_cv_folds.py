"""Self-check dei fold per la cross-validation. Esegui: .venv/bin/python tests/test_cv_folds.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.cv_folds import read_rows, replace, split, write_rows

d = Path(tempfile.mkdtemp())
rows = [{"name": f"s{i}", "orth": f"G{i} X", "translation": f"t{i}"} for i in range(23)]
write_rows(d / "train.csv", rows)
split(d / "train.csv", d, k=5, seed=0)

held = [r["name"] for i in range(5) for r in read_rows(d / f"fold{i}_heldout.csv")]
assert sorted(held) == sorted(r["name"] for r in rows), "gli held-out coprono il train una volta sola"
for i in range(5):
    tr = {r["name"] for r in read_rows(d / f"fold{i}_train.csv")}
    assert not tr & {r["name"] for r in read_rows(d / f"fold{i}_heldout.csv")}, "nessuna frase in train e held-out"

h = read_rows(d / "fold0_heldout.csv")
json.dump({"hyps": ["pred"] * len(h), "refs": [r["orth"].lower() for r in h]}, open(d / "h.json", "w"))
replace(d / "fold0_heldout.csv", d / "h.json", d / "out.csv")
out = read_rows(d / "out.csv")
assert [r["orth"] for r in out] == ["PRED"] * len(h) and [r["translation"] for r in out] == [r["translation"] for r in h]

json.dump({"hyps": ["pred"] * len(h), "refs": ["altro"] * len(h)}, open(d / "h.json", "w"))
try:
    replace(d / "fold0_heldout.csv", d / "h.json", d / "out.csv"); raise SystemExit("doveva fallire")
except AssertionError:
    pass
print("cv folds ok")
