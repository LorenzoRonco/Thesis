# Cross-validation dello Stage 2 custom ARCHIVIATA; read_rows è ancora usato da train_stage2_t5.py.
"""Glosse predette "fuori campione" sul train per addestrare lo Stage 2 su errori reali dello Stage 1.

  split   : divide il CSV di train in K fold → fold{i}_train.csv / fold{i}_heldout.csv
  replace : sostituisce orth con le ipotesi di evaluate --save_hyps (stesso ordine del CSV)
"""
import argparse
import csv
import json
import random
from pathlib import Path


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="|"))


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), delimiter="|")
        w.writeheader()
        w.writerows(rows)


def split(train_csv, out_dir, k, seed):
    rows = read_rows(train_csv)
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(k):
        held = set(idx[i::k])
        write_rows(out_dir / f"fold{i}_train.csv", [r for j, r in enumerate(rows) if j not in held])
        write_rows(out_dir / f"fold{i}_heldout.csv", [r for j, r in enumerate(rows) if j in held])


def replace(csv_path, hyps_json, out_csv):
    rows = read_rows(csv_path)
    d = json.load(open(hyps_json, encoding="utf-8"))
    norm = lambda s: " ".join(s.lower().split())
    assert len(rows) == len(d["hyps"]), (len(rows), len(d["hyps"]))
    assert all(norm(r["orth"]) == norm(ref) for r, ref in zip(rows, d["refs"])), "ipotesi non allineate al CSV"
    for r, h in zip(rows, d["hyps"]):
        r["orth"] = h.upper()
    write_rows(out_csv, rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--train_csv", default="dataset/PHOENIX-2014-T.train.corpus.csv")
    s.add_argument("--out_dir", required=True)
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--seed", type=int, default=42)
    r = sub.add_parser("replace")
    r.add_argument("csv")
    r.add_argument("hyps_json")
    r.add_argument("out_csv")
    a = ap.parse_args()
    if a.cmd == "split":
        split(a.train_csv, a.out_dir, a.k, a.seed)
    else:
        replace(a.csv, a.hyps_json, a.out_csv)
