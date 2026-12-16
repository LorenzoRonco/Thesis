# ARCHIVIATO, non più usato: interpolazione delle mani mancanti (scartata); tenuto solo per riprodurre i risultati in docs/experiments.md.
"""Riempie i frame in cui MediaPipe perde una mano, interpolando linearmente tra i frame vicini.

Solo i buchi interni lunghi al più --max_gap frame: i buchi ai bordi e quelli lunghi
sono di solito la mano abbassata fuori inquadratura, un'informazione vera che resta a 0.
  python -m transformer_only.interp_hands dataset/landmarks_train dataset/landmarks_interp_train
"""
import argparse
from pathlib import Path

import numpy as np

HANDS = (slice(17, 38), slice(38, 59))


def interpolate_gaps(a: np.ndarray, max_gap: int) -> np.ndarray:
    """a: (T, 94, C) con mani non rilevate = tutti 0. Ritorna una copia con i buchi corti riempiti."""
    a = a.copy()
    for s in HANDS:
        h = a[:, s]                                   # vista: scrive direttamente in a
        seen = np.flatnonzero(np.abs(h).sum((1, 2)) > 0)
        for i, j in zip(seen[:-1], seen[1:]):         # i, j: frame rilevati consecutivi
            if 1 < j - i <= max_gap + 1:
                w = (np.arange(i + 1, j) - i) / (j - i)
                h[i + 1:j] = (1 - w)[:, None, None] * h[i] + w[:, None, None] * h[j]
    return a


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir")
    ap.add_argument("dst_dir")
    ap.add_argument("--max_gap", type=int, default=10)
    args = ap.parse_args()
    dst = Path(args.dst_dir)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.src_dir).glob("*.npy"))
    for f in files:
        np.save(dst / f.name, interpolate_gaps(np.load(f), args.max_gap))
    print(f"{len(files)} file → {dst}")
