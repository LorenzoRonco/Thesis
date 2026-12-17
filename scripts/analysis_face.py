"""Dove aiuta --face_local? Confronto per frase delle glosse (dev) fra validstats e validstats+face_local,
stessi seed di Stage 1 (42, 43, 44), raggruppando le frasi per quantità di movimento del viso.

Input: JSON di evaluate.py --mode pipeline --save_hyps in outputs/analysis/ (vedi RUNS).
Output: stampa + outputs/analysis/face_report.json.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.data.phoenix_loader import face_local, layout_slices, to_xyz  # noqa: E402

A = Path("outputs/analysis")
RUNS = {  # seed: (riferimento, face_local)
    42: ("dev_s42.json", "dev_l127_validstats_facelocal_s42.json"),
    43: ("dev_s43.json", "dev_l127_validstats_facelocal_s43.json"),
    44: ("dev_l127_noflip_validstats_s44.json", "dev_l127_validstats_facelocal_s44.json"),
}


def edits(h, r):
    d = list(range(len(r) + 1))
    for i, a in enumerate(h, 1):
        prev, d[0] = d[0], i
        for j, b in enumerate(r, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a != b))
    return d[-1]


def face_motion(path):
    """(espressione, testa): std temporale media delle coordinate locali del viso e del centro del viso (x/y)."""
    lm = np.clip(to_xyz(np.load(path)), 0, 1)
    loc, center = face_local(lm)
    has = np.abs(lm[:, layout_slices(lm.shape[1])[3]]).sum((1, 2)) > 0
    if has.sum() < 2:
        return np.nan, np.nan
    expr = loc[has][:, layout_slices(lm.shape[1])[3], :2].std(0).mean()
    return float(expr), float(center[has, :2].std(0).mean())


def main():
    rows = list(csv.DictReader(open("dataset/PHOENIX-2014-T.dev.corpus.csv"), delimiter="|"))
    refs = [r["orth"].upper().split() for r in rows]  # "neg-X" nel CSV, "NEG-X" nelle ipotesi
    expr, head = np.array([face_motion(f"dataset/landmarks_l127_dev/{r['name']}_landmarks.npy") for r in rows]).T
    n_ref = np.array([len(r) for r in refs])

    err = {}  # (seed, cfg) -> errori per frase
    for seed, files in RUNS.items():
        for cfg, f in zip(("base", "face"), files):
            d = json.load(open(A / f))
            assert [g.upper().split() for g in d["gloss_refs"]] == refs, f
            hyps = [g.upper().split() for g in d["gloss_hyps"]]
            err[seed, cfg] = np.array([edits(h, r) for h, r in zip(hyps, refs)])

    ok = ~np.isnan(expr)
    terz = np.full(len(rows), -1)
    report = {"n": int(ok.sum())}
    for name, feat in (("espressione", expr), ("testa", head)):
        q = np.nanquantile(feat, [1 / 3, 2 / 3])
        terz = np.digitize(feat, q)
        print(f"\nWER glosse dev per terzile di movimento del {name} (base → face_local, Δ<0 = face_local meglio)")
        print(f"  {'seed':>6} | " + " | ".join(f"{t:^24}" for t in ("basso", "medio", "alto")))
        report[name] = {}
        for seed in (*RUNS, "tutti"):
            seeds = RUNS if seed == "tutti" else [seed]
            cells = []
            for t in range(3):
                m = ok & (terz == t)
                b = sum(err[s, "base"][m].sum() for s in seeds) / (n_ref[m].sum() * len(seeds)) * 100
                f = sum(err[s, "face"][m].sum() for s in seeds) / (n_ref[m].sum() * len(seeds)) * 100
                cells.append((b, f))
            report[name][str(seed)] = [[round(b, 2), round(f, 2)] for b, f in cells]
            print(f"  {seed!s:>6} | " + " | ".join(f"{b:5.1f} → {f:5.1f} ({f - b:+5.1f})" for b, f in cells))
    print(f"\ncorrelazione espressione/testa (Spearman): "
          f"{np.corrcoef(np.argsort(np.argsort(expr[ok])), np.argsort(np.argsort(head[ok])))[0, 1]:.2f}")

    # Per glossa: richiamo (conteggio bag-of-glosses) sommato sui 3 seed, glosse con ≥ 15 occorrenze
    hits = {cfg: Counter() for cfg in ("base", "face")}
    tot = Counter(g for r in refs for g in r)
    for seed, files in RUNS.items():
        for cfg, f in zip(("base", "face"), files):
            for h, r in zip(json.load(open(A / f))["gloss_hyps"], refs):
                hits[cfg].update((Counter(h.upper().split()) & Counter(r)))
    gl = [(g, hits["base"][g] / (3 * n), hits["face"][g] / (3 * n), n) for g, n in tot.items() if n >= 15]
    gl.sort(key=lambda x: x[2] - x[1])
    print("\nRichiamo per glossa (3 seed), più guadagno e più perdita con face_local (≥15 occorrenze):")
    for x in gl[-12:][::-1] + [None] + gl[:8]:
        if x is None:
            print("  ...")
            continue
        g, b, f, n = x
        print(f"  {g:<16} n={n:<4} {b * 100:5.1f} → {f * 100:5.1f} ({(f - b) * 100:+5.1f})")
    # Negazione "NEG-X" (scuotimento della testa): richiamo del gruppo
    neg = [g for g in tot if g.startswith("NEG-")]
    nn = sum(tot[g] for g in neg)
    b, f = (sum(hits[c][g] for g in neg) / (3 * nn) * 100 for c in ("base", "face"))
    print(f"\nGlosse NEG-* ({len(neg)} tipi, {nn} occorrenze): richiamo {b:.1f} → {f:.1f} ({f - b:+.1f})")
    report["neg"] = {"tipi": len(neg), "n": nn, "base": round(b, 2), "face": round(f, 2)}
    report["glosse"] = [(g, n, round(b * 100, 1), round(f * 100, 1)) for g, b, f, n in gl]
    json.dump(report, open(A / "face_report.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
