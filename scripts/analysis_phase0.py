"""Fase 0: dove si perde la BLEU della pipeline (dev). Oracoli: si correggono solo alcuni errori di glossa
(per categoria o tipo di errore) e si ritraduce con lo stesso mT5 e lo stesso decoding della pipeline.
Input: JSON di evaluate.py --mode pipeline --save_hyps (hyps, refs, gloss_hyps, gloss_refs).
  .venv/bin/python scripts/analysis_phase0.py outputs/analysis/dev_s42.json outputs/analysis/dev_s43.json
"""
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformer_only.bleu import compute_bleu  # noqa: E402
from transformer_only.evaluate import compute_bleu_scores, compute_wer  # noqa: E402
from transformer_only.train_stage2_t5 import translate  # noqa: E402

NUM = re.compile(r"^(NULL|EINS|ZWEI|DREI|VIER|FUENF|SECHS|SIEBEN|ACHT|NEUN|ZEHN|ELF|ZWOELF|.*ZEHN|.*ZIG|DREISSIG|"
                 r".*HUNDERT|ERSTE|ZWEITE|DRITTE|.*TE|MINUS|PLUS)$")
TIME = set("""MORGEN HEUTE NACHT ABEND MITTAG NACHMITTAG VORMITTAG TAG TAGSUEBER GANZTAGS AM-TAG HEUTE-NACHT MORGENS
JETZT SPAETER FRUEH WOCHE WOCHENENDE MONTAG DIENSTAG MITTWOCH DONNERSTAG FREITAG SAMSTAG SONNTAG JANUAR FEBRUAR
MAERZ APRIL MAI JUNI JULI AUGUST SEPTEMBER OKTOBER NOVEMBER DEZEMBER SOMMER WINTER HERBST FRUEHLING STUNDE
IM-VERLAUF ANFANG NAECHSTE""".split())
PLACE = set("""NORD SUED OST WEST NORDWEST NORDOST SUEDWEST SUEDOST MITTE REGION ALPEN KUESTE BERG FLUSS MEER SEE LAND
DEUTSCH DEUTSCHLAND BAYERN EUROPA SKANDINAVIEN ALLGAEU SACHSEN FRANKREICH SCHOTTLAND RUEGEN ENGLAND THUERINGEN POLEN
BERLIN BADEN DAENEMARK KOELN RUSSLAND ITALIEN SCHLESWIG HOLSTEIN EIFEL TAL WALD ORT ZONE GRENZE OBEN UNTEN""".split())
WEATHER = set("""REGEN SONNE WOLKE SCHNEE GEWITTER WIND SCHAUER NEBEL STURM FROST GLATT HAGEL GRAUPEL ORKAN UNWETTER BLITZ
DONNER EIS SCHNEIEN TIEF HOCH DRUCK LUFT TEMPERATUR GRAD KALT WARM MILD KUEHL HEISS FRISCH TROCKEN FEUCHT NASS
SCHWUEL FREUNDLICH WECHSELHAFT KLAR TRUEB BEWOELKT SCHOEN STERN HIMMEL WEHEN SCHWACH STARK MAESSIG KRAEFTIG
HEFTIG ENORM GEFRIEREN TAUEN AUFLOESEN AUFLOCKERUNG GEFAHR WARNUNG UEBERSCHWEMMUNG""".split())


def category(g: str) -> str:
    g = g.upper()
    if NUM.match(g) and g not in TIME:
        return "num"
    for name, s in (("time", TIME), ("place", PLACE), ("weather", WEATHER)):
        if g in s:
            return name
    return "other"


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Allineamento di Levenshtein: (op, glossa gold, glossa predetta), op in ok/sub/del/ins."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1])); i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], None)); i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1])); j -= 1
    return ops[::-1]


def repair(ref: list[str], hyp: list[str], fix) -> list[str]:
    """Sequenza predetta con corretti solo gli errori per cui fix(op, gold, pred) è vero."""
    out = []
    for op, g, h in align(ref, hyp):
        keep_gold = op == "ok" or fix(op, g, h)
        if op in ("ok", "sub", "del"):
            if keep_gold:
                out.append(g)
            elif op == "sub":
                out.append(h)
        elif not fix(op, g, h):   # ins non corretta: resta
            out.append(h)
    return out


def bleu(hyps, refs):
    return compute_bleu_scores(hyps, refs)["bleu_4"]


def sent_bleu(h, r):
    return 100 * compute_bleu([[r.lower().split()]], [h.lower().split()], max_order=4, smooth=True)[0]


def main():
    tok = AutoTokenizer.from_pretrained("outputs/stage2_mt5-small/best")
    model = AutoModelForSeq2SeqLM.from_pretrained("outputs/stage2_mt5-small/best").to("cuda")
    targs = SimpleNamespace(beam_size=4, length_penalty=1.0, max_len=256, eval_batch_size=32)
    tr = lambda seqs: translate(model, tok, [" ".join(s).lower() for s in seqs], targs)  # come evaluate.py

    def is_cat(c):
        return lambda op, g, h: (g is not None and category(g) == c) or (h is not None and category(h) == c)

    oracles = {
        "solo sostituzioni": lambda op, g, h: op == "sub",
        "solo cancellazioni": lambda op, g, h: op == "del",
        "solo inserzioni": lambda op, g, h: op == "ins",
        **{f"categoria {c}": is_cat(c) for c in ("num", "time", "place", "weather", "other")},
    }
    report = {}
    for path in sys.argv[1:]:
        D = json.load(open(path))
        refs, hyps = D["refs"], D["hyps"]
        G = [g.upper().split() for g in D["gloss_refs"]]   # gold in maiuscolo, predette in minuscolo
        P = [p.upper().split() for p in D["gloss_hyps"]]
        gold_hyps = tr(G)
        r = {"pipeline": bleu(hyps, refs), "gold glosses": bleu(gold_hyps, refs), "wer": 100 * compute_wer(D["gloss_hyps"], D["gloss_refs"])}
        # quota di errori di glossa per categoria (sul gold o sulla predizione) e per tipo
        cnt = {}
        for g, p in zip(G, P):
            for op, a, b in align(g, p):
                if op != "ok":
                    cnt[op] = cnt.get(op, 0) + 1
                    c = category(a if a is not None else b)
                    cnt[c] = cnt.get(c, 0) + 1
        r["errori"] = cnt
        r["glosse gold per categoria"] = {c: sum(category(x) == c for g in G for x in g) for c in ("num", "time", "place", "weather", "other")}
        for name, fix in oracles.items():
            r[f"oracolo {name}"] = bleu(tr([repair(g, p, fix) for g, p in zip(G, P)]), refs)
        # oracolo per frase: si sostituisce la traduzione predetta con quella da glosse gold solo per le frasi di un bucket di WER
        wers = [100 * compute_wer([" ".join(p)], [" ".join(g)]) for g, p in zip(G, P)]
        for lo, hi in ((0, 1e-9), (1e-9, 25), (25, 50), (50, 1e9)):
            idx = [i for i, w in enumerate(wers) if lo <= w < hi]
            mixed = [gold_hyps[i] if lo <= wers[i] < hi else hyps[i] for i in range(len(hyps))]
            r[f"frasi WER [{lo:g},{hi:g})"] = {"n": len(idx), "bleu se corrette": bleu(mixed, refs),
                                              "sent-BLEU pred": sum(sent_bleu(hyps[i], refs[i]) for i in idx) / max(1, len(idx)),
                                              "sent-BLEU gold": sum(sent_bleu(gold_hyps[i], refs[i]) for i in idx) / max(1, len(idx))}
        # stessa traduzione nonostante glosse diverse
        diff = [i for i in range(len(G)) if G[i] != P[i]]
        r["glosse sbagliate ma traduzione identica"] = sum(hyps[i] == gold_hyps[i] for i in diff) / max(1, len(diff))
        report[path] = r
        print(json.dumps({path: r}, indent=1, ensure_ascii=False))
    json.dump(report, open("outputs/analysis/phase0_report.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    assert repair("A B C".split(), "A X C D".split(), lambda *a: True) == "A B C".split()
    assert repair("A B C".split(), "A X C D".split(), lambda op, g, h: op == "ins") == "A X C".split()
    assert repair("A B C".split(), "A C".split(), lambda op, g, h: op == "sub") == "A C".split()
    assert category("ZWANZIG") == "num" and category("MORGEN") == "time" and category("NORD") == "place" and category("IX") == "other"
    main()
