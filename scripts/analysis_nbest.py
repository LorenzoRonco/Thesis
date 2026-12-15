"""Oracolo N-best (dev): per ogni frase si traducono le prime k ipotesi di glosse del beam dello Stage 1 e si tiene
la traduzione con sentence-BLEU più alta rispetto al riferimento. È il massimo ottenibile da qualunque metodo
che scelga tra le alternative dello Stage 1 (N-best allo Stage 2, reranker, MLP di scelta...).
Input: JSON di evaluate.py --mode pipeline --nbest 8 --save_hyps.
  .venv/bin/python scripts/analysis_nbest.py outputs/analysis/nbest_dev_s42.json outputs/analysis/nbest_dev_s43.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_phase0 import bleu, sent_bleu  # noqa: E402
from transformer_only.evaluate import compute_wer  # noqa: E402


def translate_nbest(model, tok, srcs, k, bs=32):
    import torch
    out = []
    for i in range(0, len(srcs), bs):
        enc = tok(srcs[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**enc, num_beams=k, num_return_sequences=k, length_penalty=1.0, max_new_tokens=256)
        dec = tok.batch_decode(gen, skip_special_tokens=True)
        out += [dec[j:j + k] for j in range(0, len(dec), k)]
    return out


def main():
    import torch  # noqa: F401
    from types import SimpleNamespace
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    from transformer_only.train_stage2_t5 import translate
    tok = AutoTokenizer.from_pretrained("outputs/stage2_mt5-small/best")
    model = AutoModelForSeq2SeqLM.from_pretrained("outputs/stage2_mt5-small/best").to("cuda")
    targs = SimpleNamespace(beam_size=4, length_penalty=1.0, max_len=256, eval_batch_size=32)

    report = {}
    for path in sys.argv[1:]:
        D = json.load(open(path))
        refs, NB, G = D["refs"], D["gloss_nbest"], D["gloss_refs"]
        assert [n[0] if n else "" for n in NB] == D["gloss_hyps"]
        flat = sorted({g for n in NB for g in n})   # ogni sequenza distinta tradotta una volta sola
        tr = dict(zip(flat, translate(model, tok, [g.lower() for g in flat], targs)))
        r = {"pipeline (k=1)": bleu([tr[n[0]] if n else "" for n in NB], refs),
             "ipotesi distinte medie": sum(map(len, NB)) / len(NB)}
        for k in (2, 4, 8):
            pick = [max((tr[g] for g in n[:k]), key=lambda h: sent_bleu(h, ref)) if n else "" for n, ref in zip(NB, refs)]
            best_w = [min((compute_wer([g], [ref]) for g in n[:k]), default=1.0) for n, ref in zip(NB, G)]
            r[f"k={k}"] = {"oracolo BLEU": bleu(pick, refs),
                           "oracolo WER medio per frase": 100 * sum(best_w) / len(best_w),
                           "gold tra le k (%)": 100 * sum(g.upper() in [x.upper() for x in n[:k]] for n, g in zip(NB, G)) / len(G)}
        # controllo: k traduzioni alternative (N-best di mT5) della stessa ipotesi 1-best, scelte con lo stesso oracolo.
        # Misura quanto dell'oracolo viene solo dallo scegliere tra k output con il riferimento.
        alt = translate_nbest(model, tok, [n[0].lower() if n else "" for n in NB], 4)
        r["controllo k=4 traduzioni della stessa 1-best"] = bleu(
            [max(a, key=lambda h: sent_bleu(h, ref)) for a, ref in zip(alt, refs)], refs)
        report[path] = r
        print(json.dumps({path: r}, indent=1, ensure_ascii=False))
    json.dump(report, open("outputs/analysis/nbest_report.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
