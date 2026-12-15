"""Stage 2 con un modello pre-addestrato (mT5 / ByT5): fine-tuning glosse → tedesco.

L'epoca si sceglie sul dev con glosse predette dallo Stage 1, quindi il BLEU di validazione
è già il BLEU della pipeline completa. Esempio:
  python -m transformer_only.train_stage2_t5 --model google/mt5-small --output_dir outputs/stage2_mt5_small
"""
import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from transformer_only.cv_folds import read_rows
from transformer_only.evaluate import compute_bleu_scores, compute_rouge_scores
from transformer_only.train_stage2 import set_global_seed


def load(path):
    rows = read_rows(path)
    # minuscolo: le glosse MAIUSCOLE spezzano le parole in token che il modello pre-addestrato non ha mai visto
    return [r["orth"].lower() for r in rows], [r["translation"] for r in rows]


@torch.no_grad()
def translate(model, tok, srcs, args):
    model.eval()
    out = []
    for i in range(0, len(srcs), args.eval_batch_size):
        enc = tok(srcs[i:i + args.eval_batch_size], return_tensors="pt", padding=True,
                  truncation=True, max_length=args.max_len).to(model.device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            gen = model.generate(**enc, num_beams=args.beam_size,
                                 length_penalty=args.length_penalty, max_new_tokens=args.max_len)
        out += tok.batch_decode(gen, skip_special_tokens=True)
    return out


def score(model, tok, path, args):
    srcs, refs = load(path)
    hyps = translate(model, tok, srcs, args)
    s = {**compute_bleu_scores(hyps, refs), **compute_rouge_scores(hyps, refs)}
    return {k: s[k] for k in ("bleu_1", "bleu_2", "bleu_3", "bleu_4", "rouge_l_f")}, hyps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/mt5-small")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--train_csv", default="dataset/PHOENIX-2014-T.train.corpus.csv")
    ap.add_argument("--val_csv", default="outputs/phoenix_det/dev_pred_gloss.csv")
    ap.add_argument("--eval_csv", nargs="+", default=["outputs/phoenix_det/test_pred_gloss.csv",
                                                      "dataset/PHOENIX-2014-T.test.corpus.csv"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--micro_batch_size", type=int, default=None,
                    help="spezza il batch per stare in memoria (accumulo gradiente), stesso batch effettivo")
    ap.add_argument("--eval_batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--beam_size", type=int, default=4)
    ap.add_argument("--length_penalty", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dropout", type=float, default=None, help="dropout_rate del T5 (default: quello del checkpoint, 0.1)")
    ap.add_argument("--optim", choices=["adamw", "adafactor"], default="adamw",
                    help="adafactor: stati fattorizzati, serve per mT5-base nei 12 GB (con AdamW va in OOM)")
    args = ap.parse_args()

    set_global_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "config.json", "w"), indent=2)

    tok = AutoTokenizer.from_pretrained(args.model)
    kw = {} if args.dropout is None else {"dropout_rate": args.dropout}
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, **kw).cuda()
    srcs, tgts = load(args.train_csv)
    x_ids = tok(srcs, truncation=True, max_length=args.max_len)["input_ids"]
    y_ids = tok(text_target=tgts, truncation=True, max_length=args.max_len)["input_ids"]

    steps = args.epochs * math.ceil(len(x_ids) / args.batch_size)
    if args.optim == "adafactor":   # lr fissato da noi (schedule lineare come AdamW), niente lr relativo
        from transformers.optimization import Adafactor
        opt = Adafactor(model.parameters(), lr=args.lr, weight_decay=0.01,
                        scale_parameter=False, relative_step=False, warmup_init=False)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    g = torch.Generator().manual_seed(args.seed)

    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(x_ids), generator=g).tolist()
        tot = 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            mb = args.micro_batch_size or len(idx)
            for c in range(0, len(idx), mb):
                sub = idx[c:c + mb]
                x = tok.pad({"input_ids": [x_ids[j] for j in sub]}, return_tensors="pt").to("cuda")
                y = tok.pad({"input_ids": [y_ids[j] for j in sub]}, return_tensors="pt")["input_ids"]
                y[y == tok.pad_token_id] = -100
                # bf16 e non fp16: mT5 in fp16 va in overflow (NaN)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(**x, labels=y.to("cuda")).loss
                (loss * len(sub) / len(idx)).backward()
                tot += loss.item() * len(sub)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        val, _ = score(model, tok, args.val_csv, args)
        history.append({"epoch": epoch, "train_loss": tot / len(perm), **val})
        print(f"[E{epoch:3d}] loss={tot / len(perm):.4f} dev BLEU-4={val['bleu_4']:.2f} ROUGE-L={val['rouge_l_f']:.2f}", flush=True)
        if val["bleu_4"] > best:
            best = val["bleu_4"]
            model.save_pretrained(out / "best")
            tok.save_pretrained(out / "best")
        json.dump(history, open(out / "history.json", "w"), indent=2)

    print(f"[T5] Best dev BLEU-4 {best:.2f} all'epoca {max(history, key=lambda h: h['bleu_4'])['epoch']}")
    model = AutoModelForSeq2SeqLM.from_pretrained(out / "best").cuda()
    results = {}
    for path in [args.val_csv] + args.eval_csv:
        s, hyps = score(model, tok, path, args)
        results[path] = s
        (out / f"hyps_{Path(path).stem}.txt").write_text("\n".join(hyps) + "\n", encoding="utf-8")
        print(f"[T5] {path}: BLEU-4={s['bleu_4']:.2f} ROUGE-L={s['rouge_l_f']:.2f}")
    json.dump(results, open(out / "results.json", "w"), indent=2)


if __name__ == "__main__":
    main()
