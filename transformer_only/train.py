#!/usr/bin/env python3
"""
train.py

Script di training per SignLanguageTransformer su PHOENIX-2014-T.

Differenze rispetto al train How2Sign:
- Loader: phoenix_loader (CSV pipe-separated, colonne name/video/orth/translation)
- target_field: 'translation' (default) o 'orth' (gloss)
- Nessuna augmentation (rimossa)
- feat_dim: 282 (94 landmark × 3: x, y, z; la confidence è scartata dal loader)
- Path dataset: dataset/PHOENIX-2014-T.train.corpus.csv / dataset/train

Fix applicati rispetto alla versione originale:
- [FIX 1] Seed globale per random, numpy, torch e CUDA → riproducibilità garantita
- [FIX 2] cudnn.deterministic=True e benchmark=False → no non-determinismo GPU
- [FIX 3] DataLoader worker seed tramite worker_init_fn e Generator → batch identici ad ogni run
- [FIX 4] Bucketing seed propagato tramite cfg["seed"] → ordine bucket riproducibile
- [FIX 5] Corretto bug try/else nella visualizzazione attenzione (else → if/else esplicito)
- [FIX 6] Selezione best model su BLEU-4 invece di BLEU-1
"""

import os
import sys
import json
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault("MPLBACKEND", "Agg")

REPO_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(REPO_ROOT))

import torch
from torch import Tensor
from torch.optim import AdamW
from torch.amp import GradScaler
import numpy as np
import math
from dataclasses import dataclass
from typing import Any, Optional
import torch.nn.functional as F

try:
    from .data.phoenix_loader import build_tokenizer, build_dataloaders, SentenceTokenizer
    from .models.transformer import SignLanguageTransformer
    from .bleu import compute_bleu as _phoenix_compute_bleu
    from .gloss_categories import is_number
except ImportError:  # pragma: no cover - fallback for direct script execution
    from transformer_only.data.phoenix_loader import build_tokenizer, build_dataloaders, SentenceTokenizer
    from transformer_only.models.transformer import SignLanguageTransformer
    from transformer_only.bleu import compute_bleu as _phoenix_compute_bleu
    from transformer_only.gloss_categories import is_number


# ─────────────────────────────────────────────────────────────────────────────
# [FIX 1 + 2] Seed globale e determinismo GPU
# ─────────────────────────────────────────────────────────────────────────────

def set_global_seed(seed: int) -> None:
    """
    Fissa tutti i seed per garantire la riproducibilità completa.
    Chiamare PRIMA di creare qualsiasi oggetto (modello, loader, ecc.).

    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True   # [FIX 2]
    torch.backends.cudnn.benchmark = False       # [FIX 2] — disabilita autotuning non deterministico
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # richiesto da cuBLAS deterministico
    torch.use_deterministic_algorithms(True)     # errore esplicito se un'op non è deterministica


# ─────────────────────────────────────────────────────────────────────────────
# [FIX 3] Worker init function per DataLoader
# ─────────────────────────────────────────────────────────────────────────────

def _make_worker_init_fn(base_seed: int):
    """
    Restituisce una worker_init_fn che assegna un seed deterministico
    a ciascun worker process del DataLoader.
    """
    def worker_init_fn(worker_id: int) -> None:
        worker_seed = base_seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    return worker_init_fn


class WarmupCosineScheduler:
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float = 0.0,
    ):
        self.optimizer = optimizer
        self.warmup_steps = max(int(warmup_steps), 0)
        self.total_steps = max(int(total_steps), 1)
        self.min_lr_ratio = float(min_lr_ratio)
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.step_num = 0

    def state_dict(self) -> dict[str, Any]:
        return {
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "base_lrs": self.base_lrs,
            "step_num": self.step_num,
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.warmup_steps = int(state_dict["warmup_steps"])
        self.total_steps = int(state_dict["total_steps"])
        self.min_lr_ratio = float(state_dict["min_lr_ratio"])
        self.base_lrs = list(state_dict["base_lrs"])
        self.step_num = int(state_dict["step_num"])

    def _scale(self, step_num: int) -> float:
        if self.warmup_steps > 0 and step_num <= self.warmup_steps:
            return step_num / max(self.warmup_steps, 1)

        progress = (step_num - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

    def step(self) -> None:
        self.step_num += 1
        scale = self._scale(self.step_num)
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = base_lr * scale


@dataclass
class _LossOutputs:
    loss: torch.Tensor
    ce_loss: torch.Tensor
    ctc_loss: torch.Tensor


def _decode_batch(token_ids: list[list[int]], tokenizer: SentenceTokenizer) -> list[str]:
    return [tokenizer.decode(ids) for ids in token_ids]


def _compute_bleu_scores(predictions: list[str], references: list[str]) -> dict[str, float]:
    ref_corpus = [[ref.strip().lower().split()] for ref in references]
    hyp_corpus = [hyp.strip().lower().split() for hyp in predictions]

    results: dict[str, float] = {}
    for order in [1, 2, 3, 4]:
        bleu_score, _, _, _, _, _ = _phoenix_compute_bleu(
            ref_corpus,
            hyp_corpus,
            max_order=order,
            smooth=False,
        )
        results[f"bleu_{order}"] = bleu_score * 100.0

    results["bleu"] = results["bleu_4"]
    return results


def save_epoch_history(output_dir: str | Path, history: list[dict[str, Any]], prefix: str = "epoch_metrics") -> tuple[Path, Path]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    json_path = output_path / f"{prefix}.json"
    csv_path = output_path / f"{prefix}.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    fieldnames = []
    if history:
        fieldnames = list(dict.fromkeys(key for row in history for key in row.keys()))
    else:
        fieldnames = ["epoch"]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            normalized = {k: ("" if row.get(k) is None else row.get(k)) for k in fieldnames}
            writer.writerow(normalized)

    return json_path, csv_path


def plot_bleu4_trend(output_dir: str | Path, history: list[dict[str, Any]], prefix: str = "epoch_metrics") -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    epochs: list[int] = []
    bleu4_values: list[float] = []
    for row in history:
        epoch = row.get("epoch")
        bleu = row.get("val_bleu_4")
        if epoch is None or bleu is None:
            continue
        epochs.append(int(epoch))
        bleu4_values.append(float(bleu))

    fig_path = output_path / f"{prefix}_bleu4_trend.png"
    plt.figure(figsize=(10, 5))
    if epochs and bleu4_values:
        plt.plot(epochs, bleu4_values, marker="o", linewidth=2, color="tab:blue")
        plt.title("BLEU-4 trend across epochs")
        plt.xlabel("Epoch")
        plt.ylabel("BLEU-4")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
    else:
        plt.text(0.5, 0.5, "No BLEU-4 data available", ha="center", va="center")
        plt.axis("off")
        plt.title("BLEU-4 trend across epochs")
    fig = plt.gcf()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    return fig_path


def _unwrap_batch(batch: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            out[key] = value.to(device)
    return out


def _compute_loss(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    logits: tuple[torch.Tensor, ...],
    gal_weight: float = 0.0,
    gal_sigma: float = 0.0,
    lambda_ctc: float = 0.0,
    token_weight: Optional[torch.Tensor] = None,
) -> _LossOutputs:
    ce_logits = logits[0]
    ctc_logits = logits[1] if len(logits) > 1 else None

    pad_id = int(getattr(model, "pad_id", 0))
    vocab_size = ce_logits.size(-1)

    tgt_output = batch["tgt_output"]
    tgt_out_mask = batch["tgt_out_key_padding_mask"]

    if token_weight is None:
        ce_loss = F.cross_entropy(
            ce_logits.reshape(-1, vocab_size),
            tgt_output.reshape(-1),
            ignore_index=pad_id,
        )
    else:   # CE per token × peso del token target, media sui token non di padding (scala uguale a sopra con pesi 1)
        tgt = tgt_output.reshape(-1)
        ce = F.cross_entropy(ce_logits.reshape(-1, vocab_size), tgt, ignore_index=pad_id, reduction="none")
        ce_loss = (ce * token_weight[tgt]).sum() / (tgt != pad_id).sum().clamp(min=1)

    ctc_loss = ce_logits.new_tensor(0.0)
    if ctc_logits is not None and lambda_ctc > 0.0:
        blank_id = ctc_logits.size(-1) - 1
        log_probs = ctc_logits.log_softmax(-1).transpose(0, 1)
        input_lengths = (~batch["src_key_padding_mask"]).sum(dim=1).to(torch.long)
        target_lengths = (~tgt_out_mask).sum(dim=1).to(torch.long)
        targets = [seq[~mask].to(torch.long) for seq, mask in zip(tgt_output, tgt_out_mask)]
        flat_targets = torch.cat(targets) if targets else torch.empty(0, dtype=torch.long, device=ce_logits.device)
        if flat_targets.numel() > 0:
            # Su CPU perché la backward CTC su GPU non è deterministica
            ctc_loss = F.ctc_loss(
                log_probs.float().cpu(),
                flat_targets.cpu(),
                input_lengths.cpu(),
                target_lengths.cpu(),
                blank=blank_id,
                zero_infinity=True,
            ).to(ce_logits.device)

    total_loss = ce_loss + lambda_ctc * ctc_loss
    return _LossOutputs(loss=total_loss, ce_loss=ce_loss, ctc_loss=ctc_loss)


def augment_landmarks(
    src: Tensor,                  # (B, T, 282)
    src_key_padding_mask: Tensor, # (B, T) True=pad
    noise_std: float   = 0.005,
    speed_min: float   = 0.8,
    speed_max: float   = 1.2,
    frame_drop: float  = 0.05,
) -> tuple[Tensor, Tensor]:
    """Restituisce (src aumentato, nuove lunghezze reali (B,)): frame drop e speed cambiano la durata."""
    # Il flip orizzontale è nel dataset (PhoenixDataset.hflip_prob): qui x è già standardizzata.
    B, T, feat_dim = src.shape
    out = src.clone()
    lengths = (~src_key_padding_mask).sum(dim=1)

    for b in range(B):
        # Identifica i frame reali (non padding)
        real_len = int((~src_key_padding_mask[b]).sum().item())
        if real_len == 0:
            continue
        seq = out[b, :real_len].clone()   # copia: out[b] viene azzerato sotto

        # 1. Rumore gaussiano (simula jitter di MediaPipe)
        if noise_std > 0:
            seq = seq + torch.randn_like(seq) * noise_std

        # 2. Frame dropout casuale (simula occlusioni brevi)
        if frame_drop > 0 and real_len > 4:
            keep = torch.rand(real_len, device=src.device) > frame_drop
            # garantisci almeno metà dei frame
            if keep.sum() >= real_len // 2:
                seq = seq[keep]
                real_len = seq.size(0)

        # 3. Speed perturbation (resample temporale con interpolazione)
        if speed_min < 1.0 or speed_max > 1.0:
            factor    = random.uniform(speed_min, speed_max)
            new_len   = max(2, min(T, int(round(real_len / factor))))
            # interpolazione 1D: (1, F, real_len) → (1, F, new_len)
            seq = F.interpolate(
                seq.T.unsqueeze(0),       # (1, F, real_len)
                size=new_len,
                mode="linear",
                align_corners=False,
            ).squeeze(0).T               # (new_len, F)
            real_len = new_len

        # Rimetti in out con zero-padding se più corto
        out[b] = 0.0
        copy_len = min(real_len, T)
        out[b, :copy_len] = seq[:copy_len]
        lengths[b] = copy_len

    return out, lengths


def train_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosineScheduler,
    scaler: torch.amp.GradScaler | None,
    device: torch.device | str,
    clip_norm: float = 1.0,
    use_amp: bool = True,
    log_interval: int = 50,
    gal_weight: float = 0.0,
    gal_sigma: float = 0.0,
    lambda_ctc: float = 0.0,
    aug_noise_std: float = 0.0,
    aug_speed_min: float = 1.0,
    aug_speed_max: float = 1.0,
    aug_frame_drop: float = 0.0,
    aug_fix_mask: bool = False,
    token_weight: Optional[torch.Tensor] = None,
) -> dict[str, float]:
    device = torch.device(device)
    model.train()

    total_loss = 0.0
    total_ce = 0.0
    total_ctc = 0.0
    n_batches = 0

    for step, batch in enumerate(loader, 1):
        batch = _unwrap_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            if aug_noise_std > 0 or aug_frame_drop > 0:
                batch["src"], new_lens = augment_landmarks(
                    batch["src"],
                    batch["src_key_padding_mask"],
                    noise_std=aug_noise_std,
                    speed_min=aug_speed_min,
                    speed_max=aug_speed_max,
                    frame_drop=aug_frame_drop,
                )
                if aug_fix_mask:  # senza: la maschera resta quella pre-augmentation (comportamento storico, bug)
                    T = batch["src"].shape[1]
                    batch["src_key_padding_mask"] = torch.arange(T, device=new_lens.device)[None] >= new_lens[:, None]
            logits = model(
                src=batch["src"],
                tgt_input=batch["tgt_input"],
                tgt_output=batch["tgt_output"],
                src_key_padding_mask=batch["src_key_padding_mask"],
                tgt_in_key_padding_mask=batch["tgt_in_key_padding_mask"],
            )
            if not isinstance(logits, tuple):
                logits = (logits,)
            loss_out = _compute_loss(
                model=model,
                batch=batch,
                logits=logits,
                gal_weight=gal_weight,
                gal_sigma=gal_sigma,
                lambda_ctc=lambda_ctc,
                token_weight=token_weight,
            )

        if scaler is not None and use_amp:
            scaler.scale(loss_out.loss).backward()
            if clip_norm is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_out.loss.backward()
            if clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            optimizer.step()

        scheduler.step()

        total_loss += float(loss_out.loss.detach())
        total_ce += float(loss_out.ce_loss.detach())
        total_ctc += float(loss_out.ctc_loss.detach())
        n_batches += 1

        if log_interval and step % log_interval == 0:
            print(f"[train] step={step} loss={total_loss / n_batches:.4f}")

    denom = max(n_batches, 1)
    return {
        "loss": total_loss / denom,
        "ce_loss": total_ce / denom,
        "ctc_loss": total_ctc / denom,
        "ppl": math.exp(min(total_loss / denom, 20.0)),
    }


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    tokenizer: Any,
    device: torch.device | str,
    use_amp: bool = True,
) -> dict[str, float]:
    device = torch.device(device)
    model.eval()

    total_loss = 0.0
    total_ce = 0.0
    total_ctc = 0.0
    n_batches = 0
    all_hyps: list[str] = []
    all_refs: list[str] = []

    for batch in loader:
        batch_refs = batch["targets"]
        batch = _unwrap_batch(batch, device)
        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(
                src=batch["src"],
                tgt_input=batch["tgt_input"],
                tgt_output=batch["tgt_output"],
                src_key_padding_mask=batch["src_key_padding_mask"],
                tgt_in_key_padding_mask=batch["tgt_in_key_padding_mask"],
            )
            if not isinstance(logits, tuple):
                logits = (logits,)
            loss_out = _compute_loss(
                model=model,
                batch=batch,
                logits=logits,
            )

        total_loss += float(loss_out.loss)
        total_ce += float(loss_out.ce_loss)
        total_ctc += float(loss_out.ctc_loss)
        n_batches += 1

        hyps = model.greedy_decode(
            src=batch["src"],
            bos_id=tokenizer.bos_id,
            eos_id=tokenizer.eos_id,
            max_len=128,
            src_key_padding_mask=batch["src_key_padding_mask"],
        )
        all_hyps.extend(_decode_batch(hyps, tokenizer))
        all_refs.extend(batch_refs)

    denom = max(n_batches, 1)
    bleu_scores = (
        _compute_bleu_scores(all_hyps, all_refs)
        if all_hyps and all_refs
        else {"bleu_1": 0.0, "bleu_2": 0.0, "bleu_3": 0.0, "bleu_4": 0.0, "bleu": 0.0}
    )
    return {
        "loss": total_loss / denom,
        "ce_loss": total_ce / denom,
        "ctc_loss": total_ctc / denom,
        "ppl": math.exp(min(total_loss / denom, 20.0)),
        **bleu_scores,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train SignLanguageTransformer su PHOENIX-2014-T")
    parser.add_argument("--tokenizer_min_freq", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--warmup_steps", type=int, default=None, help="Step di warmup lineare del lr (default 4000)")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None, help="Weight decay di AdamW (default 1e-4)")
    parser.add_argument("--target_field", type=str, default=None,
                        help="'translation' (default) o 'orth' (gloss)")
    parser.add_argument("--train_csv", type=str, default=None,
                        help="Override per il CSV di training")
    parser.add_argument("--val_csv", type=str, default=None,
                        help="Override per il CSV di validazione")
    parser.add_argument("--train_landmarks_dir", type=str, default=None,
                        help="Override per la cartella landmarks di training")
    parser.add_argument("--val_landmarks_dir", type=str, default=None,
                        help="Override per la cartella landmarks di validazione")
    parser.add_argument("--test_csv", type=str, default=None,
                        help="CSV opzionale da usare per il test finale")
    parser.add_argument("--test_landmarks_dir", type=str, default=None,
                        help="Cartella landmarks opzionale per il test finale")
    parser.add_argument("--run_test", action="store_true",
                        help="Esegue la valutazione sul set test dopo il training")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--aug_fix_mask", action="store_true", default=None,
                        help="Aggiorna la maschera di padding dopo frame drop/speed perturbation (default: no, comportamento storico)")
    parser.add_argument("--stats_valid_only", action="store_true", default=None,
                        help="Mean/std solo sui punti rilevati e punti mancanti a 0 dopo la standardizzazione (default: no)")
    parser.add_argument("--face_local", action="store_true", default=None,
                        help="Viso in coordinate locali (centro e dimensione del viso) + centro come 3 feature; richiede --stats_valid_only")
    parser.add_argument("--hand_local", action="store_true", default=None,
                        help="Mani in coordinate locali (polso, scala polso→nocca del medio) + polsi come 6 feature; richiede --stats_valid_only")
    parser.add_argument("--stats_clamp", action="store_true", default=None,
                        help="Stats calcolate dopo il clamp a [0, 1] come i dati (senza: z ha stats sbagliate); richiede --stats_valid_only")
    parser.add_argument("--keep_z", action="store_true", default=None,
                        help="Clamp a [0, 1] solo su x/y, z grezza (default: clamp anche z, che diventa quasi sempre 0); richiede --stats_valid_only")
    parser.add_argument("--presence_flags", action="store_true", default=None,
                        help="Aggiunge 4 feature di presenza (corpo, mano sx, mano dx, viso) per frame (default: no)")
    parser.add_argument("--number_weight", type=float, default=None,
                        help="Peso nella loss CE delle glosse numeriche (cardinali, ordinali, MINUS/PLUS; default 1.0)")
    parser.add_argument("--lambda_ctc", type=float, default=None, help="Peso della loss CTC (default 0.7)")
    parser.add_argument("--hflip_prob", type=float, default=None,
                        help="Probabilità di specchiare un'intera frase in training (default 0.5, 0 = mai)")
    parser.add_argument("--bucket_seed_from_seed", action="store_true", default=None,
                        help="L'ordine dei batch segue --seed (default: fisso a 42 per ogni seed, come nei run vecchi)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed globale per la riproducibilità (default: 42)")
    args = parser.parse_args()

    # ─────── Configurazione ────────────────────────────────
    cfg = {
        # Dataset - PHOENIX-2014-T
        "train_csv":           "dataset/PHOENIX-2014-T.train.corpus.csv",
        "val_csv":             "dataset/PHOENIX-2014-T.dev.corpus.csv",
        "train_landmarks_dir": "dataset/landmarks_train",
        "val_landmarks_dir":   "dataset/landmarks_dev",
        "test_csv":            None,
        "test_landmarks_dir": None,
        "run_test":           False,
        "output_dir":          "outputs/phoenix_run1",
        "target_field":        "orth",   # "orth" per i gloss, "translation" per le traduzioni in tedesco

        "device":  "cuda",
        "use_amp": True,

        # [FIX 1] Seed globale — controlla TUTTA la casualità del training
        "seed": 42,

        # Modello
        "feat_dim":        282,   # 94 landmark × 3 (x, y, z)
        "d_model":         512,
        "nhead":           8,
        "num_enc_layers":  6,   # era 3: più layer = più capacità per pattern temporali complessi
        "num_dec_layers":  3,
        "dim_feedforward": 2048,  # era 1024: allineato a d_model×4 (standard transformer)
        "dropout":         0.3,
        "label_smoothing": 0.1,
        "max_src_len":     512,   # il video più lungo di PHOENIX-T train ha 475 frame
        "max_tgt_len":     128,
        "src_embedding_type": "temporal_cnn",
        "temporal_kernel_size": 5,
        "temporal_blocks":      3,

        # Training
        "epochs":       275,
        "batch_size":   32,
        "lr":           5e-4,
        "weight_decay": 1e-4,
        "clip_norm":    1.0,
        "warmup_steps": 4000,
        "num_workers":  4,

        # Augmentation: aggiungi questo blocco al cfg
        "aug_noise_std":       0.005,  # rumore gaussiano sui landmark
        "aug_speed_min":       0.8,    # speed perturbation 0.8×–1.2×
        "aug_speed_max":       1.2,
        "aug_frame_drop_prob": 0.05,   # 5% frame drop
        "aug_hflip_prob":      0.5,    # flip orizzontale (specchia le mani)

        # Pesi per gruppo di landmark
        "pose_weight": 0.8,
        "hand_weight": 1.5,   # mani più importanti per la LIS
        "face_weight": 0.5,

        # Tokenizer
        "tokenizer_min_freq": 1,

        # Loss ausiliarie
        "gal_weight":  10.0,
        "gal_sigma":   0.25,
        "lambda_ctc":  0.7,   # era 0.3: CTC più forte riduce le inserzioni (WER>100%)

        # Seed dell'ordine dei bucket: fisso a 42 salvo --bucket_seed_from_seed
        "subset_seed":           42,

        # Bucketing
        "use_bucketing": True,
        "bucket_size":   200,
        "drop_last":     False,

        # Logging e validazione
        "log_interval":        50,
        "val_interval_early":  5,
        "val_interval_late":   1,
        "early_phase_epochs":  100,
    }

    # ─────── Override da CLI ───────────────────────────────
    if args.tokenizer_min_freq is not None:
        cfg["tokenizer_min_freq"] = args.tokenizer_min_freq
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.warmup_steps is not None:
        cfg["warmup_steps"] = args.warmup_steps
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.dropout is not None:
        cfg["dropout"] = args.dropout
    if args.weight_decay is not None:
        cfg["weight_decay"] = args.weight_decay
    if args.target_field is not None:
        cfg["target_field"] = args.target_field
    if args.train_csv is not None:
        cfg["train_csv"] = args.train_csv
    if args.val_csv is not None:
        cfg["val_csv"] = args.val_csv
    if args.train_landmarks_dir is not None:
        cfg["train_landmarks_dir"] = args.train_landmarks_dir
    if args.val_landmarks_dir is not None:
        cfg["val_landmarks_dir"] = args.val_landmarks_dir
    if args.test_csv is not None:
        cfg["test_csv"] = args.test_csv
    if args.test_landmarks_dir is not None:
        cfg["test_landmarks_dir"] = args.test_landmarks_dir
    if args.run_test:
        cfg["run_test"] = True
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.bucket_seed_from_seed:
        cfg["subset_seed"] = cfg["seed"]
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.hflip_prob is not None:
        cfg["aug_hflip_prob"] = args.hflip_prob
    if args.aug_fix_mask:
        cfg["aug_fix_mask"] = True
    if args.stats_valid_only:
        cfg["stats_valid_only"] = True
    if args.stats_clamp:
        cfg["stats_clamp"] = True
    if args.keep_z:
        cfg["keep_z"] = True
    if args.presence_flags:
        cfg["presence_flags"] = True
    if args.face_local:
        cfg["face_local"] = True
    if args.hand_local:
        cfg["hand_local"] = True
    if args.lambda_ctc is not None:
        cfg["lambda_ctc"] = args.lambda_ctc
    if args.number_weight is not None:
        cfg["number_weight"] = args.number_weight

    cli_overrides = {k: v for k, v in vars(args).items() if v is not None}
    if cli_overrides:
        print(f"[TRAIN] CLI overrides: {cli_overrides}")

    # ─────── [FIX 1 + 2] Seed globale — PRIMA DI TUTTO ───
    set_global_seed(cfg["seed"])
    print(f"[TRAIN] Seed globale fissato: {cfg['seed']}")

    # ─────── Output directory ─────────────────────────────
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[TRAIN] Output: {output_dir}")

    with open(output_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    print(f"[TRAIN] Device: {device}")

    # ─────── Tokenizer ────────────────────────────────────
    print("[TRAIN] Costruzione tokenizer...")
    tok_path = output_dir / "tokenizer.json"
    tokenizer = build_tokenizer(
        train_csv=cfg["train_csv"],
        save_path=tok_path,
        min_freq=cfg["tokenizer_min_freq"],
        target_field=cfg["target_field"],
    )
    print(f"[TRAIN] Vocab size: {tokenizer.vocab_size}")
    token_weight = None   # solo nella loss CE di training: la val_loss resta confrontabile
    if cfg.get("number_weight", 1.0) != 1.0:
        token_weight = torch.ones(tokenizer.vocab_size)
        nums = [i for t, i in tokenizer.token2idx.items() if is_number(t)]
        token_weight[nums] = cfg["number_weight"]
        token_weight = token_weight.to(device)
        print(f"[TRAIN] number_weight={cfg['number_weight']} su {len(nums)} glosse numeriche")

    # ─────── Dataloaders ──────────────────────────────────
    # [FIX 3 + 4] Generator e worker_init_fn per riproducibilità del DataLoader
    print("[TRAIN] Costruzione dataloaders...")
    dl_generator = torch.Generator()
    dl_generator.manual_seed(cfg["seed"])

    loaders = build_dataloaders(
        train_csv=cfg["train_csv"],
        val_csv=cfg["val_csv"],
        train_landmarks_dir=cfg["train_landmarks_dir"],
        val_landmarks_dir=cfg["val_landmarks_dir"],
        test_csv=cfg.get("test_csv"),
        test_landmarks_dir=cfg.get("test_landmarks_dir"),
        tokenizer=tokenizer,
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        max_src_len=cfg["max_src_len"],
        max_tgt_len=cfg["max_tgt_len"],
        target_field=cfg["target_field"],
        pose_weight=cfg["pose_weight"],
        hand_weight=cfg["hand_weight"],
        face_weight=cfg["face_weight"],
        subset_seed=cfg["subset_seed"],
        use_bucketing=cfg["use_bucketing"],
        bucket_size=cfg["bucket_size"],
        drop_last=cfg["drop_last"],
        flatten_landmarks=True,
        train_hflip_prob=cfg.get("aug_hflip_prob", 0.0),
        stats_valid_only=cfg.get("stats_valid_only", False),
        presence_flags=cfg.get("presence_flags", False),
        face_local=cfg.get("face_local", False),
        hand_local=cfg.get("hand_local", False),
        stats_clamp=cfg.get("stats_clamp", False),
        keep_z=cfg.get("keep_z", False),
        # [FIX 3] Passa generator e worker_init_fn — se build_dataloaders li supporta
        # In caso contrario, applicarli manualmente al DataLoader restituito (vedi sotto)
        generator=dl_generator,
        worker_init_fn=_make_worker_init_fn(cfg["seed"]),
    )
    train_loader = loaders["train"]
    val_loader   = loaders["val"]

    # [FIX 3] Fallback: se build_dataloaders non accetta generator/worker_init_fn,
    # sovrascrivere manualmente gli attributi del DataLoader.
    # Decommentare le righe seguenti solo se build_dataloaders solleva TypeError:
    #
    # train_loader.generator       = dl_generator
    # train_loader.worker_init_fn  = _make_worker_init_fn(cfg["seed"])
    # val_loader.worker_init_fn    = _make_worker_init_fn(cfg["seed"])

    print(f"[TRAIN] Train: {len(train_loader)} batches | Val: {len(val_loader)} batches")

    # ─────── Controllo frame zero ─────────────────────────
    print("[TRAIN] Verifica frame zero nel training set...")
    zero_frames = total_frames = 0
    for sample in train_loader.dataset.samples:
        lm = np.load(sample["npy_path"])
        zero_frames += int((lm.reshape(lm.shape[0], -1) == 0).all(axis=-1).sum())
        total_frames += lm.shape[0]
    zero_pct = 100.0 * zero_frames / max(1, total_frames)
    print(f"[TRAIN] Frame completamente zero: {zero_frames}/{total_frames} ({zero_pct:.2f}%)")

    # feat_dim dai dati: dipende dal layout dei landmark (94 o 127 punti × x, y, z)
    first = np.load(train_loader.dataset.samples[0]["npy_path"], mmap_mode="r")
    cfg["feat_dim"] = int(first.shape[1]) * 3 + (4 if cfg.get("presence_flags") else 0) + 3 * (cfg.get("face_local", False) + 2 * cfg.get("hand_local", False))

    # ─────── Modello ──────────────────────────────────────
    print("[TRAIN] Costruzione modello...")
    model = SignLanguageTransformer(
        feat_dim=cfg["feat_dim"],
        vocab_size=tokenizer.vocab_size,
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_enc_layers=cfg["num_enc_layers"],
        num_dec_layers=cfg["num_dec_layers"],
        dim_feedforward=cfg["dim_feedforward"],
        dropout=cfg["dropout"],
        max_src_len=cfg["max_src_len"],
        max_tgt_len=cfg["max_tgt_len"],
        src_embedding_type=cfg["src_embedding_type"],
        temporal_kernel_size=cfg["temporal_kernel_size"],
        temporal_blocks=cfg["temporal_blocks"],
        pad_id=tokenizer.pad_id,
        label_smoothing=cfg["label_smoothing"],
    )
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN] Parametri: {n_params:,}")

    # ─────── Optimizer & Scheduler ────────────────────────
    optimizer = AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total_steps = cfg["epochs"] * len(train_loader)
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_steps=cfg["warmup_steps"],
        total_steps=total_steps,
        min_lr_ratio=0.05,
    )
    scaler = GradScaler(enabled=cfg["use_amp"])

    # ─────── Training loop ────────────────────────────────
    best_bleu  = 0.0
    best_epoch = 0
    epoch_history: list[dict[str, Any]] = []

    print("\n[TRAIN] Inizio training su PHOENIX-2014-T")
    print(f"  target_field={cfg['target_field']} | epochs={cfg['epochs']} | "
          f"lr={cfg['lr']} | batch_size={cfg['batch_size']}")
    print(f"  feat_dim={cfg['feat_dim']} | hand_weight={cfg['hand_weight']} | "
          f"warmup={cfg['warmup_steps']} steps | seed={cfg['seed']}\n")

    for epoch in range(1, cfg["epochs"] + 1):

        train_stats = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            clip_norm=cfg["clip_norm"],
            use_amp=cfg["use_amp"],
            log_interval=cfg["log_interval"],
            gal_weight=cfg["gal_weight"],
            gal_sigma=cfg["gal_sigma"],
            lambda_ctc=cfg["lambda_ctc"],
            aug_noise_std=cfg.get("aug_noise_std", 0.0),
            aug_speed_min=cfg.get("aug_speed_min", 1.0),
            aug_speed_max=cfg.get("aug_speed_max", 1.0),
            aug_frame_drop=cfg.get("aug_frame_drop_prob", 0.0),
            aug_fix_mask=cfg.get("aug_fix_mask", False),
            token_weight=token_weight,
        )

        # Frequenza di validazione adattiva
        val_interval = (
            cfg["val_interval_early"]
            if epoch <= cfg["early_phase_epochs"]
            else cfg["val_interval_late"]
        )

        if epoch % val_interval == 0:
            val_stats = validate(
                model=model,
                loader=val_loader,
                tokenizer=tokenizer,
                device=device,
                use_amp=cfg["use_amp"],
            )

            # [FIX 6] Selezione best model su BLEU-4 (metrica standard PHOENIX)
            # In origine era BLEU-1, che non riflette la qualità traduttiva reale
            val_bleu = val_stats.get("bleu_4", val_stats.get("bleu", 0.0))

            print(
                f"[E{epoch:3d}] "
                f"train_loss={train_stats['loss']:.4f} "
                f"train_ppl={train_stats['ppl']:.2f} | "
                f"val_loss={val_stats['loss']:.4f} "
                f"val_ppl={val_stats['ppl']:.2f} "
                f"val_bleu1={val_stats.get('bleu_1', 0.0):.4f} "
                f"val_bleu2={val_stats.get('bleu_2', 0.0):.4f} "
                f"val_bleu3={val_stats.get('bleu_3', 0.0):.4f} "
                f"val_bleu4={val_stats.get('bleu_4', 0.0):.4f}"
            )

            epoch_record = {
                "epoch": epoch,
                "train_loss": float(train_stats["loss"]),
                "train_ppl": float(train_stats["ppl"]),
                "val_loss": float(val_stats["loss"]),
                "val_ppl": float(val_stats["ppl"]),
                "val_bleu_1": float(val_stats.get("bleu_1", 0.0)),
                "val_bleu_2": float(val_stats.get("bleu_2", 0.0)),
                "val_bleu_3": float(val_stats.get("bleu_3", 0.0)),
                "val_bleu_4": float(val_stats.get("bleu_4", 0.0)),
                "val_bleu": float(val_stats.get("bleu", val_stats.get("bleu_4", 0.0))),
            }
            if val_bleu > best_bleu:
                best_bleu  = val_bleu
                best_epoch = epoch
                ckpt_path  = output_dir / "best.pt"
                torch.save({
                    "epoch":     epoch,
                    "model":     model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler":    scaler.state_dict(),
                    "best_bleu": best_bleu,
                    "cfg":       cfg,
                }, ckpt_path)
                epoch_record["best_bleu"] = float(best_bleu)
                print(f"  ✓ Nuovo best! BLEU-4={best_bleu:.4f} → {ckpt_path}")
            else:
                epoch_record["best_bleu"] = float(best_bleu)
        else:
            # Epoche senza validazione: stampa solo le stats di training
            print(f"[E{epoch:3d}] train_loss={train_stats['loss']:.4f} "
                  f"train_ppl={train_stats['ppl']:.2f}")
            epoch_record = {
                "epoch": epoch,
                "train_loss": float(train_stats["loss"]),
                "train_ppl": float(train_stats["ppl"]),
                "val_loss": None,
                "val_ppl": None,
                "val_bleu_1": None,
                "val_bleu_2": None,
                "val_bleu_3": None,
                "val_bleu_4": None,
                "val_bleu": None,
                "best_bleu": float(best_bleu),
            }

        epoch_history.append(epoch_record)

    # ─────── Checkpoint finale ────────────────────────────
    last_path = output_dir / "last.pt"
    torch.save({
        "epoch":     cfg["epochs"],
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler":    scaler.state_dict(),
        "best_bleu": best_bleu,
        "cfg":       cfg,
    }, last_path)

    if cfg.get("run_test") and "test" in loaders:
        print("\n[TRAIN] Esecuzione test finale sul set test...")
        test_loader = loaders["test"]
        test_stats = validate(
            model=model,
            loader=test_loader,
            tokenizer=tokenizer,
            device=device,
            use_amp=cfg["use_amp"],
        )
        print(
            f"[TEST] loss={test_stats['loss']:.4f} ppl={test_stats['ppl']:.2f} "
            f"bleu1={test_stats.get('bleu_1', 0.0):.4f} "
            f"bleu4={test_stats.get('bleu_4', 0.0):.4f}"
        )

    metrics_json_path, metrics_csv_path = save_epoch_history(output_dir, epoch_history, "epoch_metrics")
    bleu4_plot_path = plot_bleu4_trend(output_dir, epoch_history, "epoch_metrics")
    print("\n[TRAIN] Completato!")
    print(f"[TRAIN] Best BLEU-4: {best_bleu:.4f} all'epoca {best_epoch}")
    print(f"[TRAIN] Storico metriche per epoca salvato in: {metrics_json_path} e {metrics_csv_path}")
    print(f"[TRAIN] Trend BLEU-4 salvato in: {bleu4_plot_path}")
    print(f"[TRAIN] Ultimo checkpoint: {last_path}")


if __name__ == "__main__":
    main()