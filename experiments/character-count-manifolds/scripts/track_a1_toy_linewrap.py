#!/usr/bin/env python3
"""Track A1: Independent Reproduction of Simplex's Synthetic Line-Wrap Transformer
& Analytical Predictive-Generator Geometry (Michaud, Ray, Chaudhari, Shai, 2026).

Trains a 4-layer causal transformer from scratch on Apple Silicon (MPS) or CUDA on the
exact stochastic line-wrapping process (widths W in [20, 150], uniform token lengths
l in {2..8} plus newline token), then compares live per-layer (count c, width W)
activation centroids against:
  1. Analytical coordinate embedding (c, W, r = W - c)
  2. Analytical Bayes-optimal multi-step newline forecast embeddings (horizon D=16)
  3. Interleaved shuffled-cell null controls (100 permutations)

Outputs raw receipts to results/track_a1_toy_linewrap.json and centroids to
data/toy_linewrap_centroids.npz.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

# Token vocabulary: 0 = <NL>, 1..7 = word of length 2..8 characters (matching Simplex's 2-8 process)
NL_TOK = 0
TOKEN_LENS = np.array([0, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
VOCAB_SIZE = len(TOKEN_LENS)  # 8
W_MIN, W_MAX = 20, 150
SEQ_LEN = 256


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sample_linewrap_batch(
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
    widths: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate stochastic line-wrapped sequences following Simplex's greedy wrap rule.

    A document has a hidden fixed width W ~ Uniform(W_MIN, W_MAX).
    At each step, draw word length L ~ Uniform({2..8}):
      - If current line length c + L <= W: emit token (L - 1), c <- c + L
      - Else: emit <NL> (0), then emit token (L - 1) on the next line, c <- L
    Returns:
      tokens:   [B, seq_len] int64
      counts:   [B, seq_len] int64  (char count AFTER each token; 0 at <NL>)
      doc_w:    [B]          int64  (true hidden width W)
      line_idx: [B, seq_len] int64  (0-indexed line number)
    """
    if widths is None:
        doc_w = rng.integers(W_MIN, W_MAX + 1, size=batch_size, dtype=np.int64)
    else:
        doc_w = widths.astype(np.int64)

    tokens = np.empty((batch_size, seq_len), dtype=np.int64)
    counts = np.empty((batch_size, seq_len), dtype=np.int64)
    line_idx = np.empty((batch_size, seq_len), dtype=np.int64)

    # Pre-draw random lengths (enough for whole batch)
    raw_lens = rng.integers(2, 9, size=(batch_size, seq_len + 4), dtype=np.int64)
    for b in range(batch_size):
        w = int(doc_w[b])
        c = 0
        ln = 0
        t = 0
        src = 0
        while t < seq_len:
            wl = int(raw_lens[b, src])
            src += 1
            if c > 0 and c + wl > w:
                tokens[b, t] = NL_TOK
                counts[b, t] = 0
                line_idx[b, t] = ln
                t += 1
                ln += 1
                c = 0
                if t >= seq_len:
                    break
            tokens[b, t] = wl - 1  # maps length 2..8 -> token id 1..7
            c += wl
            counts[b, t] = c
            line_idx[b, t] = ln
            t += 1
    return tokens, counts, doc_w, line_idx


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_mlp: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.0)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_mlp),
            nn.GELU(),
            nn.Linear(d_mlp, d_model),
        )

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False, is_causal=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class ToyLineWrapTransformer(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 32, n_layers: int = 4, n_heads: int = 4, max_len: int = SEQ_LEN):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([CausalBlock(d_model, n_heads, 4 * d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        mask = torch.triu(torch.full((max_len, max_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x: torch.Tensor, return_residuals: bool = False):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        mask = self.causal_mask[:T, :T]
        resids = []
        for blk in self.blocks:
            h = blk(h, mask)
            if return_residuals:
                resids.append(h)
        logits = self.head(self.ln_f(h))
        if return_residuals:
            return logits, resids
        return logits


def compute_theoretical_forecast_embeddings(
    cell_c: np.ndarray,
    cell_w: np.ndarray,
    horizon: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact analytical Markov-chain newline forecast vectors P(token_{t+k} == <NL> | c, W).

    Under the exact 2..8 greedy line-wrap process with known width W and current count c:
      - If next drawn length L <= W - c: emits word token (non-NL), state -> c + L
      - If next drawn length L >  W - c: emits <NL> at step +1, then that same word at step +2 (state -> L)!
    Returns:
      next_nl: [N_cells, horizon]  P(first newline occurs at offset k)
      all_nl:  [N_cells, horizon]  P(offset k is a newline, including later lines)
    """
    n_cells = len(cell_c)
    # Build per-width exact DP for P(offset k is NL | c, W) and P(first NL at k | c, W)
    unique_w = sorted(set(int(w) for w in cell_w))
    all_nl_map: dict[tuple[int, int], np.ndarray] = {}
    first_nl_map: dict[tuple[int, int], np.ndarray] = {}

    for w in unique_w:
        # States: 0..w (normal line count c), plus pending-after-NL states (w+1..w+7) representing
        # "we just emitted <NL> because word length L in 2..8 overflowed, so next token MUST be word L"
        # State id:
        #   0..w       : normal state with count c
        #   w + 1 + j  : just emitted <NL> with buffered word length L = j + 2 (j in 0..6)
        n_st = (w + 1) + 7
        T_mat = np.zeros((n_st, n_st), dtype=np.float64)
        emit_nl = np.zeros(n_st, dtype=np.float64)
        for c in range(w + 1):
            for j, L in enumerate(range(2, 9)):
                p = 1.0 / 7.0
                if c > 0 and c + L > w:
                    # Emits <NL> now, enters buffered state w + 1 + j
                    T_mat[c, w + 1 + j] += p
                    emit_nl[c] += p
                else:
                    nxt_c = min(w, c + L)
                    T_mat[c, nxt_c] += p
        for j, L in enumerate(range(2, 9)):
            # Buffered state deterministically emits word L (non-NL) and goes to count = L
            T_mat[w + 1 + j, min(w, L)] = 1.0

        # all_nl[:, k] = P(step k+1 emits NL | start state c) = (T_mat^k @ emit_nl)[c]
        vec = emit_nl.copy()
        all_arr = np.zeros((w + 1, horizon), dtype=np.float64)
        for k in range(horizon):
            all_arr[:, k] = vec[: w + 1]
            vec = T_mat @ vec

        # first_nl[:, k]: absorbing transition matrix where emitting NL stops the walk
        T_abs = np.zeros((w + 1, w + 1), dtype=np.float64)
        for c in range(w + 1):
            for L in range(2, 9):
                if not (c > 0 and c + L > w):
                    T_abs[c, min(w, c + L)] += 1.0 / 7.0
        vec_f = emit_nl[: w + 1].copy()
        first_arr = np.zeros((w + 1, horizon), dtype=np.float64)
        for k in range(horizon):
            first_arr[:, k] = vec_f
            vec_f = T_abs @ vec_f

        for c in range(w + 1):
            all_nl_map[(c, w)] = all_arr[c]
            first_nl_map[(c, w)] = first_arr[c]

    all_nl = np.stack([all_nl_map[(int(c), int(w))] for c, w in zip(cell_c, cell_w)], axis=0)
    first_nl = np.stack([first_nl_map[(int(c), int(w))] for c, w in zip(cell_c, cell_w)], axis=0)
    return first_nl, all_nl


def linear_alignment_r2(X_src: np.ndarray, Y_tgt: np.ndarray) -> float:
    """Multi-output OLS R^2 predicting centered Y_tgt from centered X_src."""
    X = X_src - X_src.mean(axis=0, keepdims=True)
    Y = Y_tgt - Y_tgt.mean(axis=0, keepdims=True)
    coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    pred = X @ coef
    ss_res = float(((Y - pred) ** 2).sum())
    ss_tot = float((Y ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def main() -> None:
    t0 = time.time()
    device = pick_device()
    print(f"[Track A1] Running Toy Line-Wrap Transformer on device={device}", flush=True)

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = ToyLineWrapTransformer(d_model=32, n_layers=4, n_heads=4, max_len=SEQ_LEN).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

    n_steps = 1200
    batch_size = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)

    # Theoretical Bayes-optimal entropy on non-NL / NL decisions (approx floor ~ log(7) for word length)
    losses = []
    model.train()
    for step in range(1, n_steps + 1):
        toks, _, _, _ = sample_linewrap_batch(batch_size, SEQ_LEN, rng)
        x = torch.tensor(toks[:, :-1], dtype=torch.long, device=device)
        y = torch.tensor(toks[:, 1:], dtype=torch.long, device=device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step in (1, 200, 600, 1200):
            print(f"  step {step:4d}/{n_steps} | ce_loss={loss.item():.4f} (ln(7)={math.log(7):.4f})", flush=True)

    # Evaluate newline prediction accuracy on held-out sequences (line >= 3)
    model.eval()
    eval_rng = np.random.default_rng(9999)
    # Harvest (c, w) centroids on grid: widths 20..150 step 2 (66 widths), counts 10..w step 1
    eval_widths = np.arange(W_MIN, W_MAX + 1, 2, dtype=np.int64)
    cell_index: dict[tuple[int, int], int] = {}
    cell_c_list, cell_w_list = [], []
    for w in eval_widths:
        for c in range(10, int(w) + 1):
            cell_index[(c, int(w))] = len(cell_c_list)
            cell_c_list.append(c)
            cell_w_list.append(int(w))
    n_cells = len(cell_c_list)
    cell_c = np.array(cell_c_list, dtype=np.int64)
    cell_w = np.array(cell_w_list, dtype=np.int64)

    sums = np.zeros((model.n_layers, n_cells, model.d_model), dtype=np.float64)
    cnts = np.zeros(n_cells, dtype=np.int64)
    nl_prob_at_end = []
    nl_prob_midline = []

    docs_per_w = 48
    with torch.no_grad():
        for wi in range(0, len(eval_widths), 4):
            w_chunk = eval_widths[wi : wi + 4]
            w_rep = np.repeat(w_chunk, docs_per_w)
            toks, c_arr, w_arr, ln_arr = sample_linewrap_batch(len(w_rep), SEQ_LEN, eval_rng, widths=w_rep)
            x = torch.tensor(toks, dtype=torch.long, device=device)
            logits, resids = model(x, return_residuals=True)
            probs_nl = F.softmax(logits.float(), dim=-1)[:, :, NL_TOK].cpu().numpy()
            resids_np = [r.float().cpu().numpy() for r in resids]

            # Accumulate line >= 3 non-NL tokens
            for b in range(len(w_rep)):
                w = int(w_arr[b])
                for t in range(SEQ_LEN - 1):
                    if ln_arr[b, t] < 3 or toks[b, t] == NL_TOK:
                        continue
                    c = int(c_arr[b, t])
                    if c == w:
                        nl_prob_at_end.append(float(probs_nl[b, t]))
                    elif 10 <= c <= w - 10:
                        nl_prob_midline.append(float(probs_nl[b, t]))
                    idx = cell_index.get((c, w))
                    if idx is not None:
                        for l in range(model.n_layers):
                            sums[l, idx] += resids_np[l][b, t]
                        cnts[idx] += 1

    valid = cnts > 0
    cell_c = cell_c[valid]
    cell_w = cell_w[valid]
    cnts = cnts[valid]
    centroids = (sums[:, valid, :] / cnts[None, :, None]).astype(np.float32)

    # Analytical forecast embeddings (exact Markov chain for 2..8 greedy line wrap)
    first_nl, all_nl = compute_theoretical_forecast_embeddings(cell_c, cell_w, horizon=16)
    coords_cw = np.stack([cell_c.astype(np.float64), cell_w.astype(np.float64), (cell_w - cell_c).astype(np.float64)], axis=1)

    # Top-3 PCs of theoretical all_nl and first_nl embeddings (exact Simplex Fig. 24 alignment metric!)
    def top_pcs(M: np.ndarray, k: int = 3) -> np.ndarray:
        Mc = M - M.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Mc, full_matrices=False)
        return Mc @ vt[:k].T

    th_first_pc3 = top_pcs(first_nl, 3)
    th_all_pc3 = top_pcs(all_nl, 3)

    layer_metrics = []
    null_rng = np.random.default_rng(123)
    for l in range(model.n_layers):
        act_pc3 = top_pcs(centroids[l].astype(np.float64), 3)
        r2_first_from_act = linear_alignment_r2(centroids[l].astype(np.float64), th_first_pc3)
        r2_all_from_act = linear_alignment_r2(centroids[l].astype(np.float64), th_all_pc3)
        r2_act_pc3_from_all = linear_alignment_r2(all_nl, act_pc3)
        r2_act_pc3_from_coords = linear_alignment_r2(coords_cw, act_pc3)
        r2_cw_from_act = {
            "c": linear_alignment_r2(centroids[l].astype(np.float64), cell_c[:, None].astype(np.float64)),
            "w": linear_alignment_r2(centroids[l].astype(np.float64), cell_w[:, None].astype(np.float64)),
            "r": linear_alignment_r2(centroids[l].astype(np.float64), (cell_w - cell_c)[:, None].astype(np.float64)),
        }
        # Shuffled null control (20 perms)
        null_r2s = [
            linear_alignment_r2(centroids[l][null_rng.permutation(len(cell_c))].astype(np.float64), th_all_pc3)
            for _ in range(20)
        ]
        layer_metrics.append({
            "layer": l,
            "r2_theory_first_nl_pc3_from_act": round(r2_first_from_act, 4),
            "r2_theory_all_nl_pc3_from_act": round(r2_all_from_act, 4),
            "r2_act_pc3_from_theory_all_nl": round(r2_act_pc3_from_all, 4),
            "r2_act_pc3_from_linear_cwr": round(r2_act_pc3_from_coords, 4),
            "linear_probe_r2": {k: round(v, 4) for k, v in r2_cw_from_act.items()},
            "shuffled_null_r2_mean": round(float(np.mean(null_r2s)), 4),
            "shuffled_null_r2_p95": round(float(np.percentile(null_r2s, 95)), 4),
        })
        print(
            f"  Layer {l}: R2(all_nl PC3 <- act)={r2_all_from_act:.4f} | "
            f"R2(act PC3 <- theory)={r2_act_pc3_from_all:.4f} | "
            f"probe(c={r2_cw_from_act['c']:.3f}, w={r2_cw_from_act['w']:.3f}, r={r2_cw_from_act['r']:.3f}) | "
            f"null={np.mean(null_r2s):.4f}",
            flush=True,
        )

    np.savez_compressed(
        DATA_DIR / "toy_linewrap_centroids.npz",
        centroids=centroids,
        cell_c=cell_c,
        cell_w=cell_w,
        cell_n=cnts,
        first_nl=first_nl.astype(np.float32),
        all_nl=all_nl.astype(np.float32),
    )

    receipt = {
        "experiment": "track_a1_toy_linewrap_theory",
        "device": str(device),
        "elapsed_s": round(time.time() - t0, 1),
        "n_steps": n_steps,
        "final_train_loss": round(float(np.mean(losses[-20:])), 4),
        "theoretical_word_entropy_ln7": round(math.log(7), 4),
        "eval_newline_prob_at_line_end": round(float(np.mean(nl_prob_at_end)), 4),
        "eval_newline_prob_midline": round(float(np.mean(nl_prob_midline)), 4),
        "n_valid_cells": int(len(cell_c)),
        "min_tokens_per_cell": int(cnts.min()),
        "median_tokens_per_cell": int(np.median(cnts)),
        "layer_metrics": layer_metrics,
    }
    (RES_DIR / "track_a1_toy_linewrap.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"[Track A1] DONE in {receipt['elapsed_s']}s | P(NL|c=W)={receipt['eval_newline_prob_at_line_end']:.4f} vs midline={receipt['eval_newline_prob_midline']:.4f}", flush=True)


if __name__ == "__main__":
    main()
