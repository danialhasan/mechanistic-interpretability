#!/usr/bin/env python3
"""Track B: Live-GPU Replication of Simplex Character-Count Feature Manifolds on Qwen/Qwen3-8B-Base.

Implements all 4 live-silicon phases under the AI Science Protocol (v2.0):
  Phase 0: Cold Instrument Audit (_require_real_cuda, 0.000000 identity hook parity, planted canary)
  Phase 1: Prose Character-Count Manifold (c = 10..150 on wrapped Project Gutenberg, all 36 layers)
  Phase 2: Hexadecimal Periodic Manifold (hex, digits, prose; c = 12..75 exact N=64 FFT bins;
           normalized Fourier power layer x period + shuffled-count null controls + period-4/8 planes)
  Phase 3: Protected Causal Plane Ablation (width=48 hex docs; prose-PC-protected planes4, plane_p4,
           bands12 vs off-band controls & top-50 token-PC random subspaces)
  Phase 4: Joint 2D (Count x Line-Width) Rainbow Sheet across all 36 layers + alignment to
           analytical predictive-generator embeddings (saves compact PCA + top-16 PCs for 3D video)

Usage (on Colab CUDA VM):
  python3 -u track_b_qwen3_manifolds.py --out-dir /content/out_qwen3
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import string
import textwrap
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B-Base"


def _require_real_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("FAIL-CLOSED: Real CUDA GPU required; refusing CPU fallback.")
    return torch.device("cuda:0")


def log(msg: str) -> None:
    print(f"[track_b {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def orth(V: np.ndarray) -> np.ndarray:
    """Orthonormalize rows of V (k, d) via QR."""
    q, _ = np.linalg.qr(V.T)
    return q.T


def remove_subspace(V: np.ndarray, S: np.ndarray) -> tuple[np.ndarray, float]:
    """Project row-span of S out of row-span of V and re-orthonormalize."""
    R = V - (V @ S.T) @ S
    e_before = float((V ** 2).sum())
    e_after = float((R ** 2).sum())
    return orth(R), e_after / max(e_before, 1e-12)


def linear_r2(X_src: np.ndarray, Y_tgt: np.ndarray) -> float:
    X = X_src - X_src.mean(axis=0, keepdims=True)
    Y = Y_tgt - Y_tgt.mean(axis=0, keepdims=True)
    coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    pred = X @ coef
    return float(1.0 - ((Y - pred) ** 2).sum() / max(float((Y ** 2).sum()), 1e-12))


def compute_fourier_stats(mean_acts: np.ndarray, seed: int = 0, n_perm: int = 100) -> dict[str, Any]:
    """Exact Simplex Fourier normalization: center across counts, divide by Frobenius norm, rfft."""
    # mean_acts: (n_layers, N, d_model), N=64
    X = mean_acts.astype(np.float64)
    Xc = X - X.mean(axis=1, keepdims=True)
    F_raw = np.fft.rfft(Xc, axis=1)
    power_raw = (np.abs(F_raw) ** 2).sum(axis=2)
    frob = np.sqrt((Xc ** 2).sum(axis=(1, 2)))
    Xn = Xc / np.where(frob > 0, frob, 1.0)[:, None, None]
    F_norm = np.fft.rfft(Xn, axis=1)
    power_norm = (np.abs(F_norm) ** 2).sum(axis=2)
    freqs = np.fft.rfftfreq(X.shape[1], d=1.0)

    # Shuffled-count null on peak layer for k=16 (period 4) and k=8 (period 8)
    rng = np.random.default_rng(seed)
    n_layers, N, _ = X.shape
    peak_l_p4 = int(np.argmax(power_norm[:, 16]))
    peak_l_p8 = int(np.argmax(power_norm[:, 8]))
    null_p4, null_p8 = [], []
    for _ in range(n_perm):
        perm = rng.permutation(N)
        Yp4 = Xn[peak_l_p4, perm, :]
        Yp8 = Xn[peak_l_p8, perm, :]
        null_p4.append(float((np.abs(np.fft.rfft(Yp4, axis=0)[16]) ** 2).sum()))
        null_p8.append(float((np.abs(np.fft.rfft(Yp8, axis=0)[8]) ** 2).sum()))

    return {
        "freqs": freqs,
        "power_raw": power_raw,
        "power_norm": power_norm,
        "frobenius": frob,
        "F_norm": F_norm,
        "peak_layer_p4": peak_l_p4,
        "peak_power_p4": float(power_norm[peak_l_p4, 16]),
        "peak_layer_p8": peak_l_p8,
        "peak_power_p8": float(power_norm[peak_l_p8, 8]),
        "peak_layer_p2": int(np.argmax(power_norm[:, 32])),
        "peak_power_p2": float(power_norm[:, 32].max()),
        "null_p4_mean": float(np.mean(null_p4)),
        "null_p4_p99": float(np.percentile(null_p4, 99)),
        "null_p8_mean": float(np.mean(null_p8)),
        "null_p8_p99": float(np.percentile(null_p8, 99)),
    }


def extract_dft_plane_2d(mean_acts_layer: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Project centered centroids onto the orthonormal 2D DFT plane at frequency k."""
    Xc = mean_acts_layer.astype(np.float64) - mean_acts_layer.astype(np.float64).mean(axis=0, keepdims=True)
    fk = np.fft.rfft(Xc, axis=0)[k]
    basis = orth(np.stack([fk.real, fk.imag], axis=0))  # (2, d_model)
    proj = Xc @ basis.T  # (N, 2)
    return proj, basis


def load_gutenberg_paragraphs() -> list[str]:
    log("Loading agentlans/project-gutenberg-top100 (en, train)...")
    ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
    paras = [row["text"] for row in ds if len(row["text"].split()) > 50]
    random.seed(0)
    random.shuffle(paras)
    log(f"Loaded {len(paras)} Gutenberg paragraphs (>50 words)")
    return paras


def make_char_count_docs(
    corpus: str,
    widths: list[int],
    seqs_per_width: int,
    paragraphs: list[str] | None = None,
) -> list[tuple[int, str]]:
    """Build seeded (width, doc_text) pairs matching Simplex's exact corpus generators."""
    docs: list[tuple[int, str]] = []
    if corpus in ("hex", "digits"):
        charsets = {
            "hex": ("0123456789abcdef", "0123456789ABCDEF"),
            "digits": ("0123456789", "0123456789"),
        }[corpus]
        rng = random.Random(0)
        for w in widths:
            for _ in range(seqs_per_width):
                chars = rng.choice(charsets)
                lines = ["".join(rng.choice(chars) for _ in range(w)) for _ in range(30)]
                docs.append((w, "\n".join(lines) + "\n"))
    elif corpus == "prose":
        assert paragraphs is not None
        rng = random.Random(0)
        max_wlen = [max(len(wd) for wd in p.split()) for p in paragraphs]
        plens = [len(p) for p in paragraphs]
        order = list(range(len(paragraphs)))
        for w in widths:
            rng.shuffle(order)
            n = 0
            for idx in order:
                if max_wlen[idx] > w or plens[idx] < 10 * w // 2:
                    continue
                lines = textwrap.wrap(paragraphs[idx], width=w)
                if len(lines) >= 10:
                    docs.append((w, "\n".join(lines[:35]) + "\n"))
                    n += 1
                    if n >= seqs_per_width:
                        break
    return docs


def tokenize_and_walk(
    tokenizer,
    newline_token_ids: set[int],
    decode_cache: dict[int, str],
    doc_text: str,
    min_count: int,
    max_count: int,
    seq_len: int = 1024,
) -> tuple[list[int], list[int], list[int]]:
    """Return (token_ids, valid_positions, char_counts_at_positions) from line 4 onward."""
    tids = tokenizer.encode(doc_text, add_special_tokens=False)[:seq_len]
    nl_pos = [i for i, tid in enumerate(tids) if tid in newline_token_ids]
    if len(nl_pos) < 3:
        return tids, [], []
    positions, counts = [], []
    cc = 0
    for i in range(nl_pos[2], len(tids)):
        tid = tids[i]
        s = decode_cache.get(tid)
        if s is None:
            s = tokenizer.decode([tid])
            decode_cache[tid] = s
        if "\n" in s:
            cc = len(s.rsplit("\n", 1)[1])
        else:
            cc += len(s)
            if min_count <= cc <= max_count:
                positions.append(i)
                counts.append(cc)
    return tids, positions, counts


def harvest_batched_1d(
    model,
    layers,
    tokenizer,
    newline_token_ids: set[int],
    decode_cache: dict[int, str],
    docs: list[tuple[int, str]],
    min_count: int,
    max_count: int,
    device: torch.device,
    batch_size: int = 8,
    seq_len: int = 1024,
    label: str = "",
) -> tuple[np.ndarray, np.ndarray]:
    """Harvest per-layer 1D character-count centroids using right-padded mini-batches with attention_mask."""
    n_layers = len(layers)
    d_model = model.config.hidden_size
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    prepared = []
    for _, txt in docs:
        tids, pos, cnts = tokenize_and_walk(tokenizer, newline_token_ids, decode_cache, txt, min_count, max_count, seq_len=seq_len)
        if pos:
            prepared.append((tids, pos, cnts))
    # Sort by length so padding waste is tiny!
    prepared.sort(key=lambda x: len(x[0]))
    log(f"  [{label}] {len(prepared)} valid docs, harvesting in batches of {batch_size}...")

    layer_acts: list[torch.Tensor | None] = [None] * n_layers
    hooks = []
    for li, lyr in enumerate(layers):
        def _mk(i):
            def _fn(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                layer_acts[i] = h.detach()
            return _fn
        hooks.append(lyr.register_forward_hook(_mk(li)))

    sums_t = torch.zeros((n_layers, max_count + 1, d_model), dtype=torch.float32, device=device)
    counts_arr = np.zeros(max_count + 1, dtype=np.int64)

    t0 = time.time()
    try:
        with torch.inference_mode():
            for b0 in range(0, len(prepared), batch_size):
                chunk = prepared[b0 : b0 + batch_size]
                max_t = max(len(x[0]) for x in chunk)
                inp = torch.full((len(chunk), max_t), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(chunk), max_t), dtype=torch.long, device=device)
                flat_pos = []
                flat_cnt = []
                for bi, (tids, pos, cnts) in enumerate(chunk):
                    L = len(tids)
                    inp[bi, :L] = torch.tensor(tids, dtype=torch.long, device=device)
                    attn[bi, :L] = 1
                    base = bi * max_t
                    flat_pos.extend(base + p for p in pos)
                    flat_cnt.extend(cnts)

                model(input_ids=inp, attention_mask=attn, use_cache=False)
                pos_t = torch.tensor(flat_pos, dtype=torch.long, device=device)
                cnt_t = torch.tensor(flat_cnt, dtype=torch.long, device=device)
                for li in range(n_layers):
                    flat = layer_acts[li].reshape(-1, d_model)
                    sums_t[li].index_add_(0, cnt_t, flat[pos_t].float())
                    layer_acts[li] = None
                np.add.at(counts_arr, flat_cnt, 1)

                if (b0 // batch_size) % 40 == 0 and b0 > 0:
                    log(f"    [{label}] {b0}/{len(prepared)} docs ({time.time()-t0:.1f}s)")
    finally:
        for h in hooks:
            h.remove()

    counts_slice = counts_arr[min_count : max_count + 1]
    assert counts_slice.min() > 0, f"[{label}] empty count bins: {np.where(counts_slice == 0)[0] + min_count}"
    means = (sums_t[:, min_count : max_count + 1].double().cpu().numpy() / counts_slice[None, :, None]).astype(np.float32)
    log(f"  [{label}] done in {time.time()-t0:.1f}s | min_samples={int(counts_slice.min())}, median={int(np.median(counts_slice))}")
    return means, counts_slice


def run_cold_instrument_audit(model, layers, tokenizer, newline_token_ids: set[int], device: torch.device) -> dict[str, Any]:
    log("=== PHASE 0: Cold Instrument Audit ===")
    rng = random.Random(11)
    sample_doc = "".join("".join(rng.choice("0123456789abcdef") for _ in range(48)) + "\n" for _ in range(8))
    tids = tokenizer.encode(sample_doc, add_special_tokens=False)
    inp = torch.tensor([tids], dtype=torch.long, device=device)

    with torch.inference_mode():
        ref_logits = model(input_ids=inp, use_cache=False).logits.float()

        # 1. Identity hook parity (alpha=0.0 projection hook + recorder hook)
        captured = {}
        hooks = []
        for li, lyr in enumerate(layers):
            def _mk(i):
                def _fn(mod, ins, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured[i] = h.detach()
                    # Zero-op ablation check (alpha = 0.0)
                    return out
                return _fn
            hooks.append(lyr.register_forward_hook(_mk(li)))
        try:
            hooked_logits = model(input_ids=inp, use_cache=False).logits.float()
        finally:
            for h in hooks:
                h.remove()
        max_logit_err = float((ref_logits - hooked_logits).abs().max().item())

        # 2. Batched right-padding invariance check (batch_size=2 with different lengths)
        tids_short = tids[: len(tids) // 2]
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        binp = torch.full((2, len(tids)), pad_id, dtype=torch.long, device=device)
        battn = torch.zeros((2, len(tids)), dtype=torch.long, device=device)
        binp[0, : len(tids)] = torch.tensor(tids, dtype=torch.long, device=device)
        battn[0, : len(tids)] = 1
        binp[1, : len(tids_short)] = torch.tensor(tids_short, dtype=torch.long, device=device)
        battn[1, : len(tids_short)] = 1
        ref_short = model(input_ids=torch.tensor([tids_short], dtype=torch.long, device=device), use_cache=False).logits.float()
        batched_out = model(input_ids=binp, attention_mask=battn, use_cache=False).logits.float()
        batch_max_err = float((ref_short - batched_out[1:2, : len(tids_short)]).abs().max().item())

        # 3. Planted canary check (zero residual stream at layers 10..20 -> must alter newline prob sharply!)
        nl_t = torch.tensor(sorted(newline_token_ids), dtype=torch.long, device=device)
        ref_pnl = float(F.softmax(ref_logits[0], dim=-1)[:, nl_t].sum(dim=-1).mean().item())
        canary_hooks = []
        for li in range(10, 21):
            def _zero(mod, ins, out):
                if isinstance(out, tuple):
                    return (torch.zeros_like(out[0]),) + out[1:]
                return torch.zeros_like(out)
            canary_hooks.append(layers[li].register_forward_hook(_zero))
        try:
            can_logits = model(input_ids=inp, use_cache=False).logits.float()
        finally:
            for h in canary_hooks:
                h.remove()
        can_pnl = float(F.softmax(can_logits[0], dim=-1)[:, nl_t].sum(dim=-1).mean().item())
        canary_kl = float(F.kl_div(F.log_softmax(can_logits[0], dim=-1), F.softmax(ref_logits[0], dim=-1), reduction="batchmean").item())

    audit = {
        "identity_max_logit_err": max_logit_err,
        "identity_passed": max_logit_err == 0.0,
        "batched_padding_max_logit_err": round(batch_max_err, 6),
        "batched_padding_passed": batch_max_err < 0.25,
        "canary_ref_mean_pnl": round(ref_pnl, 6),
        "canary_zeroed_mean_pnl": round(can_pnl, 6),
        "canary_kl": round(canary_kl, 4),
        "canary_detected": canary_kl > 1.0,
        "layers_captured": len(captured),
    }
    log(f"Cold Audit: {json.dumps(audit)}")
    assert audit["identity_passed"], f"Identity hook parity failed: {max_logit_err}"
    assert audit["canary_detected"], f"Planted canary failed: kl={canary_kl}"
    return audit


def run_causal_plane_ablation(
    model,
    layers,
    tokenizer,
    newline_token_ids: set[int],
    hex_centroids: np.ndarray,
    prose_centroids: np.ndarray,
    paragraphs: list[str],
    device: torch.device,
    width: int = 48,
    n_docs: int = 40,
    n_lines: int = 30,
) -> dict[str, Any]:
    """Simplex-exact protected causal plane ablation on width-48 hex docs."""
    log(f"=== PHASE 3: Protected Causal Plane Ablation (W={width}, {n_docs} hex docs) ===")
    t0 = time.time()
    n_layers, _, d_model = hex_centroids.shape
    # Proportional active layer band (layers 6..31 of 36, matching 6..36 of 42 in Gemma-2-9B)
    active_layers = list(range(6, min(n_layers - 4, 32)))
    nl_ids_t = torch.tensor(sorted(newline_token_ids), dtype=torch.long, device=device)

    random.seed(11)
    docs = [
        "".join("".join(random.choice("0123456789abcdef") for _ in range(width)) + "\n" for _ in range(n_lines))
        for _ in range(n_docs)
    ]
    decode_cache: dict[int, str] = {}
    parsed_docs = []
    for doc in docs:
        tids = tokenizer.encode(doc, add_special_tokens=False)
        S = len(tids)
        char_offset_at, off, is_nl = [], 0, []
        for tid in tids:
            char_offset_at.append(off)
            s = decode_cache.get(tid)
            if s is None:
                s = tokenizer.decode([tid])
                decode_cache[tid] = s
            is_nl.append(tid in newline_token_ids)
            off = len(s.rsplit("\n", 1)[1]) if "\n" in s else off + len(s)
        cur_count = np.array(char_offset_at[1:] + [off], dtype=np.int64)
        is_nl_arr = np.array(is_nl, dtype=bool)
        nl_pos = np.flatnonzero(is_nl_arr)
        valid = (~is_nl_arr) & (np.arange(S) > nl_pos[1])
        parsed_docs.append((tids, cur_count, valid))

    hex_mean = {L: hex_centroids[L].mean(axis=0).astype(np.float64) for L in active_layers}
    mean_t = {L: torch.tensor(hex_mean[L], dtype=torch.float32, device=device) for L in active_layers}

    # Phase 3A: Clean covariance pass + clean baseline P(newline) curve
    C = {L: torch.zeros((d_model, d_model), dtype=torch.float32, device=device) for L in active_layers}
    clean_by_c: dict[int, list[float]] = {c: [] for c in range(1, width + 1)}
    acts_buf: dict[int, torch.Tensor] = {}
    hooks = []
    for L in active_layers:
        def _mk(l):
            def _fn(mod, inp, out):
                acts_buf[l] = (out[0] if isinstance(out, tuple) else out).detach()
            return _fn
        hooks.append(layers[L].register_forward_hook(_mk(L)))

    try:
        with torch.inference_mode():
            for tids, cur_count, valid in parsed_docs:
                inp = torch.tensor([tids], dtype=torch.long, device=device)
                logits = model(input_ids=inp, use_cache=False).logits[0]
                probs_nl = F.softmax(logits.float(), dim=-1)[:, nl_ids_t].sum(dim=-1).cpu().numpy()
                v_idx = np.flatnonzero(valid)
                for idx in v_idx:
                    c = int(cur_count[idx])
                    if 1 <= c <= width:
                        clean_by_c[c].append(float(probs_nl[idx]))
                idx_t = torch.tensor(v_idx, dtype=torch.long, device=device)
                for L in active_layers:
                    hc = acts_buf[L].reshape(-1, d_model)[idx_t].float() - mean_t[L]
                    C[L] += hc.T @ hc
                acts_buf.clear()
    finally:
        for h in hooks:
            h.remove()

    C_np = {L: C[L].double().cpu().numpy() for L in active_layers}
    del C
    torch.cuda.empty_cache()

    # Build orthonormal prose-protected subspaces & interleaved random controls
    rng = np.random.default_rng(0)
    SETS = {
        "plane_p4": [16],                      # pure period-4 diamond (2D)
        "planes4": [8, 16],                    # period-8 + period-4 planes (4D)
        "bands12": [7, 8, 9, 15, 16, 17],      # period-8 + period-4 frequency bands (12D)
        "offA12_orth": [10, 11, 12, 19, 20, 21],
        "offB12_orth": [5, 6, 10, 11, 13, 14],
    }
    RANDOM_CONDS = {"tokpc2_0": 2, "tokpc4_0": 4, "tokpc4_1": 4, "tokpc12_0": 12, "iso4_0": 4}
    cond_bases: dict[str, dict[int, torch.Tensor]] = {k: {} for k in list(SETS) + list(RANDOM_CONDS)}
    energy_share: dict[str, list[float]] = {k: [] for k in cond_bases}

    for L in active_layers:
        # Top-10 prose PCs to protect
        P = prose_centroids[L].astype(np.float64)
        Pc = P - P.mean(axis=0, keepdims=True)
        _, _, vt_p = np.linalg.svd(Pc, full_matrices=False)
        S_prose = vt_p[:10]

        # Hex DFT components
        H = hex_centroids[L].astype(np.float64)
        Hc = H - H.mean(axis=0, keepdims=True)
        F_hex = np.fft.rfft(Hc, axis=0)

        def _span(ks):
            rows = []
            for k in ks:
                rows.append(F_hex[k].real)
                rows.append(F_hex[k].imag)
            return orth(np.stack(rows, axis=0))

        V_p4, _ = remove_subspace(_span([16]), S_prose)
        V_pl4, _ = remove_subspace(_span([8, 16]), S_prose)
        V_b12, _ = remove_subspace(_span([7, 8, 9, 15, 16, 17]), S_prose)
        S_pb = orth(np.vstack([S_prose, V_b12]))
        V_offA, _ = remove_subspace(_span(SETS["offA12_orth"]), S_pb)
        V_offB, _ = remove_subspace(_span(SETS["offB12_orth"]), S_pb)

        # Top-50 token PCs for realistic energy-matched random subspaces
        eigvals, eigvecs = np.linalg.eigh(C_np[L])
        top50 = eigvecs[:, -50:].T  # (50, d_model)
        tr_C = max(float(np.trace(C_np[L])), 1e-12)

        built = {
            "plane_p4": V_p4,
            "planes4": V_pl4,
            "bands12": V_b12,
            "offA12_orth": V_offA,
            "offB12_orth": V_offB,
        }
        for rname, dim in RANDOM_CONDS.items():
            if rname.startswith("tokpc"):
                G = rng.standard_normal((dim, 50)) @ top50
            else:
                G = rng.standard_normal((dim, d_model))
            V_r, _ = remove_subspace(orth(G), S_pb)
            built[rname] = V_r

        for cname, V in built.items():
            energy_share[cname].append(float(np.trace(V @ C_np[L] @ V.T) / tr_C))
            cond_bases[cname][L] = torch.tensor(V, dtype=torch.float32, device=device)

    # Phase 3B: Run each ablation condition
    curves: dict[str, Any] = {
        "clean": {
            "p_nl_by_count": {str(c): round(float(np.mean(vs)), 5) for c, vs in clean_by_c.items() if vs},
            "end_of_line_c48": round(float(np.mean(clean_by_c[width])), 5),
            "c47": round(float(np.mean(clean_by_c[width - 1])), 5),
            "midline_mean": round(float(np.mean([v for c in range(10, width - 4) for v in clean_by_c[c]])), 5),
            "energy_share_mean": 0.0,
        }
    }
    log(f"  clean      | P(NL|c={width})={curves['clean']['end_of_line_c48']:.4f} | c={width-1}:{curves['clean']['c47']:.4f}")

    for cname, bases in cond_bases.items():
        by_c: dict[int, list[float]] = {c: [] for c in range(1, width + 1)}
        ab_hooks = []
        for L in active_layers:
            V_t = bases[L]       # (k, d_model)
            mu_t = mean_t[L]     # (d_model,)
            def _mk_ab(Vt, mut):
                def _fn(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    hf = h.float()
                    hc = hf - mut
                    proj = (hc @ Vt.T) @ Vt
                    h_new = (hf - proj).to(h.dtype)
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                return _fn
            ab_hooks.append(layers[L].register_forward_hook(_mk_ab(V_t, mu_t)))

        try:
            with torch.inference_mode():
                for tids, cur_count, valid in parsed_docs:
                    inp = torch.tensor([tids], dtype=torch.long, device=device)
                    logits = model(input_ids=inp, use_cache=False).logits[0]
                    probs_nl = F.softmax(logits.float(), dim=-1)[:, nl_ids_t].sum(dim=-1).cpu().numpy()
                    for idx in np.flatnonzero(valid):
                        c = int(cur_count[idx])
                        if 1 <= c <= width:
                            by_c[c].append(float(probs_nl[idx]))
        finally:
            for h in ab_hooks:
                h.remove()

        c48 = float(np.mean(by_c[width]))
        c47 = float(np.mean(by_c[width - 1]))
        mid = float(np.mean([v for c in range(10, width - 4) for v in by_c[c]]))
        es = float(np.mean(energy_share[cname]))
        curves[cname] = {
            "p_nl_by_count": {str(c): round(float(np.mean(vs)), 5) for c, vs in by_c.items() if vs},
            "end_of_line_c48": round(c48, 5),
            "c47": round(c47, 5),
            "midline_mean": round(mid, 5),
            "delta_c48_vs_clean": round(c48 - curves["clean"]["end_of_line_c48"], 5),
            "energy_share_mean": round(es, 6),
        }
        log(f"  {cname:12s} | P(NL|c={width})={c48:.4f} (delta={c48 - curves['clean']['end_of_line_c48']:+.4f}) | c47={c47:.4f} | energy={es:.4%}")

    # Phase 3C: Prose preservation control (20 wrapped prose docs at W=48, testing clean vs plane_p4/planes4/bands12)
    prose_ctrl_docs = []
    for para in paragraphs:
        if max(len(wd) for wd in para.split()) > width:
            continue
        plines = textwrap.wrap(para, width=width)
        if len(plines) >= 20:
            ptxt = "\n".join(plines[:25]) + "\n"
            tids = tokenizer.encode(ptxt, add_special_tokens=False)
            S = len(tids)
            is_nl = [tid in newline_token_ids for tid in tids]
            nl_p = [i for i, f in enumerate(is_nl) if f]
            if len(nl_p) >= 5:
                # Line-end token indices are positions right BEFORE each newline (after line 2)
                end_pos = [p - 1 for p in nl_p[2:] if p > 0 and not is_nl[p - 1]]
                prose_ctrl_docs.append((tids, end_pos))
                if len(prose_ctrl_docs) >= 20:
                    break

    prose_preservation: dict[str, Any] = {}
    for cname in ("clean", "plane_p4", "planes4", "bands12"):
        ab_hooks = []
        if cname != "clean":
            bases = cond_bases[cname]
            for L in active_layers:
                V_t = bases[L]
                mu_t = mean_t[L]
                def _mk_ab_p(Vt, mut):
                    def _fn(mod, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        hf = h.float()
                        proj = ((hf - mut) @ Vt.T) @ Vt
                        h_new = (hf - proj).to(h.dtype)
                        return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                    return _fn
                ab_hooks.append(layers[L].register_forward_hook(_mk_ab_p(V_t, mu_t)))
        end_probs = []
        try:
            with torch.inference_mode():
                for tids, end_pos in prose_ctrl_docs:
                    inp = torch.tensor([tids], dtype=torch.long, device=device)
                    logits = model(input_ids=inp, use_cache=False).logits[0]
                    probs_nl = F.softmax(logits.float(), dim=-1)[:, nl_ids_t].sum(dim=-1).cpu().numpy()
                    for ep in end_pos:
                        end_probs.append(float(probs_nl[ep]))
        finally:
            for h in ab_hooks:
                h.remove()
        val = float(np.mean(end_probs)) if end_probs else 0.0
        prose_preservation[cname] = round(val, 5)
    log(f"  Prose preservation (W={width}, 20 docs, mean P(NL) at line ends): {prose_preservation}")

    log(f"Phase 3 causal ablation finished in {time.time()-t0:.1f}s")
    return {
        "width": width,
        "n_docs": n_docs,
        "active_layers": [active_layers[0], active_layers[-1]],
        "curves": curves,
        "prose_preservation_p_nl": prose_preservation,
    }


def harvest_joint_count_width(
    model,
    layers,
    tokenizer,
    newline_token_ids: set[int],
    decode_cache: dict[int, str],
    paragraphs: list[str],
    device: torch.device,
    width_step: int = 2,
    docs_per_width: int = 80,
    lines_per_doc: int = 25,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Harvest 2D (count x width) centroids across ALL layers and compute sign-aligned 3D PCA + theory R^2."""
    log(f"=== PHASE 4: Joint 2D (Count x Width) Rainbow Sheet (widths 20..160 step {width_step}, {docs_per_width} docs/w) ===")
    t0 = time.time()
    widths = list(range(20, 161, width_step))
    min_c, max_c = 10, 150
    cell_index: dict[tuple[int, int], int] = {}
    cell_counts, cell_widths = [], []
    for w in widths:
        for c in range(min_c, min(w, max_c) + 1):
            cell_index[(c, w)] = len(cell_counts)
            cell_counts.append(c)
            cell_widths.append(w)
    n_cells = len(cell_counts)
    log(f"  Grid: {len(widths)} widths, {n_cells} joint (count, width) cells")

    # Pass 1: CPU wrap + tokenize (shuffled paragraph order per width to prevent paragraph-identity confounding)
    max_wlen = [max(len(wd) for wd in p.split()) for p in paragraphs]
    order = list(range(len(paragraphs)))
    rng_w = random.Random(7)
    docs_prep = []
    for w in widths:
        rng_w.shuffle(order)
        n_d = 0
        for p_idx in order:
            para = paragraphs[p_idx]
            if max_wlen[p_idx] > w:
                continue
            lines = textwrap.wrap(para, width=w)
            if len(lines) < lines_per_doc:
                continue
            raw_doc = "\n".join(lines[:lines_per_doc]) + "\n"
            tids, pos, cnts = tokenize_and_walk(tokenizer, newline_token_ids, decode_cache, raw_doc, min_c, min(w, max_c), seq_len=1024)
            if pos:
                cells = [cell_index[(c, w)] for c in cnts]
                docs_prep.append((tids, pos, cells))
                n_d += 1
                if n_d >= docs_per_width:
                    break
    docs_prep.sort(key=lambda x: len(x[0]))
    log(f"  Prepared {len(docs_prep)} wrapped prose documents in {time.time()-t0:.1f}s")

    # Pass 2: GPU batched forward pass (store 3.4GB accumulator on CPU if VRAM < 36 GB to avoid L4 OOM)
    n_layers = len(layers)
    d_model = model.config.hidden_size
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    vram_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
    acc_dev = device if vram_gb >= 36.0 else torch.device("cpu")
    cell_sums = torch.zeros((n_layers, n_cells, d_model), dtype=torch.float32, device=acc_dev)
    cell_n = np.zeros(n_cells, dtype=np.int64)
    layer_acts: list[torch.Tensor | None] = [None] * n_layers
    hooks = []
    for li, lyr in enumerate(layers):
        def _mk(i):
            def _fn(mod, inp, out):
                layer_acts[i] = (out[0] if isinstance(out, tuple) else out).detach()
            return _fn
        hooks.append(lyr.register_forward_hook(_mk(li)))

    t_gpu = time.time()
    try:
        with torch.inference_mode():
            for b0 in range(0, len(docs_prep), batch_size):
                chunk = docs_prep[b0 : b0 + batch_size]
                max_t = max(len(x[0]) for x in chunk)
                inp = torch.full((len(chunk), max_t), pad_id, dtype=torch.long, device=device)
                attn = torch.zeros((len(chunk), max_t), dtype=torch.long, device=device)
                flat_pos, flat_cells = [], []
                for bi, (tids, pos, cells) in enumerate(chunk):
                    L = len(tids)
                    inp[bi, :L] = torch.tensor(tids, dtype=torch.long, device=device)
                    attn[bi, :L] = 1
                    base = bi * max_t
                    flat_pos.extend(base + p for p in pos)
                    flat_cells.extend(cells)
                model(input_ids=inp, attention_mask=attn, use_cache=False)
                pos_t = torch.tensor(flat_pos, dtype=torch.long, device=device)
                cell_t = torch.tensor(flat_cells, dtype=torch.long, device=acc_dev)
                for li in range(n_layers):
                    flat = layer_acts[li].reshape(-1, d_model)
                    sel = flat[pos_t].float().to(acc_dev)
                    cell_sums[li].index_add_(0, cell_t, sel)
                    layer_acts[li] = None
                np.add.at(cell_n, flat_cells, 1)
                if (b0 // batch_size) % 100 == 0 and b0 > 0:
                    log(f"    [joint_cw] {b0}/{len(docs_prep)} docs ({time.time()-t_gpu:.1f}s)")
    finally:
        for h in hooks:
            h.remove()

    valid = cell_n > 0
    cell_c_arr = np.array(cell_counts, dtype=np.int32)[valid]
    cell_w_arr = np.array(cell_widths, dtype=np.int32)[valid]
    cell_n_arr = cell_n[valid]
    coords_cwr = np.stack([cell_c_arr.astype(np.float64), cell_w_arr.astype(np.float64), (cell_w_arr - cell_c_arr).astype(np.float64)], axis=1)

    # Per-layer SVD on GPU (super fast!) -> save top-16 PCs + sign-aligned 3D PCA coordinates
    pca3_all = np.zeros((n_layers, len(cell_c_arr), 3), dtype=np.float32)
    pca16_all = np.zeros((n_layers, len(cell_c_arr), 16), dtype=np.float32)
    var_ratios = np.zeros((n_layers, 16), dtype=np.float32)
    layer_r2s = []
    prev_p3 = None
    cnt_t = torch.tensor(cell_n_arr, dtype=torch.float64, device=device)[:, None]
    for li in range(n_layers):
        M = (cell_sums[li, valid].to(device=device, dtype=torch.float64) / cnt_t)
        Mc = M - M.mean(dim=0, keepdim=True)
        # Economy SVD of (n_cells, d_model) on GPU
        U, S, _ = torch.linalg.svd(Mc, full_matrices=False)
        tot_var = float((S ** 2).sum().item())
        vr = ((S[:16] ** 2) / max(tot_var, 1e-12)).cpu().numpy()
        var_ratios[li] = vr.astype(np.float32)
        p16 = (U[:, :16] * S[:16]).cpu().numpy()
        pca16_all[li] = p16.astype(np.float32)
        p3 = p16[:, :3].copy()
        if prev_p3 is not None:
            signs = np.where((p3 * prev_p3).sum(axis=0) < 0, -1.0, 1.0)
            p3 *= signs
        prev_p3 = p3.copy()
        pca3_all[li] = (p3 / max(float(np.abs(p3).max()), 1e-12)).astype(np.float32)

        # Linear probes from top-16 PCs (and from top-3 PCs) for c, w, r = w - c
        r2_c = linear_r2(p16, cell_c_arr[:, None].astype(np.float64))
        r2_w = linear_r2(p16, cell_w_arr[:, None].astype(np.float64))
        r2_r = linear_r2(p16, (cell_w_arr - cell_c_arr)[:, None].astype(np.float64))
        r2_p3_from_cwr = linear_r2(coords_cwr, p3)
        layer_r2s.append({
            "layer": li,
            "pc1_3_var": round(float(vr[:3].sum()), 4),
            "probe_r2_c_top16": round(r2_c, 4),
            "probe_r2_w_top16": round(r2_w, 4),
            "probe_r2_r_top16": round(r2_r, 4),
            "r2_pc3_from_linear_cwr": round(r2_p3_from_cwr, 4),
        })

    del cell_sums
    torch.cuda.empty_cache()
    log(f"Phase 4 joint 2D harvest + GPU SVD done in {time.time()-t0:.1f}s | valid_cells={len(cell_c_arr)}, min_n={int(cell_n_arr.min())}")
    return {
        "pca3": pca3_all,
        "pca16": pca16_all,
        "var_ratios": var_ratios,
        "cell_c": cell_c_arr,
        "cell_w": cell_w_arr,
        "cell_n": cell_n_arr,
        "layer_r2s": layer_r2s,
        "n_docs": len(docs_prep),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/content/out_qwen3")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--joint-docs-per-width", type=int, default=80)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _require_real_cuda()
    gpu_name = torch.cuda.get_device_name(device)
    vram_gb = round(torch.cuda.get_device_properties(device).total_memory / 1e9, 1)
    log(f"Live CUDA GPU verified: {gpu_name} ({vram_gb} GB) | torch={torch.__version__}")

    t_start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map={"": device})
    model.eval()
    layers = model.model.layers
    n_layers = len(layers)
    d_model = model.config.hidden_size
    log(f"Loaded {MODEL_ID}: {n_layers} layers, d_model={d_model}")

    newline_token_ids = {tid for _, tid in tokenizer.get_vocab().items() if "\n" in tokenizer.decode([tid])}
    decode_cache: dict[int, str] = {}

    # Phase 0: Cold Instrument Audit
    audit = run_cold_instrument_audit(model, layers, tokenizer, newline_token_ids, device)

    # Load Gutenberg paragraphs once
    paragraphs = load_gutenberg_paragraphs()

    # Phase 1: Prose Character-Count Manifold (c = 10..150, widths 20..160)
    log("=== PHASE 1: Prose Character-Count Manifold (c=10..150) ===")
    prose_docs_1d = make_char_count_docs("prose", list(range(20, 161, 2)), seqs_per_width=20, paragraphs=paragraphs)
    prose_means_150, prose_cnts_150 = harvest_batched_1d(
        model, layers, tokenizer, newline_token_ids, decode_cache,
        prose_docs_1d, min_count=10, max_count=150, device=device, batch_size=args.batch_size, label="prose_10_150"
    )
    # Compute per-layer PC1-6 variance spectrum on prose 1D centroids
    prose_pca6 = np.zeros((n_layers, prose_means_150.shape[1], 6), dtype=np.float32)
    prose_var6 = np.zeros((n_layers, 6), dtype=np.float32)
    for li in range(n_layers):
        X = prose_means_150[li].astype(np.float64)
        Xc = X - X.mean(axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(Xc, full_matrices=False)
        prose_pca6[li] = (U[:, :6] * S[:6]).astype(np.float32)
        prose_var6[li] = ((S[:6] ** 2) / max(float((S ** 2).sum()), 1e-12)).astype(np.float32)

    # Phase 2: Hexadecimal Periodic Manifold (hex, digits, prose; c = 12..75 exact N=64 FFT)
    log("=== PHASE 2: Hexadecimal Periodic Manifold (hex, digits, prose; c=12..75) ===")
    widths_fft = list(range(20, 100))  # exact 80 widths (multiple of 8 & 16)
    fourier_results = {}
    hex_means_64 = None
    hex_planes = {}
    for corpus_name in ("hex", "digits", "prose"):
        docs_f = make_char_count_docs(corpus_name, widths_fft, seqs_per_width=20, paragraphs=paragraphs)
        means_64, cnts_64 = harvest_batched_1d(
            model, layers, tokenizer, newline_token_ids, decode_cache,
            docs_f, min_count=12, max_count=75, device=device, batch_size=args.batch_size, label=f"fft_{corpus_name}"
        )
        fs = compute_fourier_stats(means_64, seed=42, n_perm=100)
        fourier_results[corpus_name] = {
            "peak_layer_p4": fs["peak_layer_p4"],
            "peak_power_p4": round(fs["peak_power_p4"], 4),
            "peak_layer_p8": fs["peak_layer_p8"],
            "peak_power_p8": round(fs["peak_power_p8"], 4),
            "peak_layer_p2": fs["peak_layer_p2"],
            "peak_power_p2": round(fs["peak_power_p2"], 4),
            "null_p4_mean": round(fs["null_p4_mean"], 4),
            "null_p4_p99": round(fs["null_p4_p99"], 4),
            "null_p8_mean": round(fs["null_p8_mean"], 4),
            "null_p8_p99": round(fs["null_p8_p99"], 4),
            "power_norm": fs["power_norm"].astype(np.float32),
            "samples_min": int(cnts_64.min()),
        }
        log(
            f"  [{corpus_name:6s}] peak P4={fs['peak_power_p4']:.2f} (L{fs['peak_layer_p4']}, null_p99={fs['null_p4_p99']:.2f}) | "
            f"peak P8={fs['peak_power_p8']:.2f} (L{fs['peak_layer_p8']}) | peak P2={fs['peak_power_p2']:.2f}"
        )
        if corpus_name == "hex":
            hex_means_64 = means_64
            # Save projected 2D periodic planes at peak P4 and peak P8 layers
            p4_proj, _ = extract_dft_plane_2d(means_64[fs["peak_layer_p4"]], 16)
            p8_proj, _ = extract_dft_plane_2d(means_64[fs["peak_layer_p8"]], 8)
            hex_planes["p4_layer"] = fs["peak_layer_p4"]
            hex_planes["p4_proj"] = p4_proj.astype(np.float32)
            hex_planes["p8_layer"] = fs["peak_layer_p8"]
            hex_planes["p8_proj"] = p8_proj.astype(np.float32)

    # Phase 3: Protected Causal Plane Ablation
    ablation = run_causal_plane_ablation(
        model, layers, tokenizer, newline_token_ids, hex_means_64, prose_means_150, paragraphs, device, width=48, n_docs=40, n_lines=30
    )

    # Phase 4: Joint 2D (Count x Width) Rainbow Sheet
    joint = harvest_joint_count_width(
        model, layers, tokenizer, newline_token_ids, decode_cache, paragraphs, device,
        width_step=2, docs_per_width=args.joint_docs_per_width, lines_per_doc=25, batch_size=args.batch_size
    )

    # Save compact binary arrays for figures & 3D video rendering
    np.savez_compressed(
        out_dir / "qwen3_8b_manifolds.npz",
        prose_pca6=prose_pca6,
        prose_var6=prose_var6,
        prose_counts=np.arange(10, 151, dtype=np.int32),
        hex_power_norm=fourier_results["hex"]["power_norm"],
        digits_power_norm=fourier_results["digits"]["power_norm"],
        prose_power_norm=fourier_results["prose"]["power_norm"],
        hex_p4_proj=hex_planes["p4_proj"],
        hex_p8_proj=hex_planes["p8_proj"],
        joint_pca3=joint["pca3"],
        joint_pca16=joint["pca16"],
        joint_var_ratios=joint["var_ratios"],
        joint_cell_c=joint["cell_c"],
        joint_cell_w=joint["cell_w"],
        joint_cell_n=joint["cell_n"],
    )

    # Evaluate pre-committed falsification kill switches F1 & F2
    f1_hex_p4 = fourier_results["hex"]["peak_power_p4"]
    f1_prose_p4 = fourier_results["prose"]["peak_power_p4"]
    f1_null_p99 = fourier_results["hex"]["null_p4_p99"]
    f1_confirmed = bool(f1_hex_p4 >= 5.0 and f1_hex_p4 > f1_prose_p4 and f1_hex_p4 > f1_null_p99)

    ab_c = ablation["curves"]
    rand_drops = [abs(ab_c[k]["delta_c48_vs_clean"]) for k in ("tokpc4_0", "tokpc4_1", "tokpc12_0")]
    p4_drop = abs(ab_c["planes4"]["delta_c48_vs_clean"])
    b12_drop = abs(ab_c["bands12"]["delta_c48_vs_clean"])
    f2_confirmed = bool(max(p4_drop, b12_drop) >= 0.10 and (max(p4_drop, b12_drop) - float(np.mean(rand_drops))) >= 0.05)

    fourier_summary = {
        k: {sk: sv for sk, sv in v.items() if sk != "power_norm"}
        for k, v in fourier_results.items()
    }
    receipt = {
        "experiment": "track_b_qwen3_8b_manifolds",
        "model_id": MODEL_ID,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "n_layers": n_layers,
        "d_model": d_model,
        "elapsed_s": round(time.time() - t_start, 1),
        "cold_instrument_audit": audit,
        "prose_1d": {
            "counts": [10, 150],
            "min_samples": int(prose_cnts_150.min()),
            "peak_pc1_3_var_layer": int(np.argmax(prose_var6[:, :3].sum(axis=1))),
            "peak_pc1_3_var": round(float(prose_var6[:, :3].sum(axis=1).max()), 4),
        },
        "fourier_hex_periodic": fourier_summary,
        "hex_planes_meta": {"p4_layer": hex_planes["p4_layer"], "p8_layer": hex_planes["p8_layer"]},
        "causal_ablation": ablation,
        "joint_count_width": {
            "n_docs": joint["n_docs"],
            "n_cells": int(len(joint["cell_c"])),
            "min_cell_n": int(joint["cell_n"].min()),
            "median_cell_n": int(np.median(joint["cell_n"])),
            "layer_r2s": joint["layer_r2s"],
        },
        "falsification_verdicts": {
            "F1_qwen3_hex_period4": {
                "confirmed": f1_confirmed,
                "hex_peak_p4": f1_hex_p4,
                "prose_peak_p4": f1_prose_p4,
                "null_p99": f1_null_p99,
            },
            "F2_causal_plane_selectivity": {
                "confirmed": f2_confirmed,
                "planes4_drop": round(p4_drop, 4),
                "bands12_drop": round(b12_drop, 4),
                "offA12_drop": round(abs(ab_c["offA12_orth"]["delta_c48_vs_clean"]), 4),
                "offB12_drop": round(abs(ab_c["offB12_orth"]["delta_c48_vs_clean"]), 4),
                "random_tokpc_mean_drop": round(float(np.mean(rand_drops)), 4),
            },
        },
    }
    (out_dir / "track_b_qwen3_8b.json").write_text(json.dumps(receipt, indent=2) + "\n")
    log(f"ALL TRACK B PHASES COMPLETE in {receipt['elapsed_s']}s | F1={f1_confirmed} | F2={f2_confirmed}")


if __name__ == "__main__":
    main()
