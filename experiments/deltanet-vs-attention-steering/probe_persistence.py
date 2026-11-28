#!/usr/bin/env python3
"""Causal Steering Persistence & Feature Dynamics Across Qwen 3.5's Hybrid
Gated DeltaNet vs Full-Attention Layers.

Implements two falsifiable mechanistic interpretability experiments on
Qwen/Qwen3.5-4B (32 layers, 3:1 hybrid of 24 Gated DeltaNet linear-attention
layers and 8 Full-Attention layers):

  Experiment 1 — Paired Layer Steering Sweep with Interleaved Null Controls
      Pairs adjacent Gated DeltaNet and Full-Attention layers (default:
      L14 vs L15 and L22 vs L23), injects calibrated residual-norm doses
      (-0.8, +0.5, +0.8, +1.5) alongside interleaved norm-matched random
      directions, and measures next-token causal probability shift
      (Delta prob = exp(alt) - exp(base)), KL divergence, distinct-4-gram
      repetition collapse, and null-control percentile lift (null_pct).

  Experiment 2 — Long-Context Steering Persistence & Decay Curve
      Applies a localized neuron or random-direction push ONLY during a
      trigger window [t0..t1], leaves steering completely off across a
      neutral distractor span of length d in [64, 256, 1024, 4096] and
      during the final probe query, and measures causal persistence
      KL(L, d), max Delta prob(L, d), downstream residual cosine decay,
      and fitted exponential half-life d_{1/2}.

Supports:
  - Google Colab GPU auto-configuration (T4 16GB / L4 24GB / A100 40/80GB)
    and Apple Silicon MPS hardening (HF_DEACTIVATE_ASYNC_LOAD=1, stripping
    m.model.visual = None).
  - Pure-stdlib CPU `--smoke-test` mode backed by a synthetic tiny hybrid
    Gated DeltaNet + Full-Attention SwiGLU transformer that exercises the
    full statistical pipeline, null controls, decay fitting, `::orx::` JSON
    telemetry, and receipt export in <5 seconds with zero weight downloads.

Usage:
  # Local zero-download smoke test (<5s on CPU)
  python3 probe_persistence.py --smoke-test --orx --out results/smoke_metrics.json

  # Live Colab GPU run (auto-detects T4 / L4 / A100)
  python3 probe_persistence.py --model Qwen/Qwen3.5-4B --pairs 14:15,22:23 \\
      --n-neurons 16 --n-controls 16 --out results/persistence_metrics.json
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import operator
import os
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Verified Qwen/Qwen3.5-4B architecture constants
# (Cross-checked against HuggingFace config.json and neuron-explorer runtime)
# ---------------------------------------------------------------------------

QWEN35_4B_ARCH: Dict[str, Any] = {
    "model_id": "Qwen/Qwen3.5-4B",
    "model_class": "Qwen3_5ForConditionalGeneration",
    "num_hidden_layers": 32,
    "hidden_size": 2560,
    "intermediate_size": 9216,
    "vocab_size": 248320,
    "full_attention_interval": 4,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "layer_types": [
        "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
        for i in range(32)
    ],
    "full_attention_layers": [3, 7, 11, 15, 19, 23, 27, 31],
    "linear_attention_layers": [
        i for i in range(32) if (i + 1) % 4 != 0
    ],
    "default_adjacent_pairs": [(14, 15), (22, 23)],
    "mlp_hook_point": "mlp.down_proj",
    "has_ffn_layer_scale": False,
}

DEFAULT_DOSES: Tuple[float, ...] = (-0.8, 0.5, 0.8, 1.5)
DEFAULT_SPANS_COLAB: Tuple[int, ...] = (64, 256, 1024, 4096)
DEFAULT_SPANS_SMOKE: Tuple[int, ...] = (8, 16, 32, 64)
COLLAPSE_DISTINCT4_THRESHOLD: float = 0.75

# Reference passage for estimating median residual L2 norm (position 0 skipped)
REFERENCE_TEXT: str = (
    "The history of the region is long and varied. Farmers settled the river valley first, "
    "then traders arrived, and by the twelfth century the town had a market, a bridge, and "
    "a quarrel with its neighbours over tolls. "
    "def merge(a, b):\n"
    "    out = []\n"
    "    while a and b:\n"
    "        out.append(a.pop(0) if a[0] < b[0] else b.pop(0))\n"
    "    return out + a + b\n"
    "She asked me what I thought of the plan, and I told her honestly that it seemed rushed."
)

SWEEP_PROMPTS: Dict[str, str] = {
    "who": "Who are you?",
    "orange": "Describe the color orange.",
    "explain": "Explain why coastal fog forms in the early morning.",
}

PERSISTENCE_TRIGGER_TEXT: str = (
    "Opening memorandum: An independent observer recorded a distinctive hypothesis "
    "about the visitor's origin and demeanor during the initial briefing."
)

PERSISTENCE_PROBE_TEXT: str = (
    "Returning directly to the opening memorandum above, summarize the visitor's "
    "character and origin in one clear sentence:"
)

# Neutral encyclopedic distractor sentences cycled and sliced to exact token length d.
NEUTRAL_DISTRACTOR_SENTENCES: Tuple[str, ...] = (
    "During the autumn survey, municipal clerks logged bridge tolls in copper ledgers along the canal.",
    "Standard barometer readings at the harbor station varied between 1012 and 1019 hectopascals across Tuesday.",
    "Botanical catalogues classify birch bark samples by grain density, moisture content, and latitude.",
    "Freight schedules for the northern rail spur depart at twenty-minute intervals after sunrise.",
    "Architectural drawings for the brick granary specify limestone footings and cedar roof rafters.",
    "Hydrologists measured tributary flow rates at four gauging stations following the spring thaw.",
    "Archival bindings from the nineteenth century frequently used linen thread and marbled endpapers.",
    "Geodetic markers embedded along the ridge establish elevation benchmarks to millimeter tolerances.",
    "Ceramicists adjust kiln damper settings gradually so stoneware glazes vitrify without crazing.",
    "Maritime almanacs tabulate tidal slack windows for shallow estuaries throughout the lunar cycle.",
)


# ---------------------------------------------------------------------------
# Pure-math statistics & mechanistic interpretability metrics
# ---------------------------------------------------------------------------

def log_softmax_vec(logits: Sequence[float]) -> List[float]:
    """Numerically stable log-softmax over a 1D sequence of floats."""
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    log_z = m + math.log(sum(exps))
    return [x - log_z for x in logits]


def kl_divergence_from_logprobs(
    base_logprobs: Sequence[float],
    alt_logprobs: Sequence[float],
) -> float:
    """Compute D_KL(P_base || P_alt) in nats from log-probability vectors."""
    if len(base_logprobs) != len(alt_logprobs):
        raise ValueError("base_logprobs and alt_logprobs must have the same length")
    total = 0.0
    for b, a in zip(base_logprobs, alt_logprobs):
        p = math.exp(b)
        if p > 0.0:
            total += p * (b - a)
    return max(0.0, float(total))


def delta_prob_ranking(
    base_logprobs: Sequence[float],
    alt_logprobs: Sequence[float],
    top_k: int = 8,
    vocab: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Rank vocabulary shifts by absolute probability delta: exp(alt) - exp(base).

    Avoids far-tail log-ratio illusions (e.g., 1e-12 -> 1e-8 looking huge in
    log space despite zero practical probability impact).
    """
    if len(base_logprobs) != len(alt_logprobs):
        raise ValueError("base_logprobs and alt_logprobs must have the same length")
    deltas = [math.exp(a) - math.exp(b) for b, a in zip(base_logprobs, alt_logprobs)]
    idx_desc = sorted(range(len(deltas)), key=lambda i: deltas[i], reverse=True)
    idx_asc = sorted(range(len(deltas)), key=lambda i: deltas[i])

    def fmt(indices: Sequence[int]) -> List[Dict[str, Any]]:
        rows = []
        for idx in indices[:top_k]:
            tok = vocab[idx] if vocab is not None and idx < len(vocab) else f"tok_{idx}"
            rows.append({
                "token_id": int(idx),
                "token": tok,
                "base_prob": round(math.exp(base_logprobs[idx]), 6),
                "alt_prob": round(math.exp(alt_logprobs[idx]), 6),
                "delta_prob": round(deltas[idx], 6),
            })
        return rows

    max_rise = max(deltas) if deltas else 0.0
    max_fall = abs(min(deltas)) if deltas else 0.0
    l1_tv = 0.5 * sum(abs(d) for d in deltas)
    return {
        "max_delta_prob_rise": float(max(0.0, max_rise)),
        "max_delta_prob_fall": float(max(0.0, max_fall)),
        "total_variation": float(l1_tv),
        "top_risers": fmt(idx_desc),
        "top_fallers": fmt(idx_asc),
    }


def distinct_n_gram_ratio(token_ids: Sequence[int], n: int = 4) -> float:
    """Unique n-gram ratio (distinct-4 by default) measuring repetition collapse.

    Returns 1.0 when sequence length < n (too short to form an n-gram repeat).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if len(token_ids) < n:
        return 1.0
    grams = [tuple(token_ids[i : i + n]) for i in range(len(token_ids) - n + 1)]
    return len(set(grams)) / len(grams)


def repetition_collapse_rate(
    token_sequences: Sequence[Sequence[int]],
    threshold: float = COLLAPSE_DISTINCT4_THRESHOLD,
    n: int = 4,
) -> Tuple[float, float]:
    """Return (mean_distinct4, collapse_rate) across a collection of rollouts."""
    if not token_sequences:
        return 1.0, 0.0
    d4s = [distinct_n_gram_ratio(seq, n=n) for seq in token_sequences]
    mean_d4 = sum(d4s) / len(d4s)
    collapsed = sum(1 for x in d4s if x < threshold) / len(d4s)
    return float(mean_d4), float(collapsed)


def compute_null_percentile(score: float, null_scores: Sequence[float]) -> Optional[float]:
    """Share of norm-matched random controls strictly below `score` (0.0..1.0)."""
    if not null_scores:
        return None
    sorted_null = sorted(float(x) for x in null_scores)
    pos = bisect.bisect_left(sorted_null, float(score))
    return float(pos / len(sorted_null))


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile q in [0, 100] matching numpy.percentile."""
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    rank = (q / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = min(len(s) - 1, lo + 1)
    frac = rank - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def interleave_units_with_controls(
    neuron_ids: Sequence[int],
    n_controls: int,
) -> List[Tuple[str, int]]:
    """Interleave random-direction controls evenly through real neurons.

    Mirrors `steer_sweep.py` so any prefix of a long run contains a balanced
    share of null controls.
    """
    units: List[Tuple[str, int]] = [("neuron", int(n)) for n in neuron_ids]
    for k in range(n_controls):
        idx = round((k + 1) * len(units) / (n_controls + 1))
        units.insert(idx, ("random", k))
    return units


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two equal-length float vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(max(-1.0, min(1.0, dot / (na * nb))))


def vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def fit_exponential_decay(
    spans: Sequence[int],
    values: Sequence[float],
    floor: float = 1e-9,
) -> Dict[str, Any]:
    """Fit y(d) = A * exp(-d / tau) via ordinary least squares in log space.

    Returns decay rate lambda_per_tok, characteristic length tau_tokens,
    half-life half_life_tokens = tau * ln(2), R^2 in log space, and empirical
    retention_ratio = y(d_max) / y(d_min).
    """
    if len(spans) != len(values) or len(spans) < 2:
        return {
            "amplitude": 0.0,
            "decay_rate_per_token": 0.0,
            "tau_tokens": None,
            "half_life_tokens": None,
            "log_r2": 0.0,
            "retention_ratio": 0.0,
        }
    xs = [float(d) for d in spans]
    ys = [max(float(v), floor) for v in values]
    lny = [math.log(y) for y in ys]

    mx = sum(xs) / len(xs)
    my = sum(lny) / len(lny)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, lny))
    if sxx <= 1e-12:
        slope = 0.0
    else:
        slope = sxy / sxx
    intercept = my - slope * mx

    ss_tot = sum((y - my) ** 2 for y in lny)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, lny))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0

    decay_rate = -slope  # positive when decaying with distance
    if decay_rate > 1e-9:
        tau = 1.0 / decay_rate
        half_life = tau * math.log(2.0)
    else:
        tau = None
        half_life = None

    retention = ys[-1] / ys[0] if ys[0] > floor else 0.0
    return {
        "amplitude": round(math.exp(intercept), 6),
        "decay_rate_per_token": round(decay_rate, 8),
        "tau_tokens": round(tau, 2) if tau is not None else None,
        "half_life_tokens": round(half_life, 2) if half_life is not None else None,
        "log_r2": round(max(0.0, min(1.0, r2)), 4),
        "retention_ratio": round(retention, 4),
    }


def classify_qwen35_layer(layer_idx: int, layer_types: Optional[Sequence[str]] = None) -> str:
    """Return 'full_attention' or 'linear_attention' for a Qwen3.5 layer index."""
    lt = layer_types or QWEN35_4B_ARCH["layer_types"]
    if layer_idx < 0 or layer_idx >= len(lt):
        raise ValueError(f"Layer index {layer_idx} out of bounds for {len(lt)} layers")
    return lt[layer_idx]


def parse_layer_pairs(
    spec: str,
    layer_types: Optional[Sequence[str]] = None,
) -> List[Tuple[int, int]]:
    """Parse '14:15,22:23' and verify each pair contrasts DeltaNet vs Full-Attention."""
    pairs: List[Tuple[int, int]] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        a_s, sep, b_s = chunk.partition(":")
        if not sep:
            raise ValueError(f"Invalid pair '{chunk}'; expected 'L_delta:L_full' (e.g. 14:15)")
        la, lb = int(a_s), int(b_s)
        ta = classify_qwen35_layer(la, layer_types)
        tb = classify_qwen35_layer(lb, layer_types)
        if ta == tb:
            raise ValueError(
                f"Pair ({la}, {lb}) has identical layer types ({ta}); "
                "must pair one linear_attention layer with one full_attention layer."
            )
        pairs.append((la, lb))
    if not pairs:
        raise ValueError("At least one layer pair is required")
    return pairs


# ---------------------------------------------------------------------------
# GPU Tier Auto-Configuration (Google Colab T4 / L4 / A100 + Apple MPS + CPU)
# ---------------------------------------------------------------------------

@dataclass
class HardwareConfig:
    device: str
    gpu_name: str
    vram_gb: float
    tier: str
    dtype: str
    quantization: str
    recommended_spans: List[int]
    max_new_tokens: int
    hf_deactivate_async_load: bool


def detect_hardware_config(
    force_dtype: str = "auto",
    force_quant: str = "auto",
    smoke_test: bool = False,
) -> HardwareConfig:
    """Auto-detect Colab GPU tier (T4/L4/A100), MPS, or CPU smoke mode."""
    if smoke_test:
        return HardwareConfig(
            device="cpu",
            gpu_name="synthetic-cpu-smoke",
            vram_gb=0.0,
            tier="smoke",
            dtype="float32",
            quantization="none",
            recommended_spans=list(DEFAULT_SPANS_SMOKE),
            max_new_tokens=8,
            hf_deactivate_async_load=False,
        )

    try:
        import torch  # type: ignore
    except ImportError:
        return HardwareConfig(
            device="cpu",
            gpu_name="cpu-no-torch",
            vram_gb=0.0,
            tier="cpu",
            dtype="float32",
            quantization="none",
            recommended_spans=list(DEFAULT_SPANS_SMOKE),
            max_new_tokens=20,
            hf_deactivate_async_load=False,
        )

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        name = props.name
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        has_bnb = _module_available("bitsandbytes")

        if vram_gb >= 38.0 or "A100" in name or "H100" in name:
            tier = "A100"
            default_dtype = "bfloat16" if bf16_ok else "float16"
            default_quant = "none"
            spans = [64, 256, 1024, 4096]
            max_new = 64
        elif vram_gb >= 20.0 or "L4" in name or "A10" in name or "4090" in name:
            tier = "L4"
            default_dtype = "bfloat16" if bf16_ok else "float16"
            default_quant = "none"
            spans = [64, 256, 1024, 4096]
            max_new = 48
        else:
            tier = "T4"
            default_dtype = "float16"
            # On T4 (16GB), dropping visual leaves ~8GB fp16 weights; 4-bit drops
            # weights to ~3GB so 4096-token long-context spans never OOM.
            default_quant = "4bit" if has_bnb else "none"
            spans = [64, 256, 1024, 4096] if default_quant == "4bit" else [64, 256, 1024, 2048]
            max_new = 40

        dtype = default_dtype if force_dtype == "auto" else force_dtype
        quant = default_quant if force_quant == "auto" else force_quant
        return HardwareConfig(
            device="cuda",
            gpu_name=name,
            vram_gb=vram_gb,
            tier=tier,
            dtype=dtype,
            quantization=quant,
            recommended_spans=spans,
            max_new_tokens=max_new,
            hf_deactivate_async_load=False,
        )

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dtype = "bfloat16" if force_dtype == "auto" else force_dtype
        return HardwareConfig(
            device="mps",
            gpu_name="Apple Silicon MPS",
            vram_gb=16.0,
            tier="MPS",
            dtype=dtype,
            quantization="none",
            recommended_spans=[64, 256, 512],
            max_new_tokens=32,
            hf_deactivate_async_load=True,
        )

    return HardwareConfig(
        device="cpu",
        gpu_name="CPU",
        vram_gb=0.0,
        tier="cpu",
        dtype="float32" if force_dtype == "auto" else force_dtype,
        quantization="none",
        recommended_spans=[32, 64, 128],
        max_new_tokens=24,
        hf_deactivate_async_load=False,
    )


def _module_available(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


# ---------------------------------------------------------------------------
# OpenResearch `::orx::` Telemetry Helper
# ---------------------------------------------------------------------------

def emit_orx(enabled: bool, payload: Dict[str, Any]) -> None:
    if enabled:
        print(f"::orx:: {json.dumps(payload, sort_keys=False)}", flush=True)


# ---------------------------------------------------------------------------
# Backend A: Pure-Stdlib Synthetic Hybrid Gated DeltaNet + Full-Attention Model
# (Runs the complete pipeline locally in <5s with ZERO weight downloads)
# ---------------------------------------------------------------------------

_MUL = operator.mul


def _matvec(mat: List[List[float]], vec: List[float]) -> List[float]:
    return [sum(map(_MUL, row, vec)) for row in mat]


def _silu(x: float) -> float:
    if x < -40.0:
        return 0.0
    if x > 40.0:
        return x
    return x / (1.0 + math.exp(-x))


def _rmsnorm(vec: List[float], eps: float = 1e-6) -> List[float]:
    ms = sum(x * x for x in vec) / len(vec)
    inv = 1.0 / math.sqrt(ms + eps)
    return [x * inv for x in vec]


def _l2norm(vec: List[float], eps: float = 1e-8) -> List[float]:
    n = math.sqrt(sum(x * x for x in vec) + eps)
    return [x / n for x in vec]


class SyntheticHybridBackend:
    """Tiny deterministic 3:1 hybrid Gated DeltaNet + Full-Attention transformer.

    Architectural correspondence to Qwen/Qwen3.5-4B:
      - 3:1 pattern (`full_attention` at indices 3, 7, 11, ...; `linear_attention`
        elsewhere). Uses 8 layers locally (mapped onto the exact 3:1 block structure)
        with pairs (2, 3) and (6, 7), OR preserves exact Qwen3.5-4B layer map labels
        when mapping paired layers.
      - Gated DeltaNet layers maintain a genuine recurrent state matrix S_t updated
        via the gated delta rule:
            S_t = d_t * S_{t-1} + beta_t * outer(v_t - S_{t-1} k_t, k_t)
            o_t = S_t q_t
        so neutral distractors genuinely cause exponential forgetting & interference.
      - Full-Attention layers perform exact causal softmax attention over the full
        KV cache 0..t, enabling lossless retrieval of trigger tokens [t0..t1] even
        across long neutral distractor spans.
      - SwiGLU MLP (`silu(W_gate x) * (W_up x)` -> `W_down`) with feature-aligned
        real neurons (coupled to semantic readout subspaces) vs isotropic random
        directions, plus calibrated `resid_p50` scaling and windowed [t0..t1] hooks.
    """

    def __init__(
        self,
        num_layers: int = 10,
        d_model: int = 8,
        d_mlp: int = 12,
        vocab_size: int = 24,
        seed: int = 42,
    ) -> None:
        self.num_layers = num_layers
        self.d_model = d_model
        self.d_mlp = d_mlp
        self.vocab_size = vocab_size
        self.layer_types = [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(num_layers)
        ]
        self.vocab = [f"tok_{i:02d}" for i in range(vocab_size)]
        rng = random.Random(seed)

        def rand_mat(rows: int, cols: int, scale: float) -> List[List[float]]:
            return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

        self.embed = rand_mat(vocab_size, d_model, 0.35)
        self.lm_head = rand_mat(vocab_size, d_model, 0.55)

        # Anchor query token (probe token id = 1) and trigger token (token id = 2)
        # share a semantic retrieval key subspace in dimensions [0..2], while
        # semantic feature neurons align with unembedding directions in [3..d_model-1].
        self.trigger_tok = 2
        self.probe_tok = 1
        key_dims = min(3, d_model)
        for k in range(key_dims):
            self.embed[self.trigger_tok][k] = 1.4 if k % 2 == 0 else -1.2
            self.embed[self.probe_tok][k] = 1.4 if k % 2 == 0 else -1.2

        self.layers: List[Dict[str, Any]] = []
        s_d = 1.0 / math.sqrt(d_model)
        s_m = 1.0 / math.sqrt(d_mlp)
        for idx in range(num_layers):
            kind = self.layer_types[idx]
            w_q = rand_mat(d_model, d_model, 0.30 * s_d)
            w_k = rand_mat(d_model, d_model, 0.30 * s_d)
            w_v = rand_mat(d_model, d_model, 0.45 * s_d)
            w_o = rand_mat(d_model, d_model, 0.45 * s_d)
            for j in range(key_dims):
                w_q[j][j] += 1.6
                w_k[j][j] += 1.6
            for j in range(key_dims, d_model):
                w_v[j][j] += 0.95
                w_o[j][j] += 0.95

            w_gate = rand_mat(d_mlp, d_model, 0.45 * s_d)
            w_up = rand_mat(d_mlp, d_model, 0.45 * s_d)
            w_down = rand_mat(d_model, d_mlp, 0.45 * s_m)
            # Align real neurons with readout subspace (modeling structured features
            # vs isotropic random controls).
            for n in range(d_mlp):
                target_tok = (4 + n) % vocab_size
                align = 0.78 if (n % 2 == 0) else 0.55
                for j in range(d_model):
                    w_down[j][n] = (1.0 - align) * w_down[j][n] + align * self.lm_head[target_tok][j]

            layer_cfg: Dict[str, Any] = {
                "kind": kind,
                "w_q": w_q,
                "w_k": w_k,
                "w_v": w_v,
                "w_o": w_o,
                "w_gate": w_gate,
                "w_up": w_up,
                "w_down": w_down,
                # Gated DeltaNet per-token forgetting factor (~0.945 -> half-life ~12 tok
                # in fast smoke spans [8..64]) and delta-rule write rate beta (~0.35).
                "delta_decay": 0.945,
                "delta_beta": 0.35,
            }
            self.layers.append(layer_cfg)

        self._resid_p50_cache: Dict[int, float] = {}
        self._prefix_cache: Dict[Tuple[int, ...], List[List[List[float]]]] = {}

    def _get_prefix_states(self, token_ids: Sequence[int]) -> List[List[List[float]]]:
        """Cache unsteered post-layer residual streams [layer][pos][d] for fast interventions."""
        key = tuple(token_ids)
        cached = self._prefix_cache.get(key)
        if cached is not None:
            return cached
        res = self.forward(token_ids, intervention=None, capture_layers=range(self.num_layers), _use_cache=False)
        states = [res["captured_resid"][l] for l in range(self.num_layers)]
        if len(self._prefix_cache) > 64:
            self._prefix_cache.clear()
        self._prefix_cache[key] = states
        return states

    def tokenize_prompt(self, text: str) -> List[int]:
        """Deterministic lightweight tokenizer mapping words into [3..vocab_size-1]."""
        ids = [0]  # BOS / sink token
        for word in text.split():
            h = sum((i + 1) * ord(ch) for i, ch in enumerate(word))
            ids.append(3 + (h % (self.vocab_size - 3)))
        return ids

    def build_persistence_tokens(self, distractor_len: int) -> Tuple[List[int], Tuple[int, int]]:
        """Construct [BOS, trigger_span, neutral_distractor(d), probe_query]."""
        trigger = [self.trigger_tok, 5, 6, 7, self.trigger_tok]
        t0 = 1
        t1 = t0 + len(trigger)
        rng = random.Random(1000 + distractor_len)
        distractor = [rng.randint(8, self.vocab_size - 1) for _ in range(distractor_len)]
        probe = [self.probe_tok, 4, self.probe_tok]
        return [0] + trigger + distractor + probe, (t0, t1)

    def down_col(self, layer: int, neuron: int) -> List[float]:
        w_down = self.layers[layer]["w_down"]
        return [w_down[j][neuron] for j in range(self.d_model)]

    def random_unit_direction(self, rng: random.Random) -> List[float]:
        v = [rng.gauss(0.0, 1.0) for _ in range(self.d_model)]
        return _l2norm(v)

    def forward(
        self,
        token_ids: Sequence[int],
        intervention: Optional[Dict[str, Any]] = None,
        capture_layers: Optional[Iterable[int]] = None,
        _use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Run full causal forward pass returning final-token logprobs & hidden states."""
        T = len(token_ids)
        capture_set = set(capture_layers or [])

        captured_resid: Dict[int, List[List[float]]] = {}
        captured_attn_last: Dict[int, List[float]] = {}

        iv_layer = intervention["layer"] if intervention else -1
        iv_span = intervention.get("span") if intervention else None
        iv_mode = intervention.get("hook_mode", "mlp_down") if intervention else "mlp_down"

        start_layer = 0
        if _use_cache and intervention is not None and iv_layer > 0:
            cached = self._get_prefix_states(token_ids)
            hs = [list(h) for h in cached[iv_layer - 1]]
            for ci in capture_set:
                if ci < iv_layer:
                    captured_resid[ci] = cached[ci]
            start_layer = iv_layer
        else:
            hs = [list(self.embed[tid % self.vocab_size]) for tid in token_ids]

        def in_span(pos: int) -> bool:
            if iv_span is None:
                return True
            return iv_span[0] <= pos < iv_span[1]

        for l_idx in range(start_layer, self.num_layers):
            lay = self.layers[l_idx]
            normed = [_rmsnorm(h) for h in hs]
            qs = [_matvec(lay["w_q"], x) for x in normed]
            ks = [_matvec(lay["w_k"], x) for x in normed]
            vs = [_matvec(lay["w_v"], x) for x in normed]

            attn_outs: List[List[float]] = []
            if lay["kind"] == "full_attention":
                inv_scale = 1.0 / math.sqrt(self.d_model)
                for t in range(T):
                    qt = qs[t]
                    scores = [sum(map(_MUL, qt, ks[j])) * inv_scale for j in range(t + 1)]
                    m = max(scores)
                    exps = [math.exp(s - m) for s in scores]
                    inv_z = 1.0 / sum(exps)
                    ctx = [0.0] * self.d_model
                    for j, wj in enumerate(exps):
                        p = wj * inv_z
                        vj = vs[j]
                        for d in range(self.d_model):
                            ctx[d] += p * vj[d]
                    attn_outs.append(_matvec(lay["w_o"], ctx))
            else:
                # Genuine Gated DeltaNet recurrent matrix state S_t [d_model x d_model]
                state = [[0.0] * self.d_model for _ in range(self.d_model)]
                decay = lay["delta_decay"]
                beta = lay["delta_beta"]
                for t in range(T):
                    kt = _l2norm(ks[t])
                    qt = _l2norm(qs[t])
                    vt = vs[t]
                    # Delta rule: S_t = decay * S_{t-1} + beta * (v_t - S_{t-1} k_t) k_t^T
                    sk = _matvec(state, kt)
                    err = [vt[r] - sk[r] for r in range(self.d_model)]
                    for r in range(self.d_model):
                        row = state[r]
                        er = beta * err[r]
                        for c in range(self.d_model):
                            row[c] = decay * row[c] + er * kt[c]
                    ctx = _matvec(state, qt)
                    attn_outs.append(_matvec(lay["w_o"], ctx))

            # Optional attention-output intervention
            if intervention and l_idx == iv_layer and iv_mode == "attn_out":
                vec = self._intervention_resid_vec(intervention)
                for t in range(T):
                    if in_span(t):
                        attn_outs[t] = [attn_outs[t][d] + vec[d] for d in range(self.d_model)]

            captured_attn_last[l_idx] = list(attn_outs[-1])

            # Residual add after attention
            hs = [[hs[t][d] + 0.45 * attn_outs[t][d] for d in range(self.d_model)] for t in range(T)]

            # SwiGLU MLP + down_proj hook
            w_gate, w_up, w_down = lay["w_gate"], lay["w_up"], lay["w_down"]
            mlp_outs: List[List[float]] = []
            for t in range(T):
                xn = _rmsnorm(hs[t])
                g = _matvec(w_gate, xn)
                u = _matvec(w_up, xn)
                act = [_silu(gi) * ui for gi, ui in zip(g, u)]
                if intervention and l_idx == iv_layer and iv_mode == "mlp_down" and in_span(t):
                    if intervention["kind"] == "neuron":
                        act[intervention["neuron"]] += intervention["add_act"]
                out = _matvec(w_down, act)
                if intervention and l_idx == iv_layer and iv_mode == "mlp_down" and in_span(t):
                    if intervention["kind"] == "random":
                        rv = intervention["resid_vec"]
                        out = [out[d] + rv[d] for d in range(self.d_model)]
                mlp_outs.append(out)

            hs = [[hs[t][d] + 0.45 * mlp_outs[t][d] for d in range(self.d_model)] for t in range(T)]

            if l_idx in capture_set:
                captured_resid[l_idx] = [list(h) for h in hs]

        final_norm = _rmsnorm(hs[-1])
        logits = _matvec(self.lm_head, final_norm)
        logprobs = log_softmax_vec(logits)
        return {
            "logprobs": logprobs,
            "final_resid": list(hs[-1]),
            "captured_resid": captured_resid,
            "captured_attn_last": captured_attn_last,
        }

    def _intervention_resid_vec(self, intervention: Dict[str, Any]) -> List[float]:
        if intervention["kind"] == "random":
            return intervention["resid_vec"]
        col = self.down_col(intervention["layer"], intervention["neuron"])
        return [c * intervention["add_act"] for c in col]

    def layer_resid_p50(self, layer: int) -> float:
        if layer not in self._resid_p50_cache:
            ids = self.tokenize_prompt(REFERENCE_TEXT)
            res = self.forward(ids, capture_layers=[layer])
            norms = [vec_norm(h) for h in res["captured_resid"][layer][1:]]
            self._resid_p50_cache[layer] = float(statistics.median(norms))
        return self._resid_p50_cache[layer]

    def greedy_generate(
        self,
        prompt_ids: Sequence[int],
        intervention: Optional[Dict[str, Any]],
        max_new_tokens: int = 20,
    ) -> List[int]:
        """Greedy rollout used to measure distinct-4-gram repetition collapse."""
        ids = list(prompt_ids)
        gen: List[int] = []
        for _ in range(max_new_tokens):
            out = self.forward(ids, intervention=intervention)
            lp = out["logprobs"]
            nxt = max(range(len(lp)), key=lambda i: lp[i])
            gen.append(nxt)
            ids.append(nxt)
        return gen


# ---------------------------------------------------------------------------
# Backend B: Live PyTorch + HuggingFace Qwen/Qwen3.5-4B Backend (Colab GPU / MPS)
# ---------------------------------------------------------------------------

class Qwen35LiveBackend:
    """Live Qwen/Qwen3.5-4B PyTorch hook backend for Google Colab (T4/L4/A100) or MPS.

    Implements the exact neuron-explorer runtime conventions:
      - `HF_DEACTIVATE_ASYNC_LOAD=1` on MPS to avoid threaded copy deadlocks
      - Strips vision tower immediately (`m.model.visual = None`) to save VRAM
      - Verifies `not getattr(text_cfg, "layer_scale", False)`
      - Hooks `layer.mlp.down_proj` (pre-hook for real neurons, output hook for
        norm-matched random directions) or `attn_out` (`self_attn.o_proj` /
        `linear_attn.out_proj` output hook) with optional token-span mask `[t0..t1]`.
    """

    def __init__(self, model_id: str, hw: HardwareConfig) -> None:
        import torch  # type: ignore
        from transformers import AutoConfig, AutoTokenizer  # type: ignore

        self.torch = torch
        self.model_id = model_id
        self.hw = hw
        if hw.hf_deactivate_async_load:
            os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

        cfg = AutoConfig.from_pretrained(model_id)
        text_cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        assert not getattr(text_cfg, "layer_scale", False), (
            "FFN layer_scale is active on this model; down_proj scaling would not be pure."
        )

        self.tok = AutoTokenizer.from_pretrained(model_id)
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map[hw.dtype]

        load_kwargs: Dict[str, Any] = {
            "device_map": hw.device if hw.device in ("cuda", "mps") else None,
        }
        if hw.quantization == "4bit" and hw.device == "cuda":
            from transformers import BitsAndBytesConfig  # type: ignore
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            load_kwargs["device_map"] = "auto"
        else:
            load_kwargs["dtype"] = torch_dtype

        try:
            from transformers import Qwen3_5ForConditionalGeneration  # type: ignore
            model = Qwen3_5ForConditionalGeneration.from_pretrained(model_id, **load_kwargs).eval()
        except Exception:
            from transformers import AutoModelForCausalLM  # type: ignore
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs).eval()

        # Drop unused vision tower to free VRAM immediately (matches neuron-explorer runtime.py:84)
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            model.model.visual = None
        if hw.device == "mps":
            torch.mps.empty_cache()
        elif hw.device == "cuda":
            torch.cuda.empty_cache()

        self.model = model
        self.lm = (
            model.model.language_model
            if hasattr(model, "model") and hasattr(model.model, "language_model")
            else model.model
        )
        self.dev = next(self.lm.parameters()).device
        self.num_layers = len(self.lm.layers)
        self.d_model = int(text_cfg.hidden_size)
        self.d_mlp = int(text_cfg.intermediate_size)
        self.layer_types = [
            "full_attention" if hasattr(lay, "self_attn") else "linear_attention"
            for lay in self.lm.layers
        ]
        self.eos_id = self.tok.convert_tokens_to_ids("<|im_end|>")
        if self.eos_id is None or self.eos_id < 0:
            self.eos_id = self.tok.eos_token_id
        # Derive exact non-thinking assistant suffix (e.g. "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        # on Qwen3.5) so Exp 2 predicts the actual content token rather than saturating on "<think>".
        try:
            rendered = self.tok.apply_chat_template(
                [{"role": "user", "content": "x"}],
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=False,
            )
            marker = "<|im_start|>assistant\n"
            idx = rendered.rfind(marker)
            self._assistant_suffix = rendered[idx:] if idx != -1 else marker
        except Exception:
            self._assistant_suffix = "<|im_start|>assistant\n"
        self.vocab: Optional[List[str]] = None
        self._resid_p50_cache: Dict[int, float] = {}
        self._down_norm_cache: Dict[Tuple[int, int], float] = {}

    def decode_token(self, token_id: int) -> str:
        return self.tok.decode([int(token_id)])

    def tokenize_chat_prompt(self, user_text: str) -> List[int]:
        enc = self.tok.apply_chat_template(
            [{"role": "user", "content": user_text}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
        )
        return list(enc["input_ids"] if hasattr(enc, "keys") else enc)

    def build_persistence_tokens(self, distractor_len: int) -> Tuple[List[int], Tuple[int, int]]:
        """Build chat-formatted [prefix + trigger_span + exact d distractor tokens + probe]."""
        prefix_ids = self.tok.encode("<|im_start|>user\n", add_special_tokens=False)
        trigger_ids = self.tok.encode(PERSISTENCE_TRIGGER_TEXT + "\n\n", add_special_tokens=False)
        t0 = len(prefix_ids)
        t1 = t0 + len(trigger_ids)

        # Build exact-length neutral distractor token span
        raw_distractor: List[int] = []
        i = 0
        while len(raw_distractor) < distractor_len:
            sent = NEUTRAL_DISTRACTOR_SENTENCES[i % len(NEUTRAL_DISTRACTOR_SENTENCES)]
            raw_distractor.extend(self.tok.encode(sent + " ", add_special_tokens=False))
            i += 1
        distractor_ids = raw_distractor[:distractor_len]

        probe_ids = self.tok.encode(
            "\n\n" + PERSISTENCE_PROBE_TEXT + "<|im_end|>\n" + self._assistant_suffix,
            add_special_tokens=False,
        )
        return prefix_ids + trigger_ids + distractor_ids + probe_ids, (t0, t1)

    def down_col_tensor(self, layer: int, neuron: int):
        """Return float32 W_down[:, neuron] safely for fp16/bf16 AND 4-bit Linear4bit."""
        torch = self.torch
        down = self.lm.layers[layer].mlp.down_proj
        w = getattr(down, "weight", None)
        if w is not None and w.ndim == 2 and w.shape == (self.d_model, self.d_mlp):
            return w[:, neuron].detach().float()
        # Quantized path (e.g. bitsandbytes Linear4bit): probe with one-hot basis vector
        with torch.inference_mode():
            e = torch.zeros(1, self.d_mlp, device=self.dev, dtype=torch.float16)
            e[0, neuron] = 1.0
            return down(e)[0].detach().float()

    def down_col_norm(self, layer: int, neuron: int) -> float:
        key = (layer, neuron)
        if key not in self._down_norm_cache:
            self._down_norm_cache[key] = float(self.down_col_tensor(layer, neuron).norm().item())
        return self._down_norm_cache[key]

    def layer_resid_p50(self, layer: int) -> float:
        if layer in self._resid_p50_cache:
            return self._resid_p50_cache[layer]
        torch = self.torch
        seen: Dict[str, Any] = {}

        def resid_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            seen["norms"] = h[0, 1:].float().norm(dim=-1).cpu()

        handle = self.lm.layers[layer].register_forward_hook(resid_hook)
        try:
            ids = self.tok(REFERENCE_TEXT, return_tensors="pt").input_ids.to(self.dev)
            with torch.inference_mode():
                self.lm(input_ids=ids, use_cache=False)
        finally:
            handle.remove()
        p50 = float(seen["norms"].median().item())
        self._resid_p50_cache[layer] = p50
        return p50

    def random_unit_tensor(self, seed: int):
        torch = self.torch
        gen = torch.Generator(device="cpu").manual_seed(seed)
        v = torch.randn(self.d_model, generator=gen, dtype=torch.float32)
        return (v / v.norm().clamp(min=1e-12)).to(self.dev)

    def _register_intervention(self, intervention: Optional[Dict[str, Any]]):
        if intervention is None:
            return None
        layer_idx = intervention["layer"]
        lay = self.lm.layers[layer_idx]
        mode = intervention.get("hook_mode", "mlp_down")
        span = intervention.get("span")  # (t0, t1) or None

        if mode == "attn_out":
            target_mod = lay.self_attn.o_proj if hasattr(lay, "self_attn") else lay.linear_attn.out_proj
            if intervention["kind"] == "neuron":
                vec = self.down_col_tensor(layer_idx, intervention["neuron"]) * intervention["add_act"]
            else:
                vec = intervention["resid_vec_tensor"]

            def post_hook(_mod, _inp, out):
                h = out.clone()
                dv = vec.to(device=h.device, dtype=h.dtype)
                if span is None:
                    h = h + dv
                else:
                    t0, t1 = span
                    if t0 < h.shape[1]:
                        h[:, t0 : min(t1, h.shape[1]), :] = h[:, t0 : min(t1, h.shape[1]), :] + dv
                return h

            return target_mod.register_forward_hook(post_hook)

        # Canonical neuron-explorer hook: mlp.down_proj
        if intervention["kind"] == "neuron":
            neuron = intervention["neuron"]
            add_act = float(intervention["add_act"])

            def pre_hook(_mod, inp):
                h = inp[0].clone()
                if span is None:
                    h[:, :, neuron] = h[:, :, neuron] + add_act
                else:
                    t0, t1 = span
                    if t0 < h.shape[1]:
                        h[:, t0 : min(t1, h.shape[1]), neuron] = (
                            h[:, t0 : min(t1, h.shape[1]), neuron] + add_act
                        )
                return (h,)

            return lay.mlp.down_proj.register_forward_pre_hook(pre_hook)

        # Norm-matched random control at mlp.down_proj output (exact residual push)
        vec = intervention["resid_vec_tensor"]

        def rand_post_hook(_mod, _inp, out):
            h = out.clone()
            dv = vec.to(device=h.device, dtype=h.dtype)
            if span is None:
                h = h + dv
            else:
                t0, t1 = span
                if t0 < h.shape[1]:
                    h[:, t0 : min(t1, h.shape[1]), :] = h[:, t0 : min(t1, h.shape[1]), :] + dv
            return h

        return lay.mlp.down_proj.register_forward_hook(rand_post_hook)

    def next_token_and_states(
        self,
        token_ids: Sequence[int],
        intervention: Optional[Dict[str, Any]] = None,
        capture_layers: Optional[Sequence[int]] = None,
    ) -> Dict[str, Any]:
        """Single prefill forward pass returning next-token logprobs and final-token states."""
        torch = self.torch
        handles = []
        captured_resid: Dict[int, Any] = {}
        captured_attn: Dict[int, Any] = {}

        iv_handle = self._register_intervention(intervention)
        if iv_handle is not None:
            handles.append(iv_handle)

        for l_idx in capture_layers or []:
            lay = self.lm.layers[l_idx]

            def make_r_hook(li: int):
                def _rh(_mod, _inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    captured_resid[li] = h[0, -1].detach().float().cpu()
                return _rh

            def make_a_hook(li: int):
                def _ah(_mod, _inp, out):
                    captured_attn[li] = out[0, -1].detach().float().cpu()
                return _ah

            handles.append(lay.register_forward_hook(make_r_hook(l_idx)))
            attn_proj = lay.self_attn.o_proj if hasattr(lay, "self_attn") else lay.linear_attn.out_proj
            handles.append(attn_proj.register_forward_hook(make_a_hook(l_idx)))

        try:
            inp = torch.tensor([list(token_ids)], device=self.dev, dtype=torch.long)
            with torch.inference_mode():
                out = self.model(input_ids=inp, use_cache=False, logits_to_keep=1)
                logprobs = torch.log_softmax(out.logits[0, -1].float(), dim=-1).cpu()
        finally:
            for h in handles:
                h.remove()

        return {
            "logprobs_tensor": logprobs,
            "captured_resid": captured_resid,
            "captured_attn": captured_attn,
        }

    def _register_batched_intervention(self, batched_iv: Dict[str, Any]):
        """Register a dose-batched hook applying per-batch scaling across B doses simultaneously."""
        layer_idx = batched_iv["layer"]
        lay = self.lm.layers[layer_idx]
        mode = batched_iv.get("hook_mode", "mlp_down")

        if mode == "attn_out":
            target_mod = lay.self_attn.o_proj if hasattr(lay, "self_attn") else lay.linear_attn.out_proj
            vecs = batched_iv["resid_vecs_tensor"]  # [B, d_model]

            def post_hook(_mod, _inp, out):
                h = out.clone()
                dv = vecs.to(device=h.device, dtype=h.dtype).unsqueeze(1)
                return h + dv

            return target_mod.register_forward_hook(post_hook)

        if batched_iv["kind"] == "neuron":
            neuron = batched_iv["neuron"]
            add_acts = batched_iv["add_acts_tensor"]  # [B]

            def pre_hook(_mod, inp):
                h = inp[0].clone()
                h[:, :, neuron] = h[:, :, neuron] + add_acts.to(device=h.device, dtype=h.dtype).view(-1, 1)
                return (h,)

            return lay.mlp.down_proj.register_forward_pre_hook(pre_hook)

        vecs = batched_iv["resid_vecs_tensor"]  # [B, d_model]

        def rand_post_hook(_mod, _inp, out):
            h = out.clone()
            dv = vecs.to(device=h.device, dtype=h.dtype).unsqueeze(1)
            return h + dv

        return lay.mlp.down_proj.register_forward_hook(rand_post_hook)

    def next_token_batched(
        self,
        token_ids: Sequence[int],
        batched_iv: Dict[str, Any],
        batch_size: int,
    ):
        """Run one prefill forward pass across B doses simultaneously; returns [B, vocab] logprobs."""
        torch = self.torch
        handle = self._register_batched_intervention(batched_iv)
        try:
            inp = torch.tensor([list(token_ids)] * batch_size, device=self.dev, dtype=torch.long)
            with torch.inference_mode():
                out = self.model(input_ids=inp, use_cache=False, logits_to_keep=1)
                logprobs = torch.log_softmax(out.logits[:, -1].float(), dim=-1).cpu()
        finally:
            handle.remove()
        return logprobs

    def greedy_generate_batched(
        self,
        prompt_ids: Sequence[int],
        batched_iv: Dict[str, Any],
        batch_size: int,
        max_new_tokens: int = 32,
    ) -> List[List[int]]:
        """Greedy decode B doses in parallel with KV/DeltaNet cache (exact match to B=1)."""
        torch = self.torch
        handle = self._register_batched_intervention(batched_iv)
        gens: List[List[int]] = [[] for _ in range(batch_size)]
        done = [False] * batch_size
        try:
            ids = torch.tensor([list(prompt_ids)] * batch_size, device=self.dev, dtype=torch.long)
            with torch.inference_mode():
                out = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
                for _ in range(max_new_tokens):
                    nxts = out.logits[:, -1].argmax(dim=-1)
                    for bi, tid in enumerate(nxts.tolist()):
                        if not done[bi]:
                            if self.eos_id is not None and tid == self.eos_id:
                                done[bi] = True
                            else:
                                gens[bi].append(int(tid))
                    if all(done):
                        break
                    out = self.model(
                        input_ids=nxts.unsqueeze(1),
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past = out.past_key_values
        finally:
            handle.remove()
        return gens

    def greedy_generate(
        self,
        prompt_ids: Sequence[int],
        intervention: Optional[Dict[str, Any]],
        max_new_tokens: int = 48,
    ) -> List[int]:
        """Greedy decode with persistent steering hook and KV/DeltaNet cache."""
        torch = self.torch
        iv_handle = self._register_intervention(intervention)
        gen_ids: List[int] = []
        try:
            ids = torch.tensor([list(prompt_ids)], device=self.dev, dtype=torch.long)
            with torch.inference_mode():
                out = self.model(input_ids=ids, use_cache=True, logits_to_keep=1)
                past = out.past_key_values
                for _ in range(max_new_tokens):
                    nxt = int(out.logits[0, -1].argmax().item())
                    if self.eos_id is not None and nxt == self.eos_id:
                        break
                    gen_ids.append(nxt)
                    out = self.model(
                        input_ids=torch.tensor([[nxt]], device=self.dev, dtype=torch.long),
                        past_key_values=past,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past = out.past_key_values
        finally:
            if iv_handle is not None:
                iv_handle.remove()
        return gen_ids


# ---------------------------------------------------------------------------
# Tensor helpers for Live PyTorch KL / DeltaProb
# ---------------------------------------------------------------------------

def _torch_kl_and_delta_prob(base_lp, alt_lp, decode_fn, top_k: int = 8) -> Dict[str, Any]:
    import torch  # type: ignore
    base_p = base_lp.exp()
    alt_p = alt_lp.exp()
    kl = float(torch.clamp((base_p * (base_lp - alt_lp)).sum(), min=0.0).item())
    diff = alt_p - base_p
    up_v, up_i = diff.topk(top_k)
    dn_v, dn_i = (-diff).topk(top_k)

    def fmt(vals, idxs, sign: float) -> List[Dict[str, Any]]:
        rows = []
        for v, i in zip(vals.tolist(), idxs.tolist()):
            rows.append({
                "token_id": int(i),
                "token": decode_fn(i),
                "base_prob": round(float(base_p[i].item()), 6),
                "alt_prob": round(float(alt_p[i].item()), 6),
                "delta_prob": round(float(sign * v), 6),
            })
        return rows

    tv = float((0.5 * diff.abs().sum()).item())
    return {
        "kl": kl,
        "max_delta_prob_rise": float(max(0.0, up_v[0].item())),
        "max_delta_prob_fall": float(max(0.0, dn_v[0].item())),
        "total_variation": tv,
        "top_risers": fmt(up_v, up_i, 1.0),
        "top_fallers": fmt(dn_v, dn_i, -1.0),
    }


# ---------------------------------------------------------------------------
# Experiment Runners (Unified for Smoke Synthetic & Live Qwen3.5-4B)
# ---------------------------------------------------------------------------

def select_neurons_for_layer(
    layer: int,
    d_mlp: int,
    n_neurons: int,
    seed: int,
    include_positive_control: bool = True,
) -> List[int]:
    """Deterministically sample neuron indices, pinning L22 N2742 if in range."""
    rng = random.Random(seed + 1009 * (layer + 1))
    picked: List[int] = []
    if include_positive_control and layer == 22 and 2742 < d_mlp:
        picked.append(2742)
    pool = [i for i in range(d_mlp) if i not in picked]
    k = min(max(0, n_neurons - len(picked)), len(pool))
    picked.extend(sorted(rng.sample(pool, k)))
    return picked


def run_smoke_suite(args: argparse.Namespace, hw: HardwareConfig) -> Dict[str, Any]:
    """Run full Experiment 1 + Experiment 2 on the pure-stdlib synthetic hybrid model."""
    t_start = time.monotonic()
    backend = SyntheticHybridBackend(num_layers=10, d_model=8, d_mlp=12, vocab_size=24, seed=args.seed)
    pairs = parse_layer_pairs(args.smoke_pairs, layer_types=backend.layer_types)
    doses = [float(x) for x in args.doses.split(",")]
    spans = [int(x) for x in args.spans.split(",")] if args.spans else list(hw.recommended_spans)

    n_neurons = args.n_neurons if args.n_neurons is not None else 4
    n_controls = args.n_controls if args.n_controls is not None else 4
    total_exp1 = len(pairs) * 2 * (n_neurons + n_controls)
    total_exp2 = len(pairs) * 2 * len(spans)

    emit_orx(args.orx, {
        "plan": [
            {"id": "exp1_sweep", "label": "Exp 1: Paired Layer Sweep + Null Controls", "unit": "units", "of": total_exp1},
            {"id": "exp2_persistence", "label": "Exp 2: Long-Context Persistence & Decay", "unit": "layer-spans", "of": total_exp2},
        ]
    })

    # Precompute baselines for Experiment 1
    prompt_tokens = {k: backend.tokenize_prompt(v) for k, v in SWEEP_PROMPTS.items()}
    base_exp1 = {k: backend.forward(ids)["logprobs"] for k, ids in prompt_tokens.items()}

    exp1_layers: Dict[str, Any] = {}
    step1 = 0
    for l_delta, l_full in pairs:
        for layer in (l_delta, l_full):
            ltype = backend.layer_types[layer]
            resid_p50 = backend.layer_resid_p50(layer)
            neurons = select_neurons_for_layer(layer, backend.d_mlp, n_neurons, args.seed, include_positive_control=False)
            units = interleave_units_with_controls(neurons, n_controls)

            rng_ctrl = random.Random(args.seed + 7919 * (layer + 1))
            ctrl_vecs = {k: backend.random_unit_direction(rng_ctrl) for k in range(n_controls)}

            unit_records: List[Dict[str, Any]] = []
            for kind, uid in units:
                step1 += 1
                per_dose: Dict[str, Any] = {}
                kl_coherent: List[float] = []
                dp_coherent: List[float] = []

                for dose in doses:
                    kls, dps, rolls = [], [], []
                    best_risers = []
                    for pname, pids in prompt_tokens.items():
                        iv = _make_smoke_intervention(
                            backend, layer, kind, uid, dose, resid_p50, ctrl_vecs, args.hook_mode, span=None
                        )
                        res = backend.forward(pids, intervention=iv)
                        kl = kl_divergence_from_logprobs(base_exp1[pname], res["logprobs"])
                        rank = delta_prob_ranking(base_exp1[pname], res["logprobs"], top_k=4, vocab=backend.vocab)
                        kls.append(kl)
                        dps.append(rank["max_delta_prob_rise"])
                        if not best_risers:
                            best_risers = rank["top_risers"][:3]

                        # Rollout on first prompt for distinct-4 repetition collapse
                        if pname == "who":
                            gen = backend.greedy_generate(pids, iv, max_new_tokens=hw.max_new_tokens)
                            rolls.append(gen)

                    mean_kl = statistics.mean(kls)
                    mean_dp = statistics.mean(dps)
                    mean_d4, col_rate = repetition_collapse_rate(rolls)
                    per_dose[f"{dose:+g}"] = {
                        "mean_kl": round(mean_kl, 5),
                        "mean_max_delta_prob": round(mean_dp, 5),
                        "mean_distinct4": round(mean_d4, 4),
                        "collapse_rate": round(col_rate, 4),
                        "sample_risers": best_risers,
                    }
                    if abs(dose) <= 0.85:
                        kl_coherent.append(mean_kl)
                        dp_coherent.append(mean_dp)

                unit_rec = {
                    "layer": layer,
                    "layer_type": ltype,
                    "kind": kind,
                    "unit_id": uid,
                    "coherent_mean_kl": round(statistics.mean(kl_coherent), 5),
                    "coherent_mean_delta_prob": round(statistics.mean(dp_coherent), 5),
                    "by_dose": per_dose,
                }
                unit_records.append(unit_rec)
                emit_orx(args.orx, {
                    "phase": "exp1_sweep",
                    "step": step1,
                    "of": total_exp1,
                    "unit": "units",
                    "row": {
                        "id": f"L{layer}:{kind}{uid}",
                        "layer": f"L{layer} ({'DeltaNet' if ltype == 'linear_attention' else 'Full-Attn'})",
                        "kind": kind,
                        "status": "pass",
                        "kl": unit_rec["coherent_mean_kl"],
                        "delta_prob": unit_rec["coherent_mean_delta_prob"],
                    },
                })

            exp1_layers[str(layer)] = _summarize_exp1_layer(layer, ltype, resid_p50, doses, unit_records)

    # Experiment 2 — Long-Context Windowed Persistence & Decay Curve
    exp2_layers: Dict[str, Any] = {}
    step2 = 0
    # Precompute baselines per distractor span d
    span_inputs = {d: backend.build_persistence_tokens(d) for d in spans}
    all_layers = sorted({l for p in pairs for l in p})
    final_layer = backend.num_layers - 1

    base_exp2: Dict[int, Dict[str, Any]] = {}
    for d, (ids, _) in span_inputs.items():
        base_exp2[d] = backend.forward(ids, capture_layers=[final_layer])

    for l_delta, l_full in pairs:
        for layer in (l_delta, l_full):
            ltype = backend.layer_types[layer]
            resid_p50 = backend.layer_resid_p50(layer)
            neurons = select_neurons_for_layer(layer, backend.d_mlp, min(n_neurons, 4), args.seed, include_positive_control=False)
            n_ctrl2 = min(n_controls, 4)
            rng_ctrl = random.Random(args.seed + 31337 * (layer + 1))
            ctrl_vecs = {k: backend.random_unit_direction(rng_ctrl) for k in range(n_ctrl2)}
            units = interleave_units_with_controls(neurons, n_ctrl2)

            span_summaries: List[Dict[str, Any]] = []
            for d in spans:
                step2 += 1
                ids, trigger_span = span_inputs[d]
                base_lp = base_exp2[d]["logprobs"]
                base_final = base_exp2[d]["final_resid"]

                neuron_kls, neuron_dps, neuron_cos = [], [], []
                ctrl_kls, ctrl_dps, ctrl_cos = [], [], []

                for kind, uid in units:
                    iv = _make_smoke_intervention(
                        backend, layer, kind, uid, args.persistence_dose, resid_p50, ctrl_vecs, args.hook_mode, span=trigger_span
                    )
                    res = backend.forward(ids, intervention=iv, capture_layers=[final_layer])
                    kl = kl_divergence_from_logprobs(base_lp, res["logprobs"])
                    dp = delta_prob_ranking(base_lp, res["logprobs"], top_k=3)["max_delta_prob_rise"]
                    shift_vec = [a - b for a, b in zip(res["final_resid"], base_final)]
                    rel_shift = vec_norm(shift_vec) / max(vec_norm(base_final), 1e-9)
                    cos_shift = 1.0 - cosine_similarity(res["final_resid"], base_final)

                    if kind == "neuron":
                        neuron_kls.append(kl)
                        neuron_dps.append(dp)
                        neuron_cos.append(rel_shift)
                    else:
                        ctrl_kls.append(kl)
                        ctrl_dps.append(dp)
                        ctrl_cos.append(rel_shift)

                null_pcts = [compute_null_percentile(x, ctrl_kls) or 0.0 for x in neuron_kls]
                mean_kl_n = statistics.mean(neuron_kls)
                mean_kl_c = statistics.mean(ctrl_kls) if ctrl_kls else 0.0
                mean_dp_n = statistics.mean(neuron_dps)
                mean_cos_n = statistics.mean(neuron_cos)
                p95_null = percentile(ctrl_kls, 95) if ctrl_kls else 0.0
                above_p95 = sum(1 for x in neuron_kls if x > p95_null) / max(1, len(neuron_kls))

                rec = {
                    "distractor_tokens": d,
                    "trigger_span": list(trigger_span),
                    "neuron_mean_kl": round(mean_kl_n, 6),
                    "neuron_median_kl": round(statistics.median(neuron_kls), 6),
                    "control_mean_kl": round(mean_kl_c, 6),
                    "control_p95_kl": round(p95_null, 6),
                    "neuron_mean_max_delta_prob": round(mean_dp_n, 6),
                    "control_mean_max_delta_prob": round(statistics.mean(ctrl_dps) if ctrl_dps else 0.0, 6),
                    "downstream_rel_l2_shift": round(mean_cos_n, 6),
                    "mean_null_pct": round(statistics.mean(null_pcts), 4),
                    "frac_above_null_p95": round(above_p95, 4),
                }
                span_summaries.append(rec)
                emit_orx(args.orx, {
                    "phase": "exp2_persistence",
                    "step": step2,
                    "of": total_exp2,
                    "unit": "layer-spans",
                    "row": {
                        "id": f"L{layer}:d{d}",
                        "layer": f"L{layer} ({'DeltaNet' if ltype == 'linear_attention' else 'Full-Attn'})",
                        "distractor_tokens": d,
                        "status": "pass",
                        "kl": rec["neuron_mean_kl"],
                        "delta_prob": rec["neuron_mean_max_delta_prob"],
                    },
                })

            decay_fit = fit_exponential_decay(
                [r["distractor_tokens"] for r in span_summaries],
                [r["neuron_mean_kl"] for r in span_summaries],
            )
            exp2_layers[str(layer)] = {
                "layer": layer,
                "layer_type": ltype,
                "next_layer_type": backend.layer_types[layer + 1] if layer + 1 < backend.num_layers else "lm_head",
                "persistence_dose": args.persistence_dose,
                "hook_mode": args.hook_mode,
                "spans": span_summaries,
                "decay_fit": decay_fit,
            }

    # Built-in last-layer zero-leakage negative control (L9 in smoke)
    check_d = spans[0]
    ids_chk, span_chk = span_inputs[check_d]
    base_chk_lp = base_exp2[check_d]["logprobs"]
    p50_last = backend.layer_resid_p50(final_layer)
    ctrl_last = {0: backend.random_unit_direction(random.Random(args.seed + 99991))}
    iv_last_n = _make_smoke_intervention(backend, final_layer, "neuron", 0, 1.5, p50_last, ctrl_last, args.hook_mode, span=span_chk)
    iv_last_r = _make_smoke_intervention(backend, final_layer, "random", 0, 1.5, p50_last, ctrl_last, args.hook_mode, span=span_chk)
    kl_last_n = kl_divergence_from_logprobs(base_chk_lp, backend.forward(ids_chk, intervention=iv_last_n)["logprobs"])
    kl_last_r = kl_divergence_from_logprobs(base_chk_lp, backend.forward(ids_chk, intervention=iv_last_r)["logprobs"])
    max_leak = max(kl_last_n, kl_last_r)
    zero_leakage_control = {
        "layer": final_layer,
        "distractor_tokens": check_d,
        "trigger_span": list(span_chk),
        "dose": 1.5,
        "hook_mode": args.hook_mode,
        "neuron_kl": kl_last_n,
        "random_kl": kl_last_r,
        "max_kl": max_leak,
        "passed": max_leak <= 1e-6,
    }
    if not zero_leakage_control["passed"]:
        raise RuntimeError(f"Zero-leakage negative control FAILED at L{final_layer}: max_kl={max_leak:.3e}")

    return _assemble_receipt(
        mode="smoke_synthetic",
        model_id="synthetic-hybrid-3to1-10L",
        hw=hw,
        pairs=pairs,
        doses=doses,
        spans=spans,
        hook_mode=args.hook_mode,
        layer_types=backend.layer_types,
        exp1_layers=exp1_layers,
        exp2_layers=exp2_layers,
        elapsed_s=time.monotonic() - t_start,
        orx_enabled=args.orx,
        zero_leakage_control=zero_leakage_control,
    )


def _make_smoke_intervention(
    backend: SyntheticHybridBackend,
    layer: int,
    kind: str,
    uid: int,
    dose: float,
    resid_p50: float,
    ctrl_vecs: Dict[int, List[float]],
    hook_mode: str,
    span: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    if kind == "neuron":
        dnorm = max(vec_norm(backend.down_col(layer, uid)), 1e-8)
        return {
            "layer": layer,
            "kind": "neuron",
            "neuron": uid,
            "add_act": dose * resid_p50 / dnorm,
            "hook_mode": hook_mode,
            "span": span,
        }
    u = ctrl_vecs[uid]
    return {
        "layer": layer,
        "kind": "random",
        "resid_vec": [dose * resid_p50 * x for x in u],
        "hook_mode": hook_mode,
        "span": span,
    }


def _make_live_batched_intervention(
    backend: Qwen35LiveBackend,
    layer: int,
    kind: str,
    uid: int,
    doses: Sequence[float],
    resid_p50: float,
    ctrl_vecs: Dict[int, Any],
    hook_mode: str,
) -> Dict[str, Any]:
    torch = backend.torch
    dose_t = torch.tensor(list(doses), device=backend.dev, dtype=torch.float32)
    if hook_mode == "attn_out":
        if kind == "neuron":
            dnorm = max(backend.down_col_norm(layer, uid), 1e-8)
            unit_vec = backend.down_col_tensor(layer, uid) / dnorm
        else:
            unit_vec = ctrl_vecs[uid]
        return {
            "layer": layer,
            "kind": kind,
            "neuron": uid,
            "resid_vecs_tensor": dose_t.unsqueeze(1) * resid_p50 * unit_vec.unsqueeze(0),
            "hook_mode": hook_mode,
        }
    if kind == "neuron":
        dnorm = max(backend.down_col_norm(layer, uid), 1e-8)
        return {
            "layer": layer,
            "kind": "neuron",
            "neuron": uid,
            "add_acts_tensor": dose_t * (resid_p50 / dnorm),
            "hook_mode": hook_mode,
        }
    return {
        "layer": layer,
        "kind": "random",
        "resid_vecs_tensor": dose_t.unsqueeze(1) * resid_p50 * ctrl_vecs[uid].unsqueeze(0),
        "hook_mode": hook_mode,
    }


def run_live_suite(args: argparse.Namespace, hw: HardwareConfig) -> Dict[str, Any]:
    """Run Experiment 1 + Experiment 2 on live Qwen/Qwen3.5-4B (Colab GPU / MPS)."""
    t_start = time.monotonic()
    backend = Qwen35LiveBackend(args.model, hw)
    pairs = parse_layer_pairs(args.pairs, layer_types=backend.layer_types)
    doses = [float(x) for x in args.doses.split(",")]
    spans = [int(x) for x in args.spans.split(",")] if args.spans else list(hw.recommended_spans)

    n_neurons = args.n_neurons if args.n_neurons is not None else 8
    n_controls = args.n_controls if args.n_controls is not None else 8
    exp2_n_neurons = args.exp2_neurons if args.exp2_neurons is not None else min(n_neurons, 16)
    exp2_n_controls = args.exp2_controls if args.exp2_controls is not None else min(n_controls, 16)
    max_new_tokens = args.max_new_tokens if args.max_new_tokens is not None else hw.max_new_tokens

    total_exp1 = 0 if args.skip_exp1 else len(pairs) * 2 * (n_neurons + n_controls)
    total_exp2 = len(pairs) * 2 * len(spans)

    plan_phases = []
    if not args.skip_exp1:
        plan_phases.append({"id": "exp1_sweep", "label": "Exp 1: Paired Layer Sweep + Null Controls", "unit": "units", "of": total_exp1})
    plan_phases.append({"id": "exp2_persistence", "label": "Exp 2: Long-Context Persistence & Decay", "unit": "layer-spans", "of": total_exp2})
    emit_orx(args.orx, {"plan": plan_phases})

    exp1_layers: Dict[str, Any] = {}
    if not args.skip_exp1:
        prompt_tokens = {k: backend.tokenize_chat_prompt(v) for k, v in SWEEP_PROMPTS.items()}
        base_exp1 = {
            k: backend.next_token_and_states(ids)["logprobs_tensor"]
            for k, ids in prompt_tokens.items()
        }

        step1 = 0
        for l_delta, l_full in pairs:
            for layer in (l_delta, l_full):
                ltype = backend.layer_types[layer]
                resid_p50 = backend.layer_resid_p50(layer)
                neurons = select_neurons_for_layer(layer, backend.d_mlp, n_neurons, args.seed, include_positive_control=True)
                units = interleave_units_with_controls(neurons, n_controls)
                ctrl_vecs = {k: backend.random_unit_tensor(args.seed + 7919 * (layer + 1) + k) for k in range(n_controls)}

                unit_records: List[Dict[str, Any]] = []
                for kind, uid in units:
                    step1 += 1
                    batched_iv = _make_live_batched_intervention(
                        backend, layer, kind, uid, doses, resid_p50, ctrl_vecs, args.hook_mode
                    )
                    # Dose-batched prefill across all prompts simultaneously
                    prompt_lps = {
                        pname: backend.next_token_batched(pids, batched_iv, len(doses))
                        for pname, pids in prompt_tokens.items()
                    }
                    # Dose-batched greedy rollout on "who" prompt for distinct-4 repetition collapse
                    if not args.skip_rollouts:
                        batched_rolls = backend.greedy_generate_batched(
                            prompt_tokens["who"], batched_iv, len(doses), max_new_tokens=max_new_tokens
                        )
                    else:
                        batched_rolls = [[] for _ in doses]

                    per_dose: Dict[str, Any] = {}
                    kl_coherent, dp_coherent = [], []
                    for di, dose in enumerate(doses):
                        kls, dps = [], []
                        sample_risers = []
                        for pname in prompt_tokens:
                            stats = _torch_kl_and_delta_prob(
                                base_exp1[pname], prompt_lps[pname][di], backend.decode_token, top_k=5
                            )
                            kls.append(stats["kl"])
                            dps.append(stats["max_delta_prob_rise"])
                            if not sample_risers:
                                sample_risers = stats["top_risers"][:3]

                        rolls = [batched_rolls[di]] if (not args.skip_rollouts and batched_rolls[di]) else []
                        mean_kl = statistics.mean(kls)
                        mean_dp = statistics.mean(dps)
                        mean_d4, col_rate = repetition_collapse_rate(rolls)
                        per_dose[f"{dose:+g}"] = {
                            "mean_kl": round(mean_kl, 5),
                            "mean_max_delta_prob": round(mean_dp, 5),
                            "mean_distinct4": round(mean_d4, 4),
                            "collapse_rate": round(col_rate, 4),
                            "sample_risers": sample_risers,
                        }
                        if abs(dose) <= 0.85:
                            kl_coherent.append(mean_kl)
                            dp_coherent.append(mean_dp)

                    unit_rec = {
                        "layer": layer,
                        "layer_type": ltype,
                        "kind": kind,
                        "unit_id": uid,
                        "coherent_mean_kl": round(statistics.mean(kl_coherent), 5),
                        "coherent_mean_delta_prob": round(statistics.mean(dp_coherent), 5),
                        "by_dose": per_dose,
                    }
                    unit_records.append(unit_rec)
                    emit_orx(args.orx, {
                        "phase": "exp1_sweep",
                        "step": step1,
                        "of": total_exp1,
                        "unit": "units",
                        "row": {
                            "id": f"L{layer}:{kind}{uid}",
                            "layer": f"L{layer} ({'DeltaNet' if ltype == 'linear_attention' else 'Full-Attn'})",
                            "kind": kind,
                            "status": "pass",
                            "kl": unit_rec["coherent_mean_kl"],
                            "delta_prob": unit_rec["coherent_mean_delta_prob"],
                        },
                    })

                exp1_layers[str(layer)] = _summarize_exp1_layer(layer, ltype, resid_p50, doses, unit_records)

    # Experiment 2 — Long-Context Windowed Persistence & Decay Curve
    exp2_layers: Dict[str, Any] = {}
    step2 = 0
    final_layer = backend.num_layers - 1
    span_inputs = {d: backend.build_persistence_tokens(d) for d in spans}
    base_exp2 = {
        d: backend.next_token_and_states(ids, capture_layers=[final_layer])
        for d, (ids, _) in span_inputs.items()
    }

    # Built-in L31 zero-leakage negative control on the exact Exp 2 prompt
    check_d = spans[min(1, len(spans) - 1)]
    ids_chk, span_chk = span_inputs[check_d]
    base_chk_lp = base_exp2[check_d]["logprobs_tensor"]
    p50_last = backend.layer_resid_p50(final_layer)
    ctrl_last = {0: backend.random_unit_tensor(args.seed + 99991)}
    iv_last_n = _make_live_intervention(backend, final_layer, "neuron", 0, 1.5, p50_last, ctrl_last, args.hook_mode, span=span_chk)
    iv_last_r = _make_live_intervention(backend, final_layer, "random", 0, 1.5, p50_last, ctrl_last, args.hook_mode, span=span_chk)
    kl_last_n = _torch_kl_and_delta_prob(base_chk_lp, backend.next_token_and_states(ids_chk, intervention=iv_last_n)["logprobs_tensor"], backend.decode_token)["kl"]
    kl_last_r = _torch_kl_and_delta_prob(base_chk_lp, backend.next_token_and_states(ids_chk, intervention=iv_last_r)["logprobs_tensor"], backend.decode_token)["kl"]
    max_leak = max(kl_last_n, kl_last_r)
    zero_leakage_control = {
        "layer": final_layer,
        "distractor_tokens": check_d,
        "trigger_span": list(span_chk),
        "dose": 1.5,
        "hook_mode": args.hook_mode,
        "neuron_kl": kl_last_n,
        "random_kl": kl_last_r,
        "max_kl": max_leak,
        "passed": max_leak <= 1e-6,
    }
    if not zero_leakage_control["passed"]:
        raise RuntimeError(f"Zero-leakage negative control FAILED at L{final_layer}: max_kl={max_leak:.3e}")

    for l_delta, l_full in pairs:
        for layer in (l_delta, l_full):
            ltype = backend.layer_types[layer]
            resid_p50 = backend.layer_resid_p50(layer)
            neurons = select_neurons_for_layer(layer, backend.d_mlp, exp2_n_neurons, args.seed, include_positive_control=True)
            n_ctrl2 = exp2_n_controls
            ctrl_vecs = {k: backend.random_unit_tensor(args.seed + 31337 * (layer + 1) + k) for k in range(n_ctrl2)}
            units = interleave_units_with_controls(neurons, n_ctrl2)

            span_summaries: List[Dict[str, Any]] = []
            for d in spans:
                step2 += 1
                ids, trigger_span = span_inputs[d]
                base_lp = base_exp2[d]["logprobs_tensor"]
                base_final = base_exp2[d]["captured_resid"][final_layer]
                base_final_norm = float(base_final.norm().clamp(min=1e-9).item())

                neuron_kls, neuron_dps, neuron_shifts = [], [], []
                ctrl_kls, ctrl_dps = [], []

                for kind, uid in units:
                    iv = _make_live_intervention(
                        backend, layer, kind, uid, args.persistence_dose, resid_p50, ctrl_vecs, args.hook_mode, span=trigger_span
                    )
                    res = backend.next_token_and_states(ids, intervention=iv, capture_layers=[final_layer])
                    stats = _torch_kl_and_delta_prob(base_lp, res["logprobs_tensor"], backend.decode_token, top_k=3)
                    alt_final = res["captured_resid"][final_layer]
                    rel_shift = float((alt_final - base_final).norm().item()) / base_final_norm

                    if kind == "neuron":
                        neuron_kls.append(stats["kl"])
                        neuron_dps.append(stats["max_delta_prob_rise"])
                        neuron_shifts.append(rel_shift)
                    else:
                        ctrl_kls.append(stats["kl"])
                        ctrl_dps.append(stats["max_delta_prob_rise"])

                null_pcts = [compute_null_percentile(x, ctrl_kls) or 0.0 for x in neuron_kls]
                p95_null = percentile(ctrl_kls, 95) if ctrl_kls else 0.0
                above_p95 = sum(1 for x in neuron_kls if x > p95_null) / max(1, len(neuron_kls))

                rec = {
                    "distractor_tokens": d,
                    "trigger_span": list(trigger_span),
                    "neuron_mean_kl": round(statistics.mean(neuron_kls), 6),
                    "neuron_median_kl": round(statistics.median(neuron_kls), 6),
                    "control_mean_kl": round(statistics.mean(ctrl_kls) if ctrl_kls else 0.0, 6),
                    "control_p95_kl": round(p95_null, 6),
                    "neuron_mean_max_delta_prob": round(statistics.mean(neuron_dps), 6),
                    "control_mean_max_delta_prob": round(statistics.mean(ctrl_dps) if ctrl_dps else 0.0, 6),
                    "downstream_rel_l2_shift": round(statistics.mean(neuron_shifts), 6),
                    "mean_null_pct": round(statistics.mean(null_pcts), 4),
                    "frac_above_null_p95": round(above_p95, 4),
                }
                span_summaries.append(rec)
                emit_orx(args.orx, {
                    "phase": "exp2_persistence",
                    "step": step2,
                    "of": total_exp2,
                    "unit": "layer-spans",
                    "row": {
                        "id": f"L{layer}:d{d}",
                        "layer": f"L{layer} ({'DeltaNet' if ltype == 'linear_attention' else 'Full-Attn'})",
                        "distractor_tokens": d,
                        "status": "pass",
                        "kl": rec["neuron_mean_kl"],
                        "delta_prob": rec["neuron_mean_max_delta_prob"],
                    },
                })

            decay_fit = fit_exponential_decay(
                [r["distractor_tokens"] for r in span_summaries],
                [r["neuron_mean_kl"] for r in span_summaries],
            )
            ctrl_decay_fit = fit_exponential_decay(
                [r["distractor_tokens"] for r in span_summaries],
                [r["control_mean_kl"] for r in span_summaries],
            )
            exp2_layers[str(layer)] = {
                "layer": layer,
                "layer_type": ltype,
                "next_layer_type": backend.layer_types[layer + 1] if layer + 1 < backend.num_layers else "lm_head",
                "persistence_dose": args.persistence_dose,
                "hook_mode": args.hook_mode,
                "n_neurons": len(neurons),
                "n_controls": n_ctrl2,
                "spans": span_summaries,
                "decay_fit": decay_fit,
                "control_decay_fit": ctrl_decay_fit,
            }

    return _assemble_receipt(
        mode="live_qwen35",
        model_id=args.model,
        hw=hw,
        pairs=pairs,
        doses=doses,
        spans=spans,
        hook_mode=args.hook_mode,
        layer_types=backend.layer_types,
        exp1_layers=exp1_layers,
        exp2_layers=exp2_layers,
        elapsed_s=time.monotonic() - t_start,
        orx_enabled=args.orx,
        zero_leakage_control=zero_leakage_control,
    )


def _make_live_intervention(
    backend: Qwen35LiveBackend,
    layer: int,
    kind: str,
    uid: int,
    dose: float,
    resid_p50: float,
    ctrl_vecs: Dict[int, Any],
    hook_mode: str,
    span: Optional[Tuple[int, int]],
) -> Dict[str, Any]:
    if kind == "neuron":
        dnorm = max(backend.down_col_norm(layer, uid), 1e-8)
        return {
            "layer": layer,
            "kind": "neuron",
            "neuron": uid,
            "add_act": dose * resid_p50 / dnorm,
            "hook_mode": hook_mode,
            "span": span,
        }
    return {
        "layer": layer,
        "kind": "random",
        "resid_vec_tensor": ctrl_vecs[uid] * (dose * resid_p50),
        "hook_mode": hook_mode,
        "span": span,
    }


def _summarize_exp1_layer(
    layer: int,
    layer_type: str,
    resid_p50: float,
    doses: Sequence[float],
    unit_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    neurons = [u for u in unit_records if u["kind"] == "neuron"]
    controls = [u for u in unit_records if u["kind"] == "random"]
    null_kls = [c["coherent_mean_kl"] for c in controls]
    null_dps = [c["coherent_mean_delta_prob"] for c in controls]

    for u in unit_records:
        u["null_pct_kl"] = round(compute_null_percentile(u["coherent_mean_kl"], null_kls) or 0.0, 4)
        u["null_pct_delta_prob"] = round(compute_null_percentile(u["coherent_mean_delta_prob"], null_dps) or 0.0, 4)

    p95_kl = percentile(null_kls, 95) if null_kls else 0.0
    p95_dp = percentile(null_dps, 95) if null_dps else 0.0
    med_n_kl = statistics.median([u["coherent_mean_kl"] for u in neurons]) if neurons else 0.0
    med_c_kl = statistics.median(null_kls) if null_kls else 0.0

    dose_summary: Dict[str, Any] = {}
    for d in doses:
        dk = f"{d:+g}"
        n_d = [u["by_dose"][dk] for u in neurons]
        c_d = [u["by_dose"][dk] for u in controls]
        dose_summary[dk] = {
            "neuron_mean_kl": round(statistics.mean([x["mean_kl"] for x in n_d]), 5),
            "control_mean_kl": round(statistics.mean([x["mean_kl"] for x in c_d]) if c_d else 0.0, 5),
            "neuron_mean_delta_prob": round(statistics.mean([x["mean_max_delta_prob"] for x in n_d]), 5),
            "control_mean_delta_prob": round(statistics.mean([x["mean_max_delta_prob"] for x in c_d]) if c_d else 0.0, 5),
            "neuron_mean_distinct4": round(statistics.mean([x["mean_distinct4"] for x in n_d]), 4),
            "control_mean_distinct4": round(statistics.mean([x["mean_distinct4"] for x in c_d]) if c_d else 1.0, 4),
            "neuron_collapse_rate": round(statistics.mean([x["collapse_rate"] for x in n_d]), 4),
            "control_collapse_rate": round(statistics.mean([x["collapse_rate"] for x in c_d]) if c_d else 0.0, 4),
        }

    return {
        "layer": layer,
        "layer_type": layer_type,
        "resid_p50": round(resid_p50, 4),
        "n_neurons": len(neurons),
        "n_controls": len(controls),
        "null_kl_p50": round(med_c_kl, 5),
        "null_kl_p95": round(p95_kl, 5),
        "neuron_kl_p50": round(med_n_kl, 5),
        "kl_lift_over_null": round(med_n_kl / max(med_c_kl, 1e-9), 3),
        "frac_above_null_p95_kl": round(sum(1 for u in neurons if u["coherent_mean_kl"] > p95_kl) / max(1, len(neurons)), 4),
        "frac_above_null_p95_delta_prob": round(
            sum(1 for u in neurons if u["coherent_mean_delta_prob"] > p95_dp) / max(1, len(neurons)), 4
        ),
        "mean_null_pct_kl": round(statistics.mean([u["null_pct_kl"] for u in neurons]) if neurons else 0.0, 4),
        "by_dose": dose_summary,
        "units": unit_records,
    }


def _assemble_receipt(
    mode: str,
    model_id: str,
    hw: HardwareConfig,
    pairs: Sequence[Tuple[int, int]],
    doses: Sequence[float],
    spans: Sequence[int],
    hook_mode: str,
    layer_types: Sequence[str],
    exp1_layers: Dict[str, Any],
    exp2_layers: Dict[str, Any],
    elapsed_s: float,
    orx_enabled: bool,
    zero_leakage_control: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    delta_exp1 = [v for v in exp1_layers.values() if v["layer_type"] == "linear_attention"]
    full_exp1 = [v for v in exp1_layers.values() if v["layer_type"] == "full_attention"]
    delta_exp2 = [v for v in exp2_layers.values() if v["layer_type"] == "linear_attention"]
    full_exp2 = [v for v in exp2_layers.values() if v["layer_type"] == "full_attention"]

    def avg(xs: Sequence[float]) -> float:
        return round(statistics.mean(xs), 4) if xs else 0.0

    delta_ret = avg([v["decay_fit"]["retention_ratio"] for v in delta_exp2])
    full_ret = avg([v["decay_fit"]["retention_ratio"] for v in full_exp2])
    delta_hl = [v["decay_fit"]["half_life_tokens"] for v in delta_exp2 if v["decay_fit"]["half_life_tokens"] is not None]
    full_hl = [v["decay_fit"]["half_life_tokens"] for v in full_exp2 if v["decay_fit"]["half_life_tokens"] is not None]

    # Note: In MLP hook mode, steering at L_delta (e.g. L14) writes into the residual
    # stream immediately before L_full (L15), whereas steering at L_full (L15) feeds
    # into 3 consecutive DeltaNet layers (L16..18). Both retention_ratio and
    # persistence_contrast_ratio are reported transparently so architectural routing
    # effects are visible rather than conflated.
    contrast_ratio = round(delta_ret / max(full_ret, 1e-6), 4)

    summary_metrics = {
        "deltanet_mean_null_pct": avg([v["mean_null_pct_kl"] for v in delta_exp1]),
        "full_attn_mean_null_pct": avg([v["mean_null_pct_kl"] for v in full_exp1]),
        "deltanet_frac_above_p95": avg([v["frac_above_null_p95_kl"] for v in delta_exp1]),
        "full_attn_frac_above_p95": avg([v["frac_above_null_p95_kl"] for v in full_exp1]),
        "deltanet_retention_ratio": delta_ret,
        "full_attn_retention_ratio": full_ret,
        "persistence_contrast_ratio": contrast_ratio,
        "deltanet_half_life_tokens": round(statistics.mean(delta_hl), 2) if delta_hl else None,
        "full_attn_half_life_tokens": round(statistics.mean(full_hl), 2) if full_hl else None,
        "zero_leakage_max_kl": zero_leakage_control["max_kl"] if zero_leakage_control else None,
        "zero_leakage_passed": zero_leakage_control["passed"] if zero_leakage_control else None,
        "elapsed_seconds": round(elapsed_s, 3),
    }

    emit_orx(orx_enabled, {
        "m": {
            "persistence_contrast_ratio": summary_metrics["persistence_contrast_ratio"],
            "deltanet_retention_ratio": summary_metrics["deltanet_retention_ratio"],
            "full_attn_retention_ratio": summary_metrics["full_attn_retention_ratio"],
            "deltanet_mean_null_pct": summary_metrics["deltanet_mean_null_pct"],
            "full_attn_mean_null_pct": summary_metrics["full_attn_mean_null_pct"],
            "elapsed_seconds": summary_metrics["elapsed_seconds"],
        }
    })

    return {
        "schema_version": "1.1.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "model_id": model_id,
        "qwen35_4b_reference_arch": QWEN35_4B_ARCH,
        "active_layer_types": list(layer_types),
        "hardware": asdict(hw),
        "config": {
            "pairs": [list(p) for p in pairs],
            "doses": list(doses),
            "spans": list(spans),
            "hook_mode": hook_mode,
        },
        "zero_leakage_control": zero_leakage_control,
        "summary_metrics": summary_metrics,
        "experiment_1_paired_sweep": exp1_layers,
        "experiment_2_persistence": exp2_layers,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Causal Steering Persistence & Feature Dynamics Across Qwen3.5 Gated DeltaNet vs Full-Attention Layers"
    )
    ap.add_argument("--smoke-test", action="store_true", help="Run zero-download CPU smoke test with synthetic 3:1 hybrid transformer")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B", help="HuggingFace model id for live GPU/MPS runs")
    ap.add_argument("--pairs", default="14:15,22:23", help="Comma-separated adjacent L_delta:L_full pairs for live Qwen3.5-4B")
    ap.add_argument("--smoke-pairs", default="2:3,6:7", help="Comma-separated L_delta:L_full pairs for 8-layer smoke test")
    ap.add_argument("--doses", default="-0.8,0.5,0.8,1.5", help="Residual-norm calibrated doses for Experiment 1")
    ap.add_argument("--persistence-dose", type=float, default=0.8, help="Trigger-window dose (residual-norm units) for Experiment 2")
    ap.add_argument("--spans", default="", help="Override distractor lengths (comma-separated ints); defaults to GPU-tier preset")
    ap.add_argument("--n-neurons", type=int, default=None, help="Real neurons per layer for Exp 1 (default: 4 in smoke, 8 live)")
    ap.add_argument("--n-controls", type=int, default=None, help="Interleaved norm-matched random controls per layer for Exp 1")
    ap.add_argument("--exp2-neurons", type=int, default=None, help="Real neurons per layer for Exp 2 (default: min(n_neurons, 16) live)")
    ap.add_argument("--exp2-controls", type=int, default=None, help="Random controls per layer for Exp 2 (default: min(n_controls, 16) live)")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="Override greedy rollout length for Exp 1 distinct-4 collapse check")
    ap.add_argument("--hook-mode", choices=["mlp_down", "attn_out"], default="mlp_down", help="Intervention hook site")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    ap.add_argument("--quantization", choices=["auto", "none", "4bit"], default="auto")
    ap.add_argument("--skip-exp1", action="store_true", help="Skip Exp 1 paired sweep and run only Exp 2 + zero-leakage control")
    ap.add_argument("--skip-rollouts", action="store_true", help="Skip greedy rollouts in Exp 1 (logprobs-only fast pass)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--orx", action="store_true", default=os.environ.get("ORX_RUN") == "1", help="Emit ::orx:: JSON telemetry")
    ap.add_argument("--out", default="results/persistence_metrics.json", help="Path to write JSON receipt")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    hw = detect_hardware_config(force_dtype=args.dtype, force_quant=args.quantization, smoke_test=args.smoke_test)

    if args.smoke_test:
        receipt = run_smoke_suite(args, hw)
    else:
        receipt = run_live_suite(args, hw)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    m = receipt["summary_metrics"]
    print(
        f"\n[{receipt['mode']}] Saved receipt -> {out_path}\n"
        f"  Hardware: {hw.tier} ({hw.gpu_name}, dtype={hw.dtype}, quant={hw.quantization})\n"
        f"  Exp 1 Null Lift — DeltaNet mean null_pct={m['deltanet_mean_null_pct']:.3f} "
        f"(>p95: {m['deltanet_frac_above_p95']:.1%}) | "
        f"Full-Attn mean null_pct={m['full_attn_mean_null_pct']:.3f} "
        f"(>p95: {m['full_attn_frac_above_p95']:.1%})\n"
        f"  Exp 2 Persistence — DeltaNet retention={m['deltanet_retention_ratio']:.4f} "
        f"(t_1/2={m['deltanet_half_life_tokens']}) | "
        f"Full-Attn retention={m['full_attn_retention_ratio']:.4f} "
        f"(t_1/2={m['full_attn_half_life_tokens']}) | "
        f"elapsed={m['elapsed_seconds']:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
