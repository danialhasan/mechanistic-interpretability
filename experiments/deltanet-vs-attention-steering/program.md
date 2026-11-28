# Causal Steering Persistence & Feature Dynamics Across Qwen 3.5's Hybrid Gated DeltaNet vs Full-Attention Layers

> **OpenResearch Experiment Program (`deltanet-vs-attention-steering`)**  
> **Target Model:** `Qwen/Qwen3.5-4B` (32 layers, 3:1 hybrid Gated DeltaNet + Full-Attention, SwiGLU MLP `intermediate_size = 9216`, `hidden_size = 2560`, zero FFN layer scale)

---

## 1. Verified Target Architecture (`Qwen/Qwen3.5-4B`)

Cross-verified from `Qwen/Qwen3.5-4B/config.json` (`Qwen3_5ForConditionalGeneration`) and `neuron-explorer`'s `explorer/runtime.py` + `sweep/steer_sweep.py`:

| Property | Exact Value |
|---|---|
| Language model module | `model.model.language_model` (`model.model.visual = None` stripped on load) |
| Total layers | **32** (`L0`–`L31`), `full_attention_interval = 4` |
| **Gated DeltaNet (`linear_attention`, 24 layers)** | `0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30` (`layer.linear_attn`, `out_proj`, 16 key heads × 128, 32 value heads × 128, causal conv1d kernel 4) |
| **Full-Attention (`full_attention`, 8 layers)** | `3, 7, 11, 15, 19, 23, 27, 31` (`layer.self_attn`, `o_proj`, 16 query heads, 4 KV heads, `head_dim = 256`, output-gated, `partial_rotary_factor = 0.25`) |
| SwiGLU MLP steering hook | `layer.mlp.down_proj` pre-hook (`silu(gate) * up` space, width `9216`); norm-matched random controls injected at `layer.mlp.down_proj` output with exact equal L2 residual push |
| Dose calibration unit | Multiples of `resid_p50(L)`: median residual stream L2 norm leaving layer `L` over reference text (position 0 attention sink excluded) |
| MPS / Colab hardening | `HF_DEACTIVATE_ASYNC_LOAD=1` on Apple Silicon MPS; `m.model.visual = None`; auto-selects `bf16` on L4/A100 and `fp16` (or optional 4-bit NF4) on T4 16GB |

---

## 2. Central Scientific Hypotheses & Mechanistic Routing Subtleties

Modern hybrid architectures like Qwen 3.5 pair **24 recurrent Gated DeltaNet layers** (fixed-size state matrix $S_t = \operatorname{diag}(d_t) S_{t-1} + \beta_t (v_t - S_{t-1} k_t) k_t^\top$) with **8 periodic Full-Attention layers** (uncompressed KV cache). Prior interpretability work sweeps MLP neurons assuming uniform propagation across layers, ignoring two structural questions:

1. **Hypothesis H1 (Immediate Steering Sensitivity & Null-Control Separation):**  
   At matched network depth (`L14` vs `L15` mid-network; `L22` vs `L23` late-concept regime), real MLP neurons exceed norm-matched random directions (`null_pct >= 0.95` lift) on next-token causal shift (`KL` and `max Δprob = exp(alt) - exp(base)`), while high doses (`+1.5×` residual norm) induce distinct-4-gram repetition collapse faster for aligned real neurons than for isotropic random controls.

2. **Hypothesis H2 (Long-Context Steering Persistence Asymmetry):**  
   When an intervention is localized strictly to a trigger span `[t0..t1]` and turned **OFF** during neutral distractors of length $d \in \{64, 256, 1024, 4096\}$ and during the final probe query, causal survival depends on **which sequence-mixing bottleneck immediately captures the perturbed residual stream**:
   - In `mlp_down` hook mode:
     - Perturbing a DeltaNet layer's MLP (`L14.mlp` or `L22.mlp`) writes directly into the residual stream immediately **before** a **Full-Attention layer** (`L15` or `L23`), allowing the Full-Attention KV cache to store and retrieve the perturbed `[t0..t1]` state losslessly across long $d$.
     - Perturbing a Full-Attention layer's MLP (`L15.mlp` or `L23.mlp`) writes into the residual stream immediately **before three consecutive Gated DeltaNet layers** (`L16..18` or `L24..26`), forcing the perturbation to traverse decaying recurrent states before reaching the next Full-Attention block (`L19` or `L27`).
   - Testing BOTH `--hook-mode mlp_down` and `--hook-mode attn_out` separates "which layer's MLP was steered" from "which attention mechanism carried the perturbation forward."

---

## 3. Experimental Protocol & Metrics

### Experiment 1 — Paired Layer Steering Sweep with Interleaved Null Controls
- **Pairs:** `(L14 DeltaNet, L15 Full-Attn)` and `(L22 DeltaNet, L23 Full-Attn)` (with `L22 N2742` included as positive control when running on `Qwen/Qwen3.5-4B`).
- **Doses:** `[-0.8, +0.5, +0.8, +1.5]` × `resid_p50(L)`.
- **Controls:** `N` interleaved norm-matched random directions distributed uniformly across the unit list (so any prefix or checkpoint has equal null representation).
- **Metrics:**
  - Next-token KL divergence: $D_{\mathrm{KL}}(P_{\mathrm{base}} \| P_{\mathrm{alt}})$ in nats.
  - Impact-weighted vocabulary shift: $\Delta\mathrm{prob}(v) = \exp(\ell_{\mathrm{alt}}(v)) - \exp(\ell_{\mathrm{base}}(v))$ (ranked by absolute probability delta, not log-ratio, to eliminate far-tail noise).
  - Repetition collapse: unique 4-gram ratio (`distinct4`) and fraction of rollouts with `distinct4 < 0.75`.
  - Null-control calibration: per-neuron `null_pct` (share of random controls strictly below the neuron's coherent-window causal shift) and fraction exceeding control `p95`.

### Experiment 2 — Long-Context Steering Persistence & Decay Curve
- **Windowed intervention:** Hook active strictly on trigger span `[t0..t1]` at calibrated dose `+0.8× resid_p50(L)`; identically zero during the neutral distractor (`d` tokens) and probe query.
- **Distractor spans:** `d ∈ [64, 256, 1024, 4096]` (T4 16GB fp16 auto-caps at `2048` unless 4-bit is active; L4/A100 run full `4096`).
- **Metrics:**
  - `KL(L, d)` and `max Δprob(L, d)` at the final probe token, compared against matched random controls (`null_pct(L, d)`).
  - Downstream final-layer relative L2 residual shift `||h_steered - h_base||_2 / ||h_base||_2`.
  - Log-linear exponential decay fit $\mathrm{KL}(d) = A \exp(-d / \tau)$ yielding fitted half-life $d_{1/2} = \tau \ln 2$ (tokens), log-space $R^2$, and empirical retention ratio $R = \mathrm{KL}(d_{\max}) / \mathrm{KL}(d_{\min})$.

---

## 4. Pre-Committed Falsification Criteria ("What Would Change My Mind")

Before running GPU sweeps on `Qwen/Qwen3.5-4B`, we pre-commit the exact outcomes that falsify each claim:

1. **Falsification of H1 (Null-Control Lift):**
   - *What would change my mind:* If real neurons' coherent-window causal KL or `max Δprob` fails to beat matched random controls (`mean_null_pct <= 0.55` OR `< 10%` of real neurons exceed random-control `p95` across paired layers), then single-neuron next-token steering is indistinguishable from generic residual norm perturbation — *H1 is dead*.
2. **Falsification of H2 (Hybrid Persistence Asymmetry):**
   - *What would change my mind:* If empirical retention ratio $R(4096 / 64) = \mathrm{KL}(4096)/\mathrm{KL}(64)$ differs by **less than 1.25×** between DeltaNet-preceding (`L14`, `L22`) and Full-Attention-preceding (`L15`, `L23`) injections across **both** `mlp_down` and `attn_out` hook modes — OR if the asymmetry disappears after normalizing by the matched random-control decay curve — then hybrid layer type does **not** materially govern long-context steering persistence (e.g., because the residual stream bypasses DeltaNet decay directly to later Full-Attention layers) — *H2 is dead*.
3. **Instrument Sanity Gate (Zero-Leakage Negative Control):**
   - *What would invalidate the harness:* If windowed steering applied strictly at `[t0..t1]` in the final layer `L31.mlp` produces non-zero `KL(L31, d) > 1e-6` at the final probe token (where no downstream sequence-mixing layer exists), the span mask has a token-alignment bug and all persistence numbers are invalid until fixed.

---

## 5. Run Commands

```bash
# 1. Local zero-download CPU smoke test (<5 seconds) + plot generation
python3 probe_persistence.py --smoke-test --orx --out results/smoke_metrics.json
python3 plot_results.py --input results/smoke_metrics.json --out-dir results/plots

# 2. Unit test suite
python3 -m unittest discover -s tests -v

# 3. Live Google Colab GPU run (T4 / L4 / A100 auto-configured)
python3 probe_persistence.py \
  --model Qwen/Qwen3.5-4B \
  --pairs 14:15,22:23 \
  --n-neurons 16 \
  --n-controls 16 \
  --orx \
  --out results/persistence_metrics.json
python3 plot_results.py --input results/persistence_metrics.json --out-dir results/plots
```
