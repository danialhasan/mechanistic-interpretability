# Research Log — Causal Steering Persistence Across Qwen 3.5 Hybrid Layers

Append-only experimental log following evidence-separated methodology: verbatim machine readouts stay distinct from interpretations, and pre-committed falsification criteria govern every hypothesis.

---

## Entry 0 — Experiment Framing & Pre-Committed Falsification Criteria

**Date:** 2026-11-28  
**Status:** Harness verified locally via CPU synthetic hybrid smoke test; queued for Google Colab GPU (`Qwen/Qwen3.5-4B`).

### Verified `Qwen/Qwen3.5-4B` Architectural Facts
- Confirmed from HuggingFace `Qwen/Qwen3.5-4B/config.json` and `neuron-explorer` (`explorer/runtime.py`, `sweep/steer_sweep.py`):
  - **32 layers** (`0..31`), `hidden_size = 2560`, `intermediate_size = 9216`, `vocab_size = 248320`, `full_attention_interval = 4`.
  - **8 Full-Attention layers (`self_attn`, `o_proj`):** `[3, 7, 11, 15, 19, 23, 27, 31]` (16 Q heads, 4 KV heads, `head_dim = 256`, output-gated, `partial_rotary_factor = 0.25`).
  - **24 Gated DeltaNet layers (`linear_attn`, `out_proj`):** `[0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30]` (16 key heads × 128, 32 value heads × 128, causal conv1d kernel 4).
  - **No FFN `layer_scale`:** confirmed (`layer_scale` absent / false), so additive perturbation at `mlp.down_proj` pre-hook is mathematically exact for single-neuron steering, and norm-matched random-direction controls at `mlp.down_proj` post-hook match exact residual L2 push norm `|dose| * resid_p50(L)`.
  - **Positive control neuron:** `L22 N2742` (pinned in live sweeps when layer 22 is evaluated).

### Mechanistic Design Catch (Recorded Before First GPU Run)
- Because each transformer block applies sequence mixing **before** its SwiGLU MLP, steering `L14.mlp` (a DeltaNet block) writes into the residual stream immediately **upstream of `L15` (Full-Attention)**, whereas steering `L15.mlp` (a Full-Attention block) writes into the residual stream immediately **upstream of `L16, L17, L18` (three consecutive Gated DeltaNet blocks)**.
- Therefore, `probe_persistence.py` explicitly records `next_layer_type` for every tested layer AND supports both `--hook-mode mlp_down` (neuron-explorer canonical SwiGLU locus) and `--hook-mode attn_out` (direct attention output projection locus) so we can cleanly separate MLP-site vs attention-carrier persistence.

### What Would Change My Mind (Pre-Committed)
1. **H1 dies** if real neurons fail to exceed interleaved norm-matched random controls (`mean_null_pct <= 0.55` or `< 10%` above random `p95`) in paired layers `(14, 15)` and `(22, 23)`.
2. **H2 dies** if long-context persistence retention ratio $R(4096/64)$ differs by `< 1.25×` between DeltaNet-adjacent and Full-Attention-adjacent sites across both `mlp_down` and `attn_out` hook modes (or collapses to parity once normalized by random-control decay).
3. **Harness fails audit** if a negative-control windowed push at `L31.mlp` (`[t0..t1]`) leaks any `KL > 1e-6` to the final probe token.

---

## Entry 1 — Local CPU Synthetic Hybrid Smoke Test Receipt

**Command:**
```bash
python3 probe_persistence.py --smoke-test --orx --out results/smoke_metrics.json
python3 plot_results.py --input results/smoke_metrics.json --out-dir results/plots
```

**Purpose:** End-to-end verification of the complete statistical pipeline (calibrated `resid_p50` scaling, interleaved norm-matched random controls, `Δprob = exp(alt) - exp(base)` ranking, KL divergence, distinct-4-gram repetition collapse, windowed `[t0..t1]` persistence decay fitting, `::orx::` JSON telemetry, JSON receipt schema, and vector SVG chart generation) with **zero model weight downloads** on a deterministic 10-layer 3:1 synthetic Gated DeltaNet + Full-Attention transformer.

**Verbatim Readout (`synthetic-hybrid-3to1-10L`, CPU, `elapsed = 4.16s`):**
- **Exp 1 Null Lift:** DeltaNet `mean_null_pct = 0.625` (`37.5% > p95`), Full-Attn `mean_null_pct = 0.625` (`25.0% > p95`).
- **Exp 2 Persistence (`mlp_down`, trigger `[1..6]`, spans `8, 16, 32, 64`):**
  - `L2` (`linear_attention -> full_attention`): `retention = 0.2941`, fitted `t_1/2 = 54.32 tok`
  - `L3` (`full_attention -> linear_attention`): `retention = 0.1182`, fitted `t_1/2 = 22.65 tok`
  - `L6` (`linear_attention -> full_attention`): `retention = 0.1662`, fitted `t_1/2 = 29.31 tok`
  - `L7` (`full_attention -> linear_attention`, followed only by `L8, L9` DeltaNet): `retention = 0.0000`, fitted `t_1/2 = 3.30 tok` (`log R^2 = 0.9852`)
  - Aggregate contrast ratio: `3.8934×` (`DeltaNet->Full-Attn` mean retention `0.2301` vs `Full-Attn->DeltaNet` `0.0591`).
- **Zero-Leakage Negative Control (`L9` last-layer MLP windowed `[1..6]`):** `KL = 0.0000000000` (PASS).

*(Live `Qwen/Qwen3.5-4B` GPU receipts from Google Colab will be appended below as Entry 2+ without overwriting synthetic smoke baselines.)*

---

## Entry 2 — Google Colab Live `Qwen/Qwen3.5-4B` Run (Pending GPU Execution)

- **Notebook:** `notebooks/qwen35_deltanet_vs_attention_colab.ipynb`
- **Planned runs:**
  1. `mlp_down` paired sweep + long-context persistence (`pairs=14:15,22:23`, `spans=64,256,1024,4096`, `n_neurons=16`, `n_controls=16`).
  2. `attn_out` control sweep (`pairs=14:15,22:23`, `spans=64,256,1024,4096`) to disentangle MLP-to-next-attention routing from attention-block output persistence.
  3. Negative-control leakage check at `L31` (`mlp_down`, windowed `[t0..t1]`, expected `KL == 0.0`).
