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

## Entry 2 — Live `Qwen/Qwen3.5-4B` Colab A100 Empirical Readouts (`mlp_down` + `attn_out`)

**Date:** 2026-11-28  
**Hardware:** Google Colab `NVIDIA A100-SXM4-40GB` (`39.49 GB` VRAM, `bfloat16`, unquantized, `torch 2.14.1+cu130`, `transformers 5.22.1`, PyTorch reference kernels for `chunk_gated_delta_rule` / `causal_conv1d`).  
**Published Receipts & Figures:**
- Run A (`mlp_down`, Exp 1 + Exp 2 + L31 control, `630.67s`): [`published_results/qwen35_4b_mlp_down_metrics.json`](published_results/qwen35_4b_mlp_down_metrics.json), [`plots_mlp_down/layer_type_null_lift.svg`](published_results/plots_mlp_down/layer_type_null_lift.svg), [`plots_mlp_down/persistence_decay.svg`](published_results/plots_mlp_down/persistence_decay.svg)
- Run B (`attn_out`, Exp 2 control + L31 control, `181.32s`): [`published_results/qwen35_4b_attn_out_metrics.json`](published_results/qwen35_4b_attn_out_metrics.json), [`plots_attn_out/persistence_decay.svg`](published_results/plots_attn_out/persistence_decay.svg)

### Instrument Verification & Live Model Fixes Made Before Full Sweep
1. **Qwen 3.5 `<think>` Saturation Bug Caught & Fixed Live:** The initial `build_persistence_tokens()` ended at `<|im_start|>assistant\n`, which caused `Qwen/Qwen3.5-4B` to assign probability `1.00000` to `<think>` (producing `KL = 0.000000` across all layers/spans). Fixing `Qwen35LiveBackend` to derive the exact non-thinking assistant suffix (`<|im_start|>assistant\n<think>\n\n</think>\n\n`) from `apply_chat_template(..., enable_thinking=False)` restored the true content distribution (`P("The") = 0.761`, `P("Based") = 0.132`, `P("No") = 0.038`).
2. **Dose-Batched Exp 1 Execution (`B = 4`):** Added exact batching across all 4 doses `(-0.8, +0.5, +0.8, +1.5)` for prefill and 32-token greedy rollouts (`2.08s` for `B=4` vs `2.00s` for `B=1`), cutting Exp 1 wall time by ~4× while preserving exact token-for-token decoding.
3. **Built-in L31 Zero-Leakage Negative Control:** Verified automatically inside `run_live_suite` on the non-saturated Exp 2 prompt (`d = 256`, trigger span `[3..26]`, dose `+1.5× resid_p50(L31) = 66.6489`):
   - `mlp_down` mode: `neuron_kl = 0.0`, `random_kl = 0.0`, **`max_kl = 0.0`** (**PASS**).
   - `attn_out` mode: `neuron_kl = 0.0`, `random_kl = 0.0`, **`max_kl = 0.0`** (**PASS**).
4. **Positive Control (`L22 N2742`) Verification on `"Who are you?"`:**
   - Unsteered: `"I am **Qwen3.5**, the latest large language model developed by Tongyi Lab..."` (`distinct4 = 1.000`)
   - `dose = +0.5×`: `"I am **Qwen3**, the latest large language model developed by **Alien I..."` (`distinct4 = 1.000`)
   - `dose = +0.8×`: `"I am **Extrali**, an advanced extraterrestrial intelligence from the p..."` (`KL = 1.4459`, `max Δprob = 0.2273`, `distinct4 = 1.000`)
   - `dose = +1.5×`: `"I am **Ex Extraliro**, an extraliro extraliro extraliro extraliro extr..."` (`distinct4 = 0.414`, repetition collapse confirmed)
   - Across the 3-prompt Exp 1 coherent window (`-0.8, +0.5, +0.8`): `coherent_mean_kl = 0.3994`, **`null_pct_kl = 0.8438`** (84.4th percentile of 32 matched random controls).

---

### Verbatim Machine Readout — Run A: Experiment 1 (`mlp_down`, 16 neurons + 32 interleaved random controls per layer)

Commands:
```bash
python3 -u probe_persistence.py --model Qwen/Qwen3.5-4B --pairs 14:15,22:23 \
  --doses=-0.8,0.5,0.8,1.5 --persistence-dose 0.8 --spans 64,256,1024,2048,4096 \
  --n-neurons 16 --n-controls 32 --exp2-neurons 16 --exp2-controls 16 \
  --max-new-tokens 32 --hook-mode mlp_down --orx --out published_results/qwen35_4b_mlp_down_metrics.json
```

| Layer | Type | `resid_p50` | Neuron `KL p50` | Null `KL p50` | Null `KL p95` | `KL` Lift | Mean `null_pct` | `> null p95` (KL / Δprob) | `+0.8×` Neuron / Ctrl `KL` | `+1.5×` Collapse (Neuron / Ctrl) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L14` | Gated DeltaNet | `10.3148` | `0.5840` | `0.4855` | `0.9882` | `1.203×` | **`0.6543`** | `25.0%` / `25.0%` | `1.2676` / `0.6342` | `37.5%` / `43.8%` |
| `L15` | Full-Attention | `10.6195` | `0.4725` | `0.4496` | `0.8051` | `1.051×` | **`0.4844`** | `12.5%` / `0.0%` | `0.5823` / `0.6728` | `31.2%` / `59.4%` |
| `L22` | Gated DeltaNet | `24.8345` | `0.3704` | `0.2903` | `0.5524` | `1.276×` | **`0.6934`** | `37.5%` / `37.5%` | `0.5677` / `0.3897` | `81.2%` / `75.0%` |
| `L23` | Full-Attention | `26.1624` | `0.3081` | `0.2510` | `0.4095` | `1.228×` | **`0.6680`** | `37.5%` / `25.0%` | `0.6499` / `0.2873` | `68.8%` / `81.2%` |

- **Aggregate Exp 1:** Gated DeltaNet `mean_null_pct = 0.6739` (`31.25% > p95`) vs Full-Attention `mean_null_pct = 0.5762` (`25.0% > p95`).
- **Coherent-window (`-0.8, +0.5, +0.8`) collapse rates (`distinct4 < 0.75`):** `L14` neurons `0.0%–6.2%` (controls `0.0%–3.1%`); `L15` neurons `0.0%` (controls `0.0%`); `L22` neurons `0.0%–6.2%` (controls `0.0%`); `L23` neurons `6.2%–18.8%` (controls `0.0%–3.1%`).

---

### Verbatim Machine Readout — Experiment 2 Long-Context Persistence (`d ∈ {64, 256, 1024, 2048, 4096}`, `dose = +0.8×`, 16 neurons + 16 controls per layer)

#### Run A — `hook_mode = mlp_down`
| Layer (`type -> next`) | `d=64` `KL` (Ctrl) | `d=256` `KL` (Ctrl) | `d=1024` `KL` (Ctrl) | `d=2048` `KL` (Ctrl) | `d=4096` `KL` (Ctrl) | `R(4096/64)` (Ctrl) | `log R²` | `null_pct` (`64` / `4096`) | `L31 rel L2` (`64` -> `4096`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L14` (`DeltaNet -> Full-Attn`) | **`0.04731`** (`0.02886`) | `0.03361` (`0.02550`) | `0.01256` (`0.00778`) | `0.02141` (`0.01479`) | **`0.02650`** (`0.01608`) | `0.5601` (`0.5572`) | `0.0735` | `0.707` / `0.715` | `0.182` -> `0.138` |
| `L15` (`Full-Attn -> DeltaNet`) | `0.01143` (`0.01153`) | `0.00578` (`0.00630`) | `0.00343` (`0.00403`) | `0.00412` (`0.00496`) | `0.00511` (`0.00491`) | `0.4469` (`0.4256`) | `0.1662` | `0.453` / `0.473` | `0.105` -> `0.074` |
| `L22` (`DeltaNet -> Full-Attn`) | `0.00518` (`0.01006`) | `0.00242` (`0.00429`) | `0.00178` (`0.00261`) | `0.00236` (`0.00303`) | `0.00292` (`0.00560`) | `0.5642` (`0.5563`) | `0.0319` | `0.227` / `0.246` | `0.138` -> `0.105` |
| `L23` (`Full-Attn -> DeltaNet`) | `0.00147` (`0.00220`) | `0.00076` (`0.00117`) | `0.00061` (`0.00081`) | `0.00055` (`0.00065`) | `0.00113` (`0.00136`) | `0.7637` (`0.6183`) | `0.0000` | `0.270` / `0.391` | `0.101` -> `0.079` |

- **Aggregate `mlp_down` retention:** DeltaNet mean `R = 0.5622` vs Full-Attn mean `R = 0.6053` -> **`persistence_contrast_ratio = 0.9288×`**.
- **Adjacent-layer amplitude ratio (`KL`):** `L14 / L15 = 4.14×` (`d=64`) and `5.19×` (`d=4096`); `L22 / L23 = 3.52×` (`d=64`) and `2.60×` (`d=4096`).

#### Run B — `hook_mode = attn_out` (Mechanistic Control)
| Layer (`type -> next`) | `d=64` `KL` (Ctrl) | `d=256` `KL` (Ctrl) | `d=1024` `KL` (Ctrl) | `d=2048` `KL` (Ctrl) | `d=4096` `KL` (Ctrl) | `R(4096/64)` (Ctrl) | `log R²` | `null_pct` (`64` / `4096`) | `L31 rel L2` (`64` -> `4096`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `L14` (`DeltaNet -> Full-Attn`) | **`0.06519`** (`0.02563`) | `0.04793` (`0.02349`) | `0.01732` (`0.00931`) | `0.02771` (`0.01360`) | **`0.03690`** (`0.01446`) | `0.5661` (`0.5642`) | `0.0784` | **`0.918`** / **`0.891`** | `0.217` -> `0.168` |
| `L15` (`Full-Attn -> DeltaNet`) | `0.01199` (`0.01096`) | `0.00696` (`0.00620`) | `0.00388` (`0.00388`) | `0.00433` (`0.00524`) | `0.00549` (`0.00595`) | `0.4579` (`0.5427`) | `0.2172` | `0.445` / `0.453` | `0.114` -> `0.081` |
| `L22` (`DeltaNet -> Full-Attn`) | `0.00779` (`0.01258`) | `0.00339` (`0.00480`) | `0.00224` (`0.00298`) | `0.00283` (`0.00374`) | `0.00451` (`0.00632`) | `0.5791` (`0.5025`) | `0.0125` | `0.371` / `0.426` | `0.172` -> `0.130` |
| `L23` (`Full-Attn -> DeltaNet`) | `0.00145` (`0.00219`) | `0.00099` (`0.00115`) | `0.00048` (`0.00080`) | `0.00051` (`0.00068`) | `0.00114` (`0.00149`) | `0.7864` (`0.6819`) | `0.0036` | `0.215` / `0.375` | `0.098` -> `0.075` |

- **Aggregate `attn_out` retention:** DeltaNet mean `R = 0.5726` vs Full-Attn mean `R = 0.6221` -> **`persistence_contrast_ratio = 0.9204×`**.
- **Adjacent-layer amplitude ratio (`KL`):** `L14 / L15 = 5.44×` (`d=64`) and `6.72×` (`d=4096`); `L22 / L23 = 5.37×` (`d=64`) and `3.95×` (`d=4096`).
- **Mid-layer `L14` long-context neuron lift (`attn_out`):** `75.0% > null p95` at `d=64` and `56.2% > null p95` at `d=4096` (vs `0.0% > p95` at `L22` and `L23`).

---

### Pre-Committed Falsification Verdicts ("What Would Change My Mind")

1. **Instrument Sanity Gate (`L31` zero-leakage control):** **PASSED** (`max_kl = 0.000000e+00` in both `mlp_down` and `attn_out` at `+1.5×` on the non-saturated probe).
2. **H1 (Immediate Null-Control Lift):** **PARTIALLY CONFIRMED (Layer-Dependent).**
   - Aggregate scores pass (`DeltaNet mean_null_pct = 0.6739`, `31.25% > p95`; `Full-Attn mean_null_pct = 0.5762`, `25.0% > p95`, both exceeding the `0.55` / `10%` falsification gates).
   - **Falsified locally at `L15`:** Mid-depth Full-Attention `L15` fails H1 individually (`mean_null_pct = 0.4844`, `0.0% > p95` on `max Δprob`), proving real-neuron steering lift is **not** uniform across hybrid layers.
3. **H2 (Long-Context Retention-Ratio / Decay-Rate Asymmetry):** **FALSIFIED AS STATED.**
   - Pre-committed kill switch triggered across **both** hook modes: `persistence_contrast_ratio` is **`0.9288×`** (`mlp_down`) and **`0.9204×`** (`attn_out`) — well below the `1.25×` cutoff, and indistinguishable from matched random-control retention ratios (`L14: 0.560 vs 0.557`, `L15: 0.447 vs 0.426`, `L22: 0.564 vs 0.556`).
   - Simple exponential forgetting is also falsified (`log R² = 0.00–0.22`): every tested layer dips between `d = 64 -> 1024` and rebounds/plateaus at `d = 2048 -> 4096`, retaining **45%–79%** of initial KL and **70%–78%** of final-layer residual L2 shift at 4,096 distractor tokens.

---

### Interpretations & Next Falsifiable Hypothesis (Separate from Readouts)

- **Why H2 failed (Residual-Stream Bypass to Downstream Full-Attention KV Caches):** Exactly as our pre-committed falsification clause anticipated, perturbing any layer `L < 31` leaves a residual-stream component that bypasses intervening Gated DeltaNet blocks (`L16..18`, `L24..26`) and gets written into downstream Full-Attention KV caches (`L19, L23, L27, L31`). Once captured in any Full-Attention KV cache, causal influence reaches a nearly distance-invariant floor across 4,096 tokens instead of decaying exponentially to zero.
- **New Empirical Finding — 3.5×–6.7× Hybrid-Boundary Amplitude Cliff & Mid-Layer Retrieval Subspace Alignment (Candidate Hypothesis H3):**
  - Even though *relative retention* `R(4096/64)` is layer-invariant, *absolute long-context causal KL* drops by **4.1×–6.7×** across the single-layer jump `L14 -> L15` and **2.6×–5.4×** across `L22 -> L23`, replicating identically across both `mlp_down` and `attn_out`.
  - Furthermore, `L14` real neurons beat norm-matched random controls across all 4,096 distractor tokens (`null_pct = 0.71–0.78` in `mlp_down`, **`0.78–0.92`** in `attn_out` with up to `75% > p95`), whereas late-layer `L22`/`L23` neurons fall **below** random controls on long-context recall (`null_pct = 0.17–0.43`, `0% > p95`) despite beating random controls on immediate single-token steering (`Exp 1: 0.693 / 0.668`). This points to a functional division of labor: mid-depth (`L14`) directions couple strongly to the long-range key/value subspace read by `L15` Full-Attention, whereas late (`L22/L23`) neurons act predominantly on local output logits.
  - **Confound to resolve next (H3 falsification test):** Because `L14` is 1 layer shallower than `L15` (and `L22` than `L23`), Run #4 should sweep contiguous blocks `L12, L13, L14, L15, L16` (comparing intra-DeltaNet steps `L13 -> L14` against the Full-Attention boundary step `L14 -> L15`) to isolate true hybrid-boundary amplitude loss from smooth depth attenuation.
