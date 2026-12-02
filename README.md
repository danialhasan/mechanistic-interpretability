# Mechanistic Interpretability

Personal OpenResearch workspace for mechanistic interpretability tools, causal steering experiments, and agentic research-instrument design.

## Featured Experiment: Causal Steering Persistence Across Qwen 3.5 Hybrid Layers

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danialhasan/mechanistic-interpretability/blob/main/experiments/deltanet-vs-attention-steering/notebooks/qwen35_deltanet_vs_attention_colab.ipynb)

**[`experiments/deltanet-vs-attention-steering/`](experiments/deltanet-vs-attention-steering/)** investigates how causal neuron steering propagates and persists across `Qwen/Qwen3.5-4B`'s 3:1 hybrid architecture (**24 Gated DeltaNet** `linear_attention` layers vs **8 Full-Attention** `self_attn` layers at indices `[3, 7, 11, 15, 19, 23, 27, 31]`).

### Live `Qwen/Qwen3.5-4B` Empirical Results (NVIDIA A100-SXM4-40GB, `bfloat16`)

Executed live across paired adjacent layers `L14:L15` (mid-depth) and `L22:L23` (late-concept) with interleaved norm-matched random controls (`16 neurons + 32 controls` in Exp 1; `16 neurons + 16 controls` across `d ∈ {64, 256, 1024, 2048, 4096}` distractor tokens in Exp 2 for both `mlp_down` and `attn_out` hook modes, plus built-in `L31` zero-leakage negative controls):

| Claim / Gate | Pre-Committed Criterion | Live `Qwen/Qwen3.5-4B` Readout | Verdict |
|---|---|---|---|
| **Sanity Gate (`L31` Zero-Leakage)** | `KL(L31, [t0..t1]) <= 1e-6` at `+1.5×` | `mlp_down`: **`0.000000`** \| `attn_out`: **`0.000000`** | **PASS** |
| **H1 (Immediate Null-Control Lift)** | `mean_null_pct > 0.55` & `>=10% > p95` | DeltaNet: **`0.674`** (`31.2% > p95`) \| Full-Attn: **`0.576`** (`25.0% > p95`) — *but `L15` fails alone (`0.484`, `0% > p95 Δprob`)* | **PARTIAL** |
| **H2 (Decay / Retention Asymmetry)** | `R(4096/64)` contrast `>= 1.25×` over controls | `mlp_down`: **`0.929×`** (`0.562` vs `0.605`) \| `attn_out`: **`0.920×`** (`0.573` vs `0.622`); non-exponential (`log R² <= 0.22`) | **FALSIFIED** |
| **New Finding (Boundary Amplitude Cliff)** | Adjacent-layer long-context KL jump (`+0.8×`) | `L14/L15`: **`4.1×–5.2×`** (`mlp_down`), **`5.4×–6.7×`** (`attn_out`) \| `L22/L23`: **`2.6×–4.3×`** (`mlp_down`), **`4.0×–5.4×`** (`attn_out`) | **H3 QUEUED** |

**Key empirical takeaways** (full verbatim tables & receipts in [`research_log.md`](experiments/deltanet-vs-attention-steering/research_log.md) and [`published_results/`](experiments/deltanet-vs-attention-steering/published_results/)):
- **Residual-stream bypass defeats exponential forgetting:** Trigger-window perturbations do *not* decay exponentially to zero across 4,096 neutral distractor tokens; all four layers dip from `64 → 1024` tokens and then plateau/rebound to **45%–79%** of initial KL (`70%–78%` of final-layer residual shift) via downstream Full-Attention KV caches (`L19, L23, L27, L31`).
- **4×–6.7× amplitude cliff + mid-layer retrieval alignment:** Injecting immediately upstream of a Full-Attention layer (`L14 → L15`, `L22 → L23`) yields **3×–6.7× larger** absolute long-context causal shift than injecting immediately upstream of three DeltaNet layers (`L15 → L16..18`, `L23 → L24..26`). At `L14`, real neurons strongly beat norm-matched random directions even after 4,096 distractors (`null_pct = 0.715` `mlp_down`, **`0.891`** `attn_out` with `56.2% > p95`), whereas late `L22/L23` neurons fall *below* random controls on long-context recall (`null_pct = 0.25–0.43`) despite beating them on immediate steering (`0.693 / 0.668`).

#### Experiment 1 — Paired Layer Steering Sweep (`mlp_down`, `16 neurons + 32 controls / layer`)

![Paired Layer Steering Sweep: Null-Control Lift & Repetition Collapse](experiments/deltanet-vs-attention-steering/published_results/plots_mlp_down/layer_type_null_lift.svg)

#### Experiment 2 — Long-Context Causal Steering Persistence (`d = 64..4096`, `mlp_down` & `attn_out` control)

![Long-Context Causal Steering Persistence (mlp_down)](experiments/deltanet-vs-attention-steering/published_results/plots_mlp_down/persistence_decay.svg)

![Long-Context Causal Steering Persistence (attn_out control)](experiments/deltanet-vs-attention-steering/published_results/plots_attn_out/persistence_decay.svg)

### CLI Quick Start

```bash
cd experiments/deltanet-vs-attention-steering

# 1. Zero-download local CPU smoke test (<5s) + publication SVG charts
python3 probe_persistence.py --smoke-test --orx --out results/smoke_metrics.json
python3 plot_results.py --input results/smoke_metrics.json --out-dir results/plots

# 2. Run unit & end-to-end verification tests
python3 -m unittest discover -s tests -v

# 3. Live Qwen/Qwen3.5-4B GPU run (auto-detects Colab T4 / L4 / A100 or Apple MPS)
python3 probe_persistence.py \
  --model Qwen/Qwen3.5-4B \
  --pairs 14:15,22:23 \
  --n-neurons 16 \
  --n-controls 16 \
  --orx \
  --out results/persistence_metrics.json
python3 plot_results.py --input results/persistence_metrics.json --out-dir results/plots
```

## Contents

- [experiments/character-count-manifolds/](experiments/character-count-manifolds/) : Independent live-silicon replication of Simplex (Dec 2026) *"What does it take to find a feature manifold?"* (Apple MPS toy line-wrap theory, 1B-token Gemma-2-9B L11 SAE 5-metric Leiden clustering, `Qwen/Qwen3-8B-Base` A100 hex periodic manifold & hard top-50 PC causal falsification) plus original 72-visit looped-depth extension on `thinkingmachines/TML-d24-varloop-research` discovering **Task-Selective Recurrence** (prose Pass-1 fixed point vs. 2.8x growing Hex Period-8 clockwork).
- [experiments/deltanet-vs-attention-steering/](experiments/deltanet-vs-attention-steering/) — Colab-ready Qwen 3.5 Gated DeltaNet vs Full-Attention steering persistence suite (`probe_persistence.py`, `plot_results.py`, 1-click Colab notebook, OpenResearch `orx/` spec, unit tests, and research log).
- [notes/neuron-explorer-patterns.md](notes/neuron-explorer-patterns.md) — Architectural distillation of [`lyramakesmusic/neuron-explorer`](https://github.com/lyramakesmusic/neuron-explorer) (steering-first 3D workbench for `Qwen3.5-4B`), Apple Silicon MPS feasibility notes, and five reusable Instrument-as-MCP + falsification methodology patterns for autonomous research loops.

## Local `neuron-explorer` Clone (`repos/`, gitignored)

```bash
git clone --depth 1 https://github.com/lyramakesmusic/neuron-explorer.git repos/neuron-explorer
cd repos/neuron-explorer
uv sync --python 3.13

# Cache-only mode (196 MB pre-baked lenses/connections, <500 MB RAM, no model download)
EXPLORER_NO_MODEL=1 uv run python explorer/server.py

# Live local MPS mode (downloads ~9 GB Qwen/Qwen3.5-4B bf16)
uv run python explorer/server.py
```
