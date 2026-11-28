# Mechanistic Interpretability

Personal OpenResearch workspace for mechanistic interpretability tools, causal steering experiments, and agentic research-instrument design.

## Featured Experiment: Causal Steering Persistence Across Qwen 3.5 Hybrid Layers

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/danialhasan/mechanistic-interpretability/blob/main/experiments/deltanet-vs-attention-steering/notebooks/qwen35_deltanet_vs_attention_colab.ipynb)

**[`experiments/deltanet-vs-attention-steering/`](experiments/deltanet-vs-attention-steering/)** investigates how causal neuron steering propagates and persists across `Qwen/Qwen3.5-4B`'s 3:1 hybrid architecture (**24 Gated DeltaNet** `linear_attention` layers vs **8 Full-Attention** `self_attn` layers at indices `[3, 7, 11, 15, 19, 23, 27, 31]`):

- **Hypothesis:** Under calibrated residual-norm doses (`-0.8, +0.5, +0.8, +1.5 × resid_p50`) benchmarked against interleaved norm-matched random directions (`null_pct`), localized trigger-window `[t0..t1]` steering persists asymmetrically across long neutral distractor spans (`d ∈ [64, 256, 1024, 4096]`) depending on whether the perturbed residual stream immediately enters a Full-Attention KV cache (`L14→L15`, `L22→L23`) vs three consecutive decaying Gated DeltaNet recurrent states (`L15→L16..18`, `L23→L24..26`). See [`program.md`](experiments/deltanet-vs-attention-steering/program.md) for pre-committed *"What would change my mind"* falsification criteria.
- **Experiment 1:** Paired adjacent layer steering sweep (`L14 vs L15`, `L22 vs L23`) with interleaved norm-matched random controls, next-token `Δprob = exp(alt) - exp(base)` ranking, KL divergence, and distinct-4-gram repetition collapse.
- **Experiment 2:** Windowed `[t0..t1]` long-context persistence & exponential half-life decay curve (`KL(L, d)`, `max Δprob(L, d)`, downstream residual shift).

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
