# Mechanistic Interpretability

Personal OpenResearch workspace for mechanistic interpretability tools, causal steering experiments, and agentic research-instrument design.

## Contents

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
