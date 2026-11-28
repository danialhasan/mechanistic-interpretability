# Neuron Explorer: Instrument-as-MCP & Falsification Architecture Notes

Architectural distillation of [`lyramakesmusic/neuron-explorer`](https://github.com/lyramakesmusic/neuron-explorer) (HEAD `7ec363d`), analyzing its steering-first 3D interpretability workbench for `Qwen/Qwen3.5-4B`, Apple Silicon local MPS feasibility, and five concrete engineering patterns worth reusing across autonomous research harnesses and `OpenResearch` loops.

---

## 1. System Overview & Apple Silicon Readiness

### What Ships In-Repo vs. What Downloads on Launch

`neuron-explorer` is a steering-first interpretability workbench for `Qwen/Qwen3.5-4B` (32 layers, 9,216 SwiGLU MLP neurons/layer, hidden size 2,560, 3:1 linear Gated DeltaNet to full-attention layers). A shallow clone is **363 MB**, cleanly split between precomputed offline indexes and optional GPU/HF artifacts:

| Layer | Status in Repo | Size / Footprint | What It Powers |
| --- | --- | --- | --- |
| Precomputed caches (`explorer/cache/`) | **Ships in repo** | **196 MB** (9 files: `connections.npz` 52M, `steer_index.npz` 29M, `lens_index.npz` 27M, `r_index.npz` 27M, `jpp_index.npz` 27M, `s_index.npz` 27M, `vocab.json` 3.9M, `act_scale.npz` 2.3M, `layout_writes.npz` 576K) | 3D seriated neuron map, logit / steer / R / J++ / S lenses, 24-link direct-path connections & cones, activation scales, lens search, offline MCP exploration. |
| Model config (`AutoConfig`) | Downloads on server import (`explorer/server.py:31`) | Few KB (`config.json`) | Architecture metadata (`ARCH`), even with `EXPLORER_NO_MODEL=1`. |
| `Qwen/Qwen3.5-4B` weights | **Downloads on live launch** | **~8.5–9 GB** disk / **~8–8.5 GB** MPS bf16 RAM (vision tower dropped via `m.model.visual = None` in `explorer/runtime.py:84`) | Live 3-column steered chat (`up / baseline / down`), per-token `activations`, `compare`, causal `logprobs`, `top_firing`, `attention`, `attn_drive`. |
| Sweep rollouts (`runs/`, `stats/`) | **Not in repo** (GPU pod output) | Multi-GB (optional) | Full sweep rollout grids, UMAP rollout embeddings, `top_units` word-cluster rankings. |
| FineFineWeb & R/J++ raw maps (`cache/ffw/`, `cache/rjpp/`) | **Not in repo** (optional download/sweep) | Multi-GB (optional) | `exemplars` web-text contexts (`cache/ffw/`); raw R/J++ live transport (top-12 already pre-indexed in `r_index.npz` / `jpp_index.npz`). |

### Apple Silicon MPS Notes (16 GB M2 Pro)

- **Python / `uv` pin:** `uv.lock` pins `torch 2.14.1` with `macosx_14_0_arm64` wheels for `cp311`–`cp313` (`<3.15` markers), so pin `--python 3.13` (or `3.12`) when running `uv sync`.
- **Cache-only mode (`EXPLORER_NO_MODEL=1`):** Instant, zero checkpoint download, <500 MB RAM. All 196 MB of pre-baked lens/connection caches, the 3D UI, and the Claude/Codex MCP sidecar work immediately (live inference tools return a clean fallback instructing the agent to propose tests instead).
- **Live MPS mode (`Qwen/Qwen3.5-4B` bf16):** Feasible on 16 GB unified memory, though tight. `explorer/runtime.py` already includes Apple Silicon MPS hardening: `HF_DEACTIVATE_ASYNC_LOAD=1` (avoids transformers MPS copy deadlocks), dropping `m.model.visual = None` + `torch.mps.empty_cache()`, and an `RLock` (`_locked`) preventing MPS thread-interleaving crashes. Close heavy apps and keep `/api/infer` inputs short (50–200 tokens) to avoid memory pressure from the `full_activations` cache.

---

## 2. Deep Dive: Instrument-as-MCP + Falsification Architecture

The repository's deepest contribution is not its 3D map — it is how it turns an empirical workbench into a **disciplined scientific instrument** that an AI agent operates alongside a human without hallucinating circuits or cherry-picking confirmations.

### A. Thin Stdlib MCP Proxy Over a Stateful Local Instrument (`explorer/agent_mcp.py`, `explorer/server.py`)

`explorer/agent_mcp.py` is a **660-line zero-dependency Python stdlib** stdio JSON-RPC 2.0 server exposing **37 MCP tools** that proxy to the resident FastAPI server (`http://127.0.0.1:8791`) and `neuronary.org`. The tools split cleanly into five planes:

1. **Cached Structural Telemetry (11 tools):** `overview`, `neuron`, `exemplars`, `rollouts`, `cone`, `web_summary`, `search_lens`, `top_units`, `names`, `head`, `neuron_heads` — fast O(1) lookups over memory/NPZ/SQLite caches so agents never burn GPU cycles on structural leads.
2. **Live Causal Experimentation & Ablation (7 tools):**
   - `steer`: Batched 3-column generation (`up`, `baseline`, `down`) for single or stacked multi-neuron pushes (`add` in median residual-norm units or `mul`), greedy by default or deterministic seeded sampling.
   - `activations`: Per-token activation trace with simultaneous upstream causal interventions (push/zero individual neurons, zero whole MLP layers `{layer, all: true, dose: 0}`, ablate attention heads `dose: 0`).
   - `compare`: Batch screen up to **300 neurons × 24 labeled texts** (one forward pass per text), reporting raw peaks and `peak_score` normalized to typical web-text extremes with position-0 attention sink excluded.
   - `logprobs`: Next-token distribution with and without causal interventions, returning KL divergence and top vocabulary risers/fallers ranked by **absolute probability delta** (`alt.exp() - base.exp()`, `server.py:1152`) rather than log-ratios so far-tail `1e-9` illusions stay out.
   - `top_firing`, `attention`, `attn_drive`: Live discovery and exact linearised SwiGLU Jacobian attribution across both softmax and signed Gated DeltaNet linear-attention heads (`runtime.py:282-315`).
3. **Co-Pilot UI / Visual Viewport Driving (9 tools):** `camera`, `annotate_neurons`, `highlight_neurons`, `select_neuron`, `select_head`, `show_text`, `show_search`, `open_tab`, `set_name`.
   - **Bidirectional Context Coupling:** Each user turn prepends `[The person has L{layer} N{n} open in the explorer.]` (`server.py:1791-1794`, stripped on history replay). Agent UI tool calls POST to `/api/agent/ui`, injecting `{"t": "ui", ...}` events directly into the browser's NDJSON stream (`/api/agent/events`) to drive WebGL live (`app.js:1095-1122`). Annotations auto-clear on the next reply or when the human navigates away.
4. **Evidence-Separated Public Registry (`neuronary_*`, 10 tools):** Search, download, publish, comment, vote, interpret, push raw readouts, and report structured replications (`yes` / `partial` / `no`).
5. **Scripted Quantitative Escape Hatch:** Shell/file tools aimed at the same localhost JSON endpoints (`http://127.0.0.1:8791/api/agent/*`) for sweeps beyond 300×24, including blind scoring of unseen test files.

### B. Safety, Isolation & Dual-Agent Process Engineering (`explorer/server.py`)

- **Localhost Defense-in-Depth (`local_only` middleware, `server.py:46-55`):** Validates `Host`, `Origin`, and `Sec-Fetch-Site` on every request, blocking DNS rebinding and cross-site API calls against a local server that exposes live model execution and agent shell access.
- **Clean-Room Agent Sandboxing:** Supports both **Claude Code** (`cwd=explorer/cache/agent`, `--strict-mcp-config`, `--setting-sources project`) and **Codex** (`codex app-server` with synthetic `CODEX_HOME` symlinking only `auth.json` + model/effort and setting `apps = false`, `memories = false`, `server.py:1611-1627`), preventing global dotfiles or cross-project memories from polluting experiments.
- **Hot-Reloadable Compiled System Prompt (`0o444`):** `agent_prompt_file()` concatenates `agent_prompt.md` + `agent_methodology.md` + untracked `agent_prompt.local.md` into a read-only file. Between turns, `_ensure_proc()` checks `_agent_files_mtime()` against spawn time (`server.py:1748-1760`) — restarting the subprocess and resuming the exact session/thread ID whenever methodology docs or MCP tools change.
- **Mid-Turn Steering & Session Rewind:** Persistent pipes deliver user steering messages mid-turn (`stream-json` for Claude, `turn/steer` for Codex); `/api/agent/rewind` safely backs up and truncates transcripts to reroll bad turns.
- **Provenance Separation:** External writes separate verbatim machine-gathered `readouts` (prose forbidden) from subjective `interpretations` (with explicit `0–1` honesty confidence).

### C. Epistemic Discipline & Falsification Methodology (`agent_prompt.md`, `agent_methodology.md`, `research_log.md`)

1. **Tool-Schema Epistemic Warnings:** Warnings live *inside MCP tool descriptions themselves* (`cone`: *"Multi-hop paths are weight-only guesses: leads to check, not circuits."*), paired with an explicit evidentiary ladder: live causal tests (`logprobs`, `mul 0` ablation, `steer`) > causal precomputed `steer_lens` > single-hop weights > logit/R/J++/S lenses > multi-hop cones.
2. **Mandatory Three-View Reconciliation:** Every explanation must reconcile **Input** (`fed_by`/`held_by`), **Direct Effect** (`steer_lens`/`logit_lens`), and **Downstream Effect** (`toward`/`away`). Disagreement across views is treated as the highest-signal pointer ("The strange part is the pointer"), never smoothed away.
3. **The 7-Step Falsification Loop (`agent_methodology.md:13-21`):**
   1. Form an input→output pair hypothesis from structural summary.
   2. Steer on unrelated open prompts at calibrated doses (`0.6–0.8`, then `1.5–2`) to observe both poles.
   3. Screen **matched contrast triples** via `compare`: target texts, **near misses** (same vocabulary, wrong context), and **distant controls** — pushing past corpus `act_max`.
   4. **Causal ablation** at the peak token (`mul 0` on upstream neurons, whole MLP layers, and heads).
   5. **Break the hypothesis on purpose:** swap the key word inside the same frame, or keep the word outside the situation.
   6. **Blind Maximum test:** synthesize a fresh sentence from the proposed label *alone*; if it beats corpus max (e.g. `L20 N7531` hitting `2.44` vs `0.93` dataset max), the label sits near the true concept center.
   7. **Close with causal `logprobs`** (push/ablate) for probability-weighted output effect.
4. **Interleaved Random-Direction Null Controls (`sweep/steer_sweep.py:143-153`):** Interleaves 256 norm-matched random directions evenly through every sweep. Without controls, steering "Who are you?" into rival AI names looked like persona neurons — until random direction 1 produced "Xiaomi AI" (`research_log.md:67-69`), and raw greedy diff fired 83–98% of the time on random pushes.
5. **Pre-Sweep Equivalence Gate (`sweep/check_equivalence.py`):** Verifies fast batch engine (vLLM steering fork) vs reference oracle (HF transformers) agreement before spending GPU sweep compute.
6. **Pre-Committed Falsification & Cold Instrument Audits (`research_log.md:251-276`):** Explicitly logs `"What would change my mind"` → `"The hypothesis is dead"`, `Untested:`, and `What I'd do differently:`. Running Codex cold over the explorer codebase surfaced **26 instrument bugs**, including a mathematically vacuous sign-flip toggle (`(-g)*(-u) = g*u`) and an attention-sink off-by-one where dropping token 0 turned token 1 into the new sink.

---

## 3. Five Reusable Patterns for Autonomous Research & `OpenResearch` Harnesses

1. **Thin Local-HTTP Instrument-as-MCP + Bidirectional UI Event Bus:** Keep heavy compute/indexes/state inside one local daemon protected by `Host`/`Origin`/`Sec-Fetch-Site` middleware; keep the MCP stdio bridge thin and restart-cheap; inject current human viewport focus into agent turns and stream ephemeral auto-clearing UI highlights back over NDJSON; isolate agent subprocesses with `--strict-mcp-config` / synthetic `CODEX_HOME` and hot-reload compiled methodology prompts by mtime.
2. **Interleaved Null Controls & Pre-Sweep Equivalence Gates:** Raw "did output improve?" signals have massive false-positive rates without a matched null distribution. Interleave placebo/random controls into every eval sweep (requiring lift above `null_pct >= 0.95`) and gate fast execution engines against a slow reference oracle before sweeping.
3. **Three-View Triangulation + Causal Ablation Over Static Graph Leads:** Label static-analysis / weight-only tools explicitly inside their MCP schemas as *"leads to check, not proofs"*. Verify hypotheses causally via 3-way differential batches (`target` / `baseline` / `inverse-or-control`) and upstream ablations.
4. **7-Step Falsification Protocol, Blind Maximums, & Impact-Weighted Ranking:** Test hypotheses with matched contrast triples (`target` / `near-miss` / `distant control`), validate explanations via a blind synthesis challenge from the label alone, and rank effects by absolute probability/impact delta (`Δprob`) rather than unbounded ratios (`Δlogprob`).
5. **3-Layer Epistemic Memory + Cold Audits of the Measuring Harness:** Separate stable contracts (`prompt.md`), living motif playbooks (`methodology.md`), and append-only falsification logs (`research_log.md` recording dead hypotheses + verbatim machine readouts strictly separated from interpretations). Periodically run a cold cross-family model audit on the **measurement/eval harness itself** to catch instrument illusions.

---

## 4. Quick-Start Commands (Apple Silicon)

```bash
cd repos/neuron-explorer
uv sync --python 3.13

# Option A: Instant cache-only mode (<500 MB RAM, zero weight download)
EXPLORER_NO_MODEL=1 uv run python explorer/server.py
# Open http://127.0.0.1:8791

# Option B: Full local live MPS mode (~9 GB Qwen/Qwen3.5-4B bf16 download)
uv run python explorer/server.py

# Optional: Raw R/J++ transport maps (top-12 indexes already ship in explorer/cache/)
hf download bubskee/qwen3.5-4b-r-jpp-lenses --local-dir explorer/cache/rjpp
```
