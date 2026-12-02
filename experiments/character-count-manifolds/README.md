# Character-Count Feature Manifolds & Looped-Depth Recurrence

![Track C Original Extension: Feature Manifolds Across Shared-Weight Recurrent Loop Passes](figures/fig3_varloop_passes_vs_qwen3_depth.png)

Independent live-silicon replication and original looped-transformer extension of Michaud, Ray, Chaudhari, and Shai (Simplex, December 2, 2026), *"What does it take to find a feature manifold?"* (`https://simplex.pub/character-counts`), conducted under the OpenResearch AI Science Protocol (v2.0).

## Plain-English Summary

Standard interpretability methods search for single straight-line feature directions inside neural networks. Simplex showed that when language models track wrapped line lengths, they instead fold a curved two-dimensional feature manifold inside their hidden activations, plus a repeating periodic clockwork on hexadecimal strings.

We independently reproduced all four pillars of the study on live silicon (Apple Silicon Metal Performance Shaders (MPS), one billion tokens of The Pile, and an NVIDIA A100-SXM4-80GB graphics processing unit (GPU)) and extended the experiment to a 26.4-billion-parameter weight-tied looped Mixture-of-Experts (MoE) model (`thinkingmachines/TML-d24-varloop-research`). Two net-new empirical findings emerged:

1. **Task-Selective Recurrence Inside Identical Shared Weights (Track C):** Passing two different line-wrapping tasks through the exact same 12 shared weights (`L6` to `L17`, looped 5 times for 72 effective depth visits) produces opposite dynamical regimes. Prose `(count, width, remaining)` coordinate geometry locks into a **Pass-1 fixed point** (Centered Kernel Alignment (CKA) `0.9996`, step-to-step subspace rotation shrinking 4x from `4.2°-10.6°` down to `0.8°-2.4°`). On hexadecimal strings, however, a **Period-8 (`c mod 8`) clockwork** starts below the shuffled noise floor on Pass 1 (`1.80 < 1.91` 99th-percentile null) and amplifies **2.8x across Passes 1 to 4** (`1.80 -> 3.45 -> 4.97 -> 5.07`, peaking at `5.2808` at Layer 16 Pass 4 vs. `0.8240` on prose), coinciding with a **14.8x drop** in width-48 midline false-newline errors (`2.96%` at `P=1` down to `0.20%` at `P=3`).
2. **Hard Energy-Matched Null Falsifies Naive Causal Selectivity on `Qwen3-8B-Base` (Track B, Kill Switch F2):** On `Qwen/Qwen3-8B-Base`, hexadecimal Period-4 Fourier power replicates strongly (`11.81` at Layer 17 vs. `0.15` on decimal digits and `0.64` on prose; bonus Period-2 peak `12.17` and decimal-digit Period-6 band). Deleting prose-protected Period-4 and Period-8 subspaces drops width-48 hex end-of-line newline probability from `0.977` to `0.527` while leaving English prose intact (`0.735 -> 0.823`) and outperforming weak isotropic random controls (`0.971`). Yet deleting random 4-dimensional or 12-dimensional subspaces drawn from the top-50 live token Principal Component Analysis (PCA) directions drops hex even harder (`0.435` at `5.23%` energy share; `0.032` at `16.24%`), falsifying strict causal selectivity (`F2`).

## Pre-Committed Kill-Switch Scoreboard (F1 to F5)

All five falsification criteria were locked in [program.md](program.md) before running any sweep and evaluated verbatim against raw JavaScript Object Notation (JSON) receipts in [RESULTS.md](RESULTS.md):

| ID | Pre-Committed Hypothesis (`program.md`) | Live Silicon Receipt | Verdict |
|---|---|---|---|
| **F1** | `Qwen3-8B-Base` Hex Period-4 power `>= 5.0`, above prose and 99th-percentile shuffled null | Hex peak **`11.8082`** (`L17`) vs. Digits `0.1548` (78x), Prose `0.6416` (18.5x), Null p99 `1.9878` (5.9x) | **CONFIRMED** |
| **F2** | Ablating prose-protected `planes4` or `bands12` beats energy-matched top-50 token-PC controls by `>= +0.05` | `planes4` drop `-0.2929` (`6.05%` energy) and `bands12` `-0.4501` (`14.39%`) vs. random top-50 PCs mean drop **`-0.6711`** (`tokpc4` `-0.5420` at `5.23%`) | **FALSIFIED** |
| **F3** | Mean-field Inverse Ising on 3M-edge Gemma-2-9B L11 Sparse Autoencoder (SAE) graph hits `IoU >= 0.65` and beats decoder cosine by `>= +0.20` | Inverse Ising ranked **#1 of 5** at **`0.6818`** (`15/20` hits, `res=600`), clearing `0.65`, but Decoder Cosine reached `0.6250` (`+0.0568 < +0.20`) | **PARTIAL (STRICT FALSE)** |
| **F4** | `TML-d24-varloop-research` prose `(count, width)` sheet unfolds across passes (`>= +0.05 R²`, `>= 15°` rotation at `L17`) | Mean `(c, w, r)` `R²` flat (`0.8190 -> 0.8163`, delta `-0.0026`), CKA **`0.9996`**, mean angle `6.29°` (Pass-1 fixed point) | **FALSIFIED (FIXED POINT)** |
| **F5** | `TML-d24-varloop-research` develops Hex Fourier power `>= 4.0` at Period 8, 4, or 2 (`<= 1.5` prose) and intensifies across passes | **Period-8 (`k=8`) peaks at `5.2808`** (`L16 Pass 4`, `2.8x` growth from Pass 1 `1.7977` to Pass 4 `5.0659`, prose `0.8240`); narrow Period-4 sub-check is null (`0.9476`) | **CONFIRMED (VIA PERIOD-8)** |

## Quick-Start Reproduction (1 Command per Track)

```bash
cd experiments/character-count-manifolds

# Track A1: Train 4-layer toy line-wrap transformer + analytical Markov forecast (Apple Silicon MPS / CUDA, ~2 min)
uv run --with torch --with numpy --with scipy python3 scripts/track_a1_toy_linewrap.py

# Track A2: Unsupervised Leiden clustering across 5 metrics on Simplex's 1B-token Gemma-2-9B L11 SAE matrix (CPU)
uv run --with numpy --with scipy --with igraph --with leidenalg --with huggingface_hub python3 scripts/track_a2_sae_clustering.py

# Track B: Live Qwen/Qwen3-8B-Base Cold Audit + Fourier + Protected Causal Ablation + 2D Sheet (80 GB CUDA GPU)
python3 scripts/track_b_qwen3_manifolds.py

# Track C: Live thinkingmachines/TML-d24-varloop-research 72-visit Loop Sweep (80 GB CUDA GPU, vLLM 0.34.1)
python3 scripts/track_c_varloop_manifolds.py

# Re-render all publication figures (PNG + SVG) and 3D rainbow-sheet hero videos (MP4)
uv run --with numpy --with matplotlib python3 scripts/render_all_visuals.py --only a b c videos
```

## Visual Gallery & Plain-English Reading Guide

### 1. First-Principles Theory & Unsupervised Feature Discovery (Track A)

![Track A: First-Principles Predictive-State Geometry & Unsupervised SAE Manifold Discovery](figures/fig1_toy_theory_and_sae_clustering.png)

* **Panels A & B (Top 3D Spirals):** Each dot is one `(character count c, line width W)` pair; color moves from blue (start of line) through green (middle) to red (end of line), and darker shading marks wider lines. Panel A comes purely from analytical Markov-chain newline probabilities (zero neural weights). Panel B shows live Layer 3 hidden states of a 4-layer transformer trained from scratch on Apple Silicon. Both form the exact same curved corkscrew (`R² = 0.9333` vs. shuffled null `0.0065`).
* **Panel C (Bottom Left):** Tracks linear alignment from Layer 0 to Layer 3. Flat linear coordinates peak at Layer 2 (`0.9514`), then drop (`0.8638`) at Layer 3 right as curved Markov alignment surges (`0.7386 -> 0.9333`).
* **Panel D (Bottom Right):** Unsupervised Leiden community detection across 16,384 Gemma-2-9B Layer 11 SAE latents over 1 billion Pile tokens (3M edges). Mean-field Inverse Ising precision (`|J| = |-C⁻¹|`) peaks highest at Intersection-over-Union (IoU) **`0.6818`** (`15/20` reference latents inside a 17-latent cluster), ahead of SAE Decoder Cosine (`0.6250`), Normalized Pointwise Mutual Information (NPMI, `0.5000`), Jaccard (`0.4783`), and Pointwise Mutual Information (PMI, `0.4348`).

### 2. Live `Qwen/Qwen3-8B-Base` Hexadecimal Periodic Manifold & Causal Audit (Track B)

![Track B: Qwen3-8B-Base Hexadecimal Periodic Feature Manifold & Protected Causal Ablation](figures/fig2_qwen3_hex_periodic_and_ablation.png)

* **Panel A (Top Left):** Normalized Discrete Fourier Transform (DFT) power (`N = 64`, counts `c = 12..75`) across all 36 layers for hexadecimal strings, decimal digits, and English prose. Bright horizontal bands at Period-4 (`11.81` at Layer 17) and Period-2 (`12.17` at Layer 27) appear exclusively in hexadecimal; decimal digits show a distinct Period-6 band consistent with 3-digit and 6-digit grouping.
* **Panel B (Top Right):** Projecting hex count centroids `c = 12..75` onto the Layer 17 Period-4 plane (`k = 16`) reveals a crisp 4-corner diamond ordered cleanly by `c mod 4`.
* **Panels C & D (Bottom):** Ablating prose-protected Period-4 (`2D`), Period-4+8 (`4D`), and band (`12D`) subspaces across Layers 6 to 31 reduces width-48 hex `P(newline | c=48)` (`0.977 -> 0.527`) while sparing English prose (`0.735 -> 0.823`). However, random 12-dimensional subspaces inside the top-50 live token PCs drop hex to `0.032` (and 4-dimensional top-50 PCs drop it to `0.435` at lower variance share than `planes4`), falsifying `F2`.

### 3. 3D Layer-Sweeping & Loop-Sweeping Hero Videos (MP4)

* **[`figures/qwen3_8b_count_width_sweep.mp4`](figures/qwen3_8b_count_width_sweep.mp4)** (`9.5s`, 36 layers, `5,721` valid `(c, W)` cells on `Qwen/Qwen3-8B-Base`): Watch Layers 0 to 4 open into a flat linear rainbow fan (`linear R² = 0.7923`) before Layers 6 to 18 fold it into a tight swirling 3D funnel (`top-3 PC variance = 84.59%`, `linear R² = 0.2079`).
* **[`figures/varloop_count_width_loop_sweep.mp4`](figures/varloop_count_width_loop_sweep.mp4)** (`13.9s`, 72 effective depth visits, `2,898` valid `(c, W)` cells on `TML-d24-varloop-research`): Color-coded scrubber (`Prelude -> Pass 1..5 -> Coda`) visualizing how prose coordinates settle on Pass 1 and hold a fixed point across Passes 2 to 5, directly contrasting the 2.8x growing Hex Period-8 staircase in Figure 3 Panel C.

## Repository Contents

* [program.md](program.md): Pre-committed scope, hardware plan, and falsification criteria (`F1` to `F5`).
* [RESULTS.md](RESULTS.md): Full verbatim numeric tables, Cold Instrument Audit receipts, honest falsification discussion, and Colab Compute Units (CU) ledger (`18.11 CU` total).
* [results/](results/): Raw verbatim JSON receipts for all tracks (`track_a1_toy_linewrap.json`, `track_a2_sae_clustering.json`, `track_b_qwen3_8b.json`, `track_c_varloop.json`, `behavioral_p1.json`, `behavioral_p3.json`).
* [scripts/](scripts/): Self-contained reproduction and figure-rendering scripts.
* [figures/](figures/): Publication-grade PNG, SVG, and MP4 visuals.
