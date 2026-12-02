# Character-Count Feature Manifolds: Independent Replication & Looped-Transformer Extension

Reproducing and extending Michaud, Ray, Chaudhari, and Shai (Simplex, Dec 2, 2026), *"What does it take to find a feature manifold?"* (`https://simplex.pub/character-counts`), under the **AI Science Protocol (v2.0)** on real silicon.

## Scope & Architecture

### Track A: Exact Independent Replication (CPU + Apple Silicon)
1. **Predictive-Generator Theory & Toy Line-Wrap Transformer (`track_a_linewrap_theory.py`):**
   - Implement Simplex's exact stochastic line-wrapping process, compute analytical predictive-state forecast embeddings, train a small 2-layer causal transformer from scratch on real hardware (MPS/CUDA), and measure linear alignment (`R²`) between theoretical forecast geometry and live layer-1 / layer-2 `(count, width)` centroids.
2. **Unsupervised Goodfire-Variant SAE Latent Clustering (`track_a_sae_clustering.py`):**
   - Download Simplex's public `1.07 GB` `data-v1` Gemma-2-9B Layer 11 (`width_16k`, `average_l0_118`) co-activation matrix over 1B Pile tokens.
   - Independently build the `3M`-edge graphs across edge metrics (mean-field Ising coupling, Pointwise Mutual Information (PMI), Normalized PMI (NPMI), Jaccard, decoder cosine) and run multi-resolution Leiden community detection to measure exact max Intersection-over-Union (IoU) recovery of the 20 reference character-count SAE latents AND rediscover the periodic hexadecimal latent community.

### Track B: Live Colab GPU Replication (`Qwen/Qwen3-8B-Base`, Ungated Public Weights)
3. **Cold Instrument Audit (Mandatory Pre-Sweep Gate):**
   - Enforce `_require_real_cuda()` fail-closed guard.
   - Verify `0.000000` maximum absolute logit and tensor error between unhooked `model.forward()` and our hooked residual-stream recorder / causal plane-ablation hook at `alpha = 0.0`.
   - Verify planted ablation canary (`alpha = 1.0` on full hidden state) moves newline probability cleanly, and verify shuffled-count null produces flat Fourier power (`~1.0` normalized).
4. **Prose Character-Count Manifold (`c = 10..150` on wrapped `agentlans/project-gutenberg-top100`):**
   - Harvest per-layer residual-stream centroids across all 36 layers of `Qwen/Qwen3-8B-Base`, compute PC 1-6 variance spectrum and 3D rippled trajectory.
5. **Novel Hexadecimal Periodic Manifold (`mod 8, 4, 2`) + Causal Plane Ablation:**
   - Harvest `hex`, `digits`, and `prose` character-count centroids (`c = 12..75`, `N = 64` exact FFT bins, widths `20..99`) across all 36 layers of `Qwen/Qwen3-8B-Base`.
   - Measure normalized Fourier power across `layer × period` and reconstruct the period-4 diamond / period-8 planes.
   - Run Simplex's exact **protected causal plane ablation** (`width = 48`, `40` hex documents, Gram-Schmidt removal of top-10 prose PCs) comparing `planes4` (`k = 8, 16`) and `bands12` (`k = 7..9, 15..17`) against interleaved off-band 12D controls (`offA12_orth`, `offB12_orth`, `offC12_orth`) and random top-50 token-PC controls (`tokpc2`, `tokpc12`, `iso2`).
6. **2D `Count × Line-Width` Rainbow Sheet Across All Layers + 3D Hero Video:**
   - Harvest joint `(count, width)` centroids across wrapped Gutenberg prose (`widths 20..160`, `counts 10..min(w, 150)`) across all 36 layers of `Qwen/Qwen3-8B-Base`.
   - Measure layer-by-layer linear `R²` against Simplex's theoretical coordinate & forecast embeddings, and render the layer-sweeping 3D rainbow sheet MP4 video (`ffmpeg`) + static keyframe plates.

### Track C: Original OpenResearch Extension (`thinkingmachines/TML-d24-varloop-research`)
7. **How Do Weight-Tied Looped Transformers Fold Feature Manifolds Across Recurrent Passes?**
   - Run the exact same **prose character-count manifold**, **hexadecimal periodic Fourier spectrum (`hex` vs `prose`)**, and **2D `count × width` rainbow sheet** on `thinkingmachines/TML-d24-varloop-research` (`24` physical layers: Prelude `L0..L5`, `12`-layer shared Looped Core `L6..L17` executed `P = 1..5` times, Coda `L18..L23`; `26.4B` total / `3.4B` base active MoE).
   - Record residual-stream centroids at **every effective depth step** (`6 + 12*P + 6`, e.g., `48` visits at `P=3` and `72` visits at `P=5`) AND compare `P = 1, 2, 3, 4, 5` pass-exit geometry on the exact same wrapped documents.

## Pre-Committed Falsification Criteria (Locked Before Running Sweeps)

- **F1 (Replication of `Qwen3-8B-Base` Hex Period-4 Manifold):** Confirmed if peak normalized Fourier power at period 4 (`k = 16`) on `hex` exceeds **`>= 5.0`** (and exceeds both `prose` at period 4 and shuffled-count null at `>= 99th` percentile); falsified if period-4 peak `< 2.5` or indistinguishable from prose.
- **F2 (Causal Selectivity of Hex Periodic Subspace in `Qwen3-8B-Base`):** Confirmed if ablating prose-protected `planes4` or `bands12` drops end-of-line (`c = 48`) newline probability by **`>= 10` percentage points** relative to `clean` AND exceeds the mean drop of dimension-matched `tokpc` random controls by **`>= 5` percentage points**; falsified if off-band or random controls match or exceed periodic-band damage (note: Simplex itself found off-band 12D count-dependent subspaces can match `bands12` in Gemma-2-9B — we pre-commit to reporting whether `Qwen3-8B` shows selective periodic-plane damage or distributed count-subspace sensitivity!).
- **F3 (Replication of Goodfire-Variant Leiden SAE Clustering):** Confirmed if Ising coupling on the `3M`-edge Gemma-2-9B Layer 11 graph achieves max IoU **`>= 0.65`** with the 20 reference character-count latents and beats decoder-cosine clustering by **`>= 0.20` IoU**; falsified otherwise.
- **F4 (Original Hypothesis — Looped-Transformer Iterative Unfolding vs. Fixed-Point Compression):**
  - *Iterative Unfolding:* In `TML-d24-varloop-research`, the `(count, width)` 2D sheet linear `R²` against the theoretical `(c, w, r = w - c)` predictive geometry increases monotonically across shared-weight loop passes (`pass 1 -> pass 3` gain **`>= +0.05 R²`**) while subspace principal angles rotate significantly (`>= 15°` between pass 1 and pass 3 at the same physical layer `L17`).
  - *Fixed-Point / Early-Saturation Null:* Falsified if `(count, width)` `R²` already plateaus at Pass 1 (`delta R² < +0.02`) and Pass 1–3 centroids at `L17` remain nearly collinear (`mean principal angle < 10°`).
- **F5 (Original Hypothesis — Hex Periodicity in Looped MoE):** Confirmed if `TML-d24-varloop-research` develops normalized Fourier power **`>= 4.0`** at period 8, 4, or 2 on hex strings (vs `<= 1.5` on prose) and intensifies across recurrent passes; falsified if hex periodicity is absent (`< 2.5`), extending Simplex's weak-universality finding to looped MoE models.
