# Verbatim Empirical Receipts & Falsification Analysis

All metrics in this document are reported verbatim from the raw JavaScript Object Notation (JSON) receipts in [results/](results/), executed on real silicon under the AI Science Protocol (v2.0) on December 2, 2026.

## 1. Cold Instrument Audits (Pre-Sweep Verification)

Before harvesting activations or causal ablations on either large language model, we ran fail-closed hardware checks (`_require_real_cuda()`) and zero-perturbation identity hook audits:

| Model | Accelerator | Identity Max Error | Canary / Hook Parity | Layers / Visits Verified | Receipt |
|---|---|---|---|---|---|
| `Qwen/Qwen3-8B-Base` | NVIDIA A100-SXM4-80GB (`85.1 GB`) | **`0.000000`** max abs logit err (`PASS`) | Full-state zeroing canary `KL = 8.7556` (`PASS`); note `batched_padding_max_logit_err = 0.617188` in bfloat16 SDPA, so all Phase 3 causal runs executed unpadded at `batch_size = 1` | `36 / 36` layers | [track_b_qwen3_8b.json](results/track_b_qwen3_8b.json) |
| `thinkingmachines/TML-d24-varloop-research` | NVIDIA A100-SXM4-80GB (`85.1 GB`, vLLM `0.34.1`) | **`0.000000`** max abs logprob err (`PASS`) | Wrapped `Inkling2LoopModel._run_layer` recording exact cumulative AttnRes residual stream `stack[:new_nb + 1].float().sum(dim=0)` | `72 / 72` visits (`6` Prelude + `5 x 12` Core + `6` Coda) | [track_c_varloop.json](results/track_c_varloop.json) |

## 2. Track A1: Toy Line-Wrap Transformer & Analytical Markov Forecast

* **Hardware & Runtime:** Local Apple Silicon Metal Performance Shaders (MPS), `128.7 s`, `1,200` training steps (`0` Colab Compute Units (CU)).
* **Behavioral Convergence:** `final_train_loss = 1.8756` (below theoretical word entropy `ln(7) = 1.9459`); end-of-line newline probability `P(NL | c = W) = 0.8051` vs. midline `0.0039` (**206x** selectivity).
* **Centroid Support:** `5,016` valid `(count c, width W)` cells (`min_tokens_per_cell = 31`, `median = 80`).

| Layer | Probe `R²(c)` | Probe `R²(W)` | Probe `R²(r = W - c)` | `R²(act PC3 <- linear c,W,r)` | `R²(act PC3 <- Markov all_nl)` | `R²(Markov all_nl PC3 <- act)` | `R²(first_nl PC3 <- act)` | Shuffled Null `R²` (Mean / p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Layer 0 | `0.4551` | `0.9684` | `0.1929` | `0.8888` | `0.6181` | `0.0298` | `0.0661` | `0.0064 / 0.0078` |
| Layer 1 | `0.9337` | `0.9878` | `0.8765` | `0.9065` | `0.5130` | `0.1591` | `0.2094` | `0.0065 / 0.0082` |
| Layer 2 | `0.9917` | `0.9961` | `0.9873` | **`0.9514`** | `0.7386` | `0.2765` | `0.3360` | `0.0062 / 0.0080` |
| Layer 3 | `0.9947` | `0.9979` | `0.9948` | `0.8638` | **`0.9333`** | **`0.8447`** | **`0.8879`** | `0.0065 / 0.0074` |

**Interpretation:** Layer 2 builds a nearly flat linear coordinate system (`R² = 0.9514`). Immediately before the output unembedding, Layer 3 intentionally bends that flat coordinate sheet (`linear R²` drops `0.9514 -> 0.8638`) into the curved analytical Markov forecast geometry (`R²` surges `0.7386 -> 0.9333`; reverse alignment surges `0.2765 -> 0.8447`).

## 3. Track A2: Unsupervised Sparse Autoencoder (SAE) Clustering (1B Pile Tokens)

* **Dataset:** Simplex `data-v1` Gemma-2-9B Layer 11 SAE (`width_16k`, `average_l0_118`) co-occurrence matrix over `1,000,022,790` tokens of The Pile, evaluated blindly against the 20 reference character-count latents via multi-resolution Leiden community detection (`n_iterations = -1` at `100k` edges, `n_iterations = 10` at `3M` edges; [track_a2_sae_clustering.json](results/track_a2_sae_clustering.json)).

| Edge Metric | 3M Peak IoU | 3M Hits / Comm Size | 3M Best Res | 3M Edge Threshold | 100k Peak IoU | 100k Hits / Comm Size | 100k Best Res |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mean-field Inverse Ising `\|J\|`** | **`0.6818`** | **`15 / 17`** | `600.0` | `0.616372` | `0.2000` | `5 / 10` | `464.1589` |
| **SAE Decoder Cosine** | `0.6250` | `15 / 19` | `300.0` | `0.044526` | `0.4800` | `12 / 17` | `316.2278` |
| **Normalized PMI (NPMI)** | `0.5000` | `11 / 13` | `150.0` | `0.216416` | `0.2500` | `5 / 5` | `316.2278` |
| **Jaccard** | `0.4783` | `11 / 14` | `75.0` | `0.017930` | **`0.6250`** | **`15 / 19`** | `100.0` |
| **Pointwise Mutual Information (PMI)** | `0.4348` | `10 / 13` | `150.0` | `1.972587` | `0.0500` | `1 / 1` | `1.0` |

* **Kill Switch F3 Verdict (`PARTIAL / STRICT FALSE`):** Inverse Ising ranked #1 overall at 3M edges and cleared our absolute threshold (`0.6818 >= 0.65`), recovering 15 of 20 character-count latents with only 2 extra neighbors. However, because SAE Decoder Cosine reached `0.6250` at 3M edges (`lift = +0.0568 < +0.20`), strict pre-committed `F3` evaluates to `false`. Notably, graph density strongly reverses rankings: Jaccard reaches `0.6250` at sparse `100k` edges before degrading at `3M` edges (`0.4783`), whereas Inverse Ising requires the denser `3M`-edge graph (`0.2000 -> 0.6818`) to express mutual-exclusion couplings cleanly.

## 4. Track B: Live `Qwen/Qwen3-8B-Base` Replication & Causal Falsification

* **Hardware & Runtime:** NVIDIA A100-SXM4-80GB, `1,143.4 s` across all four phases ([track_b_qwen3_8b.json](results/track_b_qwen3_8b.json)).

### 4.1 Phase 1 (Prose 1D) & Phase 2 (Hex vs. Digits vs. Prose Fourier, `N = 64`, `c = 12..75`)

* **Phase 1 Prose 1D (`c = 10..150`):** `min_samples = 282`, peak top-3 Principal Component Analysis (PCA) variance share = `0.9466` at Layer 5.
* **Phase 2 Fourier Spectrum (`1,600` docs per corpus, exact `N = 64` bins):**

| Corpus | Min Samples / Count | Peak Period-4 (`k=16`) | Peak Period-4 Layer | Shuffled Null P4 (Mean / p99) | Peak Period-8 (`k=8`) | Peak Period-8 Layer | Peak Period-2 (`k=32`) | Peak Period-2 Layer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hexadecimal** | `4,361` | **`11.8082`** | `L17` | `1.0103 / 1.9878` | `1.8296` | `L22` | **`12.1736`** | `L27` |
| **Decimal Digits** | `4,180` | `0.1548` | `L32` | `0.9982 / 1.9276` | `1.0795` | `L11` | `2.0915` | `L8` |
| **English Prose** | `1,437` | `0.6416` | `L0` | `0.9763 / 1.7569` | `0.7539` | `L0` | `0.9091` | `L17` |

* **Kill Switch F1 Verdict (`CONFIRMED`):** Hex Period-4 (`11.8082`) exceeds the `>= 5.0` threshold, beats decimal digits by **76.3x**, prose by **18.4x**, and shuffled null p99 (`1.9878`) by **5.9x**. Two additional signals surfaced organically: a strong **Period-2 peak (`12.1736`)** in hex at Layer 27, and a sharp **Period-6** band in decimal digits visible in Figure 2 Panel A.

### 4.2 Phase 3 Protected Causal Plane Ablation (`W = 48`, `40` Hex Docs, Layers `6..31`, Top-10 Prose PCs Protected)

| Condition | Subspace Dim | Mean Variance Energy Removed | Hex `P(NL \| c=48)` | Delta vs. Clean | Early `P(NL \| c=47)` | Hex Midline Mean | Prose `W=48` Control `P(NL)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | `0` | `0.00%` | `0.97703` | `0.00000` | `0.00246` | `0.00057` | `0.73532` |
| `iso4_0` (isotropic random) | `4` | `0.08%` | `0.97108` | `-0.00595` | `0.00119` | `0.00048` | n/a |
| `plane_p4` (Period-4) | `2` | `3.51%` | `0.78625` | `-0.19078` | **`0.16947`** (68.9x) | `0.00029` | `0.75938` |
| `planes4` (P4 + P8) | `4` | `6.05%` | `0.68418` | `-0.29285` | `0.09645` | `0.00019` | `0.77351` |
| `bands12` (P4 + P8 bands) | `12` | `14.39%` | `0.52698` | `-0.45005` | `0.06586` | `0.00014` | `0.82339` |
| `offA12_orth` (off-band A) | `12` | `7.42%` | `0.74053` | `-0.23650` | `0.13901` | `0.00110` | n/a |
| `offB12_orth` (off-band B) | `12` | `7.39%` | `0.66492` | `-0.31211` | `0.09857` | `0.00056` | n/a |
| `tokpc2_0` (random top-50 PC) | `2` | `2.65%` | **`0.63819`** | **`-0.33884`** | `0.10879` | `0.00068` | n/a |
| `tokpc4_0` (random top-50 PC) | `4` | `5.23%` | **`0.43501`** | **`-0.54202`** | `0.09605` | `0.00084` | n/a |
| `tokpc4_1` (random top-50 PC) | `4` | `5.34%` | **`0.45090`** | **`-0.52613`** | `0.15180` | `0.00098` | n/a |
| `tokpc12_0` (random top-50 PC) | `12` | `16.24%` | **`0.03187`** | **`-0.94516`** | `0.01988` | `0.00620` | n/a |

* **Kill Switch F2 Verdict (`FALSIFIED`):** Prose preservation passed cleanly (`0.7353 -> 0.7594 / 0.7735 / 0.8234`), and weak isotropic random ablations (`iso4_0`) had essentially zero effect (`-0.0060`) because they removed only `0.08%` of residual variance. Once we matched live activation energy using random subspaces inside the top-50 token PCs (`tokpc2/4/12`), random controls consistently caused larger hex drops at equal or lower variance share (`tokpc4_0` `-0.5420` at `5.23%` energy vs. `planes4` `-0.2929` at `6.05%` energy; `random_tokpc_mean_drop = 0.6711`). Two plausible mechanisms remain testable in future work: (a) 26-layer repeated projection (`L6..L31`) compounds generic drift across active PCs, and (b) `planes4` omitted Qwen3-8B's strongest hex harmonic (`Period-2 = 12.1736`).

### 4.3 Phase 4 Joint 2D `(Count x Width)` Rainbow Sheet (`5,680` Docs, `5,721` Valid Cells, `min_n = 245`, `median = 395`)

Per-width shuffled Gutenberg paragraphs confirmed two-stage predictive-state folding at 8-billion-parameter scale:

| Layer | Top-3 PC Variance Share | Probe `R²(c)` | Probe `R²(W)` | Probe `R²(r)` | `R²(PC3 <- linear c,W,r)` | Regime |
|---|---:|---:|---:|---:|---:|---|
| Layer 0 | `0.1934` | `0.6540` | `0.7984` | `0.5148` | `0.3278` | Token intake |
| Layer 4 | `0.7421` | `0.9904` | `0.9962` | `0.9878` | **`0.7923`** | Peak flat linear sheet |
| Layer 5 | `0.7740` | `0.9943` | `0.9868` | `0.9856` | `0.6552` | Folding onset |
| Layer 12 | `0.7334` | `0.9664` | `0.9631` | `0.9438` | `0.3724` | Mid-network folding |
| Layer 18 | **`0.8459`** | `0.8502` | `0.9633` | `0.8333` | **`0.2079`** | Tight curved 3D manifold |
| Layer 35 | `0.7888` | `0.7012` | `0.8956` | `0.6606` | `0.1960` | Output readout |

## 5. Track C: Original Extension on `thinkingmachines/TML-d24-varloop-research`

* **Architecture & Runtime:** 26.4B total / 3.4B base active looped Mixture-of-Experts (MoE) (`24` physical layers: `L0..5` Prelude, `L6..17` shared Core repeated `P = 5` times, `L18..23` Coda = `72` exact visits), NVIDIA A100-SXM4-80GB, `817.9 s` ([track_c_varloop.json](results/track_c_varloop.json), [behavioral_p1.json](results/behavioral_p1.json), [behavioral_p3.json](results/behavioral_p3.json)).
* **Support:** Fourier hex (`800` docs, `min_samples = 2,566`) vs. prose (`800` docs, `min_samples = 769`); joint `(c, W)` prose sheet (`1,080` docs, `2,898` valid cells, `min_cell_n = 91`, `median_cell_n = 153`).

### 5.1 Side-by-Side 5-Pass Trajectory at Core Exit (`Layer 17`) & Behavioral Width-48 Hex Accuracy

| Pass (Visit) | Hex Period-8 (`k=8`) | Hex Period-4 (`k=16`) | Prose Period-8 | Prose `R²(c / W / r)` | `L17` Consecutive Angles vs. Prev Pass (°) | `L17` CKA vs. Pass 1 | Behavioral `W=48` Hex `P(NL \| c=48)` | Behavioral Midline `P(NL \| c=24)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pass 1 (`v17`) | `1.7977` *(below null `1.913`)* | `0.2134` | `0.5393` | `0.7998 / 0.8970 / 0.7601` | baseline | `1.0000` | `0.92760` | `0.02959` |
| Pass 2 (`v29`) | `3.4483` | `0.3401` | `0.5447` | `0.8147 / 0.9024 / 0.7675` | `4.244 / 8.794 / 10.578` | `0.9990` | n/a | n/a |
| Pass 3 (`v41`) | `4.9698` | `0.5772` | `0.5472` | `0.7995 / 0.8994 / 0.7522` | `4.831 / 9.337 / 12.665` | `0.9996` | `0.80596` | **`0.00200`** *(14.8x cleaner)* |
| Pass 4 (`v53`) | **`5.0659`** *(L16 peak **`5.2808`**)* | `0.5715` | `0.5493` | `0.8028 / 0.8992 / 0.7540` | `1.145 / 2.481 / 4.442` | `0.9996` | n/a | n/a |
| Pass 5 (`v65`) | `5.0220` *(Coda holds `5.026 -> 4.872`)* | `0.5642` | `0.5488` | `0.7999 / 0.8990 / 0.7501` | **`0.817 / 1.662 / 2.362`** *(4x contraction)* | **`0.9996`** | `0.84806` | `0.00456` |

* **Kill Switch F4 Verdict (`FALSIFIED -> PASS-1 FIXED POINT`):** Prose `(count, width)` coordinate encoding already saturates on Pass 1 (`mean c/w/r R² = 0.8190` at Pass 1 vs. `0.8163` at Pass 5, `delta = -0.0026`), top-3 subspace CKA stays pinned at `0.9996`, and consecutive step-to-step subspace principal angles contract 4x from `[4.24°, 8.79°, 10.58°]` down to `[0.82°, 1.66°, 2.36°]`.
* **Kill Switch F5 Verdict (`CONFIRMED VIA PERIOD-8`; narrow Period-4 sub-check `FALSE`):** Under our pre-committed `program.md` criterion (`period 8, 4, or 2 >= 4.0` on hex vs. `<= 1.5` on prose, intensifying across passes), **F5 is confirmed via Period-8**: power peaks at **`5.2808`** (`L16 Pass 4`, visit `52`) vs. prose peak **`0.8240`** (`6.4x` ratio) and shuffled null p99 **`1.9132`** (`2.8x` above noise), growing monotonically from sub-threshold `1.7977` (Pass 1) to `5.0659` (Pass 4) at `L17`. For full transparency, the automated helper key `F5_varloop_hex_period4` inside `track_c_varloop.json` tested only `k = 16` (Period-4) and recorded `false` (`0.9476 < 1.4245`), showing that `TML-d24-varloop-research` selects a modulo-8 clockwork rather than Qwen3-8B's modulo-4 diamond.

## 6. Compute Ledger & Machine Hygiene Receipt

* **Colab Compute Units (CU) Spent:** `18.11 CU` total across the entire campaign (`2,623.60 CU -> 2,605.49 CU` remaining):
  * Earlier L4 allocation (auto-reclaimed during pause): `1.07 CU`.
  * Single NVIDIA A100-SXM4-80GB session (`13.10 CU/hr`, running Track B all 4 phases + Track C all 72 visits + behavioral `P=1/P=3` + cloud Track A2 remaining 3 metrics): `17.04 CU`.
* **Post-Campaign Teardown:** Confirmed `0` active Colab sessions (`No active sessions found on server.`, `0.00 CU/hr`), `0` local compute workers running, and `~2.15 GB` of temporary `/tmp` files removed.
