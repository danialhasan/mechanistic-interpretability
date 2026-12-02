#!/usr/bin/env python3
"""Track A2: Independent Reproduction of Goodfire-Variant Unsupervised SAE Latent Clustering
(Michaud, Ray, Chaudhari, Shai, 2026; Bhalla et al. 2026).

Loads Simplex's published 1.07 GB Gemma-2-9B Layer 11 (width 16k, average_l0=118)
co-activation count matrix over 1B tokens of The Pile (`data-v1`) and independently
builds top-K edge-budget graphs across all 5 similarity metrics:
  1. Mean-field inverse Ising coupling |J| = |-C^{-1}| (Goodfire-style sparse precision)
  2. Pointwise Mutual Information (PMI)
  3. Normalized PMI (NPMI)
  4. Jaccard similarity
  5. SAE Decoder cosine similarity (loaded directly from public google/gemma-scope-9b-pt-res)

Uses multi-threaded PyTorch Accelerate Cholesky inversion for exact float64 mean-field Ising
and fork-shared 8-worker parallel Leiden (RBConfigurationVertexPartition):
  - 100k edge budget: 25 log-spaced resolutions (1..1e4), n_iterations=-1
  - 3M edge budget: 12 log-spaced resolutions (3..8000), n_iterations=10
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import igraph as ig
import leidenalg
import numpy as np
import torch
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

SIMPLEX_REF = Path("/tmp/simplex-ref")
CKPT_DIR = SIMPLEX_REF / "sae_clustering/cooccurrence/results/gemma-2-9b_16k/layer_11_l0_118/ckpt_1000M"
TILING_JSON = SIMPLEX_REF / "sae_tiling/data/width_16k_l0_118_c10to150w160/gemma-2-9b-tiling.json"
ISING_CACHE = Path("/tmp/ising_sim_16k_f32.npy")

_G: ig.Graph | None = None
_REF: frozenset[int] = frozenset()


def build_similarity_matrix(metric: str, cooc: np.ndarray, fire: np.ndarray, n_tokens: int) -> np.ndarray:
    n = len(fire)
    if metric == "cosine":
        npz_path = hf_hub_download(
            repo_id="google/gemma-scope-9b-pt-res",
            filename="layer_11/width_16k/average_l0_118/params.npz",
        )
        W = np.load(npz_path)["W_dec"].astype(np.float32)
        W /= np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-12)
        sim = np.clip(W @ W.T, 0.0, None)
        np.fill_diagonal(sim, 0.0)
        return sim

    if metric == "ising":
        if ISING_CACHE.exists():
            print(f"    [ising] Loaded cached |J| matrix from {ISING_CACHE}", flush=True)
            return np.load(ISING_CACHE)
        active = np.flatnonzero(fire >= 100)
        p_i = fire[active] / n_tokens
        p_ij = cooc[np.ix_(active, active)] / n_tokens
        C = 4.0 * (p_ij - np.outer(p_i, p_i))
        np.fill_diagonal(C, 4.0 * p_i * (1.0 - p_i))
        ridge = 1e-4 * float(np.mean(np.diag(C)))
        C[np.diag_indices_from(C)] += ridge
        t_inv = time.time()
        # Multi-threaded Apple Accelerate float64 Cholesky inverse via PyTorch (~4-6x faster than single-thread BLAS)
        C_t = torch.from_numpy(C)
        L_t = torch.linalg.cholesky(C_t)
        del C_t, C
        J_t = torch.cholesky_inverse(L_t)
        del L_t
        J_abs = J_t.abs_().to(torch.float32).numpy()
        del J_t
        np.fill_diagonal(J_abs, 0.0)
        print(f"    [ising] Multi-threaded fp64 Cholesky inverse ({len(active)}x{len(active)}) done in {time.time()-t_inv:.1f}s", flush=True)
        sim = np.zeros((n, n), dtype=np.float32)
        sim[np.ix_(active, active)] = J_abs
        np.save(ISING_CACHE, sim)
        return sim

    p_i = np.maximum(fire / n_tokens, 1e-15)
    p_ij = cooc / n_tokens
    mask = cooc >= 10
    sim = np.zeros((n, n), dtype=np.float32)
    if metric == "jaccard":
        denom = fire[:, None] + fire[None, :] - cooc
        sim[mask] = (cooc[mask] / np.maximum(denom[mask], 1.0)).astype(np.float32)
    elif metric in ("pmi", "npmi"):
        rows, cols = np.nonzero(mask)
        pij_v = p_ij[rows, cols]
        pmi_v = np.log(pij_v / (p_i[rows] * p_i[cols]))
        val = pmi_v / np.maximum(-np.log(pij_v), 1e-12) if metric == "npmi" else pmi_v
        sim[rows, cols] = np.clip(val, 0.0, None).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    return sim


def build_topk_igraph(sim: np.ndarray, k_edges: int) -> tuple[ig.Graph, float]:
    n = sim.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    w = sim[iu, ju]
    nz = np.flatnonzero(w > 0)
    if len(nz) > k_edges:
        w_nz = w[nz]
        part = np.argpartition(w_nz, -k_edges)[-k_edges:]
        keep = nz[part]
    else:
        keep = nz
    weights = w[keep].astype(np.float64)
    thresh = float(weights.min()) if len(weights) else 0.0
    edges = np.column_stack((iu[keep], ju[keep]))
    g = ig.Graph(n=n, edges=edges, directed=False)
    g.es["weight"] = weights.tolist()
    return g, thresh


def _leiden_worker(task: tuple[float, int, int]) -> dict:
    res, n_iters, seed = task
    t0 = time.time()
    part = leidenalg.find_partition(
        _G,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=float(res),
        n_iterations=int(n_iters),
        seed=int(seed),
    )
    best_iou_val = 0.0
    best_comm: list[int] = []
    best_inter = 0
    for comm in part:
        if not comm:
            continue
        inter = sum(1 for v in comm if v in _REF)
        if inter == 0:
            continue
        iou = inter / (len(comm) + len(_REF) - inter)
        if iou > best_iou_val:
            best_iou_val = iou
            best_comm = sorted(comm)
            best_inter = inter
    return {
        "resolution": round(float(res), 4),
        "n_iterations": n_iters,
        "max_iou": round(best_iou_val, 4),
        "inter": best_inter,
        "comm_size": len(best_comm),
        "community": best_comm[:50],
        "wall_s": round(time.time() - t0, 1),
    }


def main() -> None:
    global _G, _REF
    t0 = time.time()
    n_workers = min(8, os.cpu_count() or 4)
    meta = json.loads((CKPT_DIR / "metadata.json").read_text())
    n_tokens = int(meta["num_tokens"])
    cooc = np.load(CKPT_DIR / "cooccurrence_counts.npy").astype(np.float64)
    fire = np.load(CKPT_DIR / "latent_firing_counts.npy").astype(np.float64)

    tiling = json.loads(TILING_JSON.read_text())
    _REF = frozenset(int(x["id"]) for x in tiling["latents"])
    print(f"[Track A2] Loaded 16384x16384 co-occurrence ({n_tokens:,} Pile tokens), {len(_REF)} ref latents, {n_workers} workers", flush=True)

    res_100k = np.geomspace(1.0, 1e4, 25).tolist()
    res_3m = [3.0, 10.0, 30.0, 75.0, 150.0, 300.0, 600.0, 1000.0, 1800.0, 3200.0, 6000.0]
    metrics = ["ising", "pmi", "npmi", "jaccard", "cosine"]
    ctx = mp.get_context("fork")

    out_path = RES_DIR / "track_a2_sae_clustering.json"
    if out_path.exists():
        results = json.loads(out_path.read_text())
        results.setdefault("by_metric", {})
        print(f"[Track A2] Resuming from checkpoint: already saved { {k: list(v.keys()) for k, v in results['by_metric'].items()} }", flush=True)
    else:
        results = {
            "experiment": "track_a2_sae_leiden_clustering",
            "sae": tiling["sae"],
            "num_pile_tokens": n_tokens,
            "ref_latents": sorted(_REF),
            "budgets": [100_000, 3_000_000],
            "by_metric": {},
        }

    for m in metrics:
        existing_m = results["by_metric"].get(m, {})
        if all(str(b) in existing_m for b in (100_000, 3_000_000)):
            print(f"\n[Track A2] Metric={m} already complete in checkpoint — skipping!", flush=True)
            continue
        print(f"\n[Track A2] Metric={m} ...", flush=True)
        sim = build_similarity_matrix(m, cooc, fire, n_tokens)
        results["by_metric"].setdefault(m, {})
        for budget in (100_000, 3_000_000):
            if str(budget) in results["by_metric"][m]:
                print(f"  metric={m:8s} budget={budget:9,d} already in checkpoint — skipping!", flush=True)
                continue
            tb = time.time()
            _G, thresh = build_topk_igraph(sim, budget)
            res_list = res_100k if budget == 100_000 else res_3m
            n_iters = -1 if budget == 100_000 else 10
            tasks = [(r, n_iters, 0) for r in res_list]
            rows = []
            with ctx.Pool(processes=n_workers) as pool:
                for row in pool.imap_unordered(_leiden_worker, tasks):
                    rows.append(row)
                    if budget == 3_000_000:
                        print(f"    [{m} 3M] res={row['resolution']:7.1f} -> IoU={row['max_iou']:.4f} (hits={row['inter']}/20, size={row['comm_size']}, {row['wall_s']}s)", flush=True)
            rows.sort(key=lambda r: r["resolution"])
            best_row = max(rows, key=lambda r: r["max_iou"])
            curve = [
                {"resolution": r["resolution"], "max_iou": r["max_iou"], "inter": r["inter"], "comm_size": r["comm_size"]}
                for r in rows
            ]
            results["by_metric"][m][str(budget)] = {
                "threshold": round(thresh, 6),
                "elapsed_s": round(time.time() - tb, 1),
                "best": {
                    "iou": best_row["max_iou"],
                    "resolution": best_row["resolution"],
                    "inter": best_row["inter"],
                    "comm_size": best_row["comm_size"],
                    "community": best_row["community"],
                    "n_iterations": best_row["n_iterations"],
                },
                "curve": curve,
            }
            print(
                f"  metric={m:8s} budget={budget:9,d} | max_IoU={best_row['max_iou']:.4f} "
                f"(hits={best_row['inter']}/{len(_REF)}, size={best_row['comm_size']}, "
                f"res={best_row['resolution']}) in {time.time()-tb:.1f}s",
                flush=True,
            )
            _G = None
            (RES_DIR / "track_a2_sae_clustering.json").write_text(json.dumps(results, indent=2) + "\n")
        del sim

    ising_3m = results["by_metric"]["ising"]["3000000"]["best"]["iou"]
    cos_3m = results["by_metric"]["cosine"]["3000000"]["best"]["iou"]
    ising_100k = results["by_metric"]["ising"]["100000"]["best"]["iou"]
    cos_100k = results["by_metric"]["cosine"]["100000"]["best"]["iou"]
    results["f3_verdict"] = {
        "ising_3M_max_iou": ising_3m,
        "cosine_3M_max_iou": cos_3m,
        "lift_3M_vs_cosine": round(ising_3m - cos_3m, 4),
        "ising_100k_max_iou": ising_100k,
        "cosine_100k_max_iou": cos_100k,
        "lift_100k_vs_cosine": round(ising_100k - cos_100k, 4),
        "confirmed": bool(ising_3m >= 0.65 and (ising_3m - cos_3m) >= 0.20),
    }
    results["total_elapsed_s"] = round(time.time() - t0, 1)
    (RES_DIR / "track_a2_sae_clustering.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\n[Track A2] DONE in {results['total_elapsed_s']}s | F3={results['f3_verdict']}", flush=True)


if __name__ == "__main__":
    main()
