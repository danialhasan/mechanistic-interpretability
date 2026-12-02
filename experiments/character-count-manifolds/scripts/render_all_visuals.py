#!/usr/bin/env python3
"""Render publication-grade figures (PNG + SVG) and Simplex-style 3D rainbow-sheet hero MP4 videos
for all completed tracks (A1 Toy Theory, A2 SAE Clustering, B Qwen3-8B, C TML-d24-varloop-research).

Usage:
  uv run --with numpy --with matplotlib python3 scripts/render_all_visuals.py --only a
  uv run --with numpy --with matplotlib python3 scripts/render_all_visuals.py --only b c videos
"""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PALETTE = {
    "ising": "#D55E00",     # vermillion
    "pmi": "#0072B2",       # blue
    "npmi": "#009E73",      # bluish green
    "jaccard": "#CC79A7",   # reddish purple
    "cosine": "#7F7F7F",    # neutral grey
}


def rainbow_colors(counts: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Exact Simplex HLS rainbow: hue = (1 - min(c/W, 1))*240 deg (blue->red), lightness 0.75->0.30."""
    w_min, w_max = float(widths.min()), float(widths.max())
    denom = max(w_max - w_min, 1.0)
    cols = np.empty((len(counts), 3), dtype=np.float32)
    for i, (c, w) in enumerate(zip(counts, widths)):
        hue = (1.0 - min(float(c) / max(float(w), 1.0), 1.0)) * 240.0 / 360.0
        light = 0.75 - 0.45 * (float(w) - w_min) / denom
        cols[i] = colorsys.hls_to_rgb(hue, light, 0.80)
    return cols


def render_fig1_track_a() -> None:
    a1_json = RES_DIR / "track_a1_toy_linewrap.json"
    a1_npz = DATA_DIR / "toy_linewrap_centroids.npz"
    a2_json = RES_DIR / "track_a2_sae_clustering.json"
    if not (a1_json.exists() and a1_npz.exists() and a2_json.exists()):
        print("[render] Skipping Fig 1 (missing Track A1 or A2 outputs)")
        return

    a1 = json.loads(a1_json.read_text())
    npz = np.load(a1_npz)
    a2 = json.loads(a2_json.read_text())

    counts = npz["cell_c"]
    widths = npz["cell_w"]
    cols = rainbow_colors(counts, widths)
    all_nl = npz["all_nl"].astype(np.float64)
    th_c = all_nl - all_nl.mean(axis=0, keepdims=True)
    U_t, S_t, _ = np.linalg.svd(th_c, full_matrices=False)
    th_p3 = U_t[:, :3] * S_t[:3]
    # Align live Layer 3 activations via OLS onto theory 3D space for clean visual comparison
    act_l3 = npz["centroids"][-1].astype(np.float64)
    X = act_l3 - act_l3.mean(axis=0, keepdims=True)
    Y = th_p3 - th_p3.mean(axis=0, keepdims=True)
    coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    pred_l3 = X @ coef

    # Normalize both to [-1, 1]
    th_norm = Y / max(float(np.abs(Y).max()), 1e-12)
    l3_norm = pred_l3 / max(float(np.abs(pred_l3).max()), 1e-12)

    fig = plt.figure(figsize=(14.5, 10.5), dpi=220)
    gs = GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.22)

    # Panel A: Analytical Markov Predictive-State Sheet
    ax_a = fig.add_subplot(gs[0, 0], projection="3d")
    ax_a.scatter(th_norm[:, 0], th_norm[:, 1], np.full(len(th_norm), -1.05), s=1.8, c="0.5", alpha=0.16, linewidths=0, depthshade=False)
    ax_a.scatter(th_norm[:, 0], th_norm[:, 1], th_norm[:, 2], s=3.0, c=cols, alpha=0.76, linewidths=0, depthshade=False)
    ax_a.set_box_aspect((1, 1, 0.95), zoom=1.42)
    ax_a.view_init(elev=20, azim=-28)
    ax_a.set_xlim(-0.82, 0.82); ax_a.set_ylim(-0.82, 0.82); ax_a.set_zlim(-1.10, 0.85)
    ax_a.set_axis_off()
    ax_a.set_title("A. Analytical Markov Forecast Sheet (Theory, Top 3 PCs)", pad=4)

    # Panel B: Live Trained Toy Transformer Layer 3 Sheet
    ax_b = fig.add_subplot(gs[0, 1], projection="3d")
    ax_b.scatter(l3_norm[:, 0], l3_norm[:, 1], np.full(len(l3_norm), -1.05), s=1.8, c="0.5", alpha=0.16, linewidths=0, depthshade=False)
    ax_b.scatter(l3_norm[:, 0], l3_norm[:, 1], l3_norm[:, 2], s=3.0, c=cols, alpha=0.76, linewidths=0, depthshade=False)
    ax_b.set_box_aspect((1, 1, 0.95), zoom=1.42)
    ax_b.view_init(elev=20, azim=-28)
    ax_b.set_xlim(-0.82, 0.82); ax_b.set_ylim(-0.82, 0.82); ax_b.set_zlim(-1.10, 0.85)
    ax_b.set_axis_off()
    l3_m = a1["layer_metrics"][-1]
    ax_b.set_title(
        f"B. Live Toy Transformer Layer 3 (Apple MPS)\n"
        f"R²(act PC3 ← theory)={l3_m['r2_act_pc3_from_theory_all_nl']:.3f} vs linear(c,w,r)={l3_m['r2_act_pc3_from_linear_cwr']:.3f}",
        pad=4,
    )

    # Panel C: Layer-by-Layer Emergence of Predictive-State Folding
    ax_c = fig.add_subplot(gs[1, 0])
    layers_x = [m["layer"] for m in a1["layer_metrics"]]
    ax_c.plot(layers_x, [m["linear_probe_r2"]["c"] for m in a1["layer_metrics"]], "-o", lw=2.2, color="#0072B2", label="Probe R²(count c)")
    ax_c.plot(layers_x, [m["linear_probe_r2"]["r"] for m in a1["layer_metrics"]], "-s", lw=2.2, color="#009E73", label="Probe R²(remaining w - c)")
    ax_c.plot(layers_x, [m["r2_act_pc3_from_theory_all_nl"] for m in a1["layer_metrics"]], "-^", lw=2.5, color="#D55E00", label="R²(act PC3 ← Markov forecast)")
    ax_c.plot(layers_x, [m["r2_theory_all_nl_pc3_from_act"] for m in a1["layer_metrics"]], "--D", lw=2.2, color="#CC79A7", label="R²(Markov PC3 ← activations)")
    ax_c.plot(layers_x, [m["shuffled_null_r2_p95"] for m in a1["layer_metrics"]], ":", lw=1.8, color="#555555", label="Shuffled null (95th pct)")
    ax_c.set_xticks(layers_x)
    ax_c.set_xticklabels([f"Layer {l}" for l in layers_x])
    ax_c.set_ylim(-0.03, 1.08)
    ax_c.set_ylabel("Linear Alignment R²")
    ax_c.set_title("C. Nonlinear Predictive-State Folding Emerges at Layer 3")
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0, loc="lower right", bbox_to_anchor=(0.99, 0.04))
    ax_c.annotate(
        f"P(newline | c=W) = {a1['eval_newline_prob_at_line_end']:.2f}\nvs midline = {a1['eval_newline_prob_midline']:.4f}",
        xy=(3, l3_m["r2_theory_all_nl_pc3_from_act"]),
        xytext=(0.12, 0.78),
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFF7EC", ec="#D55E00", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )

    # Panel D: Unsupervised SAE Latent Clustering (Goodfire Variant on 1B-Token Pile Matrix)
    ax_d = fig.add_subplot(gs[1, 1])
    labels_map = {
        "ising": "Mean-field Inverse Ising |J|",
        "pmi": "PMI",
        "npmi": "NPMI",
        "jaccard": "Jaccard",
        "cosine": "SAE Decoder Cosine",
    }
    budget_key = "3000000" if all("3000000" in a2["by_metric"].get(m, {}) for m in labels_map) else "100000"
    for m, lbl in labels_map.items():
        if m not in a2["by_metric"] or budget_key not in a2["by_metric"][m]:
            continue
        entry = a2["by_metric"][m][budget_key]
        xs = [pt["resolution"] for pt in entry["curve"]]
        ys = [pt["max_iou"] for pt in entry["curve"]]
        peak = entry["best"]["iou"]
        lw = 2.8 if m == "ising" else 1.8
        ax_d.plot(xs, ys, "-o", markersize=4.5, lw=lw, color=PALETTE[m], label=f"{lbl} (peak={peak:.3f})")
        # Also plot dashed 100k curve for Ising if 3M is main
        if m == "ising" and budget_key == "3000000" and "100000" in a2["by_metric"][m]:
            e100 = a2["by_metric"][m]["100000"]
            ax_d.plot(
                [pt["resolution"] for pt in e100["curve"]],
                [pt["max_iou"] for pt in e100["curve"]],
                "--", lw=1.6, color=PALETTE[m], alpha=0.65,
                label=f"Ising |J| 100k budget (peak={e100['best']['iou']:.3f})",
            )

    ax_d.set_xscale("log")
    ax_d.set_ylim(-0.02, 1.02)
    ax_d.set_xlabel("Leiden Resolution Parameter (log scale)")
    ax_d.set_ylabel("Max IoU vs 20 Character-Count Latents")
    b_label = "3M edges" if budget_key == "3000000" else "100k edges"
    ax_d.set_title(f"D. Unsupervised SAE Clustering (Gemma-2-9B L11, 1B Tokens, {b_label})")
    ax_d.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3, loc="upper left")

    fig.suptitle(
        "Track A: First-Principles Predictive-State Geometry & Unsupervised SAE Manifold Discovery",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"fig1_toy_theory_and_sae_clustering.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[render] Wrote fig1_toy_theory_and_sae_clustering.png/.svg")


def render_fig2_qwen3() -> None:
    b_json = RES_DIR / "track_b_qwen3_8b.json"
    b_npz = DATA_DIR / "qwen3_8b_manifolds.npz"
    if not (b_json.exists() and b_npz.exists()):
        print("[render] Skipping Fig 2 (missing Track B Qwen3 outputs)")
        return

    b = json.loads(b_json.read_text())
    npz = np.load(b_npz)
    hex_p = npz["hex_power_norm"]       # (36, 33)
    dig_p = npz["digits_power_norm"]    # (36, 33)
    pro_p = npz["prose_power_norm"]     # (36, 33)
    p4_proj = npz["hex_p4_proj"]        # (64, 2)
    n_layers = hex_p.shape[0]
    counts_64 = np.arange(12, 76)

    fig = plt.figure(figsize=(15.5, 10.5), dpi=220)
    gs = GridSpec(2, 2, figure=fig, hspace=0.33, wspace=0.25)

    # Panel A: 3-column subgrid of Fourier Heatmaps (Hex vs Digits vs Prose)
    gs_a = gs[0, 0].subgridspec(1, 3, wspace=0.08)
    vmax = float(max(hex_p[:, 1:].max(), dig_p[:, 1:].max(), pro_p[:, 1:].max()))
    for idx, (title, arr) in enumerate([("A. Hexadecimal", hex_p), ("Digits", dig_p), ("Prose", pro_p)]):
        ax = fig.add_subplot(gs_a[0, idx])
        im = ax.imshow(arr[:, 1:].T, aspect="auto", origin="lower", cmap="magma", vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Layer", fontsize=9)
        ax.set_xticks([0, n_layers // 2, n_layers - 1])
        # Mark k=8 (period 8), k=16 (period 4), k=32 (period 2) -> index k-1
        if idx == 0:
            ax.set_yticks([3, 7, 15, 31])
            ax.set_yticklabels(["P16", "P8", "P4", "P2"], fontsize=8.5)
            ax.set_ylabel("Fourier Period (N=64)")
        else:
            ax.set_yticks([])
        ax.axhline(15, color="#56B4E9", ls="--", lw=0.8, alpha=0.8)
        ax.axhline(7, color="#009E73", ls=":", lw=0.8, alpha=0.8)
        ax.grid(False)
    cbar = fig.colorbar(im, ax=fig.axes[-3:], fraction=0.035, pad=0.03)
    cbar.set_label("Normalized Power", fontsize=8.5)

    # Panel B: Period-4 Diamond Plane (k=16 at peak layer)
    ax_b = fig.add_subplot(gs[0, 1])
    mod4_cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    ax_b.plot(p4_proj[:, 0], p4_proj[:, 1], color="0.75", lw=0.9, zorder=1)
    for r in range(4):
        m = (counts_64 % 4) == r
        ax_b.scatter(p4_proj[m, 0], p4_proj[m, 1], s=52, color=mod4_cols[r], edgecolor="white", lw=0.6, zorder=3, label=f"c ≡ {r} (mod 4)")
    # Annotate first 8 counts to show trajectory
    for ci in range(4):
        ax_b.annotate(str(counts_64[ci]), (p4_proj[ci, 0], p4_proj[ci, 1]), textcoords="offset points", xytext=(6, 4), fontsize=8, fontweight="bold")
    p4_l = b["hex_planes_meta"]["p4_layer"]
    p4_pow = b["fourier_hex_periodic"]["hex"]["peak_power_p4"]
    p4_null = b["fourier_hex_periodic"]["hex"]["null_p4_p99"]
    ax_b.set_title(f"B. Period-4 Diamond Plane (Qwen3-8B L{p4_l}, power={p4_pow:.2f} vs null p99={p4_null:.2f})")
    ax_b.set_xlabel("DFT k=16 Real Axis")
    ax_b.set_ylabel("DFT k=16 Imag Axis")
    ax_b.legend(frameon=True, facecolor="white", fontsize=8.5, loc="best")
    ax_b.set_aspect("equal", adjustable="datalim")

    # Panel C: Protected Causal Plane Ablation Curves (W=48 Hex)
    ax_c = fig.add_subplot(gs[1, 0])
    curves = b["causal_ablation"]["curves"]
    c_range = list(range(36, 49))
    plot_specs = [
        ("clean", "Clean baseline", "#111111", "-", 2.6),
        ("plane_p4", "Ablate Period-4 plane (2D)", "#E69F00", "-", 2.2),
        ("planes4", "Ablate Period-4 + Period-8 (4D)", "#D55E00", "-", 2.5),
        ("bands12", "Ablate P4+P8 bands (12D)", "#A50F15", "-", 2.5),
        ("offA12_orth", "Control: off-band 12D (A)", "#0072B2", "--", 1.8),
        ("offB12_orth", "Control: off-band 12D (B)", "#56B4E9", "--", 1.8),
        ("tokpc12_0", "Control: random top-50 PC (12D)", "#009E73", ":", 2.0),
    ]
    for key, lbl, col, ls, lw in plot_specs:
        if key not in curves:
            continue
        ymap = curves[key]["p_nl_by_count"]
        ys = [ymap.get(str(c), np.nan) for c in c_range]
        ax_c.plot(c_range, ys, linestyle=ls, lw=lw, color=col, marker="o", markersize=3.8, label=lbl)
    ax_c.set_xticks(c_range)
    ax_c.set_ylim(-0.03, 1.05)
    ax_c.set_xlabel("Character Count on Width-48 Hex Line")
    ax_c.set_ylabel("Mean P(newline token)")
    ax_c.set_title("C. Prose-Protected Causal Plane Ablation on Width-48 Hex")
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.0, loc="upper left")

    # Panel D: Double-Dissociation Bar Chart (Hex W=48 vs Prose Preservation W=48)
    ax_d = fig.add_subplot(gs[1, 1])
    prose_pres = b["causal_ablation"].get("prose_preservation_p_nl", {})
    bar_keys = ["clean", "plane_p4", "planes4", "bands12", "offA12_orth", "tokpc12_0"]
    bar_labels = ["Clean", "P4\n(2D)", "P4+P8\n(4D)", "Bands\n(12D)", "Off-Band\n(12D)", "Rand PC\n(12D)"]
    x = np.arange(len(bar_keys))
    hex_vals = [curves[k]["end_of_line_c48"] for k in bar_keys]
    ax_d.bar(x - 0.18, hex_vals, width=0.34, color="#D55E00", label="Hex W=48 P(NL | c=48)")
    prose_x, prose_vals = [], []
    for i, k in enumerate(bar_keys):
        if k in prose_pres:
            prose_x.append(i + 0.18)
            prose_vals.append(prose_pres[k])
    if prose_vals:
        ax_d.bar(prose_x, prose_vals, width=0.34, color="#0072B2", label="Prose W=48 P(NL | line-end)")
    for i, v in enumerate(hex_vals):
        ax_d.text(i - 0.18, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#8B3A00")
    for px, pv in zip(prose_x, prose_vals):
        ax_d.text(px, pv + 0.02, f"{pv:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#004C77")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(bar_labels, fontsize=8.8)
    ax_d.set_ylim(0.0, 1.15)
    ax_d.set_ylabel("End-of-Line Newline Probability")
    ax_d.set_title("D. Causal Audit (F2 Falsified): Prose Intact, Yet Random PCs Beat Bands")
    ax_d.legend(frameon=True, facecolor="white", fontsize=8.5, loc="upper right")

    fig.suptitle(
        f"Track B: Qwen3-8B-Base Hexadecimal Periodic Feature Manifold & Protected Causal Ablation ({b['gpu_name']})",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"fig2_qwen3_hex_periodic_and_ablation.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[render] Wrote fig2_qwen3_hex_periodic_and_ablation.png/.svg")


def render_fig3_varloop() -> None:
    c_json = RES_DIR / "track_c_varloop.json"
    c_npz = DATA_DIR / "varloop_manifolds.npz"
    b_json = RES_DIR / "track_b_qwen3_8b.json"
    if not (c_json.exists() and c_npz.exists()):
        print("[render] Skipping Fig 3 (missing Track C Varloop outputs)")
        return

    c = json.loads(c_json.read_text())
    npz = np.load(c_npz)
    visits = c["joint_count_width"]["visit_r2s"]
    xs = [v["visit_idx"] for v in visits]

    fig = plt.figure(figsize=(15.5, 10.5), dpi=220)
    gs = GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.24)

    # Helper: shade loop passes on x-axis
    def shade_passes(ax):
        colors_bg = ["#F0F4F8", "#E8F4FD", "#FEF3E2", "#E8F8F0", "#F5ECFA", "#FCECEC", "#EEEEEE"]
        # Prelude 0..5, Pass1 6..17, Pass2 18..29, Pass3 30..41, Pass4 42..53, Pass5 54..65, Coda 66..71
        spans = [(0, 5.5, "Pre"), (5.5, 17.5, "P1"), (17.5, 29.5, "P2"), (29.5, 41.5, "P3"), (41.5, 53.5, "P4"), (53.5, 65.5, "P5"), (65.5, 71.5, "Coda")]
        ymin, ymax = ax.get_ylim()
        for (lo, hi, tag), bg in zip(spans, colors_bg):
            ax.axvspan(lo, hi, color=bg, alpha=0.55, zorder=0)
            ax.text((lo + hi) / 2.0, ymax - 0.05 * (ymax - ymin), tag, ha="center", va="top", fontsize=8, fontweight="bold", color="#444444")

    # Panel A: Count / Width / Remaining Linear Probe R^2 Across All 72 Effective Visits
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.plot(xs, [v["probe_r2_c_top16"] for v in visits], lw=2.2, color="#0072B2", label="Varloop Probe R²(count c)")
    ax_a.plot(xs, [v["probe_r2_w_top16"] for v in visits], lw=2.2, color="#009E73", label="Varloop Probe R²(width w)")
    ax_a.plot(xs, [v["probe_r2_r_top16"] for v in visits], lw=2.4, color="#D55E00", label="Varloop Probe R²(remaining w - c)")
    ax_a.plot(xs, [v["pc1_3_var"] for v in visits], "--", lw=1.8, color="#CC79A7", label="Top-3 PC variance share")
    ax_a.set_ylim(-0.02, 1.08)
    ax_a.set_xlim(0, max(xs))
    shade_passes(ax_a)
    ax_a.set_xlabel("Effective Depth Visit (Prelude → 5×12 Shared Core → Coda)")
    ax_a.set_ylabel("Linear Probe R² / Variance Share")
    ax_a.set_title("A. Joint (Count × Width) Geometry Across 5 Recurrent Passes")
    ax_a.legend(frameon=True, facecolor="white", fontsize=8.0, loc="lower right")

    # Panel B: Cross-Pass Subspace Principal Angles & CKA at Core Anchor Layers
    ax_b = fig.add_subplot(gs[0, 1])
    cpg = c["joint_count_width"]["cross_pass_geometry"]
    pass_steps = [2, 3, 4, 5]
    for lid, col in [(6, "#0072B2"), (12, "#009E73"), (17, "#D55E00")]:
        info = cpg.get(f"L{lid}", {})
        ang_mean = [np.mean(info["vs_pass1_angles_deg"][f"p1_to_p{p}"]) for p in pass_steps if f"p1_to_p{p}" in info.get("vs_pass1_angles_deg", {})]
        cka_vals = [info["vs_pass1_cka"][f"p1_to_p{p}"] for p in pass_steps if f"p1_to_p{p}" in info.get("vs_pass1_cka", {})]
        ax_b.plot(pass_steps[:len(ang_mean)], ang_mean, "-o", lw=2.2, color=col, label=f"L{lid} Mean Principal Angle vs P1 (°)")
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    for lid, col in [(17, "#333333")]:
        info = cpg.get(f"L{lid}", {})
        cka_vals = [info["vs_pass1_cka"][f"p1_to_p{p}"] for p in pass_steps if f"p1_to_p{p}" in info.get("vs_pass1_cka", {})]
        ax_b2.plot(pass_steps[:len(cka_vals)], cka_vals, "--s", lw=2.0, color=col, label="L17 Linear CKA vs P1 (right axis)")
    ax_b.set_xticks(pass_steps)
    ax_b.set_xticklabels([f"P1→P{p}" for p in pass_steps])
    ax_b.set_ylabel("Mean Top-3 Subspace Principal Angle (°)")
    ax_b2.set_ylabel("Linear CKA Similarity vs Pass 1")
    ax_b.set_ylim(0.0, 9.2)
    ax_b2.set_ylim(0.0, 1.12)
    ax_b.set_title("B. Prose Sheet Subspace Rotation vs. Fixed-Point Convergence (F4)")
    lines1, lbls1 = ax_b.get_legend_handles_labels()
    lines2, lbls2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(lines1 + lines2, lbls1 + lbls2, frameon=True, facecolor="white", framealpha=0.95, fontsize=8.0, loc="center right")

    # Panel C: Hex vs Prose Fourier Power Across All 72 Visits (F5)
    ax_c = fig.add_subplot(gs[1, 0])
    hp = npz["hex_power_norm"]
    pp = npz["prose_power_norm"]
    ax_c.plot(xs, hp[:, 16], lw=2.2, color="#D55E00", label="Hex Period-4 (k=16)")
    ax_c.plot(xs, hp[:, 8], lw=2.5, color="#0072B2", label="Hex Period-8 (k=8, c mod 8)")
    ax_c.plot(xs, pp[:, 8], "--", lw=1.7, color="#7F7F7F", label="Prose Period-8 control")
    ax_c.axhline(c["fourier_hex_periodic"]["hex"]["null_p8_p99"], color="#333333", ls=":", lw=1.5, label="Shuffled null P8 (99th pct)")
    ymax_c = max(float(hp[:, 16].max()), float(hp[:, 8].max()), 2.0) * 1.32
    ax_c.set_ylim(0.0, ymax_c)
    ax_c.set_xlim(0, max(xs))
    shade_passes(ax_c)
    ax_c.set_xlabel("Effective Depth Visit (Prelude → 5×12 Shared Core → Coda)")
    ax_c.set_ylabel("Normalized Fourier Power (N=64)")
    ax_c.set_title("C. Hex Period-8 Clockwork Amplifies 2.8× Across Passes 1→4 (F5 Confirmed via P8; P4 Null)")
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.95, fontsize=7.8, loc="upper left", bbox_to_anchor=(0.0, 0.90))

    # Panel D: 3D Rainbow Sheet Evolution (Pass 1 L17 vs Pass 3 L17 vs Pass 5 L17)
    gs_d = gs[1, 1].subgridspec(1, 3, wspace=-0.06)
    pca3 = npz["joint_pca3"]
    cols = rainbow_colors(npz["joint_cell_c"], npz["joint_cell_w"])
    l17_map = {v["pass_num"]: v["visit_idx"] for v in visits if v["stage"] == "core" and v["layer_id"] == 17}
    for idx, pnum in enumerate([1, 3, 5]):
        ax3 = fig.add_subplot(gs_d[0, idx], projection="3d")
        vi = l17_map.get(pnum, min(len(pca3) - 1, 6 + 12 * pnum - 1))
        pt = pca3[vi]
        ax3.scatter(pt[:, 0], pt[:, 1], np.full(len(pt), -1.15), s=1.4, c="0.5", alpha=0.16, linewidths=0, depthshade=False)
        ax3.scatter(pt[:, 0], pt[:, 1], pt[:, 2], s=2.6, c=cols, alpha=0.72, linewidths=0, depthshade=False)
        ax3.set_box_aspect((1, 1, 0.9), zoom=1.45)
        ax3.view_init(elev=18, azim=-20)
        ax3.set_xlim(-0.95, 0.95); ax3.set_ylim(-0.95, 0.95); ax3.set_zlim(-1.2, 0.95)
        ax3.set_axis_off()
        r2_r = visits[vi]["probe_r2_r_top16"]
        ax3.set_title(f"D{idx+1}. L17 Pass {pnum}\nR²(r)={r2_r:.3f}", fontsize=9.5, pad=0)

    fig.suptitle(
        f"Track C Original Extension: Feature Manifolds Across Shared-Weight Recurrent Loop Passes ({c['model_id']})",
        fontsize=13.0, fontweight="bold", y=0.985,
    )
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"fig3_varloop_passes_vs_qwen3_depth.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[render] Wrote fig3_varloop_passes_vs_qwen3_depth.png/.svg")


def render_3d_sweep_video(
    pca3: np.ndarray,
    counts: np.ndarray,
    widths: np.ndarray,
    labels: list[str],
    out_mp4: Path,
    title: str,
    focus_indices: set[int] | None = None,
    stage_colors: list[str] | None = None,
) -> None:
    """Exact Simplex make_hero_video.py style 3D rainbow-sheet MP4 with floor drop shadow & slider."""
    n_steps = pca3.shape[0]
    cols = rainbow_colors(counts, widths)
    focus = focus_indices or set()

    frames = []
    for i in range(n_steps):
        if i == 0:
            hold = 8
        elif i == n_steps - 1:
            hold = 18
        elif i in focus:
            hold = 8
        else:
            hold = 2
        frames += [(pca3[i], labels[i], float(i))] * hold
        if i < n_steps - 1:
            interp = 10 if (i in focus or (i + 1) in focus) else 2
            for k in range(1, interp + 1):
                t = k / (interp + 1)
                t = t * t * (3.0 - 2.0 * t)
                lbl = labels[i] if t < 0.5 else labels[i + 1]
                frames.append(((1.0 - t) * pca3[i] + t * pca3[i + 1], lbl, i + t))

    Z_SHADOW = -1.3
    SLIDER_X0, SLIDER_X1, SLIDER_Y = 0.08, 0.92, 0.065
    fig = plt.figure(figsize=(7.2, 7.2))
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_position([0.0, 0.10, 1.0, 0.84])
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_zlim(Z_SHADOW, 1.05)
    ax.set_box_aspect((1, 1, 0.9), zoom=1.28)
    ax.view_init(elev=18, azim=-20)
    ax.set_axis_off()
    fig.text(0.5, 0.955, title, ha="center", va="top", fontsize=11.5, fontweight="bold", color="#111111")

    p0 = pca3[0]
    shadow = ax.scatter(p0[:, 0], p0[:, 1], np.full(len(p0), Z_SHADOW), s=2.2, c="0.45", alpha=0.16, linewidths=0, depthshade=False)
    cloud = ax.scatter(p0[:, 0], p0[:, 1], p0[:, 2], s=2.6, c=cols, alpha=0.68, linewidths=0, depthshade=False)

    xs_ticks = SLIDER_X0 + (SLIDER_X1 - SLIDER_X0) * np.arange(n_steps) / max(n_steps - 1, 1)
    fig.add_artist(plt.Line2D([SLIDER_X0, SLIDER_X1], [SLIDER_Y, SLIDER_Y], transform=fig.transFigure, color="0.65", lw=1.2))
    for idx_t, xt in enumerate(xs_ticks):
        tc = stage_colors[idx_t] if stage_colors else "0.7"
        fig.add_artist(plt.Line2D([xt, xt], [SLIDER_Y - 0.008, SLIDER_Y + 0.008], transform=fig.transFigure, color=tc, lw=1.0))
    knob = plt.Line2D([xs_ticks[0]], [SLIDER_Y], transform=fig.transFigure, marker="o", markersize=8.5, markerfacecolor="white", markeredgecolor="#111111", markeredgewidth=1.4, lw=0)
    fig.add_artist(knob)
    lbl_artist = fig.text(xs_ticks[0], SLIDER_Y + 0.024, labels[0], ha="center", fontsize=10.5, fontweight="bold", color="#111111")

    writer = FFMpegWriter(fps=30, extra_args=["-crf", "24", "-preset", "medium", "-pix_fmt", "yuv420p"])
    with writer.saving(fig, str(out_mp4), dpi=180):
        for proj, txt, frac in frames:
            shadow._offsets3d = (proj[:, 0], proj[:, 1], np.full(len(proj), Z_SHADOW))
            cloud._offsets3d = (proj[:, 0], proj[:, 1], proj[:, 2])
            x = SLIDER_X0 + (SLIDER_X1 - SLIDER_X0) * frac / max(n_steps - 1, 1)
            knob.set_xdata([x])
            lbl_artist.set_position((np.clip(x, 0.14, 0.86), SLIDER_Y + 0.024))
            lbl_artist.set_text(txt)
            writer.grab_frame()
    plt.close(fig)
    print(f"[render] Wrote {out_mp4.name} ({len(frames)} frames, {len(frames)/30:.1f}s)")


def render_videos() -> None:
    b_npz = DATA_DIR / "qwen3_8b_manifolds.npz"
    if b_npz.exists():
        d = np.load(b_npz)
        n_l = d["joint_pca3"].shape[0]
        render_3d_sweep_video(
            d["joint_pca3"],
            d["joint_cell_c"],
            d["joint_cell_w"],
            [f"Layer {i}" for i in range(n_l)],
            FIG_DIR / "qwen3_8b_count_width_sweep.mp4",
            title="Qwen3-8B-Base: 2D (Character Count × Line Width) Feature Manifold",
            focus_indices=set(range(8, 16)),
        )

    c_npz = DATA_DIR / "varloop_manifolds.npz"
    c_json = RES_DIR / "track_c_varloop.json"
    if c_npz.exists() and c_json.exists():
        d = np.load(c_npz)
        cj = json.loads(c_json.read_text())
        sched = cj["visit_schedule"]
        labels = []
        scols = []
        pass_cols = {0: "#7F7F7F", 1: "#0072B2", 2: "#E69F00", 3: "#009E73", 4: "#CC79A7", 5: "#D55E00"}
        focus = set()
        for vm in sched:
            if vm["stage"] == "core":
                labels.append(f"Pass {vm['pass_num']} · L{vm['layer_id']}")
                scols.append(pass_cols.get(vm["pass_num"], "#444444"))
                if vm["layer_id"] == 17:
                    focus.add(vm["visit_idx"])
            elif vm["stage"] == "prelude":
                labels.append(f"Prelude · L{vm['layer_id']}")
                scols.append("#999999")
            else:
                labels.append(f"Coda · L{vm['layer_id']}")
                scols.append("#222222")
        render_3d_sweep_video(
            d["joint_pca3"],
            d["joint_cell_c"],
            d["joint_cell_w"],
            labels,
            FIG_DIR / "varloop_count_width_loop_sweep.mp4",
            title="TML-d24-varloop: Feature Manifold Across 5 Shared-Weight Loop Passes",
            focus_indices=focus,
            stage_colors=scols,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["a", "b", "c", "videos"])
    args = ap.parse_args()
    targets = set(args.only)
    if "a" in targets:
        render_fig1_track_a()
    if "b" in targets:
        render_fig2_qwen3()
    if "c" in targets:
        render_fig3_varloop()
    if "videos" in targets:
        render_videos()


if __name__ == "__main__":
    main()
