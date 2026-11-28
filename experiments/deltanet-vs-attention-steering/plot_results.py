#!/usr/bin/env python3
"""Generate publication-grade plots from `persistence_metrics.json`.

Produces two vector SVG figures using Python's standard library (zero external
dependencies required) and optionally high-DPI PNG counterparts when matplotlib
is installed (e.g., on Google Colab):

  1. `persistence_decay.svg` (.png)
     Long-context steering persistence KL(L, d) and max Delta prob(L, d) across
     distractor token spans d, contrasting Gated DeltaNet vs Full-Attention
     layers alongside matched random-control baselines.

  2. `layer_type_null_lift.svg` (.png)
     Paired-layer comparison of neuron causal shift lift over interleaved
     norm-matched random controls (`null_pct`, fraction > null p95) and
     distinct-4-gram repetition coherence across doses (-0.8, +0.5, +0.8, +1.5).

Usage:
  python3 plot_results.py --input results/persistence_metrics.json --out-dir results/plots
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Colorblind-safe Okabe-Ito-inspired scientific palette
PALETTE = {
    "bg": "#ffffff",
    "panel": "#fafbfc",
    "grid": "#e5e9f0",
    "axis": "#3b4252",
    "text": "#1f2937",
    "muted": "#64748b",
    "deltanet": "#0072b2",      # deep blue
    "deltanet_alt": "#56b4e9",  # sky blue
    "full_attn": "#d55e00",     # vermilion
    "full_attn_alt": "#e69f00", # amber
    "control": "#6b7280",       # neutral slate
}


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _nice_max(val: float, floor: float = 1e-4) -> float:
    v = max(val, floor)
    exp = math.floor(math.log10(v))
    base = 10.0 ** exp
    frac = v / base
    if frac <= 1.2:
        step = 1.2
    elif frac <= 1.5:
        step = 1.5
    elif frac <= 2.0:
        step = 2.0
    elif frac <= 3.0:
        step = 3.0
    elif frac <= 5.0:
        step = 5.0
    else:
        step = 10.0
    return step * base


def _format_num(v: float) -> str:
    if v == 0:
        return "0"
    av = abs(v)
    if av >= 100:
        return f"{v:.0f}"
    if av >= 1:
        return f"{v:.2f}"
    if av >= 0.01:
        return f"{v:.3f}"
    return f"{v:.1e}"


def render_persistence_decay_svg(receipt: Dict[str, Any]) -> str:
    """Render two-panel SVG: KL(L, d) persistence & Delta-prob(L, d) decay."""
    exp2 = receipt.get("experiment_2_persistence", {})
    mode = receipt.get("mode", "unknown")
    model_id = receipt.get("model_id", "unknown")
    hook_mode = receipt.get("config", {}).get("hook_mode", "mlp_down")

    width, height = 1080, 495
    margin_top, margin_bottom = 84, 96
    panel_w = 430
    panel_h = height - margin_top - margin_bottom
    panel_xs = [76, 594]

    layer_keys = sorted(exp2.keys(), key=int)
    delta_count = 0
    full_count = 0
    series: List[Dict[str, Any]] = []
    all_spans: List[int] = []

    for lk in layer_keys:
        entry = exp2[lk]
        ltype = entry["layer_type"]
        if ltype == "linear_attention":
            color = PALETTE["deltanet"] if delta_count % 2 == 0 else PALETTE["deltanet_alt"]
            delta_count += 1
            short_kind = "DeltaNet"
        else:
            color = PALETTE["full_attn"] if full_count % 2 == 0 else PALETTE["full_attn_alt"]
            full_count += 1
            short_kind = "Full-Attn"

        spans = entry["spans"]
        xs = [int(s["distractor_tokens"]) for s in spans]
        all_spans.extend(xs)
        kls = [float(s["neuron_mean_kl"]) for s in spans]
        ctrl_kls = [float(s["control_mean_kl"]) for s in spans]
        dps = [float(s["neuron_mean_max_delta_prob"]) for s in spans]
        ret = entry.get("decay_fit", {}).get("retention_ratio", 0.0)
        hl = entry.get("decay_fit", {}).get("half_life_tokens")
        if hl is None:
            hl_txt = "t½=∞"
        elif hl > 100_000:
            hl_txt = "t½>100k"
        elif hl >= 10_000:
            hl_txt = f"t½={hl / 1000.0:.1f}k"
        else:
            hl_txt = f"t½={hl:.0f}"
        series.append({
            "label": f"L{entry['layer']} {short_kind} (R={ret:.2f}, {hl_txt})",
            "layer_type": ltype,
            "color": color,
            "xs": xs,
            "kls": kls,
            "ctrl_kls": ctrl_kls,
            "dps": dps,
        })

    unique_spans = sorted(set(all_spans)) or [1, 2]
    log_xs = [math.log2(max(1, d)) for d in unique_spans]
    min_lx, max_lx = min(log_xs), max(log_xs)
    if abs(max_lx - min_lx) < 1e-9:
        max_lx = min_lx + 1.0

    max_kl = _nice_max(max([v for s in series for v in s["kls"] + s["ctrl_kls"]] or [0.1]))
    max_dp = _nice_max(max([v for s in series for v in s["dps"]] or [0.05]))

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="{PALETTE["bg"]}" />',
        '<style>'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }'
        '.title { font-size: 16px; font-weight: 700; fill: #111827; }'
        '.subtitle { font-size: 11.5px; fill: #4b5563; }'
        '.panel-title { font-size: 13px; font-weight: 600; fill: #1f2937; }'
        '.tick { font-size: 10.5px; fill: #4b5563; }'
        '.axis-label { font-size: 11.5px; font-weight: 600; fill: #374151; }'
        '.legend { font-size: 10.5px; fill: #1f2937; }'
        '</style>',
        f'<text x="76" y="30" class="title">Long-Context Causal Steering Persistence: Gated DeltaNet vs Full-Attention</text>',
        f'<text x="76" y="49" class="subtitle">Model: {_esc(model_id)} | Mode: {_esc(mode)} | Hook: {_esc(hook_mode)} | Trigger-window intervention only; steering OFF across distractors</text>',
    ]

    panels = [
        (panel_xs[0], "A. Next-Token KL Divergence KL(L, d)", "KL Divergence (nats)", "kls", max_kl, True),
        (panel_xs[1], "B. Peak Next-Token Shift max Δprob(L, d)", "max (P_steered − P_base)", "dps", max_dp, False),
    ]

    for px, ptitle, ylabel, field, ymax, draw_ctrl in panels:
        parts.append(
            f'<rect x="{px}" y="{margin_top}" width="{panel_w}" height="{panel_h}" '
            f'fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}" stroke-width="1" />'
        )
        parts.append(f'<text x="{px}" y="{margin_top - 10}" class="panel-title">{_esc(ptitle)}</text>')

        # Horizontal grid + y-ticks
        for i in range(5):
            frac = i / 4.0
            val = ymax * frac
            yy = margin_top + panel_h - frac * panel_h
            parts.append(
                f'<line x1="{px}" y1="{yy:.1f}" x2="{px + panel_w}" y2="{yy:.1f}" '
                f'stroke="{PALETTE["grid"]}" stroke-width="1" />'
            )
            parts.append(
                f'<text x="{px - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{_format_num(val)}</text>'
            )

        # Vertical grid + x-ticks (log2 distractor length)
        for d in unique_spans:
            lx = (math.log2(max(1, d)) - min_lx) / (max_lx - min_lx)
            xx = px + 18 + lx * (panel_w - 36)
            parts.append(
                f'<line x1="{xx:.1f}" y1="{margin_top}" x2="{xx:.1f}" y2="{margin_top + panel_h}" '
                f'stroke="{PALETTE["grid"]}" stroke-dasharray="3,3" stroke-width="1" />'
            )
            parts.append(
                f'<text x="{xx:.1f}" y="{margin_top + panel_h + 18}" text-anchor="middle" class="tick">{d}</text>'
            )

        # Axes lines
        parts.append(
            f'<line x1="{px}" y1="{margin_top + panel_h}" x2="{px + panel_w}" y2="{margin_top + panel_h}" '
            f'stroke="{PALETTE["axis"]}" stroke-width="1.3" />'
        )
        parts.append(
            f'<line x1="{px}" y1="{margin_top}" x2="{px}" y2="{margin_top + panel_h}" '
            f'stroke="{PALETTE["axis"]}" stroke-width="1.3" />'
        )

        # Axis labels
        parts.append(
            f'<text x="{px + panel_w / 2:.1f}" y="{margin_top + panel_h + 38}" text-anchor="middle" '
            f'class="axis-label">Neutral Distractor Length d (tokens, log scale)</text>'
        )
        parts.append(
            f'<text x="{px - 52}" y="{margin_top + panel_h / 2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 {px - 52} {margin_top + panel_h / 2:.1f})" class="axis-label">{_esc(ylabel)}</text>'
        )

        # Plot each series
        for s in series:
            pts = []
            for x_val, y_val in zip(s["xs"], s[field]):
                lx = (math.log2(max(1, x_val)) - min_lx) / (max_lx - min_lx)
                xx = px + 18 + lx * (panel_w - 36)
                yy = margin_top + panel_h - min(1.0, y_val / ymax) * panel_h
                pts.append((xx, yy))

            if draw_ctrl:
                cpts = []
                for x_val, y_val in zip(s["xs"], s["ctrl_kls"]):
                    lx = (math.log2(max(1, x_val)) - min_lx) / (max_lx - min_lx)
                    xx = px + 18 + lx * (panel_w - 36)
                    yy = margin_top + panel_h - min(1.0, y_val / ymax) * panel_h
                    cpts.append((xx, yy))
                cpath = " ".join(f"{x:.1f},{y:.1f}" for x, y in cpts)
                parts.append(
                    f'<polyline fill="none" stroke="{s["color"]}" stroke-opacity="0.38" '
                    f'stroke-dasharray="4,4" stroke-width="1.4" points="{cpath}" />'
                )

            path_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            parts.append(
                f'<polyline fill="none" stroke="{s["color"]}" stroke-width="2.4" points="{path_str}" />'
            )
            for xx, yy in pts:
                if s["layer_type"] == "linear_attention":
                    parts.append(
                        f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.2" fill="{s["color"]}" stroke="#fff" stroke-width="1.2" />'
                    )
                else:
                    parts.append(
                        f'<rect x="{xx - 4:.1f}" y="{yy - 4:.1f}" width="8" height="8" fill="{s["color"]}" stroke="#fff" stroke-width="1.2" />'
                    )

    # Bottom legend (two clean non-overlapping rows)
    leg_y = height - 34
    x_cursor = 76
    step_x = min(245, int((width - 100) / max(1, len(series))))
    for s in series:
        parts.append(f'<line x1="{x_cursor}" y1="{leg_y - 4}" x2="{x_cursor + 18}" y2="{leg_y - 4}" stroke="{s["color"]}" stroke-width="2.5" />')
        parts.append(f'<text x="{x_cursor + 24}" y="{leg_y}" class="legend">{_esc(s["label"])}</text>')
        x_cursor += step_x
    parts.append(
        f'<text x="76" y="{height - 13}" class="subtitle">Solid lines = real neurons (circles = Gated DeltaNet, squares = Full-Attention) | Dashed lines = norm-matched random null controls</text>'
    )
    parts.append("</svg>\n")
    return "\n".join(parts)


def render_layer_null_lift_svg(receipt: Dict[str, Any]) -> str:
    """Render two-panel SVG: Exp 1 null-control lift & distinct-4 dose response."""
    exp1 = receipt.get("experiment_1_paired_sweep", {})
    model_id = receipt.get("model_id", "unknown")
    doses = [f"{float(d):+g}" for d in receipt.get("config", {}).get("doses", [-0.8, 0.5, 0.8, 1.5])]

    width, height = 1080, 460
    margin_top, margin_bottom = 84, 72
    panel_w = 430
    panel_h = height - margin_top - margin_bottom
    panel_xs = [76, 594]

    layer_keys = sorted(exp1.keys(), key=int)
    entries = [exp1[k] for k in layer_keys]

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" fill="{PALETTE["bg"]}" />',
        '<style>'
        'text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }'
        '.title { font-size: 16px; font-weight: 700; fill: #111827; }'
        '.subtitle { font-size: 11.5px; fill: #4b5563; }'
        '.panel-title { font-size: 13px; font-weight: 600; fill: #1f2937; }'
        '.tick { font-size: 10.5px; fill: #4b5563; }'
        '.axis-label { font-size: 11.5px; font-weight: 600; fill: #374151; }'
        '.bar-val { font-size: 10px; font-weight: 600; fill: #1f2937; }'
        '</style>',
        '<text x="76" y="30" class="title">Paired Layer Steering Sweep: Null-Control Lift &amp; Repetition Collapse</text>',
        f'<text x="76" y="49" class="subtitle">Model: {_esc(model_id)} | Interleaved norm-matched random direction controls | Calibrated residual-norm doses</text>',
    ]

    # Panel A: Grouped bar chart of Mean null_pct & Frac > Null p95 per layer
    px = panel_xs[0]
    parts.append(
        f'<rect x="{px}" y="{margin_top}" width="{panel_w}" height="{panel_h}" '
        f'fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}" stroke-width="1" />'
    )
    parts.append(f'<text x="{px}" y="{margin_top - 10}" class="panel-title">A. Causal Lift Above Matched Random Controls</text>')
    for i in range(6):
        val = i * 0.2
        yy = margin_top + panel_h - val * panel_h
        parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + panel_w}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" />')
        parts.append(f'<text x="{px - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{val:.0%}</text>')

    # 50% chance baseline for null_pct
    y50 = margin_top + panel_h - 0.5 * panel_h
    parts.append(
        f'<line x1="{px}" y1="{y50:.1f}" x2="{px + panel_w}" y2="{y50:.1f}" '
        f'stroke="{PALETTE["control"]}" stroke-dasharray="5,4" stroke-width="1.2" />'
    )

    n_groups = max(1, len(entries))
    group_w = panel_w / n_groups
    bar_w = min(34.0, group_w * 0.30)

    for idx, entry in enumerate(entries):
        cx = px + (idx + 0.5) * group_w
        is_delta = entry["layer_type"] == "linear_attention"
        c_main = PALETTE["deltanet"] if is_delta else PALETTE["full_attn"]
        c_light = PALETTE["deltanet_alt"] if is_delta else PALETTE["full_attn_alt"]

        v1 = float(entry["mean_null_pct_kl"])
        v2 = float(entry["frac_above_null_p95_kl"])

        h1 = max(2.0, v1 * panel_h)
        h2 = max(2.0, v2 * panel_h)
        parts.append(f'<rect x="{cx - bar_w - 3:.1f}" y="{margin_top + panel_h - h1:.1f}" width="{bar_w:.1f}" height="{h1:.1f}" fill="{c_main}" rx="2" />')
        parts.append(f'<text x="{cx - bar_w / 2 - 3:.1f}" y="{margin_top + panel_h - h1 - 5:.1f}" text-anchor="middle" class="bar-val">{v1:.2f}</text>')
        parts.append(f'<rect x="{cx + 3:.1f}" y="{margin_top + panel_h - h2:.1f}" width="{bar_w:.1f}" height="{h2:.1f}" fill="{c_light}" rx="2" />')
        parts.append(f'<text x="{cx + bar_w / 2 + 3:.1f}" y="{margin_top + panel_h - h2 - 5:.1f}" text-anchor="middle" class="bar-val">{v2:.0%}</text>')

        lbl = f"L{entry['layer']} {'DeltaNet' if is_delta else 'Full-Attn'}"
        parts.append(f'<text x="{cx:.1f}" y="{margin_top + panel_h + 18}" text-anchor="middle" class="tick">{lbl}</text>')

    parts.append(f'<line x1="{px}" y1="{margin_top + panel_h}" x2="{px + panel_w}" y2="{margin_top + panel_h}" stroke="{PALETTE["axis"]}" stroke-width="1.3" />')
    parts.append(f'<line x1="{px}" y1="{margin_top}" x2="{px}" y2="{margin_top + panel_h}" stroke="{PALETTE["axis"]}" stroke-width="1.3" />')
    parts.append(f'<text x="{px + panel_w / 2:.1f}" y="{margin_top + panel_h + 38}" text-anchor="middle" class="axis-label">Left bar: Mean null_pct | Right bar: Share &gt; null p95</text>')

    # Panel B: Distinct-4-gram coherence across doses (DeltaNet vs Full-Attn vs Controls)
    px2 = panel_xs[1]
    parts.append(
        f'<rect x="{px2}" y="{margin_top}" width="{panel_w}" height="{panel_h}" '
        f'fill="{PALETTE["panel"]}" stroke="{PALETTE["grid"]}" stroke-width="1" />'
    )
    parts.append(f'<text x="{px2}" y="{margin_top - 10}" class="panel-title">B. Distinct-4-Gram Coherence Across Doses</text>')
    for i in range(6):
        val = i * 0.2
        yy = margin_top + panel_h - val * panel_h
        parts.append(f'<line x1="{px2}" y1="{yy:.1f}" x2="{px2 + panel_w}" y2="{yy:.1f}" stroke="{PALETTE["grid"]}" />')
        parts.append(f'<text x="{px2 - 8}" y="{yy + 3.5:.1f}" text-anchor="end" class="tick">{val:.1f}</text>')

    # Collapse threshold line at 0.75
    y75 = margin_top + panel_h - 0.75 * panel_h
    parts.append(
        f'<line x1="{px2}" y1="{y75:.1f}" x2="{px2 + panel_w}" y2="{y75:.1f}" '
        f'stroke="#b91c1c" stroke-dasharray="4,4" stroke-width="1.2" />'
    )
    parts.append(f'<text x="{px2 + panel_w - 6}" y="{y75 - 5:.1f}" text-anchor="end" class="tick" fill="#b91c1c">collapse threshold (0.75)</text>')

    def mean_d4_by_type(ltype: Optional[str], field: str) -> List[float]:
        out = []
        for dk in doses:
            vals = [
                e["by_dose"][dk][field]
                for e in entries
                if (ltype is None or e["layer_type"] == ltype) and dk in e["by_dose"]
            ]
            out.append(sum(vals) / len(vals) if vals else 1.0)
        return out

    curves = [
        ("Gated DeltaNet Neurons", PALETTE["deltanet"], mean_d4_by_type("linear_attention", "neuron_mean_distinct4"), False),
        ("Full-Attention Neurons", PALETTE["full_attn"], mean_d4_by_type("full_attention", "neuron_mean_distinct4"), False),
        ("Random Null Controls", PALETTE["control"], mean_d4_by_type(None, "control_mean_distinct4"), True),
    ]

    x_step = (panel_w - 60) / max(1, len(doses) - 1)
    for i, dk in enumerate(doses):
        xx = px2 + 30 + i * x_step
        parts.append(f'<text x="{xx:.1f}" y="{margin_top + panel_h + 18}" text-anchor="middle" class="tick">{_esc(dk)}×</text>')

    for label, color, ys, dashed in curves:
        pts = [
            (px2 + 30 + i * x_step, margin_top + panel_h - max(0.0, min(1.0, y)) * panel_h)
            for i, y in enumerate(ys)
        ]
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.4"{dash} points="{pstr}" />')
        for xx, yy in pts:
            parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.0" fill="{color}" stroke="#fff" stroke-width="1.2" />')

    parts.append(f'<line x1="{px2}" y1="{margin_top + panel_h}" x2="{px2 + panel_w}" y2="{margin_top + panel_h}" stroke="{PALETTE["axis"]}" stroke-width="1.3" />')
    parts.append(f'<line x1="{px2}" y1="{margin_top}" x2="{px2}" y2="{margin_top + panel_h}" stroke="{PALETTE["axis"]}" stroke-width="1.3" />')
    parts.append(f'<text x="{px2 + panel_w / 2:.1f}" y="{margin_top + panel_h + 38}" text-anchor="middle" class="axis-label">Steering Dose (× median residual L2 norm)</text>')

    # Legend
    leg_y = height - 18
    x_cur = 76
    for label, color, _, dashed in curves:
        dash = ' stroke-dasharray="4,3"' if dashed else ""
        parts.append(f'<line x1="{x_cur}" y1="{leg_y - 4}" x2="{x_cur + 20}" y2="{leg_y - 4}" stroke="{color}" stroke-width="2.5"{dash} />')
        parts.append(f'<text x="{x_cur + 26}" y="{leg_y}" class="tick">{_esc(label)}</text>')
        x_cur += 210
    parts.append("</svg>\n")
    return "\n".join(parts)


def maybe_render_pngs(receipt: Dict[str, Any], out_dir: Path) -> List[Path]:
    """Optionally render 300-DPI PNG charts with matplotlib if installed."""
    try:
        import matplotlib  # type: ignore
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except ImportError:
        return []

    written: List[Path] = []
    exp2 = receipt.get("experiment_2_persistence", {})
    if exp2:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)
        d_i, f_i = 0, 0
        for lk in sorted(exp2.keys(), key=int):
            entry = exp2[lk]
            is_d = entry["layer_type"] == "linear_attention"
            color = (PALETTE["deltanet"] if d_i % 2 == 0 else PALETTE["deltanet_alt"]) if is_d else (
                PALETTE["full_attn"] if f_i % 2 == 0 else PALETTE["full_attn_alt"]
            )
            marker = "o" if is_d else "s"
            if is_d:
                d_i += 1
            else:
                f_i += 1
            xs = [s["distractor_tokens"] for s in entry["spans"]]
            kls = [s["neuron_mean_kl"] for s in entry["spans"]]
            ctrl = [s["control_mean_kl"] for s in entry["spans"]]
            dps = [s["neuron_mean_max_delta_prob"] for s in entry["spans"]]
            lbl = f"L{entry['layer']} {'DeltaNet' if is_d else 'Full-Attn'}"
            ax1.plot(xs, kls, marker=marker, color=color, linewidth=2.0, label=lbl)
            ax1.plot(xs, ctrl, linestyle="--", color=color, alpha=0.35, linewidth=1.2)
            ax2.plot(xs, dps, marker=marker, color=color, linewidth=2.0, label=lbl)

        for ax, title, yl in (
            (ax1, "A. Next-Token KL Persistence KL(L, d)", "KL Divergence (nats)"),
            (ax2, "B. Peak Next-Token Shift max Δprob(L, d)", "max (P_steered − P_base)"),
        ):
            ax.set_xscale("log", base=2)
            all_xs = sorted({s["distractor_tokens"] for e in exp2.values() for s in e["spans"]})
            ax.set_xticks(all_xs)
            ax.set_xticklabels([str(v) for v in all_xs])
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(0.0, ymax * 1.15)
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Neutral Distractor Length d (tokens)")
            ax.set_ylabel(yl)
            ax.grid(True, linestyle=":", alpha=0.5)
        ax1.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
        hook_mode = receipt.get("config", {}).get("hook_mode", "mlp_down")
        fig.suptitle(
            f"Steering Persistence Across Hybrid Layers ({receipt.get('model_id')} | {hook_mode})",
            fontweight="bold",
        )
        fig.tight_layout()
        p1 = out_dir / "persistence_decay.png"
        fig.savefig(p1, dpi=220)
        plt.close(fig)
        written.append(p1)

    exp1 = receipt.get("experiment_1_paired_sweep", {})
    if exp1:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=200)
        keys = sorted(exp1.keys(), key=int)
        entries = [exp1[k] for k in keys]
        labels = [f"L{e['layer']}\n{'DeltaNet' if e['layer_type']=='linear_attention' else 'Full-Attn'}" for e in entries]
        x = list(range(len(entries)))
        w = 0.35
        ax1.bar([i - w / 2 for i in x], [e["mean_null_pct_kl"] for e in entries], width=w,
                color=[PALETTE["deltanet"] if e["layer_type"] == "linear_attention" else PALETTE["full_attn"] for e in entries],
                label="Mean null_pct")
        ax1.bar([i + w / 2 for i in x], [e["frac_above_null_p95_kl"] for e in entries], width=w,
                color=[PALETTE["deltanet_alt"] if e["layer_type"] == "linear_attention" else PALETTE["full_attn_alt"] for e in entries],
                label="Frac > null p95")
        ax1.axhline(0.5, linestyle="--", color=PALETTE["control"], linewidth=1.0)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylim(0, 1.12)
        ax1.set_title("A. Causal Lift Above Interleaved Random Controls", fontsize=11, fontweight="bold")
        ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
        ax1.grid(True, axis="y", linestyle=":", alpha=0.5)

        doses = [f"{float(d):+g}" for d in receipt.get("config", {}).get("doses", [-0.8, 0.5, 0.8, 1.5])]
        for lbl, lt, fld, col, ls in (
            ("DeltaNet Neurons", "linear_attention", "neuron_mean_distinct4", PALETTE["deltanet"], "-"),
            ("Full-Attn Neurons", "full_attention", "neuron_mean_distinct4", PALETTE["full_attn"], "-"),
            ("Random Controls", None, "control_mean_distinct4", PALETTE["control"], "--"),
        ):
            ys = []
            for dk in doses:
                vs = [e["by_dose"][dk][fld] for e in entries if (lt is None or e["layer_type"] == lt) and dk in e["by_dose"]]
                ys.append(sum(vs) / len(vs) if vs else 1.0)
            ax2.plot(doses, ys, marker="o", linestyle=ls, color=col, linewidth=2.0, label=lbl)
        ax2.axhline(0.75, linestyle="--", color="#b91c1c", linewidth=1.0)
        ax2.set_ylim(0, 1.08)
        ax2.set_title("B. Distinct-4-Gram Coherence Across Doses", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Steering Dose (× median residual norm)")
        ax2.set_ylabel("Distinct-4-Gram Ratio")
        ax2.grid(True, linestyle=":", alpha=0.5)
        ax2.legend(frameon=False, fontsize=8.5)
        fig.tight_layout()
        p2 = out_dir / "layer_type_null_lift.png"
        fig.savefig(p2, dpi=220)
        plt.close(fig)
        written.append(p2)

    return written


def generate_plots(input_path: Path, out_dir: Path, emit_png: bool = True) -> List[Path]:
    receipt = json.loads(input_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    if receipt.get("experiment_2_persistence"):
        p_decay = out_dir / "persistence_decay.svg"
        p_decay.write_text(render_persistence_decay_svg(receipt), encoding="utf-8")
        written.append(p_decay)

    if receipt.get("experiment_1_paired_sweep"):
        p_lift = out_dir / "layer_type_null_lift.svg"
        p_lift.write_text(render_layer_null_lift_svg(receipt), encoding="utf-8")
        written.append(p_lift)

    if emit_png:
        written.extend(maybe_render_pngs(receipt, out_dir))
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Plot Qwen3.5 DeltaNet vs Full-Attention steering persistence results")
    ap.add_argument("--input", default="results/persistence_metrics.json", help="Input JSON receipt from probe_persistence.py")
    ap.add_argument("--out-dir", default="results/plots", help="Output directory for SVG/PNG figures")
    ap.add_argument("--no-png", action="store_true", help="Skip optional matplotlib PNG generation")
    args = ap.parse_args(argv)

    written = generate_plots(Path(args.input), Path(args.out_dir), emit_png=not args.no_png)
    for p in written:
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
