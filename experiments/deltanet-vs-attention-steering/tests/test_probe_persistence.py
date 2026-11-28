#!/usr/bin/env python3
"""Unit and end-to-end smoke tests for probe_persistence.py and plot_results.py."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import plot_results  # noqa: E402
import probe_persistence as pp  # noqa: E402


class TestQwen35LayerMap(unittest.TestCase):
    def test_exact_32_layer_hybrid_map(self) -> None:
        arch = pp.QWEN35_4B_ARCH
        self.assertEqual(arch["num_hidden_layers"], 32)
        self.assertEqual(arch["hidden_size"], 2560)
        self.assertEqual(arch["intermediate_size"], 9216)
        self.assertEqual(arch["full_attention_layers"], [3, 7, 11, 15, 19, 23, 27, 31])
        self.assertEqual(len(arch["linear_attention_layers"]), 24)
        self.assertEqual(len(arch["full_attention_layers"]), 8)
        for idx in range(32):
            expected = "full_attention" if (idx + 1) % 4 == 0 else "linear_attention"
            self.assertEqual(pp.classify_qwen35_layer(idx), expected)

    def test_parse_layer_pairs_valid_and_invalid(self) -> None:
        pairs = pp.parse_layer_pairs("14:15,22:23")
        self.assertEqual(pairs, [(14, 15), (22, 23)])
        # Same-type pair must raise ValueError
        with self.assertRaises(ValueError):
            pp.parse_layer_pairs("13:14")
        with self.assertRaises(ValueError):
            pp.parse_layer_pairs("15:23")
        with self.assertRaises(ValueError):
            pp.parse_layer_pairs("14")


class TestCoreMetrics(unittest.TestCase):
    def test_null_percentile_math(self) -> None:
        null = [0.1, 0.2, 0.3, 0.4, 0.5]
        self.assertEqual(pp.compute_null_percentile(0.05, null), 0.0)
        self.assertEqual(pp.compute_null_percentile(0.25, null), 0.4)
        self.assertEqual(pp.compute_null_percentile(0.50, null), 0.8)
        self.assertEqual(pp.compute_null_percentile(0.99, null), 1.0)
        self.assertIsNone(pp.compute_null_percentile(0.5, []))

    def test_distinct_4_gram_and_collapse_rate(self) -> None:
        unique_seq = list(range(20))
        self.assertAlmostEqual(pp.distinct_n_gram_ratio(unique_seq, n=4), 1.0)
        loop_seq = [1, 2, 3, 4] * 10
        d4_loop = pp.distinct_n_gram_ratio(loop_seq, n=4)
        self.assertLess(d4_loop, 0.2)
        # Short sequence (<4 tokens) defaults to 1.0
        self.assertEqual(pp.distinct_n_gram_ratio([5, 5, 5], n=4), 1.0)

        mean_d4, col_rate = pp.repetition_collapse_rate([unique_seq, loop_seq], threshold=0.75)
        self.assertAlmostEqual(col_rate, 0.5)
        self.assertLess(mean_d4, 0.7)

    def test_delta_prob_ranking_rejects_far_tail_log_ratio_illusion(self) -> None:
        # Token 0: jumps from 1e-10 -> 1e-6 (huge log ratio ~9.2 nats, tiny Δprob ~1e-6)
        # Token 1: rises from 0.20 -> 0.55 (modest log ratio ~1.0 nats, huge Δprob +0.35)
        # Token 2: drops from 0.80 -> 0.45 (Δprob -0.35)
        base_probs = [1e-10, 0.20, 0.80 - 1e-10]
        alt_probs = [1e-6, 0.55, 0.45 - 1e-6]
        base_lp = [math.log(p) for p in base_probs]
        alt_lp = [math.log(p) for p in alt_probs]

        ranked = pp.delta_prob_ranking(base_lp, alt_lp, top_k=3, vocab=["tail", "riser", "faller"])
        self.assertEqual(ranked["top_risers"][0]["token"], "riser")
        self.assertAlmostEqual(ranked["max_delta_prob_rise"], 0.35, places=5)
        self.assertEqual(ranked["top_fallers"][0]["token"], "faller")
        self.assertAlmostEqual(ranked["max_delta_prob_fall"], 0.35, places=5)

        kl = pp.kl_divergence_from_logprobs(base_lp, alt_lp)
        self.assertGreater(kl, 0.2)
        self.assertAlmostEqual(pp.kl_divergence_from_logprobs(base_lp, base_lp), 0.0, places=9)

    def test_interleave_controls_balanced_across_prefixes(self) -> None:
        units = pp.interleave_units_with_controls(list(range(12)), n_controls=4)
        self.assertEqual(len(units), 16)
        self.assertEqual(sum(1 for k, _ in units if k == "neuron"), 12)
        self.assertEqual(sum(1 for k, _ in units if k == "random"), 4)
        # Every half should contain controls (not clustered at end)
        first_half_ctrl = sum(1 for k, _ in units[:8] if k == "random")
        second_half_ctrl = sum(1 for k, _ in units[8:] if k == "random")
        self.assertEqual(first_half_ctrl, 2)
        self.assertEqual(second_half_ctrl, 2)

    def test_exponential_decay_half_life_fit(self) -> None:
        tau_true = 200.0
        spans = [50, 100, 200, 400]
        vals = [0.8 * math.exp(-d / tau_true) for d in spans]
        fit = pp.fit_exponential_decay(spans, vals)
        self.assertAlmostEqual(fit["tau_tokens"], tau_true, delta=0.5)
        self.assertAlmostEqual(fit["half_life_tokens"], tau_true * math.log(2.0), delta=0.5)
        self.assertGreater(fit["log_r2"], 0.999)
        self.assertAlmostEqual(fit["retention_ratio"], math.exp(-350.0 / tau_true), delta=1e-3)


class TestSmokeEndToEnd(unittest.TestCase):
    def test_windowed_last_layer_negative_control_zero_leakage(self) -> None:
        """Windowed steering at [t0..t1] on the final layer's MLP must NOT affect final token."""
        backend = pp.SyntheticHybridBackend(num_layers=10, d_model=8, d_mlp=12, vocab_size=24, seed=7)
        ids, trigger_span = backend.build_persistence_tokens(16)
        base = backend.forward(ids)
        iv = {
            "layer": 9,  # last layer: no downstream sequence-mixing layer exists!
            "kind": "neuron",
            "neuron": 0,
            "add_act": 5.0,
            "hook_mode": "mlp_down",
            "span": trigger_span,
        }
        alt = backend.forward(ids, intervention=iv)
        kl = pp.kl_divergence_from_logprobs(base["logprobs"], alt["logprobs"])
        self.assertAlmostEqual(kl, 0.0, places=10)

    def test_smoke_cli_orx_and_plotting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_json = tmp_dir / "smoke_metrics.json"
            plots_dir = tmp_dir / "plots"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(EXP_DIR / "probe_persistence.py"),
                    "--smoke-test",
                    "--orx",
                    "--n-neurons",
                    "4",
                    "--n-controls",
                    "4",
                    "--out",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(out_json.exists())

            # Validate ::orx:: JSON telemetry lines
            orx_lines = [line for line in proc.stdout.splitlines() if line.startswith("::orx:: ")]
            self.assertGreaterEqual(len(orx_lines), 3)
            payloads = [json.loads(line.removeprefix("::orx:: ")) for line in orx_lines]
            self.assertIn("plan", payloads[0])
            self.assertIn("m", payloads[-1])

            # Validate receipt schema & built-in last-layer zero-leakage control
            receipt = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(receipt["mode"], "smoke_synthetic")
            self.assertEqual(receipt["qwen35_4b_reference_arch"]["num_hidden_layers"], 32)
            self.assertEqual(set(receipt["experiment_1_paired_sweep"].keys()), {"2", "3", "6", "7"})
            self.assertEqual(set(receipt["experiment_2_persistence"].keys()), {"2", "3", "6", "7"})
            zlc = receipt["zero_leakage_control"]
            self.assertTrue(zlc["passed"])
            self.assertAlmostEqual(zlc["max_kl"], 0.0, places=10)

            # Validate SVG plot generation
            written = plot_results.generate_plots(out_json, plots_dir, emit_png=False)
            names = {p.name for p in written}
            self.assertEqual(names, {"persistence_decay.svg", "layer_type_null_lift.svg"})
            for p in written:
                svg = p.read_text(encoding="utf-8")
                self.assertIn("<svg", svg)
                self.assertIn("</svg>", svg)


if __name__ == "__main__":
    unittest.main()
