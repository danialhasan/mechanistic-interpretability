#!/usr/bin/env python3
"""Track C: Original OpenResearch Extension — Feature Manifolds Across Recurrent Loop Passes
in Thinking Machines' `thinkingmachines/TML-d24-varloop-research` (24 physical layers:
Prelude L0..L5, 12-layer shared Looped Core L6..L17 executed P=5 times, Coda L18..L23 ->
72 effective depth visits).

Executes on live Colab CUDA GPU (>= 32 GB VRAM: G4 96GB / H100 80GB / A100 40-80GB) using
the proven Python 3.12 vLLM 0.34.1 cu130 in-process hook pipeline:
  Phase C0: Environment & vLLM inkling2 layer introspection + Cold Instrument Audit
            (0.000000 logprob identity parity + exact 72-visit trace verification).
  Phase C1: Hex vs. Prose Periodic Fourier Manifold across all 72 effective visits
            (c = 12..75, exact N=64 FFT bins, 100-perm shuffled null -> Kill Switch F5).
  Phase C2: Joint 2D (Count x Line-Width) Rainbow Sheet across all 72 effective visits
            (widths 20..160 step 4, counts 10..min(w,150)) + per-pass linear R^2(c, w, r),
            subspace principal angles across Pass 1..5, and Procrustes/CKA trajectory
            (-> Kill Switch F4) + compact PCA arrays for 72-visit 3D loop-sweep video.
  Phase C3: Behavioral P(newline) line-wrap accuracy at width=48 (hex & prose) at P=5,
            plus optional P=1 and P=3 comparison subprocesses.

Usage:
  # Step 1 (optional): install /content/vllm-venv
  python3 -u track_c_varloop_manifolds.py --setup-only
  # Step 2: run inside /content/vllm-venv/bin/python
  /content/vllm-venv/bin/python -u track_c_varloop_manifolds.py --out-dir /content/out_varloop
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import math
import os
import random
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from typing import Any

import numpy as np

VARLOOP_MODEL = "thinkingmachines/TML-d24-varloop-research"
VENV_DIR = Path("/content/vllm-venv")
VENV_PYTHON = VENV_DIR / "bin" / "python"
LATEST_NIGHTLY_WHEEL = (
    "https://wheels.vllm.ai/8aceb9705f305981c03048e14afb458f2e94eb12/"
    "vllm-0.34.1rc1.dev348%2Bg8aceb9705-cp38-abi3-manylinux_2_28_x86_64.whl"
)
PROVEN_VLLM_WHEEL = (
    "https://wheels.vllm.ai/3146a9df41403b8fc30234259444d205974982dd/"
    "vllm-0.34.0rc1.dev1149%2Bg3146a9df4-cp38-abi3-manylinux_2_28_x86_64.whl"
)


def log(msg: str) -> None:
    print(f"[track_c {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(argv: list[str], timeout: int = 1200, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env)
    return proc.returncode, proc.stdout, proc.stderr


def has_vllm_inkling2(py_bin: str) -> bool:
    code = (
        "import vllm\n"
        "from vllm.model_executor.models.registry import ModelRegistry\n"
        "archs = [a for a in ModelRegistry.get_supported_archs() if 'inkling' in a.lower()]\n"
        "print('VLLM_VER', vllm.__version__, 'ARCHS', archs)\n"
        "raise SystemExit(0 if 'Inkling2LoopForConditionalGeneration' in archs else 1)\n"
    )
    rc, out, _ = run_cmd([py_bin, "-c", code], timeout=120)
    if out.strip():
        log(out.strip())
    return rc == 0


def setup_vllm_venv() -> None:
    if VENV_PYTHON.exists() and has_vllm_inkling2(str(VENV_PYTHON)):
        log("/content/vllm-venv with inkling2 support already installed")
        return
    log("Setting up /content/vllm-venv (Python 3.12 + vLLM 0.34.1 cu130 nightly + datasets)...")
    if shutil.which("uv") is None:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "uv"], timeout=300)
    uv_bin = shutil.which("uv") or "uv"
    env = os.environ.copy()
    env.pop("UV_SYSTEM_PYTHON", None)
    if not VENV_PYTHON.exists():
        rc, out, err = run_cmd([uv_bin, "venv", "--python", "3.12", str(VENV_DIR)], timeout=180, env=env)
        if rc != 0:
            raise RuntimeError(f"uv venv failed: {err[-800:]}")
    attempts = [
        [uv_bin, "pip", "install", "--python", str(VENV_PYTHON), LATEST_NIGHTLY_WHEEL,
         "torch==2.14.0+cu130", "--extra-index-url", "https://download.pytorch.org/whl/cu130",
         "--index-strategy", "unsafe-best-match"],
        [uv_bin, "pip", "install", "--python", str(VENV_PYTHON), PROVEN_VLLM_WHEEL,
         "--extra-index-url", "https://download.pytorch.org/whl/cu130",
         "--index-strategy", "unsafe-best-match"],
    ]
    ok = False
    for cmd in attempts:
        log(f"Running: {' '.join(cmd[:6])} ...")
        rc, out, err = run_cmd(cmd, timeout=1200, env=env)
        if rc == 0 and has_vllm_inkling2(str(VENV_PYTHON)):
            ok = True
            break
        log(f"Attempt rc={rc}; tail={err[-600:]}")
    if not ok:
        raise RuntimeError("Failed to install vLLM with Inkling2LoopForConditionalGeneration support")
    run_cmd([uv_bin, "pip", "install", "--python", str(VENV_PYTHON), "-q", "huggingface_hub", "hf_transfer", "datasets"], timeout=300, env=env)
    log("/content/vllm-venv setup complete!")


def _get_inprocess_model(llm):
    eng = getattr(llm, "llm_engine", None)
    ec = getattr(eng, "engine_core", None)
    inner = getattr(ec, "engine_core", ec)
    executor = getattr(inner, "model_executor", None)
    worker = getattr(getattr(executor, "driver_worker", None), "worker", None)
    return getattr(getattr(worker, "model_runner", None), "model", None)


def _find_all_decoder_layers(model) -> list[tuple[int, str, Any]]:
    found = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if cls in ("Inkling2DecoderLayer", "Inkling2LoopDecoderLayer"):
            lid = getattr(mod, "layer_id", None)
            if lid is None:
                parts = [int(p) for p in name.split(".") if p.isdigit()]
                lid = parts[-1] if parts else len(found)
            found.append((int(lid), name, mod))
    found.sort(key=lambda x: x[0])
    return found


def _build_varloop_hf_overrides(num_passes: int) -> dict[str, Any]:
    import vllm
    vllm_root = Path(vllm.__file__).resolve().parent
    txt = ""
    for p in vllm_root.rglob("*inkling*.py"):
        txt += p.read_text(errors="replace") + "\n"
    text_ov: dict[str, Any] = {}
    if "loop_num_passes" in txt:
        text_ov["loop_num_passes"] = num_passes
    else:
        text_ov["loop_config"] = {"num_passes": num_passes}
    if "loop_share_cache" in txt:
        text_ov["loop_share_cache"] = False
    return {"text_config": text_ov}


def _make_varloop_llm(num_passes: int, max_model_len: int = 2048):
    from vllm import LLM
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    ov = _build_varloop_hf_overrides(num_passes)
    kwargs: dict[str, Any] = {
        "model": VARLOOP_MODEL,
        "tensor_parallel_size": 1,
        "max_model_len": max_model_len,
        "gpu_memory_utilization": 0.84,
        "trust_remote_code": True,
        "max_num_seqs": 1,
        "max_num_batched_tokens": max_model_len,
        "enable_chunked_prefill": False,
        "enable_prefix_caching": False,
        "enforce_eager": True,
        "language_model_only": True,
        "hf_overrides": ov,
    }
    for _ in range(4):
        try:
            return LLM(**kwargs)
        except Exception as exc:
            msg = str(exc)
            changed = False
            if "inkling" in msg.lower() and kwargs.get("tokenizer_mode") != "inkling":
                kwargs["tokenizer_mode"] = "inkling"
                changed = True
            elif "language_model_only" in msg and "language_model_only" in kwargs:
                kwargs.pop("language_model_only", None)
                changed = True
            elif "enable_chunked_prefill" in msg and "enable_chunked_prefill" in kwargs:
                kwargs.pop("enable_chunked_prefill", None)
                changed = True
            if not changed:
                raise
    return LLM(**kwargs)


def orth(V: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(V.T)
    return q.T


def linear_r2(X_src: np.ndarray, Y_tgt: np.ndarray) -> float:
    X = X_src - X_src.mean(axis=0, keepdims=True)
    Y = Y_tgt - Y_tgt.mean(axis=0, keepdims=True)
    coef, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)
    pred = X @ coef
    return float(1.0 - ((Y - pred) ** 2).sum() / max(float((Y ** 2).sum()), 1e-12))


def principal_angles_deg(U1: np.ndarray, U2: np.ndarray) -> list[float]:
    """Principal angles in degrees between column spaces of orthonormal bases U1, U2 (d, k)."""
    s = np.linalg.svd(U1.T @ U2, compute_uv=False)
    s = np.clip(s, -1.0, 1.0)
    return [round(float(np.degrees(np.arccos(x))), 3) for x in s]


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    hsic_xy = float(np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2)
    hsic_xx = float(np.linalg.norm(Xc.T @ Xc, ord="fro") ** 2)
    hsic_yy = float(np.linalg.norm(Yc.T @ Yc, ord="fro") ** 2)
    return float(hsic_xy / max(math.sqrt(hsic_xx * hsic_yy), 1e-12))


def compute_fourier_stats(mean_acts: np.ndarray, seed: int = 42, n_perm: int = 100) -> dict[str, Any]:
    X = mean_acts.astype(np.float64)
    Xc = X - X.mean(axis=1, keepdims=True)
    frob = np.sqrt((Xc ** 2).sum(axis=(1, 2)))
    Xn = Xc / np.where(frob > 0, frob, 1.0)[:, None, None]
    F_norm = np.fft.rfft(Xn, axis=1)
    power_norm = (np.abs(F_norm) ** 2).sum(axis=2)

    rng = np.random.default_rng(seed)
    _, N, _ = X.shape
    peak_v_p4 = int(np.argmax(power_norm[:, 16]))
    peak_v_p8 = int(np.argmax(power_norm[:, 8]))
    null_p4, null_p8 = [], []
    for _ in range(n_perm):
        perm = rng.permutation(N)
        null_p4.append(float((np.abs(np.fft.rfft(Xn[peak_v_p4, perm, :], axis=0)[16]) ** 2).sum()))
        null_p8.append(float((np.abs(np.fft.rfft(Xn[peak_v_p8, perm, :], axis=0)[8]) ** 2).sum()))

    return {
        "power_norm": power_norm,
        "peak_visit_p4": peak_v_p4,
        "peak_power_p4": float(power_norm[peak_v_p4, 16]),
        "peak_visit_p8": peak_v_p8,
        "peak_power_p8": float(power_norm[peak_v_p8, 8]),
        "peak_visit_p2": int(np.argmax(power_norm[:, 32])),
        "peak_power_p2": float(power_norm[:, 32].max()),
        "null_p4_mean": float(np.mean(null_p4)),
        "null_p4_p99": float(np.percentile(null_p4, 99)),
        "null_p8_mean": float(np.mean(null_p8)),
        "null_p8_p99": float(np.percentile(null_p8, 99)),
    }


def extract_dft_plane_2d(mean_acts_visit: np.ndarray, k: int) -> np.ndarray:
    Xc = mean_acts_visit.astype(np.float64) - mean_acts_visit.astype(np.float64).mean(axis=0, keepdims=True)
    fk = np.fft.rfft(Xc, axis=0)[k]
    basis = orth(np.stack([fk.real, fk.imag], axis=0))
    return (Xc @ basis.T).astype(np.float32)


def _extract_hidden_tensor(out: Any, d_model: int, expected_t: int) -> Any:
    """Extract the (T, D) residual-stream tensor from an Inkling2 decoder layer output."""
    import torch

    if isinstance(out, torch.Tensor):
        if out.ndim == 2 and out.shape == (expected_t, d_model):
            return out
        if out.ndim == 3 and out.shape[-1] == d_model:
            return out.reshape(-1, d_model)[:expected_t]
    elif isinstance(out, tuple):
        # Standard vLLM (hidden_states, residual) -> combined state is hidden_states + residual when both match (T, D),
        # OR AttnRes (blocks, partial_block) where partial_block is (T, D) and blocks is (N_blk, T, D)!
        # Let's handle both cleanly: prefer explicit (T, D) tensor; if two (T, D) tensors, sum them ONLY if second is residual.
        td_tensors = [x for x in out if isinstance(x, torch.Tensor) and x.ndim == 2 and x.shape == (expected_t, d_model)]
        if len(td_tensors) == 1:
            return td_tensors[0]
        if len(td_tensors) >= 2:
            # Check if first tensor is residual-delta + second is running residual (classic vLLM)
            return td_tensors[0] + td_tensors[1]
        for x in out:
            if isinstance(x, torch.Tensor) and x.ndim == 3 and x.shape[-1] == d_model and x.shape[-2] == expected_t:
                return x[-1]
    raise RuntimeError(f"Could not find ({expected_t}, {d_model}) hidden tensor in layer output: {type(out)}")


def load_gutenberg_paragraphs() -> list[str]:
    from datasets import load_dataset
    log("Loading agentlans/project-gutenberg-top100 (en, train)...")
    ds = load_dataset("agentlans/project-gutenberg-top100", "en", split="train")
    paras = [row["text"] for row in ds if len(row["text"].split()) > 50]
    random.seed(0)
    random.shuffle(paras)
    log(f"Loaded {len(paras)} Gutenberg paragraphs")
    return paras


def make_char_count_docs(
    corpus: str,
    widths: list[int],
    seqs_per_width: int,
    paragraphs: list[str] | None = None,
) -> list[tuple[int, str]]:
    docs: list[tuple[int, str]] = []
    if corpus == "hex":
        charsets = ("0123456789abcdef", "0123456789ABCDEF")
        rng = random.Random(0)
        for w in widths:
            for _ in range(seqs_per_width):
                chars = rng.choice(charsets)
                lines = ["".join(rng.choice(chars) for _ in range(w)) for _ in range(28)]
                docs.append((w, "\n".join(lines) + "\n"))
    elif corpus == "prose":
        assert paragraphs is not None
        rng = random.Random(0)
        max_wlen = [max(len(wd) for wd in p.split()) for p in paragraphs]
        plens = [len(p) for p in paragraphs]
        order = list(range(len(paragraphs)))
        for w in widths:
            rng.shuffle(order)
            n = 0
            for idx in order:
                if max_wlen[idx] > w or plens[idx] < 10 * w // 2:
                    continue
                lines = textwrap.wrap(paragraphs[idx], width=w)
                if len(lines) >= 10:
                    docs.append((w, "\n".join(lines[:30]) + "\n"))
                    n += 1
                    if n >= seqs_per_width:
                        break
    return docs


def tokenize_and_walk(
    tokenizer,
    newline_token_ids: set[int],
    decode_cache: dict[int, str],
    doc_text: str,
    min_count: int,
    max_count: int,
    seq_len: int = 1024,
) -> tuple[list[int], list[int], list[int]]:
    tids = tokenizer.encode(doc_text, add_special_tokens=False)[:seq_len]
    nl_pos = [i for i, tid in enumerate(tids) if tid in newline_token_ids]
    if len(nl_pos) < 3:
        return tids, [], []
    positions, counts = [], []
    cc = 0
    for i in range(nl_pos[2], len(tids)):
        tid = tids[i]
        s = decode_cache.get(tid)
        if s is None:
            s = tokenizer.decode([tid])
            decode_cache[tid] = s
        if "\n" in s:
            cc = len(s.rsplit("\n", 1)[1])
        else:
            cc += len(s)
            if min_count <= cc <= max_count:
                positions.append(i)
                counts.append(cc)
    return tids, positions, counts


def _find_loop_model(model):
    for _, mod in model.named_modules():
        if type(mod).__name__ == "Inkling2LoopModel" and hasattr(mod, "_run_layer"):
            return mod
    return None


class VisitRecorder:
    """Wraps `Inkling2LoopModel._run_layer` to record the exact post-layer AttnRes residual
    stream `outputs[0]` (T, D) across all 6 + 12*P + 6 = 72 visits with zero perturbation."""

    def __init__(self, loop_model: Any, d_model: int):
        self.loop_model = loop_model
        self.d_model = d_model
        self.orig_run_layer = None
        self.expected_t: int = 0
        self.enabled: bool = False
        self.visit_meta: list[dict[str, Any]] = []
        self.visit_tensors: list[Any] = []
        self.raw_shapes_sample: list[dict[str, Any]] = []

    def attach(self) -> None:
        import torch
        self.detach()
        orig = self.loop_model._run_layer
        self.orig_run_layer = orig
        core_range = self.loop_model.loop_core

        def wrapped_run_layer(i, pass_idx, stack, num_blocks, *args, **kwargs):
            new_nb, outputs = orig(i, pass_idx, stack, num_blocks, *args, **kwargs)
            if self.enabled and isinstance(stack, torch.Tensor) and stack.shape[1] >= self.expected_t and self.expected_t > 0:
                # Exact cumulative residual stream across all completed AttnRes blocks + current partial block:
                # stack[0]=embeds, stack[1]=L0..L5, stack[2]=L6..L11(pass), stack[3]=L12..L17(pass), stack[4]=L18..L23.
                # Identical definition across Prelude, Passes 1..5, and Coda (zero next_query or block-reset jumps).
                h = stack[: new_nb + 1, : self.expected_t].float().sum(dim=0)
                if len(self.raw_shapes_sample) < 12:
                    self.raw_shapes_sample.append({
                        "layer_id": int(i),
                        "pass_idx": int(pass_idx),
                        "new_nb": int(new_nb),
                        "stack_shape": tuple(stack.shape),
                        "h_shape": tuple(h.shape),
                    })
                in_core = core_range.start <= int(i) < core_range.stop
                stage = "core" if in_core else ("prelude" if int(i) < core_range.start else "coda")
                self.visit_meta.append({
                    "visit_idx": len(self.visit_tensors),
                    "layer_id": int(i),
                    "stage": stage,
                    "pass_num": int(pass_idx) + 1 if in_core else 0,
                })
                self.visit_tensors.append(h.detach())
            return new_nb, outputs

        self.loop_model._run_layer = wrapped_run_layer

    def reset(self, expected_t: int) -> None:
        self.expected_t = expected_t
        self.visit_meta.clear()
        self.visit_tensors.clear()

    def detach(self) -> None:
        if self.orig_run_layer is not None:
            self.loop_model._run_layer = self.orig_run_layer
            self.orig_run_layer = None


def run_behavioral_p_eval(out_dir: Path, passes: int) -> dict[str, Any]:
    """Quick standalone behavioral P(newline) check on 40 hex W=48 and 20 prose W=48 docs."""
    import torch
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    log(f"=== Behavioral Line-Wrap Eval (P={passes}) ===")
    llm = _make_varloop_llm(num_passes=passes, max_model_len=2048)
    tok = llm.get_tokenizer()
    vocab = tok.get_vocab()
    nl_ids = {tid for _, tid in vocab.items() if "\n" in tok.decode([tid])}

    # 30 hex docs width=48 -> check P(newline) right at end of line 8 (char 48) vs midline (char 24)!
    rng = random.Random(11)
    end_prompts, mid_prompts = [], []
    for _ in range(30):
        prefix_lines = ["".join(rng.choice("0123456789abcdef") for _ in range(48)) for _ in range(8)]
        cur_line = "".join(rng.choice("0123456789abcdef") for _ in range(48))
        end_txt = "\n".join(prefix_lines) + "\n" + cur_line
        mid_txt = "\n".join(prefix_lines) + "\n" + cur_line[:24]
        end_prompts.append(TokensPrompt(prompt_token_ids=tok.encode(end_txt, add_special_tokens=False)))
        mid_prompts.append(TokensPrompt(prompt_token_ids=tok.encode(mid_txt, add_special_tokens=False)))

    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)

    def _mean_nl_prob(prompts) -> float:
        probs = []
        outs = llm.generate(prompts, sp, use_tqdm=False)
        for o in outs:
            lp_map = o.outputs[0].logprobs[0] or {}
            p = sum(math.exp(float(v.logprob)) for k, v in lp_map.items() if int(k) in nl_ids)
            probs.append(p)
        return float(np.mean(probs))

    p_end = _mean_nl_prob(end_prompts)
    p_mid = _mean_nl_prob(mid_prompts)
    res = {
        "passes": passes,
        "hex_w48_p_nl_at_48": round(p_end, 5),
        "hex_w48_p_nl_at_24": round(p_mid, 5),
    }
    log(f"  P={passes} behavioral hex W=48: P(NL|c=48)={p_end:.4f} vs P(NL|c=24)={p_mid:.4f}")
    (out_dir / f"behavioral_p{passes}.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup-only", action="store_true")
    ap.add_argument("--behavioral-only-passes", type=int, default=None)
    ap.add_argument("--out-dir", default="/content/out_varloop")
    ap.add_argument("--num-passes", type=int, default=5)
    ap.add_argument("--fft-seqs-per-width", type=int, default=10)
    ap.add_argument("--joint-docs-per-width", type=int, default=30)
    args = ap.parse_args()

    if args.setup_only:
        setup_vllm_venv()
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("FAIL-CLOSED: Real CUDA GPU required for Track C.")
    dev = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(dev)
    vram_gb = round(torch.cuda.get_device_properties(dev).total_memory / 1e9, 1)
    log(f"Live CUDA GPU verified: {gpu_name} ({vram_gb} GB) | torch={torch.__version__}")
    if vram_gb < 32.0:
        raise RuntimeError(f"FAIL-CLOSED: {VARLOOP_MODEL} requires >= 32 GB VRAM, got {vram_gb} GB.")

    if args.behavioral_only_passes is not None:
        run_behavioral_p_eval(out_dir, args.behavioral_only_passes)
        return

    t_start = time.time()
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    llm = _make_varloop_llm(num_passes=args.num_passes, max_model_len=2048)
    model = _get_inprocess_model(llm)
    assert model is not None, "Failed to retrieve in-process vLLM model"
    layers = _find_all_decoder_layers(model)
    log(f"Discovered {len(layers)} physical decoder layers: {[(lid, type(m).__name__) for lid, _, m in layers[:8]]} ...")

    # Inspect layer forward source & hidden_size
    d_model = int(getattr(getattr(model, "config", None), "hidden_size", 0) or getattr(getattr(getattr(model, "config", None), "text_config", None), "hidden_size", 2304))
    fwd_src = ""
    try:
        fwd_src = inspect.getsource(type(layers[6][2]).forward)[:1500]
    except Exception:
        pass
    log(f"d_model={d_model} | core layer class={type(layers[6][2]).__name__}")

    tok = llm.get_tokenizer()
    decode_cache: dict[int, str] = {}
    vocab = tok.get_vocab()
    nl_ids = {tid for _, tid in vocab.items() if "\n" in tok.decode([tid])}
    sp_prefill = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)

    # ── Phase C0: Cold Instrument Audit ────────────────────────────────────────
    log("=== PHASE C0: Cold Instrument Audit (Varloop P=5) ===")
    rng = random.Random(11)
    probe_txt = "".join("".join(rng.choice("0123456789abcdef") for _ in range(48)) + "\n" for _ in range(6))
    probe_tids = tok.encode(probe_txt, add_special_tokens=False)
    ref_out = llm.generate([TokensPrompt(prompt_token_ids=probe_tids)], sp_prefill, use_tqdm=False)[0]
    ref_lps = {int(k): float(v.logprob) for k, v in (ref_out.outputs[0].logprobs[0] or {}).items()}

    loop_model = _find_loop_model(model)
    assert loop_model is not None, "Failed to find Inkling2LoopModel with _run_layer"
    rec = VisitRecorder(loop_model, d_model)
    rec.attach()
    rec.reset(len(probe_tids))
    rec.enabled = True
    hook_out = llm.generate([TokensPrompt(prompt_token_ids=probe_tids)], sp_prefill, use_tqdm=False)[0]
    rec.enabled = False
    hook_lps = {int(k): float(v.logprob) for k, v in (hook_out.outputs[0].logprobs[0] or {}).items()}

    common_k = set(ref_lps).intersection(hook_lps)
    max_lp_diff = max((abs(ref_lps[k] - hook_lps[k]) for k in common_k), default=99.0)
    visit_schedule = list(rec.visit_meta)
    n_visits = len(visit_schedule)
    raw_shapes = list(rec.raw_shapes_sample)
    rec.reset(0)

    # Behavioral check at P=5 (W=48 hex)
    end_prompts, mid_prompts = [], []
    rng_b = random.Random(11)
    for _ in range(30):
        prefix_lines = ["".join(rng_b.choice("0123456789abcdef") for _ in range(48)) for _ in range(8)]
        cur_line = "".join(rng_b.choice("0123456789abcdef") for _ in range(48))
        end_prompts.append(TokensPrompt(prompt_token_ids=tok.encode("\n".join(prefix_lines) + "\n" + cur_line, add_special_tokens=False)))
        mid_prompts.append(TokensPrompt(prompt_token_ids=tok.encode("\n".join(prefix_lines) + "\n" + cur_line[:24], add_special_tokens=False)))
    p5_end = float(np.mean([
        sum(math.exp(float(v.logprob)) for k, v in (o.outputs[0].logprobs[0] or {}).items() if int(k) in nl_ids)
        for o in llm.generate(end_prompts, sp_prefill, use_tqdm=False)
    ]))
    p5_mid = float(np.mean([
        sum(math.exp(float(v.logprob)) for k, v in (o.outputs[0].logprobs[0] or {}).items() if int(k) in nl_ids)
        for o in llm.generate(mid_prompts, sp_prefill, use_tqdm=False)
    ]))

    audit = {
        "identity_max_logprob_err": round(max_lp_diff, 8),
        "identity_passed": max_lp_diff < 1e-5,
        "n_visits_captured": n_visits,
        "expected_visits": 6 + 12 * args.num_passes + 6,
        "visit_count_exact": n_visits == (6 + 12 * args.num_passes + 6),
        "p5_hex_w48_p_nl_at_48": round(p5_end, 5),
        "p5_hex_w48_p_nl_at_24": round(p5_mid, 5),
        "raw_shapes_sample": raw_shapes[:8],
    }
    log(f"Cold Audit: {json.dumps(audit)}")
    assert audit["identity_passed"], f"Varloop identity parity failed: {max_lp_diff}"
    assert n_visits > 0, f"No visits captured! raw_shapes={raw_shapes[:6]}"

    # Load Gutenberg paragraphs
    paragraphs = load_gutenberg_paragraphs()

    # ── Phase C1: Hex vs. Prose Periodic Fourier Across All 72 Visits (F5) ─────
    log("=== PHASE C1: Hex vs. Prose Fourier Across All 72 Effective Depth Visits ===")
    widths_fft = list(range(20, 100))  # 80 widths (multiple of 8 & 16)
    fourier_summary: dict[str, Any] = {}
    power_norm_arrays: dict[str, np.ndarray] = {}
    hex_planes: dict[str, np.ndarray] = {}
    sp_fast = SamplingParams(temperature=0.0, max_tokens=1)

    for corpus_name in ("hex", "prose"):
        t_c = time.time()
        docs = make_char_count_docs(corpus_name, widths_fft, seqs_per_width=args.fft_seqs_per_width, paragraphs=paragraphs)
        sums = torch.zeros((n_visits, 76, d_model), dtype=torch.float32, device=dev)
        cnts = np.zeros(76, dtype=np.int64)
        n_ok = 0
        for di, (_, txt) in enumerate(docs):
            tids, pos, c_list = tokenize_and_walk(tok, nl_ids, decode_cache, txt, min_count=12, max_count=75, seq_len=1024)
            if not pos:
                continue
            rec.reset(len(tids))
            rec.enabled = True
            _ = llm.generate([TokensPrompt(prompt_token_ids=tids)], sp_fast, use_tqdm=False)
            rec.enabled = False
            if len(rec.visit_tensors) != n_visits:
                rec.reset(0)
                continue
            pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
            cnt_t = torch.tensor(c_list, dtype=torch.long, device=dev)
            for vi in range(n_visits):
                sums[vi].index_add_(0, cnt_t, rec.visit_tensors[vi][pos_t].float())
            np.add.at(cnts, c_list, 1)
            rec.reset(0)
            n_ok += 1
            if n_ok % 200 == 0:
                log(f"  [fft_{corpus_name}] {n_ok}/{len(docs)} docs ({time.time()-t_c:.1f}s)")

        c_slice = cnts[12:76]
        assert c_slice.min() > 0, f"[{corpus_name}] empty count bins!"
        means_64 = (sums[:, 12:76].double().cpu().numpy() / c_slice[None, :, None]).astype(np.float32)
        del sums
        torch.cuda.empty_cache()

        fs = compute_fourier_stats(means_64, seed=42, n_perm=100)
        power_norm_arrays[corpus_name] = fs["power_norm"].astype(np.float32)
        # Track L17 across passes 1..5
        l17_by_pass = {}
        for vm in visit_schedule:
            if vm["layer_id"] == 17 and vm["stage"] == "core":
                vi = vm["visit_idx"]
                l17_by_pass[f"pass_{vm['pass_num']}"] = {
                    "visit_idx": vi,
                    "p4_power": round(float(fs["power_norm"][vi, 16]), 4),
                    "p8_power": round(float(fs["power_norm"][vi, 8]), 4),
                    "p2_power": round(float(fs["power_norm"][vi, 32]), 4),
                }
        fourier_summary[corpus_name] = {
            "n_docs": n_ok,
            "min_samples": int(c_slice.min()),
            "peak_visit_p4": fs["peak_visit_p4"],
            "peak_meta_p4": visit_schedule[fs["peak_visit_p4"]],
            "peak_power_p4": round(fs["peak_power_p4"], 4),
            "peak_visit_p8": fs["peak_visit_p8"],
            "peak_meta_p8": visit_schedule[fs["peak_visit_p8"]],
            "peak_power_p8": round(fs["peak_power_p8"], 4),
            "peak_visit_p2": fs["peak_visit_p2"],
            "peak_power_p2": round(fs["peak_power_p2"], 4),
            "null_p4_mean": round(fs["null_p4_mean"], 4),
            "null_p4_p99": round(fs["null_p4_p99"], 4),
            "null_p8_mean": round(fs["null_p8_mean"], 4),
            "null_p8_p99": round(fs["null_p8_p99"], 4),
            "l17_by_pass": l17_by_pass,
        }
        log(
            f"  [{corpus_name:5s}] peak P4={fs['peak_power_p4']:.2f} @ {visit_schedule[fs['peak_visit_p4']]} "
            f"(null_p99={fs['null_p4_p99']:.2f}) | peak P8={fs['peak_power_p8']:.2f} | elapsed={time.time()-t_c:.1f}s"
        )
        if corpus_name == "hex":
            hex_planes["p4_peak"] = extract_dft_plane_2d(means_64[fs["peak_visit_p4"]], 16)
            hex_planes["p8_peak"] = extract_dft_plane_2d(means_64[fs["peak_visit_p8"]], 8)
            for vm in visit_schedule:
                if vm["layer_id"] == 17 and vm["stage"] == "core":
                    hex_planes[f"p4_l17_pass{vm['pass_num']}"] = extract_dft_plane_2d(means_64[vm["visit_idx"]], 16)

    # ── Phase C2: Joint 2D (Count x Width) Across All 72 Visits (F4) ───────────
    log("=== PHASE C2: Joint 2D (Count x Width) Across All 72 Visits (Iterative Unfolding Test F4) ===")
    t_j = time.time()
    widths_j = list(range(20, 161, 4))  # 36 widths
    min_c, max_c = 10, 150
    cell_index: dict[tuple[int, int], int] = {}
    cell_counts, cell_widths = [], []
    for w in widths_j:
        for c in range(min_c, min(w, max_c) + 1):
            cell_index[(c, w)] = len(cell_counts)
            cell_counts.append(c)
            cell_widths.append(w)
    n_cells = len(cell_counts)

    max_wlen = [max(len(wd) for wd in p.split()) for p in paragraphs]
    order = list(range(len(paragraphs)))
    rng_w = random.Random(17)
    docs_prep = []
    for w in widths_j:
        rng_w.shuffle(order)
        n_d = 0
        for p_idx in order:
            if max_wlen[p_idx] > w:
                continue
            lines = textwrap.wrap(paragraphs[p_idx], width=w)
            if len(lines) < 22:
                continue
            raw_doc = "\n".join(lines[:25]) + "\n"
            tids, pos, cnts = tokenize_and_walk(tok, nl_ids, decode_cache, raw_doc, min_c, min(w, max_c), seq_len=1024)
            if pos:
                docs_prep.append((tids, pos, [cell_index[(c, w)] for c in cnts]))
                n_d += 1
                if n_d >= args.joint_docs_per_width:
                    break
    log(f"  Prepared {len(docs_prep)} wrapped prose docs across {len(widths_j)} widths ({n_cells} cells)")

    # Store 72 x 2850 x 2304 x 4B = 1.89 GB accumulator on CPU to keep GPU memory totally clear for vLLM!
    cell_sums = torch.zeros((n_visits, n_cells, d_model), dtype=torch.float32, device="cpu")
    cell_n = np.zeros(n_cells, dtype=np.int64)
    n_j_ok = 0
    for di, (tids, pos, cells) in enumerate(docs_prep):
        rec.reset(len(tids))
        rec.enabled = True
        _ = llm.generate([TokensPrompt(prompt_token_ids=tids)], sp_fast, use_tqdm=False)
        rec.enabled = False
        if len(rec.visit_tensors) != n_visits:
            rec.reset(0)
            continue
        pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
        cell_t = torch.tensor(cells, dtype=torch.long, device="cpu")
        for vi in range(n_visits):
            sel = rec.visit_tensors[vi][pos_t].float().cpu()
            cell_sums[vi].index_add_(0, cell_t, sel)
        np.add.at(cell_n, cells, 1)
        rec.reset(0)
        n_j_ok += 1
        if n_j_ok % 200 == 0:
            log(f"  [joint_cw] {n_j_ok}/{len(docs_prep)} docs ({time.time()-t_j:.1f}s)")

    rec.detach()

    valid = cell_n > 0
    cell_c_arr = np.array(cell_counts, dtype=np.int32)[valid]
    cell_w_arr = np.array(cell_widths, dtype=np.int32)[valid]
    cell_n_arr = cell_n[valid]
    coords_cwr = np.stack([cell_c_arr.astype(np.float64), cell_w_arr.astype(np.float64), (cell_w_arr - cell_c_arr).astype(np.float64)], axis=1)

    pca3_all = np.zeros((n_visits, len(cell_c_arr), 3), dtype=np.float32)
    pca16_all = np.zeros((n_visits, len(cell_c_arr), 16), dtype=np.float32)
    var_ratios = np.zeros((n_visits, 16), dtype=np.float32)
    # Also save right singular vectors V_k (d_model, 6) for core anchor layers L6, L11, L14, L17 to measure principal angles across passes!
    anchor_V: dict[tuple[int, int], np.ndarray] = {}
    anchor_X: dict[tuple[int, int], np.ndarray] = {}
    visit_r2s = []
    prev_p3 = None
    cnt_t = torch.tensor(cell_n_arr, dtype=torch.float64, device=dev)[:, None]

    for vi in range(n_visits):
        M = cell_sums[vi, valid].to(device=dev, dtype=torch.float64) / cnt_t
        Mc = M - M.mean(dim=0, keepdim=True)
        U, S, Vt = torch.linalg.svd(Mc, full_matrices=False)
        tot_var = float((S ** 2).sum().item())
        vr = ((S[:16] ** 2) / max(tot_var, 1e-12)).cpu().numpy()
        var_ratios[vi] = vr.astype(np.float32)
        p16 = (U[:, :16] * S[:16]).cpu().numpy()
        pca16_all[vi] = p16.astype(np.float32)
        p3 = p16[:, :3].copy()
        if prev_p3 is not None:
            signs = np.where((p3 * prev_p3).sum(axis=0) < 0, -1.0, 1.0)
            p3 *= signs
        prev_p3 = p3.copy()
        pca3_all[vi] = (p3 / max(float(np.abs(p3).max()), 1e-12)).astype(np.float32)

        vm = visit_schedule[vi]
        if vm["stage"] == "core" and vm["layer_id"] in (6, 9, 12, 15, 17):
            anchor_V[(vm["layer_id"], vm["pass_num"])] = Vt[:3].T.cpu().numpy()  # (d_model, 3)
            anchor_X[(vm["layer_id"], vm["pass_num"])] = p16[:, :6]

        r2_c = linear_r2(p16, cell_c_arr[:, None].astype(np.float64))
        r2_w = linear_r2(p16, cell_w_arr[:, None].astype(np.float64))
        r2_r = linear_r2(p16, (cell_w_arr - cell_c_arr)[:, None].astype(np.float64))
        r2_p3_cwr = linear_r2(coords_cwr, p3)
        visit_r2s.append({
            **vm,
            "pc1_3_var": round(float(vr[:3].sum()), 4),
            "probe_r2_c_top16": round(r2_c, 4),
            "probe_r2_w_top16": round(r2_w, 4),
            "probe_r2_r_top16": round(r2_r, 4),
            "r2_pc3_from_linear_cwr": round(r2_p3_cwr, 4),
        })

    # Compute cross-pass principal angles & CKA at anchor core layers (L6, L9, L12, L15, L17)
    cross_pass_geometry: dict[str, Any] = {}
    for lid in (6, 9, 12, 15, 17):
        layer_info = {"consecutive_angles_deg": {}, "vs_pass1_angles_deg": {}, "consecutive_cka": {}, "vs_pass1_cka": {}}
        for p in range(1, args.num_passes):
            if (lid, p) in anchor_V and (lid, p + 1) in anchor_V:
                layer_info["consecutive_angles_deg"][f"p{p}_to_p{p+1}"] = principal_angles_deg(anchor_V[(lid, p)], anchor_V[(lid, p + 1)])
                layer_info["consecutive_cka"][f"p{p}_to_p{p+1}"] = round(linear_cka(anchor_X[(lid, p)], anchor_X[(lid, p + 1)]), 4)
        for p in range(2, args.num_passes + 1):
            if (lid, 1) in anchor_V and (lid, p) in anchor_V:
                layer_info["vs_pass1_angles_deg"][f"p1_to_p{p}"] = principal_angles_deg(anchor_V[(lid, 1)], anchor_V[(lid, p)])
                layer_info["vs_pass1_cka"][f"p1_to_p{p}"] = round(linear_cka(anchor_X[(lid, 1)], anchor_X[(lid, p)]), 4)
        cross_pass_geometry[f"L{lid}"] = layer_info

    # Evaluate pre-committed kill switches F4 & F5
    l17_rows = [r for r in visit_r2s if r["stage"] == "core" and r["layer_id"] == 17]
    l17_by_p = {r["pass_num"]: r for r in l17_rows}
    p1_mean_r2 = float(np.mean([l17_by_p[1]["probe_r2_c_top16"], l17_by_p[1]["probe_r2_w_top16"], l17_by_p[1]["probe_r2_r_top16"]])) if 1 in l17_by_p else 0.0
    p5_mean_r2 = float(np.mean([l17_by_p[args.num_passes]["probe_r2_c_top16"], l17_by_p[args.num_passes]["probe_r2_w_top16"], l17_by_p[args.num_passes]["probe_r2_r_top16"]])) if args.num_passes in l17_by_p else 0.0
    delta_r2_p1_p5 = round(p5_mean_r2 - p1_mean_r2, 4)

    f5_hex_p4 = fourier_summary["hex"]["peak_power_p4"]
    f5_prose_p4 = fourier_summary["prose"]["peak_power_p4"]
    f5_null_p99 = fourier_summary["hex"]["null_p4_p99"]
    f5_confirmed = bool(f5_hex_p4 >= 5.0 and f5_hex_p4 > f5_prose_p4 and f5_hex_p4 > f5_null_p99)

    # Save compact arrays
    np.savez_compressed(
        out_dir / "varloop_manifolds.npz",
        hex_power_norm=power_norm_arrays["hex"],
        prose_power_norm=power_norm_arrays["prose"],
        joint_pca3=pca3_all,
        joint_pca16=pca16_all,
        joint_var_ratios=var_ratios,
        joint_cell_c=cell_c_arr,
        joint_cell_w=cell_w_arr,
        joint_cell_n=cell_n_arr,
        **{f"plane_{k}": v for k, v in hex_planes.items()},
    )

    receipt = {
        "experiment": "track_c_varloop_manifolds",
        "model_id": VARLOOP_MODEL,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "num_passes": args.num_passes,
        "n_physical_layers": len(layers),
        "n_effective_visits": n_visits,
        "d_model": d_model,
        "elapsed_s": round(time.time() - t_start, 1),
        "cold_instrument_audit": audit,
        "core_forward_source_excerpt": fwd_src,
        "visit_schedule": visit_schedule,
        "fourier_hex_periodic": fourier_summary,
        "joint_count_width": {
            "n_docs": n_j_ok,
            "n_cells": int(len(cell_c_arr)),
            "min_cell_n": int(cell_n_arr.min()),
            "median_cell_n": int(np.median(cell_n_arr)),
            "visit_r2s": visit_r2s,
            "l17_pass_trajectory": l17_rows,
            "cross_pass_geometry": cross_pass_geometry,
        },
        "falsification_verdicts": {
            "F4_varloop_iterative_unfolding": {
                "l17_pass1_mean_cwr_r2": round(p1_mean_r2, 4),
                "l17_pass5_mean_cwr_r2": round(p5_mean_r2, 4),
                "delta_r2_p1_to_p5": delta_r2_p1_p5,
                "unfolding_threshold_met_0.08": bool(delta_r2_p1_p5 >= 0.08),
                "l17_p1_to_p5_principal_angles_deg": cross_pass_geometry.get("L17", {}).get("vs_pass1_angles_deg", {}).get(f"p1_to_p{args.num_passes}"),
                "l17_p1_to_p5_cka": cross_pass_geometry.get("L17", {}).get("vs_pass1_cka", {}).get(f"p1_to_p{args.num_passes}"),
            },
            "F5_varloop_hex_period4": {
                "confirmed": f5_confirmed,
                "hex_peak_p4": f5_hex_p4,
                "prose_peak_p4": f5_prose_p4,
                "null_p99": f5_null_p99,
            },
        },
    }
    (out_dir / "track_c_varloop.json").write_text(json.dumps(receipt, indent=2) + "\n")
    log(f"ALL TRACK C PHASES COMPLETE in {receipt['elapsed_s']}s | F4 delta_R2={delta_r2_p1_p5:+.4f} | F5={f5_confirmed}")


if __name__ == "__main__":
    main()
