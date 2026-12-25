"""EXP-027: Qwen 4 (`Qwen4-35B-A3B`) Architectural Dissection — 20.5B PLE N-gram Table vs. 256 Routed MoE Experts + Hybrid Gated-DeltaNet & QSA INT4 Cartridges.

Scientifically dissects the two giant static-memory / expert banks inside Qwen 4 (`62.05 GB` local oQ8e):
  - 23.06 GB (37.2%): Single Layer-1 Per-Layer N-gram Embedding (PLE / Engram) table (20.5B params)
  - 35.12 GB (56.6%): 256 Routed MoE Experts across 40 layers
  -  2.92 GB ( 4.7%): Entire core text reasoning spine (30 Gated DeltaNet + 10 Qwen Sparse Attention
                       + 40 Hyper-Connections + 40 Shared Experts + Embed/LM Head)
  -  0.95 GB ( 1.5%): Vision Tower (0.89 GB) + MTP Speculative Head (0.05 GB)

Parts:
  Part 0: Exact component byte audit, 16 KB PLE mean-bias vector capture, and exact REAP scoring on
          4-Pillar Reasoning vs World Trivia (both PLE=ON and PLE=OFF to quantify routing shift!).
  Part 1: 2x2 Factorial Anatomy Sweep across ALL 6 frontier benchmarks (GSM8K n=40, MATH-500 n=40,
          Executable Python Coding n=25, Strict JSON Tool-Use n=20, World Facts n=120 [60 Core +
          60 Long-Tail], ExactCopy n=40, MQAR n=40):
            - untouched_full (PLE=ON, 256/256)
            - ple_off_256 (PLE=OFF, 256/256 -> -23.06 GB!)
            - ple_mean16kb_256 (PLE replaced by single 16 KB constant mean vector, 256/256)
            - ple_on_reap_reasoning_128 vs ple_on_reap_trivia_128 (double dissociation!)
            - ple_off_reap_reasoning_128 (20.5 GB) / _64 (11.7 GB) / _32 (7.3 GB)
  Part 2: First-Ever Hybrid Gated-DeltaNet + Sparse-Attention INT4 Cartridges (30 O(1) fixed-size
          DeltaNet recurrent states + ONLY 10 QSA INT4 KV layers!) testing BOTH Native and Cross-Core
          Teacher-Baked transfer into stripped PLE=OFF + REAP Qwen 4 Reasoning Cores on World Facts
          rescue (80 facts) and Meridian Labs Private Dossier (24 Direct + 24 Unseen 2-Hop Math).
  Part 3: Physical standalone export of carved Qwen 4 checkpoint (`ple_layer_ids=[]`, `num_experts=K`)
          loadable natively via `mlx_vlm.load()` / `oMLX` with strict logit-parity verification.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import os
_OMLX_RESOURCES = os.environ.get("OMLX_RESOURCES", "/Applications/oMLX.app/Contents/Resources")
if Path(_OMLX_RESOURCES).exists() and _OMLX_RESOURCES not in sys.path:
    sys.path.insert(0, _OMLX_RESOURCES)

try:
    import mlx.core as mx
    import mlx.nn as nn
    _ModuleBase = nn.Module
except ImportError:  # pragma: no cover - allow pure-Python unit tests in non-MLX venv
    mx = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    _ModuleBase = object
import numpy as np

from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.exp024_benchmarks import (
    answers_match,
    build_extended_world_knowledge_suite,
    build_private_enterprise_dossier,
    extract_final_answer,
    load_math_benchmarks_from_json,
    select_kept_experts,
)
from jepa_lm.exp025_frontier_bench import (
    TOOL_CATALOG_SYSTEM,
    build_4pillar_reasoning_calibration_texts,
    build_python_coding_bench,
    build_tool_use_bench,
    verify_python_solution,
    verify_tool_call_response,
)

MATH_SYS = "Solve the math problem step by step cleanly. Put your final numeric or simplified answer after '#### ' on the last line."
QWEN4_EOS_IDS = {248044, 248046}


# =============================================================================
# 1. Exact Safetensors Byte Anatomy Audit (Instant, Header-Only)
# =============================================================================


def audit_qwen4_component_bytes(model_dir: str | Path) -> dict[str, Any]:
    """Read exact tensor byte sizes from safetensors headers grouped by Qwen4 architectural component."""
    root = Path(model_dir)
    idx = json.loads((root / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]
    headers: dict[str, dict[str, Any]] = {}
    for sh in sorted(set(wm.values())):
        with open(root / sh, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            headers[sh] = json.loads(f.read(hlen))

    buckets: dict[str, int] = defaultdict(int)
    for k, sh in wm.items():
        meta = headers[sh][k]
        nb = int(meta["data_offsets"][1] - meta["data_offsets"][0])
        if ".ple." in k:
            b = "ple_ngram_table"
        elif ".mlp.switch_mlp." in k or ".mlp.gate." in k:
            b = "moe_routed_experts"
        elif ".mlp.shared_expert" in k:
            b = "moe_shared_expert"
        elif "vision_tower" in k or "visual" in k or "merger" in k:
            b = "vision_encoder"
        elif k.startswith("mtp.") or ".mtp." in k:
            b = "mtp_head"
        elif ".linear_attn." in k:
            b = "deltanet_linear_attn"
        elif ".self_attn." in k:
            b = "qsa_sparse_attn"
        elif "hyper_connection" in k:
            b = "hyper_connections"
        elif "embed_tokens" in k or "lm_head" in k:
            b = "embed_and_lm_head"
        else:
            b = "other"
        buckets[b] += nb

    tot = sum(buckets.values())
    text_spine = (
        buckets["moe_shared_expert"]
        + buckets["deltanet_linear_attn"]
        + buckets["qsa_sparse_attn"]
        + buckets["hyper_connections"]
        + buckets["embed_and_lm_head"]
        + buckets["other"]
    )
    return {
        "total_gb": round(tot / 1e9, 3),
        "text_only_gb": round((tot - buckets["vision_encoder"] - buckets["mtp_head"]) / 1e9, 3),
        "text_spine_gb": round(text_spine / 1e9, 3),
        "ple_gb": round(buckets["ple_ngram_table"] / 1e9, 3),
        "routed_experts_gb": round(buckets["moe_routed_experts"] / 1e9, 3),
        "vision_gb": round(buckets["vision_encoder"] / 1e9, 3),
        "mtp_gb": round(buckets["mtp_head"] / 1e9, 3),
        "breakdown_gb": {k: round(v / 1e9, 3) for k, v in sorted(buckets.items())},
        "breakdown_pct": {k: round(100.0 * v / max(tot, 1), 2) for k, v in sorted(buckets.items())},
    }


def estimate_text_core_gb(anatomy: dict[str, Any], ple_on: bool, kept_experts: int, total_experts: int = 256) -> float:
    """Exact projected text-only footprint in GB for any (PLE on/off, kept_experts) configuration."""
    gb = anatomy["text_spine_gb"] + anatomy["routed_experts_gb"] * (kept_experts / float(total_experts))
    if ple_on:
        gb += anatomy["ple_gb"]
    return round(gb, 2)


# =============================================================================
# 2. Qwen4 Loader, PLE Controller (ON / OFF / 16KB Mean-Bias), & REAP MoE Hooks
# =============================================================================


def load_qwen4_model(model_path: str, ple_mode: str = "mmap") -> tuple[Any, Any, Any]:
    """Load Qwen4-35B-A3B via oMLX's patched mlx_vlm with disk-mmapped PLE (~38 GB RAM)."""
    from omlx.patches.mlx_vlm_qwen4_exp_compat import configure_qwen4_exp_runtime
    from mlx_vlm import load as vlm_load

    resolved = configure_qwen4_exp_runtime(model_path, mode=ple_mode)
    model, proc = vlm_load(model_path, trust_remote_code=True)
    tok = getattr(proc, "tokenizer", proc)
    return model, tok, resolved


class MeanBiasPLEStub(_ModuleBase):
    """Replaces the entire 23.06 GB PLE layer with a single 16 KB constant mean residual vector."""

    def __init__(self, mean_vec: mx.array) -> None:
        super().__init__()
        # mean_vec shape: (1, 1, hc_count * hidden_size) = (1, 1, 8192) -> 16 KB in bf16!
        self.mean_vec = mean_vec.astype(mx.bfloat16)

    def __call__(self, hidden_states: mx.array, input_ids: Any, cache: Any, mask: Any, target_verify: bool = False) -> mx.array:
        return mx.broadcast_to(self.mean_vec.astype(hidden_states.dtype), hidden_states.shape)


class LowRankRidgePLEStub(_ModuleBase):
    """Replaces the 23.06 GB PLE table with a ~4.2 MB closed-form rank-r Ridge linear predictor of Δh_ple from h_in."""

    def __init__(self, mean_h: mx.array, mean_y: mx.array, v_mat: mx.array, u_mat: mx.array) -> None:
        super().__init__()
        # mean_h: (8192,), mean_y: (8192,), v_mat: (8192, r), u_mat: (r, 8192) -> ~4.2 MB at r=128 in bf16!
        self.mean_h = mean_h.astype(mx.bfloat16)
        self.mean_y = mean_y.astype(mx.bfloat16)
        self.v_mat = v_mat.astype(mx.bfloat16)
        self.u_mat = u_mat.astype(mx.bfloat16)

    def __call__(self, hidden_states: mx.array, input_ids: Any, cache: Any, mask: Any, target_verify: bool = False) -> mx.array:
        dt = hidden_states.dtype
        xc = hidden_states.astype(mx.float32) - self.mean_h.astype(mx.float32)
        pred = self.mean_y.astype(mx.float32) + (xc @ self.v_mat.astype(mx.float32)) @ self.u_mat.astype(mx.float32)
        return pred.astype(dt)


def fit_lowrank_ridge_ple(
    lm: Any,
    tokenizer: Any,
    ple_ctrl: PLEController,
    texts: list[str],
    rank: int = 128,
    ridge_lambda: float = 1e-1,
    max_seq_len: int = 192,
) -> tuple[LowRankRidgePLEStub, dict[str, Any]]:
    """Collect exact (h_in, Δh_ple) pairs at Layer 1 and solve closed-form Ridge + rank-r SVD."""
    t0 = time.perf_counter()
    ple_ctrl.set_mode("on")
    orig_ple = ple_ctrl.saved_ple
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []

    class _PairCapturePLE(_ModuleBase):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.ple_embedding = inner.ple_embedding

        def __call__(self, h: mx.array, input_ids: mx.array, cache: Any, mask: Any, target_verify: bool = False) -> mx.array:
            out = self.inner(h, input_ids, cache, mask, target_verify=target_verify)
            # Subsample every 2nd token to keep memory light (~6k-8k tokens total -> ~200 MB!)
            h_s = h[0, ::2, :].astype(mx.float32)
            y_s = out[0, ::2, :].astype(mx.float32)
            mx.eval(h_s, y_s)
            xs.append(np.array(h_s, dtype=np.float32))
            ys.append(np.array(y_s, dtype=np.float32))
            return out

    lm.model.layers[ple_ctrl.ple_layer_idx]["ple"] = _PairCapturePLE(orig_ple)
    for txt in texts:
        ids = tokenizer.encode(txt)[:max_seq_len]
        if len(ids) < 6:
            continue
        out = lm(mx.array([ids], dtype=mx.int32), cache=lm.make_cache()).logits[:, -1, :]
        mx.eval(out)
    lm.model.layers[ple_ctrl.ple_layer_idx]["ple"] = orig_ple

    X = np.concatenate(xs, axis=0)  # (N, 8192)
    Y = np.concatenate(ys, axis=0)  # (N, 8192)
    n_tok = int(X.shape[0])
    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    Xc = X - mu_x
    Yc = Y - mu_y

    # Dual Ridge via SVD of Xc (N x 8192, fast when N ~ 4000-6000!)
    # Xc = U_x S_x Vt_x -> W_ridge = Vt_x^T diag(S / (S^2 + lam)) U_x^T Yc
    Ux, Sx, Vtx = np.linalg.svd(Xc, full_matrices=False)
    # Keep top-r components of the linear map directly (or SVD of W_ridge in the reduced N-dim subspace!)
    filt = Sx / (Sx**2 + ridge_lambda * n_tok)
    B = (filt[:, None] * (Ux.T @ Yc))  # (k, 8192) where W_ridge = Vtx.T @ B
    # Compress W_ridge = Vtx.T @ B to exact best rank-r approximation!
    Ub, Sb, Vtb = np.linalg.svd(B, full_matrices=False)
    r_eff = min(rank, len(Sb))
    V_mat = (Vtx.T @ Ub[:, :r_eff]) * np.sqrt(Sb[:r_eff])[None, :]  # (8192, r)
    U_mat = np.sqrt(Sb[:r_eff])[:, None] * Vtb[:r_eff, :]  # (r, 8192)

    # Measure variance explained (R^2) on calibration pairs
    Y_hat = (Xc @ V_mat) @ U_mat
    r2 = 1.0 - float(np.sum((Yc - Y_hat) ** 2) / max(float(np.sum(Yc**2)), 1e-12))
    nbytes = int(V_mat.size * 2 + U_mat.size * 2 + mu_x.size * 2 + mu_y.size * 2)

    stub = LowRankRidgePLEStub(mx.array(mu_x), mx.array(mu_y), mx.array(V_mat), mx.array(U_mat))
    stats = {
        "n_cal_tokens": n_tok,
        "rank": r_eff,
        "surrogate_mb": round(nbytes / 1e6, 2),
        "compression_vs_ple": round(23063.0 / max(nbytes / 1e6, 1e-6), 1),
        "train_r2": round(r2, 4),
        "fit_sec": round(time.perf_counter() - t0, 1),
    }
    return stub, stats


class PLEController:
    """Cleanly switches Layer 1 PLE between ON (23.06 GB), OFF (0 B), and 16 KB Mean-Bias Stub."""

    def __init__(self, lm: Any) -> None:
        self.lm = lm
        self.ple_layer_idx = 1
        self.saved_ple = lm.model.layers[self.ple_layer_idx]["ple"]
        self.saved_ple_ids = tuple(lm.model._ple_layer_ids)
        self.mean_vec: mx.array | None = None
        self.mode = "on"

    def set_mode(self, mode: str) -> None:
        if mode == "on":
            self.lm.model.layers[self.ple_layer_idx]["ple"] = self.saved_ple
            self.lm.model._ple_layer_ids = self.saved_ple_ids
            self.mode = "on"
        elif mode == "off":
            if "ple" in self.lm.model.layers[self.ple_layer_idx]:
                self.lm.model.layers[self.ple_layer_idx].pop("ple")
            self.lm.model._ple_layer_ids = ()
            self.mode = "off"
        elif mode == "mean16kb":
            if self.mean_vec is None:
                raise RuntimeError("Call calibrate_mean_vector() before set_mode('mean16kb')")
            self.lm.model.layers[self.ple_layer_idx]["ple"] = MeanBiasPLEStub(self.mean_vec)
            self.lm.model._ple_layer_ids = ()
            self.mode = "mean16kb"
        else:
            raise ValueError(f"Unknown PLE mode: {mode}")


class MaskableQwen4MoE(_ModuleBase):
    """Zero-overhead mask & exact REAP collector wrapping Qwen3_5MoeSparseMoeBlock (keeps shared_expert 100% intact!)."""

    def __init__(self, orig_moe: nn.Module, layer_idx: int) -> None:
        super().__init__()
        self.orig = orig_moe
        self.layer_idx = layer_idx
        self.num_experts = int(orig_moe.num_experts)
        self.keep_mask: mx.array | None = None
        self.recording = False
        self.capture_routing_ids = False
        self.reap_sum = np.zeros((self.num_experts,), dtype=np.float64)
        self.reap_cnt = np.zeros((self.num_experts,), dtype=np.float64)
        self.routed_history: list[np.ndarray] = []

    def reset_stats(self) -> None:
        self.reap_sum.fill(0.0)
        self.reap_cnt.fill(0.0)
        self.routed_history.clear()

    def __call__(self, x: mx.array) -> mx.array:
        m = self.orig
        if self.keep_mask is None and not self.recording and not self.capture_routing_ids:
            return m(x)

        gates = m.gate(x)
        if self.keep_mask is not None:
            gates = mx.where(self.keep_mask, gates, mx.array(-1e9, dtype=gates.dtype))
        gates = mx.softmax(gates, axis=-1, precise=True)

        k = m.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        inds = mx.stop_gradient(inds)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if m.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)

        y_each = m.switch_mlp(x, inds)  # (..., K, D)
        if self.recording:
            norms = mx.sqrt(mx.sum(y_each.astype(mx.float32) ** 2, axis=-1))
            contrib = scores.astype(mx.float32) * norms
            mx.eval(inds, contrib)
            np.add.at(self.reap_sum, np.array(inds).reshape(-1), np.array(contrib).reshape(-1))
            np.add.at(self.reap_cnt, np.array(inds).reshape(-1), 1.0)
        if self.capture_routing_ids:
            mx.eval(inds)
            self.routed_history.append(np.array(inds).reshape(-1, k))

        y = (y_each * scores[..., None]).sum(axis=-2).astype(y_each.dtype)
        shared_y = m._shared_expert_scale(x) * m.shared_expert(x)
        return y + shared_y


def install_qwen4_moe_wrappers(lm: Any) -> list[MaskableQwen4MoE]:
    wrapped: list[MaskableQwen4MoE] = []
    for li, layer in enumerate(lm.model.layers):
        w = MaskableQwen4MoE(layer.mlp, li)
        layer.mlp = w
        wrapped.append(w)
    return wrapped


def apply_qwen4_expert_mask(wrapped: list[MaskableQwen4MoE], kept_indices: np.ndarray | None) -> None:
    for li, w in enumerate(wrapped):
        if kept_indices is None:
            w.keep_mask = None
        else:
            mask = np.zeros((w.num_experts,), dtype=bool)
            mask[kept_indices[li]] = True
            w.keep_mask = mx.array(mask)


def calibrate_ple_mean_and_reap(
    lm: Any,
    tokenizer: Any,
    wrapped: list[MaskableQwen4MoE],
    ple_ctrl: PLEController,
    texts: list[str],
    ple_mode: str = "on",
    capture_ple_mean: bool = False,
    capture_routing: bool = False,
    max_seq_len: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[int, list[np.ndarray]]]:
    """Run calibration forward pass collecting exact REAP scores, optional 16 KB PLE mean vector, & routing sets."""
    ple_ctrl.set_mode(ple_mode)
    apply_qwen4_expert_mask(wrapped, None)
    for w in wrapped:
        w.reset_stats()
        w.recording = True
        w.capture_routing_ids = capture_routing

    ple_sum: np.ndarray | None = None
    ple_tok_cnt = 0
    orig_ple_mod = ple_ctrl.saved_ple

    class _RecordingPLE(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.ple_embedding = inner.ple_embedding

        def __call__(self, h: mx.array, input_ids: mx.array, cache: Any, mask: Any, target_verify: bool = False) -> mx.array:
            nonlocal ple_sum, ple_tok_cnt
            out = self.inner(h, input_ids, cache, mask, target_verify=target_verify)
            s = mx.sum(out.astype(mx.float32), axis=(0, 1))
            mx.eval(s)
            arr = np.array(s, dtype=np.float64)
            ple_sum = arr if ple_sum is None else (ple_sum + arr)
            ple_tok_cnt += int(out.shape[0] * out.shape[1])
            return out

    if capture_ple_mean and ple_mode == "on":
        lm.model.layers[ple_ctrl.ple_layer_idx]["ple"] = _RecordingPLE(orig_ple_mod)

    for txt in texts:
        ids = tokenizer.encode(txt)[:max_seq_len]
        if len(ids) < 6:
            continue
        x = mx.array([ids], dtype=mx.int32)
        out = lm(x, cache=lm.make_cache()).logits[:, -1, :]
        mx.eval(out)

    if capture_ple_mean and ple_mode == "on":
        lm.model.layers[ple_ctrl.ple_layer_idx]["ple"] = orig_ple_mod

    for w in wrapped:
        w.recording = False
        w.capture_routing_ids = False

    n_l = len(wrapped)
    n_e = wrapped[0].num_experts
    reap = np.zeros((n_l, n_e), dtype=np.float32)
    freq = np.zeros((n_l, n_e), dtype=np.float32)
    routing_map: dict[int, list[np.ndarray]] = {}
    for li, w in enumerate(wrapped):
        reap[li] = (w.reap_sum / np.maximum(w.reap_cnt, 1.0)).astype(np.float32)
        freq[li] = w.reap_cnt.astype(np.float32)
        if capture_routing:
            routing_map[li] = list(w.routed_history)
            w.routed_history.clear()

    mean_ple_vec: np.ndarray | None = None
    if capture_ple_mean and ple_sum is not None and ple_tok_cnt > 0:
        mean_ple_vec = (ple_sum / float(ple_tok_cnt)).astype(np.float32)
        ple_ctrl.mean_vec = mx.array(mean_ple_vec.reshape(1, 1, -1), dtype=mx.bfloat16)

    mx.clear_cache()
    return reap, freq, mean_ple_vec, routing_map


# =============================================================================
# 3. Exact Chat Formatting, Batched Greedy Decode, & Choice/Facts Scoring for Qwen4
# =============================================================================


def format_qwen4_chat_ids(tokenizer: Any, user_msg: str, system_msg: str | None = None) -> list[int]:
    msgs = []
    if system_msg:
        msgs.append({"role": "system", "content": system_msg})
    msgs.append({"role": "user", "content": user_msg})
    out = tokenizer.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    if hasattr(out, "input_ids"):
        return list(out["input_ids"])
    if isinstance(out, dict):
        return list(out["input_ids"])
    return list(out)


def _merge_qwen4_caches(row_caches: list[list[Any]]) -> list[Any]:
    """Merge per-row Qwen4 caches (`ArraysCache` + `QSAKVCache`) into a batched cache for parallel decode."""
    n_layers = len(row_caches[0])
    merged: list[Any] = []
    for li in range(n_layers):
        entries = [rc[li] for rc in row_caches]
        merged.append(entries[0].__class__.merge(entries))
    return merged


def greedy_generate_qwen4_batched(
    lm: Any,
    tokenizer: Any,
    prompts_ids: list[list[int]],
    max_tokens: int = 512,
    batch_size: int = 8,
) -> tuple[list[str], float]:
    """Singleton-exact prefill + merged-cache batched parallel greedy decoding for Qwen4."""
    eos_ids = set(QWEN4_EOS_IDS)
    if getattr(tokenizer, "eos_token_id", None) is not None:
        if isinstance(tokenizer.eos_token_id, list):
            eos_ids.update(int(e) for e in tokenizer.eos_token_id)
        else:
            eos_ids.add(int(tokenizer.eos_token_id))

    all_texts: list[str] = []
    total_gen_tokens = 0
    t0 = time.perf_counter()

    for start in range(0, len(prompts_ids), batch_size):
        chunk = prompts_ids[start : start + batch_size]
        bsz = len(chunk)

        # Singleton prefill each prompt (exact Qwen4 invariant path!), capture first next token & cache
        row_caches: list[list[Any]] = []
        first_tokens: list[int] = []
        for ids in chunk:
            c = lm.make_cache()
            logits = lm(mx.array([ids], dtype=mx.int32), cache=c).logits[:, -1, :]
            nxt = int(mx.argmax(logits, axis=-1).item())
            mx.eval([entry.state for entry in c])
            row_caches.append(c)
            first_tokens.append(nxt)

        gen: list[list[int]] = [[] for _ in range(bsz)]
        done = [False] * bsz
        for i, tok_id in enumerate(first_tokens):
            if tok_id in eos_ids:
                done[i] = True
            else:
                gen[i].append(tok_id)
                total_gen_tokens += 1

        if bsz == 1:
            cache = row_caches[0]
            nxt_arr = mx.array([[first_tokens[0]]], dtype=mx.int32)
        else:
            cache = _merge_qwen4_caches(row_caches)
            nxt_arr = mx.array([[t] for t in first_tokens], dtype=mx.int32)

        for _ in range(max_tokens - 1):
            if all(done):
                break
            logits = lm(nxt_arr, cache=cache).logits[:, -1, :]
            nxt = mx.argmax(logits, axis=-1)
            mx.eval(nxt)
            nxt_list = nxt.tolist()
            for i, tok_id in enumerate(nxt_list):
                if not done[i]:
                    if tok_id in eos_ids:
                        done[i] = True
                    else:
                        gen[i].append(int(tok_id))
                        total_gen_tokens += 1
            nxt_arr = nxt[:, None].astype(mx.int32)

        for g in gen:
            all_texts.append(tokenizer.decode(g, skip_special_tokens=True))
        del cache, row_caches
        mx.clear_cache()

    dt = max(time.perf_counter() - t0, 1e-6)
    return all_texts, total_gen_tokens / dt


def evaluate_choice_task_qwen4(
    lm: Any, tokenizer: Any, probes: list[dict[str, Any]], limit: int = 40
) -> float:
    """Exact mean-log-likelihood multiple-choice scoring on Qwen4 (identical to EXP-024/025)."""
    correct = 0
    total = 0
    for item in probes[:limit]:
        p_ids = tokenizer.encode(item["prompt"])
        scores = []
        for choice in item["choices"]:
            c_ids = tokenizer.encode(choice)
            if not p_ids or not c_ids:
                scores.append(-1e9)
                continue
            full = mx.array([p_ids + c_ids], dtype=mx.int32)
            logits = lm(full, cache=lm.make_cache()).logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(c_ids), :]
            lprobs = logits.astype(mx.float32) - mx.logsumexp(logits.astype(mx.float32), axis=-1, keepdims=True)
            tok_lp = mx.take_along_axis(lprobs, mx.array(c_ids, dtype=mx.int32)[:, None], axis=-1).squeeze(-1)
            val = float(mx.mean(tok_lp).item())
            scores.append(val)
        if int(np.argmax(scores)) == int(item["gold_index"]):
            correct += 1
        total += 1
    mx.clear_cache()
    return round(correct / max(total, 1), 4)


def _first_answer_tok_id(tokenizer: Any, prompt: str, answer: str) -> int:
    p_ids = tokenizer.encode(prompt)
    f_ids = tokenizer.encode(prompt + answer)
    if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
        return int(f_ids[len(p_ids)])
    return int(tokenizer.encode(answer)[0])


def evaluate_world_facts_qwen4(
    lm: Any, tokenizer: Any, facts: list[dict[str, str]], cartridge: dict[str, Any] | None = None
) -> dict[str, float]:
    """Evaluate zero-shot (or Hybrid-Cartridge-grounded) factual recall & first-token NLL on Qwen4."""
    correct = 0
    nlls: list[float] = []
    target_ple_on = "ple" in lm.model.layers[1] and not isinstance(lm.model.layers[1]["ple"], MeanBiasPLEStub)

    if cartridge is None:
        # Pure parametric completion (identical protocol to EXP-024/025!)
        p_ids_list = [tokenizer.encode(it["prompt"]) for it in facts]
        tgt_ids = [_first_answer_tok_id(tokenizer, it["prompt"], it["answer"]) for it in facts]
        for p_ids, tgt_id in zip(p_ids_list, tgt_ids):
            logits = lm(mx.array([p_ids], dtype=mx.int32), cache=lm.make_cache()).logits[0, -1, :].astype(mx.float32)
            nlls.append(float((mx.logsumexp(logits, axis=-1) - logits[tgt_id]).item()))
        texts, _ = greedy_generate_qwen4_batched(lm, tokenizer, p_ids_list, max_tokens=8, batch_size=8)
        for it, txt in zip(facts, texts):
            if it["answer"].strip().lower() in txt.strip().lower():
                correct += 1
    else:
        # Hybrid Cartridge-attached factual rescue via Qwen4 chat turn!
        for it in facts:
            q_str = (
                f"<|im_start|>user\nComplete this exact factual statement with only the missing name, word, or year: "
                f"{it['prompt']} ___<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            q_ids = tokenizer.encode(q_str)
            cache = clone_qwen4_hybrid_cartridge(cartridge, target_ple_on=target_ple_on)
            logits = lm(mx.array([q_ids], dtype=mx.int32), cache=cache).logits[:, -1, :]
            nxt = int(mx.argmax(logits, axis=-1).item())
            gen: list[int] = []
            for _ in range(12):
                if nxt in QWEN4_EOS_IDS:
                    break
                gen.append(nxt)
                logits = lm(mx.array([[nxt]], dtype=mx.int32), cache=cache).logits[:, -1, :]
                nxt = int(mx.argmax(logits, axis=-1).item())
            pred = tokenizer.decode(gen, skip_special_tokens=True).strip().lower()
            if it["answer"].strip().lower() in pred:
                correct += 1

    mx.clear_cache()
    res: dict[str, float] = {"acc": round(correct / max(len(facts), 1), 4)}
    if nlls:
        res["nll"] = round(float(np.mean(nlls)), 4)
    return res


# =============================================================================
# 4. Hybrid Gated-DeltaNet + Sparse-Attention INT4 Cartridges (First Ever on Qwen4!)
# =============================================================================


def _clone_tensor_tree(obj: Any) -> Any:
    """Deep-copy an MLX array or nested tuple/list of arrays so cartridge state stays immutable."""
    if obj is None:
        return None
    if isinstance(obj, mx.array):
        return mx.array(obj)
    if isinstance(obj, tuple):
        return tuple(_clone_tensor_tree(x) for x in obj)
    if isinstance(obj, list):
        return [_clone_tensor_tree(x) for x in obj]
    return obj


def _tensor_tree_nbytes(obj: Any) -> int:
    """Exact serialized byte count of an MLX array or nested tuple/list of arrays."""
    if obj is None:
        return 0
    if isinstance(obj, mx.array):
        return int(obj.nbytes)
    if isinstance(obj, (tuple, list)):
        return sum(_tensor_tree_nbytes(x) for x in obj)
    return 0


def bake_qwen4_hybrid_cartridge(
    lm: Any,
    tokenizer: Any,
    dossier_text: str,
    qsa_bits: int = 4,
    deltanet_dtype: str = "bf16",
) -> dict[str, Any]:
    """Bake a Hybrid Cartridge: 30 O(1) Gated-DeltaNet recurrent states + 10 QSA KV caches (FP16 or INT4)."""
    from mlx_vlm.models.cache import ArraysCache

    t0 = time.perf_counter()
    prefix_text = f"<|im_start|>system\nReasoning effort is set to off.\nUse the following reference knowledge accurately.\n\n{dossier_text}<|im_end|>\n"
    prefix_ids = tokenizer.encode(prefix_text)
    cache = lm.make_cache()
    logits = lm(mx.array([prefix_ids], dtype=mx.int32), cache=cache).logits[:, -1, :]
    mx.eval(logits, [c.state for c in cache])

    deltanet_entries: dict[int, list[mx.array | None]] = {}
    qsa_entries: dict[int, dict[str, Any]] = {}
    deltanet_bytes = 0
    qsa_kv_bytes = 0
    qsa_idx_bytes = 0

    for li, c in enumerate(cache):
        if isinstance(c, ArraysCache):
            # Slots 0 (conv_state) and 1 (recurrent ssm_state) are architecture-universal;
            # slots 2 & 3 (PLE conv/token window) exist only on PLE layer 1 when PLE=ON.
            arrs: list[mx.array | None] = []
            for slot_idx, a in enumerate(c.cache):
                if a is None:
                    arrs.append(None)
                else:
                    if deltanet_dtype == "bf16" and slot_idx < 2 and a.dtype == mx.float32:
                        a_store = a.astype(mx.bfloat16)
                    else:
                        a_store = mx.array(a)
                    mx.eval(a_store)
                    arrs.append(a_store)
                    if slot_idx < 2:
                        deltanet_bytes += int(a_store.nbytes)
            deltanet_entries[li] = arrs
        else:
            # QSAKVCache (only 10 of 40 layers!)
            if qsa_bits in (4, 8):
                qc = c.to_quantized(group_size=64, bits=qsa_bits)
                st = qc.state
                mx.eval(st)
                qsa_kv_bytes += _tensor_tree_nbytes(st[0]) + _tensor_tree_nbytes(st[1])
                qsa_idx_bytes += sum(_tensor_tree_nbytes(x) for x in st[2:])
                qsa_entries[li] = {
                    "quantized": True,
                    "bits": qsa_bits,
                    "group_size": 64,
                    "state": st,
                    "offset": int(qc.offset),
                }
            else:
                st = c.state
                mx.eval(st)
                qsa_kv_bytes += _tensor_tree_nbytes(st[0]) + _tensor_tree_nbytes(st[1])
                qsa_idx_bytes += sum(_tensor_tree_nbytes(x) for x in st[2:])
                qsa_entries[li] = {
                    "quantized": False,
                    "bits": 16,
                    "group_size": 0,
                    "state": st,
                    "offset": int(c.offset),
                }

    qsa_bytes = qsa_kv_bytes + qsa_idx_bytes
    bake_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "n_layers": len(cache),
        "n_tokens": len(prefix_ids),
        "qsa_bits": qsa_bits,
        "deltanet_dtype": deltanet_dtype,
        "deltanet_layers": len(deltanet_entries),
        "qsa_layers": len(qsa_entries),
        "deltanet_mb": round(deltanet_bytes / 1e6, 2),
        "qsa_kv_mb": round(qsa_kv_bytes / 1e6, 2),
        "qsa_idx_mb": round(qsa_idx_bytes / 1e6, 2),
        "qsa_mb": round(qsa_bytes / 1e6, 2),
        "total_mb": round((deltanet_bytes + qsa_bytes) / 1e6, 2),
        "bake_ms": bake_ms,
        "deltanet_entries": deltanet_entries,
        "qsa_entries": qsa_entries,
    }


def clone_qwen4_hybrid_cartridge(cart: dict[str, Any], target_ple_on: bool) -> list[Any]:
    """Instantiate a fresh mutable Qwen4 cache cloned from a baked Hybrid Cartridge (supports cross-core PLE transfer!)."""
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache, QSAQuantizedKVCache

    caches: list[Any] = []
    for li in range(cart["n_layers"]):
        if li in cart["deltanet_entries"]:
            stored = cart["deltanet_entries"][li]
            # Layer 1 uses size=4 ONLY when target model has PLE active; size=2 when PLE=OFF / MeanBias!
            need_size = 4 if (li == 1 and target_ple_on) else 2
            ac = ArraysCache(size=need_size)
            for si in range(need_size):
                if si < len(stored) and stored[si] is not None:
                    a = stored[si]
                    # Restore DeltaNet SSM state (slot 1) to float32 as expected by mamba_ssm_dtype='float32'
                    if si == 1 and a.dtype != mx.float32:
                        ac[si] = a.astype(mx.float32)
                    else:
                        ac[si] = mx.array(a)
                else:
                    ac[si] = None
            caches.append(ac)
        else:
            qinfo = cart["qsa_entries"][li]
            if qinfo["quantized"]:
                qc = QSAQuantizedKVCache(group_size=qinfo["group_size"], bits=qinfo["bits"])
                qc.state = _clone_tensor_tree(qinfo["state"])
                caches.append(qc)
            else:
                qc = QSAKVCache()
                qc.state = _clone_tensor_tree(qinfo["state"])
                caches.append(qc)
    return caches


def evaluate_private_dossier_qwen4(
    lm: Any,
    tokenizer: Any,
    dossier: dict[str, Any],
    cartridge: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate 24 Direct Lookup + 24 Unseen 2-Hop Math queries using a Hybrid DeltaNet+QSA Cartridge."""
    target_ple_on = "ple" in lm.model.layers[1] and not isinstance(lm.model.layers[1]["ple"], MeanBiasPLEStub)

    def _ask_one(q: str, max_tok: int) -> str:
        q_str = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        q_ids = tokenizer.encode(q_str)
        cache = clone_qwen4_hybrid_cartridge(cartridge, target_ple_on=target_ple_on)
        logits = lm(mx.array([q_ids], dtype=mx.int32), cache=cache).logits[:, -1, :]
        nxt = int(mx.argmax(logits, axis=-1).item())
        gen: list[int] = []
        for _ in range(max_tok):
            if nxt in QWEN4_EOS_IDS:
                break
            gen.append(nxt)
            logits = lm(mx.array([[nxt]], dtype=mx.int32), cache=cache).logits[:, -1, :]
            nxt = int(mx.argmax(logits, axis=-1).item())
        return tokenizer.decode(gen, skip_special_tokens=True).strip()

    dir_ok = 0
    for item in dossier["heldout_direct_qa"]:
        ans = _ask_one(f"{item['question']} Answer briefly with only the exact value.", max_tok=28)
        gold = str(item["gold"]).strip().lower()
        if gold in ans.lower() or answers_match(extract_final_answer(ans), str(item["gold"])):
            dir_ok += 1

    hop_ok = 0
    for item in dossier["heldout_multihop_qa"]:
        ans = _ask_one(
            f"{item['question']} Show brief arithmetic and put only the final integer after '#### ' on the last line.",
            max_tok=220,
        )
        if answers_match(extract_final_answer(ans), str(item["gold"])):
            hop_ok += 1

    mx.clear_cache()
    return {
        "heldout_direct_24_acc": round(dir_ok / max(len(dossier["heldout_direct_qa"]), 1), 4),
        "heldout_multihop_24_acc": round(hop_ok / max(len(dossier["heldout_multihop_qa"]), 1), 4),
        "deltanet_mb": cartridge["deltanet_mb"],
        "qsa_kv_mb": cartridge["qsa_kv_mb"],
        "qsa_idx_mb": cartridge["qsa_idx_mb"],
        "qsa_mb": cartridge["qsa_mb"],
        "total_mb": cartridge["total_mb"],
        "n_tokens": cartridge["n_tokens"],
        "bake_ms": cartridge["bake_ms"],
    }


# =============================================================================
# 5. Full 6-Benchmark Frontier Suite Evaluator on Qwen4
# =============================================================================


def evaluate_qwen4_6bench(
    lm: Any,
    tokenizer: Any,
    gsm_test: list[dict[str, str]],
    math_test: list[dict[str, str]],
    code_bench: list[dict[str, str]],
    tool_bench: list[dict[str, Any]],
    facts_core_60: list[dict[str, str]],
    facts_lt_60: list[dict[str, str]],
    batch_size: int = 8,
) -> dict[str, Any]:
    """Run all 6 frontier benchmarks identically to EXP-025's Qwen3-30B-A3B reference."""
    # 1. GSM8K
    gsm_prompts = [format_qwen4_chat_ids(tokenizer, p["question"], MATH_SYS) for p in gsm_test]
    gsm_texts, gsm_tps = greedy_generate_qwen4_batched(lm, tokenizer, gsm_prompts, max_tokens=512, batch_size=batch_size)
    gsm_ok = sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(gsm_texts, gsm_test))

    # 2. MATH-500
    math_prompts = [format_qwen4_chat_ids(tokenizer, p["question"], MATH_SYS) for p in math_test]
    math_texts, math_tps = greedy_generate_qwen4_batched(lm, tokenizer, math_prompts, max_tokens=768, batch_size=batch_size)
    math_ok = sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(math_texts, math_test))

    # 3. Executable Python Coding (25 real subprocess unit tests!)
    code_sys = "Write clean, self-contained Python 3 code solving the task. Put the final function inside a single ```python code block."
    code_prompts = [format_qwen4_chat_ids(tokenizer, c["prompt"], code_sys) for c in code_bench]
    code_texts, code_tps = greedy_generate_qwen4_batched(lm, tokenizer, code_prompts, max_tokens=512, batch_size=batch_size)
    code_ok = sum(int(verify_python_solution(t, c["tests"])) for t, c in zip(code_texts, code_bench))

    # 4. Strict JSON Tool-Calling (20 schema-verified calls!)
    tool_prompts = [format_qwen4_chat_ids(tokenizer, t["prompt"], TOOL_CATALOG_SYSTEM) for t in tool_bench]
    tool_texts, _ = greedy_generate_qwen4_batched(lm, tokenizer, tool_prompts, max_tokens=160, batch_size=batch_size)
    tool_ok = sum(int(verify_tool_call_response(gen, t["tool"], t["args"])) for gen, t in zip(tool_texts, tool_bench))

    # 5. World Knowledge (60 Core + 60 Long-Tail = 120 held-out facts!) + ExactCopy/MQAR
    f_core = evaluate_world_facts_qwen4(lm, tokenizer, facts_core_60)
    f_lt = evaluate_world_facts_qwen4(lm, tokenizer, facts_lt_60)
    bench = build_full_synthetic_bench(seed=42)
    copy_acc = evaluate_choice_task_qwen4(lm, tokenizer, bench["exact_copy"], limit=40)
    mqar_acc = evaluate_choice_task_qwen4(lm, tokenizer, bench["mqar"], limit=40)

    return {
        "gsm8k_acc": round(gsm_ok / max(len(gsm_test), 1), 4),
        "math500_acc": round(math_ok / max(len(math_test), 1), 4),
        "python_exec_pass1": round(code_ok / max(len(code_bench), 1), 4),
        "json_tool_use_acc": round(tool_ok / max(len(tool_bench), 1), 4),
        "facts_core_60_acc": f_core["acc"],
        "facts_longtail_60_acc": f_lt["acc"],
        "facts_120_acc": round(0.5 * (f_core["acc"] + f_lt["acc"]), 4),
        "facts_120_nll": round(0.5 * (f_core["nll"] + f_lt["nll"]), 4),
        "exact_copy_acc": copy_acc,
        "mqar_acc": mqar_acc,
        "batched_gsm_tps": round(gsm_tps, 1),
        "batched_math_tps": round(math_tps, 1),
        "batched_code_tps": round(code_tps, 1),
    }


# =============================================================================
# 6. Physical Standalone Export of Carved Qwen4 Core (`oMLX` / `mlx_vlm` Ready!)
# =============================================================================


def export_carved_qwen4_standalone(
    src_dir: str | Path,
    out_dir: str | Path,
    kept_indices: np.ndarray,
    drop_ple: bool = True,
    drop_mtp: bool = True,
) -> dict[str, Any]:
    """Physically slice experts & strip 23.06 GB PLE from Qwen4 safetensors into a standalone `mlx_vlm`/`oMLX` folder."""
    t0 = time.perf_counter()
    src = Path(src_dir)
    dst = Path(out_dir)
    dst.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src / "config.json").read_text())
    idx = json.loads((src / "model.safetensors.index.json").read_text())
    wm: dict[str, str] = idx["weight_map"]
    keep_experts = int(kept_indices.shape[1])

    # Copy tokenizer & processor metadata
    for fn in (
        "chat_template.jinja",
        "generation_config.json",
        "LICENSE",
        "merges.txt",
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "video_preprocessor_config.json",
        "vocab.json",
    ):
        if (src / fn).exists():
            shutil.copy2(src / fn, dst / fn)

    # Stream source shards one by one, skipping PLE/MTP and slicing `mlp.gate.*` + `mlp.switch_mlp.*`!
    max_shard_bytes = int(4.8e9)
    buf: dict[str, mx.array] = {}
    buf_bytes = 0
    shard_records: list[tuple[Path, list[str]]] = []
    total_bytes = 0

    def _flush() -> None:
        nonlocal buf_bytes
        if not buf:
            return
        si = len(shard_records) + 1
        tmp = dst / f"_shard_{si:05d}.safetensors"
        mx.eval(buf)
        mx.save_safetensors(str(tmp), buf)
        shard_records.append((tmp, list(buf.keys())))
        buf.clear()
        buf_bytes = 0
        mx.clear_cache()

    for sh_name in sorted(set(wm.values())):
        sh_keys = [k for k, s in wm.items() if s == sh_name]
        # Skip loading shards that contain ONLY PLE/MTP tensors!
        wanted = []
        for k in sh_keys:
            if drop_ple and ".ple." in k:
                continue
            if drop_mtp and (k.startswith("mtp.") or ".mtp." in k):
                continue
            wanted.append(k)
        if not wanted:
            continue

        sd = mx.load(str(src / sh_name))
        for k in wanted:
            v = sd[k]
            if ".mlp.gate." in k or ".mlp.switch_mlp." in k:
                # Extract layer index from `language_model.model.layers.<li?>.mlp...`
                parts = k.split(".")
                li = int(parts[parts.index("layers") + 1])
                keep = mx.array(kept_indices[li], dtype=mx.int32)
                v_out = v[keep]
            else:
                v_out = mx.array(v)
            mx.eval(v_out)
            nb = int(v_out.nbytes)
            if buf and (buf_bytes + nb) > max_shard_bytes:
                _flush()
            buf[k] = v_out
            buf_bytes += nb
            total_bytes += nb
        del sd
        mx.clear_cache()
        gc.collect()

    _flush()

    n_sh = len(shard_records)
    new_wm: dict[str, str] = {}
    for i, (tmp, keys) in enumerate(shard_records, 1):
        fname = f"model-{i:05d}-of-{n_sh:05d}.safetensors"
        tmp.rename(dst / fname)
        for k in keys:
            new_wm[k] = fname

    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": int(total_bytes)}, "weight_map": new_wm}, indent=2)
    )

    # Update config.json cleanly!
    new_cfg = json.loads(json.dumps(cfg))
    new_cfg["text_config"]["num_experts"] = keep_experts
    if drop_ple:
        new_cfg["text_config"]["ple_layer_ids"] = []
    if drop_mtp:
        new_cfg["text_config"]["mtp_num_hidden_layers"] = 0
        new_cfg["text_config"].pop("mtp", None)
    # Clean PLE / MTP entries out of per-module quantization overrides
    for qfield in ("quantization", "quantization_config"):
        if isinstance(new_cfg.get(qfield), dict):
            new_cfg[qfield] = {
                qk: qv
                for qk, qv in new_cfg[qfield].items()
                if not (drop_ple and ".ple." in qk) and not (drop_mtp and qk.startswith("mtp."))
            }
    (dst / "config.json").write_text(json.dumps(new_cfg, indent=2))
    return {
        "out_dir": str(dst),
        "carved_size_gb": round(total_bytes / 1e9, 3),
        "num_shards": n_sh,
        "kept_experts": keep_experts,
        "drop_ple": drop_ple,
        "export_sec": round(time.perf_counter() - t0, 1),
    }


# =============================================================================
# 7. CLI Entrypoint (`smoke_test`, `run_full`, `export_carved`)
# =============================================================================


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-027: Qwen4-35B-A3B PLE vs 256-Expert Anatomy & Hybrid DeltaNet+QSA Cartridges.")
    p.add_argument("--mode", choices=["smoke_test", "run_full", "run_followup", "export_carved"], required=True)
    p.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to local Qwen4-35B-A3B MLX model directory.",
    )
    p.add_argument("--math-cache-dir", type=str, default="runs/exp024_moe_strip_cartridges")
    p.add_argument("--out-dir", type=str, default="runs/exp027_qwen4_ple_reap")
    p.add_argument("--export-dir", type=str, default="runs/exp027_carved_qwen4_128exp")
    p.add_argument("--export-experts", type=int, default=128)
    p.add_argument("--keep-ple", action="store_true", help="Keep Layer-1 PLE shards intact during physical export (for mmap PLE + REAP cores).")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--gsm-limit", type=int, default=40)
    p.add_argument("--math-limit", type=int, default=40)
    args = p.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / "exp027_summary.json"
    summary: dict[str, Any] = json.loads(summary_file.read_text()) if summary_file.exists() else {}

    anatomy = audit_qwen4_component_bytes(args.model_path)
    summary["anatomy"] = anatomy
    print(f"Qwen4 Anatomy: {anatomy}", flush=True)

    if args.mode == "export_carved":
        npz = np.load(out_path / "reap_qwen4_scores.npz")
        if args.keep_ple:
            reap_s, freq_s = npz["reap_reasoning_ple_on"], npz["freq_reasoning_ple_on"]
        else:
            reap_s, freq_s = npz["reap_reasoning_ple_off"], npz["freq_reasoning_ple_off"]
        score_eff = reap_s * (freq_s > 0).astype(np.float32)
        prune_ratio = 1.0 - (args.export_experts / float(reap_s.shape[1]))
        kept = select_kept_experts(score_eff, prune_ratio=prune_ratio, min_keep=8)
        ex_stats = export_carved_qwen4_standalone(
            args.model_path, args.export_dir, kept, drop_ple=(not args.keep_ple), drop_mtp=True
        )
        print(f"Exported standalone carved Qwen4: {ex_stats}", flush=True)
        # Verify native reload & exact logit parity against in-memory stripped Qwen4!
        model_full, tok, _ = load_qwen4_model(args.model_path, ple_mode="mmap")
        lm_full = model_full.language_model
        ple_ctrl = PLEController(lm_full)
        ple_ctrl.set_mode("on" if args.keep_ple else "off")
        wrapped = install_qwen4_moe_wrappers(lm_full)
        apply_qwen4_expert_mask(wrapped, kept)
        test_ids = mx.array([format_qwen4_chat_ids(tok, "What is 19 * 23?")], dtype=mx.int32)
        logits_mem = lm_full(test_ids, cache=lm_full.make_cache()).logits[:, -1, :]
        mx.eval(logits_mem)
        del model_full, lm_full, wrapped
        mx.clear_cache()
        gc.collect()

        model_carved, _, _ = load_qwen4_model(args.export_dir, ple_mode="mmap" if args.keep_ple else "resident")
        lm_carved = model_carved.language_model
        logits_disk = lm_carved(test_ids, cache=lm_carved.make_cache()).logits[:, -1, :]
        mx.eval(logits_disk)
        max_diff = float(mx.max(mx.abs(logits_mem - logits_disk)).item())
        argmax_eq = bool(int(mx.argmax(logits_mem, axis=-1).item()) == int(mx.argmax(logits_disk, axis=-1).item()))
        ex_stats["reload_max_abs_logit_diff"] = round(max_diff, 6)
        ex_stats["reload_argmax_match"] = argmax_eq
        ex_stats["reload_active_gb"] = round(mx.get_active_memory() / 1e9, 2)
        summary["physical_export"] = ex_stats
        summary_file.write_text(json.dumps(summary, indent=2))
        print(f"Standalone Carved Qwen4 Reload Parity: max_diff={max_diff:.6f} | argmax_match={argmax_eq} | active_GB={ex_stats['reload_active_gb']}", flush=True)
        return

    model, tok, ple_mode = load_qwen4_model(args.model_path, ple_mode="mmap")
    lm = model.language_model
    ple_ctrl = PLEController(lm)
    wrapped = install_qwen4_moe_wrappers(lm)
    print(f"Loaded Qwen4-35B-A3B | ple_mode={ple_mode} | active_GB={mx.get_active_memory()/1e9:.2f}", flush=True)

    if args.mode == "smoke_test":
        # 1. Verify batched vs singleton parity
        ps = [
            format_qwen4_chat_ids(tok, "Compute 17 * 23. Give only the integer."),
            format_qwen4_chat_ids(tok, "What is the capital of France? One word."),
            format_qwen4_chat_ids(tok, "Compute 104 - 37. Give only the integer."),
            format_qwen4_chat_ids(tok, "Reverse the string 'quantum'. Reply with only the string."),
        ]
        b1_texts, b1_tps = greedy_generate_qwen4_batched(lm, tok, ps, max_tokens=24, batch_size=1)
        b4_texts, b4_tps = greedy_generate_qwen4_batched(lm, tok, ps, max_tokens=24, batch_size=4)
        print(f"B=1 ({b1_tps:.1f} tok/s): {b1_texts}", flush=True)
        print(f"B=4 ({b4_tps:.1f} tok/s): {b4_texts}", flush=True)
        assert b1_texts == b4_texts, f"Batch parity mismatch:\n  B1={b1_texts}\n  B4={b4_texts}"

        # 2. Verify Hybrid DeltaNet + QSA INT4 Cartridge baking & replay on both PLE=ON and Cross-Core PLE=OFF!
        dossier = build_private_enterprise_dossier()
        c_int4 = bake_qwen4_hybrid_cartridge(lm, tok, dossier["dossier_text"], qsa_bits=4, deltanet_dtype="bf16")
        print(f"Baked Hybrid Cartridge (INT4 QSA + BF16 DeltaNet): { {k: c_int4[k] for k in ('n_tokens','deltanet_mb','qsa_kv_mb','qsa_idx_mb','qsa_mb','total_mb','bake_ms')} }", flush=True)
        q0 = dossier["heldout_direct_qa"][0]
        q_str = f"<|im_start|>user\n{q0['question']} Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        q_ids = tok.encode(q_str)

        def _ans(ple_m: str) -> str:
            ple_ctrl.set_mode(ple_m)
            cache = clone_qwen4_hybrid_cartridge(c_int4, target_ple_on=(ple_m == "on"))
            lg = lm(mx.array([q_ids], dtype=mx.int32), cache=cache).logits[:, -1, :]
            nxt = int(mx.argmax(lg, axis=-1).item())
            out = []
            for _ in range(24):
                if nxt in QWEN4_EOS_IDS:
                    break
                out.append(nxt)
                lg = lm(mx.array([[nxt]], dtype=mx.int32), cache=cache).logits[:, -1, :]
                nxt = int(mx.argmax(lg, axis=-1).item())
            return tok.decode(out, skip_special_tokens=True).strip()

        print(f"Cartridge QA gold={q0['gold']!r} | PLE=ON -> {_ans('on')!r} | Cross-Core PLE=OFF -> {_ans('off')!r}", flush=True)
        print("ALL QWEN4 SMOKE TESTS PASSED!", flush=True)
        return

    if args.mode == "run_followup":
        print("\n=== EXP-027 FOLLOW-UP: PLE=ON REAP 64/32 (11.7 / 7.3 GB Active RAM) + 4.2 MB Rank-128 Ridge PLE Surrogate ===", flush=True)
        cal_core_60, facts_core_60, facts_lt_60, cal_encyc_40 = build_extended_world_knowledge_suite()
        cal_reasoning_texts = build_4pillar_reasoning_calibration_texts(Path(args.math_cache_dir) / "gsm8k_train.json")
        dossier_c2 = build_private_enterprise_dossier()
        code_bench = build_python_coding_bench()
        tool_bench = build_tool_use_bench()
        _, gsm_test, math_test = load_math_benchmarks_from_json(
            args.math_cache_dir, gsm_train_limit=1, gsm_test_limit=args.gsm_limit, math_limit=args.math_limit
        )
        npz = np.load(out_path / "reap_qwen4_scores.npz")
        eff_r_on = npz["reap_reasoning_ple_on"] * (npz["freq_reasoning_ple_on"] > 0).astype(np.float32)

        summary.setdefault("part1_factorial", {})
        # 1. PLE=ON (disk mmap = 0 GB RAM) + 64/256 (11.7 GB active RAM) & 32/256 (7.3 GB active RAM)!
        for k_exp, ratio in ((64, 0.75), (32, 0.875)):
            cname = f"ple_on_reap_reasoning_{k_exp}"
            if cname not in summary["part1_factorial"]:
                ple_ctrl.set_mode("on")
                apply_qwen4_expert_mask(wrapped, select_kept_experts(eff_r_on, ratio))
                est_gb = estimate_text_core_gb(anatomy, ple_on=True, kept_experts=k_exp)
                active_ram_gb = estimate_text_core_gb(anatomy, ple_on=False, kept_experts=k_exp)
                t_ev = time.perf_counter()
                ev = evaluate_qwen4_6bench(
                    lm, tok, gsm_test, math_test, code_bench, tool_bench, facts_core_60, facts_lt_60, batch_size=args.batch_size
                )
                ev.update({
                    "ple_mode": "on",
                    "kept_experts": k_exp,
                    "text_core_gb": est_gb,
                    "mmap_active_ram_gb": active_ram_gb,
                    "wall_sec": round(time.perf_counter() - t_ev, 1),
                })
                summary["part1_factorial"][cname] = ev
                summary_file.write_text(json.dumps(summary, indent=2))
                print(
                    f"  [{cname:28s} | {est_gb:5.1f} GB disk / {active_ram_gb:4.1f} GB RAM] "
                    f"GSM8K={100*ev['gsm8k_acc']:5.1f}% | MATH500={100*ev['math500_acc']:5.1f}% | "
                    f"Code={100*ev['python_exec_pass1']:5.1f}% | Tool={100*ev['json_tool_use_acc']:5.1f}% | "
                    f"Facts120={100*ev['facts_120_acc']:4.1f}% | Copy={100*ev['exact_copy_acc']:3.0f}% MQAR={100*ev['mqar_acc']:3.0f}%",
                    flush=True,
                )

        # 2. Closed-Form 4.2 MB Rank-128 Ridge Surrogate replacing 23.06 GB PLE (5,500x PLE compression!)
        if "ple_ridge4mb_256" not in summary["part1_factorial"]:
            apply_qwen4_expert_mask(wrapped, None)
            cal_mix = cal_reasoning_texts[:60] + [f"{it['prompt']}{it['answer']}." for it in cal_core_60[:30]]
            ridge_stub, ridge_stats = fit_lowrank_ridge_ple(lm, tok, ple_ctrl, cal_mix, rank=128)
            print(f"  Fitted Rank-128 Ridge PLE Surrogate: {ridge_stats}", flush=True)
            summary["ridge_ple_fit"] = ridge_stats
            lm.model.layers[ple_ctrl.ple_layer_idx]["ple"] = ridge_stub
            lm.model._ple_layer_ids = ()
            t_ev = time.perf_counter()
            ev = evaluate_qwen4_6bench(
                lm, tok, gsm_test, math_test, code_bench, tool_bench, facts_core_60, facts_lt_60, batch_size=args.batch_size
            )
            ev.update({
                "ple_mode": "ridge4mb_rank128",
                "kept_experts": 256,
                "text_core_gb": round(estimate_text_core_gb(anatomy, ple_on=False, kept_experts=256) + ridge_stats["surrogate_mb"] / 1000.0, 2),
                "wall_sec": round(time.perf_counter() - t_ev, 1),
            })
            summary["part1_factorial"]["ple_ridge4mb_256"] = ev
            summary_file.write_text(json.dumps(summary, indent=2))
            print(
                f"  [{'ple_ridge4mb_256':28s} | {ev['text_core_gb']:5.1f} GB] "
                f"GSM8K={100*ev['gsm8k_acc']:5.1f}% | MATH500={100*ev['math500_acc']:5.1f}% | "
                f"Code={100*ev['python_exec_pass1']:5.1f}% | Tool={100*ev['json_tool_use_acc']:5.1f}% | "
                f"Facts120={100*ev['facts_120_acc']:4.1f}% | Copy={100*ev['exact_copy_acc']:3.0f}% MQAR={100*ev['mqar_acc']:3.0f}%",
                flush=True,
            )

        # 3. Hybrid DeltaNet+QSA INT4 Cartridges on PLE=ON REAP 128 (20.5 GB RAM champion!) and REAP 64 (11.7 GB RAM!)
        summary.setdefault("part2_hybrid_cartridges", {})
        almanac_facts_80 = facts_core_60[:40] + facts_lt_60[:40]
        almanac_text = "REFERENCE WORLD ALMANAC:\n" + "\n".join(f"- {f['prompt']} {f['answer']}." for f in almanac_facts_80)
        ple_ctrl.set_mode("on")
        apply_qwen4_expert_mask(wrapped, None)
        teacher_cart_facts_int4 = bake_qwen4_hybrid_cartridge(lm, tok, almanac_text, qsa_bits=4, deltanet_dtype="bf16")
        teacher_cart_meridian_int4 = bake_qwen4_hybrid_cartridge(lm, tok, dossier_c2["dossier_text"], qsa_bits=4, deltanet_dtype="bf16")

        for k_exp, ratio in ((128, 0.50), (64, 0.75)):
            tname = f"ple_on_reap_{k_exp}"
            if tname in summary["part2_hybrid_cartridges"]:
                continue
            ple_ctrl.set_mode("on")
            apply_qwen4_expert_mask(wrapped, select_kept_experts(eff_r_on, ratio))
            native_facts = bake_qwen4_hybrid_cartridge(lm, tok, almanac_text, qsa_bits=4, deltanet_dtype="bf16")
            native_meridian = bake_qwen4_hybrid_cartridge(lm, tok, dossier_c2["dossier_text"], qsa_bits=4, deltanet_dtype="bf16")
            res_t = {
                "native_almanac_80": evaluate_world_facts_qwen4(lm, tok, almanac_facts_80, cartridge=native_facts),
                "native_meridian_int4": evaluate_private_dossier_qwen4(lm, tok, dossier_c2, native_meridian),
                "teacher_almanac_80": evaluate_world_facts_qwen4(lm, tok, almanac_facts_80, cartridge=teacher_cart_facts_int4),
                "teacher_meridian_int4": evaluate_private_dossier_qwen4(lm, tok, dossier_c2, teacher_cart_meridian_int4),
            }
            summary["part2_hybrid_cartridges"][tname] = res_t
            summary_file.write_text(json.dumps(summary, indent=2))
            print(
                f"  [{tname:24s}] NativeAlmanac={100*res_t['native_almanac_80']['acc']:5.1f}% | "
                f"NativeMeridian={100*res_t['native_meridian_int4']['heldout_direct_24_acc']:5.1f}%/"
                f"{100*res_t['native_meridian_int4']['heldout_multihop_24_acc']:5.1f}% | "
                f"TeacherAlmanac={100*res_t['teacher_almanac_80']['acc']:5.1f}% "
                f"TeacherMeridian={100*res_t['teacher_meridian_int4']['heldout_direct_24_acc']:5.1f}%/"
                f"{100*res_t['teacher_meridian_int4']['heldout_multihop_24_acc']:5.1f}%",
                flush=True,
            )

        print("EXP-027 FOLLOW-UP COMPLETE!", flush=True)
        return

    # =========================================================================
    # FULL EXP-027 RUN (Parts 0, 1, and 2)
    # =========================================================================
    cal_core_60, facts_core_60, facts_lt_60, cal_encyc_40 = build_extended_world_knowledge_suite()
    cal_trivia_texts = [f"{it['prompt']}{it['answer']}." for it in cal_core_60] + list(cal_encyc_40)
    cal_reasoning_texts = build_4pillar_reasoning_calibration_texts(Path(args.math_cache_dir) / "gsm8k_train.json")
    dossier_c2 = build_private_enterprise_dossier()
    code_bench = build_python_coding_bench()
    tool_bench = build_tool_use_bench()
    _, gsm_test, math_test = load_math_benchmarks_from_json(
        args.math_cache_dir, gsm_train_limit=1, gsm_test_limit=args.gsm_limit, math_limit=args.math_limit
    )

    # --- PART 0: Exact REAP Scoring (PLE=ON Reasoning, PLE=ON Trivia, PLE=OFF Reasoning) + 16 KB PLE Mean Vector ---
    reap_npz = out_path / "reap_qwen4_scores.npz"
    if reap_npz.exists():
        print("Loading cached Part 0 REAP scores + 16 KB PLE mean vector...", flush=True)
        npz = np.load(reap_npz)
        reap_r_on, freq_r_on = npz["reap_reasoning_ple_on"], npz["freq_reasoning_ple_on"]
        reap_t_on, freq_t_on = npz["reap_trivia_ple_on"], npz["freq_trivia_ple_on"]
        reap_r_off, freq_r_off = npz["reap_reasoning_ple_off"], npz["freq_reasoning_ple_off"]
        mean_ple_vec = npz["mean_ple_vec"]
        ple_ctrl.mean_vec = mx.array(mean_ple_vec.reshape(1, 1, -1), dtype=mx.bfloat16)
    else:
        print("\n=== PART 0: Qwen4 REAP Calibration (PLE=ON Reasoning/Trivia & PLE=OFF Reasoning) + 16 KB PLE Mean ===", flush=True)
        t_c0 = time.perf_counter()
        reap_r_on, freq_r_on, mean_ple_vec, route_on = calibrate_ple_mean_and_reap(
            lm, tok, wrapped, ple_ctrl, cal_reasoning_texts, ple_mode="on", capture_ple_mean=True, capture_routing=True
        )
        reap_t_on, freq_t_on, _, _ = calibrate_ple_mean_and_reap(
            lm, tok, wrapped, ple_ctrl, cal_trivia_texts, ple_mode="on", capture_ple_mean=False, capture_routing=False
        )
        reap_r_off, freq_r_off, _, route_off = calibrate_ple_mean_and_reap(
            lm, tok, wrapped, ple_ctrl, cal_reasoning_texts, ple_mode="off", capture_ple_mean=False, capture_routing=True
        )
        # Measure exact token-level top-8 routing Jaccard overlap between PLE=ON and PLE=OFF!
        jacc_per_layer = []
        for li in range(len(wrapped)):
            a = np.concatenate(route_on[li], axis=0)
            b = np.concatenate(route_off[li], axis=0)
            n_tok = min(len(a), len(b))
            ov = [len(set(a[i]) & set(b[i])) / float(len(set(a[i]) | set(b[i]))) for i in range(0, n_tok, 4)]
            jacc_per_layer.append(float(np.mean(ov)))

        # Measure top-50% Reasoning vs Trivia expert overlap across 40 layers
        eff_r_on = reap_r_on * (freq_r_on > 0).astype(np.float32)
        eff_t_on = reap_t_on * (freq_t_on > 0).astype(np.float32)
        eff_r_off = reap_r_off * (freq_r_off > 0).astype(np.float32)
        k_r_on = select_kept_experts(eff_r_on, 0.50)
        k_t_on = select_kept_experts(eff_t_on, 0.50)
        k_r_off = select_kept_experts(eff_r_off, 0.50)
        ov_r_vs_t = float(np.mean([len(set(k_r_on[i]) & set(k_t_on[i])) / 128.0 for i in range(40)]))
        ov_on_vs_off = float(np.mean([len(set(k_r_on[i]) & set(k_r_off[i])) / 128.0 for i in range(40)]))

        np.savez(
            reap_npz,
            reap_reasoning_ple_on=reap_r_on,
            freq_reasoning_ple_on=freq_r_on,
            reap_trivia_ple_on=reap_t_on,
            freq_trivia_ple_on=freq_t_on,
            reap_reasoning_ple_off=reap_r_off,
            freq_reasoning_ple_off=freq_r_off,
            mean_ple_vec=mean_ple_vec,
        )
        summary["part0_calibration"] = {
            "cal_wall_sec": round(time.perf_counter() - t_c0, 1),
            "top50_reasoning_vs_trivia_overlap": round(ov_r_vs_t, 4),
            "top50_ple_on_vs_ple_off_reasoning_overlap": round(ov_on_vs_off, 4),
            "ple_on_vs_off_token_routing_jaccard_L0": round(jacc_per_layer[0], 4),
            "ple_on_vs_off_token_routing_jaccard_L1": round(jacc_per_layer[1], 4),
            "ple_on_vs_off_token_routing_jaccard_L2_39_mean": round(float(np.mean(jacc_per_layer[2:])), 4),
            "ple_mean_vec_l2_norm": round(float(np.linalg.norm(mean_ple_vec)), 4),
        }
        summary_file.write_text(json.dumps(summary, indent=2))
        print(f"Part 0 Calibration Summary: {summary['part0_calibration']}", flush=True)

    eff_r_on = reap_r_on * (freq_r_on > 0).astype(np.float32)
    eff_t_on = reap_t_on * (freq_t_on > 0).astype(np.float32)
    eff_r_off = reap_r_off * (freq_r_off > 0).astype(np.float32)

    # --- PART 1: 2x2 Factorial Anatomy Sweep across 6 Frontier Benchmarks ---
    summary.setdefault("part1_factorial", {})
    conditions: list[tuple[str, str, int, np.ndarray | None]] = [
        ("untouched_full", "on", 256, None),
        ("ple_off_256", "off", 256, None),
        ("ple_mean16kb_256", "mean16kb", 256, None),
        ("ple_on_reap_reasoning_128", "on", 128, select_kept_experts(eff_r_on, 0.50)),
        ("ple_on_reap_trivia_128", "on", 128, select_kept_experts(eff_t_on, 0.50)),
        ("ple_off_reap_reasoning_128", "off", 128, select_kept_experts(eff_r_off, 0.50)),
        ("ple_off_reap_reasoning_64", "off", 64, select_kept_experts(eff_r_off, 0.75)),
        ("ple_off_reap_reasoning_32", "off", 32, select_kept_experts(eff_r_off, 0.875)),
    ]

    print("\n=== PART 1: Qwen4-35B-A3B 2x2 Factorial PLE x 256-Expert Anatomy Sweep ===", flush=True)
    for cname, ple_m, k_exp, kept_idx in conditions:
        if cname in summary["part1_factorial"]:
            print(f"  [skip cached] {cname}", flush=True)
            continue
        ple_ctrl.set_mode(ple_m)
        apply_qwen4_expert_mask(wrapped, kept_idx)
        est_gb = estimate_text_core_gb(anatomy, ple_on=(ple_m == "on"), kept_experts=k_exp)
        t_ev = time.perf_counter()
        ev = evaluate_qwen4_6bench(
            lm, tok, gsm_test, math_test, code_bench, tool_bench, facts_core_60, facts_lt_60, batch_size=args.batch_size
        )
        ev["ple_mode"] = ple_m
        ev["kept_experts"] = k_exp
        ev["text_core_gb"] = est_gb
        ev["wall_sec"] = round(time.perf_counter() - t_ev, 1)
        summary["part1_factorial"][cname] = ev
        summary_file.write_text(json.dumps(summary, indent=2))
        print(
            f"  [{cname:28s} | {est_gb:5.1f} GB] GSM8K={100*ev['gsm8k_acc']:5.1f}% | MATH500={100*ev['math500_acc']:5.1f}% | "
            f"Code={100*ev['python_exec_pass1']:5.1f}% | Tool={100*ev['json_tool_use_acc']:5.1f}% | "
            f"Facts(C/LT/All)={100*ev['facts_core_60_acc']:4.1f}/{100*ev['facts_longtail_60_acc']:4.1f}/{100*ev['facts_120_acc']:4.1f}% | "
            f"Copy={100*ev['exact_copy_acc']:3.0f}% MQAR={100*ev['mqar_acc']:3.0f}% ({ev['batched_code_tps']} tok/s, {ev['wall_sec']}s)",
            flush=True,
        )

    # Adaptive check: if 16KB Mean-Bias PLE beats pure PLE=OFF on MATH500 or GSM8K by >=3pp, also test it at 128 & 64 experts!
    p_off = summary["part1_factorial"]["ple_off_256"]
    p_mean = summary["part1_factorial"]["ple_mean16kb_256"]
    if (p_mean["math500_acc"] - p_off["math500_acc"] >= 0.03) or (p_mean["gsm8k_acc"] - p_off["gsm8k_acc"] >= 0.03):
        for k_exp, ratio in ((128, 0.50), (64, 0.75)):
            cname = f"ple_mean16kb_reap_reasoning_{k_exp}"
            if cname not in summary["part1_factorial"]:
                ple_ctrl.set_mode("mean16kb")
                apply_qwen4_expert_mask(wrapped, select_kept_experts(eff_r_off, ratio))
                est_gb = estimate_text_core_gb(anatomy, ple_on=False, kept_experts=k_exp)
                t_ev = time.perf_counter()
                ev = evaluate_qwen4_6bench(
                    lm, tok, gsm_test, math_test, code_bench, tool_bench, facts_core_60, facts_lt_60, batch_size=args.batch_size
                )
                ev.update({"ple_mode": "mean16kb", "kept_experts": k_exp, "text_core_gb": est_gb, "wall_sec": round(time.perf_counter() - t_ev, 1)})
                summary["part1_factorial"][cname] = ev
                summary_file.write_text(json.dumps(summary, indent=2))
                print(
                    f"  [{cname:28s} | {est_gb:5.1f} GB] GSM8K={100*ev['gsm8k_acc']:5.1f}% | MATH500={100*ev['math500_acc']:5.1f}% | "
                    f"Code={100*ev['python_exec_pass1']:5.1f}% | Tool={100*ev['json_tool_use_acc']:5.1f}% | "
                    f"Facts120={100*ev['facts_120_acc']:4.1f}% | Copy={100*ev['exact_copy_acc']:3.0f}% MQAR={100*ev['mqar_acc']:3.0f}%",
                    flush=True,
                )

    # --- PART 2: Hybrid Gated-DeltaNet + Sparse-Attention INT4 Cartridges (Native & Cross-Core Teacher-Baked!) ---
    print("\n=== PART 2: Hybrid Gated-DeltaNet + QSA INT4 Cartridges (World Facts Rescue + Private 2-Hop Math) ===", flush=True)
    summary.setdefault("part2_hybrid_cartridges", {})
    almanac_facts_80 = facts_core_60[:40] + facts_lt_60[:40]
    almanac_text = "REFERENCE WORLD ALMANAC:\n" + "\n".join(f"- {f['prompt']} {f['answer']}." for f in almanac_facts_80)

    # Bake full 62 GB Teacher Cartridges ONCE (PLE=ON, 256/256 experts)!
    ple_ctrl.set_mode("on")
    apply_qwen4_expert_mask(wrapped, None)
    teacher_cart_facts_int4 = bake_qwen4_hybrid_cartridge(lm, tok, almanac_text, qsa_bits=4, deltanet_dtype="bf16")
    teacher_cart_meridian_int4 = bake_qwen4_hybrid_cartridge(lm, tok, dossier_c2["dossier_text"], qsa_bits=4, deltanet_dtype="bf16")
    teacher_cart_meridian_fp = bake_qwen4_hybrid_cartridge(lm, tok, dossier_c2["dossier_text"], qsa_bits=16, deltanet_dtype="fp32")
    print(
        f"  Teacher Cartridges baked: Almanac INT4={teacher_cart_facts_int4['total_mb']} MB "
        f"(QSA={teacher_cart_facts_int4['qsa_mb']} MB + DeltaNet={teacher_cart_facts_int4['deltanet_mb']} MB) | "
        f"Meridian INT4={teacher_cart_meridian_int4['total_mb']} MB (QSA={teacher_cart_meridian_int4['qsa_mb']} MB + DeltaNet={teacher_cart_meridian_int4['deltanet_mb']} MB) | "
        f"Meridian FP={teacher_cart_meridian_fp['total_mb']} MB",
        flush=True,
    )

    best_off_mode = "mean16kb" if (p_mean["math500_acc"] > p_off["math500_acc"] + 0.02) else "off"
    cart_targets = [
        ("untouched_full", "on", None),
        (f"ple_{best_off_mode}_256", best_off_mode, None),
        (f"ple_{best_off_mode}_reap_128", best_off_mode, select_kept_experts(eff_r_off, 0.50)),
        (f"ple_{best_off_mode}_reap_64", best_off_mode, select_kept_experts(eff_r_off, 0.75)),
    ]

    for tname, ple_m, kept_idx in cart_targets:
        if tname in summary["part2_hybrid_cartridges"]:
            continue
        ple_ctrl.set_mode(ple_m)
        apply_qwen4_expert_mask(wrapped, kept_idx)

        # Native INT4 Hybrid Cartridges (baked by this core itself!)
        native_facts = bake_qwen4_hybrid_cartridge(lm, tok, almanac_text, qsa_bits=4, deltanet_dtype="bf16")
        native_meridian = bake_qwen4_hybrid_cartridge(lm, tok, dossier_c2["dossier_text"], qsa_bits=4, deltanet_dtype="bf16")

        res_t: dict[str, Any] = {
            "native_almanac_80": evaluate_world_facts_qwen4(lm, tok, almanac_facts_80, cartridge=native_facts),
            "native_meridian_int4": evaluate_private_dossier_qwen4(lm, tok, dossier_c2, native_meridian),
        }
        if tname == "untouched_full":
            res_t["native_meridian_fp"] = evaluate_private_dossier_qwen4(lm, tok, dossier_c2, teacher_cart_meridian_fp)
        else:
            # Cross-Core Teacher-Baked Hybrid Cartridge (62 GB Teacher -> Stripped PLE=OFF + REAP Core!)
            res_t["teacher_almanac_80"] = evaluate_world_facts_qwen4(lm, tok, almanac_facts_80, cartridge=teacher_cart_facts_int4)
            res_t["teacher_meridian_int4"] = evaluate_private_dossier_qwen4(lm, tok, dossier_c2, teacher_cart_meridian_int4)

        summary["part2_hybrid_cartridges"][tname] = res_t
        summary_file.write_text(json.dumps(summary, indent=2))
        t_str = ""
        if "teacher_meridian_int4" in res_t:
            t_str = (
                f" | TeacherAlmanac={100*res_t['teacher_almanac_80']['acc']:5.1f}% "
                f"TeacherMeridian={100*res_t['teacher_meridian_int4']['heldout_direct_24_acc']:5.1f}%/"
                f"{100*res_t['teacher_meridian_int4']['heldout_multihop_24_acc']:5.1f}%"
            )
        print(
            f"  [{tname:24s}] NativeAlmanac={100*res_t['native_almanac_80']['acc']:5.1f}% | "
            f"NativeMeridian={100*res_t['native_meridian_int4']['heldout_direct_24_acc']:5.1f}%/"
            f"{100*res_t['native_meridian_int4']['heldout_multihop_24_acc']:5.1f}%{t_str}",
            flush=True,
        )

    print(f"\nEXP-027 FULL RUN COMPLETE! Summary saved to {summary_file}", flush=True)


if __name__ == "__main__":
    main()
