"""EXP-026: RoPE-Composable Multi-Cartridge Attention Memory & Diverse Self-Study Cartridge Audit.

Tests TWO foundational scaling questions unlocked by EXP-024 on `Qwen3-30B-A3B-Instruct-2507-4bit` (MLX Metal):

Part 1 — Composable Multi-Cartridge Attention Memory (3 Independent Domain INT4 Cartridges!):
  Independently bakes 3 completely separate domain INT4 KV Cartridges offline:
    - Cartridge 1: World Reference Almanac (120 held-out world facts, ~1,293 tok, ~42 MB INT4)
    - Cartridge 2: Meridian Labs Project Registry (24 synthetic projects, ~1,193 tok, ~35 MB INT4)
    - Cartridge 3: Helios Bio Clinical & Pricing Catalog (24 synthetic compounds, ~1,150 tok, ~34 MB INT4)
  Compares THREE composition modes on Untouched 30.5B (0%), 50% Stripped Core (9.02 GB), and 75% Stripped Core (~5.0 GB):
    A. `naive_concat`:        Directly concatenate raw post-RoPE INT4 keys (overlapping positions 0..L -> RoPE aliasing!).
    B. `exact_rope_shift`:    NOVEL ZERO-REPREFILL ROPE SHIFT — dequantize K, apply exact constant 2D RoPE group shift
                              R(shift * omega) in ~15 ms across all 48 layers (0 forward passes!), re-quantize to INT4!
                              Tested with BOTH Native-Baked AND Cross-Core Teacher-Baked INT4 Cartridges!
    C. `monolithic_joint`:    Upper-bound ceiling prefilling all 3 documents concatenated in one pass.
  Evaluated simultaneously across ALL 4 disjoint suites inside the composed ~3,600-token bank:
    1. Cartridge 1 World-Facts Rescue (120 facts)
    2. Cartridge 2 Meridian Labs Direct (24) & 2-Hop Math (24)
    3. Cartridge 3 Helios Bio Direct (24)
    4. Cross-Cartridge (C2 + C3) Unseen 2-Hop Math Reasoning (24 questions requiring BOTH independent Cartridges!)

Part 2 — Diverse Bidirectional Self-Study Compressed KV Cartridge (256 slots = ~7.1 MB INT4 vs 35.4 MB Raw!):
  Tests whether fixing EXP-024's three compressed-Cartridge failure modes (contiguous RoPE init 0..255, frozen
  8-token attention sinks, and 216 diverse bidirectional self-study QA pairs trained for 300 steps on the frozen
  50% core) unlocks true generalization to unseen reversed lookups and unseen 2-hop math — or proves that
  zero-training Teacher-Baked RoPE-Composable INT4 Cartridges strictly dominate for exact factual/numeric recall.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import load as mlx_load
from mlx_lm.models.cache import (
    ConcatenateKVCache,
    KVCache,
    QuantizedKVCache,
    save_prompt_cache,
)

from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.exp024_benchmarks import (
    answers_match,
    build_extended_world_knowledge_suite,
    build_private_enterprise_dossier,
    build_world_facts_cartridge_text,
    compute_moe_saliency_criteria,
    extract_final_answer,
    load_math_benchmarks_from_json,
    select_kept_experts,
)
from jepa_lm.exp024_moe_strip_and_cartridges import (
    MATH_SYS,
    _project_logits,
    apply_expert_mask,
    bake_kv_cartridge,
    clone_kv_cache_readonly,
    collect_exact_reap_stats,
    evaluate_private_dossier_suite,
    evaluate_world_facts,
    format_chat_ids,
    greedy_generate_batched,
    greedy_generate_with_cartridge,
    install_maskable_moe_wrappers,
)
from jepa_lm.exp026_multi_cartridge_bench import (
    build_cross_cartridge_multihop_qa,
    build_diverse_bidirectional_self_study_qa,
    build_second_private_dossier,
)


# =============================================================================
# 1. Exact O(1) Constant-Angle RoPE Shift & Multi-Cartridge Composition
# =============================================================================


def shift_rope_keys(
    keys: mx.array,  # (B, n_kv_heads, L, head_dim)
    shift: int,
    rope_theta: float,
    traditional: bool = False,
) -> mx.array:
    """Apply exact constant-angle RoPE group rotation R(shift * omega) to already-rotated keys.

    Because RoPE is a 2-D orthogonal rotation group, R(shift * omega) @ R(t * omega) == R((shift + t) * omega)
    for every token position t simultaneously — zero forward pass, exact machine precision!
    """
    if shift == 0:
        return keys
    orig_dtype = keys.dtype
    kf = keys.astype(mx.float32)
    head_dim = int(kf.shape[-1])
    half = head_dim // 2
    inv_freq = 1.0 / (rope_theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / float(head_dim)))
    angles = float(shift) * inv_freq  # (half,)
    cos_s = mx.cos(angles)
    sin_s = mx.sin(angles)

    if not traditional:
        # Half-split NeoX RoPE (Qwen2 / Qwen3 / Llama standard)
        k1 = kf[..., :half]
        k2 = kf[..., half:]
        out1 = k1 * cos_s - k2 * sin_s
        out2 = k2 * cos_s + k1 * sin_s
        return mx.concatenate([out1, out2], axis=-1).astype(orig_dtype)
    else:
        k1 = kf[..., 0::2]
        k2 = kf[..., 1::2]
        out1 = k1 * cos_s - k2 * sin_s
        out2 = k2 * cos_s + k1 * sin_s
        return mx.stack([out1, out2], axis=-1).reshape(kf.shape).astype(orig_dtype)


def _dequantize_cache_kv(c: Any) -> tuple[mx.array, mx.array]:
    """Extract active BF16 `(keys, values)` of shape `(B, H_kv, offset, D)` from KVCache or QuantizedKVCache."""
    off = int(c.offset)
    if isinstance(c, QuantizedKVCache):
        k_packed = tuple(x[..., :off, :] for x in c.keys)
        v_packed = tuple(x[..., :off, :] for x in c.values)
        k = mx.dequantize(k_packed[0], k_packed[1], k_packed[2], group_size=c.group_size, bits=c.bits)
        v = mx.dequantize(v_packed[0], v_packed[1], v_packed[2], group_size=c.group_size, bits=c.bits)
        return k, v
    return c.keys[..., :off, :], c.values[..., :off, :]


def compose_kv_cartridges(
    cartridges: list[list[Any]],
    rope_theta: float,
    mode: str = "exact_rope_shift",  # "exact_rope_shift" or "naive_concat"
    quantize_bits: int | None = 4,
    group_size: int = 64,
    traditional: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """Compose N independently baked KV Cartridges into one unified KV cache with ZERO forward passes!"""
    assert mode in ("exact_rope_shift", "naive_concat")
    t0 = time.perf_counter()
    n_layers = len(cartridges[0])
    lengths = [int(c[0].offset) for c in cartridges]
    total_len = int(sum(lengths))

    composed: list[Any] = []
    for li in range(n_layers):
        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        cur_shift = 0
        for cart, seg_len in zip(cartridges, lengths):
            k_i, v_i = _dequantize_cache_kv(cart[li])
            if mode == "exact_rope_shift" and cur_shift > 0:
                k_i = shift_rope_keys(k_i, shift=cur_shift, rope_theta=rope_theta, traditional=traditional)
            k_parts.append(k_i)
            v_parts.append(v_i)
            cur_shift += seg_len
        k_cat = mx.concatenate(k_parts, axis=-2)
        v_cat = mx.concatenate(v_parts, axis=-2)

        kc = KVCache()
        kc.keys = k_cat
        kc.values = v_cat
        kc.offset = total_len
        if quantize_bits is not None:
            kc = kc.to_quantized(group_size=group_size, bits=quantize_bits)
        composed.append(kc)

    mx.eval([c.state for c in composed])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    nbytes = int(sum(c.nbytes for c in composed))
    stats = {
        "mode": mode,
        "num_cartridges": len(cartridges),
        "segment_tokens": lengths,
        "total_tokens": total_len,
        "compose_ms": round(dt_ms, 1),
        "final_mb": round(nbytes / 1e6, 2),
        "kv_bits": quantize_bits or 16,
    }
    return composed, stats


# =============================================================================
# 2. Unified 4-Suite Composed Multi-Cartridge Evaluator
# =============================================================================


def evaluate_composed_3cartridge_suite(
    model: nn.Module,
    tokenizer: Any,
    facts_120: list[dict[str, str]],
    dossier_c2: dict[str, Any],
    dossier_c3: dict[str, Any],
    cross_qa_24: list[dict[str, str]],
    cartridge_cache: list[Any] | None,
) -> dict[str, Any]:
    """Evaluate all 4 disjoint tasks simultaneously against a single composed 3-Cartridge KV cache!"""
    # 1. C1 World Facts (120 items)
    c1_res = evaluate_world_facts(model, tokenizer, facts_120, cartridge_cache=cartridge_cache)

    # 2. C2 Meridian Labs Direct (24) & 2-Hop Math (24)
    c2_res = evaluate_private_dossier_suite(model, tokenizer, dossier_c2, cartridge_cache=cartridge_cache)

    # 3. C3 Helios Bio Direct (24)
    c3_ok = 0
    for it in dossier_c3["heldout_direct_qa"]:
        q_ids = tokenizer.encode(f"\nQuestion: {it['question']}\nAnswer:")
        ans = greedy_generate_with_cartridge(model, tokenizer, q_ids, cartridge_cache, max_tokens=24)
        c3_ok += int(it["gold"].strip().lower() in ans.strip().lower())
    c3_direct = round(c3_ok / len(dossier_c3["heldout_direct_qa"]), 4)

    # 4. Cross-Cartridge (C2 + C3) Unseen 2-Hop Math (24)
    cross_ok = 0
    for it in cross_qa_24:
        q_ids = tokenizer.encode(f"\nQuestion: {it['question']}\nStep-by-step calculation and final \\boxed{{}} answer:\n")
        ans = greedy_generate_with_cartridge(model, tokenizer, q_ids, cartridge_cache, max_tokens=256)
        pred = extract_final_answer(ans)
        cross_ok += int(answers_match(pred, it["gold"]))
    cross_acc = round(cross_ok / len(cross_qa_24), 4)

    return {
        "c1_world_facts_120_acc": c1_res["acc"],
        "c2_meridian_direct_24_acc": c2_res["heldout_direct_24_acc"],
        "c2_meridian_2hop_24_acc": c2_res["heldout_multihop_24_acc"],
        "c3_helios_direct_24_acc": c3_direct,
        "cross_c2_c3_2hop_24_acc": cross_acc,
    }


# =============================================================================
# 3. Part 2: Diverse Bidirectional Self-Study Trained 256-Slot Cartridge
# =============================================================================


def train_diverse_self_study_cartridge(
    model: nn.Module,
    tokenizer: Any,
    self_study_qa: list[dict[str, str]],
    full_dossier_cache: list[Any],
    num_slots: int = 256,
    frozen_sink_slots: int = 8,
    steps: int = 300,
    lr: float = 1.5e-2,
    save_path: Path | None = None,
) -> tuple[list[Any], list[Any], list[Any], dict[str, Any]]:
    """Train a compact `num_slots` KV Cartridge with contiguous RoPE init (0..num_slots-1),
    frozen attention-sink prefix (`0..frozen_sink_slots-1`), and 216 diverse bidirectional self-study QAs!
    Returns `(untrained_init_bf16, trained_bf16, trained_int4, stats)`.
    """
    t0 = time.perf_counter()
    n_layers = len(full_dossier_cache)
    corpus_len = int(full_dossier_cache[0].offset)
    eff_slots = min(num_slots, corpus_len)
    sink = min(frozen_sink_slots, eff_slots // 4)

    # Contiguous first `eff_slots` tokens -> EXACT contiguous RoPE positions 0..eff_slots-1 (zero RoPE mismatch!)
    full_k = mx.stack([c.keys[:, :, :eff_slots, :].astype(mx.float32) for c in full_dossier_cache], axis=0)
    full_v = mx.stack([c.values[:, :, :eff_slots, :].astype(mx.float32) for c in full_dossier_cache], axis=0)
    sink_k = full_k[:, :, :, :sink, :]
    sink_v = full_v[:, :, :, :sink, :]
    train_k = full_k[:, :, :, sink:, :]
    train_v = full_v[:, :, :, sink:, :]
    mx.eval(sink_k, sink_v, train_k, train_v)

    untrained_bf16: list[Any] = []
    for li in range(n_layers):
        c = KVCache()
        c.keys = full_k[li].astype(mx.bfloat16)
        c.values = full_v[li].astype(mx.bfloat16)
        c.offset = eff_slots
        untrained_bf16.append(c)

    # Pre-cache teacher top-32 soft targets on all 216 diverse bidirectional QAs using full uncompressed cache!
    qa_samples: list[tuple[mx.array, int, mx.array, mx.array]] = []
    for qa in self_study_qa:
        q_str = f"\nQuestion: {qa['question']}\nAnswer:"
        a_str = f" {qa['answer']}\n"
        q_ids = tokenizer.encode(q_str)
        a_ids = tokenizer.encode(a_str)
        full_ids = mx.array([q_ids + a_ids], dtype=mx.int32)
        q_len = len(q_ids)

        t_cache = clone_kv_cache_readonly(full_dossier_cache)
        t_h = model.model(full_ids, cache=t_cache)[:, q_len - 1 : len(q_ids) + len(a_ids) - 1, :]
        t_logits = _project_logits(model, t_h)[0].astype(mx.float32)
        k_top = 32
        top_idx = mx.argpartition(-t_logits, kth=k_top, axis=-1)[:, :k_top]
        top_vals = mx.take_along_axis(t_logits, top_idx, axis=-1)
        top_probs = mx.softmax(top_vals, axis=-1)
        mx.eval(top_idx, top_probs)
        qa_samples.append((full_ids, q_len, top_idx, top_probs))
        del t_cache

    model.freeze()

    def loss_fn(tk: mx.array, tv: mx.array, full_ids: mx.array, q_len: int, top_idx: mx.array, top_probs: mx.array) -> mx.array:
        cat_k = mx.concatenate([sink_k, tk], axis=-2)
        cat_v = mx.concatenate([sink_v, tv], axis=-2)
        caches = []
        for li in range(n_layers):
            c = ConcatenateKVCache()
            c.keys = cat_k[li].astype(mx.bfloat16)
            c.values = cat_v[li].astype(mx.bfloat16)
            c.offset = eff_slots
            caches.append(c)
        t_tot = full_ids.shape[1]
        h_ans = model.model(full_ids, cache=caches)[:, q_len - 1 : t_tot - 1, :]
        sl = _project_logits(model, h_ans)[0].astype(mx.float32)
        tgt = full_ids[0, q_len:t_tot]

        lse = mx.logsumexp(sl, axis=-1, keepdims=True)
        logp_all = sl - lse
        ce = -mx.take_along_axis(logp_all, tgt[:, None], axis=-1).mean()
        stu_top_logp = mx.take_along_axis(logp_all, top_idx, axis=-1)
        kl = mx.sum(top_probs * (mx.log(mx.maximum(top_probs, 1e-8)) - stu_top_logp), axis=-1).mean()
        return 0.4 * ce + 0.6 * kl

    val_and_grad = mx.value_and_grad(loss_fn, argnums=(0, 1))
    opt = optim.AdamW(learning_rate=optim.cosine_decay(lr, steps, lr * 0.05), weight_decay=0.0)
    params = {"k": train_k, "v": train_v}

    rng = np.random.default_rng(123)
    n_qa = len(qa_samples)
    losses_log: list[float] = []
    grad_accum = 4

    for step in range(steps):
        gk_acc = mx.zeros_like(params["k"])
        gv_acc = mx.zeros_like(params["v"])
        step_loss = 0.0
        idxs = rng.choice(n_qa, size=grad_accum, replace=False)
        for idx in idxs:
            f_ids, q_len, t_idx, t_p = qa_samples[int(idx)]
            lval, (gk, gv) = val_and_grad(params["k"], params["v"], f_ids, q_len, t_idx, t_p)
            gk_acc = gk_acc + gk / float(grad_accum)
            gv_acc = gv_acc + gv / float(grad_accum)
            step_loss += float(lval.item()) / float(grad_accum)
        gnorm = mx.sqrt(mx.sum(gk_acc * gk_acc) + mx.sum(gv_acc * gv_acc))
        clip = mx.minimum(1.0, 1.0 / mx.maximum(gnorm, 1e-6))
        params = opt.apply_gradients({"k": gk_acc * clip, "v": gv_acc * clip}, params)
        mx.eval(params, opt.state)
        losses_log.append(step_loss)
        if (step + 1) % 50 == 0 or step == 0:
            print(f"    [Diverse Self-Study {eff_slots}-Slot step {step+1:3d}/{steps}] loss={step_loss:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    final_k = mx.concatenate([sink_k, params["k"]], axis=-2)
    final_v = mx.concatenate([sink_v, params["v"]], axis=-2)
    trained_bf16: list[Any] = []
    for li in range(n_layers):
        c = KVCache()
        c.keys = final_k[li].astype(mx.bfloat16)
        c.values = final_v[li].astype(mx.bfloat16)
        c.offset = eff_slots
        trained_bf16.append(c)
    mx.eval([c.state for c in trained_bf16])
    bf16_bytes = int(sum(c.nbytes for c in trained_bf16))

    trained_int4 = [c.to_quantized(group_size=64, bits=4) for c in trained_bf16]
    mx.eval([c.state for c in trained_int4])
    int4_bytes = int(sum(c.nbytes for c in trained_int4))

    if save_path is not None:
        save_prompt_cache(str(save_path), trained_int4, metadata={"slots": str(eff_slots), "bits": "4", "self_study": "diverse_216"})

    stats = {
        "corpus_tokens": corpus_len,
        "cartridge_slots": eff_slots,
        "frozen_sink_slots": sink,
        "train_qa_pairs": n_qa,
        "steps": steps,
        "token_compression": round(corpus_len / max(eff_slots, 1), 2),
        "bf16_mb": round(bf16_bytes / 1e6, 2),
        "int4_mb": round(int4_bytes / 1e6, 2),
        "init_loss": round(losses_log[0], 4),
        "final_loss": round(float(np.mean(losses_log[-15:])), 4),
        "train_sec": round(time.perf_counter() - t0, 1),
    }
    return untrained_bf16, trained_bf16, trained_int4, stats


# =============================================================================
# Main EXP-026 Runner
# =============================================================================


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-026: RoPE-Composable Multi-Cartridge Attention Memory + Diverse Self-Study Audit.")
    p.add_argument("--model-path", type=str, required=True)
    p.add_argument("--math-cache-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--self-study-slots", type=int, default=256)
    p.add_argument("--self-study-steps", type=int, default=300)
    args = p.parse_args()

    t0 = time.perf_counter()
    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / "exp026_summary.json"
    reap_cache_file = out_path / "reap_reasoning_scores.npz"

    print(f"EXP-026 Loading Qwen3-30B-A3B-4bit from {args.model_path}...", flush=True)
    model, tokenizer = mlx_load(args.model_path)
    wrapped_layers = install_maskable_moe_wrappers(model)
    rope_theta = float(model.args.rope_theta)
    print(f"Loaded {len(wrapped_layers)} MoE layers (rope_theta={rope_theta})", flush=True)

    # Datasets
    cal_trivia_60, facts_core_60, facts_lt_60, cal_enc_40 = build_extended_world_knowledge_suite()
    facts_120 = facts_core_60 + facts_lt_60
    almanac_text = build_world_facts_cartridge_text(facts_120)
    dossier_c2 = build_private_enterprise_dossier()
    dossier_c3 = build_second_private_dossier()
    cross_qa_24 = build_cross_cartridge_multihop_qa()
    joint_text = almanac_text + "\n" + dossier_c2["dossier_text"] + "\n" + dossier_c3["dossier_text"]

    summary: dict[str, Any] = {
        "rope_theta": rope_theta,
        "part1_composable_cartridges": {},
        "part2_diverse_self_study": {},
    }

    # 1. Bake 3 Independent Teacher INT4 Cartridges + Monolithic Teacher Ceiling ONCE on Untouched 30.5B!
    print("\n=== Step 1: Baking 3 Independent Teacher INT4 Cartridges (Untouched 30.5B) ===", flush=True)
    t_c1, t_c1_st = bake_kv_cartridge(model, tokenizer, almanac_text, save_path=out_path / "teacher_c1_facts_int4.safetensors", quantize_bits=4)
    t_c2, t_c2_st = bake_kv_cartridge(model, tokenizer, dossier_c2["dossier_text"], save_path=out_path / "teacher_c2_meridian_int4.safetensors", quantize_bits=4)
    t_c3, t_c3_st = bake_kv_cartridge(model, tokenizer, dossier_c3["dossier_text"], save_path=out_path / "teacher_c3_helios_int4.safetensors", quantize_bits=4)
    t_joint, t_joint_st = bake_kv_cartridge(model, tokenizer, joint_text, quantize_bits=4)

    t_comp_naive, t_naive_st = compose_kv_cartridges([t_c1, t_c2, t_c3], rope_theta=rope_theta, mode="naive_concat", quantize_bits=4)
    t_comp_rope, t_rope_st = compose_kv_cartridges([t_c1, t_c2, t_c3], rope_theta=rope_theta, mode="exact_rope_shift", quantize_bits=4)
    print(
        f"  Teacher 3-Cartridge Composition: segments={t_rope_st['segment_tokens']} total={t_rope_st['total_tokens']} tok "
        f"| {t_rope_st['final_mb']} MB INT4 | exact RoPE shift time = {t_rope_st['compose_ms']} ms!",
        flush=True,
    )

    print("\n=== Step 2: Evaluating Untouched 30.5B Teacher (0%) Across Composition Modes ===", flush=True)
    ev_t_joint = evaluate_composed_3cartridge_suite(model, tokenizer, facts_120, dossier_c2, dossier_c3, cross_qa_24, t_joint)
    ev_t_naive = evaluate_composed_3cartridge_suite(model, tokenizer, facts_120, dossier_c2, dossier_c3, cross_qa_24, t_comp_naive)
    ev_t_rope = evaluate_composed_3cartridge_suite(model, tokenizer, facts_120, dossier_c2, dossier_c3, cross_qa_24, t_comp_rope)
    summary["part1_composable_cartridges"]["teacher_0pct"] = {
        "monolithic_joint_int4": {**t_joint_st, **ev_t_joint},
        "naive_concat_int4": {**t_naive_st, **ev_t_naive},
        "exact_rope_shift_int4": {**t_rope_st, **ev_t_rope},
    }
    for name, ev in (("Monolithic Joint", ev_t_joint), ("Naive Concat    ", ev_t_naive), ("Exact RoPE Shift", ev_t_rope)):
        print(
            f"  [Teacher 0% | {name}] C1_Facts={100*ev['c1_world_facts_120_acc']:5.1f}% | "
            f"C2_Dir={100*ev['c2_meridian_direct_24_acc']:5.1f}% C2_2Hop={100*ev['c2_meridian_2hop_24_acc']:5.1f}% | "
            f"C3_Dir={100*ev['c3_helios_direct_24_acc']:5.1f}% | Cross(C2+C3)_2Hop={100*ev['cross_c2_c3_2hop_24_acc']:5.1f}%",
            flush=True,
        )
    del t_joint
    mx.clear_cache()
    summary_file.write_text(json.dumps(summary, indent=2))

    # 2. Compute or Load Exact REAP Reasoning Scores (cached to disk for instant future reuse!)
    if reap_cache_file.exists():
        print(f"\nLoading cached REAP reasoning scores from {reap_cache_file}...", flush=True)
        d_npz = np.load(reap_cache_file)
        r_reap, r_freq = d_npz["r_reap"], d_npz["r_freq"]
    else:
        print("\n=== Step 3: Collecting Exact REAP Reasoning Expert Saliency (caching to .npz) ===", flush=True)
        gsm_train_cal, _, _ = load_math_benchmarks_from_json(args.math_cache_dir, gsm_train_limit=30, gsm_test_limit=1, math_limit=1)
        cal_prompts = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in gsm_train_cal]
        cal_gens, _ = greedy_generate_batched(model, tokenizer, cal_prompts, max_tokens=384, batch_size=16)
        reason_texts = [f"Problem: {p['question']}\nSolution:\n{g}" for p, g in zip(gsm_train_cal, cal_gens)]
        bench_cal = build_full_synthetic_bench(seed=99)
        for it in bench_cal["prosqa_d4"][:20] + bench_cal["flipflop"][:20]:
            reason_texts.append(it["prompt"] + it["choices"][it["gold_index"]])
        r_reap, r_freq = collect_exact_reap_stats(model, wrapped_layers, tokenizer, reason_texts)
        np.savez(reap_cache_file, r_reap=r_reap, r_freq=r_freq)
        print(f"  Saved REAP reasoning scores -> {reap_cache_file}", flush=True)

    dummy_t = np.ones_like(r_reap)
    reap_reason_scores = compute_moe_saliency_criteria(r_reap, r_freq, dummy_t, dummy_t)["reap_reasoning"]

    # 3. Evaluate Composable 3-Cartridge Attention Memory on BOTH 50% (9.02 GB) AND 75% (~5.0 GB) Stripped Cores!
    for ratio, tag in ((0.50, "stripped_50pct_9gb"), (0.75, "stripped_75pct_5gb")):
        kept = select_kept_experts(reap_reason_scores, prune_ratio=ratio, min_keep=8)
        apply_expert_mask(wrapped_layers, kept)
        print(f"\n=== Step 4: Composable 3-Cartridge Memory on [{tag}] ({kept.shape[1]}/128 experts, ZERO Retraining!) ===", flush=True)

        # Bake Native Cartridges on stripped core
        n_c1, _ = bake_kv_cartridge(model, tokenizer, almanac_text, quantize_bits=4)
        n_c2_bf16, _ = bake_kv_cartridge(model, tokenizer, dossier_c2["dossier_text"], quantize_bits=None)
        n_c2 = [c.to_quantized(group_size=64, bits=4) for c in n_c2_bf16]
        mx.eval([c.state for c in n_c2])
        n_c3, _ = bake_kv_cartridge(model, tokenizer, dossier_c3["dossier_text"], quantize_bits=4)
        n_joint, n_joint_st = bake_kv_cartridge(model, tokenizer, joint_text, quantize_bits=4)

        n_comp_naive, n_naive_st = compose_kv_cartridges([n_c1, n_c2, n_c3], rope_theta=rope_theta, mode="naive_concat", quantize_bits=4)
        n_comp_rope, n_rope_st = compose_kv_cartridges([n_c1, n_c2, n_c3], rope_theta=rope_theta, mode="exact_rope_shift", quantize_bits=4)

        ev_bare = evaluate_composed_3cartridge_suite(model, tokenizer, facts_120, dossier_c2, dossier_c3, cross_qa_24, None)
        ev_n_joint = evaluate_composed_3cartridge_suite(model, tokenizer, facts_120, dossier_c2, dossier_c3, cross_qa_24, n_joint)
        ev_n_naive = evaluate_composed_3cartridge_suite(model, tokenizer, facts_120, dossier_c2, dossier_c3, cross_qa_24, n_comp_naive)
        ev_n_rope = evaluate_composed_3cartridge_suite(model, tokenizer, facts_120, dossier_c2, dossier_c3, cross_qa_24, n_comp_rope)
        ev_t_naive_on_s = evaluate_composed_3cartridge_suite(model, tokenizer, facts_120, dossier_c2, dossier_c3, cross_qa_24, t_comp_naive)
        ev_t_rope_on_s = evaluate_composed_3cartridge_suite(model, tokenizer, facts_120, dossier_c2, dossier_c3, cross_qa_24, t_comp_rope)

        summary["part1_composable_cartridges"][tag] = {
            "bare_no_cartridge": ev_bare,
            "native_monolithic_joint_int4": {**n_joint_st, **ev_n_joint},
            "native_naive_concat_int4": {**n_naive_st, **ev_n_naive},
            "native_exact_rope_shift_int4": {**n_rope_st, **ev_n_rope},
            "teacher_naive_concat_int4": {**t_naive_st, **ev_t_naive_on_s},
            "teacher_exact_rope_shift_int4": {**t_rope_st, **ev_t_rope_on_s},
        }
        for label, ev in (
            ("Bare (No Cart)       ", ev_bare),
            ("Native Joint Ceiling ", ev_n_joint),
            ("Native Naive Concat  ", ev_n_naive),
            ("Native RoPE Shift    ", ev_n_rope),
            ("Teacher Naive Concat ", ev_t_naive_on_s),
            ("Teacher RoPE Shift   ", ev_t_rope_on_s),
        ):
            print(
                f"  [{tag} | {label}] C1_Facts={100*ev['c1_world_facts_120_acc']:5.1f}% | "
                f"C2_Dir={100*ev['c2_meridian_direct_24_acc']:5.1f}% C2_2Hop={100*ev['c2_meridian_2hop_24_acc']:5.1f}% | "
                f"C3_Dir={100*ev['c3_helios_direct_24_acc']:5.1f}% | Cross(C2+C3)_2Hop={100*ev['cross_c2_c3_2hop_24_acc']:5.1f}%",
                flush=True,
            )

        # 4. Part 2: Diverse Bidirectional Self-Study Trained 256-Slot Cartridge on FROZEN 50% (9.02 GB) Core!
        if ratio == 0.50 and args.self_study_steps > 0:
            print(
                f"\n=== Part 2: Diverse Bidirectional Self-Study {args.self_study_slots}-Slot Cartridge on FROZEN 50% (9.02 GB) Core ===",
                flush=True,
            )
            diverse_qa = build_diverse_bidirectional_self_study_qa()
            untr_bf16, tr_bf16, tr_int4, tr_stats = train_diverse_self_study_cartridge(
                model,
                tokenizer,
                self_study_qa=diverse_qa,
                full_dossier_cache=n_c2_bf16,
                num_slots=args.self_study_slots,
                frozen_sink_slots=8,
                steps=args.self_study_steps,
                lr=1.5e-2,
                save_path=out_path / f"trained_diverse_self_study_{args.self_study_slots}slots_int4.safetensors",
            )
            ev_untr = evaluate_private_dossier_suite(model, tokenizer, dossier_c2, untr_bf16)
            ev_tr_bf16 = evaluate_private_dossier_suite(model, tokenizer, dossier_c2, tr_bf16)
            ev_tr_int4 = evaluate_private_dossier_suite(model, tokenizer, dossier_c2, tr_int4)
            # Also evaluate single-cartridge native & teacher INT4 baselines on C2 for exact side-by-side comparison
            ev_single_nat = evaluate_private_dossier_suite(model, tokenizer, dossier_c2, n_c2)
            ev_single_tch = evaluate_private_dossier_suite(model, tokenizer, dossier_c2, t_c2)
            summary["part2_diverse_self_study"]["stripped_50pct_9gb"] = {
                **tr_stats,
                "untrained_init_eval": ev_untr,
                "trained_bf16_eval": ev_tr_bf16,
                "trained_int4_eval": ev_tr_int4,
                "ref_native_full_int4": {**ev_single_nat, "mb": round(sum(c.nbytes for c in n_c2) / 1e6, 2)},
                "ref_teacher_full_int4": {**ev_single_tch, "mb": t_c2_st["final_mb"]},
            }
            print(
                f"  [Self-Study {tr_stats['cartridge_slots']}-Slot ({tr_stats['token_compression']}x shorter, {tr_stats['int4_mb']}MB INT4)] "
                f"Untrained: Dir={100*ev_untr['heldout_direct_24_acc']:.1f}% 2Hop={100*ev_untr['heldout_multihop_24_acc']:.1f}% | "
                f"Trained BF16: Dir={100*ev_tr_bf16['heldout_direct_24_acc']:.1f}% 2Hop={100*ev_tr_bf16['heldout_multihop_24_acc']:.1f}% | "
                f"Trained INT4: Dir={100*ev_tr_int4['heldout_direct_24_acc']:.1f}% 2Hop={100*ev_tr_int4['heldout_multihop_24_acc']:.1f}% | "
                f"Ref Teacher Full INT4 ({t_c2_st['final_mb']}MB): Dir={100*ev_single_tch['heldout_direct_24_acc']:.1f}% 2Hop={100*ev_single_tch['heldout_multihop_24_acc']:.1f}%",
                flush=True,
            )
            del untr_bf16, tr_bf16, tr_int4

        del n_c1, n_c2_bf16, n_c2, n_c3, n_joint, n_comp_naive, n_comp_rope
        mx.clear_cache()
        gc.collect()
        summary_file.write_text(json.dumps(summary, indent=2))

    summary["wall_clock_sec"] = round(time.perf_counter() - t0, 1)
    summary_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-026 summary -> {summary_file} ({summary['wall_clock_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
