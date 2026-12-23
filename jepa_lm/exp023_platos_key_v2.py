"""EXP-023 Part 2 (v2): Full-Rank Plato's Key Audit — Subject-Entity Key Swap vs. Late-Layer Value Rescue.

Fixes two methodological bugs caught during the initial Part 2 sweep (where even the untouched 0%->0%
self-swap ceiling scored 0.0% at L04..L20 and 5.0% at L24):
  1. Exact Token Position: Stanford Hazy Research's Plato's Key extracts & patches at the **last token of
     the subject entity** (e.g., `"France"` -> `"Germany"`), NOT `" is"`. Patching `" is"` at early/mid
     layers gets overwritten when layers L+1..27 attend back to the unpatched `"Germany"` token!
  2. Full-Rank Procrustes (`N_cal >= 2,500 > D = 1,536`) + exact norm-preserving scale `s = ||Z_B||_F / ||Z_A||_F`:
     Eliminates the 1,076-D null-space scrambling caused by fitting a 1536x1536 SVD on N=460 samples!
  3. Residual-Preserving 256-D (`512 bytes/fact`) Subspace Plato's Key:
     Replaces ONLY the 256-D rotated Platonic subspace inside layer L while preserving the recipient's
     native 1,280-D orthogonal complement (syntax, positional features, outlier norm channels).

Directly contrasts BOTH mechanistic tracks across layers L=0..27 on untouched 0% AND our stripped
Reasoning Cores (`20% contrastive_strip`, `35% rac_reasoning`, `35% contrastive_strip`, `50% contrastive_strip`):
  - Track A (Subject-Entity Key at `"France"` -> `"Germany"`): Tests true Plato's Key entity transfer.
    Hypothesis: works strongly on Untouched 0%, degrades on Knowledge-Stripped cores whose downstream
    factual lookup MLPs were physically deleted!
  - Track B (Post-Lookup Value Key at final token `" is"` in late layers L18..L27): Tests whether
    injecting a rotated post-lookup Platonic vector (Full & 256-D = 512 B/fact) bypasses the deleted
    knowledge MLPs completely and rescues forgotten facts with ZERO retraining!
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

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.exp023_strip_and_platos_key import (
    _first_answer_token_id,
    build_factual_knowledge_suite,
    build_pruned_model_copy,
    collect_mlp_neuron_importance,
    evaluate_factual_suite,
    forward_with_intervention,
    generate_greedy_batched,
    load_general_anchor_prompts,
)
from jepa_lm.lr_jepa_planner import build_chat_prompt, load_gsm8k
from jepa_lm.qwen2 import Qwen2ForCausalLM, _rope_cos_sin
from jepa_lm.train_bakeoff import select_device


def subject_last_token_pos(tokenizer: Tokenizer, prompt: str) -> int:
    """Return exact token index of the last token of the subject entity in `... <entity> is` prompts."""
    assert prompt.endswith(" is"), f"Expected prompt ending in ' is', got: {prompt!r}"
    subj_prefix = prompt[:-3]
    subj_ids = tokenizer.encode(subj_prefix).ids
    full_ids = tokenizer.encode(prompt).ids
    # Verify exact prefix tokenization alignment
    if len(full_ids) > len(subj_ids) and full_ids[: len(subj_ids)] == subj_ids:
        return len(subj_ids) - 1
    return max(0, len(full_ids) - 2)


def fit_fullrank_procrustes_and_subspace(
    z_donor: torch.Tensor,  # (N, D) float32, N >= D!
    z_recip: torch.Tensor,  # (N, D) float32
    subspace_ranks: tuple[int, ...] = (64, 256),
) -> dict[str, Any]:
    """Fit exact Stanford Hazy Research Orthogonal Procrustes + uniform Frobenius scale + low-rank PCA bases."""
    xf = z_donor.float()
    yf = z_recip.float()
    mu_x = xf.mean(dim=0, keepdim=True)
    mu_y = yf.mean(dim=0, keepdim=True)
    xc = xf - mu_x
    yc = yf - mu_y

    # Exact closed-form Orthogonal Procrustes R = U V^T minimizing ||s * Xc R - Yc||_F
    u, _, vt = torch.linalg.svd(xc.t() @ yc, full_matrices=False)
    r_mat = u @ vt  # (D, D) orthogonal
    # Exact HazyResearch norm-preserving global scale s = ||Yc||_F / ||Xc||_F
    scale = float(yc.norm() / xc.norm().clamp_min(1e-8))

    # Shared donor PCA bases V_r (D, r) and aligned recipient bases U_B = V_r^T R (r, D) with orthonormal rows!
    _, _, vt_pca = torch.linalg.svd(xc, full_matrices=False)
    subspaces: dict[int, dict[str, torch.Tensor]] = {}
    for r in subspace_ranks:
        r_eff = min(r, vt_pca.shape[0])
        v_r = vt_pca[:r_eff, :].t().contiguous()  # (D, r)
        u_b = (v_r.t() @ r_mat).contiguous()  # (r, D), rows are orthonormal!
        subspaces[r] = {"v_r": v_r, "u_b": u_b}

    # Diagnostic R^2 / cosine quality on calibration set
    y_pred = mu_y + scale * (xc @ r_mat)
    cos_fit = float(F.cosine_similarity(y_pred, yf, dim=-1).mean().item())
    return {
        "mu_x": mu_x,
        "mu_y": mu_y,
        "R": r_mat,
        "scale": scale,
        "subspaces": subspaces,
        "cal_n": int(xf.shape[0]),
        "cal_cos": round(cos_fit, 4),
    }


def map_full_procrustes(z_donor: torch.Tensor, pmap: dict[str, Any]) -> torch.Tensor:
    return pmap["mu_y"] + float(pmap["scale"]) * ((z_donor.float() - pmap["mu_x"]) @ pmap["R"])


def map_subspace_inject(
    z_donor: torch.Tensor,  # (1, D) or (N, D)
    z_recip_native: torch.Tensor,  # (1, D) or (N, D)
    pmap: dict[str, Any],
    rank: int,
) -> torch.Tensor:
    """Residual-preserving r-D Platonic Key injection:
    Replaces ONLY the r-D rotated Platonic subspace using `2 * r` bytes/fact (fp16), while keeping
    100% of the recipient's native (D - r)-D orthogonal complement (syntax, norm/outlier channels)!
    """
    sub = pmap["subspaces"][rank]
    v_r = sub["v_r"]  # (D, r)
    u_b = sub["u_b"]  # (r, D)
    # 1. Compact r-D key stored on SSD (e.g., 256 fp16 = 512 bytes/fact!)
    c_donor = (z_donor.float() - pmap["mu_x"]) @ v_r  # (N, r)
    donor_proj_in_recip = float(pmap["scale"]) * (c_donor @ u_b)  # (N, D) inside U_B

    # 2. Keep recipient's native component orthogonal to U_B!
    yc_recip = z_recip_native.float() - pmap["mu_y"]
    recip_proj_in_ub = (yc_recip @ u_b.t()) @ u_b
    recip_orth = yc_recip - recip_proj_in_ub
    return pmap["mu_y"] + recip_orth + donor_proj_in_recip


@torch.no_grad()
def collect_dense_token_states(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    anchor_prompts: list[str],
    fact_cal: list[dict[str, str]],
    layers: list[int],
    device: torch.device,
    target_tokens: int = 2600,
    tokens_per_anchor: int = 8,
) -> dict[int, torch.Tensor]:
    """Collect `N >= 2,600` diverse hidden states (full-rank > D=1536!) across anchor tokens + cal fact tokens."""
    layer_set = set(layers)
    buckets: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    collected = 0

    def _run_and_sample(ids: list[int], sample_positions: list[int]) -> None:
        nonlocal collected
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        positions = torch.arange(0, len(ids), device=device)
        x = model.embed_tokens(inp)
        cos, sin = _rope_cos_sin(positions, model.cfg.head_dim, model.cfg.rope_theta, x.dtype)
        pos_t = torch.tensor(sample_positions, dtype=torch.long, device=device)
        for li, layer in enumerate(model.layers):
            x, _ = layer(x, cos, sin, past_kv=None)
            if li in layer_set:
                buckets[li].append(x[0, pos_t, :].detach().float().cpu().clone())
        collected += len(sample_positions)

    # 1. Include BOTH subject_last_pos and final_pos for all 60 calibration facts (120 exact in-domain vectors)
    for it in fact_cal:
        ids = tokenizer.encode(it["prompt"]).ids
        s_pos = subject_last_token_pos(tokenizer, it["prompt"])
        f_pos = len(ids) - 1
        pick = sorted(set([s_pos, f_pos]))
        _run_and_sample(ids, pick)

    # 2. Sample evenly spaced positions from diverse HellaSwag anchor sentences until N >= target_tokens
    for pr in anchor_prompts:
        if collected >= target_tokens:
            break
        ids = tokenizer.encode(pr).ids[:80]
        if len(ids) < 6:
            continue
        k = min(tokens_per_anchor, len(ids) - 2)
        picks = np.linspace(2, len(ids) - 1, num=k, dtype=int).tolist()
        picks = sorted(set(picks))
        _run_and_sample(ids, picks)

    return {l: torch.cat(buckets[l], dim=0) for l in layers}


@torch.no_grad()
def collect_fact_position_states(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    items: list[dict[str, str]],
    layers: list[int],
    pos_mode: str,  # "subject_last" or "final_token"
    device: torch.device,
) -> dict[int, torch.Tensor]:
    """Capture hidden state at exact `subject_last` OR `final_token` for every fact item."""
    layer_set = set(layers)
    buckets: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    for it in items:
        ids = tokenizer.encode(it["prompt"]).ids
        pos = subject_last_token_pos(tokenizer, it["prompt"]) if pos_mode == "subject_last" else (len(ids) - 1)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        positions = torch.arange(0, len(ids), device=device)
        x = model.embed_tokens(inp)
        cos, sin = _rope_cos_sin(positions, model.cfg.head_dim, model.cfg.rope_theta, x.dtype)
        for li, layer in enumerate(model.layers):
            x, _ = layer(x, cos, sin, past_kv=None)
            if li in layer_set:
                buckets[li].append(x[0, pos, :].detach().float().cpu().clone())
    return {l: torch.stack(buckets[l], dim=0) for l in layers}


def _build_within_relation_swaps(items: list[dict[str, str]]) -> list[tuple[int, int]]:
    swaps: list[tuple[int, int]] = []
    by_rel: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        by_rel.setdefault(it["rel"], []).append(i)
    for idxs in by_rel.values():
        m = len(idxs)
        for p, i in enumerate(idxs):
            swaps.append((i, idxs[(p + 1) % m]))
    return swaps


@torch.no_grad()
def eval_identity_localization_curve(
    base_model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    fact_test: list[dict[str, str]],
    device: torch.device,
) -> dict[str, Any]:
    """Zero-rotation (R=I) self-swap curve across L0..L27 for BOTH `subject_last` and `final_token`!"""
    subj_layers = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
    final_layers = [14, 16, 18, 20, 22, 24, 25, 26, 27]
    swaps = _build_within_relation_swaps(fact_test)
    p_ids_list = [tokenizer.encode(it["prompt"]).ids for it in fact_test]
    s_pos_list = [subject_last_token_pos(tokenizer, it["prompt"]) for it in fact_test]
    tgt_ids = [_first_answer_token_id(tokenizer, it["prompt"], it["answer"]) for it in fact_test]

    out: dict[str, Any] = {"subject_last": {}, "final_token": {}}

    # Track A: Subject-last identity swap
    subj_states = collect_fact_position_states(base_model, tokenizer, fact_test, subj_layers, "subject_last", device)
    print("\n=== Ceiling Sanity Check (R=I, 0%->0%): Subject-Last Token Swap (`France` -> `Germany`) ===", flush=True)
    for l_idx in subj_layers:
        hits = 0
        for i, j in swaps:
            inp = torch.tensor([p_ids_list[j]], dtype=torch.long, device=device)
            logits, _ = forward_with_intervention(
                base_model, inp, patch_layer=l_idx, patch_pos=s_pos_list[j], patch_vec=subj_states[l_idx][i : i + 1]
            )
            hits += int(int(logits[0, -1, :].argmax().item()) == tgt_ids[i])
        acc = round(hits / len(swaps), 4)
        out["subject_last"][str(l_idx)] = acc
        print(f"  L{l_idx:02d} (subject_last R=I): fact_swap_acc = {100*acc:.1f}% ({hits}/{len(swaps)})", flush=True)

    # Track B: Final-token identity swap
    final_states = collect_fact_position_states(base_model, tokenizer, fact_test, final_layers, "final_token", device)
    print("\n=== Ceiling Sanity Check (R=I, 0%->0%): Final Token Swap (` is`) ===", flush=True)
    for l_idx in final_layers:
        hits = 0
        for i, j in swaps:
            inp = torch.tensor([p_ids_list[j]], dtype=torch.long, device=device)
            logits, _ = forward_with_intervention(
                base_model, inp, patch_layer=l_idx, patch_pos=len(p_ids_list[j]) - 1, patch_vec=final_states[l_idx][i : i + 1]
            )
            hits += int(int(logits[0, -1, :].argmax().item()) == tgt_ids[i])
        acc = round(hits / len(swaps), 4)
        out["final_token"][str(l_idx)] = acc
        print(f"  L{l_idx:02d} (final_token  R=I): fact_swap_acc = {100*acc:.1f}% ({hits}/{len(swaps)})", flush=True)

    return out


@torch.no_grad()
def eval_procrustes_transfer_and_rescue(
    donor_model: Qwen2ForCausalLM,
    recip_model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    donor_cal_states: dict[int, torch.Tensor],
    donor_test_subj: dict[int, torch.Tensor],
    donor_test_final: dict[int, torch.Tensor],
    anchor_prompts: list[str],
    fact_cal: list[dict[str, str]],
    fact_test: list[dict[str, str]],
    recip_base_correct: list[bool],
    subj_layers: list[int],
    final_layers: list[int],
    device: torch.device,
    label: str,
) -> dict[str, Any]:
    """Run FULL-RANK Procrustes + 256-D (512 B/fact) & 64-D (128 B/fact) Subspace Injection on BOTH tracks!"""
    all_layers = sorted(set(subj_layers + final_layers))
    recip_cal = collect_dense_token_states(recip_model, tokenizer, anchor_prompts, fact_cal, all_layers, device)
    recip_test_subj = collect_fact_position_states(recip_model, tokenizer, fact_test, subj_layers, "subject_last", device)
    recip_test_final = collect_fact_position_states(recip_model, tokenizer, fact_test, final_layers, "final_token", device)

    swaps = _build_within_relation_swaps(fact_test)
    p_ids_list = [tokenizer.encode(it["prompt"]).ids for it in fact_test]
    s_pos_list = [subject_last_token_pos(tokenizer, it["prompt"]) for it in fact_test]
    tgt_ids = [_first_answer_token_id(tokenizer, it["prompt"], it["answer"]) for it in fact_test]
    forgotten = [i for i, ok in enumerate(recip_base_correct) if not ok]

    pmaps = {l: fit_fullrank_procrustes_and_subspace(donor_cal_states[l], recip_cal[l], subspace_ranks=(64, 256)) for l in all_layers}

    results: dict[str, Any] = {"subject_last": {}, "final_token": {}}
    print(f"\n=== Plato's Key v2 Full-Rank Transfer & Rescue -> [{label}] (N_cal={pmaps[all_layers[0]]['cal_n']}, forgotten={len(forgotten)}/60) ===", flush=True)

    for track_name, track_layers, d_test, r_test in (
        ("subject_last", subj_layers, donor_test_subj, recip_test_subj),
        ("final_token", final_layers, donor_test_final, recip_test_final),
    ):
        print(f"  -- Track: {track_name} --", flush=True)
        for l_idx in track_layers:
            pmap = pmaps[l_idx]
            mapped_full = map_full_procrustes(d_test[l_idx], pmap)
            entry: dict[str, Any] = {"cal_cos": pmap["cal_cos"], "scale": round(pmap["scale"], 4)}

            for mode in ("full_procrustes", "subspace_256d_512B", "subspace_64d_128B"):
                swap_hits = 0
                for i, j in swaps:
                    pos_j = s_pos_list[j] if track_name == "subject_last" else (len(p_ids_list[j]) - 1)
                    if mode == "full_procrustes":
                        vec = mapped_full[i : i + 1]
                    else:
                        rk = 256 if "256" in mode else 64
                        vec = map_subspace_inject(d_test[l_idx][i : i + 1], r_test[l_idx][j : j + 1], pmap, rank=rk)
                    inp = torch.tensor([p_ids_list[j]], dtype=torch.long, device=device)
                    lo, _ = forward_with_intervention(recip_model, inp, patch_layer=l_idx, patch_pos=pos_j, patch_vec=vec)
                    swap_hits += int(int(lo[0, -1, :].argmax().item()) == tgt_ids[i])

                all_hits = 0
                rescued = 0
                nlls: list[float] = []
                for i in range(len(fact_test)):
                    pos_i = s_pos_list[i] if track_name == "subject_last" else (len(p_ids_list[i]) - 1)
                    if mode == "full_procrustes":
                        vec = mapped_full[i : i + 1]
                    else:
                        rk = 256 if "256" in mode else 64
                        vec = map_subspace_inject(d_test[l_idx][i : i + 1], r_test[l_idx][i : i + 1], pmap, rank=rk)
                    inp = torch.tensor([p_ids_list[i]], dtype=torch.long, device=device)
                    lo, _ = forward_with_intervention(recip_model, inp, patch_layer=l_idx, patch_pos=pos_i, patch_vec=vec)
                    last_l = lo[0, -1, :].float()
                    logp = F.log_softmax(last_l, dim=-1)
                    nlls.append(float(-logp[tgt_ids[i]].item()))
                    ok = int(last_l.argmax().item()) == tgt_ids[i]
                    all_hits += int(ok)
                    if not recip_base_correct[i] and ok:
                        rescued += 1

                entry[mode] = {
                    "fact_swap_acc": round(swap_hits / len(swaps), 4),
                    "patched_all_acc": round(all_hits / len(fact_test), 4),
                    "patched_nll": round(float(np.mean(nlls)), 4),
                    "forgotten_count": len(forgotten),
                    "rescued_count": rescued,
                    "rescue_rate": round(rescued / max(len(forgotten), 1), 4) if forgotten else 0.0,
                }

            results[track_name][str(l_idx)] = entry
            f = entry["full_procrustes"]
            s256 = entry["subspace_256d_512B"]
            s64 = entry["subspace_64d_128B"]
            print(
                f"    L{l_idx:02d} (cos={pmap['cal_cos']:.3f}) | "
                f"Full: swap={100*f['fact_swap_acc']:4.1f}% all={100*f['patched_all_acc']:4.1f}% resc={f['rescued_count']:2d}/{f['forgotten_count']} ({100*f['rescue_rate']:4.1f}%) NLL={f['patched_nll']:.2f} | "
                f"256D(512B): swap={100*s256['fact_swap_acc']:4.1f}% all={100*s256['patched_all_acc']:4.1f}% resc={s256['rescued_count']:2d}/{s256['forgotten_count']} ({100*s256['rescue_rate']:4.1f}%) | "
                f"64D(128B): swap={100*s64['fact_swap_acc']:4.1f}% resc={s64['rescued_count']:2d}/{s64['forgotten_count']}",
                flush=True,
            )
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-023 Part 2 v2: Full-Rank Plato's Key Subject vs. Value Rescue Audit.")
    p.add_argument("--snapshot-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    t0 = time.perf_counter()
    device = select_device(args.device)
    if args.device in ("mps", "cuda") and device.type != args.device:
        raise RuntimeError(f"Requested device={args.device} unavailable (got {device})")
    print(f"EXP-023 Part 2 v2 (Full-Rank Plato's Key Audit) running on device={device}", flush=True)

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    snap = Path(args.snapshot_dir)
    tokenizer = Tokenizer.from_file(str(snap / "tokenizer.json"))
    base_model = Qwen2ForCausalLM.from_snapshot(snap, dtype=torch.bfloat16).to(device).eval()

    fact_cal, fact_test = build_factual_knowledge_suite()
    anchor_prompts = load_general_anchor_prompts(limit=400)

    summary: dict[str, Any] = {}
    out_file = out_path / "exp023_platos_key_v2.json"

    # 1. Zero-rotation (R=I) Localization Curve on Untouched 0% Model!
    summary["identity_localization_0pct"] = eval_identity_localization_curve(base_model, tokenizer, fact_test, device)
    out_file.write_text(json.dumps(summary, indent=2))

    # Pick exact layers to evaluate Procrustes across both tracks
    subj_layers = [2, 4, 6, 8, 12, 16]
    final_layers = [20, 22, 24, 25, 26, 27]
    all_layers = sorted(set(subj_layers + final_layers))

    # Pre-collect Donor states ONCE!
    print(f"\nCollecting full-rank Donor states across layers {all_layers}...", flush=True)
    donor_cal = collect_dense_token_states(base_model, tokenizer, anchor_prompts, fact_cal, all_layers, device)
    donor_test_subj = collect_fact_position_states(base_model, tokenizer, fact_test, subj_layers, "subject_last", device)
    donor_test_final = collect_fact_position_states(base_model, tokenizer, fact_test, final_layers, "final_token", device)
    base_fact = evaluate_factual_suite(base_model, tokenizer, fact_test, device)

    # 2. Full-Rank Procrustes Ceiling (Untouched 0% -> Untouched 0%)
    summary["procrustes_0pct_self"] = eval_procrustes_transfer_and_rescue(
        base_model, base_model, tokenizer, donor_cal, donor_test_subj, donor_test_final,
        anchor_prompts, fact_cal, fact_test, base_fact["per_item_correct"], subj_layers, final_layers, device,
        label="untouched_0pct_self",
    )
    out_file.write_text(json.dumps(summary, indent=2))

    # 3. Rebuild exact Part 1 Reasoning Importance Scores & Test Stripped Cores!
    print("\nRecomputing exact Part 1 On-Policy Reasoning & Trivia MLP scores...", flush=True)
    gsm_train_cal = load_gsm8k("train", limit=40)
    cal_chat_prompts = [build_chat_prompt(p["question"]) for p in gsm_train_cal]
    cal_prompt_ids = [tokenizer.encode(pr).ids for pr in cal_chat_prompts]
    cal_seqs = generate_greedy_batched(base_model, tokenizer, cal_prompt_ids, device=device, max_new_tokens=256, batch_size=16, stop_on_boxed=True)
    reason_texts = [pr + tokenizer.decode(seq) for pr, seq in zip(cal_chat_prompts, cal_seqs)]
    bench_cal = build_full_synthetic_bench(seed=99)
    for it in bench_cal["prosqa_d4"][:20] + bench_cal["flipflop"][:20]:
        reason_texts.append(it["prompt"] + it["choices"][it["gold_index"]])
    trivia_texts = [f"{it['prompt']}{it['answer']}." for it in fact_cal]

    imp_trivia = collect_mlp_neuron_importance(base_model, tokenizer, trivia_texts, device)
    imp_reason = collect_mlp_neuron_importance(base_model, tokenizer, reason_texts, device)
    eps = imp_trivia.mean() * 0.1 + 1e-6
    imp_contrast = imp_reason / (imp_trivia + eps).pow(0.35)

    targets = [
        ("prune_20pct_contrastive_strip", imp_contrast, 0.20),
        ("prune_35pct_rac_reasoning", imp_reason, 0.35),
        ("prune_35pct_contrastive_strip", imp_contrast, 0.35),
        ("prune_50pct_contrastive_strip", imp_contrast, 0.50),
    ]
    summary["stripped_cores"] = {}
    for name, imp, ratio in targets:
        p_model, _ = build_pruned_model_copy(base_model, imp, prune_ratio=ratio, device=device)
        p_fact = evaluate_factual_suite(p_model, tokenizer, fact_test, device)
        res = eval_procrustes_transfer_and_rescue(
            base_model, p_model, tokenizer, donor_cal, donor_test_subj, donor_test_final,
            anchor_prompts, fact_cal, fact_test, p_fact["per_item_correct"], subj_layers, final_layers, device,
            label=f"{name} (unpatched_facts={100*p_fact['acc']:.1f}%, NLL={p_fact['nll']:.2f})",
        )
        summary["stripped_cores"][name] = {
            "unpatched_acc": p_fact["acc"],
            "unpatched_nll": p_fact["nll"],
            **res,
        }
        del p_model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        out_file.write_text(json.dumps(summary, indent=2))

    summary["wall_clock_sec"] = round(time.perf_counter() - t0, 1)
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-023 Part 2 v2 -> {out_file} ({summary['wall_clock_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
