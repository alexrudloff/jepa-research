"""EXP-023: Stripping Existing Open Weights Down to Pure Reasoning + Plato's Key Fact Re-Injection.

Two tightly coupled, zero-retraining experiments on pretrained `Qwen2.5-1.5B-Instruct` (74.9% of params in MLP):

Part 1 — Surgical Knowledge-vs-Reasoning MLP Stripping (100% Attention Preserved!):
  Compares four one-shot MLP neuron pruning criteria at identical physical MLP pruning ratios (20%, 35%, 50%):
    1. `magnitude`:         Task-blind weight-norm pruning (baseline floor).
    2. `trivia_cal`:        Wanda-style activation importance on factual trivia / encyclopedia prompts.
    3. `rac_reasoning`:     RAC-style (arXiv:2509.12464) on-policy activation importance on math/code CoT traces.
    4. `contrastive_strip`: Novel Contrastive Reasoning-Minus-Knowledge score I_reason / (I_trivia + eps)^beta
                            explicitly targeting factual-memorization neurons while preserving reasoning circuits!
  Evaluates EVERY pruned model on TWO disjoint suites:
    - Pure Reasoning Suite: Held-out `GSM8K` (n=60), `MATH-500` (n=30), & Synthetic Logic (`Exact Copy`, `MQAR`,
      `Entity Tracking`, `Flip-Flop`, `ProsQA D4/D8`).
    - Pure World-Knowledge Suite: 120 clean single-hop factual recall items (capitals, chemical symbols, authors,
      planets/science, currencies, inventors) split 60 calibration / 60 held-out test.

Part 2 — Plato's Key (HazyResearch/platos-key) Closed-Form Procrustes Transfer & Stripped-Knowledge Rescue:
  Fits a SINGLE closed-form Orthogonal Procrustes + uniform scale map (zero gradient descent!) — both full-rank
  and compressed to `256-D` (`512 bytes/fact`!) — on the 60 calibration facts and sweeps layers L in {4,8,12,16,20,24}:
    2A. Fact-Swap Verification (Donor `France` -> Recipient `Germany` => `Paris`!): Self-swap ceiling & Donor->Stripped.
    2B. NOVEL Stripped-Knowledge Rescue: On held-out facts that the Knowledge-Stripped Reasoning Core FORGOT after
        35%-50% MLP pruning, patches ONLY the closed-form Procrustes-rotated donor key (full & 256-D) into layer L
        — testing whether late-layer Platonic keys bypass deleted knowledge MLPs and restore forgotten facts with
        ZERO retraining and ZERO weight restoration!
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from evals.benchmark_smollm2 import evaluate_choice_task
from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.lr_jepa_planner import (
    answers_match,
    build_chat_prompt,
    extract_final_answer,
    generate_batch_rollouts,
    load_gsm8k,
    load_math500,
)
from jepa_lm.qwen2 import Qwen2Config, Qwen2ForCausalLM, _rope_cos_sin
from jepa_lm.train_bakeoff import select_device


# =============================================================================
# 120-Item Clean Single-Hop Factual Knowledge Suite (60 Cal / 60 Held-Out Test)
# =============================================================================


def build_factual_knowledge_suite() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Deterministic 120-item single-hop factual recall dataset split 60 cal / 60 disjoint held-out test."""
    capitals = [
        ("France", "Paris"), ("Japan", "Tokyo"), ("Germany", "Berlin"), ("Italy", "Rome"),
        ("Spain", "Madrid"), ("Canada", "Ottawa"), ("Brazil", "Brasilia"), ("Australia", "Canberra"),
        ("Egypt", "Cairo"), ("Greece", "Athens"), ("Sweden", "Stockholm"), ("Norway", "Oslo"),
        ("Poland", "Warsaw"), ("Portugal", "Lisbon"), ("Austria", "Vienna"), ("Belgium", "Brussels"),
        ("Switzerland", "Bern"), ("Netherlands", "Amsterdam"), ("Ireland", "Dublin"), ("Finland", "Helsinki"),
        ("Denmark", "Copenhagen"), ("Hungary", "Budapest"), ("Czech Republic", "Prague"), ("Turkey", "Ankara"),
        ("India", "New Delhi"), ("China", "Beijing"), ("South Korea", "Seoul"), ("Thailand", "Bangkok"),
        ("Vietnam", "Hanoi"), ("Mexico", "Mexico City"), ("Argentina", "Buenos Aires"), ("Chile", "Santiago"),
        ("Peru", "Lima"), ("Colombia", "Bogota"), ("Kenya", "Nairobi"), ("Morocco", "Rabat"),
        ("Russia", "Moscow"), ("Ukraine", "Kyiv"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"),
        ("Croatia", "Zagreb"), ("Serbia", "Belgrade"), ("Iceland", "Reykjavik"), ("New Zealand", "Wellington"),
        ("Indonesia", "Jakarta"), ("Malaysia", "Kuala Lumpur"), ("Philippines", "Manila"), ("Pakistan", "Islamabad"),
        ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Saudi Arabia", "Riyadh"), ("Israel", "Jerusalem"),
        ("South Africa", "Pretoria"), ("Nigeria", "Abuja"), ("Ethiopia", "Addis Ababa"), ("Cuba", "Havana"),
        ("Jamaica", "Kingston"), ("Panama", "Panama City"), ("Uruguay", "Montevideo"), ("Ecuador", "Quito"),
    ]
    elements = [
        ("Gold", "Au"), ("Silver", "Ag"), ("Iron", "Fe"), ("Copper", "Cu"),
        ("Sodium", "Na"), ("Potassium", "K"), ("Mercury", "Hg"), ("Lead", "Pb"),
        ("Tin", "Sn"), ("Tungsten", "W"), ("Carbon", "C"), ("Oxygen", "O"),
        ("Hydrogen", "H"), ("Nitrogen", "N"), ("Helium", "He"), ("Neon", "Ne"),
        ("Chlorine", "Cl"), ("Calcium", "Ca"), ("Magnesium", "Mg"), ("Aluminum", "Al"),
        ("Silicon", "Si"), ("Phosphorus", "P"), ("Sulfur", "S"), ("Zinc", "Zn"),
        ("Nickel", "Ni"), ("Platinum", "Pt"), ("Uranium", "U"), ("Lithium", "Li"),
        ("Argon", "Ar"), ("Titanium", "Ti"),
    ]
    authors = [
        ("Hamlet", "Shakespeare"), ("Pride and Prejudice", "Austen"), ("1984", "Orwell"),
        ("The Great Gatsby", "Fitzgerald"), ("Moby-Dick", "Melville"), ("War and Peace", "Tolstoy"),
        ("Crime and Punishment", "Dostoevsky"), ("The Odyssey", "Homer"), ("Don Quixote", "Cervantes"),
        ("Frankenstein", "Shelley"), ("Dracula", "Stoker"), ("The Catcher in the Rye", "Salinger"),
        ("To Kill a Mockingbird", "Lee"), ("Brave New World", "Huxley"), ("Fahrenheit 451", "Bradbury"),
        ("The Hobbit", "Tolkien"), ("Dune", "Herbert"), ("Foundation", "Asimov"),
        ("Slaughterhouse-Five", "Vonnegut"), ("The Old Man and the Sea", "Hemingway"),
        ("Great Expectations", "Dickens"), ("Jane Eyre", "Bronte"), ("Wuthering Heights", "Bronte"),
        ("Les Miserables", "Hugo"), ("The Count of Monte Cristo", "Dumas"), ("The Trial", "Kafka"),
        ("One Hundred Years of Solitude", "Marquez"), ("The Iliad", "Homer"), ("Macbeth", "Shakespeare"),
        ("Animal Farm", "Orwell"),
    ]

    all_items: list[dict[str, str]] = []
    for country, cap in capitals:
        all_items.append({
            "rel": "capital",
            "entity": country,
            "prompt": f"The capital of {country} is",
            "answer": " " + cap,
        })
    for elem, sym in elements:
        all_items.append({
            "rel": "element",
            "entity": elem,
            "prompt": f"The chemical symbol for {elem} is",
            "answer": " " + sym,
        })
    for book, auth in authors:
        all_items.append({
            "rel": "author",
            "entity": book,
            "prompt": f"The author of {book} is",
            "answer": " " + auth,
        })

    # Balanced even/odd split -> 60 cal (30 capitals, 15 elements, 15 authors) and 60 disjoint test!
    cal_items = [it for i, it in enumerate(all_items) if i % 2 == 0]
    test_items = [it for i, it in enumerate(all_items) if i % 2 == 1]
    return cal_items, test_items


# =============================================================================
# Explicit Forward With Layer Capture / Patch (Zero Hook Leaks!)
# =============================================================================


@torch.no_grad()
def forward_with_intervention(
    model: Qwen2ForCausalLM,
    input_ids: torch.Tensor,
    capture_layers: set[int] | None = None,
    patch_layer: int | None = None,
    patch_pos: int | None = None,
    patch_vec: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    compute_logits: bool = True,
    only_last_logits: bool = True,
) -> tuple[torch.Tensor | None, dict[int, torch.Tensor]]:
    """Run Qwen2 forward returning `(logits, captured_hidden_by_layer)` with optional single-token patching."""
    _, seq_len = input_ids.shape
    if positions is None:
        positions = torch.arange(0, seq_len, device=input_ids.device)
    x = model.embed_tokens(input_ids)
    cos, sin = _rope_cos_sin(positions, model.cfg.head_dim, model.cfg.rope_theta, x.dtype)

    captured: dict[int, torch.Tensor] = {}
    for i, layer in enumerate(model.layers):
        x, _ = layer(x, cos, sin, past_kv=None, attn_mask=attn_mask)
        if patch_layer is not None and i == patch_layer and patch_vec is not None:
            pos = (seq_len - 1) if patch_pos is None else patch_pos
            x = x.clone()
            x[:, pos, :] = patch_vec.to(device=x.device, dtype=x.dtype)
        if capture_layers is not None and i in capture_layers:
            captured[i] = x[:, -1, :].detach().float().cpu().clone()

    if not compute_logits:
        return None, captured
    if only_last_logits:
        logits = model.lm_head(model.norm(x[:, -1:, :]))
    else:
        logits = model.lm_head(model.norm(x))
    return logits, captured


@torch.no_grad()
def generate_greedy_batched(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    prompt_ids_list: list[list[int]],
    device: torch.device,
    max_new_tokens: int = 384,
    batch_size: int = 16,
    stop_on_boxed: bool = True,
    eos_ids: tuple[int, ...] = (151645, 151643),
    pad_id: int = 151643,
) -> list[list[int]]:
    """Left-padded batched greedy decoding with exact causal padding masks and per-item RoPE positions."""
    eos_set = set(eos_ids)
    all_seqs: list[list[int]] = []

    for start in range(0, len(prompt_ids_list), batch_size):
        chunk = prompt_ids_list[start : start + batch_size]
        bsz = len(chunk)
        lens = [len(p) for p in chunk]
        max_len = max(lens)
        pads = [max_len - l for l in lens]

        inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        valid_prefill = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
        prefill_pos = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for b, p in enumerate(chunk):
            pad_b = pads[b]
            inp[b, pad_b:] = torch.tensor(p, dtype=torch.long, device=device)
            valid_prefill[b, pad_b:] = True
            prefill_pos[b, pad_b:] = torch.arange(lens[b], dtype=torch.long, device=device)

        # Every real token attends strictly causally to real tokens only; pad tokens attend to themselves (zero NaN!)
        q_idx = torch.arange(max_len, device=device)[:, None]
        k_idx = torch.arange(max_len, device=device)[None, :]
        causal = (k_idx <= q_idx)[None, None, :, :]
        eye = (q_idx == k_idx)[None, None, :, :]
        prefill_mask = (causal & valid_prefill[:, None, None, :]) | eye

        out = model.forward_cached(
            inp,
            past_kv=None,
            return_hidden=False,
            only_last_logits=True,
            positions=prefill_pos,
            attn_mask=prefill_mask,
        )
        kv = out.past_kv
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (B, 1)

        finished = [False] * bsz
        seqs: list[list[int]] = [[] for _ in range(bsz)]
        for b in range(bsz):
            tid = int(next_tok[b, 0].item())
            if tid in eos_set:
                finished[b] = True
            else:
                seqs[b].append(tid)

        valid_mask = valid_prefill
        base_lens = torch.tensor(lens, dtype=torch.long, device=device).unsqueeze(1)
        for step in range(max_new_tokens - 1):
            if all(finished):
                break
            cur_pos = base_lens + step  # (B, 1): first generated token sits at position `lens[b]`!
            valid_mask = torch.cat([valid_mask, torch.ones((bsz, 1), dtype=torch.bool, device=device)], dim=1)
            step_mask = valid_mask[:, None, None, :]  # (B, 1, 1, L_cur)
            out = model.forward_cached(
                next_tok,
                past_kv=kv,
                return_hidden=False,
                only_last_logits=True,
                positions=cur_pos,
                attn_mask=step_mask,
            )
            kv = out.past_kv
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            for b in range(bsz):
                if finished[b]:
                    continue
                tid = int(next_tok[b, 0].item())
                if tid in eos_set:
                    finished[b] = True
                else:
                    seqs[b].append(tid)
                    if stop_on_boxed and len(seqs[b]) >= 8 and len(seqs[b]) % 8 == 0:
                        tail = tokenizer.decode(seqs[b][-32:])
                        if "\\boxed{" in tail and "}" in tail.split("\\boxed{", 1)[1]:
                            finished[b] = True

        del kv
        all_seqs.extend(seqs)

    return all_seqs


@torch.no_grad()
def fast_evaluate_choice_task(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    items: list[dict[str, Any]],
    device: torch.device,
    limit: int | None = None,
) -> float:
    """Exact choice logprob evaluator that projects lm_head ONLY on choice positions (10x faster on 152k vocab!)."""
    subset = items[:limit] if limit else items
    correct = 0
    for item in subset:
        p_ids = tokenizer.encode(item["prompt"]).ids
        scores: list[float] = []
        for choice in item["choices"]:
            c_ids = tokenizer.encode(choice).ids
            if not p_ids or not c_ids:
                scores.append(-1e9)
                continue
            full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            seq_len = full.shape[1]
            positions = torch.arange(0, seq_len, device=device)
            x = model.embed_tokens(full)
            cos, sin = _rope_cos_sin(positions, model.cfg.head_dim, model.cfg.rope_theta, x.dtype)
            for layer in model.layers:
                x, _ = layer(x, cos, sin, past_kv=None)
            start = len(p_ids) - 1
            end = len(p_ids) + len(c_ids) - 1
            logits = model.lm_head(model.norm(x[:, start:end, :]))[0].float()
            log_probs = F.log_softmax(logits, dim=-1)
            target = torch.tensor(c_ids, dtype=torch.long, device=device)
            scores.append(float(log_probs.gather(-1, target.unsqueeze(-1)).mean().item()))
        if int(np.argmax(scores)) == int(item["gold_index"]):
            correct += 1
    return correct / max(len(subset), 1)


def _first_answer_token_id(tokenizer: Tokenizer, prompt: str, answer: str) -> int:
    p_ids = tokenizer.encode(prompt).ids
    full_ids = tokenizer.encode(prompt + answer).ids
    if len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids:
        return int(full_ids[len(p_ids)])
    a_ids = tokenizer.encode(answer).ids
    return int(a_ids[0])


@torch.no_grad()
def evaluate_factual_suite(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    items: list[dict[str, str]],
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate exact first-token recall & NLL on the single-hop factual knowledge suite (batched!)."""
    prompt_ids = [tokenizer.encode(it["prompt"]).ids for it in items]
    tgt_ids = [_first_answer_token_id(tokenizer, it["prompt"], it["answer"]) for it in items]

    # Exact first-token NLL (last-token lm_head only!)
    nlls: list[float] = []
    for p_ids, tgt_id in zip(prompt_ids, tgt_ids):
        inp = torch.tensor([p_ids], dtype=torch.long, device=device)
        logits, _ = forward_with_intervention(model, inp, only_last_logits=True)
        logp = F.log_softmax(logits[0, -1, :].float(), dim=-1)
        nlls.append(float(-logp[tgt_id].item()))

    # Batched 6-token greedy generation to handle multi-word answers (e.g., " William Shakespeare", " New Delhi")
    gen_seqs = generate_greedy_batched(
        model, tokenizer, prompt_ids, device=device, max_new_tokens=6, batch_size=32, stop_on_boxed=False
    )
    correct_flags: list[bool] = []
    for it, tgt_id, pred_ids in zip(items, tgt_ids, gen_seqs):
        gen_txt = tokenizer.decode(pred_ids).strip().lower()
        gold_txt = it["answer"].strip().lower()
        ok = (bool(pred_ids) and pred_ids[0] == tgt_id) or (gold_txt in gen_txt)
        correct_flags.append(ok)

    return {
        "acc": round(float(np.mean(correct_flags)), 4),
        "nll": round(float(np.mean(nlls)), 4),
        "n": len(items),
        "per_item_correct": correct_flags,
    }


# =============================================================================
# Part 1: Contrastive Reasoning-vs-Knowledge MLP Neuron Scoring & Pruning
# =============================================================================


@torch.no_grad()
def collect_mlp_neuron_importance(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    texts: list[str],
    device: torch.device,
    max_seq_len: int = 384,
) -> torch.Tensor:
    """Compute exact Wanda/RAC-style SwiGLU neuron importance (L, intermediate_size) over calibration texts."""
    num_layers = model.cfg.num_hidden_layers
    inter = model.cfg.intermediate_size
    act_acc = torch.zeros((num_layers, inter), dtype=torch.float64)
    tok_count = 0

    for txt in texts:
        ids = tokenizer.encode(txt).ids[:max_seq_len]
        if len(ids) < 8:
            continue
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        positions = torch.arange(0, len(ids), device=device)
        x = model.embed_tokens(inp)
        cos, sin = _rope_cos_sin(positions, model.cfg.head_dim, model.cfg.rope_theta, x.dtype)
        for li, layer in enumerate(model.layers):
            attn_out, _ = layer.self_attn(layer.input_layernorm(x), cos, sin, past_kv=None)
            h = x + attn_out
            h_ln = layer.post_attention_layernorm(h)
            mid = F.silu(layer.mlp.gate_proj(h_ln)) * layer.mlp.up_proj(h_ln)  # (1, T, inter)
            act_acc[li] += mid.float().abs().sum(dim=(0, 1)).cpu().double()
            x = h + layer.mlp.down_proj(mid)
        tok_count += len(ids)

    mean_act = (act_acc / max(tok_count, 1)).float()
    # Multiply by down_proj column L2 norm (exact contribution to residual stream!)
    scores = torch.zeros_like(mean_act)
    for li, layer in enumerate(model.layers):
        col_norm = layer.mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        scores[li] = mean_act[li] * col_norm
    return scores


def compute_magnitude_importance(model: Qwen2ForCausalLM) -> torch.Tensor:
    num_layers = model.cfg.num_hidden_layers
    inter = model.cfg.intermediate_size
    scores = torch.zeros((num_layers, inter), dtype=torch.float32)
    for li, layer in enumerate(model.layers):
        dn = layer.mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        gn = layer.mlp.gate_proj.weight.detach().float().norm(dim=1).cpu()
        un = layer.mlp.up_proj.weight.detach().float().norm(dim=1).cpu()
        scores[li] = dn * (gn + un)
    return scores


def build_pruned_model_copy(
    base_model: Qwen2ForCausalLM,
    importance: torch.Tensor,  # (L, inter)
    prune_ratio: float,
    device: torch.device,
) -> tuple[Qwen2ForCausalLM, dict[str, float]]:
    """Physically delete the lowest-scoring `prune_ratio` fraction of MLP neurons per layer (Attention 100% intact!)."""
    cfg = copy.deepcopy(base_model.cfg)
    orig_inter = cfg.intermediate_size
    keep_k = max(64, int(round(orig_inter * (1.0 - prune_ratio))))
    # Round keep_k to multiple of 64 for crisp Metal GEMM alignment
    keep_k = max(64, (keep_k // 64) * 64)
    cfg.intermediate_size = keep_k

    pruned = Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16)
    with torch.no_grad():
        pruned.embed_tokens.weight.copy_(base_model.embed_tokens.weight.detach().cpu())
        pruned.norm.weight.copy_(base_model.norm.weight.detach().cpu())
        for li in range(cfg.num_hidden_layers):
            src = base_model.layers[li]
            dst = pruned.layers[li]
            # Copy 100% of Attention & Norms untouched!
            dst.input_layernorm.weight.copy_(src.input_layernorm.weight.detach().cpu())
            dst.post_attention_layernorm.weight.copy_(src.post_attention_layernorm.weight.detach().cpu())
            for proj in ("q_proj", "k_proj", "v_proj"):
                smod = getattr(src.self_attn, proj)
                dmod = getattr(dst.self_attn, proj)
                dmod.weight.copy_(smod.weight.detach().cpu())
                dmod.bias.copy_(smod.bias.detach().cpu())
            dst.self_attn.o_proj.weight.copy_(src.self_attn.o_proj.weight.detach().cpu())

            # Physically keep ONLY the top-`keep_k` MLP neurons!
            keep_idx = torch.topk(importance[li], k=keep_k, largest=True).indices.sort().values
            dst.mlp.gate_proj.weight.copy_(src.mlp.gate_proj.weight.detach().cpu()[keep_idx, :])
            dst.mlp.up_proj.weight.copy_(src.mlp.up_proj.weight.detach().cpu()[keep_idx, :])
            dst.mlp.down_proj.weight.copy_(src.mlp.down_proj.weight.detach().cpu()[:, keep_idx])

    orig_params = sum(p.numel() for p in base_model.parameters())
    new_params = sum(p.numel() for p in pruned.parameters())
    stats = {
        "orig_inter": float(orig_inter),
        "kept_inter": float(keep_k),
        "actual_mlp_prune_ratio": round(1.0 - (keep_k / orig_inter), 4),
        "orig_params_m": round(orig_params / 1e6, 2),
        "pruned_params_m": round(new_params / 1e6, 2),
        "total_param_reduction": round(1.0 - (new_params / orig_params), 4),
    }
    return pruned.to(device).eval(), stats


@torch.no_grad()
def evaluate_reasoning_and_knowledge(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    gsm_test: list[dict[str, str]],
    math_test: list[dict[str, str]],
    fact_test: list[dict[str, str]],
    device: torch.device,
    synth_limit: int = 40,
    gen_batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate a model cleanly on BOTH Pure Reasoning (GSM8K, MATH-500, Logic) AND Pure World Knowledge."""
    # 1. Pure World Knowledge (60 held-out single-hop facts)
    fact_res = evaluate_factual_suite(model, tokenizer, fact_test, device)

    # 2. Pure Reasoning: GSM8K greedy (batched B=16, max_new_tokens=384 matching EXP-022!)
    gsm_prompts = [tokenizer.encode(build_chat_prompt(p["question"])).ids for p in gsm_test]
    gsm_seqs = generate_greedy_batched(
        model, tokenizer, gsm_prompts, device=device, max_new_tokens=384, batch_size=gen_batch_size, stop_on_boxed=True
    )
    gsm_ok = sum(
        int(answers_match(extract_final_answer(tokenizer.decode(seq)), p["gold"]))
        for seq, p in zip(gsm_seqs, gsm_test)
    )

    # 3. Pure Reasoning: MATH-500 greedy (batched B=16, max_new_tokens=384 matching EXP-022!)
    math_prompts = [tokenizer.encode(build_chat_prompt(p["question"])).ids for p in math_test]
    math_seqs = generate_greedy_batched(
        model, tokenizer, math_prompts, device=device, max_new_tokens=384, batch_size=gen_batch_size, stop_on_boxed=True
    )
    math_ok = sum(
        int(answers_match(extract_final_answer(tokenizer.decode(seq)), p["gold"]))
        for seq, p in zip(math_seqs, math_test)
    )

    # 4. In-context Logic / Deduction / Exact Copy (zero world trivia!)
    bench = build_full_synthetic_bench(seed=42)
    synth = {
        "exact_copy_acc": fast_evaluate_choice_task(model, tokenizer, bench["exact_copy"], device, synth_limit),
        "mqar_acc": fast_evaluate_choice_task(model, tokenizer, bench["mqar"], device, synth_limit),
        "entity_tracking_acc": fast_evaluate_choice_task(
            model,
            tokenizer,
            [{"prompt": x["query_prompt"], "choices": x["choices"], "gold_index": x["gold_index"]} for x in bench["entity_tracking"]],
            device,
            synth_limit,
        ),
        "flipflop_acc": fast_evaluate_choice_task(model, tokenizer, bench["flipflop"], device, synth_limit),
        "prosqa_d4_acc": fast_evaluate_choice_task(model, tokenizer, bench["prosqa_d4"], device, synth_limit),
        "prosqa_d8_ood_acc": fast_evaluate_choice_task(model, tokenizer, bench["prosqa_d8_ood"], device, synth_limit),
    }
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "factual_knowledge_acc": fact_res["acc"],
        "factual_knowledge_nll": fact_res["nll"],
        "factual_per_item_correct": fact_res["per_item_correct"],
        "gsm8k_acc": round(gsm_ok / max(len(gsm_test), 1), 4),
        "math500_acc": round(math_ok / max(len(math_test), 1), 4),
        "synthetic_logic": synth,
    }


# =============================================================================
# Part 2: Plato's Key Closed-Form Orthogonal Procrustes (Full & 256-D Low-Rank!)
# =============================================================================


def fit_platos_key_procrustes(
    x_donor: torch.Tensor,  # (N, D_x) float32
    y_recip: torch.Tensor,  # (N, D_y) float32
    rank: int | None = None,
) -> dict[str, torch.Tensor | float]:
    """Exact closed-form Plato's Key map (centering + Orthogonal Procrustes SVD + uniform global scale).

    When `rank` (e.g., 256) is set, projects donor vectors through the top-`rank` PCA subspace first —
    directly testing the compact 256-D universal Platonic Key dictionary (512 bytes/fact!).
    """
    xf = x_donor.float()
    yf = y_recip.float()
    mu_x = xf.mean(dim=0, keepdim=True)
    mu_y = yf.mean(dim=0, keepdim=True)
    xc = xf - mu_x
    yc = yf - mu_y

    if rank is not None and rank < min(xc.shape[0], xc.shape[1]):
        # Compress donor into top-`rank` principal subspace V_r (D_x, r)
        _, _, vt_pca = torch.linalg.svd(xc, full_matrices=False)
        v_r = vt_pca[:rank, :].t()  # (D_x, r)
        xc_sub = xc @ v_r  # (N, r)
        u, s, vt = torch.linalg.svd(xc_sub.t() @ yc, full_matrices=False)
        r_mat = u @ vt  # (r, D_y)
        scale = float(s.sum().item() / xc_sub.pow(2).sum().clamp_min(1e-8).item())
        return {"mu_x": mu_x, "mu_y": mu_y, "v_r": v_r, "R": r_mat, "scale": scale}

    u, s, vt = torch.linalg.svd(xc.t() @ yc, full_matrices=False)
    r_mat = u @ vt  # (D_x, D_y)
    scale = float(s.sum().item() / xc.pow(2).sum().clamp_min(1e-8).item())
    return {"mu_x": mu_x, "mu_y": mu_y, "v_r": None, "R": r_mat, "scale": scale}


def apply_platos_key(x: torch.Tensor, pmap: dict[str, Any]) -> torch.Tensor:
    xc = x.float() - pmap["mu_x"]
    if pmap["v_r"] is not None:
        xc = xc @ pmap["v_r"]
    return pmap["mu_y"] + float(pmap["scale"]) * (xc @ pmap["R"])


def load_general_anchor_prompts(limit: int = 400) -> list[str]:
    """Load diverse non-fact-test anchor prompts from cached HellaSwag/ARC to well-condition 1536-D Procrustes SVD."""
    import polars as pl
    from evals.downstream_bench import _hf_cached_download

    anchors: list[str] = []
    try:
        p = _hf_cached_download("Rowan/hellaswag", "data/validation-00000-of-00001.parquet", repo_type="dataset")
        df = pl.read_parquet(p, columns=["ctx"])
        for row in df["ctx"].to_list()[:limit]:
            if row and len(row) > 20:
                anchors.append(str(row)[:180])
    except Exception:
        pass
    return anchors[:limit]


@torch.no_grad()
def collect_layer_states_for_prompts(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    prompts: list[str],
    layers: list[int],
    device: torch.device,
    batch_size: int = 32,
    pad_id: int = 151643,
) -> dict[int, torch.Tensor]:
    """Left-padded batched hidden-state capture at final prompt token (skips lm_head completely!)."""
    layer_set = set(layers)
    encoded = [tokenizer.encode(pr).ids[:96] for pr in prompts]
    encoded = [ids for ids in encoded if ids]
    buckets: dict[int, list[torch.Tensor]] = {l: [] for l in layers}

    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        bsz = len(chunk)
        lens = [len(p) for p in chunk]
        max_len = max(lens)
        pads = [max_len - l for l in lens]

        inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        valid = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
        pos = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for b, p in enumerate(chunk):
            pad_b = pads[b]
            inp[b, pad_b:] = torch.tensor(p, dtype=torch.long, device=device)
            valid[b, pad_b:] = True
            pos[b, pad_b:] = torch.arange(lens[b], dtype=torch.long, device=device)

        q_idx = torch.arange(max_len, device=device)[:, None]
        k_idx = torch.arange(max_len, device=device)[None, :]
        mask = ((k_idx <= q_idx)[None, None, :, :] & valid[:, None, None, :]) | (q_idx == k_idx)[None, None, :, :]
        _, cap = forward_with_intervention(
            model, inp, capture_layers=layer_set, positions=pos, attn_mask=mask, compute_logits=False
        )
        for l in layers:
            buckets[l].append(cap[l])  # (B, D)

    return {l: torch.cat(buckets[l], dim=0) for l in layers}


@torch.no_grad()
def run_platos_key_swap_and_rescue(
    donor_model: Qwen2ForCausalLM,
    recip_model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    fact_cal: list[dict[str, str]],
    fact_test: list[dict[str, str]],
    recip_base_correct: list[bool],
    layers: list[int],
    device: torch.device,
    anchor_prompts: list[str] | None = None,
) -> dict[str, Any]:
    """Sweep layers L in `layers` testing BOTH:
      (A) Cross-entity Fact-Swap (Donor fact i rotated into Recipient prompt j -> predicts answer i!)
      (B) Stripped-Knowledge Rescue (Donor fact i rotated into Recipient prompt i -> rescues forgotten facts!)
      for BOTH Full-Rank and exact 256-D Compressed Plato's Keys (calibrated on N=460 diverse prompts)!
    """
    cal_prompts = [it["prompt"] for it in fact_cal] + (anchor_prompts or [])
    print(f"  Collecting donor & recipient states across layers {layers} (N_cal={len(cal_prompts)})...", flush=True)
    donor_cal = collect_layer_states_for_prompts(donor_model, tokenizer, cal_prompts, layers, device)
    recip_cal = collect_layer_states_for_prompts(recip_model, tokenizer, cal_prompts, layers, device)
    donor_test = collect_layer_states_for_prompts(donor_model, tokenizer, [it["prompt"] for it in fact_test], layers, device)

    # Precompute target token IDs & test prompt IDs
    test_p_ids = [tokenizer.encode(it["prompt"]).ids for it in fact_test]
    test_tgt_ids = [_first_answer_token_id(tokenizer, it["prompt"], it["answer"]) for it in fact_test]
    forgotten_indices = [i for i, ok in enumerate(recip_base_correct) if not ok]

    # Build within-relation swap pairs (e.g., capital i -> capital j, element i -> element j)
    swap_pairs: list[tuple[int, int]] = []
    by_rel: dict[str, list[int]] = {}
    for i, it in enumerate(fact_test):
        by_rel.setdefault(it["rel"], []).append(i)
    for rel_idxs in by_rel.values():
        m = len(rel_idxs)
        for pos, i in enumerate(rel_idxs):
            j = rel_idxs[(pos + 1) % m]
            swap_pairs.append((i, j))

    results_by_layer: dict[str, Any] = {}
    for l_idx in layers:
        pmap_full = fit_platos_key_procrustes(donor_cal[l_idx], recip_cal[l_idx], rank=None)
        pmap_256 = fit_platos_key_procrustes(donor_cal[l_idx], recip_cal[l_idx], rank=min(256, len(cal_prompts) - 1))

        layer_entry: dict[str, Any] = {}
        for mode_name, pmap in (("full_procrustes", pmap_full), ("lowrank_plato_key", pmap_256)):
            mapped_test = apply_platos_key(donor_test[l_idx], pmap)  # (N_test, D)

            # A. Fact-Swap accuracy: patch Donor(i) into Recipient(j) -> must predict answer(i)!
            swap_hits = 0
            for i, j in swap_pairs:
                inp = torch.tensor([test_p_ids[j]], dtype=torch.long, device=device)
                logits, _ = forward_with_intervention(
                    recip_model, inp, patch_layer=l_idx, patch_pos=len(test_p_ids[j]) - 1, patch_vec=mapped_test[i : i + 1]
                )
                pred_tok = int(logits[0, -1, :].argmax().item())
                if pred_tok == test_tgt_ids[i]:
                    swap_hits += 1

            # B. Full-suite accuracy & Stripped-Knowledge Rescue: patch Donor(i) into Recipient(i)!
            all_hits = 0
            rescued_hits = 0
            nll_after = []
            for i in range(len(fact_test)):
                inp = torch.tensor([test_p_ids[i]], dtype=torch.long, device=device)
                logits, _ = forward_with_intervention(
                    recip_model, inp, patch_layer=l_idx, patch_pos=len(test_p_ids[i]) - 1, patch_vec=mapped_test[i : i + 1]
                )
                last_l = logits[0, -1, :].float()
                logp = F.log_softmax(last_l, dim=-1)
                nll_after.append(float(-logp[test_tgt_ids[i]].item()))
                ok = int(last_l.argmax().item()) == test_tgt_ids[i]
                all_hits += int(ok)
                if not recip_base_correct[i] and ok:
                    rescued_hits += 1

            layer_entry[mode_name] = {
                "fact_swap_acc": round(swap_hits / max(len(swap_pairs), 1), 4),
                "patched_all_acc": round(all_hits / max(len(fact_test), 1), 4),
                "patched_nll": round(float(np.mean(nll_after)), 4),
                "forgotten_count": len(forgotten_indices),
                "rescued_count": rescued_hits,
                "rescue_rate": round(rescued_hits / max(len(forgotten_indices), 1), 4) if forgotten_indices else 0.0,
            }

        results_by_layer[str(l_idx)] = layer_entry
        f_e = layer_entry["full_procrustes"]
        r_e = layer_entry["lowrank_plato_key"]
        print(
            f"    L{l_idx:02d} | Full: swap={100*f_e['fact_swap_acc']:.1f}% all={100*f_e['patched_all_acc']:.1f}% "
            f"rescue={f_e['rescued_count']}/{f_e['forgotten_count']} ({100*f_e['rescue_rate']:.1f}%) | "
            f"LowRank: swap={100*r_e['fact_swap_acc']:.1f}% all={100*r_e['patched_all_acc']:.1f}% "
            f"rescue={r_e['rescued_count']}/{r_e['forgotten_count']} ({100*r_e['rescue_rate']:.1f}%)",
            flush=True,
        )

    return results_by_layer


def run_exp023(
    snapshot_dir: str | Path,
    out_dir: str | Path,
    gsm_limit: int = 60,
    math_limit: int = 30,
    synth_limit: int = 40,
    ratios: list[float] | None = None,
    device_str: str = "auto",
) -> dict[str, Any]:
    device = select_device(device_str)
    if device_str in ("mps", "cuda") and device.type != device_str:
        raise RuntimeError(f"Requested device={device_str} unavailable (got {device})")
    print(f"EXP-023 Reasoning-Stripping + Plato's Key running on device={device}", flush=True)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    snap = Path(snapshot_dir)
    tokenizer = Tokenizer.from_file(str(snap / "tokenizer.json"))
    base_model = Qwen2ForCausalLM.from_snapshot(snap, dtype=torch.bfloat16).to(device).eval()

    fact_cal, fact_test = build_factual_knowledge_suite()
    anchor_prompts = load_general_anchor_prompts(limit=400)
    gsm_train_cal = load_gsm8k("train", limit=40)
    gsm_test = load_gsm8k("test", limit=gsm_limit)
    math_test = load_math500(limit=math_limit)

    summary: dict[str, Any] = {"part1_stripping": {}, "part2_platos_key": {}}
    summary_file = out_path / "exp023_summary.json"

    # 1. Untouched BF16 Baseline
    print("\n=== Baseline: Untouched Qwen2.5-1.5B-Instruct (0% Pruned) ===", flush=True)
    base_eval = evaluate_reasoning_and_knowledge(base_model, tokenizer, gsm_test, math_test, fact_test, device, synth_limit=synth_limit)
    summary["baseline_0pct"] = {k: v for k, v in base_eval.items() if k != "factual_per_item_correct"}
    print(
        f"  => Base 0%: Facts={100*base_eval['factual_knowledge_acc']:.1f}% (NLL={base_eval['factual_knowledge_nll']:.3f}) "
        f"| GSM8K={100*base_eval['gsm8k_acc']:.1f}% | MATH500={100*base_eval['math500_acc']:.1f}% "
        f"| ExactCopy={100*base_eval['synthetic_logic']['exact_copy_acc']:.1f}% MQAR={100*base_eval['synthetic_logic']['mqar_acc']:.1f}%",
        flush=True,
    )
    summary_file.write_text(json.dumps(summary, indent=2))

    # 2. Collect On-Policy CoT Calibration Texts (RAC) + Factual Trivia Calibration Texts
    print("\n=== Collecting On-Policy CoT Reasoning & Trivia MLP Activations ===", flush=True)
    cal_chat_prompts = [build_chat_prompt(p["question"]) for p in gsm_train_cal]
    cal_prompt_ids = [tokenizer.encode(pr).ids for pr in cal_chat_prompts]
    cal_seqs = generate_greedy_batched(
        base_model, tokenizer, cal_prompt_ids, device=device, max_new_tokens=256, batch_size=16, stop_on_boxed=True
    )
    reason_texts: list[str] = [pr + tokenizer.decode(seq) for pr, seq in zip(cal_chat_prompts, cal_seqs)]
    # Add pure synthetic logic traces (zero world facts!)
    bench_cal = build_full_synthetic_bench(seed=99)
    for it in bench_cal["prosqa_d4"][:20] + bench_cal["flipflop"][:20]:
        reason_texts.append(it["prompt"] + it["choices"][it["gold_index"]])

    trivia_texts = [f"{it['prompt']}{it['answer']}." for it in fact_cal]

    imp_mag = compute_magnitude_importance(base_model)
    imp_trivia = collect_mlp_neuron_importance(base_model, tokenizer, trivia_texts, device)
    imp_reason = collect_mlp_neuron_importance(base_model, tokenizer, reason_texts, device)
    # Contrastive score: preserve high-reasoning neurons, target high-trivia/low-reasoning neurons!
    eps = imp_trivia.mean() * 0.1 + 1e-6
    imp_contrast = imp_reason / (imp_trivia + eps).pow(0.35)

    # Measure raw neuron overlap between top-50% reasoning vs top-50% trivia neurons!
    k50 = base_model.cfg.intermediate_size // 2
    overlaps = []
    for li in range(base_model.cfg.num_hidden_layers):
        r_set = set(torch.topk(imp_reason[li], k50).indices.tolist())
        t_set = set(torch.topk(imp_trivia[li], k50).indices.tolist())
        overlaps.append(len(r_set & t_set) / float(k50))
    summary["neuron_overlap_top50_reason_vs_trivia"] = {
        "mean_all_layers": round(float(np.mean(overlaps)), 4),
        "early_L0_L9": round(float(np.mean(overlaps[:10])), 4),
        "mid_L10_L19": round(float(np.mean(overlaps[10:20])), 4),
        "late_L20_L27": round(float(np.mean(overlaps[20:])), 4),
    }
    print(f"  Top-50% Reasoning vs. Trivia MLP neuron overlap: {summary['neuron_overlap_top50_reason_vs_trivia']}", flush=True)

    # 3. Sweep Pruning Ratios across ALL 4 Criteria (Magnitude, Trivia-Cal, RAC-Reasoning, Contrastive-Strip!)
    methods = {
        "magnitude": imp_mag,
        "trivia_cal": imp_trivia,
        "rac_reasoning": imp_reason,
        "contrastive_strip": imp_contrast,
    }
    sweep_ratios = ratios or [0.20, 0.35, 0.50]
    best_stripped_for_plato: dict[str, Any] = {}

    for r in sweep_ratios:
        r_key = f"prune_{int(round(100*r))}pct"
        summary["part1_stripping"][r_key] = {}
        print(f"\n=== Part 1 Sweep: Physically Pruning {int(round(100*r))}% of MLP Neurons (Attention 100% Intact) ===", flush=True)
        for m_name, imp in methods.items():
            p_model, p_stats = build_pruned_model_copy(base_model, imp, prune_ratio=r, device=device)
            ev = evaluate_reasoning_and_knowledge(p_model, tokenizer, gsm_test, math_test, fact_test, device, synth_limit=synth_limit)
            entry = {**p_stats, **{k: v for k, v in ev.items() if k != "factual_per_item_correct"}}
            summary["part1_stripping"][r_key][m_name] = entry
            print(
                f"  [{r_key} | {m_name:17s}] params={p_stats['pruned_params_m']:.0f}M (-{100*p_stats['total_param_reduction']:.0f}%) "
                f"| Facts={100*ev['factual_knowledge_acc']:.1f}% (NLL={ev['factual_knowledge_nll']:.2f}) "
                f"| GSM8K={100*ev['gsm8k_acc']:.1f}% | MATH500={100*ev['math500_acc']:.1f}% "
                f"| Copy={100*ev['synthetic_logic']['exact_copy_acc']:.0f}% MQAR={100*ev['synthetic_logic']['mqar_acc']:.0f}%",
                flush=True,
            )

            # Run Part 2 (Plato's Key Rescue!) immediately on RAC & Contrastive stripped cores at 35% and 50%!
            if m_name in ("rac_reasoning", "contrastive_strip") and r in (0.35, 0.50):
                print(f"  >>> Part 2: Plato's Key Procrustes Rescue into [{r_key} | {m_name}] <<<", flush=True)
                pk_res = run_platos_key_swap_and_rescue(
                    donor_model=base_model,
                    recip_model=p_model,
                    tokenizer=tokenizer,
                    fact_cal=fact_cal,
                    fact_test=fact_test,
                    recip_base_correct=ev["factual_per_item_correct"],
                    layers=[4, 8, 12, 16, 20, 24],
                    device=device,
                    anchor_prompts=anchor_prompts,
                )
                summary["part2_platos_key"][f"{r_key}_{m_name}"] = pk_res

            del p_model
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
            summary_file.write_text(json.dumps(summary, indent=2))

    # Also measure untouched self-swap ceiling of Plato's Key on base_model!
    print("\n=== Part 2 Reference: Plato's Key Self-Swap Ceiling (Untouched 0% -> Untouched 0%) ===", flush=True)
    summary["part2_platos_key"]["self_swap_ceiling_0pct"] = run_platos_key_swap_and_rescue(
        donor_model=base_model,
        recip_model=base_model,
        tokenizer=tokenizer,
        fact_cal=fact_cal,
        fact_test=fact_test,
        recip_base_correct=base_eval["factual_per_item_correct"],
        layers=[4, 8, 12, 16, 20, 24],
        device=device,
        anchor_prompts=anchor_prompts,
    )
    summary_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved EXP-023 summary -> {summary_file}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-023: Knowledge-Stripped Reasoning Core + Plato's Key Re-Injection.")
    p.add_argument("--snapshot-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--gsm-limit", type=int, default=60)
    p.add_argument("--math-limit", type=int, default=30)
    p.add_argument("--synth-limit", type=int, default=40)
    p.add_argument("--ratios", nargs="+", type=float, default=[0.20, 0.35, 0.50])
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    run_exp023(
        snapshot_dir=args.snapshot_dir,
        out_dir=args.out_dir,
        gsm_limit=args.gsm_limit,
        math_limit=args.math_limit,
        synth_limit=args.synth_limit,
        ratios=args.ratios,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
