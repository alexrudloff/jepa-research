"""Step-1 Baseline & Clone Benchmark Harness for HuggingFaceTB/SmolLM2-135M (and jepa_lm clones).

Loads SmolLM2-135M directly into our own `JepaLlamaLM` (strict=True weight parity!) and evaluates:
  1. Synthetic Truth Bench (Flip-Flop, MQAR, Entity Tracking, ProsQA d4 & d8 OOD,
     Negation Contrast Consistency, Exact Copy).
  2. Layer-0 Representation Health & Centroid-Blur Geometry at mid-layer (RankMe, alpha-ReQ,
     IsoScore, SIGReg, multi-completion centroid spread on 64x8 probes).
  3. Consumer-Hardware Efficiency Scorecard (param count, KV-cache MB/1K tokens, tokens/sec,
     and simulated per-group INT4 latent quantization drift).

Usage:
  python -m evals.benchmark_smollm2 --out runs/smollm2_135m_baseline.json
"""

from __future__ import annotations

import argparse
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
import torch.nn.functional as F

from evals.diagnostics import (
    centroid_blur_diagnostics,
    quantization_representation_drift,
    run_tier0_health_check,
)
from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.model import JepaLlamaLM
from jepa_lm.smollm2_weights import encode_text, load_smollm2_135m


@torch.no_grad()
def _choice_logprob(
    model: JepaLlamaLM,
    tokenizer: Any,
    prompt: str,
    choice: str,
    device: torch.device,
) -> float:
    p_ids = encode_text(tokenizer, prompt)
    c_ids = encode_text(tokenizer, choice)
    if not p_ids or not c_ids:
        return -1e9
    full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
    logits = model(full).logits[0]  # (T, V)
    start = len(p_ids) - 1
    end = len(p_ids) + len(c_ids) - 1
    log_probs = F.log_softmax(logits[start:end].float(), dim=-1)
    target = torch.tensor(c_ids, dtype=torch.long, device=device)
    return float(log_probs.gather(-1, target.unsqueeze(-1)).mean().item())


def evaluate_choice_task(
    model: JepaLlamaLM,
    tokenizer: Any,
    items: list[dict[str, Any]],
    device: torch.device,
    limit: int | None = None,
) -> float:
    subset = items[:limit] if limit else items
    correct = 0
    for item in subset:
        scores = [_choice_logprob(model, tokenizer, item["prompt"], c, device) for c in item["choices"]]
        if int(np.argmax(scores)) == int(item["gold_index"]):
            correct += 1
    return correct / max(len(subset), 1)


def evaluate_negation_contrast(
    model: JepaLlamaLM,
    tokenizer: Any,
    items: list[dict[str, Any]],
    device: torch.device,
    limit: int | None = None,
) -> dict[str, float]:
    subset = items[:limit] if limit else items
    pos_ok = 0
    neg_ok = 0
    both_ok = 0
    for item in subset:
        p_scores = [_choice_logprob(model, tokenizer, item["positive_prompt"], c, device) for c in item["choices"]]
        n_scores = [_choice_logprob(model, tokenizer, item["negative_prompt"], c, device) for c in item["choices"]]
        p_right = int(np.argmax(p_scores)) == int(item["pos_gold_index"])
        n_right = int(np.argmax(n_scores)) == int(item["neg_gold_index"])
        pos_ok += int(p_right)
        neg_ok += int(n_right)
        both_ok += int(p_right and n_right)
    n = max(len(subset), 1)
    return {
        "positive_acc": pos_ok / n,
        "negated_acc": neg_ok / n,
        "contrast_consistency": both_ok / n,
    }


@torch.no_grad()
def evaluate_geometry_and_centroid_spread(
    model: JepaLlamaLM,
    tokenizer: Any,
    centroid_items: list[dict[str, Any]],
    device: torch.device,
    limit: int = 48,
) -> dict[str, Any]:
    """Measure mid-layer representation health, multi-completion spread, and simulated INT4 drift."""
    subset = centroid_items[:limit]
    prefix_vecs: list[np.ndarray] = []
    target_sets: list[np.ndarray] = []

    mid_idx = max(1, (2 * model.model_cfg.num_hidden_layers) // 3)
    for item in subset:
        p_ids = torch.tensor([encode_text(tokenizer, item["prefix"])], dtype=torch.long, device=device)
        p_vec = model.encode_hidden(p_ids, layer=mid_idx)[0, -1].float().cpu().numpy()
        prefix_vecs.append(p_vec)

        c_vecs = []
        for comp in item["valid_completions"]:
            c_ids = torch.tensor([encode_text(tokenizer, comp)], dtype=torch.long, device=device)
            c_vecs.append(model.encode_hidden(c_ids, layer=mid_idx)[0].mean(dim=0).float().cpu().numpy())
        target_sets.append(np.stack(c_vecs, axis=0))

    p_mat = np.stack(prefix_vecs, axis=0)  # (M, D)
    t_tensor = np.stack(target_sets, axis=0)  # (M, K, D)
    flat_t = t_tensor.reshape(-1, t_tensor.shape[-1])

    health = run_tier0_health_check(flat_t, seed=0)
    cb = centroid_blur_diagnostics(p_mat, t_tensor)

    # Simulated per-group symmetric INT4 quantization drift (group size 64)
    g = 64
    pad = (g - (flat_t.shape[1] % g)) % g
    arr = np.pad(flat_t, ((0, 0), (0, pad))) if pad else flat_t
    grouped = arr.reshape(arr.shape[0], -1, g)
    scales = np.maximum(np.max(np.abs(grouped), axis=-1, keepdims=True) / 7.0, 1e-8)
    quant = np.round(grouped / scales).clip(-7, 7) * scales
    quant_flat = quant.reshape(arr.shape[0], -1)[:, : flat_t.shape[1]]
    q_drift = quantization_representation_drift(flat_t, quant_flat)

    return {
        "mid_layer_index": mid_idx,
        "tier0_metrics": health.metrics,
        "tier0_alerts": health.alerts,
        "centroid_blur_baseline": cb,
        "simulated_int4_latent_drift": q_drift,
    }


@torch.no_grad()
def evaluate_val_bpb(
    model: JepaLlamaLM,
    val_bin: str | Path,
    seq_len: int,
    num_batches: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Compute held-out validation NLL and perplexity on a packed uint16 shard."""
    from jepa_lm.data import MemmapTokenDataset

    ds = MemmapTokenDataset(val_bin, seq_len=seq_len)
    rng = np.random.default_rng(123)
    losses = []
    t0 = time.perf_counter()
    for _ in range(num_batches):
        x = ds.sample_batch(batch_size, rng, device)
        out = model(x, labels=x)
        losses.append(float(out.ntp_loss.item()))
    dt = time.perf_counter() - t0
    mean_nll = float(np.mean(losses))
    tok_per_sec = (num_batches * batch_size * seq_len) / max(dt, 1e-6)
    return {
        "val_ntp_loss": mean_nll,
        "val_ppl": float(math.exp(min(mean_nll, 20.0))),
        "eval_tokens_per_sec": round(tok_per_sec, 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark HuggingFaceTB/SmolLM2-135M directly in JepaLlamaLM.")
    p.add_argument("--model", type=str, default="HuggingFaceTB/SmolLM2-135M")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--limit", type=int, default=40, help="Max items per synthetic probe")
    p.add_argument("--val-bin", type=str, default=None, help="Optional packed FineWeb-Edu val.bin")
    p.add_argument("--out", type=str, default="runs/smollm2_135m_baseline.json")
    args = p.parse_args()

    if args.device == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    else:
        device = torch.device(args.device)

    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    model, tokenizer = load_smollm2_135m(args.model, device=device, dtype=dtype)

    bench = build_full_synthetic_bench(seed=42)
    t0 = time.perf_counter()
    results: dict[str, Any] = {
        "model": args.model,
        "device": str(device),
        "dtype": str(dtype),
        "params": model.num_parameters(trainable_only=False),
        "kv_cache_mb_per_1k_bf16": round(model.kv_cache_bytes_per_1k_tokens(2) / (1024**2), 3),
        "synthetic_bench": {
            "flipflop_acc": evaluate_choice_task(model, tokenizer, bench["flipflop"], device, args.limit),
            "mqar_acc": evaluate_choice_task(model, tokenizer, bench["mqar"], device, args.limit),
            "entity_tracking_acc": evaluate_choice_task(
                model,
                tokenizer,
                [{"prompt": x["query_prompt"], "choices": x["choices"], "gold_index": x["gold_index"]} for x in bench["entity_tracking"]],
                device,
                args.limit,
            ),
            "prosqa_d4_acc": evaluate_choice_task(model, tokenizer, bench["prosqa_d4"], device, args.limit),
            "prosqa_d8_ood_acc": evaluate_choice_task(model, tokenizer, bench["prosqa_d8_ood"], device, args.limit),
            "negation_contrast": evaluate_negation_contrast(model, tokenizer, bench["negation_contrast"], device, args.limit),
            "exact_copy_acc": evaluate_choice_task(model, tokenizer, bench["exact_copy"], device, args.limit),
        },
        "geometry": evaluate_geometry_and_centroid_spread(model, tokenizer, bench["centroid_blur"], device, min(args.limit, 48)),
    }
    if args.val_bin:
        results["fineweb_val"] = evaluate_val_bpb(model, args.val_bin, seq_len=512, num_batches=8, batch_size=4, device=device)
    results["wall_clock_sec"] = round(time.perf_counter() - t0, 2)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
