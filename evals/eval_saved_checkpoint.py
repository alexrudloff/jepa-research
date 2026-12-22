"""Unified apples-to-apples evaluator for saved JepaLlamaLM and HCJepaLM checkpoints.

Evaluates any saved training checkpoint against the exact same FineWeb-Edu validation split,
group-32 INT4 weight PTQ drift, Synthetic Truth Bench probes, and Tier-0 representation geometry
used for the official HuggingFaceTB/SmolLM2-135M baseline (`evals/benchmark_smollm2.py`).

Usage:
  python -m evals.eval_saved_checkpoint --ckpt runs/exp001g_champ_30m_12m/checkpoints/jepa_crossdepth_infonce_k2.pt \
      --val-bin data/fineweb_edu_20m/val.bin --device mps
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from evals.benchmark_smollm2 import evaluate_choice_task, evaluate_negation_contrast
from evals.diagnostics import run_tier0_health_check
from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.data import MemmapTokenDataset
from jepa_lm.model import JepaLlamaLM
from jepa_lm.quant import int4_quantized_weights
from jepa_lm.train_bakeoff import select_device


def _load_tokenizer(repo_id: str = "HuggingFaceTB/SmolLM2-135M") -> Tokenizer:
    try:
        tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json", local_files_only=True)
    except Exception:
        tok_path = hf_hub_download(repo_id=repo_id, filename="tokenizer.json")
    return Tokenizer.from_file(tok_path)


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: str | Path,
    val_bin: str | Path,
    device: torch.device,
    eval_batches: int = 24,
    batch_size: int = 8,
    seq_len: int = 256,
    synth_limit: int = 40,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model_cfg = ModelConfig(**ckpt["model_cfg"])
    jepa_cfg = JepaConfig(**ckpt["jepa_cfg"])
    model = JepaLlamaLM(model_cfg, jepa_cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(device).eval()

    tokenizer = _load_tokenizer()
    val_ds = MemmapTokenDataset(val_bin, seq_len=seq_len)
    use_amp = device.type in ("cuda", "mps")

    rng = np.random.default_rng(999)
    ntp_l, slice4_l = [], []
    h_all = []
    for i in range(eval_batches):
        x = val_ds.sample_batch(batch_size, rng, device)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = model(x, labels=x)
                h_m = model.encode_hidden(x, layer=model.jepa_layer) if i < 4 else None
        else:
            out = model(x, labels=x)
            h_m = model.encode_hidden(x, layer=model.jepa_layer) if i < 4 else None
        ntp_l.append(float(out.ntp_loss.item()))
        l4 = out.logits[:, 3:-1, :].contiguous()
        t4 = x[:, 4:].contiguous()
        slice4_l.append(float(F.cross_entropy(l4.view(-1, l4.size(-1)).float(), t4.view(-1)).item()))
        if h_m is not None:
            h_all.append(h_m.reshape(-1, model_cfg.hidden_size).cpu().float().numpy())

    rng_q = np.random.default_rng(999)
    q_l = []
    with int4_quantized_weights(model, group_size=32):
        for _ in range(eval_batches):
            xq = val_ds.sample_batch(batch_size, rng_q, device)
            if use_amp:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    oq = model(xq, labels=xq)
            else:
                oq = model(xq, labels=xq)
            q_l.append(float(oq.ntp_loss.item()))

    h_mat = np.concatenate(h_all, axis=0)
    if h_mat.shape[0] > 2048:
        h_mat = h_mat[np.linspace(0, h_mat.shape[0] - 1, 2048, dtype=int)]
    health = run_tier0_health_check(h_mat, seed=0)

    bench = build_full_synthetic_bench(seed=42)
    synth = {
        "flipflop_acc": evaluate_choice_task(model, tokenizer, bench["flipflop"], device, synth_limit),
        "mqar_acc": evaluate_choice_task(model, tokenizer, bench["mqar"], device, synth_limit),
        "entity_tracking_acc": evaluate_choice_task(
            model,
            tokenizer,
            [{"prompt": x["query_prompt"], "choices": x["choices"], "gold_index": x["gold_index"]} for x in bench["entity_tracking"]],
            device,
            synth_limit,
        ),
        "prosqa_d4_acc": evaluate_choice_task(model, tokenizer, bench["prosqa_d4"], device, synth_limit),
        "prosqa_d8_ood_acc": evaluate_choice_task(model, tokenizer, bench["prosqa_d8_ood"], device, synth_limit),
        "negation_contrast": evaluate_negation_contrast(model, tokenizer, bench["negation_contrast"], device, synth_limit),
        "exact_copy_acc": evaluate_choice_task(model, tokenizer, bench["exact_copy"], device, synth_limit),
    }

    val_ntp = float(np.mean(ntp_l))
    val_int4 = float(np.mean(q_l))
    return {
        "ckpt": str(ckpt_path),
        "params": model.num_parameters(False),
        "kv_cache_mb_per_1k_bf16": round(model.kv_cache_bytes_per_1k_tokens(2) / (1024**2), 3),
        "val_ntp_loss": val_ntp,
        "val_ntp_slice4": float(np.mean(slice4_l)),
        "val_ppl": float(math.exp(min(val_ntp, 20.0))),
        "val_ntp_int4": val_int4,
        "val_ppl_int4": float(math.exp(min(val_int4, 20.0))),
        "int4_ntp_delta": val_int4 - val_ntp,
        "tier0_metrics": health.metrics,
        "tier0_alerts": health.alerts,
        "synthetic_bench": synth,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate saved JepaLlamaLM checkpoint on FineWeb-Edu + Synthetic Bench.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--eval-batches", type=int, default=24)
    p.add_argument("--synth-limit", type=int, default=40)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    res = evaluate_checkpoint(
        args.ckpt,
        args.val_bin,
        select_device(args.device),
        eval_batches=args.eval_batches,
        synth_limit=args.synth_limit,
    )
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
