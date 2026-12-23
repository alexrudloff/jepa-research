"""Zero-bloat EleutherAI-compatible downstream LLM benchmark suite (HellaSwag, PIQA, ARC, WinoGrande, LAMBADA).

Uses only `huggingface_hub` + `polars` + `tokenizers` + `torch` (zero `lm-eval` / `datasets` bloat),
matching EleutherAI lm-evaluation-harness prompt formatting and `acc_norm` (byte/char length-normalized
log-likelihood) scoring so results are directly comparable to published SmolLM2-135M / OLMo baselines.

Usage:
  python -m evals.downstream_bench --ckpt runs/exp019_triple_crown_135m_50m/checkpoints/jepa_triple_crown_158b.pt \
      --limit 500 --device mps
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.model import JepaLlamaLM
from jepa_lm.train_bakeoff import select_device


def _hf_cached_download(repo_id: str, filename: str, repo_type: str | None = None) -> str:
    kw: dict[str, Any] = {"repo_type": repo_type} if repo_type else {}
    try:
        return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True, **kw)
    except Exception:
        return hf_hub_download(repo_id=repo_id, filename=filename, **kw)


def _clean_hellaswag(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text.strip()


def load_hellaswag(limit: int | None = None) -> list[dict[str, Any]]:
    path = _hf_cached_download("Rowan/hellaswag", "data/validation-00000-of-00001.parquet", repo_type="dataset")
    df = pl.read_parquet(path)
    items: list[dict[str, Any]] = []
    for row in df.iter_rows(named=True):
        ctx_b = row["ctx_b"]
        ctx = _clean_hellaswag(f"{row['activity_label']}: {row['ctx_a']} {ctx_b[:1].upper() + ctx_b[1:] if ctx_b else ''}")
        endings = [" " + _clean_hellaswag(e) for e in row["endings"]]
        items.append({"prompt": ctx, "choices": endings, "gold": int(row["label"])})
        if limit and len(items) >= limit:
            break
    return items


def load_arc(split_name: str = "ARC-Easy", limit: int | None = None) -> list[dict[str, Any]]:
    path = _hf_cached_download("allenai/ai2_arc", f"{split_name}/test-00000-of-00001.parquet", repo_type="dataset")
    df = pl.read_parquet(path)
    items: list[dict[str, Any]] = []
    for row in df.iter_rows(named=True):
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        if row["answerKey"] not in labels:
            continue
        gold = labels.index(row["answerKey"])
        items.append({
            "prompt": f"Question: {row['question']}\nAnswer:",
            "choices": [" " + t for t in texts],
            "gold": gold,
        })
        if limit and len(items) >= limit:
            break
    return items


def load_piqa(limit: int | None = None) -> list[dict[str, Any]]:
    path = _hf_cached_download("baber/piqa", "piqa_validation.parquet", repo_type="dataset")
    df = pl.read_parquet(path)
    items: list[dict[str, Any]] = []
    for row in df.iter_rows(named=True):
        items.append({
            "prompt": f"Question: {row['goal']}\nAnswer:",
            "choices": [" " + row["sol1"], " " + row["sol2"]],
            "gold": int(row["label"]),
        })
        if limit and len(items) >= limit:
            break
    return items


def load_winogrande(limit: int | None = None) -> list[dict[str, Any]]:
    path = _hf_cached_download("allenai/winogrande", "winogrande_debiased/validation-00000-of-00001.parquet", repo_type="dataset")
    df = pl.read_parquet(path)
    items: list[dict[str, Any]] = []
    for row in df.iter_rows(named=True):
        sent = row["sentence"]
        if "_" not in sent:
            continue
        idx = sent.index("_")
        prefix = sent[:idx].strip()
        suffix = sent[idx + 1 :]
        if not suffix:
            continue
        c1 = f"{prefix} {row['option1']}".strip()
        c2 = f"{prefix} {row['option2']}".strip()
        items.append({
            "contexts": [c1, c2],
            "continuation": suffix,
            "gold": int(row["answer"]) - 1,
        })
        if limit and len(items) >= limit:
            break
    return items


def load_lambada(limit: int | None = None) -> list[dict[str, Any]]:
    path = _hf_cached_download("EleutherAI/lambada_openai", "data/lambada_test_en.jsonl", repo_type="dataset")
    items: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            text = json.loads(line)["text"].strip()
            parts = text.rsplit(" ", 1)
            if len(parts) != 2:
                continue
            items.append({"prompt": parts[0], "target": " " + parts[1]})
            if limit and len(items) >= limit:
                break
    return items


@torch.no_grad()
def _score_continuations_batched(
    model: JepaLlamaLM,
    pairs: list[tuple[list[int], list[int]]],
    device: torch.device,
    max_seq_len: int = 512,
    batch_size: int = 16,
) -> tuple[list[float], list[bool]]:
    """Compute exact sum log-prob and greedy exact match for each `(prompt_ids, cont_ids)` pair."""
    use_amp = device.type in ("cuda", "mps")
    sum_lps: list[float] = []
    exact_matches: list[bool] = []

    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        seqs: list[list[int]] = []
        spans: list[tuple[int, int]] = []  # (cont_start, cont_end) in seq
        for p_ids, c_ids in chunk:
            if not c_ids:
                seqs.append(p_ids[-max_seq_len:] if p_ids else [0])
                spans.append((0, 0))
                continue
            if len(p_ids) + len(c_ids) > max_seq_len:
                keep_p = max(1, max_seq_len - len(c_ids))
                p_use = p_ids[-keep_p:]
                c_use = c_ids[: max_seq_len - len(p_use)]
            else:
                p_use, c_use = p_ids, c_ids
            seqs.append(p_use + c_use)
            spans.append((len(p_use), len(p_use) + len(c_use)))

        max_l = max(len(s) for s in seqs)
        inp = torch.zeros((len(seqs), max_l), dtype=torch.long, device=device)
        for bi, s in enumerate(seqs):
            inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)

        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits = model(inp).logits.float()
        else:
            logits = model(inp).logits.float()

        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)  # predicts pos 1..max_l-1
        preds = logits[:, :-1, :].argmax(dim=-1)

        for bi, (cs, ce) in enumerate(spans):
            if ce <= cs or cs == 0:
                sum_lps.append(-1e9)
                exact_matches.append(False)
                continue
            tgt = inp[bi, cs:ce]
            lp_slice = log_probs[bi, cs - 1 : ce - 1, :]
            tok_lps = lp_slice.gather(1, tgt.unsqueeze(1)).squeeze(1)
            sum_lps.append(float(tok_lps.sum().item()))
            exact_matches.append(bool(torch.equal(preds[bi, cs - 1 : ce - 1], tgt)))

        del logits, log_probs, preds, inp
        if device.type == "mps" and ((start // batch_size) + 1) % 20 == 0:
            torch.mps.empty_cache()

    return sum_lps, exact_matches


def evaluate_mc_task(
    model: JepaLlamaLM,
    tokenizer: Tokenizer,
    items: list[dict[str, Any]],
    device: torch.device,
    max_seq_len: int = 512,
    batch_size: int = 16,
) -> dict[str, float]:
    """Evaluate multiple-choice benchmark returning EleutherAI `acc` and `acc_norm`."""
    pairs: list[tuple[list[int], list[int]]] = []
    meta: list[tuple[int, int, int]] = []  # (item_idx, choice_idx, char_len)
    for idx, it in enumerate(items):
        p_ids = tokenizer.encode(it["prompt"]).ids
        for ci, ch in enumerate(it["choices"]):
            full_ids = tokenizer.encode(it["prompt"] + ch).ids
            # Preserve exact BPE boundary tokenization of continuation
            if len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids:
                c_ids = full_ids[len(p_ids) :]
            else:
                c_ids = tokenizer.encode(ch).ids
            pairs.append((p_ids, c_ids))
            meta.append((idx, ci, max(len(ch.strip()), 1)))

    lps, _ = _score_continuations_batched(model, pairs, device, max_seq_len=max_seq_len, batch_size=batch_size)
    raw_scores: list[list[float]] = [[] for _ in items]
    norm_scores: list[list[float]] = [[] for _ in items]
    for lp, (idx, _ci, clen) in zip(lps, meta):
        raw_scores[idx].append(lp)
        norm_scores[idx].append(lp / float(clen))

    acc = sum(int(np.argmax(raw_scores[i]) == items[i]["gold"]) for i in range(len(items))) / max(len(items), 1)
    acc_norm = sum(int(np.argmax(norm_scores[i]) == items[i]["gold"]) for i in range(len(items))) / max(len(items), 1)
    return {"acc": round(float(acc), 4), "acc_norm": round(float(acc_norm), 4), "n": float(len(items))}


def evaluate_winogrande(
    model: JepaLlamaLM,
    tokenizer: Tokenizer,
    items: list[dict[str, Any]],
    device: torch.device,
    max_seq_len: int = 512,
    batch_size: int = 16,
) -> dict[str, float]:
    """EleutherAI WinoGrande evaluation (scores shared suffix conditioned on option1 vs option2)."""
    pairs: list[tuple[list[int], list[int]]] = []
    for it in items:
        for ctx in it["contexts"]:
            p_ids = tokenizer.encode(ctx).ids
            full_ids = tokenizer.encode(ctx + it["continuation"]).ids
            c_ids = full_ids[len(p_ids) :] if (len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids) else tokenizer.encode(it["continuation"]).ids
            pairs.append((p_ids, c_ids))
    lps, _ = _score_continuations_batched(model, pairs, device, max_seq_len=max_seq_len, batch_size=batch_size)
    correct = 0
    for i, it in enumerate(items):
        s0, s1 = lps[2 * i], lps[2 * i + 1]
        if (0 if s0 >= s1 else 1) == it["gold"]:
            correct += 1
    return {"acc": round(float(correct) / max(len(items), 1), 4), "n": float(len(items))}


def evaluate_lambada(
    model: JepaLlamaLM,
    tokenizer: Tokenizer,
    items: list[dict[str, Any]],
    device: torch.device,
    max_seq_len: int = 512,
    batch_size: int = 16,
) -> dict[str, float]:
    """EleutherAI LAMBADA-OpenAI exact last-word accuracy and perplexity."""
    pairs: list[tuple[list[int], list[int]]] = []
    for it in items:
        p_ids = tokenizer.encode(it["prompt"]).ids
        full_ids = tokenizer.encode(it["prompt"] + it["target"]).ids
        c_ids = full_ids[len(p_ids) :] if (len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids) else tokenizer.encode(it["target"]).ids
        pairs.append((p_ids, c_ids))
    lps, exacts = _score_continuations_batched(model, pairs, device, max_seq_len=max_seq_len, batch_size=batch_size)
    valid_lps = [lp for lp in lps if lp > -1e8]
    mean_nll = float(-np.mean(valid_lps)) if valid_lps else 20.0
    return {
        "acc": round(float(np.mean(exacts)), 4),
        "ppl": round(float(math.exp(min(mean_nll, 20.0))), 2),
        "nll": round(mean_nll, 4),
        "n": float(len(items)),
    }


def evaluate_all_downstream(
    model: JepaLlamaLM,
    tokenizer: Tokenizer,
    device: torch.device,
    limit: int | None = 500,
    max_seq_len: int = 512,
    batch_size: int = 16,
) -> dict[str, Any]:
    model.eval()
    results = {
        "hellaswag": evaluate_mc_task(model, tokenizer, load_hellaswag(limit), device, max_seq_len, batch_size),
        "arc_easy": evaluate_mc_task(model, tokenizer, load_arc("ARC-Easy", limit), device, max_seq_len, batch_size),
        "arc_challenge": evaluate_mc_task(model, tokenizer, load_arc("ARC-Challenge", limit), device, max_seq_len, batch_size),
        "piqa": evaluate_mc_task(model, tokenizer, load_piqa(limit), device, max_seq_len, batch_size),
        "winogrande": evaluate_winogrande(model, tokenizer, load_winogrande(limit), device, max_seq_len, batch_size),
        "lambada_openai": evaluate_lambada(model, tokenizer, load_lambada(limit), device, max_seq_len, batch_size),
    }
    avg_5task = float(
        np.mean([
            results["hellaswag"]["acc_norm"],
            results["arc_easy"]["acc_norm"],
            results["arc_challenge"]["acc_norm"],
            results["piqa"]["acc_norm"],
            results["winogrande"]["acc"],
        ])
    )
    results["avg_5task_acc"] = round(avg_5task, 4)
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate saved JepaLlamaLM checkpoint on 6 standard LLM benchmarks.")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--limit", type=int, default=500, help="Max examples per benchmark (0 = full split)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    device = select_device(args.device)
    tok_path = _hf_cached_download("HuggingFaceTB/SmolLM2-135M", "tokenizer.json")
    tokenizer = Tokenizer.from_file(tok_path)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = ModelConfig(**ckpt["model_cfg"])
    jcfg = JepaConfig(**ckpt["jepa_cfg"])
    model = JepaLlamaLM(mcfg, jcfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(device).eval()

    limit = args.limit if args.limit > 0 else None
    res = evaluate_all_downstream(model, tokenizer, device, limit=limit, max_seq_len=args.max_seq_len, batch_size=args.batch_size)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
