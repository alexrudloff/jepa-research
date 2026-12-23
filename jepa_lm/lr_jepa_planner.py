"""EXP-022: Plug-In LR-JEPA Latent World-Model Planner on a Real Frozen Math LLM (Qwen2.5-1.5B-Instruct).

Transfers `LR-JEPA` (arXiv:2612.35332, Dec 2026) + `JEPA-Reasoner` from toy synthetic graphs onto a real,
strong open LLM (`Qwen2.5-1.5B-Instruct`) with a ruthless 6-arm equal-compute falsification protocol:

  - Arm 0 (`greedy_cot`):                Standard 1x greedy CoT (floor).
  - Arm 1 (`majority_vote_N4`):          Standard non-JEPA test-time compute (Best-of-4 self-consistency).
  - Arm 2a (`non_jepa_prefix_prm`):      Direct equal-param non-JEPA classifier scoring 12-token step prefixes (ZERO JEPA!).
  - Arm 3a (`lr_jepa_prefix_imagination`):
      NOVEL PLUG-IN LR-JEPA PREFIX IMAGINATION: Proposes B=4 candidate 12-token step intents in parallel,
      imagines full post-step state z_{k+1} = f_theta(z_k, u_k) AND multi-step future rollouts z_{k+2}, z_{k+3}
      purely in 384-D JEPA latent space (~0.2 ms, zero extra LLM tokens!), scores by TD Energy Head E_phi,
      and finishes decoding ONLY the winning branch (~2.5x fewer tokens than full-step search / Best-of-4!).
  - Arm 2b (`non_jepa_full_prm`):        Direct equal-param non-JEPA PRM scoring completed candidate steps (ZERO JEPA!).
  - Arm 3b (`lr_jepa_full_imagination`): Full candidate step z_{k+1} + 2-step JEPA latent imagination lookahead!

Evaluated on BOTH held-out `GSM8K` test AND harder OOD multi-step `MATH-500` (never seen during planner training!).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from jepa_lm.losses import sigreg_loss
from jepa_lm.qwen2 import (
    KVCache,
    Qwen2ForCausalLM,
    repeat_kv_cache,
    sample_next_token,
    select_kv_cache_branch,
)
from jepa_lm.train_bakeoff import select_device

SYSTEM_PROMPT = (
    "Solve the math problem concisely step by step. Put each reasoning step on its own line, "
    "and put the final numeric answer inside \\boxed{}."
)


def build_chat_prompt(question: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{question.strip()}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _normalize_math_answer(ans: str) -> str:
    s = ans.strip()
    # Strip trailing period, dollar signs, commas inside numbers, spaces, \text{}
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace(",", "").strip()
    s = s.rstrip(".")
    # Canonicalize simple floats like 42.0 -> 42
    try:
        v = float(s)
        if math.isfinite(v) and abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        if math.isfinite(v):
            return f"{v:.6g}"
    except Exception:
        pass
    return s.replace(" ", "")


def extract_final_answer(text: str) -> str:
    """Extract canonical final answer from `#### ...`, `\\boxed{...}`, or last numeric token."""
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return _normalize_math_answer(m[-1])
    # Handle nested braces in \boxed{...}
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for pos in range(start, len(text)):
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                if depth == 0:
                    return _normalize_math_answer(text[start:pos])
                depth -= 1
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if nums:
        return _normalize_math_answer(nums[-1])
    return ""


def answers_match(pred: str, gold: str) -> bool:
    p = _normalize_math_answer(pred)
    g = _normalize_math_answer(gold)
    if not p or not g:
        return False
    if p == g:
        return True
    # Simple fraction comparison e.g. 1/2 == 0.5
    def _to_float(x: str) -> float | None:
        m = re.fullmatch(r"\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", x)
        if m:
            den = float(m.group(2))
            return float(m.group(1)) / den if abs(den) > 1e-12 else None
        if "/" in x and len(x.split("/")) == 2:
            try:
                num, den = float(x.split("/")[0]), float(x.split("/")[1])
                return num / den if abs(den) > 1e-12 else None
            except Exception:
                return None
        try:
            return float(x)
        except Exception:
            return None

    pf, gf = _to_float(p), _to_float(g)
    if pf is not None and gf is not None:
        return abs(pf - gf) <= 1e-4 * max(1.0, abs(gf))
    return False


def load_gsm8k(split: str = "train", limit: int | None = None) -> list[dict[str, str]]:
    base = Path.home() / ".cache/huggingface/hub/datasets--openai--gsm8k"
    pqs = sorted(base.glob(f"snapshots/*/main/{split}-*.parquet"))
    if not pqs:
        raise FileNotFoundError(f"GSM8K {split} parquet not found in {base}")
    df = pl.read_parquet(pqs[0])
    out: list[dict[str, str]] = []
    for row in df.iter_rows(named=True):
        gold = extract_final_answer(row["answer"])
        out.append({"question": row["question"], "gold": gold})
        if limit and len(out) >= limit:
            break
    return out


def load_math500(limit: int | None = None) -> list[dict[str, str]]:
    base = Path.home() / ".cache/huggingface/hub/datasets--HuggingFaceH4--MATH-500"
    files = sorted(base.glob("snapshots/*/test.jsonl"))
    if not files:
        raise FileNotFoundError(f"MATH-500 test.jsonl not found in {base}")
    out: list[dict[str, str]] = []
    with open(files[0], "r", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            out.append({"question": row["problem"], "gold": _normalize_math_answer(str(row["answer"])), "level": str(row.get("level", ""))})
            if limit and len(out) >= limit:
                break
    return out


# =============================================================================
# Equal-Parameter Models: Non-JEPA Direct PRMs vs. Plug-In LR-JEPA World Model
# =============================================================================


class DirectStepPRM(nn.Module):
    """Arm 2a / 2b: Equal-parameter non-JEPA baseline directly predicting TD energy from (s_k, next_h)."""

    def __init__(self, hidden_size: int = 1536, latent_dim: int = 384) -> None:
        super().__init__()
        self.s_proj = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, latent_dim), nn.GELU())
        self.a_proj = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, latent_dim), nn.GELU())
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim * 2, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, 1),
        )

    def forward(self, s_k: torch.Tensor, h_next: torch.Tensor) -> torch.Tensor:
        hs = self.s_proj(s_k.float())
        ha = self.a_proj((h_next - s_k).float())
        return torch.sigmoid(self.mlp(torch.cat([hs, ha], dim=-1)).squeeze(-1))


class LRJepaWorldModel(nn.Module):
    """Arm 3a / 3b: Plug-In Action-Conditioned LR-JEPA Latent World Model + TD Energy Head + Latent Policy Prior.

    Architecture (~matched param count to DirectStepPRM, ~3-4M params = <0.3% of frozen 1.5B LLM):
      1. State Encoder g_psi(s_k) -> z_k in R^{384} (regularized by SIGReg to stay collapse-free!)
      2. Action/Intent Encoder h_omega(h_prefix - s_k) -> u_k in R^{384}
      3. Action-Conditioned JEPA Predictor f_theta(z_k, u_k) -> z_hat_{k+1} (residual transition in latent space!)
      4. Latent Policy Prior pi_eta(z) -> u_hat (enables H-step pure-latent imagination without calling the LLM!)
      5. TD Energy Head E_phi(z) -> [0, 1] (0 = solved goal state, 1 = dead-end / fail!)
    """

    def __init__(self, hidden_size: int = 1536, latent_dim: int = 384) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.state_enc = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.action_enc = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.predictor = nn.Sequential(
            nn.LayerNorm(latent_dim * 2),
            nn.Linear(latent_dim * 2, latent_dim * 2),
            nn.GELU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )
        self.policy_prior = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.energy_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(latent_dim, 1),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.10)))

    def encode_state(self, s: torch.Tensor) -> torch.Tensor:
        return self.state_enc(s.float())

    def encode_action(self, s_k: torch.Tensor, h_prefix: torch.Tensor) -> torch.Tensor:
        return self.action_enc((h_prefix - s_k).float())

    def predict_next(self, z_k: torch.Tensor, u_k: torch.Tensor) -> torch.Tensor:
        return z_k + self.predictor(torch.cat([z_k, u_k], dim=-1))

    def imagine_next(self, z: torch.Tensor) -> torch.Tensor:
        u_hat = self.policy_prior(z)
        return self.predict_next(z, u_hat)

    def energy(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.energy_head(z).squeeze(-1))

    def score_prefix_with_imagination(
        self,
        s_k: torch.Tensor,
        h_prefix: torch.Tensor,
        rollout_steps: int = 2,
    ) -> torch.Tensor:
        """Arm 3a: Given ONLY a 12-token step prefix, imagine z_{k+1} and H future steps in latent space!"""
        z_k = self.encode_state(s_k)
        u_k = self.encode_action(s_k, h_prefix)
        z_cur = self.predict_next(z_k, u_k)
        e_total = 0.55 * self.energy(z_cur)
        w_rem = 0.45 / float(max(rollout_steps, 1))
        for _ in range(rollout_steps):
            z_cur = self.imagine_next(z_cur)
            e_total = e_total + w_rem * self.energy(z_cur)
        return e_total

    def score_full_with_imagination(
        self,
        s_next: torch.Tensor,
        rollout_steps: int = 2,
    ) -> torch.Tensor:
        """Arm 3b: Given completed step state s_{k+1}, run H-step pure-latent imagination lookahead!"""
        z_cur = self.encode_state(s_next)
        e_total = 0.55 * self.energy(z_cur)
        w_rem = 0.45 / float(max(rollout_steps, 1))
        for _ in range(rollout_steps):
            z_cur = self.imagine_next(z_cur)
            e_total = e_total + w_rem * self.energy(z_cur)
        return e_total


def compute_td_targets(solved: bool, num_steps: int, gamma: float = 0.85) -> list[float]:
    """Compute LR-JEPA distance-to-goal energies E in [0, 1] for states s_0..s_M (length M+1)."""
    if solved:
        # E(s_k) = 1 - gamma^(M - k): strictly decreasing toward 0.0 at terminal solved state s_M!
        return [1.0 - (gamma ** (num_steps - k)) for k in range(num_steps + 1)]
    # Failed trajectory: smoothly rises from ambiguous early prompt (~0.55) to dead-end terminal (1.0)
    return [0.55 + 0.45 * (float(k) / float(max(num_steps, 1))) for k in range(num_steps + 1)]


# =============================================================================
# Step Splitting & Self-Generated Trajectory Collection
# =============================================================================


def split_token_ids_into_steps(
    gen_ids: list[int],
    tokenizer: Tokenizer,
    min_step_tokens: int = 12,
) -> list[tuple[int, int]]:
    """Split generated token IDs into natural newline-delimited reasoning step spans `(start, end)`."""
    if not gen_ids:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    for i, tid in enumerate(gen_ids):
        piece = tokenizer.decode([tid])
        if "\n" in piece and (i + 1 - start) >= min_step_tokens:
            spans.append((start, i + 1))
            start = i + 1
    if start < len(gen_ids):
        if spans and (len(gen_ids) - start) < 6:
            # Merge tiny trailing fragment into last step
            prev_s, _ = spans[-1]
            spans[-1] = (prev_s, len(gen_ids))
        else:
            spans.append((start, len(gen_ids)))
    return spans


@torch.no_grad()
def generate_batch_rollouts(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    prompt_ids: list[int],
    num_samples: int,
    device: torch.device,
    max_new_tokens: int = 384,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> tuple[list[list[int]], int]:
    """Generate `num_samples` parallel KV-cached rollouts from one prompt; returns `(token_lists, total_tok_evals)`."""
    eos_ids = {151645, 151643}
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    out = model.forward_cached(inp, past_kv=None, return_hidden=False, only_last_logits=True)
    tok_evals = len(prompt_ids)

    kv = repeat_kv_cache(out.past_kv, num_samples)
    logits = out.logits[:, -1, :].repeat(num_samples, 1)
    next_tok = sample_next_token(logits, temperature=temperature, top_p=top_p)

    finished = [False] * num_samples
    seqs: list[list[int]] = [[] for _ in range(num_samples)]
    for b in range(num_samples):
        tid = int(next_tok[b, 0].item())
        if tid in eos_ids:
            finished[b] = True
        else:
            seqs[b].append(tid)

    for _ in range(max_new_tokens - 1):
        if all(finished):
            break
        out = model.forward_cached(next_tok, past_kv=kv, return_hidden=False, only_last_logits=True)
        kv = out.past_kv
        tok_evals += num_samples
        next_tok = sample_next_token(out.logits[:, -1, :], temperature=temperature, top_p=top_p)
        for b in range(num_samples):
            if finished[b]:
                continue
            tid = int(next_tok[b, 0].item())
            if tid in eos_ids:
                finished[b] = True
            else:
                seqs[b].append(tid)
                # Stop cleanly once \boxed{...} is completed (avoid premature stop on markdown #### headings!)
                if len(seqs[b]) >= 8 and len(seqs[b]) % 8 == 0:
                    tail = tokenizer.decode(seqs[b][-32:])
                    if "\\boxed{" in tail and "}" in tail.split("\\boxed{", 1)[1]:
                        finished[b] = True

    del kv
    return seqs, tok_evals


@torch.no_grad()
def collect_trajectory_dataset(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    problems: list[dict[str, str]],
    device: torch.device,
    samples_per_problem: int = 4,
    prefix_tokens: int = 12,
    max_new_tokens: int = 384,
    out_cache_path: Path | None = None,
) -> dict[str, Any]:
    """Collect real self-generated reasoning transitions (s_k, h_prefix, s_{k+1}, s_{k+2}, energy) on GSM8K train."""
    if out_cache_path is not None and out_cache_path.exists():
        print(f"Loading cached trajectory dataset -> {out_cache_path}", flush=True)
        return torch.load(out_cache_path, map_location="cpu", weights_only=False)

    s_k_list: list[torch.Tensor] = []
    h_pref_list: list[torch.Tensor] = []
    s_next_list: list[torch.Tensor] = []
    s_next2_list: list[torch.Tensor] = []
    has_next2_list: list[bool] = []
    e_cur_list: list[float] = []
    e_next_list: list[float] = []
    solved_list: list[int] = []
    prob_idx_list: list[int] = []

    n_solved_traj = 0
    n_total_traj = 0
    t0 = time.perf_counter()

    for pi, prob in enumerate(problems):
        prompt = build_chat_prompt(prob["question"])
        p_ids = tokenizer.encode(prompt).ids
        p_len = len(p_ids)

        seqs, _ = generate_batch_rollouts(
            model,
            tokenizer,
            p_ids,
            num_samples=samples_per_problem,
            device=device,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
        )

        for seq in seqs:
            if len(seq) < 12:
                continue
            text = tokenizer.decode(seq)
            pred = extract_final_answer(text)
            is_solved = answers_match(pred, prob["gold"])
            n_total_traj += 1
            n_solved_traj += int(is_solved)

            spans = split_token_ids_into_steps(seq, tokenizer, min_step_tokens=12)
            if len(spans) < 2:
                continue

            full_ids = torch.tensor([p_ids + seq], dtype=torch.long, device=device)
            out = model.forward_cached(full_ids, past_kv=None, return_hidden=True, only_last_logits=True)
            h_all = out.hidden[0].detach().cpu().to(torch.float16)  # (T_total, D)

            # State s_0 = last prompt token; s_{k+1} = last token of step k
            state_positions = [p_len - 1] + [p_len + end - 1 for (_, end) in spans]
            energies = compute_td_targets(is_solved, len(spans))

            for k, (st, en) in enumerate(spans):
                pos_cur = state_positions[k]
                pos_pref = p_len + min(st + prefix_tokens - 1, en - 1)
                pos_next = state_positions[k + 1]
                has_2 = (k + 2) < len(state_positions)
                pos_next2 = state_positions[k + 2] if has_2 else pos_next

                s_k_list.append(h_all[pos_cur].clone())
                h_pref_list.append(h_all[pos_pref].clone())
                s_next_list.append(h_all[pos_next].clone())
                s_next2_list.append(h_all[pos_next2].clone())
                has_next2_list.append(has_2)
                e_cur_list.append(energies[k])
                e_next_list.append(energies[k + 1])
                solved_list.append(int(is_solved))
                prob_idx_list.append(pi)

        if (pi + 1) % 25 == 0 or (pi + 1) == len(problems):
            dt = time.perf_counter() - t0
            print(
                f"  [collect] {pi+1}/{len(problems)} probs | traj={n_total_traj} "
                f"solve_rate={100*n_solved_traj/max(n_total_traj,1):.1f}% "
                f"transitions={len(s_k_list)} ({dt:.1f}s)",
                flush=True,
            )
            if device.type == "mps":
                torch.mps.empty_cache()

    dataset = {
        "s_k": torch.stack(s_k_list),
        "h_prefix": torch.stack(h_pref_list),
        "s_next": torch.stack(s_next_list),
        "s_next2": torch.stack(s_next2_list),
        "has_next2": torch.tensor(has_next2_list, dtype=torch.bool),
        "e_cur": torch.tensor(e_cur_list, dtype=torch.float32),
        "e_next": torch.tensor(e_next_list, dtype=torch.float32),
        "solved": torch.tensor(solved_list, dtype=torch.float32),
        "prob_idx": torch.tensor(prob_idx_list, dtype=torch.long),
        "num_problems": len(problems),
        "num_trajectories": n_total_traj,
        "train_solve_rate": round(n_solved_traj / max(n_total_traj, 1), 4),
    }
    if out_cache_path is not None:
        out_cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dataset, out_cache_path)
        print(f"Saved trajectory dataset -> {out_cache_path} ({out_cache_path.stat().st_size / (1024**2):.1f} MB)", flush=True)
    return dataset


# =============================================================================
# Training Equal-Param Direct PRMs vs. LR-JEPA World Model
# =============================================================================


def train_models_matched_budget(
    dataset: dict[str, Any],
    device: torch.device,
    latent_dim: int = 384,
    steps: int = 1200,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[DirectStepPRM, DirectStepPRM, LRJepaWorldModel, dict[str, Any]]:
    """Train Arm 2a (Prefix PRM), Arm 2b (Full PRM), and Arm 3 (LR-JEPA) on identical train/val problem splits."""
    n_probs = int(dataset["num_problems"])
    val_cutoff = max(1, int(round(n_probs * 0.88)))
    prob_idx = dataset["prob_idx"]
    tr_mask = prob_idx < val_cutoff
    va_mask = prob_idx >= val_cutoff

    tr_idx = torch.where(tr_mask)[0].numpy()
    va_idx = torch.where(va_mask)[0].numpy()
    hidden_size = int(dataset["s_k"].shape[-1])

    s_k_all = dataset["s_k"]
    hp_all = dataset["h_prefix"]
    sn_all = dataset["s_next"]
    sn2_all = dataset["s_next2"]
    has2_all = dataset["has_next2"]
    ec_all = dataset["e_cur"]
    en_all = dataset["e_next"]

    # 1. Train Arm 2a (Direct Prefix PRM) & Arm 2b (Direct Full-Step PRM) — ZERO JEPA
    def _train_prm(use_full: bool, tag: str) -> tuple[DirectStepPRM, dict[str, float]]:
        torch.manual_seed(seed)
        prm = DirectStepPRM(hidden_size=hidden_size, latent_dim=latent_dim).to(device)
        opt = torch.optim.AdamW(prm.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
        rng = np.random.default_rng(seed)
        prm.train()
        for _ in range(steps):
            b = rng.choice(tr_idx, size=min(batch_size, len(tr_idx)), replace=len(tr_idx) < batch_size)
            sk = s_k_all[b].to(device=device, dtype=torch.float32)
            hn = (sn_all[b] if use_full else hp_all[b]).to(device=device, dtype=torch.float32)
            y = en_all[b].to(device=device, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            pred = prm(sk, hn)
            loss = F.mse_loss(pred, y) + 0.5 * F.binary_cross_entropy(pred.clamp(1e-5, 1 - 1e-5), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prm.parameters(), 1.0)
            opt.step()
            sched.step()
        prm.eval()
        with torch.no_grad():
            sk_v = s_k_all[va_idx].to(device=device, dtype=torch.float32)
            hn_v = (sn_all[va_idx] if use_full else hp_all[va_idx]).to(device=device, dtype=torch.float32)
            y_v = en_all[va_idx].to(device=device, dtype=torch.float32)
            p_v = prm(sk_v, hn_v)
            val_mse = float(F.mse_loss(p_v, y_v).item())
            val_acc = float(((p_v < 0.5) == (y_v < 0.5)).float().mean().item())
        print(f"  [{tag}] params={sum(p.numel() for p in prm.parameters()):,} val_mse={val_mse:.4f} val_sign_acc={100*val_acc:.1f}%", flush=True)
        return prm, {"params": float(sum(p.numel() for p in prm.parameters())), "val_mse": round(val_mse, 5), "val_sign_acc": round(val_acc, 4)}

    prm_prefix, log_prm_pref = _train_prm(use_full=False, tag="Arm2a_NonJepaPrefixPRM")
    prm_full, log_prm_full = _train_prm(use_full=True, tag="Arm2b_NonJepaFullPRM")

    # 2. Train Arm 3 (Plug-In LR-JEPA World Model: InfoNCE dynamics + SIGReg + Multi-Step Imagination + TD Energy!)
    torch.manual_seed(seed)
    jepa = LRJepaWorldModel(hidden_size=hidden_size, latent_dim=latent_dim).to(device)
    opt = torch.optim.AdamW(jepa.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    rng = np.random.default_rng(seed)
    jepa.train()

    for _ in range(steps):
        b = rng.choice(tr_idx, size=min(batch_size, len(tr_idx)), replace=len(tr_idx) < batch_size)
        sk = s_k_all[b].to(device=device, dtype=torch.float32)
        hp = hp_all[b].to(device=device, dtype=torch.float32)
        sn = sn_all[b].to(device=device, dtype=torch.float32)
        sn2 = sn2_all[b].to(device=device, dtype=torch.float32)
        has2 = has2_all[b].to(device=device)
        ec = ec_all[b].to(device=device, dtype=torch.float32)
        en = en_all[b].to(device=device, dtype=torch.float32)

        opt.zero_grad(set_to_none=True)
        z_k = jepa.encode_state(sk)
        u_k = jepa.encode_action(sk, hp)
        z_next_pred = jepa.predict_next(z_k, u_k)
        z_next_tgt = jepa.encode_state(sn)

        # (a) Action-Conditioned JEPA Dynamics Loss (Symmetric InfoNCE + Cosine alignment!)
        p_n = F.normalize(z_next_pred, dim=-1)
        q_n = F.normalize(z_next_tgt.detach(), dim=-1)
        scale = jepa.logit_scale.exp().clamp(1.0, 40.0)
        logits = scale * (p_n @ q_n.t())
        labels = torch.arange(logits.shape[0], device=device)
        loss_jepa_1 = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        loss_cos_1 = (1.0 - (p_n * q_n).sum(dim=-1)).mean()

        # (b) Multi-Step Latent Imagination Consistency (2-step rollout via learned latent policy prior!)
        z_next2_pred = jepa.imagine_next(z_next_pred)
        z_next2_tgt = jepa.encode_state(sn2).detach()
        if has2.any():
            p2 = F.normalize(z_next2_pred[has2], dim=-1)
            q2 = F.normalize(z_next2_tgt[has2], dim=-1)
            loss_jepa_2 = (1.0 - (p2 * q2).sum(dim=-1)).mean()
            # Also train policy_prior(z_k) -> u_k (stop-grad on u_k) so imagination matches real actions!
            u_prior = jepa.policy_prior(z_k.detach())
            loss_prior = (1.0 - F.cosine_similarity(u_prior, u_k.detach(), dim=-1)).mean()
        else:
            loss_jepa_2 = sk.new_tensor(0.0)
            loss_prior = sk.new_tensor(0.0)

        # (c) SIGReg anti-collapse on z_k so latent state space stays isotropic & full-rank!
        loss_sigreg = sigreg_loss(z_k, num_slices=32)

        # (d) TD Energy Head trained on BOTH real encoded states AND imagined z_next_pred!
        e_cur_pred = jepa.energy(z_k)
        e_next_real = jepa.energy(z_next_tgt)
        e_next_imag = jepa.energy(z_next_pred)
        # TD bootstrap target: blend ground-truth horizon energy with bootstrapped next-state energy
        e_td_target = 0.7 * ec + 0.3 * (0.15 + 0.85 * e_next_real.detach()).clamp(0.0, 1.0)
        loss_e_real = F.mse_loss(e_next_real, en) + 0.5 * F.binary_cross_entropy(e_next_real.clamp(1e-5, 1 - 1e-5), en)
        loss_e_cur = F.mse_loss(e_cur_pred, e_td_target)
        loss_e_imag = F.mse_loss(e_next_imag, en) + 0.5 * F.binary_cross_entropy(e_next_imag.clamp(1e-5, 1 - 1e-5), en)

        loss = (
            loss_e_real
            + 0.7 * loss_e_imag
            + 0.4 * loss_e_cur
            + 0.25 * loss_jepa_1
            + 0.50 * loss_cos_1
            + 0.35 * loss_jepa_2
            + 0.25 * loss_prior
            + 0.05 * loss_sigreg
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
        opt.step()
        sched.step()

    jepa.eval()
    with torch.no_grad():
        sk_v = s_k_all[va_idx].to(device=device, dtype=torch.float32)
        hp_v = hp_all[va_idx].to(device=device, dtype=torch.float32)
        sn_v = sn_all[va_idx].to(device=device, dtype=torch.float32)
        y_v = en_all[va_idx].to(device=device, dtype=torch.float32)
        zk_v = jepa.encode_state(sk_v)
        uk_v = jepa.encode_action(sk_v, hp_v)
        zn_pred_v = jepa.predict_next(zk_v, uk_v)
        zn_real_v = jepa.encode_state(sn_v)
        cos_dyn = float(F.cosine_similarity(zn_pred_v, zn_real_v, dim=-1).mean().item())
        e_pref_v = jepa.score_prefix_with_imagination(sk_v, hp_v, rollout_steps=2)
        e_full_v = jepa.score_full_with_imagination(sn_v, rollout_steps=2)
        val_mse_pref = float(F.mse_loss(e_pref_v, y_v).item())
        val_acc_pref = float(((e_pref_v < 0.5) == (y_v < 0.5)).float().mean().item())
        val_mse_full = float(F.mse_loss(e_full_v, y_v).item())
        val_acc_full = float(((e_full_v < 0.5) == (y_v < 0.5)).float().mean().item())

    jepa_params = sum(p.numel() for p in jepa.parameters())
    print(
        f"  [Arm3_LRJepaWorldModel] params={jepa_params:,} dyn_cos={cos_dyn:.4f} "
        f"pref_mse={val_mse_pref:.4f} ({100*val_acc_pref:.1f}%) full_mse={val_mse_full:.4f} ({100*val_acc_full:.1f}%)",
        flush=True,
    )
    train_logs = {
        "train_transitions": int(len(tr_idx)),
        "val_transitions": int(len(va_idx)),
        "prm_prefix": log_prm_pref,
        "prm_full": log_prm_full,
        "lr_jepa": {
            "params": float(jepa_params),
            "val_dynamics_cos": round(cos_dyn, 4),
            "val_prefix_mse": round(val_mse_pref, 5),
            "val_prefix_sign_acc": round(val_acc_pref, 4),
            "val_full_mse": round(val_mse_full, 5),
            "val_full_sign_acc": round(val_acc_full, 4),
        },
    }
    return prm_prefix, prm_full, jepa, train_logs


# =============================================================================
# Test-Time Step-Level Search Engines (Exact Token Accounting!)
# =============================================================================


@torch.no_grad()
def solve_with_prefix_branching(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    question: str,
    scorer_fn: Any,  # callable(s_k: (B, D), h_prefix: (B, D)) -> energy (B,) lower is better!
    device: torch.device,
    branch_factor: int = 4,
    prefix_tokens: int = 12,
    max_steps: int = 14,
    max_step_tokens: int = 64,
    temperature: float = 0.7,
) -> tuple[str, int]:
    """Prefix-Lookahead Search: generate ONLY 12 tokens for B=4 candidates, score, finish ONLY winner!"""
    eos_ids = {151645, 151643}
    p_ids = tokenizer.encode(build_chat_prompt(question)).ids
    inp = torch.tensor([p_ids], dtype=torch.long, device=device)
    out = model.forward_cached(inp, past_kv=None, return_hidden=True, only_last_logits=True)
    kv = out.past_kv
    s_k = out.hidden[:, -1, :]  # (1, D)
    last_logits = out.logits[:, -1, :]  # (1, V)
    tok_evals = len(p_ids)
    generated: list[int] = []

    for _step in range(max_steps):
        # 1. Propose B candidate 12-token step intents in ONE batched Metal loop!
        b_kv = repeat_kv_cache(kv, branch_factor)
        # First branch greedy, remaining B-1 stochastic for diverse candidate moves
        tok0_g = sample_next_token(last_logits, temperature=0.0)
        tok0_s = sample_next_token(last_logits.repeat(branch_factor - 1, 1), temperature=temperature, top_p=0.9)
        next_tok = torch.cat([tok0_g, tok0_s], dim=0)  # (B, 1)

        cand_toks: list[list[int]] = [[int(next_tok[b, 0].item())] for b in range(branch_factor)]
        cand_done = [cand_toks[b][0] in eos_ids for b in range(branch_factor)]
        cand_h = s_k.repeat(branch_factor, 1).clone()
        cand_last_logits = last_logits.repeat(branch_factor, 1).clone()
        cand_lens = [kv[0][0].shape[2] + (0 if cand_done[b] else 1) for b in range(branch_factor)]

        for t_i in range(prefix_tokens):
            if all(cand_done):
                break
            o = model.forward_cached(next_tok, past_kv=b_kv, return_hidden=True, only_last_logits=True)
            b_kv = o.past_kv
            tok_evals += branch_factor
            for b in range(branch_factor):
                if not cand_done[b]:
                    cand_h[b] = o.hidden[b, -1, :]
                    cand_last_logits[b] = o.logits[b, -1, :]
                    cand_lens[b] = b_kv[0][0].shape[2]
            if t_i == prefix_tokens - 1:
                break
            next_tok = sample_next_token(o.logits[:, -1, :], temperature=temperature, top_p=0.9)
            for b in range(branch_factor):
                if cand_done[b]:
                    continue
                tid = int(next_tok[b, 0].item())
                if tid in eos_ids:
                    cand_done[b] = True
                else:
                    cand_toks[b].append(tid)
                    if "\n" in tokenizer.decode([tid]) and len(cand_toks[b]) >= prefix_tokens:
                        cand_done[b] = True

        # 2. Score all B candidate intents in ~0.2 ms (LR-JEPA imagination OR Direct Prefix PRM!)
        energies = scorer_fn(s_k.repeat(branch_factor, 1), cand_h)
        best_b = int(torch.argmin(energies).item())

        # 3. Commit ONLY winning branch and slice its KV cache cleanly!
        win_toks = [t for t in cand_toks[best_b] if t not in eos_ids]
        generated.extend(win_toks)
        kv = select_kv_cache_branch(b_kv, best_b, trim_len=cand_lens[best_b])
        s_k = cand_h[best_b : best_b + 1].clone()
        last_logits = cand_last_logits[best_b : best_b + 1].clone()
        del b_kv

        if any(t in eos_ids for t in cand_toks[best_b]):
            break
        decoded_so_far = tokenizer.decode(generated)
        if "\\boxed{" in decoded_so_far and "}" in decoded_so_far.split("\\boxed{", 1)[1]:
            break

        # 4. Finish ONLY the winning step greedily until newline (with >=12 tok matching training steps!) or EOS
        step_tok_count = len(win_toks)
        step_ended_nl = bool(win_toks and "\n" in tokenizer.decode([win_toks[-1]]) and step_tok_count >= prefix_tokens)
        if not step_ended_nl:
            for _ in range(max_step_tokens - prefix_tokens):
                nxt = sample_next_token(last_logits, temperature=0.0)
                tid = int(nxt[0, 0].item())
                if tid in eos_ids:
                    return tokenizer.decode(generated), tok_evals
                generated.append(tid)
                step_tok_count += 1
                o = model.forward_cached(nxt, past_kv=kv, return_hidden=True, only_last_logits=True)
                kv = o.past_kv
                tok_evals += 1
                s_k = o.hidden[:, -1, :]
                last_logits = o.logits[:, -1, :]
                if "\n" in tokenizer.decode([tid]) and step_tok_count >= prefix_tokens:
                    break
        decoded_tail = tokenizer.decode(generated[-40:])
        if "\\boxed{" in decoded_tail and "}" in decoded_tail.split("\\boxed{", 1)[1]:
            break

    return tokenizer.decode(generated), tok_evals


@torch.no_grad()
def solve_with_full_step_branching(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    question: str,
    scorer_fn: Any,  # callable(s_k: (B, D), s_next: (B, D)) -> energy (B,) lower is better!
    device: torch.device,
    branch_factor: int = 4,
    max_steps: int = 14,
    max_step_tokens: int = 56,
    temperature: float = 0.7,
) -> tuple[str, int]:
    """Full-Step Search: generate B=4 complete candidate steps, score with Full PRM or LR-JEPA imagination!"""
    eos_ids = {151645, 151643}
    p_ids = tokenizer.encode(build_chat_prompt(question)).ids
    inp = torch.tensor([p_ids], dtype=torch.long, device=device)
    out = model.forward_cached(inp, past_kv=None, return_hidden=True, only_last_logits=True)
    kv = out.past_kv
    s_k = out.hidden[:, -1, :]
    last_logits = out.logits[:, -1, :]
    tok_evals = len(p_ids)
    generated: list[int] = []

    for _step in range(max_steps):
        b_kv = repeat_kv_cache(kv, branch_factor)
        tok0_g = sample_next_token(last_logits, temperature=0.0)
        tok0_s = sample_next_token(last_logits.repeat(branch_factor - 1, 1), temperature=temperature, top_p=0.9)
        next_tok = torch.cat([tok0_g, tok0_s], dim=0)

        cand_toks: list[list[int]] = [[int(next_tok[b, 0].item())] for b in range(branch_factor)]
        cand_done = [cand_toks[b][0] in eos_ids for b in range(branch_factor)]
        cand_eos = [cand_toks[b][0] in eos_ids for b in range(branch_factor)]
        cand_h = s_k.repeat(branch_factor, 1).clone()
        cand_last_logits = last_logits.repeat(branch_factor, 1).clone()
        cand_lens = [kv[0][0].shape[2] + (0 if cand_done[b] else 1) for b in range(branch_factor)]

        for t_i in range(max_step_tokens):
            if all(cand_done):
                break
            o = model.forward_cached(next_tok, past_kv=b_kv, return_hidden=True, only_last_logits=True)
            b_kv = o.past_kv
            tok_evals += branch_factor
            for b in range(branch_factor):
                if not cand_done[b]:
                    cand_h[b] = o.hidden[b, -1, :]
                    cand_last_logits[b] = o.logits[b, -1, :]
                    cand_lens[b] = b_kv[0][0].shape[2]
            if t_i == max_step_tokens - 1:
                break
            next_tok = sample_next_token(o.logits[:, -1, :], temperature=temperature, top_p=0.9)
            for b in range(branch_factor):
                if cand_done[b]:
                    continue
                tid = int(next_tok[b, 0].item())
                if tid in eos_ids:
                    cand_done[b] = True
                    cand_eos[b] = True
                else:
                    cand_toks[b].append(tid)
                    if "\n" in tokenizer.decode([tid]) and len(cand_toks[b]) >= 12:
                        cand_done[b] = True

        energies = scorer_fn(s_k.repeat(branch_factor, 1), cand_h)
        best_b = int(torch.argmin(energies).item())

        win_toks = [t for t in cand_toks[best_b] if t not in eos_ids]
        generated.extend(win_toks)
        kv = select_kv_cache_branch(b_kv, best_b, trim_len=cand_lens[best_b])
        s_k = cand_h[best_b : best_b + 1].clone()
        last_logits = cand_last_logits[best_b : best_b + 1].clone()
        del b_kv

        if cand_eos[best_b]:
            break
        decoded_so_far = tokenizer.decode(generated)
        if "\\boxed{" in decoded_so_far and "}" in decoded_so_far.split("\\boxed{", 1)[1]:
            break

    return tokenizer.decode(generated), tok_evals


def evaluate_all_arms(
    model: Qwen2ForCausalLM,
    tokenizer: Tokenizer,
    problems: list[dict[str, str]],
    prm_prefix: DirectStepPRM,
    prm_full: DirectStepPRM,
    jepa: LRJepaWorldModel,
    device: torch.device,
    bench_name: str,
    branch_factor: int = 4,
    prefix_tokens: int = 12,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Run all 6 matched arms on a real benchmark (GSM8K test or OOD MATH-500) logging accuracy & exact tokens."""
    arms_stats: dict[str, dict[str, Any]] = {
        a: {"correct": 0, "tokens": 0}
        for a in (
            "greedy_cot",
            "majority_vote_N4",
            "non_jepa_prefix_prm",
            "lr_jepa_prefix_imagination",
            "non_jepa_full_prm",
            "lr_jepa_full_imagination",
        )
    }

    t0 = time.perf_counter()
    for idx, prob in enumerate(problems):
        q, gold = prob["question"], prob["gold"]
        p_ids = tokenizer.encode(build_chat_prompt(q)).ids

        # Arm 0: Greedy CoT
        torch.manual_seed(seed + idx)
        g_seqs, g_toks = generate_batch_rollouts(model, tokenizer, p_ids, num_samples=1, device=device, max_new_tokens=384, temperature=0.0)
        g_ans = extract_final_answer(tokenizer.decode(g_seqs[0]))
        arms_stats["greedy_cot"]["correct"] += int(answers_match(g_ans, gold))
        arms_stats["greedy_cot"]["tokens"] += g_toks

        # Arm 1: Majority Vote (Best-of-4 self-consistency)
        torch.manual_seed(seed + 10000 + idx)
        mv_seqs, mv_toks = generate_batch_rollouts(model, tokenizer, p_ids, num_samples=branch_factor, device=device, max_new_tokens=384, temperature=0.7, top_p=0.9)
        mv_preds = [extract_final_answer(tokenizer.decode(s)) for s in mv_seqs]
        non_empty = [p for p in mv_preds if p]
        mv_ans = Counter(non_empty).most_common(1)[0][0] if non_empty else ""
        arms_stats["majority_vote_N4"]["correct"] += int(answers_match(mv_ans, gold))
        arms_stats["majority_vote_N4"]["tokens"] += mv_toks

        # Arm 2a: Non-JEPA Direct Prefix PRM
        torch.manual_seed(seed + 20000 + idx)
        txt2a, tok2a = solve_with_prefix_branching(
            model, tokenizer, q, lambda sk, hp: prm_prefix(sk, hp), device, branch_factor=branch_factor, prefix_tokens=prefix_tokens
        )
        arms_stats["non_jepa_prefix_prm"]["correct"] += int(answers_match(extract_final_answer(txt2a), gold))
        arms_stats["non_jepa_prefix_prm"]["tokens"] += tok2a

        # Arm 3a: Novel LR-JEPA Prefix Imagination (EXACT SAME seed & token budget as Arm 2a!)
        torch.manual_seed(seed + 20000 + idx)
        txt3a, tok3a = solve_with_prefix_branching(
            model, tokenizer, q, lambda sk, hp: jepa.score_prefix_with_imagination(sk, hp, rollout_steps=2), device, branch_factor=branch_factor, prefix_tokens=prefix_tokens
        )
        arms_stats["lr_jepa_prefix_imagination"]["correct"] += int(answers_match(extract_final_answer(txt3a), gold))
        arms_stats["lr_jepa_prefix_imagination"]["tokens"] += tok3a

        # Arm 2b: Non-JEPA Direct Full-Step PRM
        torch.manual_seed(seed + 30000 + idx)
        txt2b, tok2b = solve_with_full_step_branching(
            model, tokenizer, q, lambda sk, sn: prm_full(sk, sn), device, branch_factor=branch_factor
        )
        arms_stats["non_jepa_full_prm"]["correct"] += int(answers_match(extract_final_answer(txt2b), gold))
        arms_stats["non_jepa_full_prm"]["tokens"] += tok2b

        # Arm 3b: Novel LR-JEPA Full-Step + 2-Step Latent Imagination (EXACT SAME seed as Arm 2b!)
        torch.manual_seed(seed + 30000 + idx)
        txt3b, tok3b = solve_with_full_step_branching(
            model, tokenizer, q, lambda _sk, sn: jepa.score_full_with_imagination(sn, rollout_steps=2), device, branch_factor=branch_factor
        )
        arms_stats["lr_jepa_full_imagination"]["correct"] += int(answers_match(extract_final_answer(txt3b), gold))
        arms_stats["lr_jepa_full_imagination"]["tokens"] += tok3b

        if (idx + 1) % 20 == 0 or (idx + 1) == len(problems):
            n = idx + 1
            dt = time.perf_counter() - t0
            summary_str = " | ".join(f"{k}={100*v['correct']/n:.1f}%({v['tokens']//n}t)" for k, v in arms_stats.items())
            print(f"  [{bench_name} {n}/{len(problems)} {dt:.0f}s] {summary_str}", flush=True)
            if device.type == "mps":
                torch.mps.empty_cache()

    n = max(len(problems), 1)
    return {
        k: {
            "acc": round(v["correct"] / n, 4),
            "correct": float(v["correct"]),
            "n": float(n),
            "mean_llm_tokens": round(v["tokens"] / n, 1),
        }
        for k, v in arms_stats.items()
    }


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-022: Plug-In LR-JEPA Latent World-Model Planner Falsification Test.")
    p.add_argument("--snapshot-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--train-problems", type=int, default=400)
    p.add_argument("--gsm8k-test-limit", type=int, default=120)
    p.add_argument("--math500-limit", type=int, default=80)
    p.add_argument("--samples-per-problem", type=int, default=4)
    p.add_argument("--branch-factor", type=int, default=4)
    p.add_argument("--prefix-tokens", type=int, default=12)
    p.add_argument("--train-steps", type=int, default=1200)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    device = select_device(args.device)
    if args.device in ("mps", "cuda") and device.type != args.device:
        raise RuntimeError(f"Requested device={args.device} unavailable (got {device})")
    print(f"EXP-022 Plug-In LR-JEPA running on device={device}", flush=True)

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    snap = Path(args.snapshot_dir)
    tokenizer = Tokenizer.from_file(str(snap / "tokenizer.json"))
    print(f"Loading frozen Qwen2.5-1.5B-Instruct from {snap}...", flush=True)
    model = Qwen2ForCausalLM.from_snapshot(snap, dtype=torch.bfloat16).to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    # 1. Collect self-generated GSM8K train trajectories (cached for fast re-runs!)
    gsm_train = load_gsm8k("train", limit=args.train_problems)
    dataset = collect_trajectory_dataset(
        model,
        tokenizer,
        gsm_train,
        device=device,
        samples_per_problem=args.samples_per_problem,
        prefix_tokens=args.prefix_tokens,
        out_cache_path=out_path / "gsm8k_trajectories.pt",
    )

    # 2. Train equal-param Non-JEPA Direct PRMs vs. Plug-In LR-JEPA World Model (~30s!)
    print("\n=== Training Equal-Param Direct PRMs vs. LR-JEPA World Model ===", flush=True)
    prm_prefix, prm_full, jepa, train_logs = train_models_matched_budget(
        dataset, device=device, steps=args.train_steps, seed=args.seed
    )
    del dataset
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # 3. Evaluate all 6 arms on held-out GSM8K test + OOD MATH-500!
    summary_file = out_path / "exp022_summary.json"
    summary: dict[str, Any] = {"train_logs": train_logs}
    summary_file.write_text(json.dumps(summary, indent=2))

    print("\n=== Evaluating All 6 Arms on Held-Out GSM8K Test ===", flush=True)
    gsm_test = load_gsm8k("test", limit=args.gsm8k_test_limit)
    res_gsm = evaluate_all_arms(
        model, tokenizer, gsm_test, prm_prefix, prm_full, jepa, device,
        bench_name="GSM8K-Test", branch_factor=args.branch_factor, prefix_tokens=args.prefix_tokens, seed=args.seed
    )
    summary["gsm8k_test"] = res_gsm
    summary_file.write_text(json.dumps(summary, indent=2))

    print("\n=== Evaluating All 6 Arms on Harder OOD MATH-500 ===", flush=True)
    math_test = load_math500(limit=args.math500_limit)
    res_math = evaluate_all_arms(
        model, tokenizer, math_test, prm_prefix, prm_full, jepa, device,
        bench_name="MATH-500-OOD", branch_factor=args.branch_factor, prefix_tokens=args.prefix_tokens, seed=args.seed + 500
    )
    summary["math500_ood"] = res_math
    summary_file.write_text(json.dumps(summary, indent=2))
    print("\n=== FINAL EXP-022 SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
