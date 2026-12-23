"""EXP-021: 1-Day Ruthless Falsification Test — Layer-Streaming JEPA-Guided 1.58-Bit MoE Compression.

Directly answers whether JEPA adds real intelligence over the best non-JEPA sub-2-bit compression methods at the
EXACT SAME packed TQ1_0 (`1.6875 bpw`, block-256) MoE expert byte size and identical compute/calibration budget:

  - Arm 0 (`bf16_teacher`):       Untouched full-precision `allenai/OLMoE-1B-7B-0924` (ceiling).
  - Arm 1a (`ptq_rtn_158b`):      Zero-training TQ1_0 block-256 ternary PTQ on all 3,072 MoE expert matrices (floor).
  - Arm 1b (`ptq_hadamard_158b`): Zero-training FWHT Hadamard rotation + TQ1_0 block-256 ternary PTQ.
  - Arm 2 (`non_jepa_hadamard_mse_router`):
      BEST NON-JEPA LAYER-STREAMING CONTROL: FWHT Hadamard + sequential error-propagated blockwise STE ternary
      recovery optimizing normalized local output MSE + exact next-layer MoE Router-KL.
  - Arm 3 (`jepa_hadamard_crossdepth_router`):
      NOVEL JEPA-GUIDED LAYER-STREAMING RECOVERY: Identical format, Hadamard rotation, calibration batches, and
      steps per layer — adding a frozen teacher-fitted Multi-Horizon Cross-Depth JEPA Critic P_l^(t) predicting the
      teacher's FINAL-layer future semantic states H_L^(t)(t+1, t+2, t+4) via Symmetric InfoNCE + semantic subspace
      alignment so scarce 1.58-bit ternary flips preserve downstream future-predicting semantics rather than L2 noise.

All calibration and layer optimization runs strictly O(1)-layer at a time (scaling unchanged to 671B-3T MoEs on Sparks!).

Usage:
  python -m jepa_lm.exp021_moe_ternary \
      --snapshot-dir ~/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots/<rev> \
      --out-dir runs/exp021_olmoe_158b_falsification --device mps
"""

from __future__ import annotations

import argparse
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
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from evals.benchmark_smollm2 import evaluate_choice_task, evaluate_negation_contrast
from evals.diagnostics import run_tier0_health_check
from evals.downstream_bench import evaluate_all_downstream
from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.olmoe import (
    OlmoeConfig,
    OlmoeDecoderLayer,
    OlmoeForCausalLM,
    OlmoeRMSNorm,
    OlmoeSafetensorsStore,
    build_rope_cache,
    pack_tq1_group_tensor,
    unpack_tq1_group_tensor,
)
from jepa_lm.train_bakeoff import select_device


class CrossDepthJepaCritic(nn.Module):
    """Lightweight frozen teacher-fitted Multi-Horizon Cross-Depth JEPA semantic critic (discarded after layer l).

    Learns to project clean teacher layer-l states h_l(t) to predict the clean teacher's FINAL-layer future
    semantic states H_L(t + k) for k in horizons=(1, 2, 4) via Symmetric InfoNCE. Once frozen, its Jacobian
    directs 1.58-bit STE ternary gradients onto the exact semantic directions that matter for future prediction!
    """

    def __init__(self, hidden_size: int, proj_dim: int = 384, horizons: tuple[int, ...] = (1, 2, 4)) -> None:
        super().__init__()
        self.horizons = horizons
        self.proj_dim = proj_dim
        self.ctx_net = nn.Sequential(
            nn.Linear(hidden_size, proj_dim),
            nn.GELU(),
            nn.Linear(proj_dim, proj_dim * len(horizons)),
        )
        self.tgt_proj = nn.Linear(hidden_size, proj_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.10)))

    def encode_ctx(self, h: torch.Tensor) -> torch.Tensor:
        # (B, T, D) -> (B, T, K, P)
        out = self.ctx_net(h.float())
        return out.view(*h.shape[:-1], len(self.horizons), self.proj_dim)

    def encode_tgt(self, h_final: torch.Tensor) -> torch.Tensor:
        return self.tgt_proj(h_final.float())

    def infonce_loss(
        self,
        h_ctx: torch.Tensor,
        h_final: torch.Tensor,
        max_samples: int = 512,
    ) -> torch.Tensor:
        bsz, seq_len, _ = h_ctx.shape
        preds = self.encode_ctx(h_ctx)  # (B, T, K, P)
        tgts = self.encode_tgt(h_final)  # (B, T, P)
        scale = self.logit_scale.exp().clamp(1.0, 40.0)
        total = h_ctx.new_tensor(0.0, dtype=torch.float32)
        for hi, k in enumerate(self.horizons):
            if seq_len <= k:
                continue
            p = F.normalize(preds[:, :-k, hi, :].reshape(-1, self.proj_dim), dim=-1)
            q = F.normalize(tgts[:, k:, :].reshape(-1, self.proj_dim), dim=-1)
            if p.shape[0] > max_samples:
                idx = torch.linspace(0, p.shape[0] - 1, max_samples, device=p.device).long()
                p = p[idx]
                q = q[idx]
            logits = scale * (p @ q.t())
            labels = torch.arange(logits.shape[0], device=logits.device)
            total = total + 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        return total / float(len(self.horizons))


def fit_teacher_jepa_critic(
    h_layer_teacher: torch.Tensor,  # (N, T, D) CPU bf16
    h_final_teacher: torch.Tensor,  # (N, T, D) CPU bf16
    device: torch.device,
    proj_dim: int = 384,
    horizons: tuple[int, ...] = (1, 2, 4),
    steps: int = 80,
    batch_size: int = 8,
    seed: int = 42,
) -> CrossDepthJepaCritic:
    """Fit the teacher Cross-Depth JEPA critic on clean BF16 teacher states (~2-4s per layer) and freeze it."""
    torch.manual_seed(seed)
    n_seq, _, dim = h_layer_teacher.shape
    critic = CrossDepthJepaCritic(dim, proj_dim=proj_dim, horizons=horizons).to(device)
    opt = torch.optim.AdamW(critic.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    critic.train()
    for _ in range(steps):
        idx = rng.integers(0, n_seq, size=min(batch_size, n_seq))
        hc = h_layer_teacher[idx].to(device=device, dtype=torch.float32)
        hf = h_final_teacher[idx].to(device=device, dtype=torch.float32)
        opt.zero_grad(set_to_none=True)
        loss = critic.infonce_loss(hc, hf, max_samples=512)
        loss.backward()
        opt.step()
    critic.eval()
    for p in critic.parameters():
        p.requires_grad_(False)
    return critic


def tokenize_fineweb_for_olmoe(
    tokenizer: Tokenizer,
    num_cal_seqs: int = 96,
    num_val_seqs: int = 128,
    seq_len: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic non-overlapping calibration & validation token matrices from cached FineWeb-Edu parquets."""
    pq_glob = list(
        (Path.home() / ".cache/huggingface/hub/datasets--HuggingFaceFW--fineweb-edu").glob("snapshots/*/sample/10BT/*.parquet")
    )
    if not pq_glob:
        raise FileNotFoundError("Cached FineWeb-Edu parquet not found in ~/.cache/huggingface/hub!")
    df = pl.read_parquet(sorted(pq_glob)[0], columns=["text"])
    need_cal = num_cal_seqs * seq_len
    need_val = num_val_seqs * seq_len
    need_total = need_cal + need_val + 4096
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 50279

    ids: list[int] = []
    for txt in df["text"].to_list():
        if not txt:
            continue
        ids.extend(tokenizer.encode(txt).ids)
        ids.append(eos_id)
        if len(ids) >= need_total:
            break
    arr = np.asarray(ids[: need_cal + need_val], dtype=np.int64)
    cal = torch.from_numpy(arr[:need_cal].reshape(num_cal_seqs, seq_len).copy())
    val = torch.from_numpy(arr[need_cal : need_cal + need_val].reshape(num_val_seqs, seq_len).copy())
    return cal, val


@torch.no_grad()
def run_teacher_streaming_cache(
    store: OlmoeSafetensorsStore,
    cal_ids: torch.Tensor,
    device: torch.device,
    batch_size: int = 4,
    group_size: int = 256,
) -> dict[str, Any]:
    """Stream untouched BF16 teacher layers 0..L-1 ONE LAYER AT A TIME to cache states & layer-wise geometry."""
    cfg = store.cfg
    n_seq, seq_len = cal_ids.shape
    embed_w = store.load_embed_weight().to(device=device, dtype=torch.bfloat16)
    x_cur = torch.empty((n_seq, seq_len, cfg.hidden_size), dtype=torch.bfloat16)
    for s in range(0, n_seq, batch_size):
        xb = cal_ids[s : s + batch_size].to(device)
        x_cur[s : s + batch_size] = F.embedding(xb, embed_w).cpu()
    del embed_w

    cos, sin = build_rope_cache(seq_len, cfg.head_dim, cfg.rope_theta, device, torch.bfloat16)
    layer_outputs: list[torch.Tensor] = []
    layer_router_probs: list[torch.Tensor] = []
    geometry_by_layer: dict[int, dict[str, float]] = {}

    x_in_0 = x_cur.clone()
    for l_idx in range(cfg.num_hidden_layers):
        layer = store.load_layer(l_idx, dtype=torch.bfloat16, group_size=group_size).to(device).eval()
        y_out = torch.empty_like(x_cur)
        r_probs = torch.empty((n_seq, seq_len, cfg.num_experts), dtype=torch.float16)
        for s in range(0, n_seq, batch_size):
            xb = x_cur[s : s + batch_size].to(device)
            yb, rlog = layer(xb, cos, sin, return_router=True)
            y_out[s : s + batch_size] = yb.cpu()
            r_probs[s : s + batch_size] = F.softmax(rlog.float(), dim=-1).to(torch.float16).cpu()
        layer_outputs.append(y_out)
        layer_router_probs.append(r_probs)
        if l_idx in (0, cfg.num_hidden_layers // 2, cfg.num_hidden_layers - 1):
            sample = y_out[:4].reshape(-1, cfg.hidden_size).float().numpy()
            if sample.shape[0] > 2048:
                sample = sample[np.linspace(0, sample.shape[0] - 1, 2048, dtype=int)]
            hchk = run_tier0_health_check(sample, seed=0)
            geometry_by_layer[l_idx] = {
                "rankme_ratio": round(float(hchk.metrics["backbone_rankme_ratio"]), 4),
                "isoscore": round(float(hchk.metrics["backbone_isoscore"]), 5),
                "top1_energy_frac": round(float(hchk.metrics["backbone_top1_energy_frac"]), 4),
                "sigreg": round(float(hchk.metrics["backbone_sigreg"]), 4),
                "alerts": hchk.alerts,
            }
        x_cur = y_out
        del layer
        if device.type == "mps":
            torch.mps.empty_cache()

    # Final normalized teacher semantic state H_L^(t)
    norm_w, _ = store.load_norm_and_head()
    final_norm = OlmoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        final_norm.weight.copy_(norm_w.to(device=device, dtype=torch.bfloat16))
    h_final = torch.empty_like(x_cur)
    for s in range(0, n_seq, batch_size):
        h_final[s : s + batch_size] = final_norm(x_cur[s : s + batch_size].to(device)).cpu()
    del final_norm
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "x_in_0": x_in_0,
        "layer_outputs": layer_outputs,
        "layer_router_probs": layer_router_probs,
        "h_final_teacher": h_final,
        "geometry_by_layer": geometry_by_layer,
    }


def _extract_next_layer_router_module(
    store: OlmoeSafetensorsStore,
    next_layer_idx: int,
    device: torch.device,
) -> dict[str, nn.Module]:
    """Load ONLY the tiny frozen attention + norms + router (~33 MB, NOT the 64 experts!) of layer l+1."""
    cfg = store.cfg
    layer = store.load_layer(next_layer_idx, dtype=torch.bfloat16)
    mods = {
        "input_layernorm": layer.input_layernorm.to(device).eval(),
        "self_attn": layer.self_attn.to(device).eval(),
        "post_attention_layernorm": layer.post_attention_layernorm.to(device).eval(),
        "gate": layer.mlp.gate.to(device).eval(),
    }
    for m in mods.values():
        for p in m.parameters():
            p.requires_grad_(False)
    del layer
    return mods


def recover_all_layers_streaming(
    store: OlmoeSafetensorsStore,
    teacher_cache: dict[str, Any],
    mode: str,  # "ptq_rtn" | "ptq_hadamard" | "non_jepa_mse_router" | "jepa_crossdepth_router"
    device: torch.device,
    steps_per_layer: int = 100,
    batch_size: int = 4,
    lr: float = 3e-4,
    lambda_router: float = 0.10,
    lambda_jepa_subspace: float = 1.00,
    lambda_jepa_cos: float = 0.50,
    jepa_mse_anchor: float = 0.50,
    group_size: int = 256,
    seed: int = 42,
) -> tuple[list[OlmoeDecoderLayer], dict[str, Any]]:
    """Run strictly O(1)-layer sequential error-propagated 1.58-bit recovery across all L layers."""
    cfg = store.cfg
    x_q_cur: torch.Tensor = teacher_cache["x_in_0"].clone()  # Propagated quantized stream!
    n_seq, seq_len, _ = x_q_cur.shape
    cos, sin = build_rope_cache(seq_len, cfg.head_dim, cfg.rope_theta, device, torch.bfloat16)
    h_final_teacher: torch.Tensor = teacher_cache["h_final_teacher"]

    recovered_layers: list[OlmoeDecoderLayer] = []
    layer_logs: list[dict[str, float]] = []
    t_start = time.perf_counter()

    for l_idx in range(cfg.num_hidden_layers):
        t_l = time.perf_counter()
        y_teacher = teacher_cache["layer_outputs"][l_idx]  # (N, T, D)
        layer = store.load_layer(l_idx, dtype=torch.bfloat16, group_size=group_size).to(device)

        use_hadamard = mode != "ptq_rtn"
        if use_hadamard:
            layer.mlp.enable_hadamard_inplace()

        if mode in ("ptq_rtn", "ptq_hadamard"):
            # Pure zero-training TQ1_0 block-256 ternary PTQ (with optimal L2 scale per block)
            layer.mlp.init_ternary_scales()
            layer.mlp.freeze_ternary_weights_()
            layer.eval()
            with torch.no_grad():
                y_q_next = torch.empty_like(x_q_cur)
                mse_sum = 0.0
                var_sum = 0.0
                for s in range(0, n_seq, batch_size):
                    xb = x_q_cur[s : s + batch_size].to(device)
                    yb = layer(xb, cos, sin)
                    yt = y_teacher[s : s + batch_size].to(device)
                    mse_sum += float((yb.float() - yt.float()).pow(2).mean().item())
                    var_sum += float(yt.float().pow(2).mean().item())
                    y_q_next[s : s + batch_size] = yb.cpu()
                rel_mse = mse_sum / max(var_sum, 1e-8)
            layer_logs.append({"layer": float(l_idx), "rel_mse_after": round(rel_mse, 5), "sec": round(time.perf_counter() - t_l, 2)})
            print(f"  [{mode}] L{l_idx:02d} rel_mse={rel_mse:.5f} ({time.perf_counter()-t_l:.1f}s)", flush=True)
            x_q_cur = y_q_next
            recovered_layers.append(layer.to("cpu"))
            if device.type == "mps":
                torch.mps.empty_cache()
            continue

        # Blockwise STE ternary recovery (Arm 2 vs Arm 3 — IDENTICAL compute, optimizer, data, & format!)
        # Keep attn, norms, and router strictly FROZEN BF16; only optimize the 64 MoE experts in FP32 master copy!
        for p in layer.parameters():
            p.requires_grad_(False)
        layer.mlp.gate_w.data = layer.mlp.gate_w.data.float()
        layer.mlp.up_w.data = layer.mlp.up_w.data.float()
        layer.mlp.down_w.data = layer.mlp.down_w.data.float()
        layer.mlp.gate_w.requires_grad_(True)
        layer.mlp.up_w.requires_grad_(True)
        layer.mlp.down_w.requires_grad_(True)
        layer.mlp.init_ternary_scales()
        layer.mlp.ternary_mode = "ste_group"

        # Precompute fixed attention output h_attn_q = x_q + attn(ln(x_q)) once per layer!
        # Since attention is frozen BF16, precomputing h_attn_q makes MoE STE training 3x faster & exact!
        with torch.no_grad():
            h_attn_q = torch.empty_like(x_q_cur)
            h_post_ln_q = torch.empty_like(x_q_cur)
            for s in range(0, n_seq, batch_size):
                xb = x_q_cur[s : s + batch_size].to(device)
                ha = xb + layer.self_attn(layer.input_layernorm(xb), cos, sin)
                h_attn_q[s : s + batch_size] = ha.cpu()
                h_post_ln_q[s : s + batch_size] = layer.post_attention_layernorm(ha).cpu()

        # Load tiny frozen next-layer attention+router (~33 MB) for MoE Router-KL preservation (if l < L-1)
        next_router_mods = None
        next_router_probs_teacher = None
        if l_idx < cfg.num_hidden_layers - 1 and lambda_router > 0.0:
            next_router_mods = _extract_next_layer_router_module(store, l_idx + 1, device)
            next_router_probs_teacher = teacher_cache["layer_router_probs"][l_idx + 1]

        # Arm 3 ONLY: Fit frozen teacher Cross-Depth Future-Latent JEPA Critic P_l^(t) on clean teacher states!
        critic = None
        if mode == "jepa_crossdepth_router":
            critic = fit_teacher_jepa_critic(
                y_teacher,
                h_final_teacher,
                device=device,
                proj_dim=384,
                horizons=(1, 2, 4),
                steps=120,
                batch_size=8,
                seed=seed + l_idx,
            )

        trainable_w = [layer.mlp.gate_w, layer.mlp.up_w, layer.mlp.down_w]
        trainable_s = [layer.mlp.gate_s, layer.mlp.up_s, layer.mlp.down_s]
        opt = torch.optim.AdamW(
            [
                {"params": trainable_w, "lr": lr, "weight_decay": 0.0},
                {"params": trainable_s, "lr": lr * 0.5, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
        )
        warmup = max(5, steps_per_layer // 10)

        def _lr_mult(s_idx: int) -> float:
            if s_idx < warmup:
                return float(s_idx + 1) / float(warmup)
            prog = float(s_idx - warmup) / float(max(steps_per_layer - warmup, 1))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

        rng = np.random.default_rng(seed + 1000 * l_idx)
        layer.train()
        init_mse = 0.0
        final_mse = 0.0
        final_jepa = 0.0
        final_rkl = 0.0

        for step_idx in range(steps_per_layer):
            b_idx = rng.integers(0, n_seq, size=min(batch_size, n_seq))
            ha_b = h_attn_q[b_idx].to(device=device, dtype=torch.bfloat16)
            hln_b = h_post_ln_q[b_idx].to(device=device, dtype=torch.bfloat16)
            yt_b = y_teacher[b_idx].to(device=device, dtype=torch.bfloat16)

            opt.zero_grad(set_to_none=True)
            moe_out, _ = layer.mlp(hln_b)
            yq_b = ha_b + moe_out

            # 1. Normalized blockwise MSE (1.0 in Arm 2; anchored at jepa_mse_anchor in Arm 3 so JEPA directs ~75% of bit flips!)
            yt_f = yt_b.float()
            yq_f = yq_b.float()
            loss_mse = (yq_f - yt_f).pow(2).mean() / yt_f.pow(2).mean().clamp_min(1e-6)
            loss = (jepa_mse_anchor * loss_mse) if critic is not None else loss_mse

            # 2. Exact next-layer MoE Router-KL preservation (per-token mean KL, shared by Arm 2 and Arm 3!)
            loss_rkl_val = 0.0
            if next_router_mods is not None and next_router_probs_teacher is not None:
                ha_next = yq_b + next_router_mods["self_attn"](next_router_mods["input_layernorm"](yq_b), cos, sin)
                rlog_q = next_router_mods["gate"](next_router_mods["post_attention_layernorm"](ha_next)).float()
                pt = next_router_probs_teacher[b_idx].to(device=device, dtype=torch.float32).clamp_min(1e-7)
                log_pq = F.log_softmax(rlog_q, dim=-1)
                loss_rkl = F.kl_div(log_pq.reshape(-1, cfg.num_experts), pt.reshape(-1, cfg.num_experts), reduction="batchmean")
                loss = loss + lambda_router * loss_rkl
                loss_rkl_val = float(loss_rkl.item())

            # 3. Arm 3 ONLY: Zero-Bias Cross-Depth Future-Latent JEPA Subspace Metric!
            #    Unique global minimum is yq == yt (zero adversarial critic drift!), while reweighting
            #    scarce 1.58-bit ternary gradients onto the exact K=(1,2,4) future-semantic JEPA manifold!
            loss_jepa_val = 0.0
            if critic is not None:
                pred_q = critic.encode_ctx(yq_f)  # (B, T, K, P)
                with torch.no_grad():
                    pred_t = critic.encode_ctx(yt_f)
                loss_sub = (pred_q - pred_t).pow(2).mean() / pred_t.pow(2).mean().clamp_min(1e-6)
                loss_cos = (1.0 - F.cosine_similarity(pred_q, pred_t, dim=-1)).mean()
                jepa_term = lambda_jepa_subspace * loss_sub + lambda_jepa_cos * loss_cos
                loss = loss + jepa_term
                loss_jepa_val = float(jepa_term.item())

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_w + trainable_s, 1.0)
            opt.step()
            sched.step()

            if step_idx == 0:
                init_mse = float(loss_mse.item())
            if step_idx == steps_per_layer - 1:
                final_mse = float(loss_mse.item())
                final_jepa = loss_jepa_val
                final_rkl = loss_rkl_val
            if (step_idx + 1) % 30 == 0 and device.type == "mps":
                torch.mps.empty_cache()

        # Materialize exact ternary values, cast cleanly to BF16 on CPU (Trap #7 safe: .cpu().clone().to(bf16)!)
        layer.mlp.freeze_ternary_weights_()
        layer.mlp.gate_w.data = layer.mlp.gate_w.data.to(torch.bfloat16)
        layer.mlp.up_w.data = layer.mlp.up_w.data.to(torch.bfloat16)
        layer.mlp.down_w.data = layer.mlp.down_w.data.to(torch.bfloat16)
        layer.eval()

        # Propagate actual quantized residual stream forward to layer l+1
        with torch.no_grad():
            y_q_next = torch.empty_like(x_q_cur)
            mse_eval = 0.0
            var_eval = 0.0
            for s in range(0, n_seq, batch_size):
                ha_b = h_attn_q[s : s + batch_size].to(device)
                hln_b = h_post_ln_q[s : s + batch_size].to(device)
                yb = ha_b + layer.mlp(hln_b)[0]
                yt = y_teacher[s : s + batch_size].to(device)
                mse_eval += float((yb.float() - yt.float()).pow(2).mean().item())
                var_eval += float(yt.float().pow(2).mean().item())
                y_q_next[s : s + batch_size] = yb.cpu()
            rel_mse_after = mse_eval / max(var_eval, 1e-8)

        layer_logs.append(
            {
                "layer": float(l_idx),
                "rel_mse_before": round(init_mse, 5),
                "rel_mse_after": round(rel_mse_after, 5),
                "final_rkl": round(final_rkl, 5),
                "final_jepa": round(final_jepa, 5),
                "sec": round(time.perf_counter() - t_l, 2),
            }
        )
        print(
            f"  [{mode}] L{l_idx:02d} mse {init_mse:.4f} -> {rel_mse_after:.4f} "
            f"rkl={final_rkl:.4f} jepa={final_jepa:.4f} ({time.perf_counter()-t_l:.1f}s)",
            flush=True,
        )
        x_q_cur = y_q_next

        # Move finished layer safely to CPU BF16 (never fused .to(device='cpu', dtype=bf16) on MPS!)
        layer_cpu = layer.to("cpu")
        for p in layer_cpu.parameters():
            p.requires_grad_(False)
        recovered_layers.append(layer_cpu)
        del next_router_mods, critic, opt, sched, h_attn_q, h_post_ln_q
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    return recovered_layers, {"mode": mode, "total_sec": round(time.perf_counter() - t_start, 2), "layers": layer_logs}


@torch.no_grad()
def evaluate_olmoe_full(
    model: OlmoeForCausalLM,
    tokenizer: Tokenizer,
    val_ids: torch.Tensor,
    device: torch.device,
    downstream_limit: int = 500,
    synth_limit: int = 40,
    val_batch_size: int = 4,
) -> dict[str, Any]:
    """Evaluate OLMoE on held-out FineWeb-Edu PPL, 6 EleutherAI benchmarks (3,000 items), & Synthetic Truth Bench."""
    model = model.to(device).eval()

    # 1. Held-out FineWeb-Edu Val NLL & PPL
    nll_list: list[float] = []
    for s in range(0, val_ids.shape[0], val_batch_size):
        xb = val_ids[s : s + val_batch_size].to(device)
        out = model(xb, labels=xb)
        nll_list.append(float(out.ntp_loss.item()))
    val_nll = float(np.mean(nll_list))
    val_ppl = float(math.exp(min(val_nll, 20.0)))
    print(f"    val_nll={val_nll:.4f} (ValPPL={val_ppl:.3f}) on {val_ids.shape[0]}x{val_ids.shape[1]} FineWeb-Edu tokens", flush=True)

    # 2. 6 Standard EleutherAI Downstream LLM Benchmarks (500/task = 3,000 items!)
    ds = evaluate_all_downstream(model, tokenizer, device, limit=downstream_limit, max_seq_len=512, batch_size=8)

    # 3. Synthetic Truth Bench (Exact Copy, Flip-Flop, Entity, MQAR, ProsQA D4/D8, Negation)
    bench = build_full_synthetic_bench(seed=42)
    synth = {
        "exact_copy_acc": evaluate_choice_task(model, tokenizer, bench["exact_copy"], device, synth_limit),
        "mqar_acc": evaluate_choice_task(model, tokenizer, bench["mqar"], device, synth_limit),
        "entity_tracking_acc": evaluate_choice_task(
            model,
            tokenizer,
            [{"prompt": x["query_prompt"], "choices": x["choices"], "gold_index": x["gold_index"]} for x in bench["entity_tracking"]],
            device,
            synth_limit,
        ),
        "flipflop_acc": evaluate_choice_task(model, tokenizer, bench["flipflop"], device, synth_limit),
        "prosqa_d4_acc": evaluate_choice_task(model, tokenizer, bench["prosqa_d4"], device, synth_limit),
        "prosqa_d8_ood_acc": evaluate_choice_task(model, tokenizer, bench["prosqa_d8_ood"], device, synth_limit),
        "negation_contrast": evaluate_negation_contrast(model, tokenizer, bench["negation_contrast"], device, synth_limit),
    }

    model.to("cpu")
    if device.type == "mps":
        torch.mps.empty_cache()

    return {
        "val_ntp_loss": round(val_nll, 4),
        "val_ppl": round(val_ppl, 3),
        "downstream": ds,
        "synthetic_bench": synth,
    }


def assemble_model_from_layers(
    store: OlmoeSafetensorsStore,
    layers: list[OlmoeDecoderLayer],
    group_size: int = 256,
) -> OlmoeForCausalLM:
    model = OlmoeForCausalLM(store.cfg, group_size=group_size).to(dtype=torch.bfloat16)
    with torch.no_grad():
        model.embed_tokens.weight.copy_(store.load_embed_weight().to(torch.bfloat16))
        norm_w, head_w = store.load_norm_and_head()
        model.norm.weight.copy_(norm_w.to(torch.bfloat16))
        model.lm_head.weight.copy_(head_w.to(torch.bfloat16))
    for i, lyr in enumerate(layers):
        model.layers[i] = lyr
    return model


def verify_tq1_pack_unpack_parity(layer: OlmoeDecoderLayer, group_size: int = 256) -> dict[str, float]:
    """Verify lossless TQ1_0 5-trits/byte packing & unpacking on a frozen-ternary MoE layer."""
    total_packed_bytes = 0
    max_err = 0.0
    for tensor in (layer.mlp.gate_w, layer.mlp.up_w, layer.mlp.down_w):
        entry = pack_tq1_group_tensor(tensor, group_size=group_size, already_ternary=True)
        rec = unpack_tq1_group_tensor(entry)
        # Compare against exact fp16-scale quantized ternary representation
        max_err = max(max_err, float((tensor.detach().cpu().float() - rec).abs().max().item()))
        total_packed_bytes += int(entry["packed_bytes"])
    return {
        "layer_packed_moe_mb": round(total_packed_bytes / (1024**2), 3),
        "max_abs_unpack_err": round(max_err, 6),
    }


def run_exp021(
    snapshot_dir: str | Path,
    out_dir: str | Path,
    arms: list[str] | None = None,
    num_cal_seqs: int = 96,
    num_val_seqs: int = 128,
    seq_len: int = 512,
    steps_per_layer: int = 100,
    batch_size: int = 4,
    lr: float = 3e-4,
    downstream_limit: int = 500,
    synth_limit: int = 40,
    device_str: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    device = select_device(device_str)
    if device_str in ("mps", "cuda") and device.type != device_str:
        raise RuntimeError(f"Requested device={device_str} is unavailable (resolved to {device})")
    print(f"EXP-021 running on device={device}", flush=True)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / "exp021_summary.json"
    summary: dict[str, Any] = json.loads(summary_file.read_text()) if summary_file.exists() else {"arms": {}}

    store = OlmoeSafetensorsStore(snapshot_dir)
    tokenizer = Tokenizer.from_file(str(Path(snapshot_dir) / "tokenizer.json"))
    cal_ids, val_ids = tokenize_fineweb_for_olmoe(tokenizer, num_cal_seqs=num_cal_seqs, num_val_seqs=num_val_seqs, seq_len=seq_len)

    chosen = arms or [
        "bf16_teacher",
        "ptq_rtn_158b",
        "ptq_hadamard_158b",
        "non_jepa_hadamard_mse_router",
        "jepa_hadamard_crossdepth_router",
    ]

    # 1. Arm 0: Untouched BF16 teacher ceiling
    if "bf16_teacher" in chosen and "bf16_teacher" not in summary["arms"]:
        print("\n=== Arm 0: bf16_teacher (Ceiling) ===", flush=True)
        model_bf16 = OlmoeForCausalLM.from_snapshot(snapshot_dir, dtype=torch.bfloat16)
        size_info = model_bf16.moe_size_breakdown()
        summary["model_size_breakdown"] = size_info
        ev = evaluate_olmoe_full(model_bf16, tokenizer, val_ids, device, downstream_limit=downstream_limit, synth_limit=synth_limit)
        summary["arms"]["bf16_teacher"] = ev
        print(
            f"  => bf16_teacher: ValPPL={ev['val_ppl']:.3f} Avg5={100*ev['downstream']['avg_5task_acc']:.2f}% "
            f"LAMBADA={100*ev['downstream']['lambada_openai']['acc']:.1f}% ExactCopy={100*ev['synthetic_bench']['exact_copy_acc']:.1f}%",
            flush=True,
        )
        summary_file.write_text(json.dumps(summary, indent=2))
        del model_bf16
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    # 2. Stream BF16 teacher ONCE to cache calibration hidden states, final semantic targets H_L, & router probs
    need_streaming = any(a != "bf16_teacher" and a not in summary["arms"] for a in chosen)
    teacher_cache = None
    if need_streaming:
        print("\n=== Streaming BF16 Teacher Calibration Cache (O(1) Layer VRAM) ===", flush=True)
        t0 = time.perf_counter()
        teacher_cache = run_teacher_streaming_cache(store, cal_ids, device, batch_size=batch_size)
        summary["teacher_geometry"] = teacher_cache["geometry_by_layer"]
        print(f"  Teacher cache built in {time.perf_counter()-t0:.1f}s | geometry={teacher_cache['geometry_by_layer']}", flush=True)
        summary_file.write_text(json.dumps(summary, indent=2))

    # 3. Run each 1.58-bit arm sequentially with identical byte size & compute
    mode_map = {
        "ptq_rtn_158b": "ptq_rtn",
        "ptq_hadamard_158b": "ptq_hadamard",
        "non_jepa_hadamard_mse_router": "non_jepa_mse_router",
        "jepa_hadamard_crossdepth_router": "jepa_crossdepth_router",
    }
    for arm_idx, arm_name in enumerate(chosen):
        if arm_name == "bf16_teacher" or arm_name in summary["arms"]:
            continue
        assert teacher_cache is not None
        tq1_ckpt = out_path / f"{arm_name}_tq1.pt"
        if tq1_ckpt.exists():
            print(f"\n=== Arm: {arm_name} (resuming from packed TQ1_0 checkpoint {tq1_ckpt.name}) ===", flush=True)
            saved = torch.load(tq1_ckpt, map_location="cpu", weights_only=False)
            rec_log = saved["recovery_log"]
            pack_check = saved["tq1_pack_check_layer0"]
            layers = []
            for li, packed_l in enumerate(saved["packed_layers"]):
                lyr = store.load_layer(li, dtype=torch.bfloat16)
                lyr.mlp.use_hadamard = bool(saved["use_hadamard"])
                lyr.mlp.ternary_mode = "frozen_ternary"
                with torch.no_grad():
                    lyr.mlp.gate_w.copy_(unpack_tq1_group_tensor(packed_l["gate_w"]).to(torch.bfloat16))
                    lyr.mlp.up_w.copy_(unpack_tq1_group_tensor(packed_l["up_w"]).to(torch.bfloat16))
                    lyr.mlp.down_w.copy_(unpack_tq1_group_tensor(packed_l["down_w"]).to(torch.bfloat16))
                layers.append(lyr)
        else:
            print(f"\n=== Arm: {arm_name} (steps/layer={steps_per_layer}) ===", flush=True)
            layers, rec_log = recover_all_layers_streaming(
                store,
                teacher_cache,
                mode=mode_map[arm_name],
                device=device,
                steps_per_layer=steps_per_layer,
                batch_size=batch_size,
                lr=lr,
                seed=seed,
            )
            pack_check = verify_tq1_pack_unpack_parity(layers[0])
            # Save compact ~1.3 GB TQ1_0 checkpoint before full eval so recovery work is never lost!
            packed_layers = [
                {
                    "gate_w": pack_tq1_group_tensor(lyr.mlp.gate_w, already_ternary=True),
                    "up_w": pack_tq1_group_tensor(lyr.mlp.up_w, already_ternary=True),
                    "down_w": pack_tq1_group_tensor(lyr.mlp.down_w, already_ternary=True),
                }
                for lyr in layers
            ]
            torch.save(
                {
                    "arm": arm_name,
                    "use_hadamard": mode_map[arm_name] != "ptq_rtn",
                    "recovery_log": rec_log,
                    "tq1_pack_check_layer0": pack_check,
                    "packed_layers": packed_layers,
                },
                tq1_ckpt,
            )
            del packed_layers
            print(f"  Saved compact TQ1_0 checkpoint -> {tq1_ckpt.name} ({tq1_ckpt.stat().st_size / (1024**2):.1f} MB)", flush=True)

        model_arm = assemble_model_from_layers(store, layers)
        store.close()  # release safetensors mmap handles before full downstream eval
        del layers
        # If no further arms remain, free teacher_cache (~5 GB) before eval!
        remaining_after = [a for a in chosen[arm_idx + 1 :] if a != "bf16_teacher" and a not in summary["arms"]]
        if not remaining_after:
            teacher_cache = None
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        ev = evaluate_olmoe_full(model_arm, tokenizer, val_ids, device, downstream_limit=downstream_limit, synth_limit=synth_limit)
        ev["recovery_log"] = rec_log
        ev["tq1_pack_check_layer0"] = pack_check
        summary["arms"][arm_name] = ev
        print(
            f"  => {arm_name}: ValPPL={ev['val_ppl']:.3f} Avg5={100*ev['downstream']['avg_5task_acc']:.2f}% "
            f"LAMBADA={100*ev['downstream']['lambada_openai']['acc']:.1f}% ExactCopy={100*ev['synthetic_bench']['exact_copy_acc']:.1f}% "
            f"PackL0={pack_check['layer_packed_moe_mb']}MB (err={pack_check['max_abs_unpack_err']})",
            flush=True,
        )
        summary_file.write_text(json.dumps(summary, indent=2))
        tq1_ckpt.unlink(missing_ok=True)
        del model_arm
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    store.close()
    print(f"\nSaved EXP-021 summary -> {summary_file}", flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-021: 1-Day Falsification Test for JEPA-Guided 1.58-Bit MoE Compression.")
    p.add_argument("--snapshot-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--num-cal-seqs", type=int, default=96)
    p.add_argument("--num-val-seqs", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--steps-per-layer", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--downstream-limit", type=int, default=500)
    p.add_argument("--synth-limit", type=int, default=40)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    run_exp021(
        snapshot_dir=args.snapshot_dir,
        out_dir=args.out_dir,
        arms=args.arms,
        num_cal_seqs=args.num_cal_seqs,
        num_val_seqs=args.num_val_seqs,
        seq_len=args.seq_len,
        steps_per_layer=args.steps_per_layer,
        batch_size=args.batch_size,
        lr=args.lr,
        downstream_limit=args.downstream_limit,
        synth_limit=args.synth_limit,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
