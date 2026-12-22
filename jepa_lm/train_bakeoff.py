"""Step-2 Strict IsoFLOP Text-JEPA Bake-Off Runner.

Races vanilla AR against deterministic MSE (JEPA Paradox control) and 2025-2026 fixes
(SADL, VISReg, MoP-JEPA, CALM Energy Score, Flow-JEPA, SALT) at strictly matched active FLOPs,
logging validation loss/BPB and Layer-0 collapse/geometry diagnostics from `evals/diagnostics.py`.

Examples:
  # Fast offline smoke bake-off (CPU/MPS/CUDA, ~20-40s):
  python -m jepa_lm.train_bakeoff --preset tiny --steps 60 --batch-size 16 --seq-len 128

  # Real 30M FineWeb-Edu bake-off (DGX Spark CUDA or 128 GB Mac MPS):
  python -m jepa_lm.train_bakeoff --preset smollm2_30m --train-bin data/fineweb_edu_100m/train.bin \
      --val-bin data/fineweb_edu_100m/val.bin --steps 1000 --batch-size 32 --seq-len 512
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from evals.diagnostics import (
    backbone_projector_rank_gap,
    run_tier0_health_check,
    sadl_supply_demand_diagnostics,
)
from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.data import MemmapTokenDataset, SyntheticBranchingCorpus
from jepa_lm.model import JepaLlamaLM
from jepa_lm.quant import int4_quantized_weights, w4a4_quantized_model


BAKEOFF_VARIANTS: dict[str, JepaConfig] = {
    "ar_baseline": JepaConfig(objective="none", regularizer="none"),
    "ar_sacreg_only": JepaConfig(objective="none", regularizer="sacreg", lambda_reg=0.05),
    "jepa_mse_control": JepaConfig(objective="mse", regularizer="none", lambda_jepa=0.5),
    "jepa_cosine_sadl": JepaConfig(objective="cosine", regularizer="sadl", lambda_jepa=0.5, lambda_sadl=0.1),
    "jepa_mop_sadl_visreg": JepaConfig(
        objective="mop", regularizer="sadl_visreg", lambda_jepa=0.25, lambda_reg=0.05, lambda_sadl=0.1, mop_heads=4
    ),
    "jepa_energy_sadl_visreg": JepaConfig(
        objective="energy", regularizer="sadl_visreg", lambda_jepa=0.25, lambda_reg=0.05, lambda_sadl=0.1, energy_samples=4
    ),
    "jepa_flow_sadl_visreg": JepaConfig(
        objective="flow", regularizer="sadl_visreg", lambda_jepa=0.25, lambda_reg=0.05, lambda_sadl=0.1
    ),
    "jepa_flow_sadl_visreg_l01": JepaConfig(
        objective="flow", regularizer="sadl_visreg", lambda_jepa=0.10, lambda_reg=0.05, lambda_sadl=0.1
    ),
    "jepa_flow_sacreg": JepaConfig(
        objective="flow", regularizer="sacreg", lambda_jepa=0.10, lambda_reg=0.05, lambda_sadl=0.05
    ),
    "jepa_mop_sacreg": JepaConfig(
        objective="mop", regularizer="sacreg", lambda_jepa=0.10, lambda_reg=0.05, lambda_sadl=0.05, mop_heads=4
    ),
    "jepa_flow_sacreg_dense": JepaConfig(
        objective="flow",
        regularizer="sacreg",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        lambda_jepa=0.10,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_flow_sacreg_foresight": JepaConfig(
        objective="flow",
        regularizer="sacreg",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        use_foresight_skip=True,
        lambda_jepa=0.10,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_mop_sacreg_foresight": JepaConfig(
        objective="mop",
        regularizer="sacreg",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        use_foresight_skip=True,
        lambda_jepa=0.10,
        lambda_reg=0.05,
        lambda_sadl=0.05,
        mop_heads=4,
    ),
    "jepa_flow_snr_sacreg": JepaConfig(
        objective="flow",
        regularizer="sacreg",
        target_mode="mid_chunk",
        lambda_jepa=0.05,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_flow_delta_h": JepaConfig(
        objective="flow",
        regularizer="sacreg",
        target_mode="delta_h",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        lambda_jepa=0.05,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_flow_fut_embed": JepaConfig(
        objective="flow",
        regularizer="sacreg",
        target_mode="future_embed",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        lambda_jepa=0.05,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_flow_fut_beyond_foresight": JepaConfig(
        objective="flow",
        regularizer="sacreg",
        target_mode="future_embed_beyond",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        use_foresight_skip=True,
        lambda_jepa=0.05,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_mop_fut_beyond_foresight": JepaConfig(
        objective="mop",
        regularizer="sacreg",
        target_mode="future_embed_beyond",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        use_foresight_skip=True,
        lambda_jepa=0.10,
        lambda_reg=0.05,
        lambda_sadl=0.05,
        mop_heads=4,
    ),
    "jepa_infonce_mid_sacreg": JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="mid_chunk",
        proj_dim_mult=0.5,
        dense_lookahead=False,
        lambda_jepa=0.02,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_infonce_fut_embed": JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="future_embed",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        lambda_jepa=0.02,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_infonce_fut_beyond": JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="future_embed_beyond",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        lambda_jepa=0.02,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_infonce_fut_beyond_foresight": JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="future_embed_beyond",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        use_foresight_skip=True,
        lambda_jepa=0.02,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_crossdepth_infonce": JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="last_chunk",
        proj_dim_mult=0.5,
        dense_lookahead=False,
        jepa_warmup_frac=0.2,
        lambda_jepa=0.02,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_crossdepth_infonce_k2": JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="last_chunk",
        chunk_size=2,
        proj_dim_mult=0.5,
        dense_lookahead=False,
        jepa_warmup_frac=0.2,
        lambda_jepa=0.02,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_crossdepth_infonce_k2_cont": JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="last_chunk",
        chunk_size=2,
        proj_dim_mult=0.5,
        dense_lookahead=False,
        jepa_warmup_frac=0.25,
        lambda_jepa=0.02,
        lambda_reg=0.005,
        lambda_sadl=0.02,
    ),
    "jepa_crossdepth_infonce_k2_pure": JepaConfig(
        objective="infonce",
        regularizer="none",
        target_mode="last_chunk",
        chunk_size=2,
        proj_dim_mult=0.5,
        dense_lookahead=False,
        jepa_warmup_frac=0.25,
        lambda_jepa=0.02,
        lambda_reg=0.0,
        lambda_sadl=0.0,
    ),
    "jepa_crossdepth_infonce_foresight": JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="last_chunk",
        chunk_size=2,
        proj_dim_mult=0.5,
        dense_lookahead=True,
        use_foresight_skip=True,
        jepa_warmup_frac=0.2,
        lambda_jepa=0.02,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "ar_allsacreg_only": JepaConfig(
        objective="none",
        regularizer="sacreg",
        sacreg_all_layers=True,
        lambda_reg=0.05,
    ),
    "jepa_pyramid_2_4_8": JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="last_chunk",
        chunk_size=2,
        proj_dim_mult=0.5,
        pyramid_taps=((0.375, 2), (0.625, 4), (0.75, 8)),
        jepa_warmup_frac=0.2,
        lambda_jepa=0.02,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_pyramid_2_4_8_allsacreg": JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="last_chunk",
        chunk_size=2,
        proj_dim_mult=0.5,
        pyramid_taps=((0.375, 2), (0.625, 4), (0.75, 8)),
        sacreg_all_layers=True,
        jepa_warmup_frac=0.2,
        lambda_jepa=0.02,
        lambda_reg=0.05,
        lambda_sadl=0.05,
    ),
    "jepa_salt": JepaConfig(objective="salt", regularizer="sadl", lambda_jepa=0.5, lambda_sadl=0.05),
}


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model_config(preset: str) -> ModelConfig:
    if preset == "tiny":
        return ModelConfig.tiny_debug(vocab_size=1024)
    if preset == "smollm2_30m":
        return ModelConfig.smollm2_30m()
    if preset == "smollm2_135m":
        return ModelConfig.smollm2_135m()
    raise ValueError(f"Unknown preset: {preset}")


def _train_small_salt_teacher(
    student_cfg: ModelConfig,
    train_ds: Any,
    batch_size: int,
    steps: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> tuple[JepaLlamaLM, float]:
    """Stage-1 SALT: quickly train a compact frozen teacher (1/2 layers & width) via NTP."""
    t_cfg = ModelConfig(
        vocab_size=student_cfg.vocab_size,
        hidden_size=max(64, student_cfg.hidden_size // 2),
        num_hidden_layers=max(2, student_cfg.num_hidden_layers // 2),
        num_attention_heads=max(2, student_cfg.num_attention_heads // 2),
        num_key_value_heads=max(1, student_cfg.num_key_value_heads // 2),
        intermediate_size=max(128, student_cfg.intermediate_size // 2),
        max_position_embeddings=student_cfg.max_position_embeddings,
        rope_theta=student_cfg.rope_theta,
    )
    torch.manual_seed(seed)
    teacher = JepaLlamaLM(t_cfg, JepaConfig(objective="none")).to(device)
    opt = torch.optim.AdamW(teacher.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    teacher.train()
    for _ in range(steps):
        x = train_ds.sample_batch(batch_size, rng, device)
        opt.zero_grad(set_to_none=True)
        out = teacher(x, labels=x)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt.step()
    teacher.eval()
    stage1_flops = teacher.estimate_step_flops(batch_size, train_ds.seq_len) * float(steps)
    return teacher, stage1_flops


@torch.no_grad()
def evaluate_model(
    model: JepaLlamaLM,
    val_ds: Any,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    seed: int = 999,
    eval_int4: bool = True,
) -> dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(seed)
    ntp_losses: list[float] = []
    ntp_slice4_losses: list[float] = []
    jepa_losses: list[float] = []
    h_ctxs, z_ctxs, z_preds, z_tgts = [], [], [], []
    use_amp = device.type in ("cuda", "mps")

    for _ in range(eval_batches):
        x = val_ds.sample_batch(batch_size, rng, device)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = model(x, labels=x, return_diagnostics=True)
        else:
            out = model(x, labels=x, return_diagnostics=True)
        ntp_losses.append(float(out.ntp_loss.item()))
        if x.shape[1] > 4:
            l4 = out.logits[:, 3:-1, :].contiguous()
            t4 = x[:, 4:].contiguous()
            ntp_slice4_losses.append(
                float(torch.nn.functional.cross_entropy(l4.view(-1, l4.size(-1)).float(), t4.view(-1)).item())
            )
        jepa_losses.append(float(out.jepa_loss.item()))
        if "h_ctx" in out.diagnostics:
            h_ctxs.append(out.diagnostics["h_ctx"].cpu().float().numpy())
            z_ctxs.append(out.diagnostics["z_ctx"].cpu().float().numpy())
            z_preds.append(out.diagnostics["z_pred"].cpu().float().numpy())
            z_tgts.append(out.diagnostics["z_tgt"].cpu().float().numpy())

    val_ntp = float(np.mean(ntp_losses))
    result: dict[str, Any] = {
        "val_ntp_loss": val_ntp,
        "val_ntp_slice4": float(np.mean(ntp_slice4_losses)) if ntp_slice4_losses else val_ntp,
        "val_ppl": float(math.exp(min(val_ntp, 20.0))),
        "val_jepa_loss": float(np.mean(jepa_losses)),
    }
    if model.jepa_head is not None and model.jepa_head.foresight_gate is not None:
        result["foresight_gate_tanh"] = float(torch.tanh(model.jepa_head.foresight_gate).item())

    if eval_int4:
        rng_q = np.random.default_rng(seed)
        q_losses: list[float] = []
        with int4_quantized_weights(model, group_size=32):
            for _ in range(eval_batches):
                xq = val_ds.sample_batch(batch_size, rng_q, device)
                if use_amp:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        oq = model(xq, labels=xq)
                else:
                    oq = model(xq, labels=xq)
                q_losses.append(float(oq.ntp_loss.item()))
        val_int4 = float(np.mean(q_losses))
        result["val_ntp_int4"] = val_int4
        result["val_ppl_int4"] = float(math.exp(min(val_int4, 20.0)))
        result["int4_ntp_delta"] = val_int4 - val_ntp

        # Strict W4A4 (group-32 INT4 weights + per-token tensorwise INT4 activations!)
        rng_w4 = np.random.default_rng(seed)
        w4_losses: list[float] = []
        with w4a4_quantized_model(model, weight_group_size=32, act_group_size=0):
            for _ in range(eval_batches):
                xw = val_ds.sample_batch(batch_size, rng_w4, device)
                if use_amp:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        ow = model(xw, labels=xw)
                else:
                    ow = model(xw, labels=xw)
                w4_losses.append(float(ow.ntp_loss.item()))
        val_w4a4 = float(np.mean(w4_losses))
        result["val_ntp_w4a4"] = val_w4a4
        result["val_ppl_w4a4"] = float(math.exp(min(val_w4a4, 20.0)))
        result["w4a4_ntp_delta"] = val_w4a4 - val_ntp

    if h_ctxs:
        hc = np.concatenate(h_ctxs, axis=0)
        zc = np.concatenate(z_ctxs, axis=0)
        zp = np.concatenate(z_preds, axis=0)
        zt = np.concatenate(z_tgts, axis=0)
        # Note: for SALT, z_tgt may have a different dimension than h_ctx
        h_ctx_for_gain = hc if hc.shape[1] == zt.shape[1] else None
        report = run_tier0_health_check(hc, z_pred=zp, z_target=zt, h_ctx=h_ctx_for_gain, seed=0)
        result["tier0_metrics"] = report.metrics
        result["tier0_alerts"] = report.alerts
        result["sadl_diag"] = sadl_supply_demand_diagnostics(hc, zc)
        result["rank_gap"] = backbone_projector_rank_gap(hc, zc)
    else:
        # Still measure backbone health for vanilla AR baseline at the same mid-layer!
        rng_p = np.random.default_rng(seed)
        h_list = []
        for _ in range(min(eval_batches, 4)):
            x_probe = val_ds.sample_batch(batch_size, rng_p, device)
            h_list.append(
                model.encode_hidden(x_probe, layer=model.jepa_layer)
                .reshape(-1, model.model_cfg.hidden_size)
                .cpu()
                .float()
                .numpy()
            )
        h_mid = np.concatenate(h_list, axis=0)
        # Subsample to <=2048 rows for crisp Tier-0 geometry speed
        if h_mid.shape[0] > 2048:
            idx = np.linspace(0, h_mid.shape[0] - 1, 2048, dtype=int)
            h_mid = h_mid[idx]
        report = run_tier0_health_check(h_mid, seed=0)
        result["tier0_metrics"] = report.metrics
        result["tier0_alerts"] = report.alerts

    model.train()
    return result


def run_bakeoff(
    preset: str = "tiny",
    variants: list[str] | None = None,
    baseline_steps: int = 60,
    batch_size: int = 16,
    seq_len: int = 128,
    lr: float = 3e-4,
    eval_batches: int = 4,
    train_bin: str | None = None,
    val_bin: str | None = None,
    max_train_tokens: int | None = None,
    device_str: str = "auto",
    seed: int = 42,
    out_dir: str | None = None,
    save_ckpts: bool = False,
    val_every: int = 0,
    quant_mode: str = "none",
) -> list[dict[str, Any]]:
    """Run strictly IsoFLOP-matched bake-off across selected JEPA variants vs vanilla AR."""
    device = select_device(device_str)
    model_cfg = build_model_config(preset)
    model_cfg.quant_mode = quant_mode  # type: ignore[assignment]
    selected = variants or list(BAKEOFF_VARIANTS.keys())

    if train_bin and val_bin:
        train_ds: Any = MemmapTokenDataset(train_bin, seq_len=seq_len, max_tokens=max_train_tokens)
        val_ds: Any = MemmapTokenDataset(val_bin, seq_len=seq_len)
    else:
        train_ds = SyntheticBranchingCorpus(vocab_size=model_cfg.vocab_size, num_tokens=150_000, seq_len=seq_len, seed=seed)
        val_ds = SyntheticBranchingCorpus(vocab_size=model_cfg.vocab_size, num_tokens=40_000, seq_len=seq_len, seed=seed + 100)

    # Compute exact reference IsoFLOP budget from vanilla AR baseline
    ref_model = JepaLlamaLM(model_cfg, BAKEOFF_VARIANTS["ar_baseline"])
    iso_flop_budget = ref_model.estimate_step_flops(batch_size, seq_len) * float(baseline_steps)
    del ref_model

    salt_teacher: JepaLlamaLM | None = None
    salt_stage1_flops = 0.0
    if "jepa_salt" in selected:
        salt_steps = max(5, baseline_steps // 4)
        salt_teacher, salt_stage1_flops = _train_small_salt_teacher(
            model_cfg, train_ds, batch_size, steps=salt_steps, lr=lr, device=device, seed=seed + 7
        )

    summaries: list[dict[str, Any]] = []
    for name in selected:
        jepa_cfg = BAKEOFF_VARIANTS[name]
        torch.manual_seed(seed)
        teacher = salt_teacher if jepa_cfg.objective == "salt" else None
        model = JepaLlamaLM(model_cfg, jepa_cfg, salt_teacher=teacher).to(device)

        step_flops = model.estimate_step_flops(batch_size, seq_len)
        remaining_budget = max(iso_flop_budget - (salt_stage1_flops if teacher is not None else 0.0), step_flops)
        variant_steps = max(1, int(round(remaining_budget / step_flops)))
        total_flops = step_flops * float(variant_steps) + (salt_stage1_flops if teacher is not None else 0.0)

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.05,
            betas=(0.9, 0.95),
        )
        warmup = max(1, variant_steps // 10)
        def _lr_mult(step_idx: int) -> float:
            if step_idx < warmup:
                return float(step_idx + 1) / float(warmup)
            progress = float(step_idx - warmup) / float(max(variant_steps - warmup, 1))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
        use_amp = device.type in ("cuda", "mps")
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        model.train()
        last_losses: dict[str, float] = {}
        val_curve: list[dict[str, float]] = []
        best_val_ntp = float("inf")
        log_every = max(1, variant_steps // 4)
        for step_idx in range(variant_steps):
            x = train_ds.sample_batch(batch_size, rng, device)
            opt.zero_grad(set_to_none=True)
            j_scale = 1.0
            if jepa_cfg.jepa_warmup_frac > 0.0:
                j_warm = max(1, int(round(variant_steps * jepa_cfg.jepa_warmup_frac)))
                j_scale = min(1.0, float(step_idx + 1) / float(j_warm))
            if use_amp:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    out = model(x, labels=x, jepa_weight_scale=j_scale)
            else:
                out = model(x, labels=x, jepa_weight_scale=j_scale)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            last_losses = {
                "train_loss": float(out.loss.item()),
                "train_ntp": float(out.ntp_loss.item()),
                "train_jepa": float(out.jepa_loss.item()),
                "train_reg": float(out.reg_loss.item()),
                "train_sadl": float(out.sadl_loss.item()),
            }
            if (step_idx + 1) % 50 == 0 and device.type == "mps":
                torch.mps.empty_cache()

            if val_every > 0 and (step_idx + 1) % val_every == 0 and (step_idx + 1) < variant_steps:
                mid_ev = evaluate_model(model, val_ds, batch_size, eval_batches, device, eval_int4=False)
                best_val_ntp = min(best_val_ntp, mid_ev["val_ntp_loss"])
                val_curve.append({
                    "step": float(step_idx + 1),
                    "tokens": float((step_idx + 1) * batch_size * seq_len),
                    "val_ntp_loss": mid_ev["val_ntp_loss"],
                    "val_ntp_slice4": mid_ev["val_ntp_slice4"],
                })
                print(
                    f"  -> [{name}] val@{step_idx + 1}: val_ntp={mid_ev['val_ntp_loss']:.4f} "
                    f"(best={best_val_ntp:.4f})",
                    flush=True,
                )

            if (step_idx + 1) % log_every == 0 or step_idx + 1 == variant_steps:
                dt = time.perf_counter() - t0
                tps = ((step_idx + 1) * batch_size * seq_len) / max(dt, 1e-6)
                print(
                    f"[{name}] step {step_idx + 1}/{variant_steps} "
                    f"ntp={last_losses['train_ntp']:.3f} jepa={last_losses['train_jepa']:.3f} "
                    f"reg={last_losses['train_reg']:.3f} sadl={last_losses['train_sadl']:.3f} "
                    f"({tps:,.0f} tok/s)",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        eval_res = evaluate_model(model, val_ds, batch_size, eval_batches, device)
        best_val_ntp = min(best_val_ntp, eval_res["val_ntp_loss"])
        if val_every > 0:
            val_curve.append({
                "step": float(variant_steps),
                "tokens": float(variant_steps * batch_size * seq_len),
                "val_ntp_loss": eval_res["val_ntp_loss"],
                "val_ntp_slice4": eval_res["val_ntp_slice4"],
            })
        row = {
            "variant": name,
            "preset": preset,
            "device": str(device),
            "trainable_params": model.num_parameters(True),
            "steps_isoflop": variant_steps,
            "step_flop_overhead_vs_ar": step_flops / (iso_flop_budget / float(baseline_steps)),
            "total_active_flops": total_flops,
            "tokens_seen": variant_steps * batch_size * seq_len,
            "wall_clock_sec": round(elapsed, 3),
            "kv_cache_mb_per_1k_bf16": round(model.kv_cache_bytes_per_1k_tokens(2) / (1024**2), 3),
            **last_losses,
            "val_ntp_loss": eval_res["val_ntp_loss"],
            "val_ntp_slice4": eval_res["val_ntp_slice4"],
            "best_val_ntp_loss": best_val_ntp,
            "post_peak_overfit_delta": eval_res["val_ntp_loss"] - best_val_ntp,
            "val_ppl": eval_res["val_ppl"],
            "val_ntp_int4": eval_res.get("val_ntp_int4"),
            "int4_ntp_delta": eval_res.get("int4_ntp_delta"),
            "val_ntp_w4a4": eval_res.get("val_ntp_w4a4"),
            "val_ppl_w4a4": eval_res.get("val_ppl_w4a4"),
            "w4a4_ntp_delta": eval_res.get("w4a4_ntp_delta"),
            "val_jepa_loss": eval_res["val_jepa_loss"],
            "foresight_gate_tanh": eval_res.get("foresight_gate_tanh"),
            "val_curve": val_curve,
            "backbone_rankme_ratio": eval_res["tier0_metrics"]["backbone_rankme_ratio"],
            "backbone_alpha_req": eval_res["tier0_metrics"]["backbone_alpha_req"],
            "backbone_top1_energy_frac": eval_res["tier0_metrics"]["backbone_top1_energy_frac"],
            "backbone_isoscore": eval_res["tier0_metrics"]["backbone_isoscore"],
            "backbone_sigreg": eval_res["tier0_metrics"]["backbone_sigreg"],
            "pred_over_target_rank_ratio": eval_res["tier0_metrics"].get("pred_over_target_rank_ratio"),
            "sadl_deficit": eval_res.get("sadl_diag", {}).get("sadl_log_hinge_deficit", 0.0),
            "alerts": eval_res["tier0_alerts"],
        }
        summaries.append(row)
        if save_ckpts and out_dir:
            ckpt_dir = Path(out_dir) / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {"model_cfg": asdict(model_cfg), "jepa_cfg": asdict(jepa_cfg), "state_dict": model.state_dict()},
                ckpt_dir / f"{name}.pt",
            )
        del model, opt, sched
        if device.type == "mps":
            torch.mps.empty_cache()
        elif device.type == "cuda":
            torch.cuda.empty_cache()

    if out_dir:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        with (out_path / "bakeoff_summary.json").open("w") as f:
            json.dump({"model_cfg": asdict(model_cfg), "results": summaries}, f, indent=2)

    return summaries


def _print_table(rows: list[dict[str, Any]]) -> None:
    hdr = (
        f"{'Variant':<30} {'Steps':>5} {'FLOPx':>6} {'ValNTP':>7} {'dINT4':>7} {'dW4A4':>7} "
        f"{'RankMe%':>8} {'IsoScr':>7} {'Top1%':>6} {'Alerts'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        di4 = r.get("int4_ntp_delta")
        di4_s = f"{di4:+.3f}" if di4 is not None else "   — "
        dw4 = r.get("w4a4_ntp_delta")
        dw4_s = f"{dw4:+.3f}" if dw4 is not None else "   — "
        print(
            f"{r['variant']:<30} {r['steps_isoflop']:>5d} {r['step_flop_overhead_vs_ar']:>5.2f}x "
            f"{r['val_ntp_loss']:>7.3f} {di4_s:>7} {dw4_s:>7} "
            f"{100.0 * r['backbone_rankme_ratio']:>7.1f}% {r['backbone_isoscore']:>7.3f} "
            f"{100.0 * r['backbone_top1_energy_frac']:>5.1f}% {len(r['alerts'])}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Strict IsoFLOP Text-JEPA Bake-Off (SmolLM2 clone foundation)")
    p.add_argument("--preset", type=str, default="tiny", choices=["tiny", "smollm2_30m", "smollm2_135m"])
    p.add_argument("--variants", nargs="+", default=None, choices=list(BAKEOFF_VARIANTS.keys()))
    p.add_argument("--steps", type=int, default=60, help="Baseline AR steps defining the IsoFLOP budget")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--train-bin", type=str, default=None)
    p.add_argument("--val-bin", type=str, default=None)
    p.add_argument("--max-train-tokens", type=int, default=None, help="Optional cap on train tokens (for multi-epoch tests)")
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default=None)
    p.add_argument("--save-ckpts", action="store_true")
    p.add_argument("--val-every", type=int, default=0, help="Evaluate validation curve every N steps")
    p.add_argument("--quant-mode", type=str, default="none", choices=["none", "ternary_a8", "ternary_a4"])
    args = p.parse_args()

    rows = run_bakeoff(
        preset=args.preset,
        variants=args.variants,
        baseline_steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        eval_batches=args.eval_batches,
        train_bin=args.train_bin,
        val_bin=args.val_bin,
        max_train_tokens=args.max_train_tokens,
        device_str=args.device,
        seed=args.seed,
        out_dir=args.out_dir,
        save_ckpts=args.save_ckpts,
        val_every=args.val_every,
        quant_mode=args.quant_mode,
    )
    _print_table(rows)


if __name__ == "__main__":
    main()
