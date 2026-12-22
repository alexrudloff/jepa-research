"""Pretrained Open-Weight Triple-Crown Retrofit: SVD TransMLA + 1.58-Bit QAT + Pyramid JEPA + JEPA-MTP.

Converts any existing GQA Llama/SmolLM2/Qwen-style open-weight checkpoint into our Triple-Crown
architecture WITHOUT retraining from scratch:
  1. Exact SVD TransMLA initialization of `kv_down_proj`, `kv_norm`, `k_up_proj`, `v_up_proj`
     from stacked pretrained `[W_K; W_V]`, with empirical RMS calibration of `kv_norm.weight`
     so layer-0..L activation scales stay preserved on step 0.
  2. Optional native 1.58-bit ternary BitLinear QAT (`quant_mode="ternary_a8"`), Hybrid
     3:1 Sliding-Window (`sliding_window=128`), and 3-step self-speculative `JEPA-MTP` heads.
  3. Recovery continued pretraining racing Vanilla AR recovery vs Cross-Depth Pyramid JEPA
     + gentle ramped pre-RMSNorm SACReg (`0 -> lambda_reg` warmup to melt AR's 99% outlier cone
     without adaptation shock!).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from evals.downstream_bench import evaluate_all_downstream
from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.data import MemmapTokenDataset
from jepa_lm.model import JepaLlamaLM
from jepa_lm.quant import export_bitnet_158_inference_bundle
from jepa_lm.smollm2_weights import load_smollm2_135m
from jepa_lm.train_bakeoff import select_device
from jepa_lm.train_triple_crown import benchmark_decode_speed, evaluate_variant


@torch.no_grad()
def svd_transmla_load_pretrained(
    target: JepaLlamaLM,
    ref_model: JepaLlamaLM,
    calib_input_ids: torch.Tensor | None = None,
) -> dict[str, float]:
    """Load pretrained GQA weights into a Triple-Crown (MLA+SW+MTP+1.58b) target via SVD TransMLA.

    For each layer with `kv_latent_dim = r > 0`:
      - Stacks `[W_K; W_V]` of shape `(2 * d_kv, D)` and computes exact rank-`r` SVD `U S V^T`.
      - Sets `W_down = diag(sqrt(S[:r])) @ V[:r]` and `[W_up_k; W_up_v] = U[:, :r] @ diag(sqrt(S[:r]))`.
      - Calibrates `kv_norm.weight` using empirical input RMS (from `calib_input_ids` if provided)
        so `kv_norm(W_down x)` preserves the exact pre-normalization magnitude on step 0!
    """
    ref_sd = ref_model.state_dict()
    tgt_sd = target.state_dict()
    r = target.model_cfg.kv_latent_dim
    d_kv = target.model_cfg.num_key_value_heads * target.model_cfg.head_dim

    # Collect per-layer attention inputs from reference model for exact kv_norm RMS calibration
    calib_h: dict[int, torch.Tensor] = {}
    if calib_input_ids is not None and r > 0:
        ref_model.eval()
        hooks = []

        def _make_hook(idx: int):
            def _hook(_mod: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
                calib_h[idx] = args[0].detach().float().cpu()

            return _hook

        for i, blk in enumerate(ref_model.layers):
            hooks.append(blk.attn.register_forward_pre_hook(_make_hook(i)))
        ref_model(calib_input_ids.to(next(ref_model.parameters()).device))
        for h in hooks:
            h.remove()

    # Copy all directly matching weights (embed, norms, q_proj, o_proj, mlp, lm_head)
    copied = 0
    for k, v in ref_sd.items():
        if k in tgt_sd and tgt_sd[k].shape == v.shape:
            tgt_sd[k].copy_(v.to(dtype=tgt_sd[k].dtype, device=tgt_sd[k].device))
            copied += 1

    # Exact rank-r SVD factorization of stacked [W_K; W_V] per layer
    svd_var_retained: list[float] = []
    if r > 0:
        for i in range(target.model_cfg.num_hidden_layers):
            wk = ref_sd[f"layers.{i}.attn.k_proj.weight"].float().cpu()  # (d_kv, D)
            wv = ref_sd[f"layers.{i}.attn.v_proj.weight"].float().cpu()  # (d_kv, D)
            w_kv = torch.cat([wk, wv], dim=0)  # (2*d_kv, D)
            u, s, vh = torch.linalg.svd(w_kv, full_matrices=False)
            r_eff = min(r, s.numel())
            total_energy = float((s**2).sum().item())
            kept_energy = float((s[:r_eff] ** 2).sum().item())
            svd_var_retained.append(kept_energy / max(total_energy, 1e-12))

            sq = torch.sqrt(s[:r_eff].clamp_min(1e-8))
            w_down = torch.zeros((r, w_kv.shape[1]), dtype=torch.float32)
            w_up = torch.zeros((2 * d_kv, r), dtype=torch.float32)
            w_down[:r_eff, :] = sq.unsqueeze(1) * vh[:r_eff, :]
            w_up[:, :r_eff] = u[:, :r_eff] * sq.unsqueeze(0)

            # Calibrate RMSNorm weight so kv_norm(c) ~= c on calibration activations
            rms_scale = 1.0
            if i in calib_h:
                c_cal = calib_h[i] @ w_down.T  # (B, T, r)
                rms_scale = float(c_cal.pow(2).mean(dim=-1).sqrt().mean().clamp_min(1e-4).item())

            prefix = f"layers.{i}.attn"
            tgt_sd[f"{prefix}.kv_down_proj.weight"].copy_(w_down.to(tgt_sd[f"{prefix}.kv_down_proj.weight"].dtype))
            tgt_sd[f"{prefix}.kv_norm.weight"].fill_(rms_scale)
            tgt_sd[f"{prefix}.k_up_proj.weight"].copy_(w_up[:d_kv, :].to(tgt_sd[f"{prefix}.k_up_proj.weight"].dtype))
            tgt_sd[f"{prefix}.v_up_proj.weight"].copy_(w_up[d_kv:, :].to(tgt_sd[f"{prefix}.v_up_proj.weight"].dtype))

    target.load_state_dict(tgt_sd, strict=True)
    return {
        "copied_tensors": float(copied),
        "svd_mean_energy_retained": round(float(np.mean(svd_var_retained)), 4) if svd_var_retained else 1.0,
        "svd_min_energy_retained": round(float(np.min(svd_var_retained)), 4) if svd_var_retained else 1.0,
    }


def run_retrofit_race(
    train_bin: str,
    val_bin: str,
    out_dir: str,
    quant_mode: str = "ternary_a8",
    kv_latent_dim: int = 96,
    sliding_window: int = 128,
    mtp_steps: int = 3,
    steps: int = 2500,
    val_every: int = 500,
    batch_size: int = 8,
    seq_len: int = 512,
    lr: float = 3e-4,
    eval_batches: int = 20,
    downstream_limit: int = 500,
    device_str: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Retrofit official 2T-token SmolLM2-135M into Triple-Crown: AR recovery vs Pyramid JEPA recovery."""
    device = select_device(device_str)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    train_ds = MemmapTokenDataset(train_bin, seq_len=seq_len)
    val_ds = MemmapTokenDataset(val_bin, seq_len=seq_len)

    print("Loading official 2T-token HuggingFaceTB/SmolLM2-135M...", flush=True)
    ref_model, tokenizer = load_smollm2_135m(device="cpu", dtype=torch.float32)
    rng_cal = np.random.default_rng(0)
    calib_ids = val_ds.sample_batch(4, rng_cal, torch.device("cpu"))

    # Evaluate unmodified official baseline first
    ref_dev = ref_model.to(device).eval()
    base_ev = evaluate_variant(ref_dev, val_ds, batch_size, eval_batches, device, run_w4a4=True)
    base_ds = evaluate_all_downstream(ref_dev, tokenizer, device, limit=downstream_limit, max_seq_len=seq_len)
    print(
        f"[official_smollm2_135m] ValNTP={base_ev['val_ntp_loss']:.4f} (PPL={base_ev['val_ppl']:.2f}) "
        f"W4A4={base_ev['val_ntp_w4a4']:.4f} (PPL={base_ev['val_ppl_w4a4']:.2f}) "
        f"Avg5={100*base_ds['avg_5task_acc']:.2f}% LAMBADA={100*base_ds['lambada_openai']['acc']:.1f}%",
        flush=True,
    )
    ref_model = ref_dev.cpu()
    if device.type == "mps":
        torch.mps.empty_cache()

    base_cfg = ModelConfig.smollm2_135m()
    tc_cfg = replace(
        base_cfg,
        quant_mode=quant_mode,  # type: ignore[arg-type]
        kv_latent_dim=kv_latent_dim,
        sliding_window=sliding_window,
        global_layer_every=4,
        mtp_steps=mtp_steps,
        mtp_train_stride=8,
    )

    retrofit_variants: dict[str, JepaConfig] = {
        "retrofit_ar_recovery": JepaConfig(objective="none", regularizer="none"),
        "retrofit_jepa_pyramid_recovery": JepaConfig(
            objective="infonce",
            regularizer="sacreg",
            target_mode="last_chunk",
            chunk_size=2,
            proj_dim_mult=0.5,
            pyramid_taps=((0.375, 2), (0.625, 4), (0.75, 8)),
            sacreg_all_layers=True,
            jepa_warmup_frac=0.25,
            lambda_jepa=0.02,
            # Gentle SACReg weight for retrofitting shipped 99%-cone weights smoothly!
            lambda_reg=0.005,
            lambda_sadl=0.02,
        ),
    }

    summary: dict[str, Any] = {
        "official_baseline": {
            "eval": base_ev,
            "downstream": base_ds,
            "kv_cache_mb_4k": round(ref_model.kv_cache_bytes_for_ctx(4096, 2) / (1024**2), 3),
        },
        "retrofits": [],
    }

    for name, jcfg in retrofit_variants.items():
        torch.manual_seed(seed)
        model = JepaLlamaLM(tc_cfg, jcfg)
        svd_stats = svd_transmla_load_pretrained(model, ref_model, calib_input_ids=calib_ids)
        model = model.to(device)
        ev0 = evaluate_variant(model, val_ds, batch_size, min(8, eval_batches), device, run_w4a4=False)
        print(
            f"[{name}] SVD TransMLA init: energy={100*svd_stats['svd_mean_energy_retained']:.1f}% "
            f"(min={100*svd_stats['svd_min_energy_retained']:.1f}%) | step-0 ValNTP={ev0['val_ntp_loss']:.4f} (PPL={ev0['val_ppl']:.1f})",
            flush=True,
        )

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.01,
            betas=(0.9, 0.95),
        )
        warmup = max(20, steps // 10)

        def _lr_mult(step_idx: int) -> float:
            if step_idx < warmup:
                return float(step_idx + 1) / float(warmup)
            prog = float(step_idx - warmup) / float(max(steps - warmup, 1))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
        use_amp = device.type in ("cuda", "mps")
        rng = np.random.default_rng(seed)

        t0 = time.perf_counter()
        model.train()
        val_curve: list[dict[str, float]] = [{"step": 0.0, "tokens_seen": 0.0, "val_ntp_loss": ev0["val_ntp_loss"], "val_ppl": ev0["val_ppl"]}]
        for step_idx in range(steps):
            x = train_ds.sample_batch(batch_size, rng, device)
            opt.zero_grad(set_to_none=True)
            j_scale = 1.0
            if jcfg.jepa_warmup_frac > 0.0:
                j_warm = max(1, int(round(steps * jcfg.jepa_warmup_frac)))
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

            if (step_idx + 1) % 50 == 0 and device.type == "mps":
                torch.mps.empty_cache()

            if val_every > 0 and (step_idx + 1) % val_every == 0 and (step_idx + 1) < steps:
                ev = evaluate_variant(model, val_ds, batch_size, eval_batches, device, run_w4a4=False)
                val_curve.append({
                    "step": float(step_idx + 1),
                    "tokens_seen": float((step_idx + 1) * batch_size * seq_len),
                    "val_ntp_loss": ev["val_ntp_loss"],
                    "val_ppl": ev["val_ppl"],
                })
                print(
                    f"  -> [{name}] val@{step_idx + 1} ({(step_idx + 1) * batch_size * seq_len / 1e6:.2f}M tok): "
                    f"ValNTP={ev['val_ntp_loss']:.4f} (PPL={ev['val_ppl']:.2f})",
                    flush=True,
                )

            if (step_idx + 1) % max(1, steps // 5) == 0 or step_idx + 1 == steps:
                dt = time.perf_counter() - t0
                tps = ((step_idx + 1) * batch_size * seq_len) / max(dt, 1e-6)
                print(
                    f"[{name}] step {step_idx + 1}/{steps} ntp={out.ntp_loss.item():.3f} "
                    f"jepa={out.jepa_loss.item():.3f} reg={out.reg_loss.item():.3f} ({tps:,.0f} tok/s)",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        ev_f = evaluate_variant(model, val_ds, batch_size, eval_batches, device, run_w4a4=True)
        ds_f = evaluate_all_downstream(model, tokenizer, device, limit=downstream_limit, max_seq_len=seq_len)
        dec_f = benchmark_decode_speed(model, val_ds, device, num_prompts=8, prompt_len=64, gen_tokens=64)
        ckpt_dir = out_path / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "variant": name,
                "model_cfg": asdict(tc_cfg),
                "jepa_cfg": asdict(jcfg),
                "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            },
            ckpt_dir / f"{name}.pt",
        )
        pstats = export_bitnet_158_inference_bundle(model)[1] if quant_mode != "none" else {}

        row = {
            "variant": name,
            "quant_mode": quant_mode,
            "svd_init": svd_stats,
            "steps": steps,
            "tokens_seen": steps * batch_size * seq_len,
            "wall_clock_sec": round(elapsed, 2),
            "kv_cache_mb_4k": round(model.kv_cache_bytes_for_ctx(4096, 2) / (1024**2), 3),
            "kv_cache_mb_32k": round(model.kv_cache_bytes_for_ctx(32768, 2) / (1024**2), 3),
            "val_curve": val_curve,
            "eval": ev_f,
            "downstream": ds_f,
            "decode_bench": dec_f,
            "packed_158_stats": pstats,
        }
        summary["retrofits"].append(row)
        print(
            f"  => {name}: ValNTP={ev_f['val_ntp_loss']:.4f} (PPL={ev_f['val_ppl']:.2f}) "
            f"W4A4={ev_f['val_ntp_w4a4']:.4f} Avg5={100*ds_f['avg_5task_acc']:.2f}% "
            f"LAMBADA={100*ds_f['lambada_openai']['acc']:.1f}% Tok/Call={dec_f['tokens_per_backbone_call']:.2f}x "
            f"Speedup={dec_f['decode_wall_speedup']:.2f}x Alerts={len(ev_f['tier0_alerts'])}",
            flush=True,
        )

        (out_path / "retrofit_summary.json").write_text(json.dumps(summary, indent=2))
        del model, opt, sched
        if device.type == "mps":
            torch.mps.empty_cache()

    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-020 Pretrained SmolLM2-135M Triple-Crown SVD-TransMLA Retrofit.")
    p.add_argument("--train-bin", type=str, required=True)
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--quant-mode", type=str, default="ternary_a8", choices=["none", "ternary_a8", "ternary_a4"])
    p.add_argument("--kv-latent-dim", type=int, default=96)
    p.add_argument("--sliding-window", type=int, default=128)
    p.add_argument("--mtp-steps", type=int, default=3)
    p.add_argument("--steps", type=int, default=2500)
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--downstream-limit", type=int, default=500)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    run_retrofit_race(
        train_bin=args.train_bin,
        val_bin=args.val_bin,
        out_dir=args.out_dir,
        quant_mode=args.quant_mode,
        kv_latent_dim=args.kv_latent_dim,
        sliding_window=args.sliding_window,
        mtp_steps=args.mtp_steps,
        steps=args.steps,
        val_every=args.val_every,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        eval_batches=args.eval_batches,
        downstream_limit=args.downstream_limit,
        device_str=args.device,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
