"""Stage-2 Trainer for HC-JEPA (Hierarchical Chunk-JEPA) loading Stage-1 LosslessChunkAE.

Trains the L/K chunk-rate core semantic backbone + distributional JEPA predictor + tiny residual
local token decoder on FineWeb-Edu, comparing validation PPL, Layer-0 geometry, KV-cache MB/1K,
and INT4 weight-streaming bytes/token directly against matched vanilla AR Transformers!

Usage:
  python -m jepa_lm.train_hc_jepa \
      --chunk-ae runs/chunk_ae_k4/chunk_ae.pt \
      --train-bin data/fineweb_edu_20m/train.bin --val-bin data/fineweb_edu_20m/val.bin \
      --preset hc_30m --chunk-objective flow --steps 500 --batch-size 8 --seq-len 256 \
      --device mps --out-dir runs/hc_jepa_30m_flow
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

from evals.diagnostics import run_tier0_health_check, sadl_supply_demand_diagnostics
from jepa_lm.config import ModelConfig
from jepa_lm.data import MemmapTokenDataset
from jepa_lm.hc_jepa import HCJepaConfig, HCJepaLM, LosslessChunkAE
from jepa_lm.model import JepaLlamaLM
from jepa_lm.quant import int4_quantized_weights
from jepa_lm.train_bakeoff import select_device


def build_hc_config(
    preset: str,
    ae_cfg_dict: dict[str, Any],
    chunk_objective: str,
    local_layers: int = 2,
    core_layers: int | None = None,
    lambda_jepa: float = 0.2,
    lambda_reg: float = 0.05,
    use_sacreg: bool = False,
) -> HCJepaConfig:
    if preset == "hc_30m":
        return HCJepaConfig(
            vocab_size=ae_cfg_dict["vocab_size"],
            chunk_size=ae_cfg_dict["chunk_size"],
            chunk_dim=ae_cfg_dict["chunk_dim"],
            local_dim=ae_cfg_dict["local_dim"],
            local_layers=local_layers,
            local_heads=max(4, ae_cfg_dict["local_dim"] // 64),
            local_kv_heads=2,
            local_window=64,
            core_dim=384,
            core_layers=core_layers or 8,
            core_heads=6,
            core_kv_heads=2,
            core_ffn=1024,
            max_position_embeddings=2048,
            chunk_objective=chunk_objective,  # type: ignore[arg-type]
            lambda_jepa=lambda_jepa,
            lambda_reg=lambda_reg,
            use_sacreg=use_sacreg,
        )
    if preset == "hc_135m":
        cfg = HCJepaConfig.smollm2_135m_equivalent(chunk_size=ae_cfg_dict["chunk_size"])
        cfg.chunk_dim = ae_cfg_dict["chunk_dim"]
        cfg.local_dim = ae_cfg_dict["local_dim"]
        cfg.local_layers = local_layers
        if core_layers is not None:
            cfg.core_layers = core_layers
        cfg.chunk_objective = chunk_objective  # type: ignore[arg-type]
        cfg.lambda_jepa = lambda_jepa
        cfg.lambda_reg = lambda_reg
        cfg.use_sacreg = use_sacreg
        return cfg
    raise ValueError(f"Unknown preset: {preset}")


@torch.no_grad()
def evaluate_hc_jepa(
    model: HCJepaLM,
    val_ds: MemmapTokenDataset,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    rng = np.random.default_rng(999)
    ntp_losses, jepa_losses = [], []
    u_all, z_ctx_all, z_pred_all, z_tgt_all = [], [], [], []
    use_amp = device.type in ("cuda", "mps")

    for _ in range(eval_batches):
        x = val_ds.sample_batch(batch_size, rng, device)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = model(x)
        else:
            out = model(x)
        ntp_losses.append(float(out["ntp_loss"].item()))
        jepa_losses.append(float(out["jepa_loss"].item()))
        u_all.append(out["u_core"].cpu().float().numpy())
        z_ctx_all.append(out["z_ctx"].cpu().float().numpy())
        z_pred_all.append(out["z_pred"].cpu().float().numpy())
        z_tgt_all.append(out["z_tgt"].cpu().float().numpy())

    val_ntp = float(np.mean(ntp_losses))
    u_mat = np.concatenate(u_all, axis=0)
    zc_mat = np.concatenate(z_ctx_all, axis=0)
    zp_mat = np.concatenate(z_pred_all, axis=0)
    zt_mat = np.concatenate(z_tgt_all, axis=0)

    health = run_tier0_health_check(u_mat, z_pred=zp_mat, z_target=zt_mat, seed=0)
    sadl_diag = sadl_supply_demand_diagnostics(u_mat, zc_mat)

    # Measure group-32 INT4 weight PTQ drift on consumer hardware
    rng_q = np.random.default_rng(999)
    q_losses: list[float] = []
    with int4_quantized_weights(model, group_size=32):
        for _ in range(eval_batches):
            xq = val_ds.sample_batch(batch_size, rng_q, device)
            if use_amp:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    oq = model(xq)
            else:
                oq = model(xq)
            q_losses.append(float(oq["ntp_loss"].item()))
    val_int4 = float(np.mean(q_losses))

    model.train()
    return {
        "val_ntp_loss": val_ntp,
        "val_ppl": float(math.exp(min(val_ntp, 20.0))),
        "val_ntp_int4": val_int4,
        "val_ppl_int4": float(math.exp(min(val_int4, 20.0))),
        "int4_ntp_delta": val_int4 - val_ntp,
        "val_jepa_loss": float(np.mean(jepa_losses)),
        "tier0_metrics": health.metrics,
        "tier0_alerts": health.alerts,
        "sadl_diag": sadl_diag,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train Stage-2 HC-JEPA on FineWeb-Edu.")
    p.add_argument("--chunk-ae", type=str, required=True, help="Path to Stage-1 chunk_ae.pt")
    p.add_argument("--train-bin", type=str, required=True)
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--preset", type=str, default="hc_30m", choices=["hc_30m", "hc_135m"])
    p.add_argument("--chunk-objective", type=str, default="flow", choices=["flow", "infonce", "mop", "energy", "cosine", "mse"])
    p.add_argument("--local-layers", type=int, default=2)
    p.add_argument("--core-layers", type=int, default=None)
    p.add_argument("--lambda-jepa", type=float, default=0.2)
    p.add_argument("--lambda-reg", type=float, default=0.05)
    p.add_argument("--use-sacreg", action="store_true")
    p.add_argument("--steps", type=int, default=500, help="Explicit steps (or equal-token checkpoint if --isoflop-ar-steps set)")
    p.add_argument(
        "--isoflop-ar-steps",
        type=int,
        default=0,
        help="If >0, match total active FLOPs of this many vanilla AR steps (logs both equal-token and equal-FLOP eval!)",
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="runs/hc_jepa_30m_flow")
    args = p.parse_args()

    device = select_device(args.device)
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.chunk_ae, map_location="cpu")
    ae_cfg = HCJepaConfig(**ckpt["cfg"])
    chunk_ae = LosslessChunkAE(ae_cfg)
    chunk_ae.load_state_dict(ckpt["state_dict"], strict=True)

    hc_cfg = build_hc_config(
        args.preset,
        ckpt["cfg"],
        args.chunk_objective,
        local_layers=args.local_layers,
        core_layers=args.core_layers,
        lambda_jepa=args.lambda_jepa,
        lambda_reg=args.lambda_reg,
        use_sacreg=args.use_sacreg,
    )
    model = HCJepaLM(hc_cfg, chunk_ae=chunk_ae, freeze_ae=True).to(device)

    # Compute exact efficiency & active FLOP comparison against matched vanilla AR Transformer
    ar_ref_cfg = ModelConfig.smollm2_30m() if args.preset == "hc_30m" else ModelConfig.smollm2_135m()
    ar_ref = JepaLlamaLM(ar_ref_cfg)
    ar_kv_mb = ar_ref.kv_cache_bytes_per_1k_tokens(2) / (1024**2)
    hc_kv_mb = model.kv_cache_bytes_per_1k_tokens(2) / (1024**2)
    ar_bw_mb = (ar_ref.num_parameters() * 0.5) / (1024**2)
    hc_bw_mb = model.inference_weight_bytes_per_token(0.5) / (1024**2)
    ar_step_flops = ar_ref.estimate_step_flops(args.batch_size, args.seq_len)
    hc_step_flops = model.estimate_step_flops(args.batch_size, args.seq_len)
    flop_reduction = ar_step_flops / hc_step_flops
    del ar_ref

    total_steps = args.steps
    equal_tok_step: int | None = None
    if args.isoflop_ar_steps > 0:
        iso_budget = ar_step_flops * float(args.isoflop_ar_steps)
        total_steps = max(args.steps, int(round(iso_budget / hc_step_flops)))
        equal_tok_step = args.isoflop_ar_steps

    train_ds = MemmapTokenDataset(args.train_bin, seq_len=args.seq_len)
    val_ds = MemmapTokenDataset(args.val_bin, seq_len=args.seq_len)

    print(
        f"HC-JEPA ({args.preset}, obj={args.chunk_objective}, K={hc_cfg.chunk_size}, L_loc={hc_cfg.local_layers}, "
        f"sacreg={hc_cfg.use_sacreg}) trainable={model.num_parameters(True):,} device={device} | "
        f"KV={hc_kv_mb:.2f}MB vs AR {ar_kv_mb:.2f}MB ({ar_kv_mb/hc_kv_mb:.2f}x smaller) | "
        f"INT4 BW/tok={hc_bw_mb:.2f}MB vs AR {ar_bw_mb:.2f}MB ({ar_bw_mb/hc_bw_mb:.2f}x less) | "
        f"Train FLOPs/tok={flop_reduction:.2f}x fewer -> running {total_steps} steps",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.05,
        betas=(0.9, 0.95),
    )
    warmup = max(10, total_steps // 10)

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = float(step_idx - warmup) / float(max(total_steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    use_amp = device.type in ("cuda", "mps")
    rng = np.random.default_rng(args.seed)

    t0 = time.perf_counter()
    model.train()
    log_every = max(1, total_steps // 6)
    equal_token_eval: dict[str, Any] | None = None
    val_curve: list[dict[str, Any]] = []
    for step in range(total_steps):
        x = train_ds.sample_batch(args.batch_size, rng, device)
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = model(x)
        else:
            out = model(x)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if (step + 1) % 50 == 0 and device.type == "mps":
            torch.mps.empty_cache()

        if (step + 1) % log_every == 0 or step + 1 == total_steps:
            dt = time.perf_counter() - t0
            tps = ((step + 1) * args.batch_size * args.seq_len) / max(dt, 1e-6)
            print(
                f"[hc_jepa:{args.chunk_objective}] step {step + 1}/{total_steps} "
                f"ntp={out['ntp_loss'].item():.3f} jepa={out['jepa_loss'].item():.3f} "
                f"reg={out['reg_loss'].item():.3f} sadl={out['sadl_loss'].item():.3f} ({tps:,.0f} tok/s)",
                flush=True,
            )

        if equal_tok_step is not None and (step + 1) == equal_tok_step and equal_tok_step < total_steps:
            equal_token_eval = evaluate_hc_jepa(
                model, val_ds, batch_size=args.batch_size, eval_batches=args.eval_batches, device=device
            )
            val_curve.append({
                "step": step + 1,
                "tokens_seen": (step + 1) * args.batch_size * args.seq_len,
                "val_ntp_loss": equal_token_eval["val_ntp_loss"],
                "val_ppl": equal_token_eval["val_ppl"],
                "int4_ntp_delta": equal_token_eval["int4_ntp_delta"],
                "backbone_isoscore": equal_token_eval["tier0_metrics"]["backbone_isoscore"],
                "backbone_top1_energy_frac": equal_token_eval["tier0_metrics"]["backbone_top1_energy_frac"],
            })
            print(
                f"  -> Equal-token checkpoint (step {equal_tok_step}, {equal_tok_step * args.batch_size * args.seq_len:,} tok): "
                f"val_ntp={equal_token_eval['val_ntp_loss']:.4f} val_ppl={equal_token_eval['val_ppl']:.2f} "
                f"dINT4={equal_token_eval['int4_ntp_delta']:+.4f} "
                f"Iso={equal_token_eval['tier0_metrics']['backbone_isoscore']:.3f} "
                f"Top1={100*equal_token_eval['tier0_metrics']['backbone_top1_energy_frac']:.1f}%",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    eval_res = evaluate_hc_jepa(model, val_ds, batch_size=args.batch_size, eval_batches=args.eval_batches, device=device)
    val_curve.append({
        "step": total_steps,
        "tokens_seen": total_steps * args.batch_size * args.seq_len,
        "val_ntp_loss": eval_res["val_ntp_loss"],
        "val_ppl": eval_res["val_ppl"],
        "int4_ntp_delta": eval_res["int4_ntp_delta"],
        "backbone_isoscore": eval_res["tier0_metrics"]["backbone_isoscore"],
        "backbone_top1_energy_frac": eval_res["tier0_metrics"]["backbone_top1_energy_frac"],
    })

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(hc_cfg), "state_dict": model.state_dict()}, out_dir / "hc_jepa.pt")
    summary = {
        "preset": args.preset,
        "chunk_objective": args.chunk_objective,
        "chunk_size": hc_cfg.chunk_size,
        "local_layers": hc_cfg.local_layers,
        "use_sacreg": hc_cfg.use_sacreg,
        "trainable_params": model.num_parameters(True),
        "total_params": model.num_parameters(False),
        "steps": total_steps,
        "tokens_seen": total_steps * args.batch_size * args.seq_len,
        "step_flops_hc": hc_step_flops,
        "step_flops_ar_ref": ar_step_flops,
        "train_flops_per_token_reduction_vs_ar": round(flop_reduction, 3),
        "total_active_flops": hc_step_flops * float(total_steps),
        "wall_clock_sec": round(elapsed, 2),
        "train_tokens_per_sec": round((total_steps * args.batch_size * args.seq_len) / max(elapsed, 1e-6), 1),
        "kv_cache_mb_per_1k_bf16": round(hc_kv_mb, 3),
        "kv_cache_reduction_vs_ar": round(ar_kv_mb / hc_kv_mb, 2),
        "int4_weight_mb_per_token": round(hc_bw_mb, 3),
        "int4_bandwidth_reduction_vs_ar": round(ar_bw_mb / hc_bw_mb, 2),
        "equal_token_checkpoint_step": equal_tok_step,
        "equal_token_eval": equal_token_eval,
        "val_curve": val_curve,
        "eval": eval_res,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
