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
from jepa_lm.train_bakeoff import select_device


def build_hc_config(preset: str, ae_cfg_dict: dict[str, Any], chunk_objective: str) -> HCJepaConfig:
    if preset == "hc_30m":
        return HCJepaConfig(
            vocab_size=ae_cfg_dict["vocab_size"],
            chunk_size=ae_cfg_dict["chunk_size"],
            chunk_dim=ae_cfg_dict["chunk_dim"],
            local_dim=ae_cfg_dict["local_dim"],
            local_layers=2,
            local_heads=4,
            local_kv_heads=2,
            local_window=64,
            core_dim=384,
            core_layers=8,
            core_heads=6,
            core_kv_heads=2,
            core_ffn=1024,
            max_position_embeddings=2048,
            chunk_objective=chunk_objective,  # type: ignore[arg-type]
        )
    if preset == "hc_135m":
        cfg = HCJepaConfig.smollm2_135m_equivalent(chunk_size=ae_cfg_dict["chunk_size"])
        cfg.chunk_dim = ae_cfg_dict["chunk_dim"]
        cfg.local_dim = ae_cfg_dict["local_dim"]
        cfg.chunk_objective = chunk_objective  # type: ignore[arg-type]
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
    model.train()
    return {
        "val_ntp_loss": val_ntp,
        "val_ppl": float(math.exp(min(val_ntp, 20.0))),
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
    p.add_argument("--chunk-objective", type=str, default="flow", choices=["flow", "mop", "energy", "cosine", "mse"])
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=6e-4)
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

    hc_cfg = build_hc_config(args.preset, ckpt["cfg"], args.chunk_objective)
    model = HCJepaLM(hc_cfg, chunk_ae=chunk_ae, freeze_ae=True).to(device)

    # Compute exact efficiency comparison against matched vanilla AR Transformer
    ar_ref_cfg = ModelConfig.smollm2_30m() if args.preset == "hc_30m" else ModelConfig.smollm2_135m()
    ar_ref = JepaLlamaLM(ar_ref_cfg)
    ar_kv_mb = ar_ref.kv_cache_bytes_per_1k_tokens(2) / (1024**2)
    hc_kv_mb = model.kv_cache_bytes_per_1k_tokens(2) / (1024**2)
    ar_bw_mb = (ar_ref.num_parameters() * 0.5) / (1024**2)
    hc_bw_mb = model.inference_weight_bytes_per_token(0.5) / (1024**2)
    del ar_ref

    train_ds = MemmapTokenDataset(args.train_bin, seq_len=args.seq_len)
    val_ds = MemmapTokenDataset(args.val_bin, seq_len=args.seq_len)

    print(
        f"HC-JEPA ({args.preset}, obj={args.chunk_objective}, K={hc_cfg.chunk_size}) "
        f"trainable={model.num_parameters(True):,} device={device} | "
        f"KV={hc_kv_mb:.2f}MB vs AR {ar_kv_mb:.2f}MB ({ar_kv_mb/hc_kv_mb:.2f}x smaller) | "
        f"INT4 BW/tok={hc_bw_mb:.2f}MB vs AR {ar_bw_mb:.2f}MB ({ar_bw_mb/hc_bw_mb:.2f}x less)",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.05,
        betas=(0.9, 0.95),
    )
    warmup = max(10, args.steps // 10)

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = float(step_idx - warmup) / float(max(args.steps - warmup, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    use_amp = device.type in ("cuda", "mps")
    rng = np.random.default_rng(args.seed)

    t0 = time.perf_counter()
    model.train()
    log_every = max(1, args.steps // 5)
    for step in range(args.steps):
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

        if (step + 1) % log_every == 0 or step + 1 == args.steps:
            dt = time.perf_counter() - t0
            tps = ((step + 1) * args.batch_size * args.seq_len) / max(dt, 1e-6)
            print(
                f"[hc_jepa:{args.chunk_objective}] step {step + 1}/{args.steps} "
                f"ntp={out['ntp_loss'].item():.3f} jepa={out['jepa_loss'].item():.3f} "
                f"reg={out['reg_loss'].item():.3f} sadl={out['sadl_loss'].item():.3f} ({tps:,.0f} tok/s)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    eval_res = evaluate_hc_jepa(model, val_ds, batch_size=args.batch_size, eval_batches=8, device=device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(hc_cfg), "state_dict": model.state_dict()}, out_dir / "hc_jepa.pt")
    summary = {
        "preset": args.preset,
        "chunk_objective": args.chunk_objective,
        "chunk_size": hc_cfg.chunk_size,
        "trainable_params": model.num_parameters(True),
        "total_params": model.num_parameters(False),
        "steps": args.steps,
        "tokens_seen": args.steps * args.batch_size * args.seq_len,
        "wall_clock_sec": round(elapsed, 2),
        "train_tokens_per_sec": round((args.steps * args.batch_size * args.seq_len) / max(elapsed, 1e-6), 1),
        "kv_cache_mb_per_1k_bf16": round(hc_kv_mb, 3),
        "kv_cache_reduction_vs_ar": round(ar_kv_mb / hc_kv_mb, 2),
        "int4_weight_mb_per_token": round(hc_bw_mb, 3),
        "int4_bandwidth_reduction_vs_ar": round(ar_bw_mb / hc_bw_mb, 2),
        "eval": eval_res,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
