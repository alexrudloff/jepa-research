"""Stage-1 Trainer for HC-JEPA's K=4 LosslessChunkAE on FineWeb-Edu.

Validates the core CALM/HC-JEPA gate on real 49,152-vocab FineWeb-Edu text:
  - Per-token reconstruction accuracy (target >99.9%)
  - Exact 4-token chunk reconstruction accuracy (target >99.5%)
  - Layer-0 latent geometry (RankMe, IsoScore, SIGReg)
  - Simulated per-group INT4 latent quantization reconstruction accuracy & drift!

Usage:
  python -m jepa_lm.train_chunk_ae \
      --train-bin data/fineweb_edu_20m/train.bin --val-bin data/fineweb_edu_20m/val.bin \
      --steps 1500 --batch-size 64 --seq-len 256 --device mps --out-dir runs/chunk_ae_k4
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

from evals.diagnostics import quantization_representation_drift, run_tier0_health_check
from jepa_lm.data import MemmapTokenDataset
from jepa_lm.hc_jepa import HCJepaConfig, LosslessChunkAE
from jepa_lm.train_bakeoff import select_device


@torch.no_grad()
def evaluate_chunk_ae(
    ae: LosslessChunkAE,
    val_ds: MemmapTokenDataset,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
) -> dict[str, Any]:
    ae.eval()
    rng = np.random.default_rng(777)
    k = ae.cfg.chunk_size
    tok_accs, chunk_accs, recon_losses = [], [], []
    int4_tok_accs, int4_chunk_accs = [], []
    z_fp_all, z_q_all = [], []

    for _ in range(eval_batches):
        x = val_ds.sample_batch(batch_size, rng, device)
        out = ae.forward_stage1(x, lambda_visreg=0.0)
        tok_accs.append(float(out["tok_acc"].item()))
        chunk_accs.append(float(out["exact_chunk_acc"].item()))
        recon_losses.append(float(out["recon_loss"].item()))

        # Test INT4 per-group (g=64) quantization of chunk latents directly through the decoder!
        z = out["latents"]  # (B, C, dc)
        b, c, dc = z.shape
        g = 64
        z_g = z.float().view(b, c, dc // g, g)
        scale = (z_g.abs().amax(dim=-1, keepdim=True) / 7.0).clamp_min(1e-8)
        z_q = (torch.round(z_g / scale).clamp(-7, 7) * scale).view(b, c, dc).to(z.dtype)

        # Chunked decode to keep eval VRAM <200 MB
        n_c = x.shape[1] // k
        chunks = x[:, : n_c * k].view(b, n_c, k)
        h_q = ae.dec_norm(ae.dec_mlp(z_q).view(b, n_c, k, ae.cfg.local_dim)).reshape(-1, ae.cfg.local_dim)
        q_preds_list = [ae.lm_head(h_q[s : s + 1024]).argmax(dim=-1) for s in range(0, h_q.shape[0], 1024)]
        q_preds = torch.cat(q_preds_list, dim=0).view(b, n_c, k)
        int4_tok_accs.append(float((q_preds == chunks).float().mean().item()))
        int4_chunk_accs.append(float((q_preds == chunks).all(dim=-1).float().mean().item()))

        z_fp_all.append(z.reshape(-1, dc).float().cpu().numpy())
        z_q_all.append(z_q.reshape(-1, dc).float().cpu().numpy())

    z_fp_mat = np.concatenate(z_fp_all, axis=0)[:2048]
    z_q_mat = np.concatenate(z_q_all, axis=0)[:2048]
    health = run_tier0_health_check(z_fp_mat, seed=0)
    q_drift = quantization_representation_drift(z_fp_mat, z_q_mat)

    ae.train()
    return {
        "val_recon_loss": float(np.mean(recon_losses)),
        "val_tok_acc": float(np.mean(tok_accs)),
        "val_exact_chunk_acc": float(np.mean(chunk_accs)),
        "val_int4_tok_acc": float(np.mean(int4_tok_accs)),
        "val_int4_exact_chunk_acc": float(np.mean(int4_chunk_accs)),
        "tier0_metrics": health.metrics,
        "tier0_alerts": health.alerts,
        "int4_latent_drift": q_drift,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train Stage-1 LosslessChunkAE (K=4) on FineWeb-Edu.")
    p.add_argument("--train-bin", type=str, required=True)
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--chunk-size", type=int, default=4)
    p.add_argument("--chunk-dim", type=int, default=256)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lambda-visreg", type=float, default=0.01)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="runs/chunk_ae_k4")
    args = p.parse_args()

    device = select_device(args.device)
    torch.manual_seed(args.seed)
    cfg = HCJepaConfig.smollm2_135m_equivalent(chunk_size=args.chunk_size)
    cfg.chunk_dim = args.chunk_dim
    cfg.local_dim = args.chunk_dim

    ae = LosslessChunkAE(cfg).to(device)
    train_ds = MemmapTokenDataset(args.train_bin, seq_len=args.seq_len)
    val_ds = MemmapTokenDataset(args.val_bin, seq_len=args.seq_len)

    n_params = sum(p.numel() for p in ae.parameters())
    print(f"LosslessChunkAE K={args.chunk_size} dim={args.chunk_dim} params={n_params:,} device={device}", flush=True)

    opt = torch.optim.AdamW(ae.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = max(20, args.steps // 15)

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        progress = float(step_idx - warmup) / float(max(args.steps - warmup, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    use_amp = device.type in ("cuda", "mps")
    rng = np.random.default_rng(args.seed)

    t0 = time.perf_counter()
    ae.train()
    log_every = max(1, args.steps // 10)
    for step in range(args.steps):
        x = train_ds.sample_batch(args.batch_size, rng, device)
        opt.zero_grad(set_to_none=True)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = ae.forward_stage1(x, lambda_visreg=args.lambda_visreg)
        else:
            out = ae.forward_stage1(x, lambda_visreg=args.lambda_visreg)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(ae.parameters(), 1.0)
        opt.step()
        sched.step()

        if (step + 1) % 100 == 0 and device.type == "mps":
            torch.mps.empty_cache()

        if (step + 1) % log_every == 0 or step + 1 == args.steps:
            dt = time.perf_counter() - t0
            tps = ((step + 1) * args.batch_size * args.seq_len) / max(dt, 1e-6)
            print(
                f"step {step + 1}/{args.steps} recon={out['recon_loss'].item():.4f} "
                f"reg={out['reg_loss'].item():.3f} tok_acc={100*out['tok_acc'].item():.2f}% "
                f"chunk_acc={100*out['exact_chunk_acc'].item():.2f}% ({tps:,.0f} tok/s)",
                flush=True,
            )

    eval_res = evaluate_chunk_ae(ae, val_ds, batch_size=32, eval_batches=8, device=device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(cfg), "state_dict": ae.state_dict()}, out_dir / "chunk_ae.pt")
    summary = {
        "params": n_params,
        "steps": args.steps,
        "tokens_seen": args.steps * args.batch_size * args.seq_len,
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "eval": eval_res,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
