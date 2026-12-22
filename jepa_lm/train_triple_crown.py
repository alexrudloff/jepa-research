"""EXP-016 Triple-Crown Race: 10x Smaller Weights (1.58-bit) + 15x Smaller KV (MLA+SW) + Lossless JEPA-MTP Decode.

Races full-KV BF16 AR against compressed-KV (DeepSeek-MLA Low-Rank Latent KV + 3:1 Sliding-Window)
and self-speculative multi-token drafting (JEPA-MTP), both with and without Multi-Timescale Cross-Depth
JEPA Pyramid + All-Layer Pre-RMSNorm SACReg, at strictly matched active FLOPs.

After training, benchmarks every checkpoint on REAL held-out FineWeb-Edu prompts for:
  1. Bit-exact lossless greedy speculative vs standard decoding parity,
  2. Mean accepted tokens per backbone step (tokens/call) & real wall-clock tok/s speedup,
  3. Exact KV cache footprint at 1K, 4K, and 32K context,
  4. Physically packed 1.58-bit backbone size (5 trits/byte) & strict W4A4/W1.58A4 resilience,
  5. Tier-0 representation health (RankMe%, IsoScore, Top-1%, SIGReg, alerts).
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

from evals.diagnostics import run_tier0_health_check
from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.data import MemmapTokenDataset, SyntheticBranchingCorpus
from jepa_lm.model import JepaLlamaLM
from jepa_lm.quant import export_bitnet_158_inference_bundle, w4a4_quantized_model
from jepa_lm.train_bakeoff import BAKEOFF_VARIANTS, select_device


def build_triple_crown_specs(
    preset: str = "smollm2_30m",
    kv_latent_dim: int = 0,
    sliding_window: int = 64,
    global_layer_every: int = 4,
    mtp_steps: int = 3,
    mtp_train_stride: int = 8,
) -> dict[str, tuple[ModelConfig, JepaConfig]]:
    if preset == "tiny":
        base = ModelConfig.tiny_debug(vocab_size=512)
        kv_latent_dim = kv_latent_dim if kv_latent_dim > 0 else 32
        sliding_window = min(sliding_window, 32)
        global_layer_every = 2
        mtp_train_stride = 4
    elif preset == "smollm2_135m":
        base = ModelConfig.smollm2_135m()
        kv_latent_dim = kv_latent_dim if kv_latent_dim > 0 else 96
    else:
        base = ModelConfig.smollm2_30m()
        kv_latent_dim = kv_latent_dim if kv_latent_dim > 0 else 64

    ar_jepa = BAKEOFF_VARIANTS["ar_baseline"]
    pyr_jepa = BAKEOFF_VARIANTS["jepa_pyramid_2_4_8_allsacreg"]

    m_bf16_full = replace(base, quant_mode="none", kv_latent_dim=0, sliding_window=0, mtp_steps=0)
    m_158_full = replace(base, quant_mode="ternary_a8", kv_latent_dim=0, sliding_window=0, mtp_steps=0)
    m_158_mla_sw = replace(
        base,
        quant_mode="ternary_a8",
        kv_latent_dim=kv_latent_dim,
        sliding_window=sliding_window,
        global_layer_every=global_layer_every,
        mtp_steps=0,
    )
    m_158_mla_sw_mtp = replace(
        m_158_mla_sw,
        mtp_steps=mtp_steps,
        mtp_train_stride=mtp_train_stride,
    )

    return {
        "ar_full_kv_bf16": (m_bf16_full, ar_jepa),
        "ar_full_kv_158b": (m_158_full, ar_jepa),
        "ar_mla_sw_158b": (m_158_mla_sw, ar_jepa),
        "jepa_pyramid_mla_sw_158b": (m_158_mla_sw, pyr_jepa),
        "ar_mla_sw_mtp_158b": (m_158_mla_sw_mtp, ar_jepa),
        "jepa_triple_crown_158b": (m_158_mla_sw_mtp, pyr_jepa),
    }


def _sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def benchmark_decode_speed(
    model: JepaLlamaLM,
    val_ds: Any,
    device: torch.device,
    num_prompts: int = 8,
    prompt_len: int = 64,
    gen_tokens: int = 64,
    seed: int = 123,
) -> dict[str, float]:
    """Benchmark real batch=1 KV-cached standard vs lossless JEPA-MTP speculative decoding."""
    model.eval()
    rng = np.random.default_rng(seed)
    prompts: list[torch.Tensor] = []
    for _ in range(num_prompts):
        batch = val_ds.sample_batch(1, rng, device)
        prompts.append(batch[:, :prompt_len].contiguous())

    use_amp = device.type in ("cuda", "mps")

    # Warmup 1 prompt (compiles Metal/CUDA graphs before timing)
    if use_amp:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            model.generate_standard(prompts[0], max_new_tokens=8)
            if len(model.mtp_heads) > 0:
                model.generate_speculative(prompts[0], max_new_tokens=8)
    else:
        model.generate_standard(prompts[0], max_new_tokens=8)
        if len(model.mtp_heads) > 0:
            model.generate_speculative(prompts[0], max_new_tokens=8)
    _sync_device(device)

    # 1. Standard 1-tok/step decode
    std_outs: list[torch.Tensor] = []
    t0 = time.perf_counter()
    for p in prompts:
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                ids, _ = model.generate_standard(p, max_new_tokens=gen_tokens)
        else:
            ids, _ = model.generate_standard(p, max_new_tokens=gen_tokens)
        std_outs.append(ids)
    _sync_device(device)
    dt_std = max(time.perf_counter() - t0, 1e-6)
    std_tps = float(num_prompts * gen_tokens) / dt_std

    res: dict[str, float] = {
        "std_decode_tok_per_sec": round(std_tps, 2),
        "spec_decode_tok_per_sec": round(std_tps, 2),
        "decode_wall_speedup": 1.0,
        "tokens_per_backbone_call": 1.0,
        "mean_draft_accept_rate": 0.0,
        "spec_exact_match_rate": 1.0,
    }

    if len(model.mtp_heads) == 0:
        model.train()
        return res

    # 2. Lossless JEPA-MTP speculative decode (verify bit-exact parity!)
    spec_outs: list[torch.Tensor] = []
    tpcs: list[float] = []
    accepts: list[float] = []
    t1 = time.perf_counter()
    for p in prompts:
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                ids, st = model.generate_speculative(p, max_new_tokens=gen_tokens)
        else:
            ids, st = model.generate_speculative(p, max_new_tokens=gen_tokens)
        spec_outs.append(ids)
        tpcs.append(st["tokens_per_backbone_call"])
        accepts.append(st["mean_draft_accept_rate"])
    _sync_device(device)
    dt_spec = max(time.perf_counter() - t1, 1e-6)
    spec_tps = float(num_prompts * gen_tokens) / dt_spec
    exact_matches = sum(1 for a, b in zip(std_outs, spec_outs) if torch.equal(a, b))

    res.update({
        "spec_decode_tok_per_sec": round(spec_tps, 2),
        "decode_wall_speedup": round(spec_tps / max(std_tps, 1e-6), 3),
        "tokens_per_backbone_call": round(float(np.mean(tpcs)), 3),
        "mean_draft_accept_rate": round(float(np.mean(accepts)), 4),
        "spec_exact_match_rate": round(float(exact_matches) / float(num_prompts), 4),
    })
    model.train()
    return res


@torch.no_grad()
def evaluate_variant(
    model: JepaLlamaLM,
    val_ds: Any,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    seed: int = 999,
    run_w4a4: bool = True,
) -> dict[str, Any]:
    model.eval()
    use_amp = device.type in ("cuda", "mps")
    rng = np.random.default_rng(seed)
    ntp_l: list[float] = []
    h_all: list[np.ndarray] = []
    zp_all: list[np.ndarray] = []
    zt_all: list[np.ndarray] = []

    for i in range(eval_batches):
        x = val_ds.sample_batch(batch_size, rng, device)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = model(x, labels=x, return_diagnostics=(i < 4))
        else:
            out = model(x, labels=x, return_diagnostics=(i < 4))
        ntp_l.append(float(out.ntp_loss.item()))
        if i < 4:
            if "h_ctx" in out.diagnostics:
                h_all.append(out.diagnostics["h_ctx"].cpu().float().numpy())
                zp_all.append(out.diagnostics["z_pred"].cpu().float().numpy())
                zt_all.append(out.diagnostics["z_tgt"].cpu().float().numpy())
            else:
                if use_amp:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        hm = model.encode_hidden(x, layer=model.jepa_layer)
                else:
                    hm = model.encode_hidden(x, layer=model.jepa_layer)
                h_all.append(hm.reshape(-1, model.model_cfg.hidden_size).cpu().float().numpy())

    val_ntp = float(np.mean(ntp_l))
    val_w4a4 = val_ntp
    if run_w4a4:
        rng_w = np.random.default_rng(seed)
        w4_l: list[float] = []
        with w4a4_quantized_model(model, weight_group_size=32, act_group_size=0):
            for _ in range(eval_batches):
                xw = val_ds.sample_batch(batch_size, rng_w, device)
                if use_amp:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        ow = model(xw, labels=xw)
                else:
                    ow = model(xw, labels=xw)
                w4_l.append(float(ow.ntp_loss.item()))
        val_w4a4 = float(np.mean(w4_l))

    h_mat = np.concatenate(h_all, axis=0)
    if h_mat.shape[0] > 2048:
        h_mat = h_mat[np.linspace(0, h_mat.shape[0] - 1, 2048, dtype=int)]
    if zp_all:
        zp = np.concatenate(zp_all, axis=0)
        zt = np.concatenate(zt_all, axis=0)
        if zp.shape[0] > 2048:
            idx = np.linspace(0, zp.shape[0] - 1, 2048, dtype=int)
            zp, zt = zp[idx], zt[idx]
        health = run_tier0_health_check(h_mat, z_pred=zp, z_target=zt, seed=0)
    else:
        health = run_tier0_health_check(h_mat, seed=0)

    model.train()
    return {
        "val_ntp_loss": val_ntp,
        "val_ppl": float(math.exp(min(val_ntp, 20.0))),
        "val_ntp_w4a4": val_w4a4,
        "val_ppl_w4a4": float(math.exp(min(val_w4a4, 20.0))),
        "w4a4_ntp_delta": val_w4a4 - val_ntp,
        "tier0_metrics": health.metrics,
        "tier0_alerts": health.alerts,
    }


def run_triple_crown(
    preset: str = "smollm2_30m",
    variants: list[str] | None = None,
    train_bin: str | None = None,
    val_bin: str | None = None,
    baseline_steps: int = 4000,
    val_every: int = 1000,
    save_every: int = 0,
    resume: bool = False,
    kv_latent_dim: int = 0,
    sliding_window: int = 64,
    global_layer_every: int = 4,
    mtp_steps: int = 3,
    batch_size: int = 8,
    seq_len: int = 256,
    lr: float = 1.2e-3,
    eval_batches: int = 20,
    decode_prompts: int = 8,
    decode_tokens: int = 64,
    device_str: str = "auto",
    seed: int = 42,
    save_ckpts: bool = False,
    out_dir: str | None = None,
) -> list[dict[str, Any]]:
    device = select_device(device_str)
    specs = build_triple_crown_specs(
        preset=preset,
        kv_latent_dim=kv_latent_dim,
        sliding_window=sliding_window,
        global_layer_every=global_layer_every,
        mtp_steps=mtp_steps,
    )
    chosen = variants or [
        "ar_full_kv_bf16",
        "ar_mla_sw_158b",
        "jepa_pyramid_mla_sw_158b",
        "ar_mla_sw_mtp_158b",
        "jepa_triple_crown_158b",
    ]

    if train_bin and val_bin:
        train_ds: Any = MemmapTokenDataset(train_bin, seq_len=seq_len)
        val_ds: Any = MemmapTokenDataset(val_bin, seq_len=seq_len)
    else:
        v_sz = specs["ar_full_kv_bf16"][0].vocab_size
        train_ds = SyntheticBranchingCorpus(vocab_size=v_sz, seq_len=seq_len, seed=seed)
        val_ds = SyntheticBranchingCorpus(vocab_size=v_sz, seq_len=seq_len, seed=seed + 1000)

    # Exact IsoFLOP reference budget from ar_full_kv_bf16
    ref_m = JepaLlamaLM(*specs["ar_full_kv_bf16"])
    ar_step_flops = ref_m.estimate_step_flops(batch_size, seq_len)
    iso_budget = ar_step_flops * float(baseline_steps)
    del ref_m

    rows: list[dict[str, Any]] = []
    out_path = Path(out_dir) if out_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)
        summary_file = out_path / "triple_crown_summary.json"
        if resume and summary_file.exists():
            prev = json.loads(summary_file.read_text())
            rows = list(prev.get("results", []))
    done_variants = {r["variant"] for r in rows}

    for name in chosen:
        if resume and name in done_variants:
            print(f"[{name}] already completed in summary — skipping (resume=True)", flush=True)
            continue
        mcfg, jcfg = specs[name]
        torch.manual_seed(seed)
        model = JepaLlamaLM(mcfg, jcfg).to(device)
        step_flops = model.estimate_step_flops(batch_size, seq_len)
        v_steps = max(1, int(round(iso_budget / step_flops)))
        total_flops = step_flops * float(v_steps)

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.05,
            betas=(0.9, 0.95),
        )
        warmup = max(10, v_steps // 10)

        def _lr_mult(step_idx: int) -> float:
            if step_idx < warmup:
                return float(step_idx + 1) / float(warmup)
            prog = float(step_idx - warmup) / float(max(v_steps - warmup, 1))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
        use_amp = device.type in ("cuda", "mps")
        rng = np.random.default_rng(seed)
        start_step = 0
        elapsed_prev = 0.0
        val_curve: list[dict[str, float]] = []

        resume_ckpt = (out_path / "checkpoints" / f"{name}_resume.pt") if out_path else None
        if resume and resume_ckpt is not None and resume_ckpt.exists():
            rc = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(rc["state_dict"], strict=True)
            opt.load_state_dict(rc["optimizer"])
            sched.load_state_dict(rc["scheduler"])
            rng.bit_generator.state = rc["rng_state"]
            start_step = int(rc["next_step"])
            elapsed_prev = float(rc.get("elapsed_sec", 0.0))
            val_curve = list(rc.get("val_curve", []))
            print(f"[{name}] resumed from step {start_step}/{v_steps} (prev {elapsed_prev:.1f}s)", flush=True)

        t0 = time.perf_counter()
        model.train()
        log_every = max(1, min(1000, v_steps // 4))
        for step_idx in range(start_step, v_steps):
            x = train_ds.sample_batch(batch_size, rng, device)
            opt.zero_grad(set_to_none=True)
            j_scale = 1.0
            if jcfg.jepa_warmup_frac > 0.0:
                j_warm = max(1, int(round(v_steps * jcfg.jepa_warmup_frac)))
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

            if val_every > 0 and (step_idx + 1) % val_every == 0 and (step_idx + 1) < v_steps:
                ev = evaluate_variant(model, val_ds, batch_size, eval_batches, device, run_w4a4=False)
                val_curve.append({
                    "step": float(step_idx + 1),
                    "tokens_seen": float((step_idx + 1) * batch_size * seq_len),
                    "val_ntp_loss": ev["val_ntp_loss"],
                    "val_ppl": ev["val_ppl"],
                })
                print(
                    f"  -> [{name}] val@{step_idx + 1} ({(step_idx + 1) * batch_size * seq_len / 1e6:.2f}M tok): "
                    f"val_ntp={ev['val_ntp_loss']:.4f} (PPL={ev['val_ppl']:.2f})",
                    flush=True,
                )

            if save_every > 0 and resume_ckpt is not None and (step_idx + 1) % save_every == 0 and (step_idx + 1) < v_steps:
                resume_ckpt.parent.mkdir(parents=True, exist_ok=True)
                tmp_rc = resume_ckpt.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "variant": name,
                        "model_cfg": asdict(mcfg),
                        "jepa_cfg": asdict(jcfg),
                        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "rng_state": rng.bit_generator.state,
                        "next_step": step_idx + 1,
                        "elapsed_sec": elapsed_prev + (time.perf_counter() - t0),
                        "val_curve": val_curve,
                    },
                    tmp_rc,
                )
                tmp_rc.replace(resume_ckpt)
                print(f"  -> [{name}] saved resumable checkpoint @ step {step_idx + 1}", flush=True)

            if (step_idx + 1) % log_every == 0 or step_idx + 1 == v_steps:
                dt = time.perf_counter() - t0
                steps_done_now = (step_idx + 1) - start_step
                tps = (steps_done_now * batch_size * seq_len) / max(dt, 1e-6)
                print(
                    f"[{name}] step {step_idx + 1}/{v_steps} ntp={out.ntp_loss.item():.3f} "
                    f"jepa={out.jepa_loss.item():.3f} reg={out.reg_loss.item():.3f} ({tps:,.0f} tok/s)",
                    flush=True,
                )

        elapsed = elapsed_prev + (time.perf_counter() - t0)
        ev_final = evaluate_variant(model, val_ds, batch_size, eval_batches, device, run_w4a4=True)
        dec_stats = benchmark_decode_speed(
            model,
            val_ds,
            device,
            num_prompts=decode_prompts,
            prompt_len=min(64, seq_len // 2),
            gen_tokens=decode_tokens,
        )

        if save_ckpts and out_path:
            ckpt_dir = out_path / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "variant": name,
                    "model_cfg": asdict(mcfg),
                    "jepa_cfg": asdict(jcfg),
                    "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                },
                ckpt_dir / f"{name}.pt",
            )
            if resume_ckpt is not None and resume_ckpt.exists():
                resume_ckpt.unlink(missing_ok=True)

        pack_stats: dict[str, float] = {}
        if mcfg.quant_mode != "none":
            _, pack_stats = export_bitnet_158_inference_bundle(model)

        row: dict[str, Any] = {
            "variant": name,
            "preset": preset,
            "quant_mode": mcfg.quant_mode,
            "kv_latent_dim": mcfg.kv_latent_dim,
            "sliding_window": mcfg.sliding_window,
            "mtp_steps": mcfg.mtp_steps,
            "trainable_params": model.num_parameters(True),
            "steps_isoflop": v_steps,
            "step_flop_overhead_vs_ar": round(step_flops / ar_step_flops, 4),
            "total_active_flops": total_flops,
            "tokens_seen": v_steps * batch_size * seq_len,
            "wall_clock_sec": round(elapsed, 2),
            "kv_cache_mb_1k": round(model.kv_cache_bytes_for_ctx(1000, 2) / (1024**2), 3),
            "kv_cache_mb_4k": round(model.kv_cache_bytes_for_ctx(4096, 2) / (1024**2), 3),
            "kv_cache_mb_32k": round(model.kv_cache_bytes_for_ctx(32768, 2) / (1024**2), 3),
            "val_curve": val_curve,
            "eval": ev_final,
            "decode_bench": dec_stats,
            "packed_158_stats": pack_stats,
        }
        rows.append(row)
        t0m = ev_final["tier0_metrics"]
        print(
            f"  => {name}: ValNTP={ev_final['val_ntp_loss']:.4f} (PPL={ev_final['val_ppl']:.1f}) "
            f"W4A4={ev_final['val_ntp_w4a4']:.4f} KV@4K={row['kv_cache_mb_4k']:.2f}MB "
            f"Tok/Call={dec_stats['tokens_per_backbone_call']:.2f}x "
            f"Decode={dec_stats['spec_decode_tok_per_sec']:.1f}tok/s ({dec_stats['decode_wall_speedup']:.2f}x) "
            f"ExactMatch={100*dec_stats['spec_exact_match_rate']:.0f}% "
            f"RankMe={100*t0m['backbone_rankme_ratio']:.1f}% Top1={100*t0m['backbone_top1_energy_frac']:.1f}% "
            f"Alerts={len(ev_final['tier0_alerts'])}",
            flush=True,
        )

        if out_path:
            (out_path / "triple_crown_summary.json").write_text(json.dumps({"results": rows}, indent=2))

        del model, opt, sched
        if device.type == "mps":
            torch.mps.empty_cache()

    if out_path:
        (out_path / "triple_crown_summary.json").write_text(json.dumps({"results": rows}, indent=2))
        print(f"Saved Triple-Crown summary -> {out_path / 'triple_crown_summary.json'}", flush=True)
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-016 Triple-Crown JEPA (1.58-bit + MLA/SW KV + JEPA-MTP) Race.")
    p.add_argument("--preset", type=str, default="smollm2_30m", choices=["tiny", "smollm2_30m", "smollm2_135m"])
    p.add_argument("--variants", nargs="+", default=None)
    p.add_argument("--train-bin", type=str, default=None)
    p.add_argument("--val-bin", type=str, default=None)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--kv-latent-dim", type=int, default=0)
    p.add_argument("--sliding-window", type=int, default=64)
    p.add_argument("--global-layer-every", type=int, default=4)
    p.add_argument("--mtp-steps", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--decode-prompts", type=int, default=8)
    p.add_argument("--decode-tokens", type=int, default=64)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-ckpts", action="store_true")
    p.add_argument("--out-dir", type=str, default=None)
    args = p.parse_args()

    run_triple_crown(
        preset=args.preset,
        variants=args.variants,
        train_bin=args.train_bin,
        val_bin=args.val_bin,
        baseline_steps=args.steps,
        val_every=args.val_every,
        save_every=args.save_every,
        resume=args.resume,
        kv_latent_dim=args.kv_latent_dim,
        sliding_window=args.sliding_window,
        global_layer_every=args.global_layer_every,
        mtp_steps=args.mtp_steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr,
        eval_batches=args.eval_batches,
        decode_prompts=args.decode_prompts,
        decode_tokens=args.decode_tokens,
        device_str=args.device,
        seed=args.seed,
        save_ckpts=args.save_ckpts,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
