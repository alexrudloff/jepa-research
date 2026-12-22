"""Full 135M SmolLM2 Parity & Continued-Pretraining Race (AR vs JEPA on Exact FineWeb-Edu Data).

Supports TWO scientifically complementary 135M experiments on consumer hardware (Apple Silicon MPS /
single 16-24 GB GPUs) with gradient accumulation so peak VRAM stays < 2.5 GB:

  1. --mode from_scratch (EXP-009a):
     Trains exact 134.5M SmolLM2-135M architecture (ar_baseline) vs our winning JEPA architectures
     (ar_sacreg_only, jepa_flow_sacreg_foresight, jepa_mop_sacreg_foresight) from random init on
     the EXACT same FineWeb-Edu training shard at strictly matched active FLOPs.

  2. --mode continued (EXP-009b):
     Starts from official HuggingFaceTB/SmolLM2-135M weights (BASE-001: val_ppl=15.65, L20
     top1_energy=98.9%, 3 Tier-0 alerts), evaluates the unmodified baseline (BF16 + group-32 INT4 +
     Synthetic Truth Bench + L20 geometry), then races matched-FLOP continued pretraining on the
     exact same FineWeb-Edu tokens: vanilla AR vs Flow-JEPA + SACReg + Foresight!

Usage:
  # From-scratch 135M exact-data IsoFLOP race:
  python -m jepa_lm.train_smollm2_135m_race --mode from_scratch \
      --variants ar_baseline jepa_flow_sacreg_foresight \
      --train-bin data/fineweb_edu_20m/train.bin --val-bin data/fineweb_edu_20m/val.bin \
      --steps 600 --micro-batch 4 --grad-accum 2 --seq-len 256 --lr 4e-4 --device mps

  # Continued pretraining against official 2T-token SmolLM2-135M checkpoint:
  python -m jepa_lm.train_smollm2_135m_race --mode continued \
      --variants ar_baseline jepa_flow_sacreg_foresight \
      --train-bin data/fineweb_edu_20m/train.bin --val-bin data/fineweb_edu_20m/val.bin \
      --steps 400 --micro-batch 4 --grad-accum 2 --seq-len 256 --lr 5e-5 --device mps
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

from evals.benchmark_smollm2 import (
    evaluate_choice_task,
    evaluate_negation_contrast,
)
from evals.diagnostics import run_tier0_health_check
from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.data import MemmapTokenDataset
from jepa_lm.model import JepaLlamaLM
from jepa_lm.quant import int4_quantized_weights, w4a4_quantized_model
from jepa_lm.smollm2_weights import load_smollm2_135m
from jepa_lm.train_bakeoff import BAKEOFF_VARIANTS, select_device


def _load_smollm2_backbone_into(target: JepaLlamaLM, device: torch.device) -> Any:
    """Load official SmolLM2-135M weights into any JepaLlamaLM (strict on backbone, fresh JEPA head)."""
    ref, tokenizer = load_smollm2_135m(device="cpu", dtype=torch.float32)
    ref_sd = ref.state_dict()
    missing, unexpected = target.load_state_dict(ref_sd, strict=False)
    # Only jepa_head parameters may be missing; zero unexpected keys allowed!
    bad_missing = [k for k in missing if not k.startswith("jepa_head.")]
    assert not bad_missing and not unexpected, f"Unexpected weight mismatch: missing={bad_missing}, unexp={unexpected}"
    del ref, ref_sd
    target.to(device)
    return tokenizer


@torch.no_grad()
def evaluate_135m(
    model: JepaLlamaLM,
    val_ds: MemmapTokenDataset,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    tokenizer: Any | None = None,
    run_synthetic: bool = False,
    run_w4a4: bool = True,
    synth_limit: int = 40,
    seed: int = 999,
) -> dict[str, Any]:
    """Evaluate BF16 Val PPL, Group-32 INT4 Val PPL, Layer-20 Tier-0 geometry, and optional Synthetic Bench."""
    model.eval()
    use_amp = device.type in ("cuda", "mps")
    rng = np.random.default_rng(seed)
    ntp_losses: list[float] = []
    jepa_losses: list[float] = []
    h_list: list[np.ndarray] = []
    zp_list: list[np.ndarray] = []
    zt_list: list[np.ndarray] = []

    for b_idx in range(eval_batches):
        x = val_ds.sample_batch(batch_size, rng, device)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                out = model(x, labels=x, return_diagnostics=(b_idx < 4))
        else:
            out = model(x, labels=x, return_diagnostics=(b_idx < 4))
        ntp_losses.append(float(out.ntp_loss.item()))
        jepa_losses.append(float(out.jepa_loss.item()))
        if b_idx < 4:
            if "h_ctx" in out.diagnostics:
                h_list.append(out.diagnostics["h_ctx"].cpu().float().numpy())
                zp_list.append(out.diagnostics["z_pred"].cpu().float().numpy())
                zt_list.append(out.diagnostics["z_tgt"].cpu().float().numpy())
            else:
                if use_amp:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        h_m = model.encode_hidden(x, layer=model.jepa_layer)
                else:
                    h_m = model.encode_hidden(x, layer=model.jepa_layer)
                h_list.append(h_m.reshape(-1, model.model_cfg.hidden_size).cpu().float().numpy())

    val_ntp = float(np.mean(ntp_losses))
    # Group-32 INT4 weight PTQ evaluation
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

    # Strict W4A4 (or W1.58A4 when BitLinear) evaluation
    val_w4a4 = val_ntp
    if run_w4a4:
        rng_w4a4 = np.random.default_rng(seed)
        w4a4_losses: list[float] = []
        with w4a4_quantized_model(model, weight_group_size=32, act_group_size=0):
            for _ in range(eval_batches):
                xw = val_ds.sample_batch(batch_size, rng_w4a4, device)
                if use_amp:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        ow = model(xw, labels=xw)
                else:
                    ow = model(xw, labels=xw)
                w4a4_losses.append(float(ow.ntp_loss.item()))
        val_w4a4 = float(np.mean(w4a4_losses))

    h_mat = np.concatenate(h_list, axis=0)
    if h_mat.shape[0] > 2048:
        idx = np.linspace(0, h_mat.shape[0] - 1, 2048, dtype=int)
        h_mat = h_mat[idx]
    if zp_list:
        zp = np.concatenate(zp_list, axis=0)
        zt = np.concatenate(zt_list, axis=0)
        if zp.shape[0] > 2048:
            idx = np.linspace(0, zp.shape[0] - 1, 2048, dtype=int)
            zp, zt = zp[idx], zt[idx]
        health = run_tier0_health_check(h_mat, z_pred=zp, z_target=zt, seed=0)
    else:
        health = run_tier0_health_check(h_mat, seed=0)

    res: dict[str, Any] = {
        "val_ntp_loss": val_ntp,
        "val_ppl": float(math.exp(min(val_ntp, 20.0))),
        "val_ntp_int4": val_int4,
        "val_ppl_int4": float(math.exp(min(val_int4, 20.0))),
        "int4_ntp_delta": val_int4 - val_ntp,
        "val_ntp_w4a4": val_w4a4,
        "val_ppl_w4a4": float(math.exp(min(val_w4a4, 20.0))),
        "w4a4_ntp_delta": val_w4a4 - val_ntp,
        "val_jepa_loss": float(np.mean(jepa_losses)),
        "layer_measured": model.jepa_layer,
        "tier0_metrics": health.metrics,
        "tier0_alerts": health.alerts,
    }

    if run_synthetic and tokenizer is not None:
        bench = build_full_synthetic_bench(seed=42)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                res["synthetic_bench"] = {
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
        else:
            res["synthetic_bench"] = {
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

    model.train()
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="135M SmolLM2-135M AR vs JEPA Exact-Data Race.")
    p.add_argument("--mode", type=str, required=True, choices=["from_scratch", "continued"])
    p.add_argument("--quant-mode", type=str, default="none", choices=["none", "ternary_a8", "ternary_a4"])
    p.add_argument("--variants", nargs="+", default=["ar_baseline", "jepa_flow_sacreg_foresight"])
    p.add_argument("--train-bin", type=str, required=True)
    p.add_argument("--val-bin", type=str, required=True)
    p.add_argument("--steps", type=int, default=500, help="Baseline AR optimizer steps (IsoFLOP budget)")
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--eval-batches", type=int, default=16)
    p.add_argument("--val-every", type=int, default=0)
    p.add_argument("--run-synthetic", action="store_true")
    p.add_argument("--save-ckpts", action="store_true")
    p.add_argument("--synth-limit", type=int, default=40)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, required=True)
    args = p.parse_args()

    device = select_device(args.device)
    model_cfg = ModelConfig.smollm2_135m()
    model_cfg.quant_mode = args.quant_mode
    eff_batch = args.micro_batch * args.grad_accum
    train_ds = MemmapTokenDataset(args.train_bin, seq_len=args.seq_len)
    val_ds = MemmapTokenDataset(args.val_bin, seq_len=args.seq_len)

    # Exact IsoFLOP reference budget from vanilla SmolLM2-135M AR
    ref_model = JepaLlamaLM(model_cfg, BAKEOFF_VARIANTS["ar_baseline"])
    ar_step_flops = ref_model.estimate_step_flops(eff_batch, args.seq_len)
    iso_budget = ar_step_flops * float(args.steps)
    del ref_model

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    # In continued mode, evaluate official unmodified SmolLM2-135M baseline first!
    if args.mode == "continued":
        print("Evaluating unmodified official HuggingFaceTB/SmolLM2-135M baseline...", flush=True)
        base_model = JepaLlamaLM(model_cfg, BAKEOFF_VARIANTS["ar_baseline"])
        tokenizer = _load_smollm2_backbone_into(base_model, device)
        base_eval = evaluate_135m(
            base_model,
            val_ds,
            batch_size=args.micro_batch,
            eval_batches=args.eval_batches,
            device=device,
            tokenizer=tokenizer,
            run_synthetic=args.run_synthetic,
            synth_limit=args.synth_limit,
        )
        results.append({
            "variant": "official_smollm2_135m_unmodified",
            "mode": args.mode,
            "trainable_params": base_model.num_parameters(True),
            "steps_isoflop": 0,
            "tokens_seen": 0,
            "total_active_flops": 0.0,
            "kv_cache_mb_per_1k_bf16": round(base_model.kv_cache_bytes_per_1k_tokens(2) / (1024**2), 3),
            "eval": base_eval,
        })
        print(
            f"[official_smollm2_135m] val_ntp={base_eval['val_ntp_loss']:.4f} (PPL={base_eval['val_ppl']:.2f}) "
            f"INT4={base_eval['val_ntp_int4']:.4f} (dINT4={base_eval['int4_ntp_delta']:+.4f}) "
            f"RankMe={100*base_eval['tier0_metrics']['backbone_rankme_ratio']:.1f}% "
            f"Iso={base_eval['tier0_metrics']['backbone_isoscore']:.4f} "
            f"Top1={100*base_eval['tier0_metrics']['backbone_top1_energy_frac']:.1f}% "
            f"Alerts={len(base_eval['tier0_alerts'])}",
            flush=True,
        )
        del base_model
        if device.type == "mps":
            torch.mps.empty_cache()

    for name in args.variants:
        jepa_cfg = BAKEOFF_VARIANTS[name]
        torch.manual_seed(args.seed)
        model = JepaLlamaLM(model_cfg, jepa_cfg)
        tokenizer = None
        if args.mode == "continued":
            tokenizer = _load_smollm2_backbone_into(model, device)
        else:
            model = model.to(device)

        step_flops = model.estimate_step_flops(eff_batch, args.seq_len)
        v_steps = max(1, int(round(iso_budget / step_flops)))
        total_flops = step_flops * float(v_steps)

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=0.05 if args.mode == "from_scratch" else 0.01,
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
        rng = np.random.default_rng(args.seed)

        t0 = time.perf_counter()
        model.train()
        log_every = max(1, v_steps // 4)
        val_curve: list[dict[str, float]] = []
        for step_idx in range(v_steps):
            opt.zero_grad(set_to_none=True)
            j_scale = 1.0
            if jepa_cfg.jepa_warmup_frac > 0.0:
                j_warm = max(1, int(round(v_steps * jepa_cfg.jepa_warmup_frac)))
                j_scale = min(1.0, float(step_idx + 1) / float(j_warm))
            ntp_acc = jepa_acc = reg_acc = 0.0
            for _ in range(args.grad_accum):
                x = train_ds.sample_batch(args.micro_batch, rng, device)
                if use_amp:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        out = model(x, labels=x, jepa_weight_scale=j_scale)
                        loss = out.loss / float(args.grad_accum)
                else:
                    out = model(x, labels=x, jepa_weight_scale=j_scale)
                    loss = out.loss / float(args.grad_accum)
                loss.backward()
                ntp_acc += float(out.ntp_loss.item()) / float(args.grad_accum)
                jepa_acc += float(out.jepa_loss.item()) / float(args.grad_accum)
                reg_acc += float(out.reg_loss.item()) / float(args.grad_accum)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if (step_idx + 1) % 25 == 0 and device.type == "mps":
                torch.mps.empty_cache()

            if args.val_every > 0 and (step_idx + 1) % args.val_every == 0 and (step_idx + 1) < v_steps:
                mid_ev = evaluate_135m(
                    model,
                    val_ds,
                    batch_size=args.micro_batch,
                    eval_batches=args.eval_batches,
                    device=device,
                    run_synthetic=False,
                    run_w4a4=False,
                )
                val_curve.append({
                    "step": float(step_idx + 1),
                    "tokens_seen": float((step_idx + 1) * eff_batch * args.seq_len),
                    "val_ntp_loss": mid_ev["val_ntp_loss"],
                    "val_ppl": mid_ev["val_ppl"],
                    "val_ntp_int4": mid_ev["val_ntp_int4"],
                })
                print(
                    f"  -> [135m:{name}] val@{step_idx + 1}: val_ntp={mid_ev['val_ntp_loss']:.4f} "
                    f"(PPL={mid_ev['val_ppl']:.2f}) INT4={mid_ev['val_ntp_int4']:.4f}",
                    flush=True,
                )

            if (step_idx + 1) % log_every == 0 or step_idx + 1 == v_steps:
                dt = time.perf_counter() - t0
                tps = ((step_idx + 1) * eff_batch * args.seq_len) / max(dt, 1e-6)
                print(
                    f"[135m:{args.mode}:{name}] step {step_idx + 1}/{v_steps} "
                    f"ntp={ntp_acc:.4f} jepa={jepa_acc:.3f} reg={reg_acc:.3f} ({tps:,.0f} tok/s)",
                    flush=True,
                )

        elapsed = time.perf_counter() - t0
        eval_res = evaluate_135m(
            model,
            val_ds,
            batch_size=args.micro_batch,
            eval_batches=args.eval_batches,
            device=device,
            tokenizer=tokenizer,
            run_synthetic=args.run_synthetic,
            synth_limit=args.synth_limit,
        )
        row = {
            "variant": name,
            "mode": args.mode,
            "trainable_params": model.num_parameters(True),
            "steps_isoflop": v_steps,
            "step_flop_overhead_vs_ar": round(step_flops / ar_step_flops, 4),
            "total_active_flops": total_flops,
            "tokens_seen": v_steps * eff_batch * args.seq_len,
            "wall_clock_sec": round(elapsed, 2),
            "train_tokens_per_sec": round((v_steps * eff_batch * args.seq_len) / max(elapsed, 1e-6), 1),
            "kv_cache_mb_per_1k_bf16": round(model.kv_cache_bytes_per_1k_tokens(2) / (1024**2), 3),
            "val_curve": val_curve,
            "eval": eval_res,
        }
        results.append(row)
        print(
            f"  => {name}: val_ntp={eval_res['val_ntp_loss']:.4f} (PPL={eval_res['val_ppl']:.2f}) "
            f"INT4={eval_res['val_ntp_int4']:.4f} (dINT4={eval_res['int4_ntp_delta']:+.4f}) "
            f"W4A4={eval_res['val_ntp_w4a4']:.4f} (dW4A4={eval_res['w4a4_ntp_delta']:+.4f}) "
            f"RankMe={100*eval_res['tier0_metrics']['backbone_rankme_ratio']:.1f}% "
            f"Iso={eval_res['tier0_metrics']['backbone_isoscore']:.4f} "
            f"Top1={100*eval_res['tier0_metrics']['backbone_top1_energy_frac']:.1f}% "
            f"Alerts={len(eval_res['tier0_alerts'])}",
            flush=True,
        )
        if args.save_ckpts:
            ckpt_dir = out_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "variant": name,
                    "model_cfg": asdict(model_cfg),
                    "jepa_cfg": asdict(jepa_cfg),
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                },
                ckpt_dir / f"{name}.pt",
            )
        del model, opt, sched
        if device.type == "mps":
            torch.mps.empty_cache()

    (out_dir / "summary.json").write_text(json.dumps({"args": vars(args), "results": results}, indent=2))
    print(f"Saved 135M race summary -> {out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
