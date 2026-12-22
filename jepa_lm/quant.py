"""Lightweight group-wise INT4 / W4A4 / 1.58-bit Ternary quantization for consumer-hardware evals.

Measures exact post-training quantization (PTQ) resilience of trained PyTorch models under:
  - W4A16: Symmetric group-32 INT4 weights (matching MLX / GGUF Q4_0 deployment).
  - W4A4:  Symmetric group-32 INT4 weights AND per-token group-32 INT4 activations on every
           Linear input — the extreme consumer-hardware torture test where AR outlier axes explode!
  - W1.58 (BitNet b1.58): Straight-Through Estimator (STE) ternary weights {-1, 0, +1} + INT8/INT4
           activations for native 1.58-bit training!

Context managers back up weights on CPU so peak MPS/CUDA VRAM stays flat.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F


def quantize_weight_int4_group(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Symmetric per-group INT4 ([-7, 7]) fake-quantization along the last dimension."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.detach().float().reshape(-1, orig_shape[-1])
    cols = wf.shape[-1]
    pad = (group_size - (cols % group_size)) % group_size
    if pad > 0:
        wf = F.pad(wf, (0, pad))
    groups = wf.view(-1, group_size)
    scale = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(groups / scale), -7.0, 7.0) * scale
    out = q.view(-1, cols + pad)[:, :cols].reshape(orig_shape)
    return out.to(dtype=orig_dtype)


def quantize_activation_int4_pertoken(x: torch.Tensor, group_size: int = 0) -> torch.Tensor:
    """Symmetric INT4 ([-7, 7]) activation quantization (per-token tensorwise if group_size<=0, else per-group).

    Per-token tensorwise INT4 (`group_size=0`) is the true outlier stress test: a single 98%
    outlier channel stretches `absmax` across all channels, crushing the other D-1 dimensions to 0!
    """
    orig_shape = x.shape
    orig_dtype = x.dtype
    xf = x.float()
    if group_size > 0:
        cols = orig_shape[-1]
        pad = (group_size - (cols % group_size)) % group_size
        if pad > 0:
            xf = F.pad(xf, (0, pad))
        groups = xf.reshape(-1, group_size)
        scale = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        q = torch.clamp(torch.round(groups / scale), -7.0, 7.0) * scale
        out = q.view(*orig_shape[:-1], cols + pad)[..., :cols]
    else:
        scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
        out = torch.clamp(torch.round(xf / scale), -7.0, 7.0) * scale
    return out.to(dtype=orig_dtype)


def ste_ternary_weights(w: torch.Tensor) -> torch.Tensor:
    """BitNet b1.58 AbsMean ternary weight quantization {-1, 0, +1} with Straight-Through Estimator."""
    scale = w.detach().abs().mean().clamp_min(1e-6)
    w_q = torch.clamp(torch.round(w / scale), -1.0, 1.0) * scale
    return w + (w_q - w).detach()


def ste_act_int8_pertoken(x: torch.Tensor) -> torch.Tensor:
    """BitNet b1.58 AbsMax per-token INT8 ([-127, 127]) activation STE quantization."""
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0
    x_q = torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale
    return x + (x_q - x).detach()


def ste_act_int4_pertoken(x: torch.Tensor) -> torch.Tensor:
    """Extreme per-token INT4 ([-7, 7]) activation STE quantization (for W1.58A4 / W4A4 QAT!)."""
    scale = x.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 7.0
    x_q = torch.clamp(torch.round(x / scale), -7.0, 7.0) * scale
    return x + (x_q - x).detach()


class BitLinear(nn.Linear):
    """Drop-in BitNet b1.58 Linear layer: ternary {-1,0,+1} weights + per-token INT8 or INT4 activations."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        act_bits: int = 8,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.act_bits = act_bits

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w_q = ste_ternary_weights(self.weight)
        if self.act_bits == 4:
            x_q = ste_act_int4_pertoken(input)
        elif self.act_bits == 8:
            x_q = ste_act_int8_pertoken(input)
        else:
            x_q = input
        return F.linear(x_q.to(w_q.dtype), w_q, self.bias)


@contextmanager
def int4_quantized_weights(
    model: nn.Module,
    group_size: int = 32,
    skip_name_substrings: tuple[str, ...] = ("embed", "lm_head", "jepa_head", "pyramid_heads"),
) -> Iterator[int]:
    """Temporarily replace nn.Linear weights with group-32 INT4 fake-quantized copies (W4A16)."""
    backups: list[tuple[nn.Parameter, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for name, mod in model.named_modules():
                if not isinstance(mod, nn.Linear) or isinstance(mod, BitLinear):
                    continue
                if any(sub in name for sub in skip_name_substrings):
                    continue
                if mod.weight.numel() < group_size:
                    continue
                backups.append((mod.weight, mod.weight.detach().cpu().clone()))
                mod.weight.copy_(quantize_weight_int4_group(mod.weight, group_size=group_size))
        yield len(backups)
    finally:
        with torch.no_grad():
            for param, orig_cpu in backups:
                param.copy_(orig_cpu.to(device=param.device, dtype=param.dtype))


@contextmanager
def w4a4_quantized_model(
    model: nn.Module,
    weight_group_size: int = 32,
    act_group_size: int = 0,
    skip_name_substrings: tuple[str, ...] = ("embed", "lm_head", "jepa_head", "pyramid_heads"),
) -> Iterator[int]:
    """Temporarily apply W4A4 (group-32 INT4 weights + per-token INT4 activations) to all backbone Linears.

    Default `act_group_size=0` uses strict per-token tensorwise INT4 activations — directly exposing
    how badly AR narrow-cone activation outliers destroy low-bit inference vs isotropic JEPA!
    """
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _act_pre_hook(_mod: nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        return (quantize_activation_int4_pertoken(args[0], group_size=act_group_size),) + args[1:]

    with int4_quantized_weights(model, group_size=weight_group_size, skip_name_substrings=skip_name_substrings) as n_w:
        try:
            for name, mod in model.named_modules():
                if not isinstance(mod, nn.Linear):
                    continue
                if any(sub in name for sub in skip_name_substrings):
                    continue
                hooks.append(mod.register_forward_pre_hook(_act_pre_hook))
            yield n_w if n_w > 0 else len(hooks)
        finally:
            for h in hooks:
                h.remove()


def pack_ternary_trits(w: torch.Tensor) -> tuple[torch.Tensor, float, tuple[int, ...]]:
    """Pack a BitLinear weight tensor into 5 trits/byte (1.60 bits/weight, base-3 encoding).

    Matches llama.cpp TQ1_0 packing density (`3^5 = 243 <= 255`). Returns `(packed_uint8, scale, shape)`
    and unpacks bit-for-bit identically to `ste_ternary_weights(w)`.
    """
    wf = w.detach().cpu().clone().float()
    scale = float(wf.abs().mean().clamp_min(1e-6).item())
    trits = torch.clamp(torch.round(wf / scale), -1.0, 1.0).to(torch.int16).reshape(-1)
    u = trits + 1  # {-1, 0, +1} -> {0, 1, 2}
    n = u.numel()
    pad = (5 - (n % 5)) % 5
    if pad > 0:
        u = F.pad(u, (0, pad), value=1)  # pad with 0-trit (u=1)
    g = u.view(-1, 5)
    packed = (g[:, 0] + 3 * g[:, 1] + 9 * g[:, 2] + 27 * g[:, 3] + 81 * g[:, 4]).to(torch.uint8)
    return packed, scale, tuple(w.shape)


def unpack_ternary_trits(packed: torch.Tensor, scale: float, shape: tuple[int, ...]) -> torch.Tensor:
    """Losslessly unpack base-3 5-trits/byte uint8 tensor back to float32 ternary weights."""
    p = packed.to(torch.int16)
    u0 = p % 3
    u1 = (p // 3) % 3
    u2 = (p // 9) % 3
    u3 = (p // 27) % 3
    u4 = (p // 81) % 3
    trits = torch.stack([u0, u1, u2, u3, u4], dim=-1).reshape(-1) - 1
    n = 1
    for s in shape:
        n *= s
    return trits[:n].to(torch.float32).reshape(shape) * float(scale)


def export_bitnet_158_inference_bundle(
    model: nn.Module,
    drop_prefixes: tuple[str, ...] = ("jepa_head", "pyramid_heads", "foresight_gate", "aux_"),
) -> tuple[dict[str, object], dict[str, float]]:
    """Export an inference-only packed 1.58-bit BitNet bundle (dropping training-only JEPA heads).

    Returns `(bundle, size_stats)` with exact measured byte counts for:
      - BF16 backbone & full inference model
      - Packed 1.60-bit/wt ternary backbone (5 trits/byte uint8 + fp16 scale)
      - Total packed bundle with BF16 embeddings and estimated INT4 embeddings.
    """
    packed_layers: dict[str, dict[str, object]] = {}
    other_tensors: dict[str, torch.Tensor] = {}

    bf16_backbone_bytes = 0
    packed_backbone_bytes = 0
    bf16_embed_bytes = 0
    other_bf16_bytes = 0
    seen_data_ptrs: set[int] = set()

    bitlinear_weight_names: set[str] = set()
    for mod_name, mod in model.named_modules():
        if isinstance(mod, BitLinear):
            if any(mod_name.startswith(p) or f".{p}" in mod_name for p in drop_prefixes):
                continue
            w_name = f"{mod_name}.weight" if mod_name else "weight"
            bitlinear_weight_names.add(w_name)
            packed, scale, shape = pack_ternary_trits(mod.weight)
            packed_layers[w_name] = {
                "packed_uint8": packed,
                "scale_fp16": torch.tensor(scale, dtype=torch.float16),
                "shape": shape,
            }
            bf16_backbone_bytes += mod.weight.numel() * 2
            packed_backbone_bytes += packed.numel() + 2  # uint8 payload + fp16 scale
            seen_data_ptrs.add(mod.weight.data_ptr())

    for name, param in model.named_parameters():
        if any(name.startswith(p) or f".{p}" in name for p in drop_prefixes):
            continue
        if name in bitlinear_weight_names:
            continue
        if param.data_ptr() in seen_data_ptrs:
            continue  # tied lm_head / embed_tokens
        seen_data_ptrs.add(param.data_ptr())
        # Never fuse device="cpu" and dtype=bfloat16 in one .to() call on MPS:
        # PyTorch 2.6.0 MPS mutates 1-D source parameters in-place under fused casts.
        t_bf16 = param.detach().cpu().clone().to(dtype=torch.bfloat16)
        other_tensors[name] = t_bf16
        nbytes = t_bf16.numel() * 2
        if "embed" in name or "lm_head" in name:
            bf16_embed_bytes += nbytes
        else:
            other_bf16_bytes += nbytes

    bf16_total_bytes = bf16_backbone_bytes + bf16_embed_bytes + other_bf16_bytes
    packed_total_bf16_embed_bytes = packed_backbone_bytes + bf16_embed_bytes + other_bf16_bytes
    # Group-32 INT4 embedding size: 0.5 bytes/param + 2 bytes fp16 scale per 32 params (0.5625 B/param)
    int4_embed_bytes = int(round((bf16_embed_bytes / 2) * 0.5625))
    packed_total_int4_embed_bytes = packed_backbone_bytes + int4_embed_bytes + other_bf16_bytes

    bundle = {
        "format": "jepa_bitnet_158_base3_v1",
        "packed_bitlinear": packed_layers,
        "other_bf16": other_tensors,
    }
    stats = {
        "bf16_backbone_mb": round(bf16_backbone_bytes / (1024 * 1024), 3),
        "packed_158_backbone_mb": round(packed_backbone_bytes / (1024 * 1024), 3),
        "backbone_compression_ratio": round(bf16_backbone_bytes / max(packed_backbone_bytes, 1), 2),
        "bf16_total_inference_mb": round(bf16_total_bytes / (1024 * 1024), 3),
        "packed_158_bf16_embed_mb": round(packed_total_bf16_embed_bytes / (1024 * 1024), 3),
        "packed_158_int4_embed_mb": round(packed_total_int4_embed_bytes / (1024 * 1024), 3),
        "total_compression_vs_bf16_int4_embed": round(bf16_total_bytes / max(packed_total_int4_embed_bytes, 1), 2),
        "num_packed_bitlinear_layers": len(packed_layers),
    }
    return bundle, stats


def load_bitnet_158_into_standard_model(
    model: nn.Module,
    bundle: dict[str, object],
    act_bits: int = 8,
) -> int:
    """Load an exported packed 1.58-bit bundle into a standard `quant_mode='none'` model.

    Avoids double AbsMean rescaling (unpacking ternary weights into a `BitLinear` would re-run
    `ste_ternary_weights` on sparse `{-s, 0, +s}` weights and shrink every layer by `p_nonzero`).
    Instead copies unpacked `{-s, 0, +s}` weights into plain `nn.Linear` modules and attaches
    the matching per-token INT8/INT4 activation pre-hook.
    """
    packed_layers: dict[str, dict[str, object]] = bundle["packed_bitlinear"]  # type: ignore[assignment]
    other_bf16: dict[str, torch.Tensor] = bundle["other_bf16"]  # type: ignore[assignment]

    def _act_hook(_mod: nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        if act_bits == 4:
            return (ste_act_int4_pertoken(args[0]),) + args[1:]
        if act_bits == 8:
            return (ste_act_int8_pertoken(args[0]),) + args[1:]
        return args

    loaded = 0
    with torch.no_grad():
        for w_name, entry in packed_layers.items():
            w_rec = unpack_ternary_trits(
                entry["packed_uint8"],  # type: ignore[arg-type]
                float(entry["scale_fp16"].float().item()),  # type: ignore[union-attr]
                tuple(entry["shape"]),  # type: ignore[arg-type]
            )
            parts = w_name.split(".")
            obj: object = model
            for part in parts[:-1]:
                obj = getattr(obj, part)
            param = getattr(obj, parts[-1])
            param.copy_(w_rec.to(device=param.device, dtype=param.dtype))
            if act_bits in (4, 8) and isinstance(obj, nn.Module):
                obj.register_forward_pre_hook(_act_hook)
            loaded += 1
        for k, t in other_bf16.items():
            parts = k.split(".")
            obj = model
            for part in parts[:-1]:
                obj = getattr(obj, part)
            param = getattr(obj, parts[-1])
            param.copy_(t.to(device=param.device, dtype=param.dtype))
    return loaded
