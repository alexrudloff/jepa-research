"""Lightweight group-wise INT4 weight fake-quantization for consumer-hardware evals.

Measures exact post-training quantization (PTQ) resilience of trained PyTorch models under
symmetric group-32 4-bit weights (matching MLX / GGUF Q4_0 deployment on Apple Silicon & GPUs),
using a context manager that backs up weights on CPU so peak GPU/MPS VRAM stays flat.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn


def quantize_weight_int4_group(w: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    """Symmetric per-group INT4 ([-7, 7]) fake-quantization along the last dimension."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.detach().float().reshape(-1, orig_shape[-1])
    cols = wf.shape[-1]
    pad = (group_size - (cols % group_size)) % group_size
    if pad > 0:
        wf = torch.nn.functional.pad(wf, (0, pad))
    groups = wf.view(-1, group_size)
    scale = groups.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(groups / scale), -7.0, 7.0) * scale
    out = q.view(-1, cols + pad)[:, :cols].reshape(orig_shape)
    return out.to(dtype=orig_dtype)


@contextmanager
def int4_quantized_weights(
    model: nn.Module,
    group_size: int = 32,
    skip_name_substrings: tuple[str, ...] = ("embed", "lm_head"),
) -> Iterator[int]:
    """Temporarily replace nn.Linear weights with group-32 INT4 fake-quantized copies.

    Yields the number of quantized weight tensors and restores exact original weights on exit.
    Backups live on CPU to avoid doubling MPS/CUDA VRAM.
    """
    backups: list[tuple[nn.Parameter, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for name, mod in model.named_modules():
                if not isinstance(mod, nn.Linear):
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
