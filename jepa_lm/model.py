"""Single-pass SmolLM2-compatible PyTorch Transformer with modular mid-layer JEPA heads.

Key engineering properties:
  - Exact SmolLM2-135M architecture (RMSNorm, RoPE, 3:1 GQA, SwiGLU, tied embeddings).
  - Pure `F.scaled_dot_product_attention(..., is_causal=True)` — automatic FlashAttention on CUDA
    and fused Metal SDPA on Apple Silicon (ZERO 4D float masks that break fast kernels!).
  - Single-pass mid-layer chunk-horizon JEPA (~3-12% FLOPs overhead vs LLM-JEPA's 200-300%,
    ZERO EMA shadow weights).
  - Exact active FLOPs & KV-cache memory accounting for strict IsoFLOP comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.losses import (
    cosine_jepa_loss,
    energy_score_loss,
    flow_matching_loss,
    local_stp_loss,
    mop_wta_loss,
    mse_jepa_loss,
    sacreg_loss,
    sadl_loss,
    sigreg_loss,
    visreg_loss,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, D/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, D)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    d2 = x.shape[-1] // 2
    x_rot = torch.cat([-x[..., d2:], x[..., :d2]], dim=-1)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return x * cos + x_rot * sin


class GQAAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attn = GQAAttention(cfg)
        self.mlp_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class JepaPredictorHead(nn.Module):
    """Modular single-pass mid-layer JEPA projector + predictor supporting all Step-2 objectives."""

    def __init__(self, d_in: int, cfg: JepaConfig, target_dim: int | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_proj = cfg.proj_dim or d_in
        self.d_target = target_dim or self.d_proj

        # Lightweight projector from mid-layer encoder state -> JEPA space
        self.projector = nn.Sequential(
            nn.Linear(d_in, self.d_proj, bias=False),
            nn.LayerNorm(self.d_proj),
            nn.GELU(),
            nn.Linear(self.d_proj, self.d_proj, bias=False),
        )

        obj = cfg.objective
        if obj in ("mse", "cosine", "salt"):
            self.predictor = nn.Sequential(
                nn.Linear(self.d_proj, self.d_proj, bias=False),
                nn.GELU(),
                nn.Linear(self.d_proj, self.d_target, bias=False),
            )
        elif obj == "mop":
            self.predictor = nn.Sequential(
                nn.Linear(self.d_proj, self.d_proj, bias=False),
                nn.GELU(),
                nn.Linear(self.d_proj, self.d_target * cfg.mop_heads, bias=False),
            )
        elif obj == "energy":
            # Stochastic generator G(ctx, eps) -> M samples per context for CALM Energy Score
            self.noise_dim = min(64, self.d_proj // 2)
            self.predictor = nn.Sequential(
                nn.Linear(self.d_proj + self.noise_dim, self.d_proj * 2, bias=False),
                nn.SiLU(),
                nn.Linear(self.d_proj * 2, self.d_target, bias=False),
            )
        elif obj == "flow":
            # Conditional Flow Matching velocity network v(x_t, t, cond)
            h_dim = self.d_proj * cfg.flow_hidden_mult
            self.predictor = nn.Sequential(
                nn.Linear(self.d_target + self.d_proj + 1, h_dim, bias=False),
                nn.SiLU(),
                nn.Linear(h_dim, self.d_target, bias=False),
            )
        else:
            self.predictor = nn.Identity()

    def forward_and_loss(
        self,
        h_mid: torch.Tensor,
        salt_target_chunks: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute chunk-horizon JEPA prediction loss + anti-collapse regularizers in one pass.

        Chunk alignment (strictly causal, zero leakage):
          - Sequence of length T is partitioned into C = T // K chunks of K tokens.
          - Context state at end of chunk j: h_ctx[j] = h_mid[:, (j+1)*K - 1, :]  (sees <= chunk j)
          - Target state of NEXT chunk j+1:  h_tgt[j] = mean(h_mid[:, (j+1)*K : (j+2)*K, :])
          - Pairs (j = 0 .. C-2) predict next-chunk semantics from causal prefix in ONE forward pass!
        """
        b, t, d = h_mid.shape
        k = self.cfg.chunk_size
        n_chunks = t // k
        if n_chunks < 2:
            zero = h_mid.new_zeros(())
            return {"jepa_loss": zero, "reg_loss": zero, "sadl_loss": zero}

        trimmed = h_mid[:, : n_chunks * k, :]  # (B, C*K, D)
        chunks = trimmed.view(b, n_chunks, k, d)
        # Causal context at end of chunks 0..C-2
        h_ctx = chunks[:, :-1, -1, :].reshape(-1, d)  # (N, D)
        # Target mean embedding of chunks 1..C-1
        h_tgt_raw = chunks[:, 1:, :, :].mean(dim=2).reshape(-1, d)  # (N, D)

        z_ctx = self.projector(h_ctx)  # (N, d_proj)
        if salt_target_chunks is not None:
            z_tgt = salt_target_chunks.reshape(-1, salt_target_chunks.shape[-1]).detach()
        else:
            z_tgt = self.projector(h_tgt_raw)  # (N, d_proj)

        obj = self.cfg.objective
        z_pred_diag: torch.Tensor
        if obj == "mse":
            z_pred = self.predictor(z_ctx)
            j_loss = mse_jepa_loss(z_pred, z_tgt)
            z_pred_diag = z_pred
        elif obj in ("cosine", "salt"):
            z_pred = self.predictor(z_ctx)
            j_loss = cosine_jepa_loss(z_pred, z_tgt)
            z_pred_diag = z_pred
        elif obj == "mop":
            raw = self.predictor(z_ctx).view(-1, self.cfg.mop_heads, self.d_target)
            j_loss, z_pred_diag = mop_wta_loss(raw, z_tgt, balance_weight=self.cfg.mop_balance_weight)
        elif obj == "energy":
            m = self.cfg.energy_samples
            n = z_ctx.shape[0]
            ctx_exp = z_ctx.unsqueeze(1).expand(n, m, -1)
            eps = torch.randn((n, m, self.noise_dim), device=z_ctx.device, dtype=z_ctx.dtype)
            samples = self.predictor(torch.cat([ctx_exp, eps], dim=-1))  # (N, M, d_target)
            j_loss = energy_score_loss(samples, z_tgt, beta=self.cfg.energy_beta)
            z_pred_diag = samples[:, 0, :]
        elif obj == "flow":
            def _vel(xt: torch.Tensor, t_step: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
                inp = torch.cat([xt, cond, t_step], dim=-1).to(z_ctx.dtype)
                return self.predictor(inp).float()

            j_loss, z_pred_diag = flow_matching_loss(_vel, z_ctx, z_tgt)
        else:
            j_loss = h_mid.new_zeros(())
            z_pred_diag = z_ctx

        # Anti-collapse regularizer applied to BOTH projector target/context AND predictor output
        # (fixes predictor-only rank collapse caught by Tier-0 diagnostics!)
        reg = self.cfg.regularizer
        reg_l = h_mid.new_zeros(())
        sadl_l = h_mid.new_zeros(())
        if reg == "sigreg":
            reg_l = 0.5 * (
                sigreg_loss(z_ctx, num_slices=self.cfg.num_slices)
                + sigreg_loss(z_pred_diag, num_slices=self.cfg.num_slices)
            )
            if salt_target_chunks is None:
                reg_l = reg_l + 0.5 * sigreg_loss(z_tgt, num_slices=self.cfg.num_slices)
        elif reg == "visreg":
            reg_l = 0.5 * (
                visreg_loss(z_ctx, num_slices=self.cfg.num_slices)
                + visreg_loss(z_pred_diag, num_slices=self.cfg.num_slices)
            )
            if salt_target_chunks is None:
                reg_l = reg_l + 0.5 * visreg_loss(z_tgt, num_slices=self.cfg.num_slices)
        elif reg == "sadl":
            sadl_l = sadl_loss(h_ctx, z_ctx) + 0.5 * sadl_loss(z_ctx.detach(), z_pred_diag)
            if salt_target_chunks is None:
                sadl_l = sadl_l + 0.5 * sadl_loss(h_tgt_raw, z_tgt)
        elif reg == "sadl_visreg":
            reg_l = 0.5 * (
                visreg_loss(z_ctx, num_slices=self.cfg.num_slices)
                + visreg_loss(z_pred_diag, num_slices=self.cfg.num_slices)
            )
            if salt_target_chunks is None:
                reg_l = reg_l + 0.5 * visreg_loss(z_tgt, num_slices=self.cfg.num_slices)
            sadl_l = sadl_loss(h_ctx, z_ctx) + 0.5 * sadl_loss(z_ctx.detach(), z_pred_diag)
        elif reg == "sacreg":
            reg_l = sacreg_loss(h_ctx) + 0.5 * sacreg_loss(z_pred_diag)

        return {
            "jepa_loss": j_loss,
            "reg_loss": reg_l,
            "sadl_loss": sadl_l,
            "h_ctx": h_ctx.detach(),
            "z_ctx": z_ctx.detach(),
            "z_pred": z_pred_diag.detach(),
            "z_tgt": z_tgt.detach(),
        }


@dataclass
class ForwardOutput:
    loss: torch.Tensor
    ntp_loss: torch.Tensor
    jepa_loss: torch.Tensor
    reg_loss: torch.Tensor
    sadl_loss: torch.Tensor
    stp_loss: torch.Tensor
    logits: torch.Tensor
    diagnostics: dict[str, torch.Tensor]


class JepaLlamaLM(nn.Module):
    """SmolLM2-architecture causal LM with optional single-pass mid-layer JEPA & SALT teacher."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        jepa_cfg: JepaConfig | None = None,
        salt_teacher: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.model_cfg = model_cfg
        self.jepa_cfg = jepa_cfg or JepaConfig(objective="none", regularizer="none")
        self.jepa_layer = self.jepa_cfg.resolve_layer(model_cfg.num_hidden_layers)

        self.embed_tokens = nn.Embedding(model_cfg.vocab_size, model_cfg.hidden_size)
        self.layers = nn.ModuleList([TransformerBlock(model_cfg) for _ in range(model_cfg.num_hidden_layers)])
        self.norm = RMSNorm(model_cfg.hidden_size, eps=model_cfg.rms_norm_eps)
        self.lm_head = nn.Linear(model_cfg.hidden_size, model_cfg.vocab_size, bias=False)
        if model_cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Frozen Stage-1 SALT teacher (zero gradients, forward-only)
        self.salt_teacher = salt_teacher
        if self.salt_teacher is not None:
            for p in self.salt_teacher.parameters():
                p.requires_grad_(False)
            self.salt_teacher.eval()

        target_dim = None
        if self.salt_teacher is not None and hasattr(self.salt_teacher, "model_cfg"):
            target_dim = self.salt_teacher.model_cfg.hidden_size

        self.jepa_head: JepaPredictorHead | None = None
        if self.jepa_cfg.objective != "none":
            self.jepa_head = JepaPredictorHead(model_cfg.hidden_size, self.jepa_cfg, target_dim=target_dim)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def kv_cache_bytes_per_1k_tokens(self, dtype_bytes: int = 2) -> float:
        """Total KV cache footprint in bytes for 1,000 tokens (2 * L * n_kv * head_dim * 1000)."""
        c = self.model_cfg
        return float(2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * 1000 * dtype_bytes)

    def estimate_step_flops(self, batch_size: int, seq_len: int) -> float:
        """Estimate active training FLOPs per forward+backward step (for strict IsoFLOP curves).

        Standard 6 * N_non_emb * tokens + attention FLOPs, plus exact JEPA head & forward-only SALT cost.
        """
        tokens = float(batch_size * seq_len)
        c = self.model_cfg
        # Backbone non-embedding params
        backbone_non_emb = sum(
            p.numel() for n, p in self.named_parameters()
            if p.requires_grad and "embed_tokens" not in n and "lm_head" not in n and "jepa_head" not in n
        )
        # Include lm_head matmul cost (2*V*D fwd, 4*V*D bwd = 6*V*D)
        lm_head_params = c.vocab_size * c.hidden_size
        attn_flops = 12.0 * c.num_hidden_layers * batch_size * (seq_len**2) * c.hidden_size
        base_flops = 6.0 * float(backbone_non_emb + lm_head_params) * tokens + attn_flops

        jepa_flops = 0.0
        if self.jepa_head is not None:
            j_params = sum(p.numel() for p in self.jepa_head.parameters())
            # Runs at chunk rate (tokens / chunk_size)
            n_chunks = tokens / float(max(self.jepa_cfg.chunk_size, 1))
            mult = self.jepa_cfg.energy_samples if self.jepa_cfg.objective == "energy" else 1
            jepa_flops += 6.0 * float(j_params) * n_chunks * float(mult)

        salt_flops = 0.0
        if self.salt_teacher is not None and hasattr(self.salt_teacher, "model_cfg"):
            tc = self.salt_teacher.model_cfg
            t_non_emb = sum(p.numel() for p in self.salt_teacher.parameters()) - tc.vocab_size * tc.hidden_size
            # Forward-only = 2 * N * tokens
            salt_flops = 2.0 * float(max(t_non_emb, 0)) * tokens + 4.0 * tc.num_hidden_layers * batch_size * (seq_len**2) * tc.hidden_size

        return base_flops + jepa_flops + salt_flops

    @torch.no_grad()
    def encode_hidden(self, input_ids: torch.Tensor, layer: int | None = None) -> torch.Tensor:
        """Extract hidden states at a specific layer (1-indexed; default final norm)."""
        b, t = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = _build_rope_cache(t, self.model_cfg.head_dim, self.model_cfg.rope_theta, x.device, x.dtype)
        for idx, blk in enumerate(self.layers, start=1):
            x = blk(x, cos, sin)
            if layer is not None and idx == layer:
                return x
        return self.norm(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> ForwardOutput:
        b, t = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = _build_rope_cache(t, self.model_cfg.head_dim, self.model_cfg.rope_theta, x.device, x.dtype)

        h_mid: torch.Tensor | None = None
        for idx, blk in enumerate(self.layers, start=1):
            x = blk(x, cos, sin)
            if idx == self.jepa_layer:
                h_mid = x

        h_last = self.norm(x)
        logits = self.lm_head(h_last)

        zero = logits.new_zeros(())
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ntp_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        else:
            ntp_loss = zero

        jepa_loss = zero
        reg_loss = zero
        sadl_l = zero
        stp_l = zero
        diag: dict[str, torch.Tensor] = {}

        if self.jepa_head is not None and h_mid is not None:
            salt_chunks = None
            if self.jepa_cfg.objective == "salt" and self.salt_teacher is not None:
                with torch.no_grad():
                    t_hid = self.salt_teacher.encode_hidden(input_ids)
                    k = self.jepa_cfg.chunk_size
                    n_c = t // k
                    if n_c >= 2:
                        salt_chunks = t_hid[:, : n_c * k, :].view(b, n_c, k, -1)[:, 1:, :, :].mean(dim=2)

            # Run tiny chunk-rate JEPA head & anti-collapse losses in exact FP32 (numerical stability + MPS safe)
            with torch.autocast(device_type=h_mid.device.type, enabled=False):
                j_out = self.jepa_head.forward_and_loss(
                    h_mid.float(),
                    salt_target_chunks=salt_chunks.float() if salt_chunks is not None else None,
                )
            jepa_loss = j_out["jepa_loss"]
            reg_loss = j_out["reg_loss"]
            sadl_l = j_out["sadl_loss"]
            if return_diagnostics and "h_ctx" in j_out:
                diag = {
                    "h_ctx": j_out["h_ctx"],
                    "z_ctx": j_out["z_ctx"],
                    "z_pred": j_out["z_pred"],
                    "z_tgt": j_out["z_tgt"],
                    "h_last": h_last[:, -1, :].detach(),
                }

        if self.jepa_cfg.use_local_stp and h_mid is not None:
            stp_l = local_stp_loss(h_mid, window=self.jepa_cfg.stp_window)

        total_loss = (
            self.jepa_cfg.lambda_ntp * ntp_loss
            + self.jepa_cfg.lambda_jepa * jepa_loss
            + self.jepa_cfg.lambda_reg * reg_loss
            + self.jepa_cfg.lambda_sadl * sadl_l
            + self.jepa_cfg.lambda_stp * stp_l
        )

        return ForwardOutput(
            loss=total_loss,
            ntp_loss=ntp_loss,
            jepa_loss=jepa_loss,
            reg_loss=reg_loss,
            sadl_loss=sadl_l,
            stp_loss=stp_l,
            logits=logits,
            diagnostics=diag,
        )
