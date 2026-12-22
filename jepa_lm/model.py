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
    infonce_jepa_loss,
    local_stp_loss,
    mop_wta_loss,
    mse_jepa_loss,
    sacreg_loss,
    sadl_loss,
    sigreg_loss,
    visreg_loss,
)
from jepa_lm.quant import BitLinear


def _make_linear(in_f: int, out_f: int, quant_mode: str = "none") -> nn.Linear:
    if quant_mode == "ternary_a8":
        return BitLinear(in_f, out_f, bias=False, act_bits=8)
    if quant_mode == "ternary_a4":
        return BitLinear(in_f, out_f, bias=False, act_bits=4)
    return nn.Linear(in_f, out_f, bias=False)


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
    offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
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


def _build_attn_mask(
    q_start: int,
    q_len: int,
    k_start: int,
    k_len: int,
    window: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Return boolean (q_len, k_len) attention mask when needed, else None for fast SDPA."""
    if window <= 0 and q_start == 0 and k_start == 0 and q_len == k_len:
        return None
    if q_len == 1:
        # All cached keys are <= q_start; local layers already evicted keys older than window
        if window <= 0 or (q_start - k_start) < window:
            return None
    q_pos = torch.arange(q_start, q_start + q_len, device=device).unsqueeze(1)
    k_pos = torch.arange(k_start, k_start + k_len, device=device).unsqueeze(0)
    mask = k_pos <= q_pos
    if window > 0:
        mask = mask & ((q_pos - k_pos) < window)
    return mask


class GQAAttention(nn.Module):
    """GQA Attention with optional DeepSeek-MLA Low-Rank Latent KV & Hybrid Sliding-Window KV caching."""

    def __init__(self, cfg: ModelConfig, layer_idx: int = 1) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = cfg.dropout
        self.rope_theta = cfg.rope_theta
        self.kv_latent_dim = cfg.kv_latent_dim
        self.is_global = cfg.is_global_layer(layer_idx)
        self.sliding_window = 0 if self.is_global else cfg.sliding_window

        self.q_proj = _make_linear(cfg.hidden_size, self.n_heads * self.head_dim, cfg.quant_mode)
        if self.kv_latent_dim > 0:
            # DeepSeek-MLA style: compress input -> single tiny latent c_kv (cached!), reconstruct K & V
            self.kv_down_proj = _make_linear(cfg.hidden_size, self.kv_latent_dim, cfg.quant_mode)
            self.kv_norm = RMSNorm(self.kv_latent_dim, eps=cfg.rms_norm_eps)
            self.k_up_proj = _make_linear(self.kv_latent_dim, self.n_kv_heads * self.head_dim, cfg.quant_mode)
            self.v_up_proj = _make_linear(self.kv_latent_dim, self.n_kv_heads * self.head_dim, cfg.quant_mode)
        else:
            self.k_proj = _make_linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, cfg.quant_mode)
            self.v_proj = _make_linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, cfg.quant_mode)
        self.o_proj = _make_linear(self.n_heads * self.head_dim, cfg.hidden_size, cfg.quant_mode)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: dict[str, Any] | None = None,
        use_cache: bool = False,
        pos_offset: int = 0,
        sw_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        q = _apply_rope(q, cos, sin)

        new_cache: dict[str, Any] | None = None
        if self.kv_latent_dim > 0:
            c_new = self.kv_norm(self.kv_down_proj(x))  # (B, T, kv_latent_dim)
            if past_kv is not None:
                c_all = torch.cat([past_kv["c_kv"], c_new], dim=1)
                k_start = int(past_kv["start_pos"])
            else:
                c_all = c_new
                k_start = pos_offset
            k_len = c_all.shape[1]
            if use_cache:
                new_cache = {"c_kv": c_all, "start_pos": k_start}
            k = self.k_up_proj(c_all).view(b, k_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_up_proj(c_all).view(b, k_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if past_kv is None and k_start == pos_offset:
                k = _apply_rope(k, cos, sin)
            else:
                cos_k, sin_k = _build_rope_cache(k_len, self.head_dim, self.rope_theta, x.device, x.dtype, offset=k_start)
                k = _apply_rope(k, cos_k, sin_k)
        else:
            k_new = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            v_new = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            k_new = _apply_rope(k_new, cos, sin)
            if past_kv is not None:
                k = torch.cat([past_kv["k"], k_new], dim=2)
                v = torch.cat([past_kv["v"], v_new], dim=2)
                k_start = int(past_kv["start_pos"])
            else:
                k = k_new
                v = v_new
                k_start = pos_offset
            k_len = k.shape[2]
            if use_cache:
                new_cache = {"k": k, "v": v, "start_pos": k_start}

        if self.n_rep > 1:
            k_att = k.repeat_interleave(self.n_rep, dim=1)
            v_att = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_att, v_att = k, v

        if past_kv is None and pos_offset == 0:
            if self.sliding_window > 0 and t > self.sliding_window:
                mask = sw_mask if sw_mask is not None else _build_attn_mask(0, t, 0, t, self.sliding_window, x.device)
                out = F.scaled_dot_product_attention(
                    q, k_att, v_att, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0, is_causal=False
                )
            else:
                out = F.scaled_dot_product_attention(
                    q, k_att, v_att, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True
                )
        else:
            mask = _build_attn_mask(pos_offset, t, k_start, k_len, self.sliding_window, x.device)
            out = F.scaled_dot_product_attention(
                q, k_att, v_att, attn_mask=mask, dropout_p=0.0, is_causal=False
            )

        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        out = self.o_proj(out)
        if use_cache:
            assert new_cache is not None
            return out, new_cache
        return out


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = _make_linear(cfg.hidden_size, cfg.intermediate_size, cfg.quant_mode)
        self.up_proj = _make_linear(cfg.hidden_size, cfg.intermediate_size, cfg.quant_mode)
        self.down_proj = _make_linear(cfg.intermediate_size, cfg.hidden_size, cfg.quant_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int = 1) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.attn = GQAAttention(cfg, layer_idx=layer_idx)
        self.mlp_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: dict[str, Any] | None = None,
        use_cache: bool = False,
        pos_offset: int = 0,
        sw_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        if use_cache:
            a_out, new_kv = self.attn(
                self.attn_norm(x), cos, sin, past_kv=past_kv, use_cache=True, pos_offset=pos_offset, sw_mask=sw_mask
            )
            x = x + a_out
            x = x + self.mlp(self.mlp_norm(x))
            return x, new_kv
        x = x + self.attn(self.attn_norm(x), cos, sin, sw_mask=sw_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MTPDraftBlock(nn.Module):
    """Lightweight JEPA-MTP multi-token speculative draft head (~1-2% params, zero attention)."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.h_norm = RMSNorm(dim, eps=eps)
        self.e_norm = RMSNorm(dim, eps=eps)
        self.fuse = nn.Linear(dim * 2, dim, bias=False)
        self.ffn_norm = RMSNorm(dim, eps=eps)
        self.w1 = nn.Linear(dim, dim, bias=False)
        self.w2 = nn.Linear(dim, dim, bias=False)

    def forward(self, h_prev: torch.Tensor, tok_emb: torch.Tensor) -> torch.Tensor:
        u = self.fuse(torch.cat([self.h_norm(h_prev), self.e_norm(tok_emb)], dim=-1))
        h = h_prev + u
        return h + self.w2(F.silu(self.w1(self.ffn_norm(h))))


class JepaPredictorHead(nn.Module):
    """Modular single-pass mid-layer JEPA projector + predictor supporting all Step-2 objectives."""

    def __init__(self, d_in: int, cfg: JepaConfig, target_dim: int | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_in = d_in
        self.d_proj = cfg.proj_dim or max(32, int(round(d_in * cfg.proj_dim_mult)))
        if target_dim is not None:
            self.d_target = target_dim
        elif cfg.target_mode in ("future_embed", "future_embed_beyond", "last_chunk"):
            self.d_target = d_in
        else:
            self.d_target = self.d_proj

        # Fixed non-collapsing Rademacher slot-binding keys for order-preserving pure-future embedding targets
        g_key = torch.Generator().manual_seed(1337)
        slot_signs = torch.randint(0, 2, (cfg.chunk_size, d_in), generator=g_key).float() * 2.0 - 1.0
        slot_weights = torch.tensor([0.8**i for i in range(cfg.chunk_size)], dtype=torch.float32)
        slot_weights = slot_weights / slot_weights.norm()
        self.register_buffer("slot_signs", slot_signs, persistent=False)
        self.register_buffer("slot_weights", slot_weights, persistent=False)

        # Lightweight projector from mid-layer encoder state -> JEPA space
        self.projector = nn.Sequential(
            nn.Linear(d_in, self.d_proj, bias=False),
            nn.LayerNorm(self.d_proj),
            nn.GELU(),
            nn.Linear(self.d_proj, self.d_proj, bias=False),
        )

        obj = cfg.objective
        if obj in ("mse", "cosine", "infonce", "salt"):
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

        # Strictly-causal Predictive-Residual Foresight Skip back into upper Transformer layers
        self.foresight_norm: RMSNorm | None = None
        self.foresight_out: nn.Linear | None = None
        self.foresight_gate: nn.Parameter | None = None
        if cfg.use_foresight_skip:
            in_f = self.d_target * cfg.mop_heads if obj == "mop" else self.d_target
            self.foresight_norm = RMSNorm(in_f)
            self.foresight_out = nn.Linear(in_f, d_in, bias=False)
            self.foresight_gate = nn.Parameter(torch.zeros(()))

    def compute_foresight_residual(self, h_mid: torch.Tensor) -> torch.Tensor:
        """Compute strictly causal multi-token JEPA foresight residual delta for every token position.

        Because this applies only pointwise MLPs to h_mid[:, t, :], position t depends ONLY on
        tokens 0..t (100% causal, zero future leakage).
        """
        assert self.foresight_norm is not None and self.foresight_out is not None and self.foresight_gate is not None
        z_all = self.projector(h_mid)  # (B, T, d_proj)
        obj = self.cfg.objective
        if obj == "mop":
            # Inject ALL K multimodal future branch hypotheses simultaneously (defeats centroid blur!)
            plan = self.predictor(z_all)  # (B, T, K * d_target)
        elif obj == "flow":
            # Deterministic 1-step midpoint flow estimate v(x_0=0, t=0, cond=z_all) = E[x_1 | cond]
            zeros_x = torch.zeros((*z_all.shape[:-1], self.d_target), device=z_all.device, dtype=z_all.dtype)
            zeros_t = torch.zeros((*z_all.shape[:-1], 1), device=z_all.device, dtype=z_all.dtype)
            plan = self.predictor(torch.cat([zeros_x, z_all, zeros_t], dim=-1))
        elif obj == "energy":
            zeros_n = torch.zeros((*z_all.shape[:-1], self.noise_dim), device=z_all.device, dtype=z_all.dtype)
            plan = self.predictor(torch.cat([z_all, zeros_n], dim=-1))
        else:
            plan = self.predictor(z_all)
        return torch.tanh(self.foresight_gate).to(h_mid.dtype) * self.foresight_out(self.foresight_norm(plan))

    def forward_and_loss(
        self,
        h_mid: torch.Tensor,
        salt_target_chunks: torch.Tensor | None = None,
        token_embeds: torch.Tensor | None = None,
        h_last: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute chunk-horizon JEPA prediction loss + anti-collapse regularizers in one pass.

        Supports five strictly-causal target modes:
          - mid_chunk: mean(h_mid[t+1..t+K])
          - last_chunk: Cross-Depth Semantic JEPA -> h_mid predicts detached final-layer mean(h_last[t+1..t+K])
          - delta_h: mean(h_mid[t+1..t+K]) - h_mid[t] (pure future innovation)
          - future_embed: fixed order-preserving VSA binding of pure future token embeddings t+1..t+K
          - future_embed_beyond: fixed order-preserving VSA binding of beyond-NTP embeddings t+2..t+K+1
        """
        b, t, d = h_mid.shape
        k = self.cfg.chunk_size
        mode = self.cfg.target_mode
        use_fixed_future_embed = mode in ("future_embed", "future_embed_beyond") and salt_target_chunks is None
        use_last_chunk = mode == "last_chunk" and salt_target_chunks is None

        if use_last_chunk:
            assert h_last is not None, "h_last required for last_chunk Cross-Depth JEPA target_mode"
            if self.cfg.dense_lookahead:
                if t <= k:
                    zero = h_mid.new_zeros(())
                    return {"jepa_loss": zero, "reg_loss": zero, "sadl_loss": zero}
                h_ctx = h_mid[:, :-k, :].reshape(-1, d)
                z_tgt = (
                    F.avg_pool1d(h_last.detach().float()[:, 1:, :].transpose(1, 2), kernel_size=k, stride=1)
                    .transpose(1, 2)
                    .reshape(-1, d)
                )
            else:
                n_chunks = t // k
                if n_chunks < 2:
                    zero = h_mid.new_zeros(())
                    return {"jepa_loss": zero, "reg_loss": zero, "sadl_loss": zero}
                h_ctx = h_mid[:, : n_chunks * k, :].view(b, n_chunks, k, d)[:, :-1, -1, :].reshape(-1, d)
                z_tgt = (
                    h_last.detach().float()[:, : n_chunks * k, :].view(b, n_chunks, k, d)[:, 1:, :, :].mean(dim=2).reshape(-1, d)
                )
            h_tgt_raw = None
        elif use_fixed_future_embed:
            assert token_embeds is not None, "token_embeds required for future_embed target_mode"
            offset = 2 if mode == "future_embed_beyond" else 1
            if t <= k + offset - 1:
                zero = h_mid.new_zeros(())
                return {"jepa_loss": zero, "reg_loss": zero, "sadl_loss": zero}
            n_pos = t - (k + offset - 1)
            # Normalize each token embedding independently to unit RMS so rare/common tokens balance cleanly
            e_norm = F.normalize(token_embeds.detach().float(), dim=-1) * math.sqrt(float(d))
            # Order-preserving VSA binding across K future slots: sum_m w_m * (sign_m * E[t + offset + m])
            fut = h_mid.new_zeros((b, n_pos, d), dtype=torch.float32)
            for m in range(k):
                fut = fut + self.slot_weights[m] * (e_norm[:, offset + m : offset + m + n_pos, :] * self.slot_signs[m])
            if self.cfg.dense_lookahead:
                h_ctx = h_mid[:, :n_pos, :].reshape(-1, d)
                z_tgt = fut.reshape(-1, d).detach()
            else:
                # Sample at chunk boundaries (k-1, 2k-1, ...) within valid n_pos
                idxs = torch.arange(k - 1, n_pos, k, device=h_mid.device)
                if idxs.numel() == 0:
                    zero = h_mid.new_zeros(())
                    return {"jepa_loss": zero, "reg_loss": zero, "sadl_loss": zero}
                h_ctx = h_mid[:, idxs, :].reshape(-1, d)
                z_tgt = fut[:, idxs, :].reshape(-1, d).detach()
            h_tgt_raw = None
        elif self.cfg.dense_lookahead and salt_target_chunks is None:
            if t <= k:
                zero = h_mid.new_zeros(())
                return {"jepa_loss": zero, "reg_loss": zero, "sadl_loss": zero}
            # Supervise EVERY position t in [0 .. T-K-1] against mean(t+1 .. t+K) in O(T)
            h_ctx = h_mid[:, :-k, :].reshape(-1, d)
            h_tgt_raw = (
                F.avg_pool1d(h_mid[:, 1:, :].transpose(1, 2), kernel_size=k, stride=1)
                .transpose(1, 2)
                .reshape(-1, d)
            )
            if mode == "delta_h":
                h_tgt_raw = h_tgt_raw - h_ctx.detach()
            z_tgt = self.projector(h_tgt_raw)
        else:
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
            if mode == "delta_h":
                h_tgt_raw = h_tgt_raw - h_ctx.detach()
            if salt_target_chunks is not None:
                z_tgt = salt_target_chunks.reshape(-1, salt_target_chunks.shape[-1]).detach()
            else:
                z_tgt = self.projector(h_tgt_raw)  # (N, d_proj)

        z_ctx = self.projector(h_ctx)  # (N, d_proj)
        fixed_target = salt_target_chunks is not None or use_fixed_future_embed or use_last_chunk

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
        elif obj == "infonce":
            z_pred = self.predictor(z_ctx)
            j_loss = infonce_jepa_loss(z_pred, z_tgt, temp=0.07, max_pairs=512, symmetric=True)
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
            if not fixed_target:
                reg_l = reg_l + 0.5 * sigreg_loss(z_tgt, num_slices=self.cfg.num_slices)
        elif reg == "visreg":
            reg_l = 0.5 * (
                visreg_loss(z_ctx, num_slices=self.cfg.num_slices)
                + visreg_loss(z_pred_diag, num_slices=self.cfg.num_slices)
            )
            if not fixed_target:
                reg_l = reg_l + 0.5 * visreg_loss(z_tgt, num_slices=self.cfg.num_slices)
        elif reg == "sadl":
            sadl_l = sadl_loss(h_ctx, z_ctx) + 0.5 * sadl_loss(z_ctx.detach(), z_pred_diag)
            if not fixed_target and h_tgt_raw is not None:
                sadl_l = sadl_l + 0.5 * sadl_loss(h_tgt_raw, z_tgt)
        elif reg == "sadl_visreg":
            reg_l = 0.5 * (
                visreg_loss(z_ctx, num_slices=self.cfg.num_slices)
                + visreg_loss(z_pred_diag, num_slices=self.cfg.num_slices)
            )
            if not fixed_target:
                reg_l = reg_l + 0.5 * visreg_loss(z_tgt, num_slices=self.cfg.num_slices)
            sadl_l = sadl_loss(h_ctx, z_ctx) + 0.5 * sadl_loss(z_ctx.detach(), z_pred_diag)
        elif reg == "sacreg":
            # Apply SACReg strictly on unnormalized backbone states h_ctx (+ learned projector target z_tgt if not fixed)
            reg_l = sacreg_loss(h_ctx)
            if not fixed_target:
                reg_l = reg_l + 0.25 * sacreg_loss(z_tgt)
            sadl_l = sadl_loss(h_ctx, z_ctx)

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
        self.layers = nn.ModuleList(
            [TransformerBlock(model_cfg, layer_idx=i + 1) for i in range(model_cfg.num_hidden_layers)]
        )
        self.norm = RMSNorm(model_cfg.hidden_size, eps=model_cfg.rms_norm_eps)
        self.lm_head = nn.Linear(model_cfg.hidden_size, model_cfg.vocab_size, bias=False)
        if model_cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Optional JEPA-MTP multi-token self-speculative draft heads (t+2..t+1+mtp_steps)
        self.mtp_heads: nn.ModuleList = nn.ModuleList(
            [MTPDraftBlock(model_cfg.hidden_size, eps=model_cfg.rms_norm_eps) for _ in range(model_cfg.mtp_steps)]
        )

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
        self.pyramid_heads: nn.ModuleList = nn.ModuleList()
        self.pyramid_layers: list[int] = []
        if self.jepa_cfg.pyramid_taps and self.jepa_cfg.objective != "none":
            from dataclasses import replace as _dc_replace

            n_l = model_cfg.num_hidden_layers
            for frac, k_sz in self.jepa_cfg.pyramid_taps:
                l_idx = max(1, min(int(round(frac * n_l)), n_l - 1)) if n_l > 1 else 1
                tap_cfg = _dc_replace(self.jepa_cfg, chunk_size=k_sz, pyramid_taps=())
                self.pyramid_layers.append(l_idx)
                self.pyramid_heads.append(JepaPredictorHead(model_cfg.hidden_size, tap_cfg, target_dim=target_dim))
        elif self.jepa_cfg.objective != "none":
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

    def kv_cache_bytes_for_ctx(self, ctx_len: int = 1000, dtype_bytes: int = 2) -> float:
        """Exact total KV cache bytes for a sequence of `ctx_len` tokens (accounts for MLA & Sliding-Window!)."""
        c = self.model_cfg
        per_tok_elems = c.kv_latent_dim if c.kv_latent_dim > 0 else (2 * c.num_key_value_heads * c.head_dim)
        total_bytes = 0.0
        for l_idx in range(1, c.num_hidden_layers + 1):
            eff_len = ctx_len if c.is_global_layer(l_idx) else min(ctx_len, c.sliding_window)
            total_bytes += float(per_tok_elems * eff_len * dtype_bytes)
        return total_bytes

    def kv_cache_bytes_per_1k_tokens(self, dtype_bytes: int = 2) -> float:
        """Total KV cache footprint in bytes for 1,000 tokens."""
        return self.kv_cache_bytes_for_ctx(1000, dtype_bytes=dtype_bytes)

    def estimate_step_flops(self, batch_size: int, seq_len: int) -> float:
        """Estimate active training FLOPs per forward+backward step (for strict IsoFLOP curves).

        Standard 6 * N_non_emb * tokens + attention FLOPs, plus exact JEPA head & forward-only SALT cost.
        """
        tokens = float(batch_size * seq_len)
        c = self.model_cfg
        # Backbone non-embedding params (excludes JEPA heads & MTP heads which are counted accurately below)
        backbone_non_emb = sum(
            p.numel() for n, p in self.named_parameters()
            if p.requires_grad
            and "embed_tokens" not in n
            and "lm_head" not in n
            and "jepa_head" not in n
            and "pyramid_heads" not in n
            and "mtp_heads" not in n
        )
        # Include lm_head matmul cost (2*V*D fwd, 4*V*D bwd = 6*V*D)
        lm_head_params = c.vocab_size * c.hidden_size
        attn_flops = 0.0
        for l_idx in range(1, c.num_hidden_layers + 1):
            eff_w = seq_len if c.is_global_layer(l_idx) else min(seq_len, c.sliding_window)
            attn_flops += 12.0 * batch_size * seq_len * eff_w * c.hidden_size
        base_flops = 6.0 * float(backbone_non_emb + lm_head_params) * tokens + attn_flops

        mtp_flops = 0.0
        if len(self.mtp_heads) > 0:
            mtp_params = sum(p.numel() for p in self.mtp_heads.parameters())
            stride = max(1, c.mtp_train_stride) if seq_len >= 32 else 1
            mtp_tokens = tokens / float(stride)
            # Each MTP step runs its tiny block + shared lm_head projection on subsampled positions
            mtp_flops = 6.0 * float(mtp_params + len(self.mtp_heads) * lm_head_params) * mtp_tokens

        jepa_flops = 0.0
        heads_to_count: list[JepaPredictorHead] = []
        if self.jepa_head is not None:
            heads_to_count.append(self.jepa_head)
        for ph in self.pyramid_heads:
            assert isinstance(ph, JepaPredictorHead)
            heads_to_count.append(ph)
        for head in heads_to_count:
            hcfg = head.cfg
            proj_pred_params = sum(p.numel() for p in head.projector.parameters()) + sum(
                p.numel() for p in head.predictor.parameters()
            )
            n_pairs = tokens if hcfg.dense_lookahead else (tokens / float(max(hcfg.chunk_size, 1)))
            mult = hcfg.energy_samples if hcfg.objective == "energy" else 1
            jepa_flops += 6.0 * float(proj_pred_params) * n_pairs * float(mult)
            if hcfg.use_foresight_skip and head.foresight_out is not None:
                f_params = proj_pred_params + sum(p.numel() for p in head.foresight_out.parameters())
                jepa_flops += 6.0 * float(f_params) * tokens

        salt_flops = 0.0
        if self.salt_teacher is not None and hasattr(self.salt_teacher, "model_cfg"):
            tc = self.salt_teacher.model_cfg
            t_non_emb = sum(p.numel() for p in self.salt_teacher.parameters()) - tc.vocab_size * tc.hidden_size
            # Forward-only = 2 * N * tokens
            salt_flops = 2.0 * float(max(t_non_emb, 0)) * tokens + 4.0 * tc.num_hidden_layers * batch_size * (seq_len**2) * tc.hidden_size

        return base_flops + mtp_flops + jepa_flops + salt_flops

    @torch.no_grad()
    def encode_hidden(self, input_ids: torch.Tensor, layer: int | None = None) -> torch.Tensor:
        """Extract hidden states at a specific layer (1-indexed; default final norm)."""
        b, t = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = _build_rope_cache(t, self.model_cfg.head_dim, self.model_cfg.rope_theta, x.device, x.dtype)
        sw_mask = (
            _build_attn_mask(0, t, 0, t, self.model_cfg.sliding_window, x.device)
            if (self.model_cfg.sliding_window > 0 and t > self.model_cfg.sliding_window)
            else None
        )
        for idx, blk in enumerate(self.layers, start=1):
            x = blk(x, cos, sin, sw_mask=sw_mask)
            if layer is not None and idx == layer:
                return x
        return self.norm(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        return_diagnostics: bool = False,
        jepa_weight_scale: float = 1.0,
    ) -> ForwardOutput:
        b, t = input_ids.shape
        tok_emb = self.embed_tokens(input_ids)
        x = tok_emb
        cos, sin = _build_rope_cache(t, self.model_cfg.head_dim, self.model_cfg.rope_theta, x.device, x.dtype)

        sw_mask = (
            _build_attn_mask(0, t, 0, t, self.model_cfg.sliding_window, x.device)
            if (self.model_cfg.sliding_window > 0 and t > self.model_cfg.sliding_window)
            else None
        )
        h_mid: torch.Tensor | None = None
        layer_states: dict[int, torch.Tensor] = {}
        need_layers = set(self.pyramid_layers)
        if self.jepa_cfg.sacreg_all_layers:
            need_layers.update(range(1, len(self.layers) + 1))
        for idx, blk in enumerate(self.layers, start=1):
            x = blk(x, cos, sin, sw_mask=sw_mask)
            if idx == self.jepa_layer:
                h_mid = x
                if self.jepa_head is not None and self.jepa_cfg.use_foresight_skip:
                    x = x + self.jepa_head.compute_foresight_residual(h_mid)
            if idx in need_layers:
                layer_states[idx] = x

        h_last = self.norm(x)
        logits = self.lm_head(h_last)

        zero = logits.new_zeros(())
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            ntp_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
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

        if len(self.pyramid_heads) > 0:
            # Multi-Timescale Cross-Depth JEPA Pyramid: average JEPA/reg/SADL cleanly across all taps!
            j_sum = zero
            r_sum = zero
            s_sum = zero
            n_taps = float(len(self.pyramid_heads))
            j_out: dict[str, torch.Tensor] = {}
            with torch.autocast(device_type=x.device.type, enabled=False):
                for l_idx, head in zip(self.pyramid_layers, self.pyramid_heads):
                    h_tap = layer_states[l_idx]
                    j_out = head.forward_and_loss(
                        h_tap.float(),
                        salt_target_chunks=None,
                        token_embeds=tok_emb.detach().float(),
                        h_last=h_last.detach().float(),
                    )
                    j_sum = j_sum + j_out["jepa_loss"] / n_taps
                    r_sum = r_sum + j_out["reg_loss"] / n_taps
                    s_sum = s_sum + j_out["sadl_loss"] / n_taps
                    if return_diagnostics and l_idx == self.jepa_layer and "h_ctx" in j_out:
                        diag = {
                            "h_ctx": j_out["h_ctx"],
                            "z_ctx": j_out["z_ctx"],
                            "z_pred": j_out["z_pred"],
                            "z_tgt": j_out["z_tgt"],
                            "h_last": h_last[:, -1, :].detach(),
                        }
                if return_diagnostics and not diag and "h_ctx" in j_out:
                    diag = {
                        "h_ctx": j_out["h_ctx"],
                        "z_ctx": j_out["z_ctx"],
                        "z_pred": j_out["z_pred"],
                        "z_tgt": j_out["z_tgt"],
                        "h_last": h_last[:, -1, :].detach(),
                    }
            jepa_loss = j_sum
            reg_loss = r_sum
            sadl_l = s_sum
        elif self.jepa_head is not None and h_mid is not None:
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
                    token_embeds=tok_emb.detach().float(),
                    h_last=h_last.detach().float(),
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

        elif self.jepa_head is None and h_mid is not None and self.jepa_cfg.regularizer != "none" and not self.jepa_cfg.sacreg_all_layers:
            # Pure backbone geometry regularization ablation (e.g., ar_sacreg_only without JEPA predictor!)
            k = self.jepa_cfg.chunk_size
            n_c = t // k
            if n_c >= 2:
                h_ctx_only = h_mid[:, : n_c * k, :].view(b, n_c, k, -1)[:, :-1, -1, :].reshape(-1, h_mid.shape[-1])
                with torch.autocast(device_type=h_mid.device.type, enabled=False):
                    if self.jepa_cfg.regularizer == "sacreg":
                        reg_loss = sacreg_loss(h_ctx_only.float())
                    elif self.jepa_cfg.regularizer == "visreg":
                        reg_loss = visreg_loss(h_ctx_only.float(), num_slices=self.jepa_cfg.num_slices)
                    elif self.jepa_cfg.regularizer == "sigreg":
                        reg_loss = sigreg_loss(h_ctx_only.float(), num_slices=self.jepa_cfg.num_slices)

        # Optional ALL-LAYER pre-RMSNorm SACReg: kills activation outliers at EVERY layer for W4A4 / 1.58-bit!
        if self.jepa_cfg.sacreg_all_layers and layer_states:
            k_sub = max(self.jepa_cfg.chunk_size, 4)
            n_c = t // k_sub
            if n_c >= 2:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    all_r = zero
                    for h_l in layer_states.values():
                        h_sub = h_l[:, : n_c * k_sub, :].view(b, n_c, k_sub, -1)[:, :-1, -1, :].reshape(-1, h_l.shape[-1])
                        all_r = all_r + sacreg_loss(h_sub.float()) / float(len(layer_states))
                    reg_loss = all_r

        if self.jepa_cfg.use_local_stp and h_mid is not None:
            stp_l = local_stp_loss(h_mid, window=self.jepa_cfg.stp_window)

        mtp_l = zero
        if labels is not None and len(self.mtp_heads) > 0:
            n_m = len(self.mtp_heads)
            max_anchor = t - 1 - n_m
            if max_anchor >= 1:
                stride = max(1, self.model_cfg.mtp_train_stride) if t >= 32 else 1
                phase = int(torch.randint(0, stride, (1,)).item()) if (self.training and stride > 1) else 0
                anchors = torch.arange(phase, max_anchor, stride, device=x.device)
                if anchors.numel() == 0:
                    anchors = torch.arange(0, max_anchor, 1, device=x.device)
                h_cur = h_last[:, anchors, :]  # (B, A, D)
                for k_idx, head in enumerate(self.mtp_heads, start=1):
                    e_in = tok_emb[:, anchors + k_idx, :]
                    h_cur = head(h_cur, e_in)
                    m_logits = self.lm_head(self.norm(h_cur))
                    m_tgt = labels[:, anchors + k_idx + 1].contiguous()
                    mtp_l = mtp_l + F.cross_entropy(
                        m_logits.reshape(-1, m_logits.size(-1)).float(),
                        m_tgt.reshape(-1),
                        ignore_index=-100,
                    ) / float(n_m)

        total_loss = (
            self.jepa_cfg.lambda_ntp * ntp_loss
            + self.model_cfg.lambda_mtp * mtp_l
            + (self.jepa_cfg.lambda_jepa * jepa_weight_scale) * jepa_loss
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

    def _trim_kv_cache(
        self,
        past_kv: list[dict[str, Any]],
        drop_tail: int = 0,
        enforce_window: bool = True,
    ) -> list[dict[str, Any]]:
        """Drop rejected speculative tokens from cache tail and cap local sliding-window caches."""
        trimmed: list[dict[str, Any]] = []
        for l_idx, entry in enumerate(past_kv, start=1):
            w = 0 if self.model_cfg.is_global_layer(l_idx) else self.model_cfg.sliding_window
            start_pos = int(entry["start_pos"])
            if "c_kv" in entry:
                c = entry["c_kv"]
                if drop_tail > 0:
                    c = c[:, :-drop_tail, :]
                if enforce_window and w > 0 and c.shape[1] > w:
                    excess = c.shape[1] - w
                    c = c[:, excess:, :]
                    start_pos += excess
                trimmed.append({"c_kv": c, "start_pos": start_pos})
            else:
                k, v = entry["k"], entry["v"]
                if drop_tail > 0:
                    k = k[:, :, :-drop_tail, :]
                    v = v[:, :, :-drop_tail, :]
                if enforce_window and w > 0 and k.shape[2] > w:
                    excess = k.shape[2] - w
                    k = k[:, :, excess:, :]
                    v = v[:, :, excess:, :]
                    start_pos += excess
                trimmed.append({"k": k, "v": v, "start_pos": start_pos})
        return trimmed

    @torch.no_grad()
    def forward_with_cache(
        self,
        input_ids: torch.Tensor,
        past_kv: list[dict[str, Any]] | None = None,
        pos_offset: int = 0,
        enforce_window: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, Any]]]:
        """Exact KV-cached forward pass returning `(logits, h_last, next_past_kv)`."""
        b, t = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = _build_rope_cache(
            t, self.model_cfg.head_dim, self.model_cfg.rope_theta, x.device, x.dtype, offset=pos_offset
        )
        next_kv: list[dict[str, Any]] = []
        for i, blk in enumerate(self.layers):
            layer_past = past_kv[i] if past_kv is not None else None
            x, kv = blk(x, cos, sin, past_kv=layer_past, use_cache=True, pos_offset=pos_offset)
            next_kv.append(kv)
        if enforce_window:
            next_kv = self._trim_kv_cache(next_kv, drop_tail=0, enforce_window=True)
        h_last = self.norm(x)
        logits = self.lm_head(h_last)
        return logits, h_last, next_kv

    @torch.no_grad()
    def generate_standard(self, prompt_ids: torch.Tensor, max_new_tokens: int) -> tuple[torch.Tensor, dict[str, float]]:
        """Standard greedy 1-token-per-pass KV-cached generation (exact baseline)."""
        assert prompt_ids.shape[0] == 1, "Single-stream consumer batch=1 decode benchmark"
        logits, _, past_kv = self.forward_with_cache(prompt_ids, past_kv=None, pos_offset=0, enforce_window=True)
        pos = prompt_ids.shape[1]
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        generated = [next_tok]
        backbone_calls = 1
        for _ in range(max_new_tokens - 1):
            logits, _, past_kv = self.forward_with_cache(next_tok, past_kv=past_kv, pos_offset=pos, enforce_window=True)
            pos += 1
            backbone_calls += 1
            next_tok = logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok)
        out_ids = torch.cat([prompt_ids, *generated], dim=1)
        return out_ids, {
            "generated_tokens": float(max_new_tokens),
            "backbone_decode_calls": float(backbone_calls - 1),
            "tokens_per_backbone_call": 1.0,
        }

    @torch.no_grad()
    def generate_speculative(self, prompt_ids: torch.Tensor, max_new_tokens: int) -> tuple[torch.Tensor, dict[str, float]]:
        """Exact lossless JEPA-MTP self-speculative greedy decoding (bit-identical to generate_standard!)."""
        assert prompt_ids.shape[0] == 1, "Single-stream consumer batch=1 decode benchmark"
        k_draft = len(self.mtp_heads)
        if k_draft == 0 or max_new_tokens <= 1:
            return self.generate_standard(prompt_ids, max_new_tokens)

        logits, h_last, past_kv = self.forward_with_cache(prompt_ids, past_kv=None, pos_offset=0, enforce_window=True)
        pos = prompt_ids.shape[1]
        next_tok = logits[:, -1:, :].argmax(dim=-1)
        h_tok = h_last[:, -1:, :]
        generated: list[torch.Tensor] = [next_tok]
        decode_calls = 0
        draft_accepted_total = 0

        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            k_now = min(k_draft, rem)
            # 1. Ultra-fast MTP drafting (zero attention, ~2% params!)
            drafts: list[torch.Tensor] = []
            h_c = h_tok
            t_c = next_tok
            for j in range(k_now):
                h_c = self.mtp_heads[j](h_c, self.embed_tokens(t_c))
                t_c = self.lm_head(self.norm(h_c)).argmax(dim=-1)
                drafts.append(t_c)

            # 2. Single parallel backbone verification pass over [next_tok, d_1..d_k]
            cand = torch.cat([next_tok, *drafts], dim=1)  # (1, k_now + 1)
            v_logits, v_h, new_kv = self.forward_with_cache(
                cand, past_kv=past_kv, pos_offset=pos, enforce_window=False
            )
            decode_calls += 1

            # 3. Exact prefix match verification
            m_acc = 0
            while m_acc < k_now:
                pred = v_logits[:, m_acc : m_acc + 1, :].argmax(dim=-1)
                if int(pred.item()) == int(drafts[m_acc].item()):
                    generated.append(drafts[m_acc])
                    m_acc += 1
                    draft_accepted_total += 1
                else:
                    break

            bonus = v_logits[:, m_acc : m_acc + 1, :].argmax(dim=-1)
            if len(generated) < max_new_tokens:
                generated.append(bonus)

            # 4. Advance KV cache cleanly (drop rejected tail + enforce local sliding-window cap!)
            drop_tail = k_now - m_acc
            past_kv = self._trim_kv_cache(new_kv, drop_tail=drop_tail, enforce_window=True)
            pos += m_acc + 1
            next_tok = bonus
            h_tok = v_h[:, m_acc : m_acc + 1, :]

        out_ids = torch.cat([prompt_ids, *generated[:max_new_tokens]], dim=1)
        emitted_after_prefill = max_new_tokens - 1
        return out_ids, {
            "generated_tokens": float(max_new_tokens),
            "backbone_decode_calls": float(decode_calls),
            "draft_tokens_accepted": float(draft_accepted_total),
            "tokens_per_backbone_call": float(emitted_after_prefill) / float(max(decode_calls, 1)),
            "mean_draft_accept_rate": float(draft_accepted_total) / float(max(decode_calls * k_draft, 1)),
        }
