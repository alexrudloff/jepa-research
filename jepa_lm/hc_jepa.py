"""Step 3 — HC-JEPA: Hierarchical Chunk-JEPA with Lossless K-Token AE & Residual Local Decoder.

Primary radical-efficiency architecture for consumer hardware (Apple Silicon UMA & single GPUs):
  1. LosslessChunkAE (Stage 1, tiny edge encoder/decoder):
     Compresses every K=4 (or K=8) token chunk into 1 smooth continuous vector c_j in R^{d_chunk},
     regularized with mild VISReg for outlier-free, INT4-friendly latent geometry.
     Gate: >99.9% exact token reconstruction (code, numbers, JSON) before Stage 2!
  2. Core Semantic JEPA Backbone (~85-90% of params):
     Runs strictly at chunk rate L/K -> Kx smaller global KV cache, Kx fewer full weight streams
     per generated token, and K^2x less core attention compute!
     Trained with distributional JEPA prediction (Flow-JEPA / MoP-JEPA / CALM Energy Score / Cosine)
     + SADL + VISReg against the Stage-1 Chunk-AE latents (acting as a collapse-proof SALT target).
  3. Tiny Residual Local Token Decoder (~10-15% of params):
     Sliding-window causal Transformer conditioned on predicted next chunk latent c_hat_{j+1}
     AND recent exact raw tokens (residual bypass!), emitting exact discrete token logits.
     - Defeats Chen's Global-Optimum Impossibility (arXiv:2612.26987)
     - Preserves exact syntax, numbers, quoting, JSON grammar decoding, and RLVR/GRPO compatibility!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.losses import (
    cosine_jepa_loss,
    energy_score_loss,
    flow_matching_loss,
    infonce_jepa_loss,
    mop_wta_loss,
    mse_jepa_loss,
    sacreg_loss,
    sadl_loss,
    visreg_loss,
)
from jepa_lm.model import RMSNorm, TransformerBlock, _build_rope_cache


@dataclass
class HCJepaConfig:
    """Configuration for Hierarchical Chunk-JEPA (HC-JEPA)."""

    vocab_size: int = 49152
    chunk_size: int = 4
    chunk_dim: int = 256
    # Edge Chunk-AE & Residual Local Decoder dimensions (kept tiny to fit L2/SLC cache!)
    local_dim: int = 256
    local_layers: int = 2
    local_heads: int = 4
    local_kv_heads: int = 2
    local_window: int = 64  # sliding-window local KV cache for verbatim syntax
    # Core Chunk-Rate Semantic Backbone dimensions (runs at L / K!)
    core_dim: int = 576
    core_layers: int = 24
    core_heads: int = 9
    core_kv_heads: int = 3
    core_ffn: int = 1536
    max_position_embeddings: int = 8192
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-5
    # Distributional chunk-latent predictor objective
    chunk_objective: Literal["flow", "infonce", "mop", "energy", "cosine", "mse"] = "flow"
    lambda_ntp: float = 1.0
    lambda_jepa: float = 0.5
    lambda_reg: float = 0.05
    lambda_sadl: float = 0.1
    use_sacreg: bool = False
    lambda_sacreg: float = 0.05
    mop_heads: int = 4
    energy_samples: int = 4
    num_slices: int = 128

    @classmethod
    def smollm2_135m_equivalent(cls, chunk_size: int = 4) -> HCJepaConfig:
        """~115M-135M HC-JEPA competing head-to-head with SmolLM2-135M at ~3.5x-4x smaller KV cache."""
        return cls(
            vocab_size=49152,
            chunk_size=chunk_size,
            chunk_dim=256,
            local_dim=256,
            local_layers=2,
            local_heads=4,
            local_kv_heads=2,
            local_window=64,
            core_dim=576,
            core_layers=24,
            core_heads=9,
            core_kv_heads=3,
            core_ffn=1536,
        )

    @classmethod
    def tiny_debug(cls, vocab_size: int = 512, chunk_size: int = 4) -> HCJepaConfig:
        """Fast <1.5M debug config for CPU tests & rapid ablations."""
        return cls(
            vocab_size=vocab_size,
            chunk_size=chunk_size,
            chunk_dim=64,
            local_dim=64,
            local_layers=2,
            local_heads=4,
            local_kv_heads=2,
            local_window=32,
            core_dim=128,
            core_layers=4,
            core_heads=4,
            core_kv_heads=2,
            core_ffn=384,
            max_position_embeddings=512,
            rope_theta=10000.0,
            num_slices=32,
        )

    def core_model_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.core_dim,
            num_hidden_layers=self.core_layers,
            num_attention_heads=self.core_heads,
            num_key_value_heads=self.core_kv_heads,
            intermediate_size=self.core_ffn,
            max_position_embeddings=self.max_position_embeddings // self.chunk_size + 16,
            rope_theta=self.rope_theta,
            rms_norm_eps=self.rms_norm_eps,
        )

    def local_model_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.local_dim,
            num_hidden_layers=self.local_layers,
            num_attention_heads=self.local_heads,
            num_key_value_heads=self.local_kv_heads,
            intermediate_size=self.local_dim * 3,
            max_position_embeddings=self.max_position_embeddings,
            rope_theta=self.rope_theta,
            rms_norm_eps=self.rms_norm_eps,
        )


class LosslessChunkAE(nn.Module):
    """Stage-1 Edge Autoencoder compressing K tokens -> 1 continuous chunk vector (>99.9% recon target).

    Inspired by CALM (arXiv:2510.27688) + VISReg outlier suppression for INT4 quantization.
    """

    def __init__(self, cfg: HCJepaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        k = cfg.chunk_size
        d = cfg.local_dim
        dc = cfg.chunk_dim

        self.embed = nn.Embedding(cfg.vocab_size, d)
        self.pos_emb = nn.Parameter(torch.randn(1, k, d) * 0.02)

        # Lightweight bidirectional chunk mixer -> 1 vector c_j
        hid = max(dc * 4, k * d)
        self.enc_mlp = nn.Sequential(
            nn.Linear(k * d, hid, bias=False),
            nn.SiLU(),
            nn.Linear(hid, hid, bias=False),
            nn.SiLU(),
            nn.Linear(hid, dc, bias=False),
            RMSNorm(dc, eps=cfg.rms_norm_eps),
        )
        # Stage-1 verification decoder: c_j -> K token embeddings -> K vocab logits
        self.dec_mlp = nn.Sequential(
            nn.Linear(dc, hid, bias=False),
            nn.SiLU(),
            nn.Linear(hid, hid, bias=False),
            nn.SiLU(),
            nn.Linear(hid, k * d, bias=False),
        )
        self.dec_norm = RMSNorm(d, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(d, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # tied embeddings save ~12.5M params!

    def encode_chunks(self, token_chunks: torch.Tensor) -> torch.Tensor:
        """Encode (..., K) token IDs -> (..., chunk_dim) continuous latents."""
        prefix_shape = token_chunks.shape[:-1]
        k = self.cfg.chunk_size
        x = self.embed(token_chunks) + self.pos_emb.view(*([1] * len(prefix_shape)), k, -1)
        flat = x.reshape(*prefix_shape, k * self.cfg.local_dim)
        return self.enc_mlp(flat)

    def decode_chunks(self, chunk_latents: torch.Tensor) -> torch.Tensor:
        """Decode (..., chunk_dim) -> (..., K, vocab_size) logits."""
        prefix_shape = chunk_latents.shape[:-1]
        k = self.cfg.chunk_size
        h = self.dec_mlp(chunk_latents).view(*prefix_shape, k, self.cfg.local_dim)
        return self.lm_head(self.dec_norm(h))

    def forward_stage1(
        self,
        input_ids: torch.Tensor,
        lambda_visreg: float = 0.02,
        vocab_chunk_tokens: int = 1024,
    ) -> dict[str, torch.Tensor]:
        """Stage-1 lossless autoencoder training + exact chunk token accuracy check.

        Uses memory-efficient chunked lm_head + cross_entropy so peak logit memory stays
        <200 MB on consumer hardware (Apple Silicon UMA / single GPUs) even for 49K vocab!
        """
        b, t = input_ids.shape
        k = self.cfg.chunk_size
        n_c = t // k
        chunks = input_ids[:, : n_c * k].view(b, n_c, k)
        z = self.encode_chunks(chunks)  # (B, C, dc)
        h = self.dec_norm(self.dec_mlp(z).view(b, n_c, k, self.cfg.local_dim))  # (B, C, K, d)

        h_flat = h.reshape(-1, self.cfg.local_dim)
        tgt_flat = chunks.reshape(-1)
        total_tok = h_flat.shape[0]

        loss_sum = h_flat.new_zeros((), dtype=torch.float32)
        correct_tok = 0
        preds_all: list[torch.Tensor] = []
        for s in range(0, total_tok, vocab_chunk_tokens):
            e = min(s + vocab_chunk_tokens, total_tok)
            logits_s = self.lm_head(h_flat[s:e])
            loss_sum = loss_sum + F.cross_entropy(logits_s.float(), tgt_flat[s:e], reduction="sum")
            with torch.no_grad():
                p_s = logits_s.argmax(dim=-1)
                correct_tok += int((p_s == tgt_flat[s:e]).sum().item())
                preds_all.append(p_s)

        recon_loss = loss_sum / float(total_tok)
        reg_loss = visreg_loss(z.reshape(-1, self.cfg.chunk_dim), num_slices=self.cfg.num_slices)
        loss = recon_loss + lambda_visreg * reg_loss

        with torch.no_grad():
            preds = torch.cat(preds_all, dim=0).view(b, n_c, k)
            tok_acc = torch.tensor(correct_tok / float(total_tok), device=input_ids.device)
            exact_chunk_acc = (preds == chunks).all(dim=-1).float().mean()

        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "reg_loss": reg_loss,
            "tok_acc": tok_acc,
            "exact_chunk_acc": exact_chunk_acc,
            "latents": z.detach(),
        }


class HCJepaLM(nn.Module):
    """Full Hierarchical Chunk-JEPA LM: Edge Chunk-AE + L/K Core Backbone + Residual Local Decoder."""

    def __init__(self, cfg: HCJepaConfig, chunk_ae: LosslessChunkAE | None = None, freeze_ae: bool = True) -> None:
        super().__init__()
        self.cfg = cfg
        self.chunk_ae = chunk_ae or LosslessChunkAE(cfg)
        if freeze_ae:
            for p in self.chunk_ae.parameters():
                p.requires_grad_(False)

        # Core Semantic Backbone (runs at L / K chunk rate!)
        # Combines frozen lossless Stage-1 chunk latent with a trainable semantic chunk encoder
        # so the core learns language semantics while frozen Stage-1 latents stay collapse-proof SALT targets!
        core_cfg = cfg.core_model_config()
        self.chunk_in_proj = nn.Linear(cfg.chunk_dim, cfg.core_dim, bias=False)
        self.chunk_sem_enc = nn.Sequential(
            nn.Linear(cfg.chunk_size * cfg.local_dim, cfg.core_dim, bias=False),
            nn.SiLU(),
            nn.Linear(cfg.core_dim, cfg.core_dim, bias=False),
        )
        self.core_layers = nn.ModuleList([TransformerBlock(core_cfg) for _ in range(cfg.core_layers)])
        self.core_norm = RMSNorm(cfg.core_dim, eps=cfg.rms_norm_eps)

        # Distributional Next-Chunk Latent Predictor Head (c_hat_{j+1})
        self.core_to_chunk_ctx = nn.Linear(cfg.core_dim, cfg.chunk_dim, bias=False)
        obj = cfg.chunk_objective
        if obj in ("cosine", "mse", "infonce"):
            self.chunk_predictor = nn.Sequential(
                nn.Linear(cfg.chunk_dim, cfg.chunk_dim * 2, bias=False),
                nn.SiLU(),
                nn.Linear(cfg.chunk_dim * 2, cfg.chunk_dim, bias=False),
            )
        elif obj == "mop":
            self.chunk_predictor = nn.Sequential(
                nn.Linear(cfg.chunk_dim, cfg.chunk_dim * 2, bias=False),
                nn.SiLU(),
                nn.Linear(cfg.chunk_dim * 2, cfg.chunk_dim * cfg.mop_heads, bias=False),
            )
        elif obj == "energy":
            self.noise_dim = min(64, cfg.chunk_dim // 2)
            self.chunk_predictor = nn.Sequential(
                nn.Linear(cfg.chunk_dim + self.noise_dim, cfg.chunk_dim * 2, bias=False),
                nn.SiLU(),
                nn.Linear(cfg.chunk_dim * 2, cfg.chunk_dim, bias=False),
            )
        elif obj == "flow":
            self.chunk_predictor = nn.Sequential(
                nn.Linear(cfg.chunk_dim * 2 + 1, cfg.chunk_dim * 2, bias=False),
                nn.SiLU(),
                nn.Linear(cfg.chunk_dim * 2, cfg.chunk_dim, bias=False),
            )

        # Tiny Residual Local Token Decoder (exact token logits with residual token bypass!)
        # Per-slot plan unpackers map u_core[j] -> K distinct slot plans (zero extra KV cache!)
        local_cfg = cfg.local_model_config()
        self.local_embed = nn.Embedding(cfg.vocab_size, cfg.local_dim)
        self.plan_cond_proj = nn.Linear(cfg.core_dim, cfg.chunk_size * cfg.local_dim, bias=False)
        self.plan_out_proj = nn.Linear(cfg.core_dim, cfg.chunk_size * cfg.local_dim, bias=False)
        self.local_slot_emb = nn.Parameter(torch.randn(1, cfg.chunk_size, cfg.local_dim) * 0.02)
        self.local_layers = nn.ModuleList([TransformerBlock(local_cfg) for _ in range(cfg.local_layers)])
        self.local_norm = RMSNorm(cfg.local_dim, eps=cfg.rms_norm_eps)
        self.local_lm_head = nn.Linear(cfg.local_dim, cfg.vocab_size, bias=False)
        self.local_lm_head.weight = self.local_embed.weight

        # Properly initialize all newly created modules (std=0.02, matching SmolLM2/Llama!)
        # without clobbering a pretrained Stage-1 chunk_ae!
        for name, module in self.named_modules():
            if name == "chunk_ae" or name.startswith("chunk_ae."):
                continue
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Warm-start local token embeddings from Stage-1 LosslessChunkAE if dims match!
        if chunk_ae is not None and self.local_embed.weight.shape == chunk_ae.embed.weight.shape:
            with torch.no_grad():
                self.local_embed.weight.copy_(chunk_ae.embed.weight * 0.1)

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def kv_cache_bytes_per_1k_tokens(self, dtype_bytes: int = 2) -> float:
        """Global core KV cache (1 entry per K tokens!) + bounded sliding-window local KV cache."""
        c = self.cfg
        core_head_dim = c.core_dim // c.core_heads
        local_head_dim = c.local_dim // c.local_heads
        # Global core cache shrinks by Kx!
        core_entries = 1000.0 / float(c.chunk_size)
        core_bytes = 2.0 * c.core_layers * c.core_kv_heads * core_head_dim * core_entries * dtype_bytes
        # Local sliding window is O(1) bounded by c.local_window!
        local_entries = min(1000.0, float(c.local_window))
        local_bytes = 2.0 * c.local_layers * c.local_kv_heads * local_head_dim * local_entries * dtype_bytes
        return core_bytes + local_bytes

    def inference_weight_bytes_per_token(self, bytes_per_param: float = 0.5) -> float:
        """Consumer memory-bandwidth metric: effective model bytes read from RAM per emitted token!

        Core backbone + per-slot plan unpackers stream ONCE every K tokens (amortized by Kx);
        tiny local decoder runs every token. Default bytes_per_param=0.5 corresponds to INT4 (4-bit).
        """
        core_params = (
            sum(p.numel() for p in self.chunk_in_proj.parameters())
            + sum(p.numel() for p in self.chunk_sem_enc.parameters())
            + sum(p.numel() for p in self.core_layers.parameters())
            + sum(p.numel() for p in self.chunk_predictor.parameters())
            + sum(p.numel() for p in self.plan_cond_proj.parameters())
            + sum(p.numel() for p in self.plan_out_proj.parameters())
        )
        local_params = sum(p.numel() for p in self.local_layers.parameters()) + self.cfg.vocab_size * self.cfg.local_dim
        return (core_params / float(self.cfg.chunk_size) + local_params) * bytes_per_param

    def estimate_step_flops(self, batch_size: int, seq_len: int) -> float:
        """Estimate active training FLOPs per forward+backward step (strictly comparable to JepaLlamaLM).

        Accounts for:
          - Stage-1 chunk_ae forward-only encoder pass (2 * N_enc * C)
          - Chunk-rate core backbone + plan unpackers at length C = seq_len // K (6 * N * C + attn)
          - Distributional chunk predictor head at length C
          - Full-token tiny local decoder + local lm_head at length L_loc = (C - 1) * K
        """
        c = self.cfg
        n_c = max(seq_len // c.chunk_size, 2)
        c_len = float(n_c - 1)
        l_len = float((n_c - 1) * c.chunk_size)
        b = float(batch_size)

        # 1. Frozen chunk_ae encoder (forward-only = 2 * N * chunks)
        ae_enc_params = sum(p.numel() for p in self.chunk_ae.enc_mlp.parameters())
        ae_flops = 2.0 * float(ae_enc_params) * b * float(n_c)

        # 2. Core backbone + chunk projections (runs at chunk rate c_len!)
        core_params = (
            sum(p.numel() for p in self.chunk_in_proj.parameters())
            + sum(p.numel() for p in self.chunk_sem_enc.parameters())
            + sum(p.numel() for p in self.core_layers.parameters())
            + sum(p.numel() for p in self.core_to_chunk_ctx.parameters())
            + sum(p.numel() for p in self.plan_cond_proj.parameters())
            + sum(p.numel() for p in self.plan_out_proj.parameters())
        )
        core_attn = 12.0 * float(c.core_layers) * b * (c_len**2) * float(c.core_dim)
        core_flops = 6.0 * float(core_params) * b * c_len + core_attn

        # 3. Distributional chunk predictor head (at chunk rate c_len)
        pred_params = sum(p.numel() for p in self.chunk_predictor.parameters())
        mult = float(c.energy_samples) if c.chunk_objective == "energy" else 1.0
        pred_flops = 6.0 * float(pred_params) * b * c_len * mult

        # 4. Local residual token decoder + local lm_head (at token rate l_len)
        local_non_emb = sum(p.numel() for p in self.local_layers.parameters())
        local_lm_head = c.vocab_size * c.local_dim
        local_attn = 12.0 * float(c.local_layers) * b * (l_len**2) * float(c.local_dim)
        local_flops = 6.0 * float(local_non_emb + local_lm_head) * b * l_len + local_attn

        return ae_flops + core_flops + pred_flops + local_flops

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Strictly causal chunk-rate JEPA + exact residual token prediction in one forward pass.

        Causality alignment (zero future leakage!):
          - Chunks c_0 .. c_{C-1} encode tokens [0..K-1], [K..2K-1], ...
          - Core backbone runs causally on c_0 .. c_{C-2}, outputting plan states u_0 .. u_{C-2}
            where u_j sees ONLY chunks 0..j (tokens 0..(j+1)K - 1).
          - JEPA head predicts next chunk latent c_{j+1} from u_j.
          - Residual local decoder predicts exact tokens in chunks 1..C-1 (i.e. positions K..C*K-1)
            conditioned on the causal plan u_j (broadcast across the K slots of chunk j+1) PLUS
            previous raw tokens x_{t-1} via causal local attention!
        """
        b, t = input_ids.shape
        k = self.cfg.chunk_size
        n_c = t // k
        if n_c < 2:
            raise ValueError(f"Sequence length {t} must hold at least 2 chunks of size {k}")

        trimmed_ids = input_ids[:, : n_c * k]
        chunks = trimmed_ids.view(b, n_c, k)

        # 1. Encode chunks into target latent space
        with torch.set_grad_enabled(any(p.requires_grad for p in self.chunk_ae.parameters())):
            c_latents = self.chunk_ae.encode_chunks(chunks)  # (B, C, dc)

        c_in = c_latents[:, :-1, :]  # (B, C-1, dc): chunks 0 .. C-2
        c_tgt = c_latents[:, 1:, :].detach()  # (B, C-1, dc): target chunks 1 .. C-1

        # 2. Core Semantic Backbone at chunk rate (sequence length = C - 1 = L/K - 1!)
        # Residual trainable semantic chunk encoder + frozen lossless chunk latent
        in_tok_emb = self.local_embed(chunks[:, :-1, :]).reshape(b, n_c - 1, k * self.cfg.local_dim)
        x_core = self.chunk_in_proj(c_in) + self.chunk_sem_enc(in_tok_emb)
        c_len = x_core.shape[1]
        cos_c, sin_c = _build_rope_cache(
            c_len, self.cfg.core_dim // self.cfg.core_heads, self.cfg.rope_theta, x_core.device, x_core.dtype
        )
        h_core_mid = x_core
        mid_idx = max(1, (2 * len(self.core_layers)) // 3)
        for idx, blk in enumerate(self.core_layers, start=1):
            x_core = blk(x_core, cos_c, sin_c)
            if idx == mid_idx:
                h_core_mid = x_core
        h_core_pre_norm = x_core  # Pre-RMSNorm backbone state (safe for SACReg!)
        u_core = self.core_norm(x_core)  # (B, C-1, core_dim)

        # 3. Distributional Next-Chunk JEPA Loss + SADL + VISReg/SACReg (exact FP32)
        with torch.autocast(device_type=u_core.device.type, enabled=False):
            z_ctx = self.core_to_chunk_ctx(u_core.float()).reshape(-1, self.cfg.chunk_dim)  # (N, dc)
            z_tgt = c_tgt.float().reshape(-1, self.cfg.chunk_dim)  # (N, dc)
            u_flat = h_core_pre_norm.float().reshape(-1, self.cfg.core_dim)
            h_mid_flat = h_core_mid.float().reshape(-1, self.cfg.core_dim)

            obj = self.cfg.chunk_objective
            if obj == "mse":
                z_pred = self.chunk_predictor(z_ctx)
                jepa_loss = mse_jepa_loss(z_pred, z_tgt)
            elif obj == "cosine":
                z_pred = self.chunk_predictor(z_ctx)
                jepa_loss = cosine_jepa_loss(z_pred, z_tgt)
            elif obj == "infonce":
                z_pred = self.chunk_predictor(z_ctx)
                jepa_loss = infonce_jepa_loss(z_pred, z_tgt, temp=0.07, max_pairs=512, symmetric=True)
            elif obj == "mop":
                heads = self.chunk_predictor(z_ctx).view(-1, self.cfg.mop_heads, self.cfg.chunk_dim)
                jepa_loss, z_pred = mop_wta_loss(heads, z_tgt)
            elif obj == "energy":
                m = self.cfg.energy_samples
                n = z_ctx.shape[0]
                eps = torch.randn((n, m, self.noise_dim), device=z_ctx.device, dtype=z_ctx.dtype)
                samples = self.chunk_predictor(torch.cat([z_ctx.unsqueeze(1).expand(n, m, -1), eps], dim=-1))
                jepa_loss = energy_score_loss(samples, z_tgt)
                z_pred = samples[:, 0, :]
            elif obj == "flow":
                def _vel(xt: torch.Tensor, t_s: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
                    return self.chunk_predictor(torch.cat([xt, cond, t_s], dim=-1)).float()

                jepa_loss, z_pred = flow_matching_loss(_vel, z_ctx, z_tgt)
            else:
                raise ValueError(f"Unsupported chunk_objective: {obj}")

            # Apply SACReg strictly on pre-RMSNorm core states h_mid_flat + unnormalized z_ctx
            # (NEVER on unit-sphere Flow z_pred which has per-dim std=1/sqrt(D) and fights target_var=1.0!)
            if self.cfg.use_sacreg:
                reg_loss = sacreg_loss(h_mid_flat) + 0.25 * sacreg_loss(z_ctx)
            else:
                reg_loss = 0.5 * (
                    visreg_loss(z_ctx, num_slices=self.cfg.num_slices)
                    + visreg_loss(z_pred, num_slices=self.cfg.num_slices)
                )
            sadl_l = sadl_loss(u_flat, z_ctx)

        # 4. Tiny Residual Local Token Decoder predicting tokens K .. C*K-1
        # At position pos in [K-1 .. C*K-2], target token is trimmed_ids[:, pos + 1], which belongs to
        # chunk j+1 = (pos + 1) // K, conditioned STRICTLY on causal core plan u_j (seeing <= chunk j)!
        local_in_ids = trimmed_ids[:, k - 1 : -1]  # length (C-1)*K: last token of chunk j .. token K-2 of chunk j+1
        local_targets = trimmed_ids[:, k:]  # length (C-1)*K: all tokens of chunks 1 .. C-1
        l_len = local_in_ids.shape[1]

        # Per-slot plan unpacking: each of the K slots in chunk j+1 receives its own slot-specific plan!
        plan_in = self.plan_cond_proj(u_core).view(b, c_len, k, self.cfg.local_dim)
        plan_tokens = (plan_in + self.local_slot_emb.unsqueeze(1)).reshape(b, l_len, self.cfg.local_dim)
        x_loc = self.local_embed(local_in_ids) + plan_tokens

        cos_l, sin_l = _build_rope_cache(
            l_len, self.cfg.local_dim // self.cfg.local_heads, self.cfg.rope_theta, x_loc.device, x_loc.dtype
        )
        for blk in self.local_layers:
            x_loc = blk(x_loc, cos_l, sin_l)
        # Residual plan skip straight into final local norm so deep semantic plan reaches logits cleanly
        plan_skip = self.plan_out_proj(u_core).view(b, c_len, k, self.cfg.local_dim).reshape(b, l_len, self.cfg.local_dim)
        logits = self.local_lm_head(self.local_norm(x_loc + plan_skip))

        ntp_loss = F.cross_entropy(logits.reshape(-1, self.cfg.vocab_size).float(), local_targets.reshape(-1))
        total_loss = (
            self.cfg.lambda_ntp * ntp_loss
            + self.cfg.lambda_jepa * jepa_loss
            + self.cfg.lambda_reg * reg_loss
            + self.cfg.lambda_sadl * sadl_l
        )

        return {
            "loss": total_loss,
            "ntp_loss": ntp_loss,
            "jepa_loss": jepa_loss,
            "reg_loss": reg_loss,
            "sadl_loss": sadl_l,
            "logits": logits,
            "u_core": h_mid_flat.detach(),
            "z_ctx": z_ctx.detach(),
            "z_pred": z_pred.detach(),
            "z_tgt": z_tgt.detach(),
        }
