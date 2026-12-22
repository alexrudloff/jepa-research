"""Model and JEPA objective configurations matching HuggingFaceTB/SmolLM2-135M."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

JepaObjective = Literal["none", "mse", "cosine", "infonce", "mop", "energy", "flow", "salt"]
JepaRegularizer = Literal["none", "sigreg", "visreg", "sadl", "sadl_visreg", "sacreg"]
JepaTargetMode = Literal["mid_chunk", "last_chunk", "delta_h", "future_embed", "future_embed_beyond"]


@dataclass
class ModelConfig:
    """Llama-style GQA + RoPE + SwiGLU causal Transformer config."""

    vocab_size: int = 49152
    hidden_size: int = 576
    num_hidden_layers: int = 30
    num_attention_heads: int = 9
    num_key_value_heads: int = 3
    intermediate_size: int = 1536
    max_position_embeddings: int = 8192
    rope_theta: float = 100000.0
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = True
    dropout: float = 0.0
    # Optional native low-bit quantization-aware training (BitNet b1.58: "ternary_a8" or "ternary_a4")
    quant_mode: Literal["none", "ternary_a8", "ternary_a4"] = "none"
    # Optional KV-cache compression: Low-Rank Latent KV (DeepSeek-MLA style; 0 = standard GQA)
    kv_latent_dim: int = 0
    # Optional Hybrid Sliding-Window Attention (0 = full global causal on all layers; >0 caps local KV at W tokens)
    sliding_window: int = 0
    # When sliding_window > 0, every Nth layer (plus final layer) remains full global attention (default 3:1 local:global)
    global_layer_every: int = 4
    # Optional JEPA-MTP self-speculative multi-token draft heads (0 = off; 3 = draft t+2,t+3,t+4 -> verify 4 tok/pass!)
    mtp_steps: int = 0
    lambda_mtp: float = 0.2
    # Subsample MTP 49K-vocab lm_head loss every S positions (random phase each step) to keep train FLOP overhead tiny!
    mtp_train_stride: int = 8

    def is_global_layer(self, layer_idx_1based: int) -> bool:
        if self.sliding_window <= 0:
            return True
        if self.global_layer_every <= 1:
            return True
        return (layer_idx_1based % self.global_layer_every == 0) or (layer_idx_1based == self.num_hidden_layers)

    @property
    def head_dim(self) -> int:
        assert self.hidden_size % self.num_attention_heads == 0
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def smollm2_135m(cls) -> ModelConfig:
        """Exact HuggingFaceTB/SmolLM2-135M architecture (~134.5M params)."""
        return cls(
            vocab_size=49152,
            hidden_size=576,
            num_hidden_layers=30,
            num_attention_heads=9,
            num_key_value_heads=3,
            intermediate_size=1536,
            max_position_embeddings=8192,
            rope_theta=100000.0,
            rms_norm_eps=1e-5,
            tie_word_embeddings=True,
        )

    @classmethod
    def smollm2_30m(cls) -> ModelConfig:
        """Fast Step-2 bake-off scale (~31.5M params, same 3:1 GQA head_dim=64 ratio)."""
        return cls(
            vocab_size=49152,
            hidden_size=384,
            num_hidden_layers=8,
            num_attention_heads=6,
            num_key_value_heads=2,
            intermediate_size=1024,
            max_position_embeddings=2048,
            rope_theta=100000.0,
            rms_norm_eps=1e-5,
            tie_word_embeddings=True,
        )

    @classmethod
    def tiny_debug(cls, vocab_size: int = 1024) -> ModelConfig:
        """Sub-2M debug config for instant CPU unit tests and smoke runs."""
        return cls(
            vocab_size=vocab_size,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=384,
            max_position_embeddings=512,
            rope_theta=10000.0,
            rms_norm_eps=1e-5,
            tie_word_embeddings=True,
        )


@dataclass
class JepaConfig:
    """Single-pass mid-layer JEPA objective & anti-collapse configuration."""

    objective: JepaObjective = "none"
    regularizer: JepaRegularizer = "none"
    # Layer index (1-indexed) to attach mid-layer JEPA head; None -> ~2/3 depth (never final layer)
    jepa_layer: int | None = None
    # Chunk horizon K: predict mean latent of next K tokens from current chunk boundary
    chunk_size: int = 4
    # Dimension of predictor/projector space (None -> round(hidden_size * proj_dim_mult))
    proj_dim: int | None = None
    proj_dim_mult: float = 1.0
    # Target construction mode:
    # - mid_chunk: mean(h_mid[t+1..t+K])
    # - last_chunk: Cross-Depth Semantic JEPA -> mid-layer predicts detached final-layer mean(h_last[t+1..t+K])!
    # - delta_h: mean(h_mid[t+1..t+K]) - h_mid[t] (kills identity-copy shortcut)
    # - future_embed: fixed order-preserving VSA binding of pure future token embeddings t+1..t+K
    # - future_embed_beyond: fixed order-preserving VSA binding of strictly beyond-NTP embeddings t+2..t+K+1
    target_mode: JepaTargetMode = "mid_chunk"
    # Curriculum warmup fraction for lambda_jepa (0.0 -> full lambda_jepa over first frac of steps)
    jepa_warmup_frac: float = 0.0
    # Multi-Timescale Cross-Depth JEPA Pyramid: optional tuple of (layer_frac, chunk_size) taps
    # e.g. ((0.375, 2), (0.625, 4), (0.75, 8)) predicts K=2,4,8 future L_last semantics from early/mid/deep layers!
    pyramid_taps: tuple[tuple[float, int], ...] = ()
    # Apply pre-RMSNorm SACReg across ALL Transformer layers (eliminates outliers everywhere for W4A4/1.58-bit!)
    sacreg_all_layers: bool = False
    # Dense sliding-window lookahead (supervise all T-K positions instead of only chunk boundaries)
    dense_lookahead: bool = False
    # Predictive-residual foresight skip: inject strictly-causal JEPA future prediction back into backbone
    use_foresight_skip: bool = False
    # Objective weights
    lambda_ntp: float = 1.0
    lambda_jepa: float = 0.5
    lambda_reg: float = 0.05
    lambda_sadl: float = 0.1
    # MoP-JEPA (arXiv:2607.05238)
    mop_heads: int = 4
    mop_balance_weight: float = 0.05
    # CALM Energy Score (arXiv:2510.27688)
    energy_samples: int = 4
    energy_beta: float = 1.0
    # Flow-JEPA (arXiv:2608.29029)
    flow_hidden_mult: int = 2
    # Local boundary-aware mid-layer STP (arXiv:2602.22617 fix)
    use_local_stp: bool = False
    lambda_stp: float = 0.05
    stp_window: int = 8
    # Regularizer sampling
    num_slices: int = 128

    def resolve_layer(self, num_layers: int) -> int:
        if self.jepa_layer is not None:
            return max(1, min(self.jepa_layer, num_layers - 1)) if num_layers > 1 else 1
        return max(1, (2 * num_layers) // 3)
