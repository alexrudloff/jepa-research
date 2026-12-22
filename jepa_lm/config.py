"""Model and JEPA objective configurations matching HuggingFaceTB/SmolLM2-135M."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

JepaObjective = Literal["none", "mse", "cosine", "mop", "energy", "flow", "salt"]
JepaRegularizer = Literal["none", "sigreg", "visreg", "sadl", "sadl_visreg", "sacreg"]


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
    # Dimension of predictor/projector space (None -> model hidden_size)
    proj_dim: int | None = None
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
