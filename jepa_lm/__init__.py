"""jepa_lm: Radically efficient PyTorch & MLX Text-JEPA / Reasoning-Core models and benchmarks."""

from jepa_lm.config import JepaConfig, ModelConfig

__all__ = ["JepaConfig", "ModelConfig"]

try:
    from jepa_lm.model import JepaLlamaLM

    __all__.append("JepaLlamaLM")
except ImportError:
    pass
