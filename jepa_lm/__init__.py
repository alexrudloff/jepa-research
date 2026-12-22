"""jepa_lm: Radically efficient PyTorch Text-JEPA models, losses, and SmolLM2-135M clone suite."""

from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.model import JepaLlamaLM

__all__ = ["JepaConfig", "ModelConfig", "JepaLlamaLM"]
