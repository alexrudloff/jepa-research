"""Direct safetensors + tokenizers loader mapping HuggingFaceTB/SmolLM2-135M into JepaLlamaLM.

Avoids legacy transformers version mismatches and guarantees exact architectural parity
between the reference SmolLM2-135M weights and our PyTorch clones.
"""

from __future__ import annotations

from typing import Any

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.model import JepaLlamaLM


def _fetch(repo_id: str, filename: str) -> str:
    try:
        return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
    except Exception:
        return hf_hub_download(repo_id=repo_id, filename=filename)


def load_smollm2_135m(
    repo_id: str = "HuggingFaceTB/SmolLM2-135M",
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[JepaLlamaLM, Tokenizer]:
    """Download and load official SmolLM2-135M safetensors directly into JepaLlamaLM."""
    weights_path = _fetch(repo_id=repo_id, filename="model.safetensors")
    tok_path = _fetch(repo_id=repo_id, filename="tokenizer.json")
    tokenizer = Tokenizer.from_file(tok_path)

    hf_sd: dict[str, torch.Tensor] = load_file(weights_path, device="cpu")
    model = JepaLlamaLM(ModelConfig.smollm2_135m(), JepaConfig(objective="none"))

    # Remap HuggingFace LlamaForCausalLM keys -> JepaLlamaLM keys
    mapped: dict[str, torch.Tensor] = {
        "embed_tokens.weight": hf_sd["model.embed_tokens.weight"],
        "norm.weight": hf_sd["model.norm.weight"],
        "lm_head.weight": hf_sd.get("lm_head.weight", hf_sd["model.embed_tokens.weight"]),
    }
    for i in range(model.model_cfg.num_hidden_layers):
        src = f"model.layers.{i}"
        dst = f"layers.{i}"
        mapped[f"{dst}.attn_norm.weight"] = hf_sd[f"{src}.input_layernorm.weight"]
        mapped[f"{dst}.mlp_norm.weight"] = hf_sd[f"{src}.post_attention_layernorm.weight"]
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mapped[f"{dst}.attn.{proj}.weight"] = hf_sd[f"{src}.self_attn.{proj}.weight"]
        for proj in ("gate_proj", "up_proj", "down_proj"):
            mapped[f"{dst}.mlp.{proj}.weight"] = hf_sd[f"{src}.mlp.{proj}.weight"]

    missing, unexpected = model.load_state_dict(mapped, strict=True)
    assert not missing and not unexpected, f"State dict mismatch: missing={missing}, unexpected={unexpected}"
    model = model.to(device=device, dtype=dtype).eval()
    return model, tokenizer


def encode_text(tokenizer: Any, text: str) -> list[int]:
    """Unified encode helper working for both `tokenizers.Tokenizer` and HF `AutoTokenizer`."""
    out = tokenizer.encode(text)
    return list(out.ids) if hasattr(out, "ids") else list(out)
