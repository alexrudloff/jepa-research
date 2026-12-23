"""Pure-PyTorch Qwen2.5 causal LM with exact weight parity, batched KV cache, and step hidden-state extraction.

Supports shared-prefix KV branching so a plug-in LR-JEPA world model can propose B candidate step prefixes
(e.g., 12 tokens) in parallel, score imagined latent trajectories in ~0.2 ms, and continue ONLY the winning
branch without recomputing prompt or prefix KV states.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open


@dataclass
class Qwen2Config:
    vocab_size: int = 151936
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_json(cls, path: str | Path) -> "Qwen2Config":
        raw = json.loads(Path(path).read_text())
        return cls(
            vocab_size=int(raw.get("vocab_size", 151936)),
            hidden_size=int(raw.get("hidden_size", 1536)),
            intermediate_size=int(raw.get("intermediate_size", 8960)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 28)),
            num_attention_heads=int(raw.get("num_attention_heads", 12)),
            num_key_value_heads=int(raw.get("num_key_value_heads", 2)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float(raw.get("rope_theta", 1000000.0)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 32768)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
        )

    @classmethod
    def tiny_debug(cls, vocab_size: int = 256) -> "Qwen2Config":
        return cls(
            vocab_size=vocab_size,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            max_position_embeddings=512,
            tie_word_embeddings=True,
        )


class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight.to(x.dtype)


def _rope_cos_sin(
    positions: torch.Tensor,
    head_dim: int,
    theta: float,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    # positions: (T,) or (B, T)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim))
    if positions.ndim == 1:
        freqs = torch.outer(positions.float(), inv_freq)  # (T, D/2)
        emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]  # (1, 1, T, D)
    else:
        freqs = positions.float().unsqueeze(-1) * inv_freq[None, None, :]  # (B, T, D/2)
        emb = torch.cat((freqs, freqs), dim=-1).unsqueeze(1)  # (B, 1, T, D)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    def _rot(t: torch.Tensor) -> torch.Tensor:
        d = t.shape[-1] // 2
        return torch.cat((-t[..., d:], t[..., :d]), dim=-1)

    return (q * cos) + (_rot(q) * sin), (k * cos) + (_rot(k) * sin)


class Qwen2Attention(nn.Module):
    def __init__(self, cfg: Qwen2Config) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_groups = self.num_heads // self.num_kv_heads
        # Qwen2 uses bias=True on q/k/v and bias=False on o_proj!
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v)

        if self.num_groups > 1:
            k_rep = k.repeat_interleave(self.num_groups, dim=1)
            v_rep = v.repeat_interleave(self.num_groups, dim=1)
        else:
            k_rep, v_rep = k, v

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=attn_mask)
        elif past_kv is not None and seq_len == 1:
            out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=False)
        elif past_kv is not None and seq_len > 1:
            # Explicit causal mask for multi-token prefill/extension with past_kv
            past_len = past_kv[0].shape[2]
            tot_len = past_len + seq_len
            q_pos = torch.arange(past_len, tot_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(0, tot_len, device=x.device).unsqueeze(0)
            causal = k_pos <= q_pos
            out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=causal)
        else:
            out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out), new_kv


class Qwen2MLP(nn.Module):
    def __init__(self, cfg: Qwen2Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen2DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen2Config) -> None:
        super().__init__()
        self.input_layernorm = Qwen2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Qwen2Attention(cfg)
        self.post_attention_layernorm = Qwen2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = Qwen2MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_kv = self.self_attn(self.input_layernorm(x), cos, sin, past_kv=past_kv, attn_mask=attn_mask)
        h = x + attn_out
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out, new_kv


KVCache = list[tuple[torch.Tensor, torch.Tensor]]


def repeat_kv_cache(kv: KVCache, repeats: int) -> KVCache:
    """Clone/repeat a batch-1 KV cache into batch=repeats for parallel multi-branch decoding."""
    return [(k.repeat(repeats, 1, 1, 1), v.repeat(repeats, 1, 1, 1)) for k, v in kv]


def select_kv_cache_branch(kv: KVCache, branch_idx: int, trim_len: int | None = None) -> KVCache:
    """Slice a single winning branch from a batched KV cache (optionally trimming trailing padding)."""
    if trim_len is None:
        return [(k[branch_idx : branch_idx + 1].contiguous(), v[branch_idx : branch_idx + 1].contiguous()) for k, v in kv]
    return [
        (k[branch_idx : branch_idx + 1, :, :trim_len, :].contiguous(), v[branch_idx : branch_idx + 1, :, :trim_len, :].contiguous())
        for k, v in kv
    ]


class Qwen2ForCausalLM(nn.Module):
    def __init__(self, cfg: Qwen2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Qwen2DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = Qwen2RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @classmethod
    def from_snapshot(cls, snapshot_dir: str | Path, dtype: torch.dtype = torch.bfloat16) -> "Qwen2ForCausalLM":
        snap = Path(snapshot_dir)
        cfg = Qwen2Config.from_json(snap / "config.json")
        model = cls(cfg).to(dtype=dtype)

        index_file = snap / "model.safetensors.index.json"
        if index_file.exists():
            wmap = json.loads(index_file.read_text())["weight_map"]
            files = sorted(set(wmap.values()))
        else:
            files = ["model.safetensors"]

        tensors: dict[str, torch.Tensor] = {}
        for fn in files:
            with safe_open(str(snap / fn), framework="pt", device="cpu") as fh:
                for k in fh.keys():
                    tensors[k] = fh.get_tensor(k)

        with torch.no_grad():
            model.embed_tokens.weight.copy_(tensors["model.embed_tokens.weight"].to(dtype))
            model.norm.weight.copy_(tensors["model.norm.weight"].to(dtype))
            if not cfg.tie_word_embeddings and "lm_head.weight" in tensors:
                model.lm_head.weight.copy_(tensors["lm_head.weight"].to(dtype))
            for i, lyr in enumerate(model.layers):
                p = f"model.layers.{i}."
                lyr.input_layernorm.weight.copy_(tensors[p + "input_layernorm.weight"].to(dtype))
                lyr.post_attention_layernorm.weight.copy_(tensors[p + "post_attention_layernorm.weight"].to(dtype))
                for proj in ("q_proj", "k_proj", "v_proj"):
                    mod = getattr(lyr.self_attn, proj)
                    mod.weight.copy_(tensors[f"{p}self_attn.{proj}.weight"].to(dtype))
                    mod.bias.copy_(tensors[f"{p}self_attn.{proj}.bias"].to(dtype))
                lyr.self_attn.o_proj.weight.copy_(tensors[p + "self_attn.o_proj.weight"].to(dtype))
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    getattr(lyr.mlp, proj).weight.copy_(tensors[f"{p}mlp.{proj}.weight"].to(dtype))
        return model

    def forward_cached(
        self,
        input_ids: torch.Tensor,
        past_kv: KVCache | None = None,
        return_hidden: bool = False,
        only_last_logits: bool = True,
        positions: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        bsz, seq_len = input_ids.shape
        past_len = past_kv[0][0].shape[2] if past_kv is not None else 0
        if positions is None:
            positions = torch.arange(past_len, past_len + seq_len, device=input_ids.device)
        x = self.embed_tokens(input_ids)
        cos, sin = _rope_cos_sin(positions, self.cfg.head_dim, self.cfg.rope_theta, x.dtype)

        new_kv: KVCache = []
        for i, layer in enumerate(self.layers):
            pkv = past_kv[i] if past_kv is not None else None
            x, lkv = layer(x, cos, sin, past_kv=pkv, attn_mask=attn_mask)
            new_kv.append(lkv)

        h_norm = self.norm(x)
        if only_last_logits:
            logits = self.lm_head(h_norm[:, -1:, :])
        else:
            logits = self.lm_head(h_norm)
        return SimpleNamespace(
            logits=logits,
            past_kv=new_kv,
            hidden=h_norm if return_hidden else None,
        )

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None) -> SimpleNamespace:
        out = self.forward_cached(input_ids, past_kv=None, return_hidden=True, only_last_logits=False)
        ntp_loss = None
        if labels is not None:
            sl = out.logits[:, :-1, :].contiguous().float()
            st = labels[:, 1:].contiguous()
            ntp_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), st.view(-1))
        return SimpleNamespace(logits=out.logits, hidden=out.hidden, ntp_loss=ntp_loss, loss=ntp_loss)


def sample_next_token(
    logits: torch.Tensor,  # (B, V)
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
) -> torch.Tensor:
    """Greedy (if temperature <= 0) or top-k/top-p nucleus sampling returning (B, 1) token IDs."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    scaled = logits.float() / float(temperature)
    if top_k > 0 and top_k < scaled.shape[-1]:
        vals, _ = torch.topk(scaled, top_k, dim=-1)
        thresh = vals[:, -1:]
        scaled = torch.where(scaled < thresh, torch.full_like(scaled, float("-inf")), scaled)
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        mask = (cum_p - sorted_p) > top_p
        sorted_p = torch.where(mask, torch.zeros_like(sorted_p), sorted_p)
        sorted_p = sorted_p / sorted_p.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        sampled_pos = torch.multinomial(sorted_p, num_samples=1)
        return sorted_idx.gather(-1, sampled_pos)
    return torch.multinomial(probs, num_samples=1)
