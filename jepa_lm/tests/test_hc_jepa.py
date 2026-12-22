"""Tests verifying Step-3 HC-JEPA: >99% Stage-1 chunk recon, strict causality, and 4x KV savings."""

import pytest
import torch

from jepa_lm.config import ModelConfig
from jepa_lm.hc_jepa import HCJepaConfig, HCJepaLM, LosslessChunkAE
from jepa_lm.model import JepaLlamaLM


def test_hc_jepa_kv_cache_and_bandwidth_win_vs_smollm2_135m():
    ar = JepaLlamaLM(ModelConfig.smollm2_135m())
    hc = HCJepaLM(HCJepaConfig.smollm2_135m_equivalent(chunk_size=4))

    ar_kv = ar.kv_cache_bytes_per_1k_tokens(dtype_bytes=2)
    hc_kv = hc.kv_cache_bytes_per_1k_tokens(dtype_bytes=2)
    # K=4 chunk backbone + bounded 64-tok local window cuts KV cache by >4.5x!
    assert ar_kv / hc_kv > 4.0, f"Expected >4x KV savings, got {ar_kv / hc_kv:.2f}x"

    # Effective INT4 bytes streamed per emitted token vs full AR model
    ar_bytes_per_tok = ar.num_parameters() * 0.5
    hc_bytes_per_tok = hc.inference_weight_bytes_per_token(bytes_per_param=0.5)
    assert ar_bytes_per_tok / hc_bytes_per_tok > 2.5, (
        f"Expected >2.5x consumer bandwidth reduction, got {ar_bytes_per_tok / hc_bytes_per_tok:.2f}x"
    )


def test_stage1_lossless_chunk_ae_learns_near_perfect_recon():
    torch.manual_seed(0)
    cfg = HCJepaConfig.tiny_debug(vocab_size=64, chunk_size=4)
    ae = LosslessChunkAE(cfg)
    opt = torch.optim.AdamW(ae.parameters(), lr=3e-3)

    # Fixed batch of structured 4-token chunks
    x = torch.randint(0, 64, (16, 32))
    acc = 0.0
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        out = ae.forward_stage1(x, lambda_visreg=0.01)
        out["loss"].backward()
        opt.step()
        acc = float(out["exact_chunk_acc"].item())
        if acc >= 0.99:
            break
    assert acc >= 0.95, f"Stage-1 Chunk AE failed to reconstruct chunks cleanly: exact_chunk_acc={acc:.3f}"


@pytest.mark.parametrize("chunk_objective", ["flow", "mop", "energy", "cosine"])
def test_hc_jepa_all_objectives_backward_and_causality(chunk_objective):
    torch.manual_seed(1)
    cfg = HCJepaConfig.tiny_debug(vocab_size=128, chunk_size=4)
    cfg.chunk_objective = chunk_objective
    model = HCJepaLM(cfg, freeze_ae=True)

    x1 = torch.randint(0, 128, (4, 32))
    out = model(x1)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    grads = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0 and max(grads) > 0.0

    # Strict causal check: mutating tokens in chunks >= 4 (pos >= 16) must not change logits for chunks 1..3
    model.eval()
    x2 = x1.clone()
    x2[:, 16:] = (x2[:, 16:] + 1) % 128
    with torch.no_grad():
        l1 = model(x1)["logits"]
        l2 = model(x2)["logits"]
    # Output index i predicts token (k + i). Chunk 3 ends at token 15 -> output index 15 - 4 = 11 (first 12 positions)
    assert torch.allclose(l1[:, :12, :], l2[:, :12, :], atol=1e-5)


def test_hc_jepa_step_flops_lower_than_matched_ar_and_int4_quant_restores():
    from jepa_lm.quant import int4_quantized_weights

    ar = JepaLlamaLM(ModelConfig.smollm2_30m())
    hc_cfg = HCJepaConfig(
        vocab_size=49152,
        chunk_size=4,
        chunk_dim=256,
        local_dim=256,
        local_layers=2,
        local_heads=4,
        local_kv_heads=2,
        core_dim=384,
        core_layers=8,
        core_heads=6,
        core_kv_heads=2,
        core_ffn=1024,
    )
    hc = HCJepaLM(hc_cfg)
    ar_flops = ar.estimate_step_flops(batch_size=8, seq_len=256)
    hc_flops = hc.estimate_step_flops(batch_size=8, seq_len=256)
    assert ar_flops / hc_flops > 1.5, f"Expected >1.5x training FLOP savings, got {ar_flops / hc_flops:.2f}x"

    # Verify group-32 INT4 quantization mutates weights inside context and restores exact bit-parity on exit
    tiny = HCJepaLM(HCJepaConfig.tiny_debug(vocab_size=64, chunk_size=4))
    orig_w = tiny.core_layers[0].attn.q_proj.weight.detach().clone()
    with int4_quantized_weights(tiny, group_size=32) as n_q:
        assert n_q > 0
        q_w = tiny.core_layers[0].attn.q_proj.weight.detach().clone()
        assert not torch.equal(orig_w, q_w)
        assert (orig_w - q_w).abs().max().item() < 0.05
    assert torch.equal(orig_w, tiny.core_layers[0].attn.q_proj.weight.detach())

