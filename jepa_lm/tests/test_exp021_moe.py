"""Unit tests for OLMoE layer-streaming, FWHT Hadamard exactness, TQ1_0 packing, and EXP-021 JEPA critic."""

import torch

from jepa_lm.exp021_moe_ternary import CrossDepthJepaCritic, fit_teacher_jepa_critic
from jepa_lm.olmoe import (
    OlmoeConfig,
    OlmoeForCausalLM,
    OlmoeSparseMoeBlock,
    fwht_last_dim,
    pack_tq1_group_tensor,
    ste_ternary_group,
    unpack_tq1_group_tensor,
)


def test_fwht_exact_involution_and_moe_rotation_invariance():
    torch.manual_seed(0)
    x = torch.randn(4, 16, 64)
    assert torch.allclose(fwht_last_dim(fwht_last_dim(x)), x, atol=1e-5)

    cfg = OlmoeConfig.tiny_debug()
    moe = OlmoeSparseMoeBlock(cfg, group_size=32).eval()
    with torch.no_grad():
        nn_init = 0.05
        moe.gate_w.normal_(0.0, nn_init)
        moe.up_w.normal_(0.0, nn_init)
        moe.down_w.normal_(0.0, nn_init)
        y_before, r_before = moe(x)
        moe.enable_hadamard_inplace()
        y_after, r_after = moe(x)

    assert torch.allclose(r_before, r_after, atol=1e-5)
    assert torch.allclose(y_before, y_after, atol=1e-4), f"Max diff: {(y_before - y_after).abs().max()}"


def test_tq1_group_pack_unpack_exact_and_ste_backward():
    torch.manual_seed(1)
    w = torch.randn(8, 64, 64, requires_grad=True)
    alpha = torch.full((8, 64, 2, 1), 0.5, requires_grad=True)
    wq = ste_ternary_group(w, group_size=32, scale_override=alpha)
    wq.sum().backward()
    assert w.grad is not None and torch.allclose(w.grad, torch.ones_like(w), atol=1e-5)
    # Verify exact analytical scale gradient: d(sum(alpha * q)) / d(alpha) == sum(q)
    expected_q = torch.clamp(torch.round(w.detach().reshape(8, 64, 2, 32) / 0.5), -1.0, 1.0)
    assert alpha.grad is not None and torch.allclose(alpha.grad, expected_q.sum(dim=-1, keepdim=True), atol=1e-4)

    entry = pack_tq1_group_tensor(w.detach(), group_size=32, scale_override=alpha.detach())
    rec = unpack_tq1_group_tensor(entry)
    # Match fp16-scale dequantization within fp16 rounding
    assert (wq.detach() - rec).abs().max().item() < 1e-3
    # Verify compression density (< 2.2 bpw even at tiny group_size=32; 1.6875 bpw at group_size=256)
    w_big = torch.randn(4, 1024, 2048)
    e_big = pack_tq1_group_tensor(w_big, group_size=256)
    bpw = (e_big["packed_bytes"] * 8.0) / w_big.numel()
    assert abs(bpw - 1.6875) < 1e-6


def test_olmoe_forward_and_crossdepth_jepa_critic():
    torch.manual_seed(2)
    cfg = OlmoeConfig.tiny_debug(vocab_size=128)
    m = OlmoeForCausalLM(cfg, group_size=32)
    for lyr in m.layers:
        with torch.no_grad():
            lyr.mlp.gate_w.normal_(0.0, 0.02)
            lyr.mlp.up_w.normal_(0.0, 0.02)
            lyr.mlp.down_w.normal_(0.0, 0.02)
    ids = torch.randint(0, 128, (2, 24))
    out = m(ids, labels=ids)
    assert torch.isfinite(out.ntp_loss)
    info = m.moe_size_breakdown()
    assert info["compression_vs_bf16_mixed"] > 2.0

    # Verify Cross-Depth JEPA critic fits cleanly and backprops gradients into layer hidden states
    h_l = torch.randn(8, 24, cfg.hidden_size)
    h_f = torch.randn(8, 24, cfg.hidden_size)
    critic = fit_teacher_jepa_critic(h_l, h_f, device=torch.device("cpu"), proj_dim=32, steps=5, batch_size=4)
    h_q = h_l[:2].clone().requires_grad_(True)
    loss = critic.infonce_loss(h_q, h_f[:2], max_samples=64)
    loss.backward()
    assert h_q.grad is not None and torch.isfinite(h_q.grad).all()


def test_freeze_ternary_and_tq1_already_ternary_unpack_parity():
    torch.manual_seed(3)
    cfg = OlmoeConfig.tiny_debug()
    moe = OlmoeSparseMoeBlock(cfg, group_size=32)
    with torch.no_grad():
        moe.gate_w.normal_(0.0, 0.05)
        moe.up_w.normal_(0.0, 0.05)
        moe.down_w.normal_(0.0, 0.05)
    moe.enable_hadamard_inplace()
    moe.init_ternary_scales()
    moe.freeze_ternary_weights_()
    for tensor in (moe.gate_w, moe.up_w, moe.down_w):
        entry = pack_tq1_group_tensor(tensor, group_size=32, already_ternary=True)
        rec = unpack_tq1_group_tensor(entry)
        assert (tensor.float() - rec).abs().max().item() < 1e-3
