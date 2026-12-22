"""End-to-end PyTorch verification tests for jepa_lm models, losses, causality, and IsoFLOP bake-off."""

import pytest
import torch

from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.model import JepaLlamaLM
from jepa_lm.train_bakeoff import BAKEOFF_VARIANTS, run_bakeoff


def test_smollm2_exact_param_counts_and_kv_cache():
    m135 = JepaLlamaLM(ModelConfig.smollm2_135m(), JepaConfig(objective="none"))
    n_params = m135.num_parameters()
    assert 134_000_000 < n_params < 135_500_000, f"Expected ~134.5M SmolLM2-135M params, got {n_params:,}"
    # 2 * 30 layers * 3 kv_heads * 64 head_dim * 1000 * 2 bytes = 23,040,000 bytes (~21.97 MB / 1K tok)
    assert abs(m135.kv_cache_bytes_per_1k_tokens(2) - 23_040_000.0) < 1.0

    m30 = JepaLlamaLM(ModelConfig.smollm2_30m(), JepaConfig(objective="none"))
    assert 30_000_000 < m30.num_parameters() < 33_000_000


@pytest.mark.parametrize(
    "objective,regularizer,use_stp",
    [
        ("none", "none", False),
        ("mse", "none", False),
        ("cosine", "sigreg", False),
        ("cosine", "sadl", True),
        ("mop", "sadl_visreg", False),
        ("energy", "visreg", False),
        ("flow", "sacreg", False),
    ],
)
def test_all_jepa_objectives_and_regularizers_backward(objective, regularizer, use_stp):
    torch.manual_seed(0)
    cfg = ModelConfig.tiny_debug(vocab_size=256)
    jcfg = JepaConfig(
        objective=objective,
        regularizer=regularizer,
        use_local_stp=use_stp,
        num_slices=32,
        chunk_size=4,
    )
    model = JepaLlamaLM(cfg, jcfg)
    x = torch.randint(0, 256, (4, 32))
    out = model(x, labels=x, return_diagnostics=True)
    assert torch.isfinite(out.loss), f"Non-finite loss for {objective}/{regularizer}"
    out.loss.backward()

    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    assert max(grad_norms) > 0.0


def test_strict_causal_no_future_leakage():
    torch.manual_seed(0)
    cfg = ModelConfig.tiny_debug(vocab_size=128)
    model = JepaLlamaLM(cfg, JepaConfig(objective="mop", regularizer="sadl_visreg")).eval()

    x1 = torch.randint(0, 128, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 1) % 128  # mutate future tokens only

    with torch.no_grad():
        o1 = model(x1, return_diagnostics=True)
        o2 = model(x2, return_diagnostics=True)

    # Past logits [0..7] must be bit-for-bit identical (up to float tolerance)
    assert torch.allclose(o1.logits[:, :8, :], o2.logits[:, :8, :], atol=1e-5)


@pytest.mark.parametrize("objective", ["flow", "mop"])
def test_dense_lookahead_and_foresight_skip_strict_causality_and_backward(objective):
    torch.manual_seed(2)
    cfg = ModelConfig.tiny_debug(vocab_size=128)
    jcfg = JepaConfig(
        objective=objective,
        regularizer="sacreg",
        proj_dim_mult=0.5,
        dense_lookahead=True,
        use_foresight_skip=True,
        lambda_jepa=0.1,
        lambda_reg=0.05,
    )
    model = JepaLlamaLM(cfg, jcfg)
    # Give foresight gate a non-zero value to verify foresight path itself has ZERO future leakage!
    with torch.no_grad():
        model.jepa_head.foresight_gate.fill_(0.5)

    x1 = torch.randint(0, 128, (2, 24))
    out = model(x1, labels=x1, return_diagnostics=True)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert model.jepa_head.foresight_gate.grad is not None

    model.eval()
    x2 = x1.clone()
    x2[:, 12:] = (x2[:, 12:] + 1) % 128
    with torch.no_grad():
        l1 = model(x1).logits
        l2 = model(x2).logits
    assert torch.allclose(l1[:, :12, :], l2[:, :12, :], atol=1e-5)


def test_ar_sacreg_only_ablation_works_without_jepa_head():
    torch.manual_seed(3)
    cfg = ModelConfig.tiny_debug(vocab_size=128)
    model = JepaLlamaLM(cfg, JepaConfig(objective="none", regularizer="sacreg", lambda_reg=0.05))
    assert model.jepa_head is None
    x = torch.randint(0, 128, (4, 32))
    out = model(x, labels=x)
    assert float(out.reg_loss.item()) > 0.0
    assert float(out.jepa_loss.item()) == 0.0
    out.loss.backward()


@pytest.mark.parametrize("target_mode", ["delta_h", "future_embed", "future_embed_beyond"])
def test_pure_future_target_modes_strict_causality_and_snr(target_mode):
    torch.manual_seed(4)
    cfg = ModelConfig.tiny_debug(vocab_size=128)
    jcfg = JepaConfig(
        objective="flow",
        regularizer="sacreg",
        target_mode=target_mode,
        proj_dim_mult=0.5,
        dense_lookahead=True,
        use_foresight_skip=True,
        lambda_jepa=0.05,
        lambda_reg=0.05,
    )
    model = JepaLlamaLM(cfg, jcfg)
    with torch.no_grad():
        model.jepa_head.foresight_gate.fill_(0.4)

    x1 = torch.randint(0, 128, (4, 32))
    out = model(x1, labels=x1, return_diagnostics=True)
    assert torch.isfinite(out.loss)
    # With sqrt(D) SNR scaling in flow_matching_loss, initial velocity MSE should be O(1.0), not collapsed 0.23
    assert float(out.jepa_loss.item()) > 0.5
    out.loss.backward()

    model.eval()
    x2 = x1.clone()
    x2[:, 16:] = (x2[:, 16:] + 1) % 128
    with torch.no_grad():
        l1 = model(x1).logits
        l2 = model(x2).logits
    assert torch.allclose(l1[:, :16, :], l2[:, :16, :], atol=1e-5)


def test_pyramid_jepa_allsacreg_w4a4_and_bitnet_ternary():
    from jepa_lm.quant import w4a4_quantized_model

    torch.manual_seed(5)
    # 1. Multi-Timescale Cross-Depth JEPA Pyramid + All-Layer SACReg + W4A4 eval
    cfg = ModelConfig.tiny_debug(vocab_size=128)
    jcfg = JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="last_chunk",
        proj_dim_mult=0.5,
        pyramid_taps=((0.25, 2), (0.5, 4), (0.75, 8)),
        sacreg_all_layers=True,
        lambda_jepa=0.02,
        lambda_reg=0.05,
    )
    model = JepaLlamaLM(cfg, jcfg)
    assert len(model.pyramid_heads) == 3
    x = torch.randint(0, 128, (4, 32))
    out = model(x, labels=x, return_diagnostics=True)
    assert torch.isfinite(out.loss)
    out.loss.backward()

    model.eval()
    with torch.no_grad():
        fp_loss = float(model(x, labels=x).ntp_loss.item())
        with w4a4_quantized_model(model, weight_group_size=32, act_group_size=0) as n_w:
            assert n_w > 0
            w4_loss = float(model(x, labels=x).ntp_loss.item())
            assert w4_loss > 0.0
        # Confirm hooks & weights restored cleanly!
        restored_loss = float(model(x, labels=x).ntp_loss.item())
        assert abs(restored_loss - fp_loss) < 1e-5

    # 2. Native 1.58-bit Ternary BitLinear + Pyramid JEPA backward + lossless 5-trits/byte packing
    from jepa_lm.quant import (
        export_bitnet_158_inference_bundle,
        load_bitnet_158_into_standard_model,
        pack_ternary_trits,
        ste_ternary_weights,
        unpack_ternary_trits,
    )

    bcfg = ModelConfig.tiny_debug(vocab_size=128)
    bcfg.quant_mode = "ternary_a8"
    bmodel = JepaLlamaLM(bcfg, jcfg)
    bout = bmodel(x, labels=x)
    assert torch.isfinite(bout.loss)
    bout.loss.backward()
    grads = [p.grad.norm().item() for p in bmodel.parameters() if p.grad is not None]
    assert max(grads) > 0.0

    # Verify bit-exact 5-trits/byte packing matches ste_ternary_weights & achieves ~10x backbone compression
    sample_w = bmodel.layers[0].mlp.gate_proj.weight.detach()
    packed, scale, shape = pack_ternary_trits(sample_w)
    unpacked = unpack_ternary_trits(packed, scale, shape)
    expected = ste_ternary_weights(sample_w).detach().cpu().float()
    assert torch.allclose(unpacked, expected, atol=1e-6)
    bundle, stats = export_bitnet_158_inference_bundle(bmodel)
    assert stats["num_packed_bitlinear_layers"] == 7 * bcfg.num_hidden_layers
    assert stats["backbone_compression_ratio"] >= 9.5
    assert all("jepa" not in k and "pyramid" not in k for k in bundle["packed_bitlinear"])
    assert all("jepa" not in k and "pyramid" not in k for k in bundle["other_bf16"])

    # Verify full-model unpack into standard Llama graph preserves forward NTP loss!
    bmodel.eval()
    with torch.no_grad():
        with w4a4_quantized_model(bmodel, weight_group_size=32, act_group_size=0) as n_hooks:
            assert n_hooks == 7 * bcfg.num_hidden_layers
            w158a4_loss = float(bmodel(x, labels=x).ntp_loss.item())
            assert w158a4_loss > 0.0
    infer_cfg = ModelConfig.tiny_debug(vocab_size=128)
    infer_model = JepaLlamaLM(infer_cfg, JepaConfig(objective="none", regularizer="none"))
    n_loaded = load_bitnet_158_into_standard_model(infer_model, bundle, act_bits=8)
    assert n_loaded == 7 * bcfg.num_hidden_layers
    infer_model.eval()
    with torch.no_grad():
        loss_orig = float(bmodel(x, labels=x).ntp_loss.item())
        loss_unpacked = float(infer_model(x, labels=x).ntp_loss.item())
    assert abs(loss_unpacked - loss_orig) < 0.02


def test_mla_sliding_window_and_lossless_jepa_mtp_speculative_decode():
    """Verify MLA Latent-KV + 3:1 Sliding-Window KV compression + bit-exact lossless JEPA-MTP speculative decode."""
    torch.manual_seed(11)
    # 1. Verify massive KV-cache shrinkage at 1K and 4K context
    base_cfg = ModelConfig.smollm2_30m()
    base_m = JepaLlamaLM(base_cfg, JepaConfig(objective="none", regularizer="none"))

    comp_cfg = ModelConfig.smollm2_30m()
    comp_cfg.kv_latent_dim = 64
    comp_cfg.sliding_window = 64
    comp_cfg.global_layer_every = 4
    comp_cfg.mtp_steps = 3
    comp_m = JepaLlamaLM(comp_cfg, JepaConfig(objective="none", regularizer="none"))
    assert base_m.kv_cache_bytes_for_ctx(4096) / comp_m.kv_cache_bytes_for_ctx(4096) >= 14.0

    # 2. Verify forward + backward + physical KV cache shapes + BIT-EXACT speculative vs standard decode
    #    Use prompt + generation spanning PAST sliding_window (W=16) so eviction + rollback are stress-tested!
    for quant_mode in ("none", "ternary_a8"):
        cfg = ModelConfig.tiny_debug(vocab_size=64)
        cfg.quant_mode = quant_mode
        cfg.kv_latent_dim = 32
        cfg.sliding_window = 16
        cfg.global_layer_every = 2
        cfg.mtp_steps = 3
        cfg.mtp_train_stride = 4
        jcfg = JepaConfig(
            objective="infonce",
            regularizer="sacreg",
            target_mode="last_chunk",
            proj_dim_mult=0.5,
            pyramid_taps=((0.25, 2), (0.5, 4), (0.75, 8)),
            sacreg_all_layers=True,
            lambda_jepa=0.02,
            lambda_reg=0.05,
        )
        m = JepaLlamaLM(cfg, jcfg)
        x = torch.randint(0, 64, (4, 40))
        out = m(x, labels=x, return_diagnostics=True)
        assert torch.isfinite(out.loss)
        out.loss.backward()

        # Check physical KV cache size & window cap on forward_with_cache
        m.eval()
        prompt = torch.randint(0, 64, (1, 14))
        _, _, kv = m.forward_with_cache(prompt, past_kv=None, pos_offset=0, enforce_window=True)
        assert len(kv) == cfg.num_hidden_layers
        assert "c_kv" in kv[0] and kv[0]["c_kv"].shape == (1, 14, 32)

        # Bit-exact parity between 1-token standard decode and 4-token MTP speculative decode PAST window W=16!
        std_ids, std_stats = m.generate_standard(prompt, max_new_tokens=18)
        spec_ids, spec_stats = m.generate_speculative(prompt, max_new_tokens=18)
        assert torch.equal(std_ids, spec_ids), f"Speculative decode mismatch for quant_mode={quant_mode}!"
        assert spec_stats["tokens_per_backbone_call"] >= 1.0
        assert std_stats["generated_tokens"] == 18.0


def test_svd_transmla_retrofit_preserves_weights_and_runs_backward():
    from jepa_lm.retrofit import svd_transmla_load_pretrained

    torch.manual_seed(19)
    ref_cfg = ModelConfig.tiny_debug(vocab_size=64)
    ref = JepaLlamaLM(ref_cfg, JepaConfig(objective="none", regularizer="none")).eval()

    tc_cfg = ModelConfig.tiny_debug(vocab_size=64)
    tc_cfg.quant_mode = "ternary_a8"
    tc_cfg.kv_latent_dim = 32
    tc_cfg.sliding_window = 16
    tc_cfg.global_layer_every = 2
    tc_cfg.mtp_steps = 2
    jcfg = JepaConfig(
        objective="infonce",
        regularizer="sacreg",
        target_mode="last_chunk",
        proj_dim_mult=0.5,
        pyramid_taps=((0.25, 2), (0.5, 4), (0.75, 8)),
        sacreg_all_layers=True,
        lambda_jepa=0.02,
        lambda_reg=0.005,
    )
    target = JepaLlamaLM(tc_cfg, jcfg)
    calib = torch.randint(0, 64, (2, 32))
    stats = svd_transmla_load_pretrained(target, ref, calib_input_ids=calib)
    assert stats["svd_mean_energy_retained"] > 0.3
    assert torch.allclose(target.embed_tokens.weight, ref.embed_tokens.weight)
    out = target(calib, labels=calib)
    assert torch.isfinite(out.loss)
    out.loss.backward()


def test_isoflop_smoke_bakeoff_all_variants():
    rows = run_bakeoff(
        preset="tiny",
        variants=list(BAKEOFF_VARIANTS.keys()),
        baseline_steps=6,
        batch_size=8,
        seq_len=64,
        eval_batches=2,
        device_str="cpu",
        seed=7,
    )
    assert len(rows) == len(BAKEOFF_VARIANTS)
    for r in rows:
        assert r["val_ntp_loss"] > 0.0
        assert 0.0 < r["backbone_rankme_ratio"] <= 1.0
        assert r["step_flop_overhead_vs_ar"] < 1.35, f"Unexpectedly high step overhead: {r}"


def test_export_bitnet_158_does_not_mutate_parameters():
    """Guard against PyTorch 2.6.0 MPS fused .to(device='cpu', dtype=bfloat16) in-place norm corruption."""
    from jepa_lm.quant import export_bitnet_158_inference_bundle

    mcfg = ModelConfig.tiny_debug(vocab_size=64)
    mcfg.quant_mode = "ternary_a8"
    mcfg.kv_latent_dim = 32
    mcfg.mtp_steps = 2
    model = JepaLlamaLM(mcfg, JepaConfig(objective="none", regularizer="none"))
    if torch.backends.mps.is_available():
        model = model.to("mps")
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1:
                p.uniform_(0.5, 2.5)
    before = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
    bundle, stats = export_bitnet_158_inference_bundle(model)
    assert stats["num_packed_bitlinear_layers"] > 0
    assert len(bundle["other_bf16"]) > 0
    for k, p in model.named_parameters():
        after_cpu = p.detach().cpu()
        assert torch.equal(before[k], after_cpu), f"Parameter {k} mutated in-place during export!"
