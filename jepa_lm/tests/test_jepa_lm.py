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
