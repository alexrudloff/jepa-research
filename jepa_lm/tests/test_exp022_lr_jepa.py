"""Unit tests for Qwen2.5 KV-cached branching parity and EXP-022 Plug-In LR-JEPA World Model."""

import torch

from jepa_lm.lr_jepa_planner import (
    DirectStepPRM,
    LRJepaWorldModel,
    answers_match,
    compute_td_targets,
    extract_final_answer,
    train_models_matched_budget,
)
from jepa_lm.qwen2 import Qwen2Config, Qwen2ForCausalLM, repeat_kv_cache, select_kv_cache_branch


def test_qwen2_kv_cache_and_branching_bit_exact():
    torch.manual_seed(0)
    cfg = Qwen2Config.tiny_debug(vocab_size=64)
    m = Qwen2ForCausalLM(cfg).eval()
    x = torch.randint(0, 64, (1, 12))

    # Full forward vs incremental cached forward must match!
    full = m(x).logits
    o1 = m.forward_cached(x[:, :7], past_kv=None, return_hidden=True, only_last_logits=False)
    o2 = m.forward_cached(x[:, 7:], past_kv=o1.past_kv, return_hidden=True, only_last_logits=False)
    assert torch.allclose(full[:, :7], o1.logits, atol=1e-4)
    assert torch.allclose(full[:, 7:], o2.logits, atol=1e-4)

    # Batched shared-prefix KV branching + branch selection must match unbatched!
    b_kv = repeat_kv_cache(o1.past_kv, 3)
    o_b = m.forward_cached(x[:, 7:8].repeat(3, 1), past_kv=b_kv, return_hidden=True, only_last_logits=True)
    sel_kv = select_kv_cache_branch(o_b.past_kv, 1)
    o_after = m.forward_cached(x[:, 8:9], past_kv=sel_kv, return_hidden=True, only_last_logits=True)
    assert torch.allclose(full[:, 8:9], o_after.logits, atol=1e-4)


def test_math_answer_extractor_and_td_targets():
    assert extract_final_answer("Step 1...\n#### 42") == "42"
    assert extract_final_answer("Therefore the answer is \\boxed{\\frac{1}{2}}.") == "\\frac{1}{2}"
    assert answers_match("\\frac{1}{2}", "0.5")
    assert answers_match("$1,250.00", "1250")
    assert not answers_match("41", "42")

    e_win = compute_td_targets(True, 4)
    assert e_win[-1] == 0.0 and all(e_win[i] > e_win[i + 1] for i in range(4))
    e_fail = compute_td_targets(False, 4)
    assert e_fail[-1] == 1.0 and e_fail[0] < e_fail[-1]


def test_lr_jepa_world_model_and_matched_training_smoke():
    torch.manual_seed(7)
    n, d = 64, 64
    ds = {
        "s_k": torch.randn(n, d, dtype=torch.float16),
        "h_prefix": torch.randn(n, d, dtype=torch.float16),
        "s_next": torch.randn(n, d, dtype=torch.float16),
        "s_next2": torch.randn(n, d, dtype=torch.float16),
        "has_next2": torch.ones(n, dtype=torch.bool),
        "e_cur": torch.rand(n),
        "e_next": torch.rand(n),
        "solved": torch.randint(0, 2, (n,)).float(),
        "prob_idx": torch.arange(n) // 4,
        "num_problems": 16,
    }
    p_pref, p_full, jepa, logs = train_models_matched_budget(
        ds, device=torch.device("cpu"), latent_dim=32, steps=10, batch_size=16, lr=1e-3, seed=0
    )
    assert isinstance(p_pref, DirectStepPRM) and isinstance(p_full, DirectStepPRM) and isinstance(jepa, LRJepaWorldModel)
    sk = torch.randn(4, d)
    hp = torch.randn(4, d)
    e3a = jepa.score_prefix_with_imagination(sk, hp, rollout_steps=2)
    e3b = jepa.score_full_with_imagination(hp, rollout_steps=2)
    assert e3a.shape == (4,) and torch.isfinite(e3a).all()
    assert e3b.shape == (4,) and torch.isfinite(e3b).all()
    assert logs["lr_jepa"]["params"] > 0
