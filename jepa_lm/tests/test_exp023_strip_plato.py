"""Unit tests for EXP-023 physical MLP stripping, layer patching, and closed-form Plato's Key Procrustes."""

import torch

from jepa_lm.exp023_strip_and_platos_key import (
    apply_platos_key,
    build_factual_knowledge_suite,
    build_pruned_model_copy,
    collect_layer_states_for_prompts,
    compute_magnitude_importance,
    fast_evaluate_choice_task,
    fit_platos_key_procrustes,
    forward_with_intervention,
    generate_greedy_batched,
)
from jepa_lm.lr_jepa_planner import generate_batch_rollouts
from jepa_lm.qwen2 import Qwen2Config, Qwen2ForCausalLM


class _TinyDummyTok:
    def encode(self, text: str):
        class _Enc:
            def __init__(self, ids):
                self.ids = ids

        return _Enc([(ord(c) % 60) + 1 for c in text])

    def decode(self, ids):
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def test_factual_suite_disjoint_and_balanced():
    cal, test = build_factual_knowledge_suite()
    assert len(cal) == 60 and len(test) == 60
    cal_prompts = {x["prompt"] for x in cal}
    test_prompts = {x["prompt"] for x in test}
    assert len(cal_prompts & test_prompts) == 0


def test_physical_mlp_stripping_preserves_attention_and_shrinks_params():
    torch.manual_seed(0)
    cfg = Qwen2Config.tiny_debug(vocab_size=64)
    cfg.intermediate_size = 128
    base = Qwen2ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
    imp = compute_magnitude_importance(base)
    pruned, stats = build_pruned_model_copy(base, imp, prune_ratio=0.5, device=torch.device("cpu"))
    assert stats["kept_inter"] == 64
    assert stats["pruned_params_m"] < stats["orig_params_m"]
    assert torch.equal(pruned.layers[0].self_attn.q_proj.weight, base.layers[0].self_attn.q_proj.weight)
    x = torch.randint(0, 64, (1, 10))
    logits, cap = forward_with_intervention(pruned, x, capture_layers={1, 3})
    assert logits.shape == (1, 1, 64) and 1 in cap and 3 in cap


def test_batched_greedy_and_batched_state_capture_match_unbatched_exactly():
    torch.manual_seed(7)
    cfg = Qwen2Config.tiny_debug(vocab_size=64)
    m = Qwen2ForCausalLM(cfg).eval()
    tok = _TinyDummyTok()
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]

    batched = generate_greedy_batched(
        m, tok, prompts, device=torch.device("cpu"), max_new_tokens=12, batch_size=3, stop_on_boxed=False, eos_ids=(63,), pad_id=0
    )
    unbatched = [
        generate_batch_rollouts(m, tok, p, num_samples=1, device=torch.device("cpu"), max_new_tokens=12, temperature=0.0)[0][0]
        for p in prompts
    ]
    assert batched == unbatched, f"Mismatch:\n{batched}\nvs\n{unbatched}"

    # Verify left-padded batched state capture matches B=1 unpadded forward_with_intervention exactly!
    str_prompts = ["abc", "defghijkl", "mnopq"]
    cap_batched = collect_layer_states_for_prompts(
        m, tok, str_prompts, layers=[1, 3], device=torch.device("cpu"), batch_size=3, pad_id=0
    )
    for idx, pr in enumerate(str_prompts):
        inp = torch.tensor([tok.encode(pr).ids], dtype=torch.long)
        _, cap_single = forward_with_intervention(m, inp, capture_layers={1, 3}, compute_logits=False)
        for l_idx in (1, 3):
            assert torch.allclose(cap_batched[l_idx][idx], cap_single[l_idx][0], atol=1e-5)

    # Verify fast_evaluate_choice_task runs cleanly
    items = [{"prompt": "hello ", "choices": ["world", "mars"], "gold_index": 0}]
    acc = fast_evaluate_choice_task(m, tok, items, device=torch.device("cpu"))
    assert acc in (0.0, 1.0)


def test_platos_key_procrustes_exact_orthogonal_recovery_and_layer_patching():
    torch.manual_seed(42)
    n, d = 80, 32
    x = torch.randn(n, d)
    # Create exact ground-truth orthogonal rotation + scale + translation
    q_rand, _ = torch.linalg.qr(torch.randn(d, d))
    scale_true = 1.75
    shift_true = torch.randn(1, d)
    y = scale_true * (x @ q_rand) + shift_true

    pmap = fit_platos_key_procrustes(x[:50], y[:50], rank=None)
    y_hat = apply_platos_key(x[50:], pmap)
    assert torch.allclose(y_hat, y[50:], atol=1e-4), f"Max err: {(y_hat - y[50:]).abs().max()}"

    # Verify layer intervention actually modifies downstream logits deterministically
    cfg = Qwen2Config.tiny_debug(vocab_size=64)
    m = Qwen2ForCausalLM(cfg).eval()
    ids = torch.randint(0, 64, (1, 8))
    l_orig, _ = forward_with_intervention(m, ids)
    l_patch, _ = forward_with_intervention(m, ids, patch_layer=1, patch_pos=7, patch_vec=torch.randn(1, cfg.hidden_size))
    assert not torch.allclose(l_orig[:, -1, :], l_patch[:, -1, :])


def test_fullrank_procrustes_and_residual_preserving_subspace_injection():
    from jepa_lm.exp023_platos_key_v2 import (
        fit_fullrank_procrustes_and_subspace,
        map_full_procrustes,
        map_subspace_inject,
    )

    torch.manual_seed(123)
    n, d = 128, 32
    x = torch.randn(n, d)
    q_rand, _ = torch.linalg.qr(torch.randn(d, d))
    scale_true = 1.4
    shift_true = torch.randn(1, d)
    y = scale_true * (x @ q_rand) + shift_true

    pmap = fit_fullrank_procrustes_and_subspace(x[:96], y[:96], subspace_ranks=(8, 16))
    y_full = map_full_procrustes(x[96:], pmap)
    assert torch.allclose(y_full, y[96:], atol=1e-4)

    # Self-consistency: when donor matches recipient exactly, subspace injection leaves y untouched!
    y_sub_self = map_subspace_inject(x[96:97], y[96:97], pmap, rank=16)
    assert torch.allclose(y_sub_self, y[96:97], atol=1e-4)

    # When injecting a DIFFERENT donor vector x_other into y_curr, orthogonal complement is 100% preserved!
    y_swapped = map_subspace_inject(x[97:98], y[96:97], pmap, rank=8)
    u_b = pmap["subspaces"][8]["u_b"]  # (8, 32)
    diff = y_swapped - y[96:97]
    # Diff must lie strictly inside row-span of u_b!
    diff_in_ub = (diff @ u_b.t()) @ u_b
    assert torch.allclose(diff, diff_in_ub, atol=1e-4)
