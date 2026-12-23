"""Unit tests for EXP-024 REAP / Contrastive-REAP MoE saliency math, synthetic private dossier, and benchmarks."""

import numpy as np

from jepa_lm.exp024_benchmarks import (
    build_extended_world_knowledge_suite,
    build_private_enterprise_dossier,
    build_world_facts_cartridge_text,
    compute_expert_overlap,
    compute_moe_saliency_criteria,
    select_kept_experts,
)


def test_extended_world_knowledge_suite_disjoint_and_sized():
    cal60, core60, lt60, enc40 = build_extended_world_knowledge_suite()
    assert len(cal60) == 60
    assert len(core60) == 60
    assert len(lt60) == 60
    assert len(enc40) == 40
    cal_p = {x["prompt"] for x in cal60}
    core_p = {x["prompt"] for x in core60}
    lt_p = {x["prompt"] for x in lt60}
    assert len(cal_p & core_p) == 0
    assert len(cal_p & lt_p) == 0
    assert len(core_p & lt_p) == 0
    almanac = build_world_facts_cartridge_text(core60 + lt60)
    assert "The capital of" in almanac and "Penicillin" in almanac


def test_private_enterprise_dossier_clean_multihop_answers():
    d = build_private_enterprise_dossier()
    assert len(d["self_study_train_qa"]) == 72
    assert len(d["heldout_direct_qa"]) == 24
    assert len(d["heldout_multihop_qa"]) == 24
    # Verify exact deterministic arithmetic answers on 2-hop questions
    mh0 = d["heldout_multihop_qa"][0]
    assert "Dr. Maya Lin" in mh0["question"] and mh0["gold"] == "6000"  # 48000 / 8
    mh1 = d["heldout_multihop_qa"][1]
    assert "Glacier" in mh1["question"] and mh1["gold"] == "288000"  # 4 * 72000
    mh2 = d["heldout_multihop_qa"][2]
    assert "RedMesa" in mh2["question"] and mh2["gold"] == "16"  # 10 + 6


def test_reap_and_contrastive_reap_separate_reasoning_and_trivia_experts():
    rng = np.random.default_rng(42)
    L, E = 6, 32
    # Construct ground-truth specialist experts:
    # Experts 0..7 = reasoning specialists; 8..15 = trivia specialists; 16..31 = weak noise
    r_reap = rng.uniform(0.05, 0.2, (L, E)).astype(np.float32)
    t_reap = rng.uniform(0.05, 0.2, (L, E)).astype(np.float32)
    r_freq = rng.integers(1, 5, (L, E)).astype(np.float32)
    t_freq = rng.integers(1, 5, (L, E)).astype(np.float32)

    r_reap[:, 0:8] = 3.0
    r_freq[:, 0:8] = 50.0
    # Shared high-trivia + moderate-reasoning experts 8..11 vs pure trivia 12..15
    t_reap[:, 8:16] = 4.0
    t_freq[:, 8:16] = 60.0
    r_reap[:, 8:12] = 2.6
    r_freq[:, 8:12] = 30.0

    scores = compute_moe_saliency_criteria(r_reap, r_freq, t_reap, t_freq, contrast_beta=0.35)
    kept_trivia = select_kept_experts(scores["reap_trivia"], prune_ratio=0.75, min_keep=8)
    kept_contrast = select_kept_experts(scores["contrastive_reap"], prune_ratio=0.75, min_keep=8)
    assert kept_trivia.shape == (L, 8) and kept_contrast.shape == (L, 8)
    # Trivia REAP must retain experts 8..15; Contrastive REAP must retain reasoning specialists 0..7!
    for li in range(L):
        assert set(kept_trivia[li].tolist()) == set(range(8, 16))
        assert set(kept_contrast[li].tolist()) == set(range(0, 8))

    ov = compute_expert_overlap(scores["reap_reasoning"], scores["reap_trivia"])
    assert 0.0 <= ov["top50"]["mean_all_layers"] <= 1.0
    assert 0.0 <= ov["top25"]["mean_all_layers"] <= 1.0
