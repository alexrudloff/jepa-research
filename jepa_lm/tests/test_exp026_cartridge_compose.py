"""Unit tests for EXP-026 Multi-Cartridge Composition datasets, cross-cartridge 2-hop math & zero-leakage self-study."""

from jepa_lm.exp024_benchmarks import build_private_enterprise_dossier
from jepa_lm.exp026_multi_cartridge_bench import (
    build_cross_cartridge_multihop_qa,
    build_diverse_bidirectional_self_study_qa,
    build_second_private_dossier,
)


def test_second_dossier_and_cross_cartridge_multihop_math():
    c2 = build_private_enterprise_dossier()
    c3 = build_second_private_dossier()
    cross = build_cross_cartridge_multihop_qa()

    assert len(c3["records"]) == 24
    assert len(c3["heldout_direct_qa"]) == 24
    assert len(cross) == 24

    # Verify exact deterministic cross-cartridge answers:
    # idx 0: Helios (Dr. Maya Lin, $48,000) + Vega (HX-101, $24,000) = 72000
    assert "Dr. Maya Lin" in cross[0]["question"] and "HX-101" in cross[0]["question"]
    assert cross[0]["gold"] == "72000"
    # idx 1: Cobalt (Glacier, $72,000) - Luma ($36,000) = 36000
    assert "Glacier" in cross[1]["question"] and "Luma" in cross[1]["question"]
    assert cross[1]["gold"] == "36000"
    # idx 2: Vesper (RedMesa, 10 eng) * Nyx (Dr. Omar Farouk, $90) = 900
    assert "RedMesa" in cross[2]["question"] and "Dr. Omar Farouk" in cross[2]["question"]
    assert cross[2]["gold"] == "900"

    # Verify zero text overlap between C2 and C3 held-out questions
    q2 = {x["question"] for x in c2["heldout_direct_qa"]}
    q3 = {x["question"] for x in c3["heldout_direct_qa"]}
    assert len(q2 & q3) == 0


def test_diverse_self_study_qa_zero_leakage_against_heldout_eval():
    c2 = build_private_enterprise_dossier()
    ss = build_diverse_bidirectional_self_study_qa()
    assert len(ss) == 216
    eval_qs = {x["question"] for x in c2["heldout_direct_qa"] + c2["heldout_multihop_qa"]}
    train_qs = {x["question"] for x in ss}
    assert len(eval_qs & train_qs) == 0
