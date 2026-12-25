"""Unit tests for EXP-027 Qwen4 component byte anatomy and core footprint projections."""

from pathlib import Path

from jepa_lm.exp027_qwen4_ple_reap_cartridges import estimate_text_core_gb


def test_estimate_text_core_gb_math():
    mock_anatomy = {
        "text_spine_gb": 2.92,
        "ple_gb": 23.06,
        "routed_experts_gb": 35.12,
    }
    assert estimate_text_core_gb(mock_anatomy, ple_on=True, kept_experts=256) == 61.10
    assert estimate_text_core_gb(mock_anatomy, ple_on=False, kept_experts=256) == 38.04
    assert estimate_text_core_gb(mock_anatomy, ple_on=False, kept_experts=128) == 20.48
    assert estimate_text_core_gb(mock_anatomy, ple_on=False, kept_experts=64) == 11.70
    assert estimate_text_core_gb(mock_anatomy, ple_on=False, kept_experts=32) == 7.31
