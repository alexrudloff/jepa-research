"""Offline unit tests for EleutherAI-compatible downstream LLM benchmark scorer."""

from __future__ import annotations

import torch

from evals.downstream_bench import (
    evaluate_lambada,
    evaluate_mc_task,
    evaluate_winogrande,
)
from jepa_lm.config import JepaConfig, ModelConfig
from jepa_lm.model import JepaLlamaLM


class _SimpleByteTokenizer:
    class _Enc:
        def __init__(self, ids: list[int]) -> None:
            self.ids = ids

    def encode(self, text: str) -> _Enc:
        return self._Enc([b % 128 for b in text.encode("utf-8")])


def test_downstream_mc_winogrande_lambada_scorers():
    torch.manual_seed(0)
    cfg = ModelConfig.tiny_debug(vocab_size=128)
    model = JepaLlamaLM(cfg, JepaConfig(objective="none", regularizer="none")).eval()
    tok = _SimpleByteTokenizer()
    dev = torch.device("cpu")

    mc_items = [
        {"prompt": "The sky is", "choices": [" blue.", " made of cheese."], "gold": 0},
        {"prompt": "2 + 2 =", "choices": [" 4", " 99", " banana"], "gold": 0},
    ]
    mc_res = evaluate_mc_task(model, tok, mc_items, dev, max_seq_len=64, batch_size=2)
    assert 0.0 <= mc_res["acc"] <= 1.0
    assert 0.0 <= mc_res["acc_norm"] <= 1.0
    assert mc_res["n"] == 2.0

    wg_items = [
        {"contexts": ["Sarah beat Maria because Sarah", "Sarah beat Maria because Maria"], "continuation": " trained harder.", "gold": 0}
    ]
    wg_res = evaluate_winogrande(model, tok, wg_items, dev, max_seq_len=64, batch_size=2)
    assert 0.0 <= wg_res["acc"] <= 1.0

    lb_items = [
        {"prompt": "In my palm is a clear stone and a small", "target": " angel."}
    ]
    lb_res = evaluate_lambada(model, tok, lb_items, dev, max_seq_len=64, batch_size=2)
    assert 0.0 <= lb_res["acc"] <= 1.0
    assert lb_res["ppl"] > 0.0 and lb_res["nll"] > 0.0
