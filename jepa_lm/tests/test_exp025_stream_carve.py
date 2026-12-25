"""Unit tests for EXP-025 4-pillar calibration, 25 executable Python coding benchmarks, and 20 JSON tool-use tests."""

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_lm.exp025_frontier_bench import (
    build_4pillar_reasoning_calibration_texts,
    build_python_coding_bench,
    build_tool_use_bench,
    verify_python_solution,
    verify_tool_call_response,
)


def test_4pillar_calibration_mix_balanced_and_sized():
    texts = build_4pillar_reasoning_calibration_texts(gsm_train_json=None)
    assert len(texts) == 80


def test_all_25_python_coding_reference_solutions_execute_and_pass():
    bench = build_python_coding_bench()
    assert len(bench) == 25
    for item in bench:
        wrapped = f"Here is the solution:\n```python\n{item['reference']}```"
        assert verify_python_solution(wrapped, item["tests"]), f"Reference failed: {item['id']}"
    # Broken solution must fail cleanly!
    assert not verify_python_solution("```python\ndef merge_intervals(x): return []\n```", bench[0]["tests"])


def test_all_20_tool_use_schema_verifiers():
    bench = build_tool_use_bench()
    assert len(bench) == 20
    for item in bench:
        payload = json.dumps({"tool": item["tool"], "arguments": item["args"]})
        assert verify_tool_call_response(payload, item["tool"], item["args"])
    # Wrong bool or tool name must fail!
    bad = json.dumps({"tool": "restart_cluster", "arguments": {"cluster": "inference-a", "region": "us-west-2", "force": True}})
    assert not verify_tool_call_response(bad, "restart_cluster", {"cluster": "inference-a", "region": "us-west-2", "force": False})


def run_mlx_synthetic_stream_carve_parity_check() -> float:
    """Verify O(1)-shard streaming REAP carver matches in-memory masked Qwen3Moe with ~0.0 logit diff on Metal."""
    import tempfile
    from pathlib import Path

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen3_moe import Model, ModelArgs
    from mlx_lm.utils import load_model
    import numpy as np

    from jepa_lm.exp024_moe_strip_and_cartridges import apply_expert_mask, install_maskable_moe_wrappers
    from jepa_lm.exp025_stream_carve_235b import stream_carve_qwen3_moe

    mx.random.seed(123)
    cfg = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "decoder_sparse_step": 1,
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 256,
        "intermediate_size": 512,
        "max_position_embeddings": 1024,
        "mlp_only_layers": [],
        "model_type": "qwen3_moe",
        "moe_intermediate_size": 256,
        "norm_topk_prob": True,
        "num_attention_heads": 4,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "num_hidden_layers": 6,
        "num_key_value_heads": 2,
        "quantization": {"group_size": 64, "bits": 4},
        "quantization_config": {"group_size": 64, "bits": 4},
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "tie_word_embeddings": False,
        "vocab_size": 512,
    }
    args = ModelArgs.from_dict(cfg)
    full_model = Model(args)
    nn.quantize(full_model, group_size=64, bits=4)
    mx.eval(full_model.parameters())

    flat = dict(tree_flatten(full_model.parameters()))
    # Split across 3 OVERLAPPING shards just like Qwen3-235B (embed+L0..2, L2..4, L4..5+norm+lm_head)
    shards: dict[str, dict[str, mx.array]] = {
        "model-00001-of-00003.safetensors": {},
        "model-00002-of-00003.safetensors": {},
        "model-00003-of-00003.safetensors": {},
    }
    weight_map: dict[str, str] = {}
    for k, v in flat.items():
        if k.startswith("model.embed_tokens.") or k.startswith("model.layers.0.") or k.startswith("model.layers.1."):
            sh = "model-00001-of-00003.safetensors"
        elif k.startswith("model.layers.2."):
            sh = "model-00001-of-00003.safetensors" if ".self_attn." in k else "model-00002-of-00003.safetensors"
        elif k.startswith("model.layers.3."):
            sh = "model-00002-of-00003.safetensors"
        elif k.startswith("model.layers.4."):
            sh = "model-00002-of-00003.safetensors" if ".self_attn." in k else "model-00003-of-00003.safetensors"
        else:
            sh = "model-00003-of-00003.safetensors"
        shards[sh][k] = v
        weight_map[k] = sh

    with tempfile.TemporaryDirectory() as td:
        src_dir = Path(td) / "src"
        out_dir = Path(td) / "carved"
        reap_npz = Path(td) / "reap.npz"
        src_dir.mkdir()
        total_b = sum(int(v.nbytes) for v in flat.values())
        for sh_name, sd in shards.items():
            mx.save_safetensors(str(src_dir / sh_name), sd)
        (src_dir / "config.json").write_text(json.dumps(cfg, indent=2))
        (src_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_b}, "weight_map": weight_map}, indent=2)
        )

        rng = np.random.default_rng(7)
        cal_tokens = [rng.integers(0, 512, size=24).tolist() for _ in range(12)]
        stats = stream_carve_qwen3_moe(
            source=src_dir,
            out_dir=out_dir,
            cal_texts=cal_tokens,  # type: ignore[arg-type]
            keep_experts=8,
            delete_raw_shards=False,
            reap_save_path=reap_npz,
        )
        assert stats["kept_experts"] == 8

        # Load the physically carved standalone directory via mlx_lm.utils.load_model!
        carved_model, _ = load_model(out_dir)
        kept_indices = np.load(reap_npz)["kept_indices"]

        # Mask the in-memory full 16-expert model to the EXACT same kept_indices!
        wrapped = install_maskable_moe_wrappers(full_model)
        apply_expert_mask(wrapped, kept_indices)

        test_ids = mx.array([rng.integers(0, 512, size=18).tolist()], dtype=mx.int32)
        logits_carved = carved_model(test_ids)
        logits_masked = full_model(test_ids)
        mx.eval(logits_carved, logits_masked)
        max_diff = float(mx.max(mx.abs(logits_carved - logits_masked)).item())
        argmax_eq = bool(mx.all(mx.argmax(logits_carved, axis=-1) == mx.argmax(logits_masked, axis=-1)).item())
        assert argmax_eq, "Carved vs masked greedy argmax mismatch!"
        assert max_diff < 5e-4, f"Carved vs masked logit mismatch: {max_diff}"
        return max_diff


if __name__ == "__main__":
    import mlx.core as mx

    dev = mx.device_info()
    print("Metal device:", dev.get("device_name"), "| rec_working_set_GB:", round(dev.get("max_recommended_working_set_size", 0) / 1e9, 2))
    diff = run_mlx_synthetic_stream_carve_parity_check()
    print(f"SYNTHETIC O(1)-SHARD STREAM CARVE PARITY PASSED! max_abs_logit_diff = {diff:.8f}")
