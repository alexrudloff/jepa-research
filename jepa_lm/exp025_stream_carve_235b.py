"""EXP-025: O(1)-Shard Streaming REAP Carving of Frontier 235B MoE (`Qwen3-235B-A22B-Instruct-2507-4bit`).

Carves a 132.2 GB frontier MoE (94 layers x 128 experts = 12,032 experts — TOO BIG TO LOAD on a 128 GB Mac!)
down to a standalone 48/128-expert (~52 GB) Reasoning Core using ONLY <5 GB peak RAM and <15 GB peak raw disk!

How O(1)-Shard Streaming REAP Works:
  1. Downloads ONLY `config.json`, `tokenizer*`, and `model.safetensors.index.json` first.
  2. Streams through shards `00001..00026` sequentially (overlapping shard `s+1` download in a background
     thread while processing shard `s` on Metal!), deleting each raw `~5 GB` shard immediately after its
     final layer is carved (optional `--keep-raw-shards` to keep cache).
  3. Embeds our balanced 4-Pillar Reasoning Calibration Mix (80 sequences: 25 Math + 20 Code + 20 Logic
     + 15 JSON Tool-Use; ~210 MB total hidden states in RAM!), propagates exact UNPRUNED hidden states
     through one `Qwen3MoeDecoderLayer` at a time (`~1.4 GB` in Metal RAM), records exact REAP saliency
     S_{l,j} = mean_{x in X_j} g_j(x) ||f_j(x)||_2, physically slices `gate` + `switch_mlp` down to
     `keep_experts` (default 48/128 = 62.5% deleted -> ~52 GB!), and writes valid standalone MLX shards
     + `config.json` + `model.safetensors.index.json` ready for `mlx_lm.load()` and `oMLX`!
  4. Evaluates the carved 235B Reasoning Core across `48/128 (~52 GB)`, `32/128 (~36 GB)`, `24/128 (~28 GB)`,
     and `16/128 (~20 GB — matched GB to untouched Qwen3-30B-A3B 17.2 GB!)` on ALL 6 frontier benchmarks:
       - GSM8K (n=40), MATH-500 (n=40), Executable Python Coding (25 real subprocess unit tests!),
         Strict JSON Tool-Calling (20), World Facts (120), In-Context Reading (ExactCopy/MQAR),
         AND Private Dossier INT4 KV Cartridge (24 Direct + 24 Unseen 2-Hop Math)!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import hf_hub_download
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.qwen3_moe import ModelArgs, Qwen3MoeDecoderLayer
from transformers import AutoTokenizer

from evals.synthetic_probes import build_full_synthetic_bench
from jepa_lm.exp024_benchmarks import (
    answers_match,
    build_extended_world_knowledge_suite,
    build_private_enterprise_dossier,
    extract_final_answer,
    load_math_benchmarks_from_json,
    select_kept_experts,
)
from jepa_lm.exp024_moe_strip_and_cartridges import (
    MATH_SYS,
    apply_expert_mask,
    bake_kv_cartridge,
    evaluate_choice_task_mlx,
    evaluate_private_dossier_suite,
    evaluate_world_facts,
    format_chat_ids,
    greedy_generate_batched,
    install_maskable_moe_wrappers,
    model_weight_nbytes,
)
from jepa_lm.exp025_frontier_bench import (
    TOOL_CATALOG_SYSTEM,
    build_4pillar_reasoning_calibration_texts,
    build_python_coding_bench,
    build_tool_use_bench,
    verify_python_solution,
    verify_tool_call_response,
)


# =============================================================================
# 1. Exact O(1)-Shard Streaming REAP Carver (Local Multi-Shard OR HuggingFace!)
# =============================================================================


def _slice_quantized_layer_weights(
    layer_weights: dict[str, mx.array],
    layer_prefix: str,
    keep_idx: np.ndarray,
) -> dict[str, mx.array]:
    """Slice ONLY axis 0 of `mlp.gate.*` and `mlp.switch_mlp.{gate,up,down}_proj.*` to `keep_idx`.

    Materializes independent copies via `mx.eval` so retiring/deleting raw shards can never dangle on mmap views.
    """
    keep = mx.array(keep_idx, dtype=mx.int32)
    out: dict[str, mx.array] = {}
    for k, v in layer_weights.items():
        rel = k[len(layer_prefix) :]
        if rel.startswith("mlp.gate.") or rel.startswith("mlp.switch_mlp."):
            out[k] = v[keep]
        else:
            out[k] = mx.array(v)
    mx.eval(out)
    return out


class StreamingShardWriter:
    """Writes carved MLX tensors into clean ~4.8 GB `.safetensors` shards + `model.safetensors.index.json`."""

    def __init__(self, out_dir: Path, max_shard_bytes: int = int(4.8e9)) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max_shard_bytes
        self._buf: dict[str, mx.array] = {}
        self._buf_bytes = 0
        self._shard_files: list[tuple[Path, list[str]]] = []
        self.total_bytes = 0

    def add_tensors(self, tensors: dict[str, mx.array]) -> None:
        add_b = sum(int(v.nbytes) for v in tensors.values())
        if self._buf and (self._buf_bytes + add_b) > self.max_shard_bytes:
            self._flush()
        self._buf.update(tensors)
        self._buf_bytes += add_b
        self.total_bytes += add_b

    def _flush(self) -> None:
        if not self._buf:
            return
        idx = len(self._shard_files) + 1
        tmp_path = self.out_dir / f"_shard_{idx:05d}.safetensors"
        mx.eval(self._buf)
        mx.save_safetensors(str(tmp_path), self._buf)
        self._shard_files.append((tmp_path, list(self._buf.keys())))
        self._buf.clear()
        self._buf_bytes = 0
        mx.clear_cache()

    def finalize(self) -> dict[str, Any]:
        self._flush()
        n = len(self._shard_files)
        weight_map: dict[str, str] = {}
        for i, (tmp_p, keys) in enumerate(self._shard_files, 1):
            final_name = f"model-{i:05d}-of-{n:05d}.safetensors"
            final_path = self.out_dir / final_name
            tmp_p.rename(final_path)
            for k in keys:
                weight_map[k] = final_name
        index = {
            "metadata": {"total_size": int(self.total_bytes)},
            "weight_map": weight_map,
        }
        (self.out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
        return {"num_shards": n, "total_size_gb": round(self.total_bytes / 1e9, 3)}


def _build_layer_shard_schedule(weight_map: dict[str, str], num_layers: int) -> tuple[dict[int, list[str]], dict[str, int], dict[str, list[str]]]:
    """Map each layer `li` -> required shards, each shard -> last layer that needs it, and non-layer keys -> shards."""
    layer_shards: dict[int, set[str]] = {i: set() for i in range(num_layers)}
    non_layer_shards: dict[str, set[str]] = {"embed": set(), "head": set()}
    shard_last_layer: dict[str, int] = {}

    for k, sh in weight_map.items():
        if k.startswith("model.layers."):
            li = int(k.split(".")[2])
            layer_shards[li].add(sh)
            shard_last_layer[sh] = max(shard_last_layer.get(sh, -1), li)
        elif k.startswith("model.embed_tokens."):
            non_layer_shards["embed"].add(sh)
            shard_last_layer[sh] = max(shard_last_layer.get(sh, -1), -1)
        else:
            non_layer_shards["head"].add(sh)
            shard_last_layer[sh] = max(shard_last_layer.get(sh, -1), num_layers)

    return (
        {i: sorted(s) for i, s in layer_shards.items()},
        shard_last_layer,
        {k: sorted(v) for k, v in non_layer_shards.items()},
    )


def _delete_hf_cached_shard(shard_path: Path) -> None:
    """Safely delete a downloaded raw shard (following HF blob symlink if applicable) to keep peak SSD low."""
    try:
        real = shard_path.resolve()
        if shard_path.is_symlink() or shard_path.exists():
            shard_path.unlink(missing_ok=True)
        if real.exists() and real != shard_path:
            real.unlink(missing_ok=True)
    except Exception:
        pass


def stream_carve_qwen3_moe(
    source: str | Path,  # HF repo_id OR local directory containing config.json + safetensors!
    out_dir: str | Path,
    cal_texts: list[str],
    keep_experts: int = 48,
    max_seq_len: int = 320,
    delete_raw_shards: bool = True,
    reap_save_path: Path | None = None,
) -> dict[str, Any]:
    """O(1)-shard streaming exact REAP carver producing a standalone `mlx_lm`-loadable carved MoE directory."""
    t0 = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    is_local = Path(source).exists()

    def _fetch_file(filename: str) -> Path:
        if is_local:
            return Path(source) / filename
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                return Path(hf_hub_download(str(source), filename))
            except Exception as exc:
                last_err = exc
                if attempt < 3:
                    wait_s = 5 * (2**attempt)
                    print(f"  [retry {attempt+1}/3] hf_hub_download({filename}) failed ({exc}); sleeping {wait_s}s...", flush=True)
                    time.sleep(wait_s)
        raise RuntimeError(f"Failed to download {filename} from {source}: {last_err}") from last_err

    # 1. Fetch lightweight metadata & tokenizer files
    cfg_path = _fetch_file("config.json")
    idx_path = _fetch_file("model.safetensors.index.json")
    cfg = json.loads(cfg_path.read_text())
    idx = json.loads(idx_path.read_text())
    weight_map: dict[str, str] = idx["weight_map"]

    for meta_fn in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        try:
            src_f = _fetch_file(meta_fn)
            if src_f.exists():
                shutil.copy2(src_f, out_path / meta_fn)
        except Exception:
            pass

    qcfg = cfg.get("quantization") or cfg.get("quantization_config") or {"group_size": 64, "bits": 4}
    q_bits = int(qcfg.get("bits", 4))
    q_group = int(qcfg.get("group_size", 64))
    args = ModelArgs.from_dict(cfg)
    num_layers = int(args.num_hidden_layers)
    num_experts = int(args.num_experts)
    assert keep_experts <= num_experts and keep_experts >= args.num_experts_per_tok

    # Tokenize calibration sequences (for synthetic local unit test without tokenizer, accept pre-tokenized ints too!)
    cal_token_lists: list[list[int]] = []
    if cal_texts and isinstance(cal_texts[0], list):
        cal_token_lists = [x[:max_seq_len] for x in cal_texts]  # type: ignore[misc]
    else:
        tok = AutoTokenizer.from_pretrained(str(out_path))
        for txt in cal_texts:
            ids = tok.encode(txt)[:max_seq_len]
            if len(ids) >= 6:
                cal_token_lists.append(ids)

    total_cal_tokens = sum(len(x) for x in cal_token_lists)
    print(
        f"Streaming REAP Carver: {num_layers}L x {num_experts} -> {keep_experts} experts "
        f"({100*(1 - keep_experts/num_experts):.1f}% pruned) | {len(cal_token_lists)} cal seqs ({total_cal_tokens} tok)",
        flush=True,
    )

    layer_shards, shard_last_layer, non_layer_shards = _build_layer_shard_schedule(weight_map, num_layers)
    ordered_shards = sorted(set(weight_map.values()))
    shard_paths: dict[str, Path] = {}
    loaded_shards: dict[str, dict[str, mx.array]] = {}

    # Background 1-shard-ahead prefetcher so Metal carving overlaps HF download!
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    pending_dl: dict[str, concurrent.futures.Future[Path]] = {}

    def _schedule_prefetch(sh_name: str) -> None:
        if sh_name not in shard_paths and sh_name not in pending_dl:
            pending_dl[sh_name] = executor.submit(_fetch_file, sh_name)

    def _get_shard(sh_name: str) -> dict[str, mx.array]:
        if sh_name in loaded_shards:
            return loaded_shards[sh_name]
        if sh_name in pending_dl:
            p = pending_dl.pop(sh_name).result()
        else:
            p = _fetch_file(sh_name)
        shard_paths[sh_name] = p
        # Prefetch next 2 shards in the ordered schedule!
        cur_pos = ordered_shards.index(sh_name)
        for nxt_pos in (cur_pos + 1, cur_pos + 2):
            if nxt_pos < len(ordered_shards):
                _schedule_prefetch(ordered_shards[nxt_pos])
        loaded_shards[sh_name] = mx.load(str(p))
        return loaded_shards[sh_name]

    def _retire_finished_shards(completed_layer: int) -> None:
        to_drop = [sh for sh in list(loaded_shards.keys()) if shard_last_layer.get(sh, num_layers) <= completed_layer]
        for sh in to_drop:
            del loaded_shards[sh]
            if delete_raw_shards and not is_local and sh in shard_paths:
                _delete_hf_cached_shard(shard_paths[sh])
        if to_drop:
            mx.clear_cache()
            gc.collect()

    writer = StreamingShardWriter(out_path)

    # 2. Load `embed_tokens`, embed all calibration sequences into H_list (~210 MB!), write embed_tokens untouched!
    embed_weights: dict[str, mx.array] = {}
    for sh in non_layer_shards["embed"]:
        sd = _get_shard(sh)
        for k, v in sd.items():
            if k.startswith("model.embed_tokens."):
                embed_weights[k] = mx.array(v)
    mx.eval(embed_weights)

    class _EmbedHolder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)

    embed_holder = _EmbedHolder()
    if "model.embed_tokens.scales" in embed_weights:
        nn.quantize(embed_holder, group_size=q_group, bits=q_bits)
    embed_holder.load_weights([(k.removeprefix("model."), v) for k, v in embed_weights.items()], strict=True)
    mx.eval(embed_holder.parameters())

    h_list: list[mx.array] = []
    for ids in cal_token_lists:
        h_s = embed_holder.embed_tokens(mx.array([ids], dtype=mx.int32)).astype(mx.bfloat16)
        mx.eval(h_s)
        h_list.append(h_s)

    writer.add_tensors(embed_weights)
    del embed_holder, embed_weights
    mx.clear_cache()

    # 3. Stream Layer 0 -> Layer N-1 ONE LAYER AT A TIME!
    reap_scores = np.zeros((num_layers, num_experts), dtype=np.float32)
    freq_counts = np.zeros((num_layers, num_experts), dtype=np.float32)
    kept_indices_all = np.zeros((num_layers, keep_experts), dtype=np.int32)

    for li in range(num_layers):
        tl0 = time.perf_counter()
        prefix = f"model.layers.{li}."
        raw_lw: dict[str, mx.array] = {}
        for sh in layer_shards[li]:
            sd = _get_shard(sh)
            for k, v in sd.items():
                if k.startswith(prefix):
                    raw_lw[k] = v

        # Instantiate single layer & load quantized weights strictly!
        layer = Qwen3MoeDecoderLayer(args, layer_idx=li)
        nn.quantize(layer, group_size=q_group, bits=q_bits)
        layer.load_weights([(k[len(prefix) :], v) for k, v in raw_lw.items()], strict=True)
        mx.eval(layer.parameters())

        # Exact unpruned forward propagation + exact REAP accumulation across all calibration sequences!
        sum_r = np.zeros((num_experts,), dtype=np.float64)
        cnt_r = np.zeros((num_experts,), dtype=np.float64)
        is_moe = hasattr(layer.mlp, "switch_mlp")

        for s_idx in range(len(h_list)):
            h_in = h_list[s_idx]
            mask = create_attention_mask(h_in, None)
            r_attn = layer.self_attn(layer.input_layernorm(h_in), mask, None)
            h_mid = h_in + r_attn
            h_ln = layer.post_attention_layernorm(h_mid)

            if is_moe:
                m = layer.mlp
                gates = mx.softmax(m.gate(h_ln), axis=-1, precise=True)
                k_top = m.top_k
                inds = mx.argpartition(gates, kth=-k_top, axis=-1)[..., -k_top:]
                scores = mx.take_along_axis(gates, inds, axis=-1)
                if m.norm_topk_prob:
                    scores = scores / mx.sum(scores, axis=-1, keepdims=True)
                y_each = m.switch_mlp(h_ln, inds)  # (1, T, K, D)
                norms = mx.sqrt(mx.sum(y_each.astype(mx.float32) ** 2, axis=-1))
                contrib = scores.astype(mx.float32) * norms
                y = (y_each * scores[..., None]).sum(axis=-2).astype(y_each.dtype)
                h_out = (h_mid + y).astype(mx.bfloat16)
                mx.eval(h_out, inds, contrib)
                np.add.at(sum_r, np.array(inds[0]).reshape(-1), np.array(contrib[0]).reshape(-1))
                np.add.at(cnt_r, np.array(inds[0]).reshape(-1), 1.0)
            else:
                h_out = (h_mid + layer.mlp(h_ln)).astype(mx.bfloat16)
                mx.eval(h_out)
            h_list[s_idx] = h_out

        # Compute exact REAP score & physically slice this layer's experts!
        mean_r = (sum_r / np.maximum(cnt_r, 1.0)).astype(np.float32)
        reap_scores[li] = mean_r
        freq_counts[li] = cnt_r.astype(np.float32)
        score_eff = mean_r * (cnt_r > 0).astype(np.float32)
        keep_idx = np.sort(np.argsort(-score_eff, kind="stable")[:keep_experts]).astype(np.int32)
        kept_indices_all[li] = keep_idx

        sliced_lw = _slice_quantized_layer_weights(raw_lw, prefix, keep_idx) if is_moe else raw_lw
        writer.add_tensors(sliced_lw)

        del layer, raw_lw, sliced_lw
        _retire_finished_shards(li)

        if (li + 1) % 5 == 0 or li == 0 or li == num_layers - 1:
            dt_l = time.perf_counter() - tl0
            active_e = int((cnt_r > 0).sum())
            print(
                f"  [Layer {li+1:02d}/{num_layers}] active_exp={active_e}/{num_experts} -> kept {keep_experts} "
                f"| {dt_l:.1f}s (elapsed {time.perf_counter()-t0:.0f}s, carved {writer.total_bytes/1e9:.2f} GB)",
                flush=True,
            )

    # 4. Copy final `model.norm.*` and `lm_head.*` untouched and finalize shards + updated config.json!
    head_weights: dict[str, mx.array] = {}
    for sh in non_layer_shards["head"]:
        sd = _get_shard(sh)
        for k, v in sd.items():
            if not k.startswith("model.layers.") and not k.startswith("model.embed_tokens."):
                head_weights[k] = mx.array(v)
    mx.eval(head_weights)
    writer.add_tensors(head_weights)
    del head_weights, h_list
    _retire_finished_shards(num_layers)
    executor.shutdown(wait=False)

    shard_stats = writer.finalize()
    new_cfg = dict(cfg)
    new_cfg["num_experts"] = int(keep_experts)
    (out_path / "config.json").write_text(json.dumps(new_cfg, indent=2))

    if reap_save_path is not None:
        reap_save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            reap_save_path,
            reap_scores=reap_scores,
            freq_counts=freq_counts,
            kept_indices=kept_indices_all,
        )

    orig_gb = round(idx.get("metadata", {}).get("total_size", 0) / 1e9, 3)
    carve_stats = {
        "orig_size_gb": orig_gb,
        "carved_size_gb": shard_stats["total_size_gb"],
        "num_output_shards": shard_stats["num_shards"],
        "orig_experts": num_experts,
        "kept_experts": keep_experts,
        "compression_ratio": round(orig_gb / max(shard_stats["total_size_gb"], 1e-6), 3) if orig_gb > 0 else 0.0,
        "carve_wall_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"Finished O(1)-Shard Streaming REAP Carve: {carve_stats}", flush=True)
    return carve_stats


# =============================================================================
# 2. Unified 6-Benchmark Frontier Evaluator (Math + Exec Code + Tool-Use + Cartridges)
# =============================================================================


def evaluate_frontier_6bench(
    model: nn.Module,
    tokenizer: Any,
    gsm_test: list[dict[str, str]],
    math_test: list[dict[str, str]],
    code_bench: list[dict[str, str]],
    tool_bench: list[dict[str, Any]],
    facts_core_60: list[dict[str, str]],
    facts_lt_60: list[dict[str, str]],
    dossier_c2: dict[str, Any],
    batch_size: int = 8,
    eval_cartridge: bool = True,
) -> dict[str, Any]:
    """Run all 6 frontier intelligence & cartridge benchmarks on any loaded Qwen3-MoE model."""
    # 1. Pure Math: GSM8K
    gsm_prompts = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in gsm_test]
    gsm_texts, gsm_tps = greedy_generate_batched(model, tokenizer, gsm_prompts, max_tokens=512, batch_size=batch_size)
    gsm_ok = sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(gsm_texts, gsm_test))

    # 2. Hard Competition Math: MATH-500
    math_prompts = [format_chat_ids(tokenizer, p["question"], MATH_SYS) for p in math_test]
    math_texts, math_tps = greedy_generate_batched(model, tokenizer, math_prompts, max_tokens=768, batch_size=batch_size)
    math_ok = sum(int(answers_match(extract_final_answer(t), p["gold"])) for t, p in zip(math_texts, math_test))

    # 3. Executable Python Coding (25 real subprocess unit tests!)
    code_sys = "Write clean, self-contained Python 3 code solving the task. Put the final function inside a single ```python code block."
    code_prompts = [format_chat_ids(tokenizer, c["prompt"], code_sys) for c in code_bench]
    code_texts, code_tps = greedy_generate_batched(model, tokenizer, code_prompts, max_tokens=512, batch_size=batch_size)
    code_ok = sum(int(verify_python_solution(t, c["tests"])) for t, c in zip(code_texts, code_bench))

    # 4. Strict JSON Tool-Calling (20 schema-verified calls!)
    tool_prompts = [format_chat_ids(tokenizer, t["prompt"], TOOL_CATALOG_SYSTEM) for t in tool_bench]
    tool_texts, _ = greedy_generate_batched(model, tokenizer, tool_prompts, max_tokens=160, batch_size=batch_size)
    tool_ok = sum(int(verify_tool_call_response(gen, t["tool"], t["args"])) for gen, t in zip(tool_texts, tool_bench))

    # 5. Parametric World Knowledge (120 held-out facts) + In-Context Reading (ExactCopy / MQAR)
    f_core = evaluate_world_facts(model, tokenizer, facts_core_60)
    f_lt = evaluate_world_facts(model, tokenizer, facts_lt_60)
    facts_120_acc = round(0.5 * (f_core["acc"] + f_lt["acc"]), 4)
    facts_120_nll = round(0.5 * (f_core["nll"] + f_lt["nll"]), 4)

    bench = build_full_synthetic_bench(seed=42)
    copy_acc = evaluate_choice_task_mlx(model, tokenizer, bench["exact_copy"], limit=40)
    mqar_acc = evaluate_choice_task_mlx(model, tokenizer, bench["mqar"], limit=40)

    res: dict[str, Any] = {
        "gsm8k_acc": round(gsm_ok / max(len(gsm_test), 1), 4),
        "math500_acc": round(math_ok / max(len(math_test), 1), 4),
        "python_exec_pass1": round(code_ok / max(len(code_bench), 1), 4),
        "json_tool_use_acc": round(tool_ok / max(len(tool_bench), 1), 4),
        "facts_120_acc": facts_120_acc,
        "facts_120_nll": facts_120_nll,
        "exact_copy_acc": copy_acc,
        "mqar_acc": mqar_acc,
        "batched_gsm_tps": round(gsm_tps, 1),
        "batched_math_tps": round(math_tps, 1),
        "batched_code_tps": round(code_tps, 1),
    }

    # 6. Private Dossier INT4 KV Cartridge (24 Direct + 24 Unseen 2-Hop Math!)
    if eval_cartridge:
        cart_int4, cart_st = bake_kv_cartridge(model, tokenizer, dossier_c2["dossier_text"], quantize_bits=4)
        ev_cart = evaluate_private_dossier_suite(model, tokenizer, dossier_c2, cart_int4)
        res["private_cartridge_int4"] = {**cart_st, **ev_cart}
        del cart_int4

    mx.clear_cache()
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="EXP-025: O(1)-Shard Streaming REAP Carving of 235B MoE + 6-Bench Frontier Eval.")
    p.add_argument("--mode", choices=["eval_30b_ref", "carve_and_eval_235b", "eval_carved_only"], required=True)
    p.add_argument("--source-repo", type=str, default="mlx-community/Qwen3-235B-A22B-Instruct-2507-4bit")
    p.add_argument("--model-30b-path", type=str, default="")
    p.add_argument("--carved-dir", type=str, required=True)
    p.add_argument("--math-cache-dir", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--keep-experts", type=int, default=48)
    p.add_argument("--eval-expert-counts", nargs="+", type=int, default=[48, 32, 24, 16])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--gsm-limit", type=int, default=40)
    p.add_argument("--math-limit", type=int, default=40)
    p.add_argument("--keep-raw-shards", action="store_true")
    args = p.parse_args()

    out_path = Path(args.out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / "exp025_summary.json"
    summary: dict[str, Any] = json.loads(summary_file.read_text()) if summary_file.exists() else {}

    _, facts_core_60, facts_lt_60, _ = build_extended_world_knowledge_suite()
    dossier_c2 = build_private_enterprise_dossier()
    code_bench = build_python_coding_bench()
    tool_bench = build_tool_use_bench()
    _, gsm_test, math_test = load_math_benchmarks_from_json(
        args.math_cache_dir, gsm_train_limit=1, gsm_test_limit=args.gsm_limit, math_limit=args.math_limit
    )

    if args.mode == "eval_30b_ref":
        print(f"=== EXP-025 Reference: Untouched Qwen3-30B-A3B-Instruct-2507-4bit ({args.model_30b_path}) ===", flush=True)
        m30, tok30 = mlx_load(args.model_30b_path)
        w_gb = round(model_weight_nbytes(m30) / 1e9, 2)
        ev30 = evaluate_frontier_6bench(
            m30, tok30, gsm_test, math_test, code_bench, tool_bench, facts_core_60, facts_lt_60, dossier_c2, batch_size=16
        )
        summary["ref_qwen3_30b_a3b_untouched"] = {"weight_gb": w_gb, **ev30}
        summary_file.write_text(json.dumps(summary, indent=2))
        print(
            f"  [Ref 30B-A3B ({w_gb} GB)] GSM8K={100*ev30['gsm8k_acc']:.1f}% | MATH500={100*ev30['math500_acc']:.1f}% | "
            f"Code={100*ev30['python_exec_pass1']:.1f}% | ToolJSON={100*ev30['json_tool_use_acc']:.1f}% | "
            f"Facts120={100*ev30['facts_120_acc']:.1f}% | Copy={100*ev30['exact_copy_acc']:.0f}% MQAR={100*ev30['mqar_acc']:.0f}% | "
            f"Cart2Hop={100*ev30['private_cartridge_int4']['heldout_multihop_24_acc']:.1f}% ({ev30['batched_code_tps']} tok/s)",
            flush=True,
        )
        return

    reap_npz_path = out_path / "reap_235b_4pillar_scores.npz"
    if args.mode == "carve_and_eval_235b":
        cal_texts = build_4pillar_reasoning_calibration_texts(Path(args.math_cache_dir) / "gsm8k_train.json")
        carve_stats = stream_carve_qwen3_moe(
            source=args.source_repo,
            out_dir=args.carved_dir,
            cal_texts=cal_texts,
            keep_experts=args.keep_experts,
            max_seq_len=320,
            delete_raw_shards=not args.keep_raw_shards,
            reap_save_path=reap_npz_path,
        )
        summary["carve_235b_stats"] = carve_stats
        summary_file.write_text(json.dumps(summary, indent=2))

    # Load the carved standalone 235B Reasoning Core via native `mlx_lm.load()` & sweep expert counts!
    print(f"\n=== Loading Carved 235B Reasoning Core via native mlx_lm.load({args.carved_dir}) ===", flush=True)
    m235, tok235 = mlx_load(args.carved_dir)
    carved_gb = round(model_weight_nbytes(m235) / 1e9, 2)
    wrapped = install_maskable_moe_wrappers(m235)
    npz = np.load(reap_npz_path)
    reap_scores = npz["reap_scores"]
    freq_counts = npz["freq_counts"]
    kept_base = npz["kept_indices"]  # (94, keep_experts) global expert indices stored in carved_dir!

    # Compute local REAP rank within the kept `keep_experts` slice so we can sub-prune down to 32 / 24 / 16!
    local_scores = np.zeros_like(kept_base, dtype=np.float32)
    for li in range(kept_base.shape[0]):
        g_idx = kept_base[li]
        local_scores[li] = reap_scores[li, g_idx] * (freq_counts[li, g_idx] > 0).astype(np.float32)

    summary.setdefault("carved_235b_pareto", {})
    n_orig_exp = int(reap_scores.shape[1])
    for k_keep in args.eval_expert_counts:
        if k_keep > kept_base.shape[1]:
            continue
        est_gb = round(4.5 + (127.74 * k_keep / n_orig_exp), 2)
        pruned_pct = round(100.0 * (1.0 - k_keep / n_orig_exp), 1)
        if k_keep == kept_base.shape[1]:
            apply_expert_mask(wrapped, None)
        else:
            sub_ratio = 1.0 - (k_keep / float(kept_base.shape[1]))
            sub_kept = select_kept_experts(local_scores, prune_ratio=sub_ratio, min_keep=8)
            apply_expert_mask(wrapped, sub_kept)

        print(f"\n--- Evaluating Carved Qwen3-235B [{k_keep}/{n_orig_exp} experts, -{pruned_pct}%, ~{est_gb} GB] ---", flush=True)
        ev = evaluate_frontier_6bench(
            m235,
            tok235,
            gsm_test,
            math_test,
            code_bench,
            tool_bench,
            facts_core_60,
            facts_lt_60,
            dossier_c2,
            batch_size=args.batch_size,
            eval_cartridge=(k_keep in (args.keep_experts, 32, 16)),
        )
        key = f"experts_{k_keep}_of_{n_orig_exp}"
        summary["carved_235b_pareto"][key] = {
            "kept_experts": k_keep,
            "pruned_pct": pruned_pct,
            "physical_or_est_gb": carved_gb if k_keep == kept_base.shape[1] else est_gb,
            **ev,
        }
        cart_s = (
            f"CartDir={100*ev['private_cartridge_int4']['heldout_direct_24_acc']:.1f}% "
            f"Cart2Hop={100*ev['private_cartridge_int4']['heldout_multihop_24_acc']:.1f}%"
            if "private_cartridge_int4" in ev
            else ""
        )
        print(
            f"  [235B -> {k_keep:2d}/128 (~{est_gb:.1f} GB)] GSM8K={100*ev['gsm8k_acc']:5.1f}% | MATH500={100*ev['math500_acc']:5.1f}% | "
            f"Code={100*ev['python_exec_pass1']:5.1f}% | ToolJSON={100*ev['json_tool_use_acc']:5.1f}% | "
            f"Facts120={100*ev['facts_120_acc']:5.1f}% | Copy={100*ev['exact_copy_acc']:3.0f}% MQAR={100*ev['mqar_acc']:3.0f}% | "
            f"{cart_s} ({ev['batched_code_tps']} tok/s)",
            flush=True,
        )
        summary_file.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
