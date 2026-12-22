"""Data loading for FineWeb-Edu / SmolLM2 packed shards and offline branching text corpora."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterator

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch


class MemmapTokenDataset:
    """Zero-copy uint16/uint32 packed token shard loader (standard NanoGPT/OLMo format)."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        dtype: np.dtype = np.uint16,
        max_tokens: int | None = None,
    ) -> None:
        self.path = Path(bin_path)
        self.seq_len = seq_len
        raw = np.memmap(self.path, dtype=dtype, mode="r")
        self.data = raw[:max_tokens] if (max_tokens is not None and max_tokens > 0) else raw
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"Shard {self.path} too small ({len(self.data)} tokens) for seq_len={seq_len}")

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        max_start = len(self.data) - self.seq_len
        starts = rng.integers(0, max_start, size=batch_size)
        batch = np.stack([self.data[s : s + self.seq_len].astype(np.int64) for s in starts], axis=0)
        # Never use non_blocking=True on unpinned temporary numpy buffers (can race with GC on MPS!)
        return torch.from_numpy(batch).to(device=device)


class SyntheticBranchingCorpus:
    """Offline structured multi-branching token corpus for instant Step-2 JEPA Paradox tests.

    Generates sequences from K latent topics with explicit branching grammatical templates
    (so every prefix has high conditional multiplicity, faithfully reproducing the JEPA Paradox
    at tiny scale without downloading external datasets).
    """

    def __init__(
        self,
        vocab_size: int = 1024,
        num_tokens: int = 200_000,
        seq_len: int = 128,
        seed: int = 0,
    ) -> None:
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        rng = np.random.default_rng(seed)

        # Partition vocabulary into 8 semantic topic blocks + 16 shared syntax/control tokens
        n_topics = 8
        ctrl_offset = 16
        per_topic = max((vocab_size - ctrl_offset) // n_topics, 16)

        tokens: list[int] = []
        while len(tokens) < num_tokens:
            topic = int(rng.integers(0, n_topics))
            base = ctrl_offset + topic * per_topic
            # Topic header + 4-token structured phrases with 4 valid branching continuations
            doc_len = int(rng.integers(32, 96))
            phrase_state = int(rng.integers(0, 4))
            tokens.append(topic)  # Topic cue token in [0..7]
            for _ in range(doc_len // 4):
                # Deterministic syntax slot + multimodal semantic branch (4 valid choices)
                branch = int(rng.integers(0, 4))
                chunk_start = base + ((phrase_state * 4 + branch) % max(per_topic - 4, 1))
                tokens.extend([
                    int(8 + phrase_state),  # syntax marker
                    int(min(chunk_start, vocab_size - 1)),
                    int(min(chunk_start + 1, vocab_size - 1)),
                    int(min(chunk_start + 2, vocab_size - 1)),
                ])
                phrase_state = (phrase_state + 1 + (branch % 2)) % 4
            tokens.append(15)  # EOS marker

        self.tokens = np.asarray(tokens[:num_tokens], dtype=np.int64)

    def sample_batch(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        max_start = len(self.tokens) - self.seq_len
        starts = rng.integers(0, max_start, size=batch_size)
        batch = np.stack([self.tokens[s : s + self.seq_len] for s in starts], axis=0)
        return torch.from_numpy(batch).to(device=device)


def prepare_fineweb_edu_shards(
    out_dir: str | Path,
    tokenizer_name: str = "HuggingFaceTB/SmolLM2-135M",
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    parquet_filename: str = "sample/10BT/000_00000.parquet",
    train_tokens: int = 20_000_000,
    val_tokens: int = 1_000_000,
) -> tuple[Path, Path]:
    """Download a FineWeb-Edu parquet shard via huggingface_hub + polars and pack uint16 .bin files.

    Requires zero `datasets` dependency — uses `huggingface_hub`, `polars`, and `tokenizers`.
    """
    import polars as pl
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def _hf_get(repo_id: str, filename: str, repo_type: str | None = None) -> str:
        kw = {"repo_type": repo_type} if repo_type else {}
        try:
            return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True, **kw)
        except Exception:
            return hf_hub_download(repo_id=repo_id, filename=filename, **kw)

    tok_path = _hf_get(tokenizer_name, "tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    eos_id = tok.token_to_id("<|endoftext|>")
    if eos_id is None:
        eos_id = 0

    pq_path = _hf_get(dataset_name, parquet_filename, repo_type="dataset")
    df = pl.read_parquet(pq_path, columns=["text"])
    texts = df["text"].to_list()

    total_needed = val_tokens + train_tokens
    buf = np.empty(total_needed, dtype=np.uint16)
    pos = 0
    batch_sz = 256
    for i in range(0, len(texts), batch_sz):
        if pos >= total_needed:
            break
        encs = tok.encode_batch(texts[i : i + batch_sz])
        for enc in encs:
            ids = enc.ids
            take = min(len(ids), total_needed - pos)
            if take > 0:
                buf[pos : pos + take] = np.asarray(ids[:take], dtype=np.uint16)
                pos += take
            if pos < total_needed:
                buf[pos] = np.uint16(eos_id)
                pos += 1
            if pos >= total_needed:
                break

    if pos < total_needed:
        raise RuntimeError(f"Parquet file only yielded {pos:,} tokens, needed {total_needed:,}")

    val_path = out / "val.bin"
    train_path = out / "train.bin"
    buf[:val_tokens].tofile(val_path)
    buf[val_tokens:total_needed].tofile(train_path)
    return train_path, val_path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Download & pack FineWeb-Edu shards with SmolLM2 tokenizer.")
    p.add_argument("--out-dir", type=str, default="data/fineweb_edu_20m")
    p.add_argument("--train-tokens", type=int, default=20_000_000)
    p.add_argument("--val-tokens", type=int, default=1_000_000)
    p.add_argument("--parquet", type=str, default="sample/10BT/000_00000.parquet")
    args = p.parse_args()
    tr, va = prepare_fineweb_edu_shards(
        args.out_dir,
        parquet_filename=args.parquet,
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
    )
    print(f"Wrote train={tr} ({args.train_tokens:,} tok), val={va} ({args.val_tokens:,} tok)")
