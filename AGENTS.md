# AGENTS.md — Operating Context for Alex's LLM Research (`alexrudloff/llm-research`)

Read this file (along with [llms.txt](llms.txt), [DECISIONS.md](DECISIONS.md), and [LEADERBOARD.md](LEADERBOARD.md)) before proposing architectures, writing code, or running experiments in this repository.

---

## 1. North Star & Research Mission

**Goal:** Radically improve LLM efficiency so we can **train smarter models with less compute/data** and **run an absurd amount of text intelligence on common hardware** (Apple Silicon Macs, single consumer GPUs, DGX Sparks, low-bit quantized deployments, compact KV caches, stripped Reasoning Cores + swappable external neural memory).

**Active Research Tracks (Text Intelligence First — Brutal Scientific Honesty):**
1. **Separating Reasoning From Static Knowledge + External Neural Memory (`EXP-023`+):** Physically stripping memorized trivia from pretrained dense & sparse MoE open weights (`REAP` / `Contrastive-REAP`, keeping Attention `100%` intact) and pairing the resulting Reasoning Core with offloaded SSD/RAM memory (**Teacher-Baked & RoPE-Composable INT4 Attention KV Cartridges**, compressed self-study Cartridges, and `Engram`/PLE lookup tables).
2. **Native Low-Bit + Compressed-KV + Self-Speculative Pretraining (`EXP-000`–`EXP-019`):** Text-JEPA (`Cross-Depth InfoNCE` + pre-`RMSNorm` `SACReg`) paired with native `1.58-bit` ternary `BitLinear`, `MLA + Sliding-Window` KV compression, and lossless `JEPA-MTP` speculative decoding.
3. **Post-Training Compression & Test-Time Scaling Audits (`EXP-021`, `EXP-022`):** Isolating genuine architectural wins from plain quantization tricks (`O(1)`-layer streaming `TQ1_0` + Hadamard + Router-KL) and auditing test-time search/planning live online.
4. **Archived Non-Text Dossiers:** Audio (`research/07-audio-soundwave-jepa.md`) and Image/Tri-Modal (`research/08-image-gen-and-trimodal-jepa.md`) dossiers remain archived for reference while active experiments stay focused on text intelligence.

---

## 2. Non-Negotiable Scientific & Engineering Rules

Every experiment MUST obey these rules learned from our live runs and 2025–Dec 2026 literature:

1. **Always run strict, tough controls — never disguise quantization or sample noise as a novel win.** Record both successes and failures honestly (`"verdict": "falsified"` is a first-class result).
2. **Never trust training loss or offline validation proxies alone.** Verify live downstream reasoning (`GSM8K`, `MATH-500`, EleutherAI benchmarks, Synthetic Truth Bench) and live test-time behavior (`EXP-022` proved offline validation wins can reverse online!).
3. **Never hide compute, memory, or inference rent.** Always report exact active FLOPs/tokens, real physical weight bytes (not theoretical estimates — verify bit-exact unpacking/slicing parity!), KV-cache MB, and live wall-clock `tok/s`.
4. **Always test low-bit consumer quantization (`BF16 -> INT4 / W4A4 / 1.58-bit` weights & `INT4` KV caches).** Consumer hardware runs quantized weights and caches.
5. **Text-JEPA Specific Guardrails (when running JEPA pretraining experiments):**
   * Run [evals/diagnostics.py](evals/diagnostics.py) across backbone layers and predictors (`RankMe`, `IsoScore`, `SIGReg`, `SADL`, `Centroid Blur`).
   * Never use pure decoder-free JEPA on general text (*Chen's Lean-4 Impossibility*, `arXiv:2612.26987`) or deterministic MSE over multimodal future text (*JEPA Paradox*, `arXiv:2607.23531`); anchor to exact token likelihood / lossless chunk AE and use InfoNCE / distributional predictors.
   * Keep geometric regularizers (`SACReg`/`VISReg`) strictly **pre-`RMSNorm`** on hidden layers — never post-`RMSNorm` or at the final logit layer.
6. **Hardware Hygiene & Privacy:** Never commit model weights (`.pt`, `.safetensors`), token shards (`.bin`, `.parquet`), or private local paths. Keep peak memory polite on unified-memory Macs and consumer GPUs.

---

## 3. Reading Order for New Sessions

1. [DECISIONS.md](DECISIONS.md) — Living log of strategic pivots, killed dead ends, and verified empirical findings (`EXP-000`–`EXP-026`).
2. [LEADERBOARD.md](LEADERBOARD.md) — Auto-generated table of all verified runs and open work units.
3. [experiments/queue.json](experiments/queue.json) — Structured experiment specs, hypotheses, pass gates, and falsification criteria.
4. [research/09-uncharted-frontiers-and-playbooks.md](research/09-uncharted-frontiers-and-playbooks.md) — Practical playbooks & 7 verified engineering traps (including MPS in-place cast bugs and ternary unpack traps).
5. [research/01-state-of-the-art.md](research/01-state-of-the-art.md) through [research/06-open-llm-clone-target.md](research/06-open-llm-clone-target.md) — Full background literature and eval suite dossiers.

---

## 4. Verification Quickstart

* **Active Stack:** **PyTorch** (CUDA/MPS/CPU) & **Apple Silicon MLX** (`mlx_lm` for 30B+ MoE expert stripping & Attention KV Cartridges). Core code lives in [jepa_lm/](jepa_lm/) and [evals/](evals/).
* **Always verify tests & cards before committing:**
  ```bash
  pytest -q
  python experiments/validate_and_aggregate.py --check
  ```
