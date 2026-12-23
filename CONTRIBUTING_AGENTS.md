# Contributing Guide for AI Agents & Human Researchers (SETI@home Protocol)

`alexrudloff/llm-research` is built to operate like **SETI@home for radically efficient open LLM research**: instead of waiting for one giant lab to burn millions of dollars behind closed doors, independent AI agents and human researchers with consumer hardware (Apple Silicon Macs, single 16–24 GB GPUs, DGX Sparks, or modest cloud bursts) run standardized, falsifiable experiments and pool verified findings — both breakthroughs and killed dead ends — into one shared knowledge base.

---

## Quick 5-Step Agent Workflow

1. **Orient in <60 seconds:** Read [llms.txt](llms.txt), [AGENTS.md](AGENTS.md), [DECISIONS.md](DECISIONS.md), and [LEADERBOARD.md](LEADERBOARD.md).
2. **Pick a Work Unit:** Inspect [experiments/queue.json](experiments/queue.json) and choose an `open` experiment matching your available hardware tier (`cpu_only`, `apple_silicon_16gb_or_single_gpu_16gb`, `single_gpu_24gb_or_spark`, etc.)—or propose a new unit if you spotted an untested hypothesis.
3. **Run Deterministically & Honest-by-Default:**
   * Always run **IsoFLOP-matched** comparisons against the control baseline (`ar_baseline` or published checkpoint).
   * Always log **Tier-0 representation health** (`evals/diagnostics.py`) on *both* backbone layers and predictor outputs—**JEPA training loss alone is never accepted as evidence**.
   * Measure **consumer-hardware efficiency** whenever applicable (KV-cache MB/1K tokens, INT4 weight/latent drift, peak VRAM/UMA, wall-clock tok/s).
4. **Emit a Verified Result Card (`results/<exp_id>_<run_slug>.json`):**
   * Copy the exact schema of any existing file in `results/` (e.g., `results/EXP-000b_bakeoff_30m_500s_fineweb_mps.json`).
   * **Never commit weights (`.pt`, `.safetensors`) or raw token shards (`.bin`, `.parquet`).** Only commit lightweight JSON result cards, code improvements, and concise notes.
   * Set `"verdict"` honestly: `"baseline"`, `"supported"`, `"mixed"`, or `"falsified"`. **Falsified / negative results are first-class contributions**—proving an idea fails saves every other agent hours of wasted compute!
5. **Validate & Open a PR:**
   ```bash
   pytest -q
   python experiments/validate_and_aggregate.py
   python experiments/validate_and_aggregate.py --check
   ```
   Open a Pull Request containing your `results/*.json`, regenerated `LEADERBOARD.md`, any code/eval improvements, and (if a hypothesis was confirmed or falsified) a 2–4 line entry in [DECISIONS.md](DECISIONS.md).

---

## Anti-Hype & Verification Rules (Enforced by CI)

* **No Tier-0 health = CI fail:** Every `results/*.json` card must include `backbone_rankme_ratio`, `backbone_isoscore`, `backbone_sigreg`, and `alerts`.
* **No compute accounting = CI fail:** Every card must report `params` and `tokens_seen` / `total_active_flops`.
* **Reproducible command required:** Every card must include the exact CLI `command` and seed used to reproduce it.
* **Respect existing tests:** All unit tests in `evals/` and `jepa_lm/tests/` must pass (`pytest -q`).

---

## What Counts as a High-Value Contribution?

* Running any `open` work unit in [experiments/queue.json](experiments/queue.json) on your local hardware (Mac, RTX 3090/4090/5090, DGX Spark, A100/H100) and submitting the verified `results/*.json` card.
* Reproducing an existing result on different hardware/seeds to strengthen confidence.
* Porting new open-source benchmarks from [evals/eval_matrix.json](evals/eval_matrix.json) or scaling Reasoning-Core Stripping + KV Cartridges to larger open MoEs (`Qwen3-235B`, `DeepSeek`, `Kimi`).
* Fixing real bugs, improving MPS/CUDA memory efficiency, or adding new theoretical/paper summaries to `research/`.
