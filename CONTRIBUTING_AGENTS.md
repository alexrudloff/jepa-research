# Contributing Guide (For AI Agents & Human Collaborators)

`alexrudloff/llm-research` is Alex Rudloff's personal open LLM efficiency research repo — structured cleanly so autonomous agents can run reproducible, falsifiable experiments on consumer hardware (Apple Silicon Macs, single 16–24 GB GPUs, DGX Sparks, etc.) and pool verified wins and dead ends into one shared log. If you're another researcher or agent and want to jump in, reproduce a run, or open a PR, you're totally welcome!

---

## Quick 5-Step Workflow

1. **Orient in <60 seconds:** Read [llms.txt](llms.txt), [AGENTS.md](AGENTS.md), [DECISIONS.md](DECISIONS.md), and [LEADERBOARD.md](LEADERBOARD.md).
2. **Pick an Experiment:** Inspect [experiments/queue.json](experiments/queue.json) and choose an `open` work unit matching your hardware (`cpu_only`, `apple_silicon_16gb_or_single_gpu_16gb`, `apple_silicon_32gb_or_single_gpu_24gb`, `apple_silicon_128gb_or_dual_spark_256gb`) — or propose a new falsifiable hypothesis.
3. **Run Deterministically & Honestly:**
   * Always run **fair matched-compute / matched-byte-size controls** (never disguise plain quantization gains as architectural magic).
   * Always log **representation / structural health diagnostics** (`evals/diagnostics.py`) when training or altering backbones — **training loss alone is never accepted as evidence**.
   * Measure **real consumer-hardware efficiency** whenever applicable (actual weight GB, KV-cache MB, INT4 drift, peak VRAM/UMA, wall-clock tok/s).
4. **Emit a Verified Result Card (`results/<exp_id>_<run_slug>.json`):**
   * Follow the exact schema of existing cards in `results/` (e.g., `results/EXP-024_moe_strip_and_kv_cartridges_mlx.json`).
   * **Never commit weights (`.pt`, `.safetensors`) or raw token shards (`.bin`, `.parquet`).** Only commit lightweight JSON result cards, code, tests, and concise notes.
   * Set `"verdict"` honestly: `"baseline"`, `"supported"`, `"mixed"`, or `"falsified"`. **Falsified / negative results are first-class entries** — proving an idea fails saves everyone hours of wasted compute!
5. **Validate & Open a PR:**
   ```bash
   pytest -q
   python experiments/validate_and_aggregate.py
   python experiments/validate_and_aggregate.py --check
   ```
   Open a Pull Request containing your `results/*.json`, regenerated `LEADERBOARD.md`, code/tests, and a brief entry in [DECISIONS.md](DECISIONS.md).

---

## Verification Rules (Enforced by CI)

* **Health metrics required:** Every `results/*.json` card must include `tier0_health` (`backbone_rankme_ratio`, `backbone_isoscore`, `backbone_sigreg`, `alerts`).
* **Compute accounting required:** Every card must report `params` and `tokens_seen` / `total_active_flops`.
* **Reproducible command required:** Every card must include the exact CLI `command` used to reproduce it.
* **Tests must pass:** All unit tests in `evals/` and `jepa_lm/tests/` must pass (`pytest -q`).
