# llm-research

> **SETI@home for Radically Efficient Open LLM Research:** An agent-readable, falsification-first open research repository focused on **running an absurd amount of text intelligence on common hardware** (Apple Silicon Macs, single consumer GPUs, and DGX Sparks) — spanning Text-JEPA, native `1.58-bit` / KV-compressed / self-speculative pretraining, MoE quantization, test-time planning, **separating reasoning from knowledge**, and **Attention KV Cartridges**.

[![Verify Diagnostics, Models & Experiment Cards](https://github.com/alexrudloff/llm-research/actions/workflows/verify.yml/badge.svg)](https://github.com/alexrudloff/llm-research/actions/workflows/verify.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Docs License: CC BY-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--SA%204.0-lightgrey.svg)](LICENSE-DOCS)

---

## For AI Agents & Contributors — Start Here

This repo is engineered so **autonomous coding/research agents and humans** can drop in, learn every confirmed win and falsified dead end in minutes, claim an open experiment matching their hardware, and submit a CI-verified result PR:

1. **Machine-readable index:** [llms.txt](llms.txt)
2. **Agent operating rules & scientific guardrails:** [AGENTS.md](AGENTS.md)
3. **How to run an experiment & open a PR (SETI@home protocol):** [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md)
4. **Experiment queue (completed, active & open frontier work units):** [experiments/queue.json](experiments/queue.json)
5. **Live verified scoreboard (both breakthroughs AND falsified dead ends):** [LEADERBOARD.md](LEADERBOARD.md)
6. **Living research & decision log:** [DECISIONS.md](DECISIONS.md)

---

## Research Evolution & Core Thesis (December 2026)

We started with a laser focus on **Text-JEPA** (`EXP-000`–`EXP-022`), then expanded to the broader architecture of **efficient text intelligence on common hardware** (`EXP-023`+) as empirical falsifications drew sharp boundaries around what actually works:

1. **Where Text-JEPA genuinely wins (`EXP-001`–`EXP-019`):** From-scratch training with Multi-Timescale Cross-Depth InfoNCE JEPA + pre-`RMSNorm` `SACReg` yields real `1.4×–1.7×` early token efficiency, eliminates narrow-cone activation outliers (`SIGReg` `27×` cleaner), and makes **native `1.58-bit` ternary weights + `14×` smaller MLA/SW KV + `2.2×–2.5×` lossless `JEPA-MTP` speculative decode** beat full-precision `W4A4` AR by `-117.7 PPL` at `0.9865×` training FLOPs.
2. **Where bolt-on JEPA failed — killed fast (`EXP-021`, `EXP-022`):**
   - **Pretrained MoE `1.58-bit` PTQ (`EXP-021`):** Low-rank JEPA critics starved non-projected residual dimensions (`35.60 PPL` vs pure non-JEPA Hadamard + MSE + Router-KL **`18.95 PPL`** on `OLMoE-1B-7B`).
   - **Plug-in `LR-JEPA` math planner (`EXP-022`):** Beat matched Non-JEPA PRMs on *every offline metric*, yet **lost live online** on `GSM8K` (`44%` vs `51%` Direct PRM / `52%` Majority Vote) and `MATH-500` (`31.7%` vs `33.3%` 1× Greedy) — reproducing the `jsmy-CTH` gap between offline latent predictability and online decision value.
3. **The Order-of-Magnitude Frontier (`EXP-023`–`EXP-026`):** Frontier LLMs spend 70%–90% of their weights memorizing static world trivia instead of reasoning. Our active frontier is **carving pretrained open weights down into compact, pure Reasoning Cores** (via Contrastive MLP / MoE Expert Stripping + `1.58–4 bit` quant, keeping Attention `100%` intact) paired with **offloaded RAM/SSD neural memory** (**Attention KV Cartridges**, `INT4`/Self-Study compressed caches, and `Engram`/PLE lookup tables).

---

## Headline Verified Findings in `results/`

### Track A — Separating Reasoning From Knowledge & External Neural Memory (`EXP-023`+)
* **BREAKTHROUGH — 30.5B 128-Expert MoE Reasoning-Core Stripping (`17.18 GB → 9.02 GB / ~5 GB`) + Cross-Core Teacher-Baked INT4 KV Cartridges (`EXP-024`, `Qwen3-30B-A3B-Instruct-2507-4bit`, MLX Metal, zero retraining):**
  - **50% Experts Physically Deleted (`17.18 → 9.02 GB`, `0.000000` max logit diff, `309.4 tok/s`):** `reap_trivia` kept `90.8%` world facts while destroying `MATH-500` (`53.3% → 3.3%`); exact **`reap_reasoning`** preserved **`100%` of full 30.5B `GSM8K` (`92.5%`)**, **`87.5%` of `MATH-500` (`46.7%`)**, and **`100%` Copy/MQAR** (while `freq_reasoning` wiped `98.2%` of facts down to `1.7%` and still hit `95.0%` GSM8K!).
  - **75% Experts Deleted (`32/128`, `~5.0 GB`):** Exact **`reap_reasoning` still held `87.5%` GSM8K (`94.6%` of 30.5B!) and `100%` Copy/MQAR** despite wiping `99.1%` of world facts (`0.8%` bare) — while naive `freq_reasoning` collapsed to `7.5%`.
  - **Attention KV Cartridges & Cross-Core Teacher-Baked Discovery:** Native INT4 Cartridges (`35–42 MB`) rescued **`100.0%` (`80/80`)** of forgotten facts on the `9.02 GB` core and hit **`100%` Direct / `91.7%` unseen 2-hop private math**. Even better, a **Teacher-Baked INT4 Cartridge** (prefilled *once* by the full 30.5B teacher, zero re-prefill!) snapped straight into the `9.02 GB` core (**`95.8%` Direct / `91.7%` 2-hop math**) and into the **`~5.0 GB` (`75%`) core (`87.5%` Direct / `79.2%` 2-hop math — `+33.4 pp` better than the 75% core's own native KV Cartridge!)**. *(Honest failure logged: quick `150`-step `128`-slot trained Cartridge overfitted `72` static templates → `0%` reversed/2-hop.)*
* **REASONING-VS-KNOWLEDGE DOUBLE DISSOCIATION + PLATO'S KEY AUDIT (`EXP-023`, `Qwen2.5-1.5B-Instruct`, zero retraining):** Physically pruning `20%` of MLP neurons (Attention `100%` intact, `0` gradient steps) produced a clean double dissociation: `trivia_cal` preserved **`71.7%` world facts** (`93.5%` retained) while destroying math (`GSM8K 38.3% → 1.7%`), whereas our novel **`contrastive_strip`** (`I_reason / (I_trivia + ε)^0.35`) **wiped out 87% of world trivia (`76.7% → 10.0%`)** while keeping **`91.3%` of GSM8K (`35.0%`)** and **`100%` ExactCopy/MQAR** (Attention-driven in-context reading held `100%` Copy & `100%` MQAR even at **`50%` MLP pruned**!). Full-rank (`N_cal=2605`) **Plato's Key** reproduced **`65.0%` entity swap at `L04`** (`50.0%` even in **`256-D` = `512 B/fact`** at `L12`) on untouched `0%`, yet **falsified as a fact bank for stripped cores (`0%–3.7%` rescue)** because Plato's Key injects entity *keys* (`"France"`), not the deleted MLP *values* (`"Paris"`).

### Track B — Honest Falsifications of Bolt-On JEPA (`EXP-021`, `EXP-022`)
* **FALSIFIED — Plug-In `LR-JEPA` World-Model Planner Wins Offline Yet Loses Live Online (`EXP-022`, `Qwen2.5-1.5B-Instruct`, `GSM8K` + OOD `MATH-500`):** `2.8M`-param `LR-JEPA` (`dyn_cos=0.8183`, `SIGReg`, 2-step latent imagination) beat both `2.1M`-param Non-JEPA Direct PRMs on every offline metric (`0.0659` vs `0.0730` MSE, `83.7%` vs `81.8%`), yet lost online on `GSM8K` (`44%` full / `42%` prefix vs `51%` Direct Full PRM & `52%` Majority Vote) and trailed `1×` Greedy (`33.3%`) on OOD `MATH-500` (`31.7%` / `21.7%`).
* **FALSIFIED — Layerwise JEPA Fails for Pretrained `1.58-Bit` MoE Compression (`EXP-021`, `OLMoE-1B-7B` 6.9B 64-expert MoE, `13.2 → 2.2 GB` `TQ1_0`):** At identical `1.58-bit` `TQ1_0` byte size (`1,296 MB` MoE experts, `0.0` unpack error), steering ternary recovery through a frozen Cross-Depth JEPA critic (**`35.60 PPL`**, `LAMBADA 15.6%`, `MQAR 47.5%`) lost to pure non-JEPA Hadamard + full-space MSE + next-layer MoE Router-KL (**`18.95 PPL`**, `3.8×` lower L15 MSE; vs `7,433` RTN PTQ, `38.90` Hadamard PTQ, `10.35` BF16 ceiling).

### Track C — From-Scratch Text-JEPA & Native `1.58-Bit` Triple-Crown Pretraining (`EXP-000`–`EXP-019`)
* **50M-Token 135M Triple-Crown Showdown (`EXP-019`, `45.67 PFLOPs`, `seq_len=512`, identical `lr=8e-4`):** `0.9865×` *cheaper* train FLOPs/step than AR, **`10.4×` smaller `1.58-bit` backbone** (`19.51` vs `202.5 MB`), **`13.8×` smaller KV@4K** (`6.52` vs `90.0 MB` / `14.8×` @32K), **`2.50 tok/call` (`2.02×–2.17×` lossless decode)**, `0` alerts. Beat full-KV 16-bit BF16 `SmolLM2-135M` AR on 5-task EleutherAI bench (`37.32%` vs `36.92%` BF16 AR / `36.56%` `W4A4` AR) and crushed `W4A4` AR (`225.3 PPL`) by **`-117.7 PPL`** natively (`107.6 PPL`) and **`-72.1 PPL`** at `W1.58A4` (`153.2 PPL`, `27.4×` cleaner `SIGReg`). Honest tradeoffs: `+0.096 NLL` raw PPL gap vs 16-bit BF16 AR (`97.7 PPL`) and verbatim `Exact Copy` regression (`42.5%` vs `97.5%`).
* **135M & 30M Triple-Crown + Native `1.58-Bit` `JEPA-BitNet` (`EXP-013`–`EXP-018`):** Multi-timescale Cross-Depth Pyramid JEPA + all-layer pre-`RMSNorm` `SACReg` swept `5/5` checkpoints at 135M (`EXP-018`: `-75.7 PPL` vs matched-LR BF16 AR, `1.67×` early token efficiency; `EXP-015`: `-49.4 PPL` vs 1.58-bit AR, `10.0×` packed backbone with `<0.0004` NLL unpack parity).
* **Cross-Depth InfoNCE JEPA + Official `SmolLM2-135M` Retrofit (`EXP-001`, `EXP-005`, `EXP-006`, `EXP-009a/b/c`)** and **$K=4$ `LosslessChunkAE` / `HC-JEPA` (`EXP-000a`, `EXP-002`)**: `99.85%` BF16 / `99.84%` INT4 chunk reconstruction; `EXP-009b` broke `SmolLM2-135M`'s shipped `99.2%` outlier cone down to `5.5%` and lifted `MQAR +15 pp`, `Entity +10 pp`, `Flip-Flop +10 pp`.

---

## Repository Map

| Path | Contents |
| :--- | :--- |
| [AGENTS.md](AGENTS.md) | Agent operating rules, scientific guardrails, and reading order. |
| [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md) | SETI@home distributed experiment & PR workflow for agents and humans. |
| [LEADERBOARD.md](LEADERBOARD.md) | Auto-generated scoreboard of all verified positive, mixed, and falsified runs. |
| [DECISIONS.md](DECISIONS.md) | Living research & decision log capturing insights, pivots, and empirical findings. |
| [experiments/queue.json](experiments/queue.json) | Structured experiment queue (completed, active, deferred & open work units). |
| [experiments/validate_and_aggregate.py](experiments/validate_and_aggregate.py) | CI validator enforcing Tier-0 health + compute accounting and regenerating `LEADERBOARD.md`. |
| [results/](results/) | Verified lightweight JSON result cards from all completed experiments. |
| [research/](research/) | Literature dossiers (2022–Dec 2026) covering Text-JEPA, failure modes, eval suites, retrofitting playbooks & engineering traps (`01`–`09`). |
| [evals/](evals/) | Tier-0 geometry diagnostics (`diagnostics.py`), Synthetic Truth Bench (`synthetic_probes.py`), and 6-task EleutherAI runner (`downstream_bench.py`). |
| [jepa_lm/](jepa_lm/) | Portable PyTorch (CUDA/MPS/CPU) & Apple Silicon MLX code for `SmolLM2`/Triple-Crown JEPA, `OLMoE` `TQ1_0` streaming, `LR-JEPA`, Contrastive MLP stripping, Plato's Key, and `Qwen3-30B-A3B` MoE Stripping + KV Cartridges (`exp024_*`). |

---

## Quickstart

```bash
git clone https://github.com/alexrudloff/llm-research.git
cd llm-research
pip install -e ".[torch,dev]"  # or add `mlx` on Apple Silicon

# 1. Verify all 54 unit tests & result cards
pytest -q
python experiments/validate_and_aggregate.py --check

# 2. Fast offline 7-variant IsoFLOP smoke bake-off (~25s on CPU)
python -m jepa_lm.train_bakeoff --preset tiny --steps 80 --batch-size 16 --seq-len 128

# 3. Pick any open work unit from experiments/queue.json and submit a PR!
```

---

## License (Reciprocal / Share-Alike)

* **Code (`jepa_lm/`, `evals/`, `experiments/`, scripts):** Licensed under the **GNU Affero General Public License v3.0 ([LICENSE](LICENSE))** — if you modify and distribute this code *or* run a modified version as a network/API service, you must release your source modifications under AGPL-3.0 too.
* **Research Dossiers, Experiment Cards & Documentation (`research/`, `results/`, `DECISIONS.md`, `LEADERBOARD.md`):** Licensed under **Creative Commons Attribution-ShareAlike 4.0 International ([LICENSE-DOCS](LICENSE-DOCS))** — derivative works and adaptations must attribute this repository and be shared under the same ShareAlike terms.
