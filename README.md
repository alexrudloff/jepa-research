# Alex's LLM Research (`llm-research`)

> **Alex's open LLM efficiency research lab:** Hands-on, falsification-first experiments on **running an absurd amount of text intelligence on common hardware** (Apple Silicon Macs, single consumer GPUs, and DGX Sparks) — covering Reasoning-Core Stripping, Attention KV Cartridges, native `1.58-bit` / compressed-KV / self-speculative pretraining, MoE quantization, and Text-JEPA.
>
> Everything here is structured so both AI agents and humans can pick up the full context in minutes. Anyone who wants to reproduce a run, challenge a claim, or grab an open experiment and submit a PR is welcome to jump in.

[![Verify Diagnostics, Models & Experiment Cards](https://github.com/alexrudloff/llm-research/actions/workflows/verify.yml/badge.svg)](https://github.com/alexrudloff/llm-research/actions/workflows/verify.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Docs License: CC BY-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--SA%204.0-lightgrey.svg)](LICENSE-DOCS)

---

## Start Here (For Humans & AI Agents)

1. **Machine-readable index:** [llms.txt](llms.txt)
2. **Operating rules & scientific guardrails:** [AGENTS.md](AGENTS.md)
3. **How to run an experiment & contribute:** [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md)
4. **Experiment queue (completed, active & open experiments):** [experiments/queue.json](experiments/queue.json)
5. **Live verified scoreboard (both wins AND falsified dead ends):** [LEADERBOARD.md](LEADERBOARD.md)
6. **Living research & decision log:** [DECISIONS.md](DECISIONS.md)

---

## What We're Testing & What We've Learned (December 2026)

This repo tracks empirical experiments — recording **both breakthroughs and dead ends honestly** — across three main tracks:

1. **Separating Reasoning From Static Knowledge + External Neural Memory (`EXP-023`+):** Frontier LLMs spend 70%–90% of their weights memorizing static trivia instead of reasoning. Our active frontier is **carving pretrained open weights down into compact Reasoning Cores** (via Contrastive MLP / MoE REAP expert stripping, keeping Attention `100%` intact) paired with **swappable SSD/RAM external memory** (**Teacher-Baked & RoPE-Composable INT4 Attention KV Cartridges** and `Engram`/PLE lookup tables).
2. **Honest Falsifications of Bolt-On JEPA (`EXP-021`, `EXP-022`):**
   - **Pretrained MoE `1.58-bit` PTQ (`EXP-021`):** Layerwise low-rank JEPA critics starved non-projected residual dimensions (`35.60 PPL` vs pure non-JEPA Hadamard + MSE + Router-KL **`18.95 PPL`** on `OLMoE-1B-7B`).
   - **Plug-in `LR-JEPA` math planner (`EXP-022`):** Beat matched Non-JEPA PRMs on *every offline metric*, yet **lost live online** on `GSM8K` (`44%` vs `51%` Direct PRM / `52%` Majority Vote) and `MATH-500` (`31.7%` vs `33.3%` 1× Greedy) — reproducing the `jsmy-CTH` gap between offline latent predictability and online decision value.
3. **From-Scratch Text-JEPA & Native `1.58-Bit` Triple-Crown Pretraining (`EXP-000`–`EXP-019`):** Where Text-JEPA *did* genuinely win — Multi-Timescale Cross-Depth InfoNCE + pre-`RMSNorm` `SACReg` delivered `1.4×–1.7×` early token efficiency, `27×` cleaner `SIGReg`, and made **native `1.58-bit` ternary weights + `14×` smaller MLA/SW KV + `2.2×–2.5×` lossless `JEPA-MTP` speculative decode** beat `W4A4` AR by `-117.7 PPL` at `0.9865×` train FLOPs.

---

## Headline Verified Findings in `results/`

### Track A — Separating Reasoning From Knowledge & Attention KV Cartridges (`EXP-023`+)
* **BREAKTHROUGH / MIXED — First Dissection of Qwen 4 (`Qwen4-35B-A3B`, `62.05 GB`): `50%` REAP Carving Beats Untouched Qwen 4 at Half RAM (`20.99 GB`) + `100%/100%` Hybrid DeltaNet/QSA INT4 Cartridges + Exact `23 GB` PLE Decomposition (`EXP-027`, MLX Metal, zero retraining):**
  - **Anatomy (`62.05 GB`):** `93.8%` of weights live in two banks — **`23.06 GB` (`37.2%`)** in the single Layer-1 `20.5B` PLE n-gram table and **`35.12 GB` (`56.6%`)** in `256` routed MoE experts, leaving only **`2.92 GB` (`4.7%`)** for the entire text DeltaNet + QSA + Hyper-Connection + Shared Expert spine.
  - **50% REAP Carving (`128/256` experts, `-18.05 GB` disk, `20.99 GB` active RAM w/ `mmap` PLE vs `38.10 GB` untouched, `0.000000` reload logit diff, `2.0s` load):** **`ple_on_reap_reasoning_128` BEAT untouched `62 GB` Qwen 4 on `GSM8K` (`92.5%` vs `90.0%`) and `MATH-500` (`67.5%` vs `60.0%`, `+10 pp` over untouched `Qwen3-30B-A3B` `57.5%`)** while keeping `92%` Exec Python, `100%` Tool JSON, and `100%` Copy/MQAR (Facts `63.3% → 42.5%`), vs `ple_on_reap_trivia_128` at the exact same size (`Facts 60.0%`, `MATH-500 5.0%`, `Code 0%`, `Tool 0%` = `92–100 pp` double dissociation!).
  - **Decomposing the `23.06 GB` PLE Table:** Pure `PLE=0` collapsed `Code` (`92% → 0%`) and `MATH-500` (`60% → 12.5%`), yet replacing all `23.06 GB` with **one `16 KB` constant mean vector (`1.44M×` smaller!)** jumped `Code 0% → 72%` and `MATH-500 12.5% → 50%`, and a **`4.23 MB` closed-form Rank-128 Ridge surrogate (`5,456×` smaller, `R²=0.23`)** pushed `MATH-500` to `55%` and restored `MQAR` to `100%` — isolating DC bias + linear projection vs the remaining non-linear n-gram lookup (`+20 pp` Code / `+25 pp` GSM8K) and proving disk-`mmap` PLE + REAP beats full PLE deletion.
  - **First Hybrid Gated-DeltaNet + QSA INT4 Cartridges (`43.2 MB` = `10.28 MB` INT4 QSA [10L, `3.5×` smaller/tok than Qwen 3] + `32.93 MB` fixed `O(1)` BF16 DeltaNet states [30L], baked in `396 ms`):** Hit **`100.0%` (`80/80`) World Almanac** and **`100.0%` Direct / `100.0%` Unseen 2-Hop Private Math (`24/24`)** zero-shot on BOTH `ple_on_reap_128` (`20.99 GB` RAM) and `ple_mean16kb_reap_128` (`20.5 GB` total), and rescued `64/256` (`11.7 GB` RAM) from `36.2% → 97.5%` Almanac!
* **BREAKTHROUGH — 30.5B 128-Expert MoE Reasoning-Core Stripping (`17.18 GB → 9.02 GB / ~5 GB`) + Cross-Core Teacher-Baked INT4 KV Cartridges (`EXP-024`, `Qwen3-30B-A3B-Instruct-2507-4bit`, MLX Metal, zero retraining):**
  - **50% Experts Physically Deleted (`17.18 → 9.02 GB`, `0.000000` max logit diff, `309.4 tok/s`):** `reap_trivia` kept `90.8%` world facts while destroying `MATH-500` (`53.3% → 3.3%`); exact **`reap_reasoning`** preserved **`100%` of full 30.5B `GSM8K` (`92.5%`)**, **`87.5%` of `MATH-500` (`46.7%`)**, and **`100%` Copy/MQAR** (while `freq_reasoning` wiped `98.2%` of facts down to `1.7%` and still hit `95.0%` GSM8K).
  - **75% Experts Deleted (`32/128`, `~5.0 GB`):** Exact **`reap_reasoning` still held `87.5%` GSM8K (`94.6%` of 30.5B!) and `100%` Copy/MQAR** despite wiping `99.1%` of world facts (`0.8%` bare) — while naive `freq_reasoning` collapsed to `7.5%`.
  - **Attention KV Cartridges & Teacher-Baked Cartridge Portability:** Native INT4 Cartridges (`35–42 MB`) rescued **`100.0%` (`80/80`)** of forgotten facts on the `9.02 GB` core and hit **`100%` Direct / `91.7%` unseen 2-hop private math**. A single **Teacher-Baked INT4 Cartridge** (prefilled *once* by the full 30.5B teacher, zero re-prefill) snapped straight into the `9.02 GB` core (**`95.8%` Direct / `91.7%` 2-hop math**) and into the **`~5.0 GB` (`75%`) core (`87.5%` Direct / `79.2%` 2-hop math — `+33.4 pp` better than the 75% core's own native KV Cartridge!)**. *(Honest failure logged: quick `150`-step `128`-slot trained Cartridge overfitted `72` static templates → `0%` reversed/2-hop.)*
* **MIXED — Composable 3-Cartridge Memory (`Naive Parallel Concat` Beats `RoPE Shift`) + Diverse `256`-Slot Self-Study Falsification (`EXP-026`, `Qwen3-30B-A3B`, MLX Metal):** Composing 3 independent domain INT4 Cartridges (`4,014` tok, `111 MB` INT4) in `20–38 ms` with zero forward passes kept `80%–93%` C1 facts and `75%–88%` C2/C3 direct recall on the `9.02 GB` core, with **Naive Parallel Concat (`0..L` native RoPE)** crushing **Exact RoPE Shift** on Cross-Cartridge 2-Hop Math (`37.5%` vs `12.5%` Teacher-baked = `3×` higher!), though loading 3 dense 4K-token registries at once diluted 2-hop math vs. routed single `1.2K`-token Cartridges (`91.7% → 50%`). Fixing RoPE init, freezing attention sinks, and training a `256`-slot (`7.08 MB`) Cartridge on `216` diverse bidirectional QAs for `300` steps STILL failed (`4.2%` Direct / `0.0%` 2-Hop vs `16.7%` untrained truncation and `95.8% / 91.7%` zero-training Teacher INT4) — locking in **routed zero-training Teacher-Baked INT4 Cartridges** as the clear winner for exact facts & numbers.
* **REASONING-VS-KNOWLEDGE DOUBLE DISSOCIATION + PLATO'S KEY AUDIT (`EXP-023`, `Qwen2.5-1.5B-Instruct`, zero retraining):** Physically pruning `20%` of MLP neurons (Attention `100%` intact) produced a clean double dissociation: `trivia_cal` kept **`71.7%` world facts** while destroying math (`GSM8K 38.3% → 1.7%`), whereas **`contrastive_strip`** (`I_reason / (I_trivia + ε)^0.35`) **wiped out 87% of world trivia (`76.7% → 10.0%`)** while keeping **`91.3%` of GSM8K (`35.0%`)** and **`100%` ExactCopy/MQAR** (`100%` Copy/MQAR held even at `50%` MLP pruned). Full-rank (`N_cal=2605`) **Plato's Key** reproduced **`65.0%` entity swap at `L04`** (`50.0%` in `256-D` = `512 B/fact` at `L12`) on untouched `0%`, yet **falsified as a fact bank for stripped cores (`0%–3.7%` rescue)** because Plato's Key injects entity *keys* (`"France"`), not deleted MLP *values* (`"Paris"`).

### Track B — Honest Falsifications (`EXP-021`, `EXP-022`)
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
| [AGENTS.md](AGENTS.md) | Operating rules, scientific guardrails, and reading order for agents & humans. |
| [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md) | Experiment & PR workflow if you (or an agent) want to run an experiment and contribute. |
| [LEADERBOARD.md](LEADERBOARD.md) | Auto-generated scoreboard of all verified positive, mixed, and falsified runs. |
| [DECISIONS.md](DECISIONS.md) | Living research & decision log capturing insights, pivots, and empirical findings. |
| [experiments/queue.json](experiments/queue.json) | Structured experiment queue (completed, active, deferred & open work units). |
| [experiments/validate_and_aggregate.py](experiments/validate_and_aggregate.py) | CI validator enforcing metric hygiene + compute accounting and regenerating `LEADERBOARD.md`. |
| [results/](results/) | Verified lightweight JSON result cards from all completed experiments. |
| [research/](research/) | Literature dossiers & engineering playbooks (`01`–`09`). |
| [evals/](evals/) | Tier-0 geometry diagnostics (`diagnostics.py`), Synthetic Truth Bench (`synthetic_probes.py`), and 6-task EleutherAI runner (`downstream_bench.py`). |
| [jepa_lm/](jepa_lm/) | Portable PyTorch (CUDA/MPS/CPU) & Apple Silicon MLX implementations for all experiments (`EXP-000`–`EXP-027`). |

---

## Quickstart

```bash
git clone https://github.com/alexrudloff/llm-research.git
cd llm-research
pip install -e ".[torch,dev]"  # or add `mlx` on Apple Silicon

# 1. Verify all 60 unit tests & result cards
pytest -q
python experiments/validate_and_aggregate.py --check

# 2. Fast offline 7-variant IsoFLOP smoke bake-off (~25s on CPU)
python -m jepa_lm.train_bakeoff --preset tiny --steps 80 --batch-size 16 --seq-len 128

# 3. Explore results/ or run any open experiment from experiments/queue.json!
```

---

## License (Reciprocal / Share-Alike)

* **Code (`jepa_lm/`, `evals/`, `experiments/`, scripts):** Licensed under the **GNU Affero General Public License v3.0 ([LICENSE](LICENSE))** — if you modify and distribute this code *or* run a modified version as a network/API service, you must release your source modifications under AGPL-3.0 too.
* **Research Dossiers, Experiment Cards & Documentation (`research/`, `results/`, `DECISIONS.md`, `LEADERBOARD.md`):** Licensed under **Creative Commons Attribution-ShareAlike 4.0 International ([LICENSE-DOCS](LICENSE-DOCS))** — derivative works and adaptations must attribute this repository and be shared under the same ShareAlike terms.
