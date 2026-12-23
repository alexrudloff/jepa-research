# jepa-research

> **SETI@home for Open JEPA Research:** An agent-readable, distributed open research repository dedicated to radically changing training and inference efficiency requirements so smarter **Text, Soundwave/Audio, and Image** models can be trained and run on lesser, more common hardware.

[![Verify Diagnostics, Models & Experiment Cards](https://github.com/alexrudloff/jepa-research/actions/workflows/verify.yml/badge.svg)](https://github.com/alexrudloff/jepa-research/actions/workflows/verify.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL--3.0-blue.svg)](LICENSE)
[![Docs License: CC BY-SA 4.0](https://img.shields.io/badge/Docs-CC%20BY--SA%204.0-lightgrey.svg)](LICENSE-DOCS)

---

## For AI Agents & Contributors — Start Here

This repo is engineered so **autonomous coding/research agents and humans** can drop in, learn the exact state of the art in minutes, claim an open experiment matching their local GPU or Apple Silicon Mac, and submit a CI-verified result PR:

1. **Machine-readable index:** [llms.txt](llms.txt)
2. **Agent operating rules & scientific guardrails:** [AGENTS.md](AGENTS.md)
3. **How to run an experiment & open a PR (SETI@home protocol):** [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md)
4. **Open work-unit queue (23 claimable experiments across Text, Soundwaves, Images & Tri-Modal):** [experiments/queue.json](experiments/queue.json)
5. **Live verified scoreboard (including negative/falsified results!):** [LEADERBOARD.md](LEADERBOARD.md)
6. **Living research & decision log:** [DECISIONS.md](DECISIONS.md)

---

## Core Thesis (As of December 2026)

Standard autoregressive LLMs hit two walls on common hardware:
1. **Training wall:** Chinchilla scaling demands $D \propto N^{1.19}$ trillions of tokens spent fitting high-entropy surface token noise.
2. **Inference wall:** Consumer hardware at batch size 1 is **memory-bandwidth-bound**—streaming 100% of backbone weights from RAM/VRAM just to emit 1 token while storing KV caches for every surface BPE token (and 100–1,000 tokens/sec for RVQ audio codecs!).

Our research synthesis (2022–Dec 2026) + first live `FineWeb-Edu` / `SmolLM2-135M` experiments point to a unified **Modality-RAE + Shared JEPA Core** blueprint:
* **Edge Modality RAEs** handle local high-frequency physics/syntax cheaply (**Text-RAE:** $K=4$ lossless chunk AE + tiny residual local decoder; **Audio-RAE:** raw-waveform `WavJEPA` + `Vocos`/continuous flow; **Visual-RAE:** `RAEv2` + 1-step `MF-RAE`)—defeating *Chen's Global-Optimum Impossibility* (`2612.26987`), exact-copying loss, and audio transient erasure.
* **Compact Semantic JEPA Core** runs at low semantic frame rates ($4\times$–$8\times$ fewer text steps & smaller KV cache, 12.5 Hz audio instead of 500 tok/s RVQ) with **distributional predictors** (`Flow-JEPA`, `MoP-JEPA`, `CALM Energy Score`), **SADL + VISReg** outlier-free geometry (tested live under INT4!), and **MM-LeJEPA** correlated-Gaussian cross-modal alignment.

### Headline Verified Findings Already in `results/`
* **REASONING-VS-KNOWLEDGE DOUBLE DISSOCIATION + PLATO'S KEY AUDIT (`EXP-023`, `Qwen2.5-1.5B-Instruct`, zero retraining):** Physically pruning `20%` of MLP neurons (Attention `100%` intact, `0` gradient steps) revealed a clean double dissociation: `trivia_cal` preserved **`71.7%` world facts** (`93.5%` retained) while destroying math (`GSM8K 38.3% → 1.7%`), whereas our novel **`contrastive_strip`** (`I_reason / (I_trivia + ε)^0.35`) **wiped out 87% of world trivia (`76.7% → 10.0%`)** while keeping **`91.3%` of GSM8K (`35.0%`)** and **`100%` ExactCopy/MQAR** (Attention-driven in-context reading held `100%` Copy & `100%` MQAR even at **`50%` MLP pruned**!). Full-rank (`N_cal=2605`) **Plato's Key** reproduced **`65.0%` entity swap at `L04`** (`50.0%` even in **`256-D` = `512 B/fact`** at `L12`) on untouched `0%`, yet **falsified as a fact bank for stripped cores (`0%–3.7%` rescue)** because Plato's Key injects entity *keys* (`"France"`), not the deleted MLP *values* (`"Paris"`), pointing to Attention-read **KV Cartridges / `Engram` RAM tables** paired with sparse MoE reasoning cores.
* **HONEST FALSIFICATION — Plug-In `LR-JEPA` World-Model Planner Wins Offline Yet Loses Live Online (`EXP-022`, `Qwen2.5-1.5B-Instruct`, `GSM8K` + OOD `MATH-500`):** Grafting a `2.8M`-param action-conditioned `LR-JEPA` world model (`dyn_cos=0.8183`, `SIGReg`, 2-step latent imagination, TD energy head) onto frozen `Qwen2.5-1.5B-Instruct` **beat both `2.1M`-param Non-JEPA Direct PRMs on every offline metric** (`0.0659` vs `0.0730` MSE, `83.7%` vs `81.8%`), yet **lost live online** on `GSM8K` (`44%` full / `42%` prefix vs `51%` Direct Full PRM, `52%` Majority Vote, `45%` Greedy) and trailed `1×` Greedy (`33.3%`) on OOD `MATH-500` (`31.7%` / `21.7%`) — directly reproducing the `jsmy-CTH` gap between offline latent predictability and online discrete arithmetic verification.
* **HONEST FALSIFICATION — Layerwise JEPA Fails for Pretrained `1.58-Bit` MoE Compression (`EXP-021`, `OLMoE-1B-7B` 6.9B 64-expert MoE, `13.2 → 2.2 GB` `TQ1_0`):** At the **exact same `1.58-bit` `TQ1_0` size** (`1,296 MB` MoE experts, `0.0` unpack error) and identical `O(1)`-layer compute, steering ternary recovery through a frozen Cross-Depth JEPA critic (**`35.60 PPL`**, `LAMBADA 15.6%`, `MQAR 47.5%`) was **crushed** by pure non-JEPA Hadamard + full-space MSE + next-layer MoE Router-KL (**`18.95 PPL`**, `3.8×` lower L15 MSE; vs. `7,433` RTN PTQ, `38.90` Hadamard PTQ, and `10.35` BF16 ceiling). Proves pretrained frozen Transformers require full-residual fidelity during layerwise compression — refocusing JEPA on capabilities pure quantization cannot touch (latent planning/search, latent context compression, raw soundwaves).
* **50M-TOKEN LONG-HORIZON SHOWDOWN + 6 REAL LLM BENCHMARKS (`EXP-019`, `45.67 PFLOPs`, `seq_len=512`, identical `lr=8e-4`):** Scaling our 135M Triple-Crown JEPA (`0.9865×` *cheaper* train FLOPs/step than AR!, **`10.4×` smaller `1.58-bit` backbone** `19.51` vs `202.5 MB`, **`13.8×` smaller KV@4K** `6.52` vs `90.0 MB` / `14.8×` @32K, **`2.50 tok/call` = `2.02×–2.17×` lossless decode**, `0` alerts) 10× to `50M` fresh `FineWeb-Edu` tokens **BEAT full-KV 16-bit BF16 `SmolLM2-135M` AR on 5-task EleutherAI downstream benchmarks (`37.32%` vs `36.92%` BF16 AR / `36.56%` `W4A4` AR — winning `ARC-Easy +2.6 pp`, `PIQA +1.0 pp`, `HellaSwag +0.4 pp`)**, swept 5/6 semantic/reasoning probes (`Flip-Flop 62.5% vs 47.5%`, `Negation Contrast 20% vs 0%`, `ProsQA D8 OOD 50% vs 45%`), and **crushed `W4A4` quantized AR (`225.3 PPL`) by `-117.7 PPL` natively (`107.6 PPL`) and `-72.1 PPL` at `W1.58A4` (`153.2 PPL`)** (`27.4×` cleaner `SIGReg`: `0.046` vs `1.258`). Honest tradeoffs caught: `+0.096 NLL` raw PPL gap vs 16-bit BF16 AR (`107.6` vs `97.7 PPL`) and verbatim `Exact Copy` drop (`42.5%` vs `97.5%`) under `d_kv=96` MLA + `W=128`.
* **CROWN JEWEL — 135M Triple-Crown JEPA (`EXP-018`, `4.40 PFLOPs`, identical `lr=8e-4`, zero confounders!):** At exact **30-layer `SmolLM2-135M` scale** (`1.0197×` FLOPs/step), **`jepa_triple_crown_158b`** combined **`10.4×` smaller packed `1.58-bit` backbone** (`19.51` vs `202.5 MB`, `+0.0004` NLL unpack parity across 240 layers) + **`14.4×` smaller KV@4K** (`6.26` vs `90.0 MB`; `14.9×` @32K `48.3` vs `720 MB`) + **`2.46 tok/call` lossless `JEPA-MTP` decode (`2.20×` wall-clock speedup, `100%` exact)** + **Multi-Timescale Pyramid JEPA**, sweeping **5/5 checkpoints** to **`274.0 PPL`** — beating matched-LR full-KV 16-bit BF16 `SmolLM2-135M` AR (`349.7 PPL`, `2` alerts) by **`-75.7 PPL` (`~1.67×` token efficiency!)**, beating `1.58-bit` AR+MLA+SW+MTP (`312.6 PPL`, `1` alert) by **`-38.6 PPL`**, AND hitting **`298.1 PPL` at extreme `W1.58A4`** with **`0` alerts**!
* **30M Triple-Crown Proof (`EXP-016`, `1.62 PFLOPs`, identical `lr=1.2e-3`):** Combining **`10×` smaller `1.58-bit` backbone** (`2.31 MB`) + **`15.3×` smaller KV cache @ 4K ctx** (`1.05` vs `16.0 MB` via `MLA d_kv=64 + 3:1 Sliding-Window W=64`) hurt vanilla AR by `+11.5 PPL` (`273.6` vs `262.1` BF16 AR), while **Pyramid JEPA (`jepa_pyramid_mla_sw_158b`, `0.965×` FLOPs/step!) erased the entire KV penalty and BEAT full-KV 16-bit BF16 AR (`258.3` vs `262.1 PPL`, `-20.5 PPL` under `W4A4`)** with **0 alerts**! Adding 3-step **`JEPA-MTP`** (`jepa_triple_crown_158b`) beat `AR+MTP` by `-11.0 PPL` and delivered **`2.36 tok/call` (`1.79×–1.95×` real wall-clock decode speedup, `100%` bit-exact lossless)**!
* **135M Native `1.58-Bit` Ternary `JEPA-BitNet` Scales 4.7× Stronger (`EXP-015`, `5.12M` `FineWeb-Edu` tok, `4.40 PFLOPs`):** Scaling our `BitNet b1.58` Pyramid JEPA (`L11/19/22→L30 K=2,4,8` + all-30-layer pre-`RMSNorm` `SACReg`, `1.003×` FLOPs, 0 extra inference params) to exact **30-layer `134.5M` `SmolLM2-135M`** swept **5/5 checkpoints** to **`269.2 PPL`** — beating matched-LR `1.58-bit` AR by **`-49.4 PPL`** (`318.6 PPL`, `~1.41×` token efficiency), beating single-tap `1.58-bit` JEPA by **`-18.7 PPL`** (`287.8 PPL`), beating `EXP-009c` 16-bit BF16 AR (`361.4 PPL`), AND hitting **`289.1 PPL` under extreme `W1.58A4` (4-bit activations!)** while physically packing all 210 backbone layers **`10.0×` smaller** (`202.5 → 20.25 MB`; `256.6 → 35.5 MB` total w/ INT4 embed, **`-0.0003` NLL unpack parity**, **0 alerts**)!
* **30M Native `1.58-Bit` Ternary `JEPA-BitNet` (`EXP-014`, `8.2M` tok):** First proof at 30M (`245.7` vs `256.2` 1.58-bit AR / `257.9` BF16 AR, `10.0×` packed backbone `24.0 → 2.40 MB`, `+0.0004` NLL unpack parity, **0 alerts**).
* **`SmolLM2-135M` 5/5 Sweep (`EXP-009c`, `5.12M` `FineWeb-Edu` tok, `4.40 PFLOPs`):** Our single-pass **Cross-Depth InfoNCE JEPA (`L20 → detached L30`, `K=2`) + pre-`RMSNorm` `SACReg`** (`1.0017×` FLOPs, **0 extra inference params — 100% drop-in for `llama.cpp`/`mlx-lm`!**) swept all 5 checkpoints over **both** exact vanilla `SmolLM2-135M` AR (`302.5` vs `361.4` PPL, **`-58.8 PPL` / `~1.56×` token & FLOP efficiency**) and `ar_sacreg_only` (`307.4` PPL), with `8.6×` higher `IsoScore` (`0.372` vs `0.043`), `8.9×` lower top-1 outlier energy (`1.5%` vs `13.3%`), best INT4 PPL (`303.0` vs `362.1`), and **0 alerts**.
* **Multi-Timescale JEPA Pyramid + Strict `W4A4` (`EXP-013`, `8.2M` tok):** Stacking 3 Cross-Depth InfoNCE taps (`L3→L8 K=2`, `L5→L8 K=4`, `L6→L8 K=8`, `+0.59%` FLOPs) + all-layer pre-`RMSNorm` `SACReg` beat even our single-tap champion on all 4 checkpoints (`246.5` vs `257.9` BF16 PPL) and beat vanilla AR by **`-15.8 PPL` under strict per-token `W4A4` (4-bit weights + 4-bit activations)**.
* **30M `12.3M`-Token Race (`EXP-001`) & Official `SmolLM2-135M` Retrofit (`EXP-009b`):** At 30M, Cross-Depth InfoNCE beat both AR (`-9.9 PPL`) and `ar_sacreg_only` (`-6.8 PPL`) while **more than doubling `Exact Copy` (`57.5%` vs `27.5%` AR / `17.5%` SACReg)**. Retrofitting shipped 2T-token `SmolLM2-135M` with 1M `FineWeb-Edu` tokens beat both official `SmolLM2-135M` and AR continued on BF16+INT4 PPL (`3.4×` L20 `RankMe`), while gentle `SACReg` cured its `99.2%` narrow cone down to `5.5%` and lifted `MQAR +15 pp`, `Entity +10 pp`, `Flip-Flop +10 pp`, and `ProsQA D8 OOD +7.5 pp`.
* **Stage-1 $K=4$ `LosslessChunkAE` (`EXP-000a`) & Stage-2 `HC-JEPA` (`EXP-002`):** `99.85%` BF16 / `99.84%` INT4 exact token recon in 44.6s (`0 alerts`), powering `HC-JEPA` ($K=4$) with **`2.97×–3.76×` smaller KV cache**, **`1.63×–1.81×` less INT4 bandwidth**, and **`1.67×` fewer training FLOPs/tok** (honestly logged as `mixed`: `+0.16 NLL` behind full-rate AR at short `seq_len=256`).

---

## Repository Map

| Path | Contents |
| :--- | :--- |
| [AGENTS.md](AGENTS.md) | Agent operating rules, 7 non-negotiable scientific guardrails, and reading order. |
| [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md) | SETI@home distributed experiment & PR workflow for agents and humans. |
| [LEADERBOARD.md](LEADERBOARD.md) | Auto-generated scoreboard of all verified positive, mixed, and falsified runs. |
| [DECISIONS.md](DECISIONS.md) | Living research & decision log capturing insights and empirical findings. |
| [experiments/queue.json](experiments/queue.json) | 23 structured, claimable work units across Text, Audio, Images & Tri-Modal. |
| [experiments/validate_and_aggregate.py](experiments/validate_and_aggregate.py) | CI validator enforcing Tier-0 health + compute accounting and regenerating `LEADERBOARD.md`. |
| [results/](results/) | Verified lightweight JSON result cards from completed experiments. |
| [research/01-state-of-the-art.md](research/01-state-of-the-art.md) | Technical survey (2022–Dec 2026): LeJEPA/SIGReg, VISReg, $\lambda$-JEPA, SALT, SADL, LeVJEPA scaling, Chen Impossibility, Text-JEPA, adjacent latent LMs. |
| [research/02-issues-and-failure-modes.md](research/02-issues-and-failure-modes.md) | 14-issue failure taxonomy & practitioner repo bugs. |
| [research/03-solutions-and-roadmap.md](research/03-solutions-and-roadmap.md) | Hardware efficiency analysis, 4 candidate architectures (`SP-JEPA-LM`, `HC-JEPA`, `Step-HC-JEPA`, `PV-JEPA`), 4-phase plan. |
| [research/04-eval-suite.md](research/04-eval-suite.md) | 6-layer, 4-tier eval suite (collapse, probes, world models, precision, competitive LLMs, IsoFLOP & INT4). |
| [research/05-papers-and-code-index.md](research/05-papers-and-code-index.md) | Master bibliography of 70+ arXiv papers, official repos, and gotchas. |
| [research/06-open-llm-clone-target.md](research/06-open-llm-clone-target.md) | Head-to-head open-LLM clone targets (`SmolLM2-135M`, `allenai/olmicro-275m-base`). |
| [research/07-audio-soundwave-jepa.md](research/07-audio-soundwave-jepa.md) | Audio & Soundwave JEPA (`WavJEPA`, `GLaS-JEPA`, `DAAM-JEPA`, `JELAR`, Kyutai `CALM`/`AudioCALM`/`Vocos`). |
| [research/08-image-gen-and-trimodal-jepa.md](research/08-image-gen-and-trimodal-jepa.md) | Image-Gen JEPA/RAE (`RAEv2`, `Scale-RAE`, `MF-RAE`, `REPA-E`, `iREPA`, W4A4/INT4) & Tri-Modal (`MM-LeJEPA`, `U-JEPA`, `M3-JEPA`). |
| [research/09-uncharted-frontiers-and-playbooks.md](research/09-uncharted-frontiers-and-playbooks.md) | 7 uncharted Text-JEPA frontiers, `llama.cpp`/`bitnet.cpp` compatibility, Base-vs-Instruct retrofitting playbook, zero-ASR audio docking & 7 engineering traps. |
| [evals/diagnostics.py](evals/diagnostics.py) | Runnable Tier-0 diagnostics (`RankMe`, $\alpha$-ReQ, `IsoScore`, `SIGReg`, `LiDAR`, `SADL`, Centroid Blur, `Energy Score`, `mKNN`, Procrustes $R^2$, rollout & INT4 drift). |
| [evals/synthetic_probes.py](evals/synthetic_probes.py) | Zero-download Synthetic Truth Bench (Centroid-Blur, Flip-Flop, MQAR, Entity Tracking, ProsQA DAG, Negation Contrast, Exact Copy). |
| [evals/benchmark_smollm2.py](evals/benchmark_smollm2.py) | Exact `SmolLM2-135M` parity evaluator. |
| [jepa_lm/](jepa_lm/) | Portable PyTorch (CUDA/MPS/CPU) `SmolLM2` + `SP-JEPA` + `HC-JEPA` ($K=4$ chunk-rate) training & bake-off stack. |

---

## Quickstart

```bash
git clone https://github.com/alexrudloff/jepa-research.git
cd jepa-research
pip install -e ".[torch,dev]"  # or uv sync --extra torch --extra dev

# 1. Verify all 51 unit tests & result cards
pytest -q
python experiments/validate_and_aggregate.py --check

# 2. Fast offline 7-variant IsoFLOP smoke bake-off (~25s on CPU)
python -m jepa_lm.train_bakeoff --preset tiny --steps 80 --batch-size 16 --seq-len 128

# 3. Download 20M FineWeb-Edu tokens (uses huggingface_hub + polars + tokenizers)
python -m jepa_lm.data --out-dir data/fineweb_edu_20m --train-tokens 20000000 --val-tokens 1000000

# 4. Run Stage-1 K=4 LosslessChunkAE (~45s on Apple Silicon MPS or single GPU)
python -m jepa_lm.train_chunk_ae --train-bin data/fineweb_edu_20m/train.bin --val-bin data/fineweb_edu_20m/val.bin --steps 1000 --batch-size 16 --seq-len 256

# 5. Pick any open work unit from experiments/queue.json and submit a PR!
```

---

## License (Reciprocal / Share-Alike)

* **Code (`jepa_lm/`, `evals/`, `experiments/`, scripts):** Licensed under the **GNU Affero General Public License v3.0 ([LICENSE](LICENSE))** — if you modify and distribute this code *or* run a modified version as a network/API service, you must release your source modifications under AGPL-3.0 too.
* **Research Dossiers, Experiment Cards & Documentation (`research/`, `results/`, `DECISIONS.md`, `LEADERBOARD.md`):** Licensed under **Creative Commons Attribution-ShareAlike 4.0 International ([LICENSE-DOCS](LICENSE-DOCS))** — derivative works and adaptations must attribute this repository and be shared under the same ShareAlike terms.
