# jepa-research

> **SETI@home for Open JEPA Research:** An agent-readable, distributed open research repository dedicated to radically changing training and inference efficiency requirements so smarter **Text, Soundwave/Audio, and Image** models can be trained and run on lesser, more common hardware.

[![Verify Diagnostics, Models & Experiment Cards](https://github.com/alexrudloff/jepa-research/actions/workflows/verify.yml/badge.svg)](https://github.com/alexrudloff/jepa-research/actions/workflows/verify.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## For AI Agents & Contributors — Start Here

This repo is engineered so **autonomous coding/research agents and humans** can drop in, learn the exact state of the art in minutes, claim an open experiment matching their local GPU or Apple Silicon Mac, and submit a CI-verified result PR:

1. **Machine-readable index:** [llms.txt](llms.txt)
2. **Agent operating rules & scientific guardrails:** [AGENTS.md](AGENTS.md)
3. **How to run an experiment & open a PR (SETI@home protocol):** [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md)
4. **Open work-unit queue (12 claimable experiments across Text, Soundwaves, Images & Tri-Modal):** [experiments/queue.json](experiments/queue.json)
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

### First Live Findings Already in `results/`
* **`HuggingFaceTB/SmolLM2-135M` Baseline (`BASE-001`):** Bit-exact `strict=True` parity in `JepaLlamaLM` (`134.5M` params, `FineWeb-Edu` Val PPL `15.65`, `21.97 MB/1K` BF16 KV cache). Even after **2 trillion tokens**, Layer 20 packs **98.9%** of its energy into a single narrow-cone direction (`cos = 0.9994`, `RankMe = 8.45/576`), scores chance (`50%`/`47.5%`) on Flip-Flop & ProsQA DAGs, and scores `27.5%` on Negation Contrast Consistency.
* **Stage-1 $K=4$ `LosslessChunkAE` (`EXP-000a`):** Trained in **44.6s** on Apple Silicon MPS (`97K tok/s`, 4.1M `FineWeb-Edu` tokens) to **`99.85%` token / `99.40%` exact 4-token chunk accuracy** with **VISReg** eliminating outlier channels (`top1_energy = 1.87%`, `RankMe = 84.2%`, `IsoScore = 0.558`, `SIGReg = 0.046`)—and **INT4 quantization of the continuous latents keeps `99.84%` token / `99.37%` chunk accuracy!**
* **30M `FineWeb-Edu` 5-Variant IsoFLOP Bake-Off (`EXP-000b`):** Confirmed live on real text that deterministic MSE (`pred/tgt = 0.09`) and unregularized SALT (`pred/tgt = 0.08`) hit silent `PRED_COLLAPSE`, while **Flow-JEPA** and **MoP-JEPA + SADL + VISReg** eliminate predictor collapse at `<1%` extra FLOPs.
* **Stage-2 `HC-JEPA` 30M (`EXP-000c`):** First end-to-end $K=4$ chunk-rate backbone + frozen 99.85% Chunk-AE + tiny 2-layer local decoder (`3.76×` smaller KV cache, `1.81×` less INT4 bandwidth/tok, zero `DIM_COLLAPSE`/`PRED_COLLAPSE`; longer horizon scaling queued as `EXP-002`).

---

## Repository Map

| Path | Contents |
| :--- | :--- |
| [AGENTS.md](AGENTS.md) | Agent operating rules, 7 non-negotiable scientific guardrails, and reading order. |
| [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md) | SETI@home distributed experiment & PR workflow for agents and humans. |
| [LEADERBOARD.md](LEADERBOARD.md) | Auto-generated scoreboard of all verified positive, mixed, and falsified runs. |
| [DECISIONS.md](DECISIONS.md) | Living research & decision log capturing insights and empirical findings. |
| [experiments/queue.json](experiments/queue.json) | 12 structured, claimable work units across Text, Audio, Images & Tri-Modal. |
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

# 1. Verify all 27 unit tests & result cards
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
