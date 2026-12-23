# AGENTS.md — Operating Context for AI Agents & Contributors (`llm-research`)

Read this file (and [llms.txt](llms.txt) + [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md)) first before proposing architectures, writing training code, or running experiments in this repository.

---

## 1. North Star & Project Mission

**Goal:** Radically change model efficiency requirements so we can **produce smarter models** (dramatically less data, VRAM, and training FLOPs) and **run an absurd amount of text intelligence on lesser, more common hardware** (Apple Silicon unified memory, single consumer GPUs, DGX Sparks, low-bit quantized deployments, tiny KV caches, stripped Reasoning Cores + external neural memory).

**Active Research Scope (Text Intelligence First — Brutal Scientific Honesty):**
1. **Separating Reasoning From Static Knowledge (`EXP-023`+):** Physically stripping memorized trivia from existing open dense & sparse MoE weights (`REAP` / `Contrastive-REAP`, keeping Attention `100%` intact) and pairing the resulting Reasoning Core with offloaded RAM/SSD memory (**Attention KV Cartridges**, `INT4`/Self-Study compressed caches, and `Engram`/PLE lookup tables).
2. **Native Low-Bit + Compressed-KV + Self-Speculative Pretraining (`EXP-000`–`EXP-019`):** Text-JEPA (`Cross-Depth InfoNCE` + pre-`RMSNorm` `SACReg`) paired with `1.58-bit` ternary `BitLinear`, `MLA + Sliding-Window` KV compression, and lossless `JEPA-MTP` speculative decoding.
3. **Post-Training Compression & Test-Time Scaling Audits (`EXP-021`, `EXP-022`):** Ruthlessly isolating real architectural gains from plain quantization tricks (`O(1)`-layer streaming `TQ1_0` + Hadamard + Router-KL) and auditing test-time search/planning live online.
4. **Deferred / Archival Non-Text Dossiers:** Audio (`research/07-audio-soundwave-jepa.md`) and Image/Tri-Modal (`research/08-image-gen-and-trimodal-jepa.md`) dossiers remain archived for future reference while active experiments stay laser-focused on text intelligence.

---

## 2. Concrete Proving-Ground Strategy (Text First)

Do **not** validate solely on toy synthetic tasks or cherry-picked alignment metrics. Prove or falsify JEPA head-to-head by cloning a **real, fully open small LLM** on its **exact open training data**:
* **Target #1 (Apples-to-Apples Trajectory Clone):** `allenai/olmicro-275m-base` (275M, Apache 2.0, 4:1 Gated DeltaNet + Full Attn, 64K ctx, **1,707 open intermediate checkpoints** + exact open Ai2 data/loader states). Compare token-for-token and FLOP-for-FLOP at 1B, 5B, 10B, 25B, 50B, 100B tokens.
* **Target #2 (Data-Efficiency & Pure-Transformer Challenge):** `HuggingFaceTB/SmolLM2-135M` (and `360M`, standard Llama Transformer trained on 100% open `FineWeb-Edu` + `DCLM-Edu` + `Stack-Edu` + `FineMath` + `Cosmopedia v2`). `SmolLM2-135M` burned **2T tokens** (15,000 tok/param) for HellaSwag `42.1`, ARC `43.9`, MMLU-cloze `31.5`, PIQA `68.4`, WinoGrande `51.3`, GSM8K `1.4`. Goal: match or beat those scores in **50B–200B tokens** (10×–40× less data) while running 3×–4× faster at inference with 4× smaller KV cache.

See [research/06-open-llm-clone-target.md](research/06-open-llm-clone-target.md).

---

## 3. Non-Negotiable Scientific & Engineering Rules

Every future experiment MUST obey these lessons grounded in 2025–Dec 2026 theory and postmortems:

1. **Never trust JEPA training loss.** Prediction MSE can approach zero while representations collapse silently. Run [evals/diagnostics.py](evals/diagnostics.py) every 500–1K steps across **multiple backbone layers AND predictor/projector outputs** (`RankMe`, `alpha_req`, `IsoScore`, `SIGReg`, `LiDAR`, `backbone_projector_rank_gap`, `sadl_supply_demand_diagnostics`, `centroid_blur_diagnostics`, `rollout_drift_curve`).
2. **Never use pure decoder-free JEPA for general text** (*Chen's Lean-4 Impossibility Theorem*, `arXiv:2612.26987`): even exact $\mathcal{N}(0, I)$ SIGReg allows dropping 99% of task-critical/symbolic signal at every global optimum ("Easy-to-Predict Trap"). Always pair with an information-preserving anchor (lossless chunk reconstruction, local token NLL, or discrete bottleneck).
3. **Never use deterministic MSE over multimodal future text** (*The JEPA Paradox in Language*, `arXiv:2607.23531`): causes conditional centroid blur and 4-stage collapse; marginal regularizers alone don't fix it. Use distributional/branching predictors (**CALM Energy Score**, **MoP-JEPA** $K$-head WTA, **Flow-JEPA**, **FSQ/VQ-$z$**, or **InfoNCE**).
4. **Never let BatchNorm/LayerNorm projectors hide encoder collapse** (*SADL* `arXiv:2611.21596`, *$\lambda$-JEPA/SACReg* `arXiv:2609.35288`): sample variation starts at ~0.01% of encoder energy; monitor `encoder_sample_energy_ratio` and apply one-sided supply-demand (`SADL`) or backbone spectral balance (`SACReg`) directly to the encoder.
5. **Never force strict isotropic Gaussianity blindly or place geometric regularizers at the final logit layer** (*Das & Chaudhari* `2611.31216`; *MM-LeJEPA* `2610.24681`; *STP* critique): final layer must stay free for `lm_head`; in multimodal training, isotropic SIGReg actively destroys cross-modal correlation (use **MM-LeJEPA** correlated Gaussian $\rho$); prefer **VISReg / PolarReg / SADL / SALT** on mid-layers, tested across **small consumer batch sizes ($B \in \{16..64\}$)**.
6. **Never hide training FLOPs or ignore inference rent:**
   * Always plot **strict IsoFLOP curves** (counting all view passes, target passes, predictors, and decoders—avoid `LLM-JEPA`'s 3× FLOPs and EMA's 2× VRAM).
   * If JEPA is thrown away at inference, you get 0× inference speedup. Our primary bet (`HC-JEPA` + `Step-HC-JEPA`) runs the core backbone at **chunk/step rate** ($4\times\text{–}8\times$ fewer RAM weight streams & smaller KV cache) paired with a tiny (<30M) residual local token decoder.
7. **Always test low-bit quantization (`BF16 -> FP8 -> INT8 -> INT4`)** on both representation drift (`quantization_representation_drift`) and multi-step rollout horizon half-life ($H_{1/2}^{\text{INT4}}$). Consumer hardware runs quantized weights!

---

## 4. Reading Order for New Sessions

1. [DECISIONS.md](DECISIONS.md) — Living log of user intent, architectural decisions, open questions, and current phase status.
2. [research/01-state-of-the-art.md](research/01-state-of-the-art.md) — Full JEPA & text-JEPA literature survey (2022–Dec 2026).
3. [research/02-issues-and-failure-modes.md](research/02-issues-and-failure-modes.md) — 14-point failure taxonomy + known repo bugs.
4. [research/03-solutions-and-roadmap.md](research/03-solutions-and-roadmap.md) — 4 candidate architectures (`SP-JEPA-LM`, `HC-JEPA`, `Step-HC-JEPA`, `PV-JEPA`) + 4-phase roadmap.
5. [research/04-eval-suite.md](research/04-eval-suite.md) & [evals/eval_matrix.json](evals/eval_matrix.json) — 6-layer, 4-tier eval suite (including efficiency & INT4 metrics).
6. [research/06-open-llm-clone-target.md](research/06-open-llm-clone-target.md) — Head-to-head clone targets (`olmicro-275m-base`, `SmolLM2-135M`).
7. [research/07-audio-soundwave-jepa.md](research/07-audio-soundwave-jepa.md) & [research/08-image-gen-and-trimodal-jepa.md](research/08-image-gen-and-trimodal-jepa.md) — Soundwave/audio JEPA and image-generation/tri-modal JEPA dossiers.
8. [research/05-papers-and-code-index.md](research/05-papers-and-code-index.md) — Master arXiv & GitHub index.

---

## 5. Portable Hardware & Verification Quickstart

* **Target Hardware Tiers:** Designed for consumer and prosumer hardware—Apple Silicon Macs (PyTorch MPS / MLX unified memory), single 16–24 GB consumer GPUs (CUDA), DGX Sparks, or modest single-node cloud GPUs. Keep micro-batch peak memory polite (`chunked lm_head` keeps 49K-vocab logit peaks <200 MB).
* **Distributed Contribution Loop:** Claim an open work unit from [experiments/queue.json](experiments/queue.json), write a verified JSON card under `results/`, regenerate [LEADERBOARD.md](LEADERBOARD.md), and open a PR per [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md).
* **Verify all diagnostics, probes, `jepa_lm` models, and result cards before committing:**
  ```bash
  pytest -q
  python experiments/validate_and_aggregate.py --check
  ```
* **Active Implementation Stack:** **PyTorch** (CUDA/MPS/CPU) & **Apple Silicon MLX** (`mlx_lm` for 30B+ MoE expert stripping & KV Cartridges). Core code lives in [jepa_lm/](jepa_lm/) and [evals/](evals/).
