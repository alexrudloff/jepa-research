# Uncharted Frontiers, Retrofitting Playbooks & Deployment Guide (`jepa-research`)

> High-signal field guide for AI agents and human researchers exploring JEPA for **Text, Soundwaves, and Images** on consumer hardware. Synthesizes both published literature (through Dec 2026) and our verified empirical breakthroughs & falsifications from `EXP-000` through `EXP-014`.

---

## 1. Core Intuition: Why JEPA's "Ignore Unnecessary Info" Superpower Works Differently in Text vs. Soundwaves/Video

* **Video / Images / Soundwaves:** Raw pixels and 16–48 kHz waveforms are ~90% unpredictable micro-noise (leaf flutter, camera grain, micro-phase). Predicting in abstract latent space lets a JEPA encoder **discard unpredictable noise** and devote capacity purely to high-level physics, semantics, prosody, and melody.
* **Text (The Catch):** Human text tokens are *already* densely compressed. Letting a pure decoder-free text JEPA freely discard "unpredictable details" triggers two traps:
  1. **Chen's Easy-to-Predict Trap (`arXiv:2612.26987`) & `jsmy-CTH/predictive-representations` (*"What Does a Predictive Objective Select?"*, 158 pages / 43 Lean 4 files):** Predictability, task relevance, and decision value are mathematically distinct objects. Even under exact $\mathcal{N}(0, I)$ whitening, probabilistic predictors, frozen targets, or infinite width, a pure unanchored JEPA can fill 100% of its capacity with easy-to-predict slow nuisance variables and guess 50% on every downstream task.
  2. **Exact-Symbol Erasure:** Discarding surface details breaks code identifiers (`x_1` vs `x_2`), numbers, JSON keys, negation (`"not"`), and exact copy.
* **How Our Verified Architectures Break the Pure-JEPA Impossibility:**
  * **Cross-Depth Anchored Multi-Timescale Pyramid JEPA (`EXP-009c`, `EXP-013`, `EXP-014`, `EXP-015`):** Middle layers (`L11`, `L19`, `L22` at 135M) predict the **detached final-layer (`L_last`) semantic vector** of future $K \in \{2, 4, 8\}$-token spans via **Symmetric InfoNCE**, while the final `lm_head` anchors `L_last` to exact 49,152-way token likelihood so the encoder *cannot* cheat by ignoring surprising tokens. Result: all 30 layers stay uncollapsed (`Top-1%: 13.3% → 1.5–3.2%`), delivering **`~1.41×–1.56×` token/FLOP efficiency** AND scaling superlinearly into native **`1.58-bit` Ternary `JEPA-BitNet`** (`-49.4 PPL` over 1.58-bit AR at 135M, `10.0×` smaller backbone!).
  * **`HC-JEPA` (`EXP-002`):** Physically splits the brain into a **chunk-rate ($L/4$) JEPA core** (ignores intra-chunk token fluff, cutting KV cache `3×–4.5×`) + a **tiny 2–3 layer local residual decoder** (handles exact syntax, punctuation, and numbers).

---

## 2. Seven Uncharted Frontiers in Text-JEPA (What Has *Not* Been Solved Yet)

Agents looking for genuinely novel, publishable work should focus here rather than repeating solved MSE/EMA ablations:

1. **Pretraining-Scale Proof Against an Open LLM (1B–100B+ Tokens):** Nobody has scaled a strict-IsoFLOP Text-JEPA from scratch to 10B–200B tokens on an open LLM's exact data mix (`SmolLM2`, `OLMo`) and verified whether our 135M `~1.56×` efficiency win holds or widens on `HellaSwag`, `ARC`, `MMLU`, `GSM8K`, and `HumanEval`.
2. **Native Outlier-Free `W4A4` & `1.58-Bit` Ternary `JEPA-BitNet` (`EXP-013`, `EXP-014`, `EXP-015` — SCALED TO 135M!):** Standard AR LLMs grow `98–99%` outlier axes (`SmolLM2-135M` loses `+5.87 PPL` under weights-only Group-32 INT4!) that devastate 4-bit activations (`W4A4`) and ternary weights (`BitNet b1.58`). At 30M (`EXP-014`), native `1.58-bit` Pyramid JEPA beat 1.58-bit AR by `-10.5 PPL`; scaling to exact **30-layer `134.5M` `SmolLM2-135M` (`EXP-015`, `5.12M` tok, `4.40 PFLOPs`)** widened the win **4.7×** to **`-49.4 PPL` (`269.2` vs `318.6` PPL)** with **`10.0×` physically packed backbone compression (`202.5 → 20.25 MB`; `256.6 → 35.5 MB` total w/ INT4 embeddings, `-0.0003` NLL unpack parity)**, beating even `EXP-009c` 16-bit BF16 AR (`361.4 PPL`, `-92.2 PPL`) and surviving extreme **`W1.58A4` (`289.1 PPL`)**! Next: matched-LR (`lr=8e-4`) BF16 control, native `W1.58A4` QAT, and 100M–1B+ token scaling (`EXP-017`).
3. **Dynamic / Entropy-Gated Chunk-Rate JEPA & Speculative JEPA Drafting:** Fixed $K=4$ chunking (`HC-JEPA`) cuts KV cache `3×–4.5×` but still pays `+0.16 NLL` on short sequences (`seq_len=256`) due to unpredictable tokens landing mid-chunk. Unexplored: pairing **learned entropy/surprise boundary routing (`H-Net`/`BLT`-style)** — compressing predictable prose `4–16` tokens into 1 JEPA latent while staying `K=1` on numbers/code/JSON — with Cross-Depth InfoNCE, OR using a chunk-rate JEPA core + Stage-1 `LosslessChunkAE` as a **multi-token speculative drafter** for exact AR quality at `3×–4×` lower memory bandwidth.
4. **Multi-Timescale Cross-Depth JEPA Pyramids (`EXP-013`):** Stacking early/mid/deep Cross-Depth InfoNCE taps at horizons `K=2, 4, 8` (and exploring `K=16, 32` at longer contexts `2K–8K`) at `<1%` training FLOP overhead and `0%` inference cost.
5. **Stable Long-Horizon Latent Thinking & Test-Time Energy Search (True System-2 JEPA):** Existing latent-CoT models (`COCONUT`, `StepJEPA`, `JEPA-Reasoner`) suffer compounding rollout drift past ~8–10 steps. Unsolved: proving an **inference-time scaling curve** where spending `2×–8×` compute optimizing a JEPA latent plan $z^*$ (with periodic discrete anchoring every ~4 steps + a JEPA energy verifier) beats equal-FLOP token CoT / Best-of-$N$ on `GSM8K`, `MATH`, and coding.
6. **Latent-Space RLVR / GRPO:** Running RLVR over continuous JEPA thought plans (or using a frozen Cross-Depth JEPA predictor as an intrinsic semantic process reward) to prevent 10K-token CoT bloat and surface reward hacking.
7. **Parallel "Plan-Then-Fill" Non-Autoregressive Generation:** Predicting a paragraph or function's semantic blueprint in `4–8` continuous JEPA vectors and decoding spans in parallel without 64-step discrete diffusion slowness.

---

## 3. Inference Engine & Hardware Compatibility Matrix

| Architecture Family | Stock `llama.cpp` / `Ollama` / `mlx-lm` / `vLLM`? | File Size / RAM at 135M (vs 269 MB BF16) | KV Cache (1K tok) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Cross-Depth / Pyramid `SP-JEPA` (BF16 / INT4 / W4A4)** | **YES — 100% Drop-In Today** | `269 MB` (BF16) / **`~70 MB` (`3.8×` smaller INT4/W4A4)** | `21.97 MB` | JEPA heads are training-only and discarded before export; final graph is standard Llama/SmolLM2. |
| **Native `1.58-Bit` Ternary `JEPA-BitNet`** | **YES — `llama.cpp` (`TQ1_0`/`TQ2_0`) & `bitnet.cpp`** | **`35.5 MB` w/ INT4 embed (`7.23×` smaller) / `74.3 MB` w/ BF16 embed (backbone `202.5→20.25 MB`, `10.0×`!)** | `21.97 MB` | Standard BitNet b1.58 Llama graph; zero floating-point matmuls in backbone, `2×–6×` faster CPU inference. Physically packed & verified in `EXP-014` (`+0.00037` NLL unpack delta). |
| **Triple-Crown `JEPA-BitNet + MLA/SW + JEPA-MTP` (`EXP-016`, `EXP-018`)** | **YES — `llama.cpp` & `mlx-lm` (standard `TQ1_0` + `MLA` + `SW` + `MTP`!)** | **`42.4 MB` w/ INT4 embed + 3 MTP heads (`19.51 MB` backbone, `10.4×` smaller!)** | **`1.72 MB / 1K` · `6.26 MB / 4K` (`14.4×`) · `48.3 MB / 32K` (`14.9×`!)** | **PROVEN AT 135M (`EXP-018`, matched `lr=8e-4`):** `274.0 PPL` vs `349.7 PPL` full-KV 16-bit BF16 AR (`-75.7 PPL`, `~1.67×` token efficiency), `-38.6 PPL` vs 1.58-bit AR+MTP (`312.6`), `2.46 tok/call` (`2.20×` lossless decode speedup, `100%` exact), `+0.0004` NLL unpack parity, `0` alerts! |
| **`HC-JEPA` ($K=4$ chunk-rate core + local decoder)** | **No — Needs ~150-line custom dual-rate loop** | `~269 MB` (BF16) / `~70 MB` (INT4) | **`~4.8 MB` (`4.5×` smaller at 135M)** | Runs two coupled KV caches (`L/4` core + bounded sliding-window local decoder); easy in MLX/PyTorch/Rust. |
| **Audio-JEPA (`WavJEPA` + `Vocos`) / System-2 Search** | **Needs `mmproj`-style front/back wrapper** | `+90M` audio front-end + tiny `~13M` Vocos head | **2.5–12.5 Hz** (`10×–80×` shorter than RVQ!) | Direct soundwave understanding & synthesis without ASR transcription. |

---

## 4. Playbook: Retrofitting Any Open-Weight Model (`Base` vs. `Instruct`) to JEPA

You do **not** need a model's original 2T–15T pretraining dataset to retrofit JEPA onto open weights (`Qwen`, `Llama`, `Gemma`, `OLMo`, `SmolLM2`, `Mistral`):

1. **Choose `Base` for Deep Brain Surgery (Recommended):**
   * Best for aggressive outlier removal (`SACReg`), `1.58-bit` Ternary QAT conversion, or docking **raw audio / image JEPA encoders** — no chat template or RLHF distribution to disrupt. Run SFT/RLVR afterward.
   * **Important `SACReg` Warmup Rule (Learned in `EXP-009b`):** Shipped AR checkpoints start with massive narrow cones (`Top-1% = 99.2%`, initial `SACReg ≈ 38`). Either:
     * Use **pure Cross-Depth InfoNCE (`lambda_reg = 0.0`)** first — immediately improves BF16 & INT4 PPL while uncollapsing `RankMe` `3.4×` (`12.9% → 44.1%`) with zero adaptation shock (`EXP-009b2`), **OR**
     * Ramp `lambda_reg` slowly from `0.0 → 0.005` over `10M–100M` tokens so downstream layers `L_mid+1..L_last` smoothly recalibrate (in `EXP-009b`, breaking the cone jumped `MQAR +15 pp`, `Entity +10 pp`, `Flip-Flop +10 pp`, `ProsQA D8 OOD +7.5 pp` in just 500 steps!).
2. **Choose `Instruct` / `Chat` Only With Matched Data:**
   * Never retrofit an `Instruct` model on raw web text alone (causes instruction forgetting). Mix in chat/coding/reasoning traces and use pure Cross-Depth InfoNCE (optionally via LoRA/QLoRA).
3. **Extending a Text-JEPA Base to Direct Raw-Audio Understanding (Zero ASR):**
   * Because our JEPA + pre-`RMSNorm` `SACReg` opens the text backbone from a `99.2%` needle (`IsoScore = 0.00003`) into a wide-open isotropic space (`RankMe = 83%`, `IsoScore = 0.37`), it forms a far cleaner geometric docking port for frozen raw-waveform **`WavJEPA`** (`90M`) latents via a lightweight **Correlated-Gaussian (`MM-LeJEPA` `2610.24681`) bridge** — preserving sarcasm, prosody, music harmony, and physical acoustic events that audio-to-text transcripts erase (`JELAR` `2609.34407`).

---

## 5. Seven Verified Engineering Traps Never to Repeat

1. **Never compute Flow Matching against unit-sphere `||x1||_2 = 1` with `x0 ~ N(0, I)`:** In dimension $D=384$, $\text{Var}(x_1) = 1/384$ vs $\text{Var}(x_0) = 1.0$ (`384×` SNR collapse; Flow denoises 99.7% noise). Always scale `x1 = F.normalize(z, dim=-1) * sqrt(D)`.
2. **Never apply `SACReg` *after* `RMSNorm`:** Fighting `RMSNorm`'s unit-RMS sphere forces a single channel to explode (`std = 5.1`, `Top-1% = 98.2%`). Always tap **pre-`RMSNorm`** hidden states.
3. **Never apply `SACReg` (`target_var=1.0`) to unit-normalized predictor outputs `z_pred`:** Conflicts directly with cosine/flow sphere normalization.
4. **Never pass `non_blocking=True` on temporary unpinned NumPy arrays to Apple Silicon MPS:** Python GC can free the buffer before Metal DMA finishes, silently zero-filling batches after `torch.mps.empty_cache()`. Always copy synchronously (`torch.from_numpy(batch).to(device)`), and compute 49K-vocab `F.cross_entropy` in FP32.
5. **Don't waste FLOPs on additive mid-layer residual foresight skips:** Zero-init gates (`foresight_gate_tanh`) stayed closed (`|gate| < 0.008`) across 5 independent runs (Flow, MoP, pure-future VSA, Cross-Depth). Keep mid-layer JEPA heads purely as training-time representation shapers and discard them at inference.
6. **Never reload unpacked `1.58-bit` ternary weights back into a training `BitLinear` module:** An already-quantized sparse ternary tensor $W_q \in \{-s, 0, +s\}$ with nonzero fraction $p \approx 0.65$ has `abs().mean() = p * s`, so passing it through `ste_ternary_weights()` a second time shrinks every layer's activations by $p$ (causing catastrophic logit collapse across depth!). Always unpack packed `1.58-bit` trits into plain `nn.Linear` inference weights with per-token INT8/INT4 activation hooks (see `load_bitnet_158_into_standard_model()` in `jepa_lm/quant.py`).
7. **Never fuse `device="cpu"` and `dtype=torch.bfloat16` in a single `.to()` call on PyTorch 2.6.0 MPS tensors:** Calling `param.detach().to(device="cpu", dtype=torch.bfloat16)` on a 1-D MPS parameter (such as `RMSNorm.weight`) **mutates the source MPS parameter storage in-place**, silently corrupting every norm vector if you subsequently save or evaluate the model (caught post-`EXP-019`, where 94/94 1-D `RMSNorm` gains shifted by up to `0.39` right before `torch.save`!). Always copy to CPU first, clone, and cast on CPU: `param.detach().cpu().clone().to(dtype=torch.bfloat16)`, and always save training checkpoints *before* calling any export utility.
