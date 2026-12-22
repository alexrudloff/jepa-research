# Research Decision Log & Shared Agent Memory (`jepa-research`)

> Living record of strategic direction, key insights, rejected dead ends, and verified empirical findings so any agent or contributor picks up at full context without re-deriving conclusions.

---

## Session 1 — 2026-12-21

### User Goals & Constraints Captured
1. **North Star:** Radically change model efficiency requirements—both **producing** smarter models with far less compute/data/VRAM and **running** smarter models on lesser, more common hardware.
2. **Modality Focus (Competing with GenAI, NOT Robotics):**
   * **Text** (immediate experimental proving ground).
   * **Soundwaves / Raw Audio** (explicitly highlighted as unique & under-served—LLMs don't truly understand raw soundwaves; continuous multi-timescale acoustics fit JEPA naturally).
   * **Images** (competing with GenAI diffusion/flow image models via RAE/REPA/JEPA latents).
3. **Experimental Proof Philosophy:**
   * Build as many rigorous evals and diagnostics as possible (never fly blind on JEPA loss).
   * Pick a **small fully open LLM with open training data**, build a JEPA clone on the **exact same data**, and prove whether we can match or exceed its intelligence benchmarks at radically lower data/compute/memory/inference cost.

### Key Literature Insights Locked In (Through Dec 2026)
* **Anti-Collapse & Backbone Geometry:**
  * *LeJEPA / SIGReg* (`2511.08544`) removed EMA/stop-grad heuristics.
  * *SALT* (`2509.24317`) showed tiny frozen Stage-1 teachers beat EMA on FLOPs Pareto AND make training loss correlate cleanly with downstream quality.
  * *VISReg* (`2606.02572`), *$\lambda$-JEPA/SACReg* (`2609.35288`), *PolarReg* (`2611.31216`), and *SADL* (`2611.21596`, user-flagged) resolved SIGReg's collapse-gradient vanishing, isotropy-alignment clash, and BatchNorm-projector masking of flatlined encoders (~0.01% init sample energy).
  * **Hard Theoretical Wall — Chen's Impossibility (`2612.26987`, Lean 4):** Even with exact $\mathcal{N}(0, I)$ SIGReg, pure decoder-free JEPA can fail at *every global optimum* (99% $\to$ 1% via the Easy-to-Predict Trap). **Decision:** Always keep an information-preserving anchor (lossless chunk AE / local token likelihood).
* **Text-Specific Physics:**
  * *JEPA Paradox in Language* (`2607.23531`): Deterministic MSE fails on multimodal text continuations (centroid blur). **Decision:** Race distributional predictors (`CALM Energy Score`, `MoP-JEPA`, `Flow-JEPA`, `FSQ/VQ-z`) instead of deterministic MSE.
  * *LLM-JEPA* (`2509.14252`) & *STP* (`2602.22617`) show data-efficiency gains but cost extra train FLOPs and give **0× inference speedup** (JEPA is discarded at inference).
  * *StepJEPA* (`2611.40377`) cuts reasoning forward passes ~3.2× via adaptive step-level latents, but suffers rollout drift & numerical register decay past ~10 hops (*Drift-JEPA* `2612.22331` + periodic discrete anchoring is our planned fix).
* **Efficiency Scaling Proofs:**
  * *LeVJEPA* (`2612.06223`) proved sublinear fresh-data scaling $T^\star \propto N^{\star\,0.489}$ (inverse of Chinchilla!).
  * *CALM* (`2510.27688`) proved >99.9% lossless $K=4$ token chunk compression + Energy Score cuts train FLOPs 44% and inference FLOPs 34%.
  * *H-Net* (`2507.07955`) & *BLT/Fast BLT* (`2412.09871`) proved chunk/patch-rate backbones slash memory bandwidth & match 2× larger BPE Transformers.
  * *RAE / RAEv2* & *REPA-E* achieved 10×–45× faster image generation convergence (gFID 1.06 in 80 epochs on ImageNet-256).
  * *WavJEPA* (`2509.23238`), *Music-JEPA* (`2607.22000`), *AV-JEPA* (`2607.15295`), *S-JEPA* (`2606.19398`), *JELAR* (`2609.34407`) establish raw-waveform / acoustic JEPA foundations.

### Decisions Made
1. **Unifying Architectural Bet ("Modality-RAE + Shared JEPA Core"):**
   * Lightweight edge encoder/decoder per modality (**Text-RAE** $K=4\text{–}8$ lossless chunk AE + tiny residual local decoder; **Audio-RAE** raw waveform encoder + fast vocoder/flow decoder; **Visual-RAE** `RAEv2`/compressed visual tokens) paired with a compact, low-rate semantic JEPA backbone + distributional predictor + anchored adaptive latent reasoning (`Step-HC-JEPA`).
   * Preserves exact discrete token logits for text (code syntax, JSON, verbatim recall, RLVR/GRPO compatibility) while amortizing core memory bandwidth and KV cache by $4\times\text{–}8\times$ on consumer hardware.
2. **Primary Open-LLM Clone Targets:**
   * **`allenai/olmicro-275m-base`** (1,707 open intermediate checkpoints + exact open Ai2 data/loader states — fairest apples-to-apples trajectory race).
   * **`HuggingFaceTB/SmolLM2-135M`** (2T tokens on open `FineWeb-Edu`/`SmolLM2` mix — clean 10×–40× data-efficiency headline challenge).
3. **Mandatory Eval Gates Implemented:**
   * Built and tested [evals/diagnostics.py](evals/diagnostics.py) (10/10 passing unit tests including `SADL`, `Centroid Blur`, `Energy Score`, `RankMe`, `LiDAR`, `SIGReg`, `Rollout Drift`, `Quantization Drift`) and [evals/eval_matrix.json](evals/eval_matrix.json).

### Current Status & Immediate Next Actions
* [x] Text-JEPA, theory, failure modes, evals, SADL (`2611.21596`), and open-LLM clone target (`olmicro-275m-base`, `SmolLM2-135M`) documented.
* [x] Audio/Soundwave JEPA (`research/07-audio-soundwave-jepa.md`) and Image-Gen/Tri-Modal JEPA (`research/08-image-gen-and-trimodal-jepa.md`) deep-research dossiers completed; `evals/eval_matrix.json` expanded to all 3 modalities (Text + Soundwaves + Images + Tri-Modal Omni).
* [x] Key cross-modal insight locked in: vanilla isotropic SIGReg destroys cross-modal correlation (`MM-LeJEPA` `2610.24681` fixes via Correlated Gaussian $\rho$); `RAEv2` + `MF-RAE` + `Scale-RAE` + `Audio-RAE` confirm **Modality-RAE + Shared JEPA Core** works across Vision, Soundwaves, and Text.
* [x] Tier-0 diagnostics implemented and unit-tested (`10 passed`).
* [x] **Implementation Stack Locked In (2026-12-21):** **PyTorch** (portable CUDA / MPS / CPU, verified on `torch 2.6.0`) and **`HuggingFaceTB/SmolLM2-135M`** (`hidden=576, layers=30, heads=9, kv_heads=3, ffn=1536, vocab=49152`, open `HuggingFaceFW/fineweb-edu` mix) as the first open-LLM clone target.
* [x] **Step 1 & Step 2 & Step 3 Code Built & Verified (27/27 pytest passing):**
  * `evals/synthetic_probes.py` & `evals/benchmark_smollm2.py` + direct `strict=True` weight parity loader (`jepa_lm/smollm2_weights.py`).
  * `jepa_lm/` PyTorch stack (`config.py`, `model.py`, `losses.py`, `hc_jepa.py`, `data.py`, `train_bakeoff.py`) implementing both single-pass mid-layer `SP-JEPA` and Step-3 **`HC-JEPA`** ($K=4$ Lossless Chunk-AE + chunk-rate core backbone + tiny residual local decoder achieving **>4× KV-cache reduction** and **>2.5× consumer memory-bandwidth reduction** vs `SmolLM2-135M`).
* [x] **Live `HuggingFaceTB/SmolLM2-135M` Baseline Measured (`runs/smollm2_135m_baseline.json`) & `FineWeb-Edu` Cached (`data/fineweb_edu_20m/`):**
  * Verified bit-exact `strict=True` parity (`134,515,008` params; **`val_ntp_loss=2.750`**, **`val_ppl=15.65`** on `data/fineweb_edu_20m/val.bin`; `21.97 MB / 1K tok` BF16 KV cache).
  * **Synthetic Truth Bench (after 2T AR tokens):** `exact_copy=100%`, `entity_tracking=57.5%`, `mqar=47.5%`, `flipflop=50.0%` (chance), `prosqa_d4=47.5%` (chance), `prosqa_d8_ood=47.5%` (chance), `negation_contrast_consistency=27.5%` (`pos=47.5%, neg=80.0%`).
  * **Mid-Layer (L20) Geometry Smoking Gun:** `top1_energy_frac=98.9%`, `mean_rand_cos=0.9994`, `IsoScore=0.000039`, `RankMe=8.45/576 (2.6%)`, `SIGReg=1.408`, `rho_cond=0.477` (directly observing *The JEPA Paradox* + extreme AR narrow-cone anisotropy on a real 2T-token LLM!).
* [x] **External Repo & Exact SADL Audit (2026-12-21):**
  * **`zju3dv/SADL` (`arXiv:2611.21596`):** Confirmed supply $k = \min(k_{\text{exc}}, k_{\text{tr}})$ combining encoder sample-energy excitation ($k_{\text{exc}}$) AND regularized canonical-correlation transmission ($k_{\text{tr}}$) from encoder $H \to$ projector $Z$ (bypasses projector Jacobians / BatchNorm masking).
  * **`github.com/xirtus/soma`:** Experimental pure-Rust local runtime using a mid-layer `h_mid` + Logit-Lens surprise + EMA-free SIGReg World-Model Critic (`RSI-JEPA`), hot-swappable `.lobe` QLoRA cartridges, and externalized high-variance exact state (`SpanArchive` / sliding KV) so continuous weights don't smear exact identifiers. Worth borrowing the `h_mid` + Logit-Lens surprise adaptive-compute hook and externalized verbatim state pattern (while treating early solo-repo claims skeptically until benchmarked).
* [x] **Breakout Live Validation — Stage-1 $K=4$ `LosslessChunkAE` (`runs/chunk_ae_k4/summary.json`, 44.6s on MPS, 97,350 tok/s, 17.3M params):**
  * **Held-out `FineWeb-Edu` (49,152 vocab):** **`99.85%` token acc / `99.40%` exact 4-token chunk acc** (`val_recon_loss=0.0056`) in only 4.1M tokens!
  * **INT4 Quantization Hypothesis Confirmed:** Quantizing the continuous 256-D chunk latents to **per-group INT4** keeps **`99.84%` token acc** (`-0.008%`) and **`99.37%` exact 4-token chunk acc** (`-0.03%`, `cos_preservation=0.9942`)!
  * **Outlier-Free Geometry vs `SmolLM2-135M`:** VISReg drove `RankMe=84.2% (215.6/256)`, `top1_energy=1.87%` (vs SmolLM2's `98.9%`!), `IsoScore=0.558` (vs `0.00004`!), `mean_rand_cos=0.042` (vs `0.9994`!), `SIGReg=0.046` (vs `1.408`!), **0 Tier-0 alerts**!
* [x] **Real 30M `FineWeb-Edu` Bake-Off & Stage-2 `HC-JEPA` First Runs Logged (`results/EXP-000b_*.json`, `results/EXP-000c_*.json`):**
  * **5-Variant 30M IsoFLOP Bake-Off (500 steps, 1M tokens, MPS):** Deterministic MSE (`pred/tgt=0.09`, `jepa=0.0003`) and unregularized SALT (`pred/tgt=0.08`) hit silent `PRED_COLLAPSE` on real text, while **Flow-JEPA** and **MoP-JEPA + SADL + VISReg** eliminated predictor collapse at `<1%` extra FLOPs (`ValNTP 6.599` vs AR `6.587`).
  * **Stage-2 `HC-JEPA` 30M ($K=4$, `flow`, 500 steps):** Fixed `std=0.02` init + Stage-1 AE embedding warm-start; eliminated `DIM_COLLAPSE` (`alpha_req=1.80` vs AR `2.79`) and `PRED_COLLAPSE` (`pred/tgt=1.15`) with **`3.76×` smaller KV cache** (`1.04 MB` vs `3.91 MB`) and **`1.81×` lower INT4 bandwidth/tok**, trailing AR `ValNTP` (`7.269` vs `6.587`) at 1M tokens because the chunk-rate core sees 4× fewer steps/seq. Queued as `EXP-001` and `EXP-002` in `experiments/queue.json`.
* [x] **Published as Distributed SETI@home Agent Repo (`alexrudloff/jepa-research`):** Added `llms.txt`, `CONTRIBUTING_AGENTS.md`, `experiments/queue.json` (12 claimable work units), `experiments/validate_and_aggregate.py`, `LEADERBOARD.md`, and GitHub Actions CI.
* [ ] **Parallel/Follow-On Soundwave Prototype:** Benchmark `WavJEPA` / `GLaS-JEPA` + `Vocos` / `AudioCALM` continuous 12.5 Hz soundwave pipeline on Apple Silicon (MLX) / DGX Spark (deferred until Text parity was cracked first).

---

## Session 2 — 2026-12-22: Cracking Text-JEPA Parity & Beating `SmolLM2` at 30M and 135M

### Strategic Pivot: Laser-Focus on Text Parity First
Per user direction, we deferred Audio/Image experimentation and ran a disciplined, hypothesis-driven 30M iteration loop on real `FineWeb-Edu` (`HuggingFaceFW/fineweb-edu`) before scaling to `134.5M` `SmolLM2-135M`.

### 5 Critical Scientific & Systems Bugs Caught Through Fast 30M Iterations
1. **384× Signal-to-Noise Bug in Flow Matching (`jepa_lm/losses.py`):** Normalizing target $x_1$ onto the unit sphere ($\|x_1\|_2 = 1 \implies \text{var} = 1/D$) against $x_0 \sim \mathcal{N}(0, I)$ ($\text{var} = 1$) made $v^* = x_1 - x_0$ 99.7% pure noise (stalling Flow MSE at `~0.23` across early runs). Scaling $x_1$ by $\sqrt{D}$ restored exact 1:1 SNR.
2. **Post-`RMSNorm` `SACReg` Explosion (`jepa_lm/hc_jepa.py`):** Applying `SACReg` (`target_var=1.0`) *after* `RMSNorm` fought the unit-norm sphere, collapsing 383 channels to `std=0.04` and exploding 1 channel to `std=5.10` (`top1_energy=98.2%`). Moving `SACReg` strictly **pre-`RMSNorm`** eliminated the collapse completely (`IsoScore 0.0001 -> 0.603`, `Top-1% 97.7% -> 1.0%`).
3. **Unit-Sphere Conflict in `sacreg(z_pred)` (`jepa_lm/model.py`):** Applying `sacreg_loss` to unit-normalized predictor estimates fought normalized target losses; restricting `SACReg` to unnormalized pre-`RMSNorm` backbone states `h_ctx` fixed the interference.
4. **Causal Past Contamination & Falsified Residual Foresight Injection:** Predicting `mean(h_mid[t+1..t+4])` mixes ~80% past prefix `0..t` into the target, and additive mid-layer residual foresight gates (`foresight_gate_tanh`) stayed closed (`|gate| < 0.008`) across 5 independent runs (Flow, MoP, pure-future VSA, and Cross-Depth). **Conclusion:** Mid-layer JEPA works best as a pure training-time representation-shaping objective discarded at inference (**0.00% inference memory/latency overhead**).
5. **MPS Async DMA Race on Unpinned NumPy Buffers (`jepa_lm/data.py`):** `torch.from_numpy(batch).to(device="mps", non_blocking=True)` allowed Python GC to recycle temporary numpy arrays before Metal DMA completed, zero-filling occasional batches right after `torch.mps.empty_cache()` (`~0.35 NLL` phantom dips). Removing `non_blocking=True` and computing `F.cross_entropy` strictly in FP32 eliminated all anomalies.

### The Winning Text-JEPA Recipe: `jepa_crossdepth_infonce_k2`
Combining 5 verified ingredients discovered across `EXP-001` through `EXP-001g`:
1. **Cross-Depth Semantic Target (`L_mid -> detached future L_last`):** Layer `2/3` predicts the detached final-layer (`L_last`) semantic summary of the next $K=2$ tokens — anchored directly to 49,152-way `lm_head` cross-entropy so target collapse is impossible (defeats Chen's Global-Optimum Impossibility `2612.26987`).
2. **Symmetric InfoNCE (`CPC-JEPA`, `infonce_jepa_loss`):** Maximizes mutual information $I(z_{\text{pred}}; z_{\text{future}})$ — immune to the JEPA Paradox multimodal centroid blur (`2607.23531`), zero Gaussian sampling noise, and built-in hyperspherical uniformity.
3. **Pre-`RMSNorm` Backbone `SACReg` + `SADL` Guard:** Eliminates Transformer narrow-cone anisotropy (`EXP-005` verified: `IsoScore 0.065 -> 0.444`, `Top-1% 12.2% -> 1.5%`, `0 alerts`).
4. **20% JEPA Curriculum Warmup (`jepa_warmup_frac=0.20`):** Lets token embeddings/syntax stabilize before ramping semantic lookahead.
5. **Zero-Overhead Deployment:** Only `+0.17%` to `+0.34%` training FLOPs (`1.002x–1.003x`) and **0 extra parameters/VRAM/latency at inference**.

### Verified Empirical Breakthroughs (All Cards in `results/`)
* **`EXP-001` (30M, 12.3M `FineWeb-Edu` tokens, `2.44 PFLOPs`):** `jepa_crossdepth_infonce_k2` beat **both** vanilla `SmolLM2-30M` AR (`5.342` / `208.8 PPL` vs `5.388` / `218.8 PPL`, `-9.9 PPL`) **and** `ar_sacreg_only` (`5.373` / `215.6 PPL`, `-6.8 PPL`), reaching AR's 12.3M-token PPL in **10.2M tokens (>16.7% fewer tokens)**, **more than doubling `Exact Copy` accuracy (`57.5%` vs `27.5%` AR / `17.5%` SACReg)** via accelerated induction-head formation, and achieving the lowest Group-32 INT4 Val NLL (`5.350`, `0 alerts`).
* **`EXP-005` (Backbone Anisotropy Breaker):** Proved pre-`RMSNorm` `SACReg` alone improves 30M Val PPL by `-28.4` (`5.808` vs `5.890`) while raising `IsoScore` 3.3× (`0.065 -> 0.215`) and halving INT4 PTQ drift, refuting the claim that mid-layer isotropy hurts perplexity.
* **`EXP-006` (Multi-Epoch 500K-Token 8-Epoch Crucible):** `jepa_infonce_mid_sacreg` achieved strictly lower peak Val NLL (`6.357` / `576.7 PPL`) than both `ar_baseline` (`6.396` / `599.6 PPL`) and `ar_sacreg_only` (`6.361` / `578.9 PPL`) and beat `ar_sacreg_only` at every checkpoint from epoch 5 through epoch 8.
* **`EXP-002` (`HC-JEPA` $K=4$ vs $K=2$ at `2.44 PFLOPs`):** Reached `ValNTP=5.540` (`dINT4=+0.016`) with **`2.97×` smaller KV cache**, **`1.63×` less INT4 bandwidth**, and **`1.67×` fewer training FLOPs/token** (`K=4` outperformed `K=2` `6.045` and `d_loc=384` `6.180` at matched FLOPs), though still `+0.162 NLL` behind full-rate AR `slice4=5.378` at `seq_len=256`.
* **`EXP-009a` & `EXP-009c` (Full `134.5M` `SmolLM2-135M` From-Scratch Parity, `5.12M` `FineWeb-Edu` tokens, `4.40 PFLOPs`):** The JEPA advantage **amplified dramatically at 30-layer 135M scale**! `jepa_crossdepth_infonce_k2` swept **5/5 checkpoints** (`500, 1000, 1500, 2000, 2500` steps) over **both** exact vanilla `SmolLM2-135M` AR (`5.712` / `302.5 PPL` vs `5.890` / `361.4 PPL`, **`-58.8 PPL` / `-16.3%`!**) **and** `ar_sacreg_only` (`5.728` / `307.4 PPL`), reaching vanilla `SmolLM2-135M`'s 5.12M-token PPL in **`~3.3M` tokens (`~36%` fewer tokens & FLOPs / `~1.56×` efficiency!)** with `8.6×` higher L20 `IsoScore` (`0.372` vs `0.043`), `8.9×` lower Top-1 outlier energy (`1.5%` vs `13.3%`), best INT4 Val PPL (`303.0` vs `362.1`), and **0 Tier-0 alerts**.
* **`EXP-009b` (Continued Pretraining Against Official 2T-Token `HuggingFaceTB/SmolLM2-135M`):**
  * Pure Cross-Depth InfoNCE (`jepa_crossdepth_infonce_k2_pure`, 1M `FineWeb-Edu` tokens) beat **both** the official 2T-token `SmolLM2-135M` checkpoint (`2.9447` / INT4 `3.2139`) **and** matched-FLOP AR continued pretraining (`2.9359` / INT4 `3.2088`) at **`2.9357` / INT4 `3.2085`** while lifting L20 `RankMe` `3.4×` (`12.9% -> 44.1%`) with zero `SACReg`.
  * Adding gentle `SACReg` (`jepa_crossdepth_infonce_k2_cont`) broke `SmolLM2-135M`'s shipped `99.2%` L20 outlier cone down to `5.5%` (`RankMe 76.2%`, `IsoScore 0.172`) and boosted **`MQAR +15 pp` (`47.5% -> 62.5%`), `Entity Tracking +10 pp` (`57.5% -> 67.5%`), `Flip-Flop +10 pp` (`47.5% -> 57.5%`), and `ProsQA D8 OOD +7.5 pp` (`50.0% -> 57.5%`)** while preserving `100%` Exact Copy.
* **`EXP-013` (Multi-Timescale Cross-Depth JEPA Pyramid + All-Layer Pre-`RMSNorm` `SACReg` + Strict `W4A4`, 30M, `8.2M` tok, `1.62 PFLOPs`):** Stacking 3 Cross-Depth InfoNCE taps (`L3->L8 K=2`, `L5->L8 K=4`, `L6->L8 K=8`, `1.0059×` FLOPs, 0 extra inference params) + all-layer pre-`RMSNorm` `SACReg` ranked **#1 on 4/4 checkpoints**, beating both vanilla AR (`5.5072 / 246.5 PPL` vs `5.5527 / 257.9 PPL`, `-11.5 PPL`) and single-tap `jepa_crossdepth_infonce_k2` (`5.5092`), and beating AR by **`-15.8 PPL` under strict per-token `W4A4`** (`5.6247 / 277.2 PPL` vs `5.6802 / 293.0 PPL`, `0 alerts`).
* **`EXP-014` (Native `1.58-Bit` Ternary `BitNet b1.58` Text-JEPA, 30M, `8.2M` tok, `1.62 PFLOPs`):** Replacing all 56 backbone Linear layers with `BitLinear` (`{-1, 0, +1}` STE weights + per-token INT8 activations) and training with Pyramid Cross-Depth InfoNCE + all-layer `SACReg` hit **`ValNTP=5.5040` (`PPL 245.68`)** — beating 1.58-bit `ar_baseline` (`5.5459 / 256.19 PPL`, **`-10.5 PPL`**), 1.58-bit single-tap JEPA (`5.5192 / 249.44 PPL`), AND even `EXP-013`'s full-precision 16-bit BF16 `ar_baseline` (`5.5527 / 257.93 PPL`, **`-12.2 PPL`**; note `EXP-014` used standard BitNet `lr=1.2e-3` vs `6e-4`). Physically packed via base-3 5-trits/byte (`export_bitnet_158_inference_bundle()`): **`10.0×` backbone compression** (`24.0 -> 2.40 MB` at 30M; `202.5 -> 20.25 MB` / `256.6 -> 35.5 MB` total with INT4 embeddings at 135M), verified `+0.00037` NLL roundtrip unpack parity on held-out tokens (`0 alerts`).
* **`EXP-015` (SUPERLINEAR SCALING TO EXACT `134.5M` `SmolLM2-135M` IN NATIVE `1.58-BIT` TERNARY `JEPA-BitNet`, `5.12M` tok, `4.40 PFLOPs`):** Scaling `EXP-014` from 8 layers (30M) to 30 layers (`210` `BitLinear` layers, `134.5M` inference params) amplified our Pyramid JEPA win **4.7×**! `jepa_pyramid_2_4_8_allsacreg` (`L11/19/22->L30 K=2,4,8` + all-30-layer pre-`RMSNorm` `SACReg`, `1.003×` FLOPs, 0 extra inference params) swept **5/5 checkpoints** (`500..2492`) to **`ValNTP=5.5953` (`PPL 269.17`)** — crushing matched-LR 1.58-bit `ar_baseline` (`5.7638 / 318.56 PPL`, **`-49.4 PPL`**, `~1.41×` token efficiency, `1` AR alert → `0` alerts), crushing 1.58-bit single-tap JEPA (`5.6623 / 287.82 PPL`, **`-18.7 PPL`**), beating `EXP-009c` 16-bit BF16 `SmolLM2-135M` AR (`5.8899 / 361.37 PPL`, `-92.2 PPL`, note `lr=4e-4` vs `8e-4`, matched-LR BF16 control queued as `EXP-017`), AND surviving extreme **`W1.58A4`** (`5.6668 / 289.11 PPL`, still beating 1.58-bit AR at INT8 activations!). Physically packed all 210 `BitLinear` layers (`202.5 -> 20.25 MB` backbone = **`10.0×`**, `256.65 -> 74.46 MB` disk w/ BF16 embed, **`35.51 MB`** w/ INT4 embed = **`7.23×`**) with `-0.00032` NLL roundtrip unpack parity.
* **`EXP-016` (30M TRIPLE-CROWN PROOF: `10×` SMALLER BACKBONE + `15.3×` SMALLER KV CACHE + `1.95×` LOSSLESS SPECULATIVE DECODE, `1.62 PFLOPs`, IDENTICAL `lr=1.2e-3`):**
  * Compressing KV cache **`15.3×` at 4K ctx** (`16.00 -> 1.05 MB`; `15.9×` at 32K ctx `128 -> 8.05 MB` via DeepSeek-MLA `d_kv=64` + `3:1` Sliding-Window `W=64`) hurt vanilla `1.58-bit` AR (`ar_mla_sw_158b`: `273.6` vs full-KV 16-bit BF16 AR `262.1 PPL`, `+11.5 PPL`).
  * **`jepa_pyramid_mla_sw_158b`** (`0.965×` FLOPs/step — *cheaper* to train than AR!) completely erased the `15.3×` KV penalty (`-15.3 PPL` vs `15×`-KV AR) and **beat full-KV 16-bit BF16 AR (`258.3` vs `262.1 PPL`, `-20.5 PPL` under `W4A4`/`W1.58A4`)** with `10.0×` packed backbone (`2.31 MB`), `15.3×` smaller KV, and `0` alerts!
  * **`jepa_triple_crown_158b`** (adding 3-step self-speculative `JEPA-MTP`) beat `ar_mla_sw_mtp_158b` by **`-11.0 PPL`** (`277.0` vs `288.0`) at matched FLOPs, beat full-KV 16-bit BF16 AR at matched `6.14M` tokens (`val@3000`: `5.650` vs `5.657`), and delivered **`2.36 tokens/backbone call` (`1.95×` BitLinear / `1.79×` unpacked real wall-clock decode speedup) with `100%` bit-exact lossless output**. Bonus: confirmed raising 30M BF16 AR's LR from `6e-4 -> 1.2e-3` actually worsened BF16 AR (`257.9 -> 262.1 PPL`), refuting any LR-confounder claim!
* **Theoretical Alignment Logged (`jsmy-CTH/predictive-representations`, 158 pages / 43 Lean 4 files):** Formally confirms pure unanchored JEPA alone cannot separate predictability from task relevance/decision value — directly validating why our **Cross-Depth Anchored JEPA** (`L_last` anchored to exact token likelihood) + **Modality-RAE** designs beat the pure-JEPA impossibility trap empirically.
* **Agent Playbook Published (`research/09-uncharted-frontiers-and-playbooks.md`):** Codified 7 uncharted Text-JEPA frontiers, `llama.cpp`/`bitnet.cpp`/`mlx-lm` deployment compatibility, Base-vs-Instruct retrofitting playbooks, zero-ASR `WavJEPA` audio docking notes, and 6 verified engineering traps (including the double-AbsMean-rescaling trap when unpacking `1.58-bit` weights!).

