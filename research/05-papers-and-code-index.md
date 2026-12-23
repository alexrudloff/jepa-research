# Master Index: Papers, Open-Source Repositories, Bugs & Eval Harnesses (2022–Dec 2026)

> Curated reference bibliography backing the `~/sites/jepa` research program. Organized by domain with exact arXiv IDs, code URLs, and practitioner caveats/gotchas.

---

## 1. JEPA Foundations, Theory & Anti-Collapse

| Paper | Authors & Date | arXiv ID | Core Contribution / Key Caveat |
| :--- | :--- | :--- | :--- |
| *A Path Towards Autonomous Machine Intelligence* | Yann LeCun (2022) | OpenReview | Original JEPA / H-JEPA / world-model manifesto. |
| *I-JEPA* | Assran et al. (Jan 2023) | `2301.08243` | Masked multi-block image latent prediction with EMA + stop-grad. |
| *MC-JEPA* | Bardes, Ponce, LeCun (Jul 2023) | `2307.12698` | Joint motion (optical flow) + VICReg content learning. |
| *IWM (Image World Models)* | Garrido et al. (Mar 2024) | `2403.00504` | Generalizes JEPA to transformation prediction; controls invariance vs equivariance. |
| *V-JEPA* | Bardes et al. (Apr 2024) | `2404.08471` | Spatiotemporal video latent feature prediction ($L_1$ + EMA). |
| *How JEPA Avoids Noisy Features* | Littwin et al. (Jul 2024) | `2407.03475` | Proves depth-induced regression-leverage implicit bias in self-distillation. |
| *JEPAs Focus on Slow Features* | Sobal et al. (Nov 2022) | `2211.10831` | Shows slow-feature preference (and static-distractor capture vulnerability). |
| *C-JEPA* | Mo & Tong (Oct 2024) | `2410.19560` | Combines I-JEPA with VICReg anti-collapse. |
| *V-JEPA 2* | Assran et al. (Jun 2025) | `2506.09985` | >1M hr video pretraining + V-JEPA 2-AC robotic planning (<62h DROID). |
| *SALT: Rethinking JEPA with Frozen Teachers* | Meta/Apple (Sep 2025) | `2509.24317` | Replaces EMA with small frozen Stage-1 teacher; dominates FLOPs Pareto & gives interpretable loss. |
| **LeJEPA (SIGReg)** | Balestriero & LeCun (Nov 2025) | `2511.08544` | Eliminates EMA/stop-grad via $\mathcal{O}(ND)$ Epps–Pulley isotropic Gaussian regularization (1 hyperparam). |
| *EB-JEPA* | Terver, LeCun, Bar et al. (Feb 2026) | `2602.03604` | Lightweight single-GPU JEPA reference library (image, video, control; no text). |
| *V-JEPA 2.1* | Mur-Labadia, LeCun, Bardes et al. (Mar 2026) | `2603.14482` | Dense all-token $L_1$ loss + deep multi-layer supervision; beats DINOv3-7B on NYUv2 depth. |
| **When Does LeJEPA Learn a World Model?** | Klindt, LeCun, Balestriero (May 2026) | `2605.26379` | **Lean 4 verified:** Gaussianity uniquely guarantees linear orthogonal identifiability under additive-noise transitions. |
| **VISReg** | Wu, Balestriero, Levine (Jun 2026) | `2606.02572` | Replaces SIGReg's vanishing near-collapse ECF gradients with Variance Floor + Sliced Wasserstein Distance. |
| **LeVJEPA** | Kuhn, LeCun, Balestriero et al. (Aug 2026) | `2608.27395` | 95% token dropping + block-causal video LeJEPA; **5.6×–20.8× less pretraining compute** than V-JEPA 2. |
| **$\lambda$-JEPA (SACReg)** | Demirel et al., ISTA (Sep 2026) | `2609.35288` | Fixes pre-projector backbone dimensional collapse via layerwise spectral $\lambda$-balance. |
| **SADL (Supply & Demand Loss)** | Junhan Sun et al., ZJU3DV (Nov 2026) | `2611.21596` | Uncovers ~0.01% init sample energy masked by BatchNorm projectors; zero-param one-sided encoder hinge cuts LeWM/INTACT collapse 50% $\to$ 0% (`zju3dv/SADL`). |
| **LeJEPA Features Are Not Isotropic** | Das & Chaudhari (Nov 2026) | `2611.31216` | Proves multi-view alignment couples norm & direction, contradicting isotropic Gaussianity (motivates *PolarReg*). |
| **Slow SVReg (Content–Geometry Tradeoff)** | Ren, Wang, LeCun et al. (Nov 2026) | `2611.35007` | Balances smooth metric geometry vs. preserving slowly-changing object pose. |
| **Scaling Laws for LeVJEPA** | Liu, Balestriero, Sous et al. (Dec 2026) | `2612.06223` | 5.5M–1.01B video scaling laws: **$T^\star \propto N^{\star\,0.489}$** (inverse of Chinchilla!). |
| **Why JEPA & LeJEPA Fail at Every Global Optimum** | Tianhao Chen (Dec 2026) | `2612.26987` | **Lean 4 verified impossibility:** Easy-to-Predict Trap drops 99% accuracy $\to$ 1% even under exact $\mathcal{N}(0, I)$ SIGReg. |
| **What Does a Predictive Objective Select?** | `jsmy-CTH/predictive-representations` (Dec 2026) | GitHub / Lean 4 | **158-page, 43-file Lean 4 formalization:** proves predictability $\neq$ task relevance $\neq$ decision value for pure decoder-free JEPA (time-reversibility, probabilistic prediction, freezing, and width scaling cannot rescue unanchored JEPA alone). Directly motivates our **Cross-Depth Anchored JEPA** & **Modality-RAE** designs. |

---

## 2. Text-JEPA, Language Reasoning & Multimodal Language

| Paper | Authors & Date | arXiv ID | Core Contribution / Key Caveat |
| :--- | :--- | :--- | :--- |
| *Discrete-JEPA* | Baek, Ren, Ahn et al. (Jun 2025) | `2506.14373` | VQ discretization on semantic tokens without reconstruction; stabilizes symbolic rollouts. |
| **LLM-JEPA** | Huang, LeCun, Balestriero (Sep 2025, ICLR 2026) | `2509.14252` | Hybrid NTP + cosine JEPA loss over paired views via $k$ `[PRED]` tokens; huge FT/anti-overfit gains, **2–3× train FLOPs**, 0× inference gain. |
| **VL-JEPA** | Chen, LeCun, Fung et al. (Dec 2025) | `2512.10942` | 1.6B VLM predicting `EmbeddingGemma` text embeddings via **Bidirectional InfoNCE** + 2.85× selective decoding. |
| **JEPA-Reasoner** | Liu, Chen, Woodruff (Dec 2025) | `2512.19171` | Decouples continuous EMA JEPA reasoning engine from separate linguistic "Talker" (+149.5% rel on GSM8K at 0.9B). |
| *JEPA as a Neural Tokenizer* | (Dec 2025) | `2512.07168` | DAAM + FSQ compact discrete codes from JEPA latents (speech/LM interfacing). |
| *BERT-JEPA / BEPA* | (Jan 2026) | `2601.xxxx` | Reorganizes `[CLS]` space with JEPA objective for language-invariant cross-lingual semantics. |
| **Semantic Tube Prediction (STP)** | Huang, LeCun, Balestriero (Feb 2026) | `2602.22617` | Single-stream geodesic tube regularizer + NTP; 16× data efficiency on `NL-RX-SYNTH`; global-vs-local & final-layer caveats. |
| *TC-JEPA* | Huang, Thilak, Susskind et al., Apple (May 2026) | `2605.03245` | Text-conditional visual JEPA resolving patch ambiguity via cross-attention without InfoNCE. |
| **DLLM-JEPA** | Sangdae Nam (Jun 2026) | `2606.00091` | Single-pass masked diffusion views (LLaDA-8B, Dream-7B); 33% fewer FLOPs than LLM-JEPA, +1.8 to +18.7 pp on GSM8K. |
| **The JEPA Paradox in Language** | Dinh & Vo (Jul 2026) | `2607.23531` | Formalizes conditional-variance centroid degeneracy & 4-stage collapse cascade in T-JEPA; proves marginal SIGReg alone fails. |
| *ProteinJEPA* | (Sep 2026) | `2609.xxxx` | Auxiliary latent prediction boosting protein LM pretraining alongside MLM/NTP. |
| **JPEG-DLM** (*One Latent, Many Tokens*) | (Sep 2026) | `2609.33698` | Joint compressor + latent flow-matching DLM + decoder via joint-embedding prediction. |
| *JELAR* | Wu et al. (Sep 2026) | `2609.34407` | JEPA-conditioned latent reasoning replacing textual CoT in audio-LMs (+9.1 pp MMAR). |
| **Proving & Improving Platonic Rep. Hypothesis with JEPAs** | Balestriero & LeCun (Oct 2026) | `2610.39302` | Proves orthogonal convergence under "good views"; 109M text JEPA out-aligns 72B LLMs with 42× fewer samples. |
| *V-JEPA-LM* | Kim, Kim, Choi (Nov 2026) | `2611.17831` | Counterfactual supervision forcing video-LLMs to use V-JEPA dynamics; 4B beats 8B models (72.1 vs 64.8). |
| **StepJEPA** | Elshabrawy, Utiyama, Aji (Nov 2026) | `2611.40377` | Step-level JEPA latent reasoning (<1% params) + SIGReg + adaptive halting + clickable decoder; 3.2× fewer passes, 99.25% ProntoQA; drift past ~10 hops. |
| **Platonic Reasoning** | Balestriero & LeCun (Nov 2026) | `2611.41696` | Wikipedia PVS + 10-pair ridge alignment bridging unpaired scientific modalities to generalist LLMs; 109M beats 284B on DINOv2 alignment. |
| *LR-JEPA* | OpenReview (2026) | OpenReview | Action-conditioned language reasoning search; strong FSA OOD, exposes **depth inversion on iGSM DAGs**. |
| *Operator Language Model (OLM)* | Toscano, Jiang, Karniadakis (Dec 2026) | `2612.22806` | Text-conditioned JEPA PDE world model across 30 equation families. |

---

## 3. Probabilistic ($z$) Predictors, World-Model Planning, Rollout Drift & RL

| Paper | Date / arXiv ID | Mechanism |
| :--- | :--- | :--- |
| **VJEPA / BJEPA** | Jan 2026 / `2601.14354` | Decoder-free variational JEPA + Product-of-Experts Bayesian belief transfer. |
| **Value-Guided JEPA** | Jan 2026 / `2601.00844` | IQL expectile regression aligns latent quasi-distance with reachability/value. |
| **Causal-JEPA** | Feb 2026 / `2602.11389` | Object-slot history masking induces latent causal interventions (~1% patch dims, +20% CLEVRER). |
| **RiJEPA** | Mar 2026 / `2603.13265` | Energy-based logical constraints + Langevin diffusion; documents logic-accuracy tradeoff. |
| **LeWorldModel (LeWM)** | Mar 2026 / `2603.19312` | 2-term loss ($\mathcal{L}_{\text{pred}} + \lambda\mathcal{L}_{\text{SIGReg}}$), 15M params, 48× faster planning than DINO-WM. |
| **Var-JEPA** | Mar 2026 / `2603.20111` | Coupled generative VAE formulation of JEPA. |
| **JEDI** | May 2026 / `2605.13013` | Online EDM-preconditioned latent diffusion JEPA world model. |
| **UWM-JEPA** | May 2026 / `2605.25313` | Density-matrix unitary predictor preserving belief entropy across blind rollouts. |
| **Fast-LeWM** | Jun 2026 / `2606.26217` | Parallel action-prefix prediction eliminates autoregressive rollout lag. |
| **AdaJEPA** | Jun 2026 / `2606.32026` | Closed-loop test-time adaptation inside MPC (28% $\to$ >60% OOD push success). |
| **MoP-JEPA / Branch-JEPA** | Jul 2026 / `2607.05238` | $K$-head mixture of predictors with winner-take-all + load balance (defeats centroid blur in 1 pass). |
| **Flow-JEPA / F-JEPA** | Aug 2026 / `2608.29029` | Conditional Flow Matching for robust trajectory-level latent dynamics. |
| **LEAP** | Sep 2026 / `2609.03294` | Quasi-Newton energy planning boosts frozen LeWM from 77.5% $\to$ 94.8%. |
| **Semigroup-JEPA (SG-JEPA)** | Sep 2026 / `2609.10464` | Enforces multi-horizon composability $P_{\Delta_1+\Delta_2} \approx P_{\Delta_2} \circ P_{\Delta_1}$. |
| **MA-JEPA** / **TD-JEPA** | Oct 2025 `2510.00739` / Sep 2026 `2609.33563` | TD successor features & multi-agent actor-critic RL in JEPA space. |
| **JEPA-TTT** | Oct 2026 / `2610.00722` | Persistent predictor-only TTT with dense replay (-83% rollout err, +153% planning gain). |
| **H-JEPA** | Oct 2026 / `2610.06805` | End-to-end multi-timescale hierarchical world model with SIGReg + IDM per level. |
| **RoboJEPA** | Oct 2026 / `2610.10515` | 22M–8B robotic latent predictor scaling laws across 12 embodiments. |
| **S-JEPA (Stochastic $z$)** | Nov 2026 / `2611.09302` | Learned Gaussian posterior $q_\psi(z \mid s_x, s_y)$ for stochastic transitions. |
| **Counterfactual World Models** | Nov 2026 / `2611.24778` | $O(h^2)$ residual-reuse counterfactual formula under smooth dynamics (fails at rigid jumps). |
| **CriticJEPA** | Nov 2026 / `2611.32357` | Flow proposals scored by frozen H-JEPA critic; eliminates gradient model-exploitation. |
| **Invariance Is Not Enough** | Dec 2026 / `2612.07779` | Shows invariance fails to preserve planning ranking under distractors without action grounding. |
| **Drift-JEPA** | Dec 2026 / `2612.22331` | Drift experience pool + risk-weighted recovery loss fixing open-loop rollout error. |

---

## 4. Adjacent Efficiency, Continuous-LM & Evaluation Papers

* **CALM** (*Continuous Autoregressive LMs*, Shao et al., Oct 2025, `2510.27688`): $K$-token VAE + Energy Score + **BrierLM**; 44% less train FLOPs, 34% less inference FLOPs.
* **H-Net** (Hwang, Wang, Gu, Jul 2025, `2507.07955`): Differentiable dynamic chunking matching 2× larger BPE Transformers.
* **Byte Latent Transformer (BLT)** (Pagnoni et al., Dec 2024, `2412.09871`) & **Fast BLT** (2026): Dynamic entropy byte patches up to 8B; 50% inference FLOPs reduction.
* **Large Concept Models (LCM / SONAR)** (Meta FAIR, Dec 2024, `2412.08821`): Sentence-level MSE (fails), Diffusion, and RVQ-LCM up to 7B.
* **COCONUT** (`2412.06769`), **CODI** (`2502.21074`), **SoftCoT** (`2502.12134`): Continuous CoT baselines.
* **MDLM** (`2406.07524`) & **LLaDA** (`2502.09992`): Masked diffusion LMs enabling `DLLM-JEPA`.
* **Energy-Based Transformers (EBTs)** (Jul 2025) & *AR LMs are Secretly EBMs* (Dec 2025).
* **LR-JEPA** (*Language-Reasoning JEPA: A Latent World Model for Planning over Language*, Laitenberger, Haller, Akbik, Dec 2026, `2612.35332`): Action-conditioned JEPA over logical derivation steps + TD energy head (remaining steps to goal); test-time latent lookahead search generalizes past training chain lengths where AR fails (so far tested only on synthetic deduction & dependency graphs — wide-open gap on real LLMs!).
* **Latent Context & Agent Tool Compression (2026):** **Coca-Cola** (*Tools Need Not Speak in Text: Latent Context Compression for Agents*, Tsinghua, Nov 2026, `2611.06500` — compresses agent tool outputs into continuous latent tokens, cutting tokens **70%–89% (`3.3×–9.3×`)** and runtime **24%–56%** while *improving* QA accuracy!) & **Latent Context Compilation** (CUHK/ByteDance, `2602.21221` — disposable LoRA compiles long contexts into **`16×–32×`** portable buffer tokens on `Llama-3.1-8B` / `Qwen3-8B`).
* **Quantization of JEPA World Models (Late 2026):** **WM-Quant** (`2611.21882`, rollout-aware PTQ for JEPA world models down to W4A4), **Rethinking Planning Recovery in Quantized Latent World Models** (`2611.40265`), and *A JEPA World Model at Two Bits per Weight: Leech Lattice Codes Compound Slower and Plan Better than Scalar GPTQ* (`2612.29741`, `pjmalandrino/llvq-tetra`, 24-D Leech lattice `Tetra` beats scalar GPTQ `84.5%` vs `78.9%` at 2 bpw) — confirming JEPA world models require rollout-aware / lattice quantization rather than bolting JEPA onto scalar PTQ of frozen AR LLMs (`EXP-021`).
* **Test-Time Latent World-Model Adaptation (2026):** **JEPA-TTT** (Zhang et al., Sep/Dec 2026) & **AdaJEPA** (Wang et al., Jun 2026) — online self-supervised predictor adaptation under dynamics shifts.
* **KV Quantization:** **SAW-INT4** (Apr 2026, Hadamard rotation + fused INT4 paged attention) & **Kitty** (late 2025, dynamic sub-2-bit KV cache up to 8× compression).
* **Key Eval & Diagnostic Refs:** RankMe (`2210.02885`), LiDAR (`2312.04000`), $\alpha$-ReQ (NeurIPS 2022), IsoScore (`2108.07344`), Wang & Isola (`2005.10242`), Platonic Rep. (`2405.07987`), Vafa Myhill-Nerode (`2406.03689`), Repeat After Me (`2402.01032`), MQAR (`2312.04927`), RULER (`2404.06654`), BABILong (`2406.06551`), NoLiMa (`2502.05167`), CONDAQA (`2211.00295`), NevIR (`2305.07614`), NegBench (`2501.09425`), GSM-Symbolic (`2410.05229`), JSONSchemaBench (`2501.10868`), SimpleQA (`2411.04368`), OLMES (`2406.08446`), EvalPlus (`2305.01210`), LiveCodeBench (`2403.07974`), RLVR Capability Boundary (`2504.13837`).

---

## 5. Audio / Soundwave JEPA & Continuous Audio Synthesis

| Paper | Authors & Date | arXiv ID | Core Contribution / Code |
| :--- | :--- | :--- | :--- |
| **A-JEPA** | Fei et al. (Nov 2023) | `2311.15830` | Log-mel ViT-B JEPA; **48.6% AudioSet-2M mAP** (beats Audio-MAE & BEATs). |
| **Audio-JEPA** | Tuncay et al. (ICME 2025 / Sep 2026) | `2507.02915` | <20% data/compute of w2v2; exposes $k$-NN vs linear-probe gap (`LudovicTuncay/Audio-JEPA`). |
| **WavJEPA / WavJEPA-Nat** | Yuksel, van Gerven, van der Heijden (Sep 2025) | `2509.23238` | **Raw 16 kHz waveform JEPA** (90M, trains on 2× H100; HEAR 66.0, ARCH 92.3); binaural RIR (`labhamlet/wavjepa`). |
| **DAAM-JEPA** (*JEPA as Neural Tokenizer*) | Ioannides, LeCun et al. (Dec 2025) | `2512.07168` | **2.5 Hz** semantic rate / 47.5 tok/s via DAAM + FSQ + HiFi-GAN (`gioannides/Density-Adaptive-JEPA`). |
| **S-JEPA (Speech)** | Ioannides et al. (Jun 2026) | `2606.19398` | 51.8M soft GMM posteriors; matches HuBERT-B ER (64.83%) w/ 55% params (`gioannides/s-jepa`). |
| **MJEPA** | Teotia, Bardes, Ballas, Meta FAIR (Jun 2026) | `2606.25225` | Unified Audio+Video JEPA; frozen attentive probe **96.9% ESC-50**, **45.44 mAP AS-20K** (`facebookresearch/MJEPA`). |
| **Music-JEPA** | Wang, Fang, LeCun (Jul 2026) | `2607.22000` | Action-conditioned piano sound world model; zero-decoder transcription via latent planning. |
| **GLaS-JEPA** | Botté, Ravanelli et al. (Sep 2026) | `2609.37798` | **57M Conformer + SIGReg** (no EMA/VQ/contrastive); **6.89% frozen SUPERB WER**. |
| **LeAVJEPA / AV-JEPA** | Robson, Solin et al. (Jul–Nov 2026) | `2607.15295` / `2610.06226` | Audio-Visual LeJEPA/SIGReg with modality dropout (`AaltoML/LeAVJEPA`). |
| **JELAR** | Wu et al. (Sep 2026) | `2609.34407` | Frozen WavJEPA latent reasoning for LALMs (**+9.10 pp MMAR**, **+9.29 pp MMAU Speech**). |
| **Kyutai CALM / Pocket TTS** | Rouard et al. (Sep 2025) | `2509.06926` | Continuous AR consistency-MLP audio LM; ~100M CPU real-time TTS (`kyutai-labs/pocket-tts`). |
| **AudioCALM** | HKUST / Tongyi (Jun 2026) | `2606.23080` | Universal continuous AR-Flow LM unifying speech, SFX & music without RVQ. |
| **AG-REPA / PhASE-Flow / RFSQ / Vocos / BigVGAN v2** | `2603.01006`, `2606.17806`, `2508.15860`, `2306.00814`, `2206.04658` | — | Audio flow alignment (SCD discovery), residual FSQ, fast Fourier iFFT (`gemelo-ai/vocos`) & universal Snake vocoder (`NVIDIA/BigVGAN`). |

---

## 6. Image-Generation (RAE/REPA/JEPA) & Tri-Modal / Omni JEPA

| Paper | Authors & Date | arXiv ID | Core Contribution / Code |
| :--- | :--- | :--- | :--- |
| **D-JEPA** & **D-JEPA·T2I** | Chen et al. (ICLR 2025) | `2410.03755` / `2411.14808` | Masked JEPA + per-token continuous diffusion/flow loss (`D-JEPA/djepa-imagenet`). |
| **REPA** & **REPA-E** & **iREPA** | Yu / Leng / Singh / Xie (ICLR 2025–2026) | `2410.06940`, `2504.10483`, `2512.10794` | 17.5×–45× DiT speedups; spatial structure ($|r|>0.85$) beats global semantics (`End2End-Diffusion/REPA-E`, `iREPA`). |
| **HASTE** & **REG** & **Dispersive Loss** | (May–Jul 2025) | `2505.16792`, `2507.01467`, `2506.09027` | Stage-wise REPA termination; **63×** speedup (`Martinser/REG`); teacher-free dispersion. |
| **RAE** & **Scale-RAE** & **RAEv2** | Zheng, Tong, Singh, LeCun, Xie (Oct 2025–May 2026) | `2510.11690`, `2601.16208`, `2605.18324` | Replaces VAEs with frozen SSL encoders; **1.06 gFID in 80 ep**, free internal self-guidance, 4×–4.6× faster 9.8B T2I (`bytetriper/RAE`, `ZitengWangNYU/Scale-RAE`, `nanovisionx/RAEv2`). |
| **SVG** & **MF-RAE** & **iMF** & **Semantic Detour Flow** | (Oct 2025–Nov 2026) | `2510.15301`, `2511.13019`, `2512.02012`, `2611.38522` | DINOv3+Residual (`shiml20/SVG`); **1-step CFG-free 2.03 FID** (`sony/mf-rae`, -83% train); decoder-free RGB detour (`quandao10/detour-flow`). |
| **JEPA-T** | Wan et al. (Oct 2025) | `2510.00974` | JEPA + cross-attention text fusion before flow matching (`justin-herry/JEPA-T`). |
| **MM-LeJEPA** | Bai et al. (Oct 2026) | `2610.24681` | **Correlated Gaussian** target ($\rho$) fixing isotropic SIGReg's cross-modal destruction. |
| **U-JEPA** & **M3-JEPA** | (ICML 2025 / Nov 2026) | `2611.41048`, `2409.05929` | Non-contrastive gap drop (0.48 $\to$ 0.29); Multi-Gate MoE (`HongyangLL/M3-JEPA`). |
| **Audio-RAE / RAESep / MIDI-RAE-JEPA** | (Jul–Dec 2026) | `2610.26881`, `2612.30088`, `2608.04378` | Extends RAE + LeJEPA generation directly to Text-to-Audio, sound separation & music. |
| **SVDQuant / Nunchaku** & **SANA-Sprint** | MIT HAN Lab / NVIDIA (2025) | `2411.05007`, `2503.09641` | W4A4 DiT quantization (3.5× VRAM cut, 3–10× speedup on 4090); 1-step 1024² in 0.31s. |
| **OmniBench / WorldSense / Daily-Omni** | (2024–2026) | `2409.15272`, `2502.04326`, `2505.17862` | True Audio + Image/Video + Text joint reasoning & modality-ablation evals. |

---

## 7. Open-Source Codebases & Practitioner Gotchas

| Repo | Focus | Known Bugs / Gotchas to Avoid |
| :--- | :--- | :--- |
| `galilai-group/llm-jepa` | Official LLM-JEPA + STP (`finetune.py`, `stp.py`) | 4D `--additive_mask` breaks left-padding & FlashAttention; 2–3× train FLOPs; `--jepa_ratio` dropout hack. |
| `galilai-group/lejepa` | Official LeJEPA / SIGReg (~50-line core) | Issues `#51`/`#53` (EppsPulley integration bugs), `#17` (projector vs backbone rank gap), small-batch starvation. |
| `zju3dv/SADL` & `zju3dv/INTACT-JEPA` | Official SADL (`2611.21596`) & search-free INTACT world model | Supply $k = \min(k_{\text{exc}}, k_{\text{tr}})$ using excitation + regularized CCA transmission directly on encoder; small-scale visual/control validation so far. |
| `xirtus/soma` | Experimental pure-Rust local AI runtime (`RSI-JEPA` critic + `.lobe` QLoRA cartridges + EGM working graph) | Interesting patterns for consumer hardware: mid-layer `h_mid` + Logit-Lens surprise + EMA-free SIGReg critic, keeping exact identifiers out of neural weights in a sliding KV / SpanArchive; early experimental repo (verify claims empirically). |
| `KlindtLab/lejepa-identifiability` | Lean 4 identifiability proofs + world-model sims | Idealized additive-noise Gaussian assumptions. |
| `MLO-lab/LeVJEPA` | Video LeJEPA + 95% token dropping | Useful reference for Muon-AdamW + SIGReg scaling setups. |
| `facebookresearch/jepa` & `facebookresearch/eb_jepa` | V-JEPA 2 / 2-AC & single-GPU EB-JEPA toolkit | Zero text modules; EB-JEPA `#10` documents parallel unroll drift. |
| `delong-chen/VL-JEPA` & `JosefAlbers/vl-jepa` (MLX!) | VL-JEPA reference + Apple Silicon MLX port | Uses Bidirectional InfoNCE, not MSE; MLX port great reference for local Mac inference benchmarks. |
| `shaochenze/calm` | Continuous Autoregressive LMs (VAE + Energy Score + BrierLM) | Narrow $K$ sweet spot ($K=4$); community runs hit word salad if AE recon <99.9%. |
| `goombalab/hnet` & `lucidrains/h-net-dynamic-chunking` | Differentiable dynamic chunking | Routing collapse + jagged batch kernel overhead. |
| `facebookresearch/blt` | Byte Latent Transformer | Watch HF `#49185` 512-token entropy sliding-window bug collapsing patches to ~1.2 bytes! |
| `facebookresearch/large_concept_model` | Meta LCM (SONAR) | No pretrained weights released (`#26`, `#28`); fragile `fairseq2` pins (`#30`). |
| `facebookresearch/coconut` / `zhenyi4/codi` / `afz225/stepjepa` | Latent CoT & StepJEPA | Curriculum fragility (`coconut`), fixed budget (`codi`), rollout drift >10 hops (`stepjepa`). |
| `EleutherAI/lm-evaluation-harness`, `huggingface/lighteval`, `UKGovernmentBEIS/inspect_ai`, `embeddings-benchmark/mteb`, `evalplus/evalplus`, `hsiehjackson/RULER`, `livecodebench/LiveCodeBench` | Standard open-source evaluation harnesses | Pin OLMES prompt configs; override `loglikelihood` to score negative JEPA energy where needed. |
