# Image-Generation & Tri-Modal (Text + Image + Soundwave) JEPA on Lesser Hardware (2024–Dec 2026)

> **Headline Finding (Dec 2026):** In image generation, replacing legacy low-dim reconstruction VAEs (SD-VAE / FLUX-VAE) with **frozen semantic encoders + lightweight decoders (Representation Autoencoders — `RAE / RAEv2 / Scale-RAE`)** or aligning diffusion models to semantic representations (`REPA-E`, `REG`, `iREPA`) delivers **17.5×–63× faster training** and breaks ImageNet-256 down to **1.06 gFID in 80 epochs**. Combined with **1-step CFG-free MeanFlow (`MF-RAE`)** and **W4A4/INT4 quantization**, frontier-grade image generation fits inside **<3–5 GB VRAM** on consumer GPUs and Apple Silicon. Meanwhile, **no dominant end-to-end tri-modal (Text + Image + Soundwave) generative JEPA exists yet**—making a modular **Modality-RAE + Platonic/MM-LeJEPA** unified stack a wide-open frontier.

---

## 1. JEPA-Driven & SSL-Latent Image Generation (2024–Dec 2026)

| Method | Authors / Venue | arXiv ID | Core Mechanism | Headline Results (IN-256/512 & T2I) | Official Repo |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **D-JEPA** & **D-JEPA·T2I** | Chen et al. (ICLR 2025) | `2410.03755` / `2411.14808` | Masked JEPA reframed as generalized next-token prediction + per-token continuous flow/diffusion loss + Visual RoPE | IN-256 (no CFG): **2.04** (1.4B), **2.32** (687M); scales to 4K T2I | `D-JEPA/djepa-imagenet` |
| **REPA** | Yu et al. (ICLR 2025 Oral) | `2410.06940` | Aligns intermediate DiT/SiT hidden states to frozen DINOv2 patch features | **>17.5×** faster convergence; **1.42 gFID** | `sihyun-yu/REPA` |
| **VA-VAE + LightningDiT** | Yao et al. (CVPR 2025 Oral) | `2501.01423` | Aligns high-dim VAE tokenizer to vision foundation models | **2.11 gFID @ 64 ep** (**>21×** speedup); **1.35 gFID** SOTA | `hustvl/LightningDiT` |
| **REPA-E** | Leng et al. (ICCV 2025) | `2504.10483` | Uses REPA loss to unlock stable **end-to-end joint VAE + DiT tuning** | **>45×** vs vanilla / **>17×** vs REPA; **1.12 CFG / 1.69 no-CFG** | `End2End-Diffusion/REPA-E` |
| **HASTE** | (May 2025) | `2505.16792` | Feature + attention-map alignment + **one-shot stage-wise termination** | Kills late-stage REPA negative-cosine gradient conflict | — |
| **Dispersive Loss** | Wang & Kaiming He (Jun 2025) | `2506.09027` | Self-contained internal DiT hidden-state dispersion regularizer | **Zero external teacher / zero pretraining / zero extra params** | — |
| **REG** | Wu et al. (NeurIPS 2025) | `2507.01467` | Entangles image latents with single frozen foundation `[CLS]` token during denoising | **63×** vs SiT-XL/2 / **23×** vs REPA (<0.5% FLOPs); **1.36–1.40 CFG / 1.80 no-CFG** | `Martinser/REG` |
| **JEPA-T** | Wan et al. (Oct 2025) | `2510.00974` | JEPA transformer + post-predictor cross-attention text fusion + raw text injection before flow-matching loss | Unified class-cond & open-vocab T2I; task-agnostic backbone | `justin-herry/JEPA-T` |
| **RAE** | Zheng, Ma, Tong, Xie (ICLR 2026) | `2510.11690` | **Replaces VAE** with frozen DINOv2/SigLIP-2/MAE encoder + trained ViT decoder + wide $\text{DiT}^{\text{DH}}$ head + dim-shifted noise + noise-aug decoder | **1.13 CFG / 1.51 no-CFG** on IN-256 & 512; **40×–47×** vs legacy, **16×** vs REPA | `bytetriper/RAE` |
| **SVG** | Shi et al. (Oct 2025) | `2510.15301` | Frozen DINOv3 + lightweight **Residual Encoder** for high-freq details | **1.92 FID** (3.54 @ 80 ep); strong 5–25 step; **81.8% IN-1K Top-1** zero-tuning | `shiml20/SVG` |
| **MF-RAE** | Sony AI (Nov 2025) | `2511.13019` | **1-step MeanFlow** over RAE latents + Consistency Mid-Training (CMT) + distillation | **2.03 1-step FID** (IN-256), **3.23** (IN-512), **CFG-free**, **-83% train cost**, **-38% sampling GFLOPs** | `sony/mf-rae` |
| **JiT** | Li & Kaiming He (Nov 2025) | `2511.13720` | Raw pixel-patch ViT using **$x$-prediction** instead of off-manifold $\epsilon$/$v$ | Tokenizer-free, pretrain-free competitive IN-256 diffusion | `LTH14/JiT` |
| **iMF** | (Dec 2025) | `2512.02012` | Improved Mean Flows (average-velocity $u$ + in-context CFG) | **1.72 1-NFE FID** on IN-256 trained **from scratch** (no distillation) | `Lyy-iiis/imeanflow` |
| **iREPA** | Singh, Leng, Xie et al. (ICLR 2026) | `2512.10794` | Proves **spatial structure ($|r|>0.85$)** beats global semantics ($|r|=0.26$); <4-line Conv + SpatialNorm fix | Universal accelerator for REPA, REPA-E, MeanFlow, JiT | `End2End-Diffusion/iREPA` |
| **Scale-RAE** | Tong, LeCun, Xie et al. (Jan 2026) | `2601.16208` | Scales SigLIP-2 RAE + Qwen-2.5 to **0.5B–9.8B T2I** + OCR/synthetic decoder scaling | **4.0× faster** GenEval, **4.6× faster** DPG-Bench vs FLUX VAE; zero overfitting through 256 ep | `ZitengWangNYU/Scale-RAE` |
| **RAEv2** | Singh, Zheng, Xie et al. (May 2026) | `2605.18324` | Last-$k$ encoder layer sum + complementary RAE+REPA + **free internal REPA-head self-guidance** (as $x$-prediction) | **1.06 gFID in 80 ep** IN-256; $\text{EP}_{\text{FID}@2}=\mathbf{35}$ ep (vs 177 RAE); **>10× faster than RAE** | `nanovisionx/RAEv2` |
| **Semantic Detour Flow** | Dao, Mandt, Metaxas et al. (Nov 2026) | `2611.38522` | Pixel-space flow tracking DINOv2 semantics at high noise $\to$ crisp RGB at low noise | **Zero encoder/decoder at inference**; **1.43 FID** (256), **1.59** (512); sharp 1024² text/textures | `quandao10/detour-flow` |

---

## 2. Unified & Tri-Modal (Text + Image + Audio) JEPA Landscape

| Model | Date / arXiv ID | Modalities | Core Innovation | Key Results / Repo |
| :--- | :--- | :--- | :--- | :--- |
| **MM-LeJEPA** | Oct 2026 / `2610.24681` | Audio + Video (general multimodal) | Replaces isotropic SIGReg with **Correlated Gaussian target** (scalar $\rho$) preserving shared + modality-specific subspaces (**critical fix!**) | Heuristic-free (no EMA/negatives/decoder); AudioSet & VGGSound |
| **U-JEPA** | Nov 2026 / `2611.41048` | Image + Text | Purely predictive EMA alignment without contrastive negatives | Cuts COCO modality gap **0.48 (CLIP) $\to$ 0.29**; **+16% rel** zero-shot retrieval |
| **M3-JEPA** | ICML 2025 / `2409.05929` | Any-to-Any (Vision, Text, Audio) | **Multi-Gate MoE (MMoE)** predictor disentangling shared vs modality-specific paths | 140M trainable params: Flickr30k **97.8/97.8 R@1**, COCO-5K **87.7/89.7 R@1** (`HongyangLL/M3-JEPA`) |
| **Platonic JEPA & Platonic Reasoning** | Oct–Nov 2026 / `2610.39302`, `2611.41696` | Text $\leftrightarrow$ Vision / Audio / Science | Independent good-view JEPAs align via **single orthogonal rotation** fit on ~10–10K pairs | **109M text JEPA** out-aligns **72B–284B LLMs** w/ 42× fewer samples (`galilai-group/platonic-reasoning`) |
| **VL-JEPA** | Dec 2025 / `2512.10942` | Vision + Text | 1.6B continuous text-embedding prediction + **2.85× selective decoding** | 50% fewer trainable params vs token VLMs; beats CLIP/SigLIP2/PE on 16 video benchmarks |
| **MJEPA** & **LeAVJEPA** | Jun–Nov 2026 / `2606.25225`, `2610.06226` | Audio + Video | Unified encoder + bidirectional cross-modal prediction / SIGReg modality dropout | Frozen AS-20K **45.44 mAP** (`MJEPA`), ESC-50 **96.9%** (`MJEPA`) / **91.3%** (`LeAVJEPA`) |
| **Audio-RAE / RAESep / MIDI-RAE-JEPA** | Jul–Dec 2026 / `2610.26881`, `2612.30088`, `2608.04378` | Audio + Text / Music | Transfers RAE + LeJEPA generative framework directly to Text-to-Audio, sound extraction & music! | Proves **Modality-RAE + JEPA** generalizes cleanly across Vision AND Soundwaves |
| **PE-AV** *(Contrastive Ref)* | Dec 2025 / `2512.19687` | Audio + Video + Text | Meta Perception Encoder tri-modal contrastive baseline | Reference retrieval bar on AudioCaps, Clotho, AV & VT |

---

## 3. Specific Issues & Failure Modes (Image-Gen & Tri-Modal JEPA)

### 3.1 The High-Dimensional Semantic Diffusion Curse (768D–1152D)
Diffusing naively inside 768D–1152D JEPA/SSL latents (vs 4–16D SD-VAE) fails via four concrete mechanisms:
1. **Width bottleneck (`2510.11690`):** Fails unless $d_{\text{model}} \ge d_{\text{latent}}$ (cheaply fixed via RAE's wide shallow $\text{DiT}^{\text{DH}}$ head).
2. **Off-manifold $\epsilon$/$v$ blowup (`2511.13720`):** Noise fills 768D+ ambient space while data sits on a thin manifold $\implies$ use **$x$-prediction** (`JiT`, `RAEv2`).
3. **Noise-schedule mismatch (`2510.11690`):** Requires **dimension-dependent schedule shift** ($\propto \sqrt{\text{effective dim}}$).
4. **Few-step JVP gradient explosion (`2511.13019`):** Vanilla MeanFlow explodes in RAE space $\implies$ needs **Consistency Mid-Training (CMT)** (`MF-RAE`).

### 3.2 Appearance, Texture, Color Drift & OCR Collapse
* **Semantic invariance erases pixels:** I-JEPA/DINOv2/SigLIP discard micro-textures, exact hue, and fine glyphs $\to$ color drift, blurred faces, and **gibberish OCR/text rendering**.
* **Clean-latent decoder fragility:** Decoders trained only on clean encoder latents produce artifacts on imperfect generated latents.
* **Fixes:** Noise-augmented decoder training (`RAE`), **summing last-$k$ encoder layers** (`RAEv2`), parallel detail residual encoder (`SVG`), **OCR-heavy decoder data scaling** (`Scale-RAE`), or **pixel-space terminal flow** (`Semantic Detour Flow`).

### 3.3 Spatial Structure, Counting & Late-Stage Alignment Conflicts
* **Spatial structure > global semantics (`iREPA` `2512.10794`):** Linear-probe accuracy correlates weakly with FID ($|r|=0.26$), while pairwise patch spatial structure correlates strongly ($|r|>0.85$). Purely pooled/global semantic encoders break counting and exact layout on GenEval.
* **Late-stage REPA conflict (`HASTE` `2505.16792`):** At low noise ($t \le 0.1$) and late epochs, $\nabla\mathcal{L}_{\text{diff}} \cdot \nabla\mathcal{L}_{\text{REPA}} < 0$ — rigid alignment turns into a capacity straitjacket (fixed by stage-wise termination).
* **CFG failure in RAE (`2510.11690`):** Vanilla CFG degrades in RAE space; **RAEv2** replaces CFG/AutoGuidance with **free internal REPA-head self-guidance** (1× forward vs 2×!).

### 3.4 Tri-Modal Interference, Cone Gap & Isotropic SIGReg Failure
* **Isotropic SIGReg destroys cross-modal alignment (`MM-LeJEPA` `2610.24681`):** Applying vanilla isotropic $\mathcal{N}(0, I)$ SIGReg jointly across modalities penalizes cross-modal covariance! Must switch to **Correlated Gaussian ($\rho$)** targets.
* **Contrastive modality cone gap (`U-JEPA` `2611.41048`):** Contrastive loss segregates modalities into narrow disjoint cones (COCO gap ~0.48); non-contrastive predictive alignment cuts it to 0.29.
* **Modality dominance (`OmniBench`, `Daily-Omni`, `M3-JEPA`):** Text/visual shortcuts drown audio signals unless disentangled via **Multi-Gate MoE (`M3-JEPA`)**, **modality dropout (`LeAVJEPA`)**, and **bidirectional cross-modal prediction (`MJEPA`)**.

---

## 4. Consumer-Hardware Efficiency Projections (Images & Tri-Modal)

* **Quantization Stack:** **SVDQuant + Nunchaku** (`2411.05007`, W4A4 CUDA kernels migrating outliers into 16-bit low-rank branch) cuts 12B FLUX VRAM **3.5×–3.6×** (fits 16 GB laptop GPU) with **3.0×–10.1× speedup**; **MLX/MFLUX INT4** shrinks 12B FLUX to **9–11 GB unified RAM** on Apple Silicon.
* **Why JEPA/RAE Wins Consumer Hardware:** **Scale-RAE** operates strongly at **0.5B–2.4B** (5×–20× smaller than 12B FLUX), **MF-RAE / RAEv2** eliminate CFG's 2× pass and cut sampling to **1–4 NFEs**, and the **exact same frozen SigLIP-2/DINOv3/WavJEPA encoder** is amortized across **understanding AND generation**:
  * **Projected 1.6B–2.4B `RAEv2 + MF-RAE` (W4A4 / MLX INT4):** **<3–5 GB peak VRAM**, **<0.2–0.5s/image on RTX 4090**, **~2–6s/image on M3/M4 Pro/Max**.

---

## 5. Image-Gen & Tri-Modal Evaluation Suite

1. **Class-Conditional & Convergence:** ImageNet-256/512 **gFID (unguided & guided)**, **sFID**, **IS**, **Precision/Recall**, **rFID** (decoder), **$\text{FD}_r^6$**, and **$\text{EP}_{\text{FID}@2}$** (epochs to unguided FID $\le 2.0$ — RAEv2 target: 35 ep).
2. **T2I Compositional & Dense Alignment:** **GenEval / GenEval 2** (target $\ge 0.74\text{–}0.83$), **DPG-Bench** (target $\ge 82\text{–}88$), **T2I-CompBench++**, **OneIG-Bench**.
3. **OCR, Typography & Appearance Stress Tests:** **CVTG-2K**, **MARIO-Eval**, **DrawText** (word accuracy / NED / PaddleOCR), plus **PSNR / LPIPS / $\Delta E$ CIELAB color drift** on RAE decoders.
4. **Human Preference:** **HPSv2**, **ImageReward**, **PickScore**.
5. **Cross-Modal Geometry & Retrieval:** **MS-COCO 5K** & **Flickr30k** R@1/5/10, **Centroid Modality Gap** ($\le 0.29$), **AudioCaps / Clotho** R@1/5/10, frozen **AudioSet-20K / ESC-50 / IN-1K / ADE20K / NYUv2** (verifying perception isn't degraded by generation).
6. **True Tri-Modal (Audio + Image + Text) Reasoning:**
   * **OmniBench** (`2409.15272`, simultaneous Image+Audio+Text where single-modality shortcuts fail; early Gemini 1.5 Pro <50%).
   * **WorldSense** (`2502.04326`, ICLR 2026, 3,172 AVT MCQA).
   * **Daily-Omni** (`2505.17862`, fine-grained temporal sync + **mandatory modality-ablation protocol**: AV vs A-only vs V-only vs T-only to catch modality dominance!).
7. **Consumer-Hardware Deployment Scorecard:** Training FLOPs & GPU-hrs to GenEval $\ge 0.75$ / $\text{EP}_{\text{FID}@2}$; **seconds/image**, **NFE**, **peak VRAM/UMA**, and **$\Delta$FID / $\Delta$GenEval** from BF16 $\to$ FP8 $\to$ W4A4 / MLX INT4 on RTX 4090 (16–24 GB) and Apple Silicon M-series, plus **unified multi-task VRAM savings** from sharing one semantic encoder across Text + Image + Soundwaves.

---

## 6. The Grand Unified Architecture: Modality-RAE + Tri-Modal JEPA Core

All three GenAI modalities converge on **one unified consumer-hardware architecture**:

```text
[Text Tokens]    ──▶ Tiny Text-RAE (K=4–8 lossless AE + 20M residual local decoder)  ──┐
[Raw Soundwaves] ──▶ Tiny Audio-RAE (WavJEPA conv stem + 12.5Hz DAAM + Vocos/Flow)   ──┼──▶ Shared Compact JEPA Core
[RGB Images]     ──▶ Visual-RAE (RAEv2 last-k + iREPA + 1-4 step MF-RAE/Flow head)   ──┘    (MM-LeJEPA Correlated-Gaussian +
                                                                                             SADL + M3-JEPA MMoE +
                                                                                             Platonic Orthogonal Alignment +
                                                                                             Anchored StepJEPA Latent Reasoning)
```

* **Why this beats monolithic GenAI on lesser hardware:**
  * **Edge RAEs** handle local high-frequency physics/syntax cheaply (48 kHz waveform phase, 1024² RGB micro-textures & OCR, exact code brackets/numbers/JSON) — defeating **Chen's Impossibility (`2612.26987`)**, **slow-feature transient loss**, and **appearance drift**.
  * **Shared JEPA Core** runs at **low semantic frame rates** (4–8× fewer text steps, 12.5 Hz audio instead of 500 tok/s RVQ, compressed visual tokens) with **10×–45× faster training**, **4×–20× smaller KV caches**, **<10K-pair Platonic cross-modal alignment**, and **INT4/W4A4-friendly geometry**.
