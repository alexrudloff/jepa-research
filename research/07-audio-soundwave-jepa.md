# Audio & Soundwave JEPA: Competing with GenAI on Lesser Hardware (2023–Dec 2026)

> **Why Soundwaves Are JEPA's Unique High-Leverage Frontier:** Standard LLMs and "omni" models are fundamentally mismatched with raw soundwaves. Raw PCM runs at **16,000–48,000 samples/sec**; even neural RVQ audio codecs (EnCodec, DAC, Mimi) explode into **100–1,000+ discrete tokens/sec** (destroying attention & KV caches on consumer hardware), while ASR pipelines throw away prosody, emotion, timbre, music harmony, room acoustics, overlapping speakers, and physical sound physics. Soundwaves are continuous, locally smooth, and multi-timescale—natural JEPA turf.

---

## 1. State of Audio & Soundwave JEPA (2023–Dec 2026)

| Model | Authors & Date | arXiv ID | Input Domain | Scale & Objective | Compute & Data | Headline Results | Open-Source Code / Weights |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A-JEPA** | Fei et al. (Nov 2023) | `2311.15830` | Log-mel spectrogram | ViT-B (86M), EMA + curriculum block masking | AudioSet-2M | **AS-2M: 48.6% mAP** (beats Audio-MAE 47.3%, BEATs 48.0%); **AS-20K: 38.4%** | HF paper card |
| **Audio-JEPA** | Tuncay et al. (ICME 2025 / rev. Sep 2026) | `2507.02915` | 32 kHz log-mel (16×16 patches) | ViT-B (86M), I-JEPA EMA, zero HPO | AudioSet (**<20% data/compute** of w2v2/d2v) | X-ARES $k$-NN 1st on music/SFX (**FMA-s 0.449**, **GTZAN 0.452**, **ESC-50 0.140**); exposes linear-probe gap (ESC-50 0.229 vs d2v 0.510) | `LudovicTuncay/Audio-JEPA` · HF `ltuncay/Audio-JEPA-base` (MIT) |
| **WavJEPA** & **WavJEPA-Nat** | Yuksel, van Gerven, van der Heijden (Sep–Nov 2025) | `2509.23238` | **Raw 16 kHz waveforms** (mono & binaural multi-ch) | 7-layer CNN (4M, 100 Hz) + ViT-B (86M) + ViT-S pred (22M); **90M Base / 200M Nat** | AudioSet unbal (1.74M clips), **only 2× H100 GPUs**! | **Base:** HEAR **66.0**, ARCH **92.3**, NatHEAR **62.1**. **Nat:** extreme noise/3D-RIR stability (NatHEAR **61.2**) | `labhamlet/wavjepa` · HF `labhamlet/wavjepa-base` |
| **DAAM-JEPA** (*JEPA as a Neural Tokenizer*) | Ioannides, Shwartz-Ziv, LeCun et al. (Dec 2025) | `2512.07168` | Raw speech $\to$ **2.5 Hz** latent $\to$ FSQ $\to$ waveform | JEPA + **DAAM** (GMM density-adaptive gating) + codebook-free **FSQ** (16k vocab) + HiFi-GAN | 2-stage SSL + vocoder | **2.5 Hz semantic frames / 47.5 tok/s** reversible tokenization; matches standard codecs at a fraction of token bandwidth | `gioannides/Density-Adaptive-JEPA` |
| **S-JEPA** | Ioannides et al. (Jun 2026) | `2606.19398` | Speech (MFCC $\to$ conv features) | **51.8M** conv-transformer; soft GMM posteriors via continuous KL (no offline k-means) | LibriSpeech | Sub-90M SUPERB Pareto SOTA: **12.10% greedy / 8.50% LM WER**; **ER 64.83%** (matches HuBERT-B w/ 55% params) | `gioannides/s-jepa` |
| **GLaS-JEPA** | Botté, Ravanelli et al. (Sep 2026) | `2609.37798` | Speech | **57M Conformer**, **LeJEPA / SIGReg** (**NO EMA, NO discrete targets, NO contrastive loss**) | LibriSpeech 960h | Frozen SUPERB: **6.89% WER** ASR, **25.87% CER** slot filling — crushes sub-90M non-distilled speech SSL | arXiv `2609.37798` |
| **MJEPA** | Teotia, Bardes, Rabbat, Ballas (Meta FAIR / NYU, Jun 2026) | `2606.25225` | **Audio + Video** (single shared encoder) | Shared ViT-L / ViT-g (1B), within- & cross-modal JEPA | AudioSet-2M + 2M videos | Frozen attentive probe (ViT-g): **AS-20K 40.97 (Audio) / 45.44 (A-V) mAP** (>+6.8 mAP over frozen SOTA); **ESC-50 96.9%** (beats fine-tuned XKD!) | `facebookresearch/MJEPA` |
| **AV-JEPA / LeAVJEPA** | Robson, Solin et al. (Jul–Nov 2026) | `2607.15295` $\to$ `2610.06226` | **Audio + Video** (early-fusion ViT) | Shared ViT-B/L, **LeJEPA / SIGReg** + modality dropout (**NO EMA, NO decoder**) | AudioSet, VGGSound | Frozen attentive probe: **AS-20K 36.0 mAP**, **ESC-50 91.3%**; FT **VGGSound 61.1%** | `AaltoML/LeAVJEPA` |
| **Music-JEPA** | Wang, Fang, LeCun (Jul 2026) | `2607.22000` | Piano log-mel ($s$) + piano-roll/pedal ($a$) | Action-conditioned JEPA world model | MAESTRO + ASAP | Beat/key/composer + **zero-decoder automatic music transcription via latent planning** | `zzwaang.github.io/music-jepa-demo/` |
| **JELAR** | Wu et al. (NTU / AI Singapore / PKU, Sep 2026) | `2609.34407` | **Raw waveform $\to$ LALM latent reasoning** | Frozen **WavJEPA** + non-causal expert + Qwen2-Audio backbone | Replaces textual CoT with WavJEPA-grounded continuous latent targets | **MMAU-mini 62.40%** (+2.70 pp vs Audio-Reasoner, +13.20 pp vs Qwen2-Audio; Speech **+9.29 pp**); **MMAR 52.80%** (**+9.10 pp**) | arXiv `2609.34407` |

---

## 2. Generative Soundwave Synthesis from JEPA & Continuous Audio Latents

Because JEPA deliberately strips unpredictable micro-waveform phase/texture noise in latent space, **competing with GenAI audio requires pairing semantic JEPA latents with a lightweight stochastic synthesis decoder**. Four production-proven patterns dominate 2025–2026:

1. **Continuous Autoregressive Audio LMs (Bypassing RVQ Explosion Completely!):**
   * **Kyutai CALM** (`arXiv:2509.06926`, Rouard et al.): Causal Transformer outputs continuous context conditioning a tiny **MLP consistency head** that samples the next continuous 12.5 Hz Mimi VAE frame—beating discrete ALMs at lower compute! Its ~100M edge descendant **Pocket TTS** (`github.com/kyutai-labs/pocket-tts`) runs voice cloning **faster than real time on a laptop CPU**.
   * **AudioCALM** (`arXiv:2606.23080`, HKUST/Alibaba): Universal continuous AR LM unifying **speech, SFX, and music** via block-causal AR-Flow attention + thin rectified-flow velocity head + Asymmetric MoME; beats discrete unified baselines (UniAudio / VALL-E).
   * **DiTAR / DiTAR+** (`2502.03930`, `2609.13909`, ByteDance): Patch-causal AR LM + local bidirectional diffusion (`LocDiT`); 2.17% long-form WER.
   * **MELLE** (`2407.08551`) & **KALL-E** (`2412.16846`): Single-stage continuous spectral/VAE next-distribution AR prediction without iterative diffusion loops.
2. **Flow Matching in SSL Space + Audio REPA:**
   * **PhASE-Flow** (`2606.17806`): Rectified flow matching directly in SSL latent space before vocoding.
   * **AG-REPA** (`2603.01006`, ICML 2026): Discovers *Store-Contribute Dissociation (SCD)*—the DiT layer storing semantics isn't the layer driving velocity prediction—and aligns audio flow DiTs to SSL teachers via forward-only gate ablation.
   * **RFSQ** (`2508.15860`): Scale-conditioned Residual FSQ beats RVQ on DNSMOS at 1.8 kbps without codebook collapse.
3. **Lightweight Neural Vocoders (The Final 24–48 kHz Waveform Edge):**
   * **Vocos** (`2306.00814`, `gemelo-ai/vocos`): Predicts complex Fourier mag+phase $\to$ direct iFFT; **~10× faster** than time-domain GANs (**RTF < 0.05 GPU, real-time on CPU**), zero transposed-conv checkerboard aliasing. Best choice for consumer hardware.
   * **BigVGAN v2** (`2206.04658`, `NVIDIA/BigVGAN`): Periodic `SnakeBeta` activations + anti-aliasing + multi-scale sub-band CQT discriminator; gold standard for **polyphonic music, singing, and SFX** (RTF $\ll 0.1$ GPU).
   * **HiFi-GAN** (`2010.05646`): RTF ~0.006 on V100 / >1× RT on CPU for clean speech (used in `DAAM-JEPA`), but degrades on polyphonic music.

### Why Discrete RVQ Fails Consumer Hardware vs. Continuous / JEPA Audio
* **EnCodec** (`2210.13438`) / **DAC** (`2306.06546`): **450–1,000+ tokens/sec** across 8–32 codebooks $\to$ 1 minute of audio = 27,000–60,000 tokens!
* **Mimi** (`2410.00037`): 12.5 Hz × 8 codebooks = 100 tok/s (1.1 kbps, 80ms frame, 200ms full-duplex).
* **DAAM-JEPA (`2512.07168`) & AudioCALM (`2606.23080`)**: **2.5–25 semantic frames/sec** (continuous or compact FSQ) $\to$ **5×–40× shorter sequences**, radically smaller KV caches, and CPU/Mac-friendly inference!

---

## 3. Eight Audio/Soundwave-Specific JEPA Failure Modes

1. **Slow-Feature Bias Erasing Sharp Transients & Onsets (`arXiv:2211.10831`):** Masked latent prediction minimizes MSE by tracking macro-context (speaker ID, genre, room ambience) while smoothing out high-frequency impulses (drum hits, guitar plucks, plosives `/p/, /t/, /k/`). *Fix:* Salience-adaptive pooling (`DAAM`), soft GMM phonetic anchors (`S-JEPA`), or an explicit high-rate local residual / onset-detection auxiliary path.
2. **4-Order-of-Magnitude Timescale Mismatch:** Soundwaves simultaneously encode 1–10ms pitch periods, 20–80ms phonemes, 200ms syllables, 1–5s prosody, and 10–60s musical form. Fixed 2D spectrogram patches (`Audio-JEPA` 16×16) ace music genre yet fail fine speech commands (`0.009` FSC $k$-NN); fixed 2s crops (`WavJEPA`) cap long-form structure.
3. **Phase & Vocoder Reconstruction Ceiling:** Mel-spectrogram JEPAs discard phase; even raw-waveform JEPAs train higher ViT layers to be phase-invariant. Deterministic vocoding of high-level JEPA latents sounds buzzy/over-smoothed—requires **stochastic flow/consistency decoding** (`CALM`/`AudioCALM`/`Vocos`) or a local low-level acoustic skip connection.
4. **Polyphony & Overlapping Source Entanglement:** Simultaneous voices/instruments superpose additively; masked latent predictors blur concurrent streams without source-aware slots or high-bandwidth continuous latents (explaining why single-CB speech codecs collapse on orchestral music).
5. **Bidirectional Context vs. Streaming Full-Duplex Latency:** Native JEPA uses bidirectional unmasked context + 2s windows, whereas conversational voice AI needs **<200ms causal streaming** (Mimi 80ms frame / Moshi 160–200ms). Forcing naive causal masking hurts JEPA target quality unless using block-causal chunked training (`LeVJEPA` / `AudioCALM` block-causal AR-Flow).
6. **Silence Collapse & Room Reverberation (RIR):** Silent masked spans predicted from silence yield MSE $\approx 0$ (starving gradients—solved by **SIGReg/SADL/VISReg** as in `GLaS-JEPA` & `LeAVJEPA`). Single-channel raw waveforms suffer room phase cancellation (forcing binaural + 3D RIR training in `WavJEPA-Nat`).
7. **Cluster Cohesion vs. Linear Separability Gap (`Audio-JEPA` `2507.02915`):** Latent prediction builds tight $k$-NN neighborhoods (winning GTZAN/FMA) *without* global linear separability (poor single-layer linear probe on ESC-50: 0.229 vs data2vec 0.510). *Diagnostic rule:* Always evaluate **both** $k$-NN and attentive pooling (as in `MJEPA`/`LeAVJEPA`), not just linear probes.
8. **Wide Acoustic Dynamic Range & Quantization Fragility:** Audio encoders/vocoders have far wider activation ranges than text LLMs. Naive INT8/INT4 PTQ induces "jagged robustness" and bias amplification; requires audio-calibrated PTQ (e.g., ESC) or SIGReg/VISReg outlier suppression, plus scale-conditioned **RFSQ** (`2508.15860`) if quantizing latents.

---

## 4. Audio Understanding, Reasoning, Generation & Efficiency Evals

### Pillar A — Acoustic Representation & Understanding
* **AudioSet-2M & AS-20K (mAP):** Frozen attentive probe SOTA: `MJEPA ViT-g` (40.97 audio / 45.44 A-V); Fine-tuned AS-2M: `A-JEPA` 48.6%, `SSLAM` ~50.2%.
* **HEAR, ARCH & NatHEAR (noise/reverb):** `WavJEPA-Base` (66.0 / 92.3 / 62.1), `WavJEPA-Nat` (61.2 NatHEAR).
* **X-ARES** (`2505.16369`, 22 tasks, both linear MLP & $k$-NN — catches cohesion vs separability!).
* **SUPERB & LibriSpeech WER:** Sub-90M targets: `GLaS-JEPA` (57M) **6.89% WER**, `S-JEPA` (51.8M) **64.83% ER**.
* **ESC-50** (`MJEPA` frozen 96.9%, `LeAVJEPA` 91.3%), **FSD50K**, **VGGSound** (`LeAVJEPA` FT 61.1%).

### Pillar B — Audio-Language Reasoning & Acoustic Hallucination
* **MMAU** (`2410.19168`, Sound/Music/Speech reasoning; `JELAR` 62.40% vs Audio-Reasoner 59.70% vs Qwen2-Audio 49.20%).
* **MMAR** (`2505.13032`, mixed speech+music+SFX deep reasoning; `JELAR` **52.80%** vs Audio-Reasoner 43.70%).
* **AIR-Bench** (`2402.07729`), **AudioCaps / Clotho** (CIDEr, SPIDEr, R@1/5/10).
* **Acoustic Hallucination & Safety:** **HalluAudio**, **AHA-Eval**, **RePOPE-Spk**, **PJ-Break** (prosody jailbreaks).

### Pillar C — Generative Soundwave & Speech Quality
* **Distributional:** Unbiased **`FAD∞`** via `microsoft/fadtk` (`2311.01616`) over **CLAP, EnCodec, PANNs, and VGGish** (never rely solely on 16 kHz VGGish for 44.1 kHz music!), **KL**, **IS**, **CLAP Score**.
* **Speech Fidelity:** **PESQ (WB)** (>2.6–3.8), **STOI** (>0.92–0.95), **UTMOS** (>4.0–4.3), **DNSMOS P.835**, **Speaker Sim** (WavLM-TDNN), **Synthesis ASR-WER** (Seed-TTS / LibriSpeech-PC / ZH-Hard).

### Pillar D — Music, Pitch, Rhythm & Transient Physics
* **MAESTRO / ASAP** (`Music-JEPA`): Beat/downbeat 70/100ms F1, key $wF1$, composer Top-1/3/5, polyphonic note onset/offset F1 & pedal MAE.
* **NSynth** (pitch/timbre), **GTZAN / FMA-small**, **CREPE F0 RMSE**, and **Onset Detection F1** *(directly measures JEPA slow-feature transient loss!)*.

### Pillar E — Consumer-Hardware Efficiency & Quantization
* **Sequence Rate:** Semantic frame rate (target **2.5–25 Hz** vs RVQ's 100–1,000 tok/s) & bitrate ($\le 1.5$ kbps speech, $\le 4$ kbps music).
* **Latency & Speed:** **RTF** (target **<0.05 GPU, <0.5 Apple Silicon/CPU** — cf. `Pocket TTS` <1.0 CPU, `Vocos` <0.05 GPU); first-packet causal latency (**<200ms** target for duplex speech).
* **Training Budget:** GPU-hours to HEAR/SUPERB/AudioSet parity (baseline: `WavJEPA` = **2× H100**, `GLaS-JEPA` = **57M on 960h**).
* **Quantization Curve:** $\Delta\text{WER}$, $\Delta\text{mAP}$, $\Delta\text{UTMOS}$, $\Delta\text{Onset-F1}$ across **FP16 $\to$ FP8 $\to$ INT8 $\to$ INT4**.

---

## 5. Our Concrete "Soundwave-RAE + JEPA" Efficiency Blueprint

Mirrors our Text **`HC-JEPA`** architecture almost 1-to-1:
1. **Edge Waveform Front-End (`Audio-RAE` Encoder):** Lightweight raw-waveform conv stem (`WavJEPA`-style, 100 Hz) + salience/chunk downsampler (`DAAM` / fixed 12.5 Hz) trained with **SIGReg + SADL + onset/acoustic reconstruction anchor** (no EMA VRAM, defeats slow-feature transient erasure & silence collapse, trainable on 1–2 GPUs / Mac).
2. **Core Semantic Backbone:** Block-causal JEPA + continuous predictor operating at **12.5 Hz** (8×–40× shorter sequences & KV cache than RVQ codecs!). Enables both **JELAR-style latent audio-language reasoning** and **long-horizon music/speech planning**.
3. **Edge Continuous Waveform Decoder (`Audio-RAE` Decoder):** Thin rectified-flow or consistency head (`AudioCALM` / Kyutai `CALM` / `Pocket TTS` pattern, aligned with `AG-REPA`) feeding **Vocos** (fast edge/CPU) or **BigVGAN v2** (universal polyphonic music/SFX).
