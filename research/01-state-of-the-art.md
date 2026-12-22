# State of the Art: JEPA, Text-JEPA, Theory, Scaling & Adjacent Latent LMs (2022–Dec 2026)

> **Scope:** Deep technical synthesis of Joint-Embedding Predictive Architectures (JEPAs) from LeCun's 2022 position paper through December 2026, specifically examining what works, what breaks, and what unlocks **radical training and inference efficiency** for text models on common hardware.

---

## 1. Chronological Arc of Modern JEPA Research

JEPA research moved through three distinct eras:

1. **Heuristic Non-Contrastive Foundations (2022–2024):**
   * LeCun (*A Path Towards Autonomous Machine Intelligence*, 2022) $\to$ **I-JEPA** (`2301.08243`), **MC-JEPA** (`2307.12698`), **IWM** (`2403.00504`), **V-JEPA** (`2404.08471`), **C-JEPA** (`2410.19560`), **DINO-WM** (`2411.04983`).
   * Established latent-space prediction as a compute-efficient alternative to pixel reconstruction (MAE/diffusion), but relied on fragile heuristics (EMA target encoders, stop-gradients, momentum schedules, multi-term VICReg loss tuning).
2. **Action-Conditioned Scale, First Text Bridges & Post-Heuristic Theory (2025):**
   * **V-JEPA 2 / V-JEPA 2-AC** (`2506.09985`, >1M hours video + <62h DROID robotics), **Discrete-JEPA** (`2506.14373`), **LLM-JEPA** (`2509.14252`), **SALT** (`2509.24317`, frozen teachers beating EMA), **TD-JEPA** (`2510.00739`), **VL-JEPA** (`2512.10942`), **JEPA-Reasoner** (`2512.19171`).
   * **Breakthrough:** **LeJEPA** (`2511.08544`, Nov 2025) proved isotropic Gaussian regularization (**SIGReg**) eliminates EMA/stop-gradients with a single hyperparameter $\lambda$.
3. **AMI Labs Era: Scaling Laws, Text Paradoxes, Probabilistic $z$, & Lean-Verified Limits (2026):**
   * Following Yann LeCun's launch of **AMI Labs** ($1.03B seed) around non-LLM world models, 2026 delivered:
     * **Formal theorems (Lean 4 verified):** Linear identifiability (**Klindt et al.**, `2605.26379`), Platonic convergence (**Balestriero & LeCun**, `2610.39302`, `2611.41696`), **and** global-optimum impossibility (**Chen**, `2612.26987`) + isotropy contradiction (**Das & Chaudhari**, `2611.31216`).
     * **Text-specific theory & systems:** **Semantic Tube Prediction / STP** (`2602.22617`), **DLLM-JEPA** (`2606.00091`), **The JEPA Paradox in Language** (`2607.23531`), **StepJEPA** (`2611.40377`), **LR-JEPA**, **V-JEPA-LM** (`2611.17831`), **JPEG-DLM** (`2609.33698`).
     * **Scaling laws:** **LeVJEPA** (`2608.27395`, `2612.06223`) proving sublinear data scaling ($T^\star \propto N^{\star\,0.489}$, inverse of Chinchilla!) and **RoboJEPA** (`2610.10515`, 22M–8B predictors).
     * **Post-SIGReg anti-collapse & probabilistic dynamics:** **VISReg** (`2606.02572`), **$\lambda$-JEPA / SACReg** (`2609.35288`), **Slow SVReg** (`2611.35007`), **MoP-JEPA** (`2607.05238`), **Flow-JEPA** (`2608.29029`), **JEDI** (`2605.13013`), **S-JEPA** (`2611.09302`), **UWM-JEPA** (`2605.25313`), **Drift-JEPA** (`2612.22331`), **H-JEPA** (`2610.06805`), **LeWorldModel / Fast-LeWM** (`2603.19312`, `2606.26217`), **AdaJEPA / JEPA-TTT** (`2606.32026`, `2610.00722`).

---

## 2. Core JEPA Theory & Anti-Collapse Breakthroughs

### 2.1 LeJEPA & SIGReg (`arXiv:2511.08544`)
Balestriero & LeCun eliminate EMA, stop-gradients, asymmetric predictors, and whitening via a 1-hyperparameter objective:
$$\mathcal{L}_{\text{LeJEPA}} = (1 - \lambda)\mathcal{L}_{\text{pred/inv}} + \lambda \mathcal{L}_{\text{SIGReg}}$$
* **Theorems 1 & 2:** Among bounded-second-moment embeddings, an **isotropic Gaussian** $\mathcal{N}(0, I_D)$ uniquely minimizes worst-case downstream linear, ridge, kernel, and $k$-NN probing risk.
* **SIGReg Mechanics ($\mathcal{O}(ND)$):** Exploits the Cramér–Wold theorem by projecting batch embeddings onto $M$ random unit vectors $a_m \sim \mathrm{Unif}(\mathbb{S}^{D-1})$ ($M \approx 1024$) and running a 1D **Epps–Pulley** characteristic-function test discretized over $K \approx 17$ trapezoidal quadrature knots on $[-3, 3]$:
  $$\mathcal{L}_{\text{SIGReg}} = \frac{1}{M}\sum_{m=1}^{M}\sum_{k=1}^{K}\omega_k \left|\frac{1}{N}\sum_{n=1}^{N} e^{i t_k a_m^\top f_\theta(x_n)} - e^{-t_k^2/2}\right|^2$$
* **Three Critical 2026 Refinements to LeJEPA:**
  1. **VISReg** (`arXiv:2606.02572`, Wu, Balestriero & Levine): Fixes SIGReg's vanishing ECF gradients near severe collapse by combining a variance floor with **Sliced Wasserstein Distance (SWD)** at $\mathcal{O}(ND)$ cost.
  2. **$\lambda$-JEPA / SACReg** (`arXiv:2609.35288`, Demirel et al.): Shows applying SIGReg post-projector leaves severe dimensional collapse *inside the backbone*; enforcing layerwise spectral **$\lambda$-balance** directly on the backbone beats LeJEPA, VISReg, and V-JEPA 2 on ImageNet-1K and SSv2.
  3. **Das & Chaudhari (`arXiv:2611.31216`, PolarReg):** Proves multi-view alignment couples feature norms with directions, contradicting strict isotropic Gaussian independence; decoupling radial and angular structure fixes geometric distortion.

### 2.2 SALT — Frozen Teachers Beat EMA (`arXiv:2509.24317`)
* **Static-teacher Asymmetric Latent Training (SALT)** replaces fragile EMA loops with a decoupled 2-stage pipeline: (1) train a small teacher via simple reconstruction; (2) **freeze** it completely and train the student encoder + predictor to predict frozen teacher latents.
* **Huge efficiency takeaways for lesser hardware:**
  * Dominates V-JEPA 2 on the accuracy-FLOPs Pareto frontier.
  * **Small/weak teachers train stronger, larger students** (e.g., ViT-L teacher $\to$ ViT-G student)—no need for a giant teacher in VRAM.
  * **Loss correlates cleanly with downstream quality** (unlike EMA JEPA loss, which is notoriously uninformative).

### 2.3 Linear Identifiability (`2605.26379`) vs. Global-Optimum Impossibility (`2612.26987`)
Two Lean 4–verified 2026 theorems define the exact theoretical boundaries of JEPA:
* **Positive Boundary — Klindt, LeCun & Balestriero (`arXiv:2605.26379`):** Under stationary additive-noise transitions $z' = m(z) + \eta$ and Gaussian factors, isotropic Gaussianity is the *unique* prior yielding **linear orthogonal identifiability** $h(z) = Qz$ (via Hermite polynomial diagonalization suppressing degree $d \ge 2$ distortions by $\rho^d$). Breaks outside smooth additive-noise Gaussian worlds.
* **Negative Boundary — Tianhao Chen (`arXiv:2612.26987`):** Constructs stationary processes where raw data supports **99% accuracy**, yet **every global optimum** of whitened self-prediction and two-view LeJEPA (even with exact $\mathcal{N}(0, I)$ SIGReg!) achieves only **1% accuracy**. Because the target is learned, the encoder can satisfy both zero prediction loss and exact Gaussianity by retaining easy-to-predict smooth subspaces while discarding unstable, task-essential variables (*the Easy-to-Predict Trap*).
* **Design law for text-JEPA:** Never rely on a pure decoder-free JEPA objective alone when exact symbolic/rare-bit preservation matters—always anchor it with an information-preserving objective (reconstruction/NTP/inverse dynamics/discrete bottleneck).

### 2.4 Scaling Laws: LeVJEPA (`2612.06223`) & RoboJEPA (`2610.10515`)
* **LeVJEPA Scaling Laws (Dec 2026, 5.5M–1.01B params, 170k hrs video, Muon-AdamW):**
  * Compute-optimal fresh data scales **sublinearly** with parameters:
    $$T^\star \propto N^{\star\,0.489} \qquad (\text{vs. Chinchilla LLMs: } D^\star \propto N^{\star\,\sim 1.19})$$
  * Reducible loss scales as $C^{-\gamma}$ ($\gamma \simeq 0.176 \pm 0.011$), and pretraining test loss cleanly predicts downstream ImageNet, SSv2, and LIBERO accuracy.
  * Multi-epoch repetition obeys saturating effective data $D_{\text{eff}} = D[\min(s,1) + \tau_D(1 - e^{-rs/\tau_D})]$.
  * Coupled with **LeVJEPA's 95% token dropping** (`2608.27395`, cutting step compute by up to $20\times$) and native block-causal attention, JEPA achieves up to $5.6\times\text{–}20.8\times$ less pretraining compute than V-JEPA 2.
* **RoboJEPA (`2610.10515`, 22M–8B predictors):** Multi-step latent imagination error follows a broken power law in compute $\mathcal{E}(C) \approx E_\infty + (C_0/C)^\alpha$, translating monotonically into zero-shot planning gains.

---

## 3. State of JEPA for Text, Language Reasoning & Multimodal Language

### 3.1 The JEPA Paradox in Language (`arXiv:2607.23531`, Dinh & Vo, Jul 2026)
Explains why naive masked-span text JEPA (**T-JEPA**) fails where I-JEPA succeeds:
* Non-degenerate deterministic MSE latent prediction requires three conditions simultaneously: **(1) Predictability**, **(2) Non-collapse**, and **(3) Low Conditional Variance (Conditional Concentration)** ($\text{Var}(Z_Y \mid X)$ small).
* Images satisfy conditional concentration via spatial continuity. Masked text admits **multiple discrete, semantically distant valid continuations**.
* Minimizing MSE outputs the off-manifold centroid $\mathbb{E}[Z_Y \mid X]$ and pressures the encoder to collapse distinct linguistic alternatives together—triggering a 4-stage cascade: **MI saturation $\to$ train-val instability $\to$ effective-rank & cosine collapse $\to$ downstream failure**.
* **Crucial insight:** Marginal regularizers (VICReg, SIGReg) constrain $p(Z)$, *not* conditional multimodality $p(Z_Y \mid X)$—so they cannot fix deterministic text MSE alone.

### 3.2 Major Text & Language-Reasoning JEPA Systems (2025–2026)

| System | arXiv ID / Date | Core Mechanism | Headline Numbers | Why It Still Doesn't Fully Solve Efficiency |
| :--- | :--- | :--- | :--- | :--- |
| **LLM-JEPA** (Huang, LeCun, Balestriero) | `2509.14252` (Sep 2025, ICLR 2026) | Weight-shared causal LLM + $k$ `[PRED]` tokens; $\gamma\mathcal{L}_{\text{NTP}} + \lambda(1-\cos)$ over paired views (NL↔Code/SQL/QA). Cosine >> L2; $\gamma=0$ collapses. | Llama-3: GSM8K **70.4%** vs 56.0%; Spider **31.6%** vs 22.5%; NL-RX-SYNTH **66.6%** vs 51.3%; strong anti-overfitting. | Needs explicit paired views; **~2–3× training FLOPs** (`--additive_mask` breaks left-padding & FlashAttention); **JEPA dropped at inference (0× speedup)**. |
| **Semantic Tube Prediction (STP)** | `2602.22617` (Feb 2026) | Single-stream geometric regularizer: samples triplets $s<r<t$ and constrains $h_r$ to an $\varepsilon$-tube around geodesic $\overline{h_s h_t}$ alongside NTP. No paired views or separate predictor. | Matches NTP baseline with **16× less training data** on `NL-RX-SYNTH`. | Mostly synthetic validation; sampling wide $(s,t)$ forces global linearity across topic jumps; last-layer conflict with `lm_head`; **0× inference speedup**. |
| **DLLM-JEPA** (Nam) | `2606.00091` (Jun 2026) | Pairs JEPA with Masked Diffusion LMs (LLaDA-8B, Dream-7B); diffusion masking creates single-pass context/target views (**33% fewer FLOPs** than LLM-JEPA). | **+1.8 to +18.7 pp** over diffusion SFT on GSM8K, Spider, NL-RX, Django; preserves WikiText/MMLU. | Bound to bidirectional dLLMs (no lossless KV cache; linear denoising steps needed for exact code/math). |
| **VL-JEPA** (Meta FAIR) | `2512.10942` (Dec 2025) | Frozen V-JEPA 2 ViT-L + 8-layer bidirectional Llama-3.2-1B predictor + `EmbeddingGemma-300M` $Y$-encoder trained with **Bidirectional InfoNCE** + selective lightweight $Y$-decoder. | **1.6B total / 50% fewer trainable params**; beats CLIP/SigLIP2/PE-Core-G (86B pairs) on 8 video cls/ret tasks; **2.85× selective decode** savings; GQA 61.5, TallyQA 69.9, POPE 86.3. | Actually uses **contrastive InfoNCE** (+9.8% over L2); loses verbatim/OCR/code precision; not designed for multi-step reasoning or dialogue. |
| **StepJEPA** (Elshabrawy et al.) | `2611.40377` (Nov 2026) | Adds <1% params to causal LM; compresses each **logical reasoning step** into $K$ latent slots; stop-grad JEPA step-transition loss + SIGReg + **adaptive halting** + on-demand clickable step decoder. | 19M ProntoQA **99.25%** vs ~50% CoT/CODI; 124M GPT-2 GSM8K **44.96%** vs 43.06% CoT; **3.2× fewer forward passes**; OOD +25 pts at 1B / 1.67× deeper graphs. | **Latent numerical register decay** & rollout drift past ~9–10 hops; untested at multi-task >1B frontier scale; working-memory limits on long prose. |
| **JEPA-Reasoner** (Liu, Chen, Woodruff) | `2512.19171` (Dec 2025) | Decouples continuous EMA JEPA latent reasoning core (mixed multi-thread vectors) from separate linguistic "Talker" decoder. | 0.9B model achieves **+149.5% relative gain** on 8-shot GSM8K vs data-matched coupled baseline; strong corrupted-CFG robustness. | Mandatory 2-stage rollout $\to$ Talker bottleneck; training balance complexity; loss of exact surface control. |
| **LR-JEPA** | OpenReview (2026) | Treats derivation intents as discrete actions; LeJEPA + SIGReg world model + receding-horizon beam search + TD/value head. | Beats likelihood LM selection on FSA OOD deduction lengths. | **Depth inversion on iGSM** (deeper search degrades accuracy because hindsight ranking penalizes valid alternative DAG orderings); predictor death. |
| **Platonic JEPA / Platonic Reasoning** (Balestriero & LeCun) | `2610.39302` (Oct 2026), `2611.41696` (Nov 2026) | Proves independent JEPAs converge up to orthogonal rotation under **"good views"** (distinct observations of same world state); NTP = "bad views". Uses Wikipedia PVS + 10-pair ridge maps to bridge scientific modalities to LLMs. | **109M text JEPA** out-aligns **72B–284B LLMs** with DINOv2 using **42× fewer samples**; **0.838 COCO CIDEr** via single orthogonal rotation; beats Qwen3.8/Gemma 4 on 10-pair scientific QA. | Alignment $\neq$ general language/coding/reasoning capability; Recap-DataComp views relied on LLaVA teacher captions; still delegates actual reasoning to an external generalist LLM. |
| **V-JEPA-LM** | `2611.17831` (Nov 2026) | Counterfactual pixel supervision forcing video-LLMs to read V-JEPA temporal dynamics instead of static text priors. | **4B model scores 72.1** across 11 video benchmarks vs 64.8 for best open 8B. | Vision-language dynamics focus rather than pure text pretraining. |
| **JPEG-DLM** | `2609.33698` (Sep 2026) | Jointly trains compressor + latent flow-matching diffusion LM + decoder via joint-embedding prediction (*One Latent, Many Tokens*). | Drastically raises continuous diffusion LM throughput by compressing multi-token spans into structured latents. | Still inherits continuous diffusion/decoding complexity; early-stage scaling. |
| **Discrete-JEPA** | `2506.14373` (Jun 2025) | Vector-quantizes high-level semantic tokens while retaining continuous local features; reconstruction-free cross-granularity prediction. | Strong symbolic rollout stability & emergent systematic token geometry. | Primarily validated in visual symbolic domains; VQ commitment sensitivity. |

---

## 4. Probabilistic & Latent-Variable ($z$) Predictors (Solving Multimodal Branching)

Six concrete 2025–2026 predictor families replace deterministic MSE (directly attacking the JEPA Language Paradox):
1. **MoP-JEPA / Branch-JEPA (`arXiv:2607.05238`):** $K$ predictor heads with context-only router trained via winner-take-all $\min_k \|f_k(s_x) - s_y\|_2^2 + \lambda \mathcal{L}_{\text{balance}}$. Single forward pass, zero iterative sampling overhead!
2. **Flow-JEPA / F-JEPA (`arXiv:2608.29029`):** Conditional Flow Matching transporting $\mathcal{N}(0, I) \to$ future latent trajectories via velocity field $v_\theta(z_t, t, c)$. Clean multimodal density without mode averaging.
3. **JEDI (`arXiv:2605.13013`):** Online EDM-preconditioned latent diffusion world model.
4. **S-JEPA (`arXiv:2611.09302`):** Learned stochastic Gaussian posterior $q_\psi(z \mid s_x, s_y)$ during training with prior sampling at inference.
5. **Var-JEPA (`2603.20111`) & Decoder-Free VJEPA/BJEPA (`2601.14354`):** Variational ELBO in latent space; BJEPA combines dynamics and constraints via Product of Experts.
6. **UWM-JEPA (`2605.25313`) & Discrete-JEPA (`2506.14373`):** Density-matrix unitary belief evolution (preserving belief entropy over blind rollouts) or discrete VQ/FSQ semantic codes $z$.

---

## 5. Adjacent Efficiency & Latent-Space Paradigms (What to Steal vs. Avoid)

To radically cut training and inference costs on consumer hardware, text-JEPA must synthesize lessons from six converging non-vanilla-LLM lines of work:

| Paradigm | Key Paper / Code | Core Efficiency Win | Critical Failure Mode to Avoid |
| :--- | :--- | :--- | :--- |
| **CALM** (*Continuous AR LMs*) | `2510.27688` (`shaochenze/calm`) | High-fidelity VAE compresses $K=4$ tokens into 1 vector (>99.9% exact recon); **Energy Score** likelihood-free head cuts training FLOPs **44%** & inference FLOPs **34%** + $K\times$ smaller KV cache! Introduces **BrierLM** ($\rho \approx -0.966$ with PPL). | Narrow $K$ sweet spot ($K \ge 8$ strains AE); community replications hit "word salad"; high rejection at low $T$; missing token logits break RLVR/constrained JSON. |
| **H-Net** (*Dynamic Chunking*) | `2507.07955` (`goombalab/hnet`) | Differentiable cosine boundary router + lightweight byte SSM encoder/decoder shifts main Transformer to dynamic chunks; **2-stage H-Net matches 2× larger BPE Transformer** & 4× data efficiency on DNA/code. | Cross-chunk isolation (`H-Net++` adds mixers); routing collapse; jagged per-sample lengths hurt GPU batching without custom kernels. |
| **Byte Latent Transformer (BLT)** & **Fast BLT** | `2412.09871`, 2026 *Fast BLT* (`facebookresearch/blt`) | Entropy-based dynamic byte patching scaled to **8B / 4T bytes**; up to **50% inference FLOPs reduction**; Fast BLT diffusion/speculation cuts memory bandwidth >50%. | Auxiliary 14M entropy router 512-window bug (`HF #49185`) collapses patches to ~1.2 bytes; dual KV-cache breaks vLLM continuous batching. |
| **Meta LCM (SONAR)** | `2412.08821` (`facebookresearch/large_concept_model`) | Sentence-level concept prediction (1.6B–7B); huge zero-shot multilingual transfer; proved MSE fails (mean collapse) while Diffusion/Quant-LCM work. | Rigid 1-sentence unit breaks code/dense logic; frozen SONAR error ceiling; no pretrained weights released. |
| **DeepSeek MTP** | DeepSeek-V3 / R1 (2024–2025) | Lightweight sequential multi-token heads regularize trunk representations AND double as zero-extra-model speculative drafter at inference. | Noisy NLP gains outside code/math; breaks naive SFT document packing; speculative acceptance drops on high-entropy text. |
| **COCONUT / CODI / Huginn** | `2412.06769`, `2502.21074`, Huginn-3.5B | Compresses CoT ~3.1× (`CODI`), enables parallel BFS (`COCONUT`), scales test-time depth at constant params (`Huginn`). | `COCONUT` fails GSM8K arithmetic & GRPO; `CODI` has fixed budget; `Huginn` degrades ("overthinks") past optimal loop depth. |
| **Diffusion LMs** (LLaDA, Dream, MDLM) & **EBTs** | `2406.07524`, `2502.09992`, `2507.xxxxx` (`alexiglad/EBT`) | `LLaDA-8B` beats LLaMA3-8B on MMLU & solves reversal curse; `EBT` gives unsupervised System-2 inference. | dLLMs lose parallel speedup on exact code/math & lack lossless KV cache; EBTs need second-order HVPs that break FSDP/ZeRO/Megatron. |

---

## 6. Core Takeaway for Our Project

No single published paper solves both **training efficiency** and **consumer-hardware inference efficiency** simultaneously:
* **Data/Representation efficiency** lives in **Good-View JEPA + LeVJEPA scaling + STP/DLLM-JEPA + SALT/VISReg/SACReg**.
* **Inference bandwidth/KV/compute efficiency** lives in **Multi-Token Chunk Compression (`CALM` / `H-Net` / `BLT`) + Adaptive Latent Step Reasoning (`StepJEPA`) + Tiny Local Decoder + INT4-Friendly Isotropic Latents**.
* **Symbolic precision & RLVR compatibility** require keeping an **explicit, sharp token-level decoding/anchoring path** (defeating both Chen's Global-Optimum Impossibility and the Continuous-to-Discrete bottleneck).

See [02-issues-and-failure-modes.md](02-issues-and-failure-modes.md) for the full 14-point failure taxonomy and [03-solutions-and-roadmap.md](03-solutions-and-roadmap.md) for our concrete architectural blueprints and experimental roadmap.
