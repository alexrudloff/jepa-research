# Exhaustive Taxonomy of Issues, Failure Modes & Bottlenecks in Text-JEPA (As of Dec 2026)

> **Purpose:** Map every known theoretical, mathematical, architectural, optimization, systems, decoding, reasoning, and post-training failure mode blocking JEPA-based text models from beating autoregressive LLMs—especially under our **radical efficiency goal** (smarter models trained and run on lesser, common hardware). Each issue includes its **mechanism**, **literature evidence**, **early diagnostic signal**, and **solvability status**.

---

## Summary Severity Matrix

| Category | # | Core Issue | Severity for Efficiency Goal | Solvability |
| :--- | :---: | :--- | :---: | :--- |
| **Theory** | 1 | **Global-Optimum Information Discard ("Easy-to-Predict Trap")** (`arXiv:2612.26987`) | **Critical** | Architectural anchor required (pure decoder-free JEPA cannot rule it out) |
| **Theory** | 2 | **The JEPA Paradox in Language (Conditional Variance & Centroid Blur)** (`arXiv:2607.23531`) | **Critical** | Solvable via distributional/discrete-$z$ predictors (MoP, Flow, Energy-Score, VQ) |
| **Theory** | 3 | **Isotropy vs. Alignment Contradiction** (`arXiv:2611.31216`) & Content–Geometry Tradeoff (`2611.35007`) | **High** | Solvable via PolarReg / VISReg / SACReg / Slow-SVReg |
| **Theory** | 4 | **Failure of Smoothness & Discontinuous Symbolic Transitions** (`2605.26379`, `2611.24778`) | **Critical** | Fundamental boundary; design hybrid discrete+latent architecture |
| **Collapse** | 5 | **7-Way Collapse & "Silent Loss Lies"** (backbone collapse behind projector, dead predictor, slow-feature/template hijack) | **Critical** | Solvable via Tier-0 spectral/LiDAR/centroid diagnostics + SACReg/SALT |
| **Data/Views** | 6 | **"Good Views" vs. "Bad Views" on Unstructured Web Text** (`2610.39302`, `2509.14252`) | **High** | Solvable via multi-scale/synthetic/AST/chunk views + local STP |
| **Decoding** | 7 | **Continuous-to-Discrete Bottleneck & Loss of Symbolic Precision** (code, negation, exact facts, JSON) | **Critical** | Solvable via dual-timescale residual/KV-bypass decoders or lossless chunk AE |
| **Reasoning** | 8 | **Latent Rollout Drift, Depth Inversion & Numerical Register Decay** (`2611.40377`, `2612.22331`, `LR-JEPA`) | **Critical** | Partially solvable via Drift-JEPA, discrete anchoring, H-JEPA, Fast-LeWM |
| **Context** | 9 | **Fixed-Latent Associative Bandwidth & Long-Context Verbatim Recall** (MQAR, RULER, NIAH) | **High** | Fundamental memory bound; requires chunk-level KV memory, not single-vector bottlenecks |
| **Optimization** | 10 | **NTP vs. JEPA Gradient Conflict, Final-Layer Friction & Hyperparameter Fragility** | **High** | Solvable via middle-layer/split-head JEPA + single-hyperparam regularizers |
| **Systems** | 11 | **~3× Training FLOPs, Small-Batch Starvation, EMA VRAM & Kernel Breakage** | **Critical** | Solvable via single-pass packed masking / SALT frozen teachers / VISReg |
| **Systems** | 12 | **KV-Cache Incompatibility, Jagged Chunking & Quantization Fragility (INT4/FP8)** | **Critical** | High engineering leverage; **quantization of continuous latents is under-studied!** |
| **Post-Training** | 13 | **RLVR / GRPO Credit-Assignment Collapse & Loss of Auditable CoT** | **High** | Solvable in hybrids (RL on decoded outputs + latent $z$/critic); open in pure latents |
| **Scaling** | 14 | **Unproven Frontier Text Scaling Laws (>10B params, >1T tokens)** | **High** | Empirical compute question; must validate IsoFLOP curves at 100M $\to$ 3B first |

---

## Detailed Issue Breakdown

### 1. Global-Optimum Information Discard ("The Easy-to-Predict Trap")
* **Evidence:** **Tianhao Chen (Dec 2026, `arXiv:2612.26987`, Lean 4 verified)** proves mathematically that on stationary stochastic processes where raw inputs permit **99% downstream accuracy**, *every globally optimal representation* of whitened self-prediction and two-view LeJEPA (with exact $\mathcal{N}(0, I)$ SIGReg!) permits only **1% accuracy**.
* **Mechanism:** Anti-collapse regularizers stop *constant* or *low-rank* collapse, **not semantic discard**. Because the encoder chooses its own prediction target, it can earn near-zero prediction loss *and* perfect Gaussian isotropy by encoding smooth, easy-to-predict background/stylistic statistics (e.g., prompt template, domain tone, topic gist) while throwing away unstable, high-entropy, task-critical bits (negation, numbers, rare entity IDs, exact logical constraints).
* **Practitioner manifestation:** **Agentic-JEPA** (2026) achieved high in-distribution accuracy yet collapsed OOD because the text encoder clustered trajectories by *superficial prompt template / environment ID* rather than functional state transitions.
* **Diagnostic:** High `RankMe`, low `SIGReg`, low prediction MSE, yet low **LiDAR**, low **Contrast Sets / CONDAQA**, and low **Entity Tracking** probe accuracy.
* **Implication for our architecture:** Pure, decoder-free, ungrounded text-JEPA is mathematically vulnerable at its global optimum. Text-JEPA **must** pair latent prediction with an information-preserving anchor (lossless chunk reconstruction, auxiliary NTP/MTP, inverse-dynamics/action prediction, or contrastive cross-view binding).

### 2. The JEPA Paradox in Language: Conditional Variance & Centroid Blur
* **Evidence:** **Dinh & Vo (Jul 2026, `arXiv:2607.23531`)**, *The JEPA Paradox in Language: The Geometry of Linguistic Alternatives*.
* **Mechanism:** Vision/video patches satisfy **conditional concentration** (spatial continuity constrains a masked patch to a tight unimodal latent neighborhood). In text, given prefix $c$, valid continuations $\{y_1,\dots,y_K\}$ span distinct, distant directions in representation space (high conditional variance $\rho_{\text{cond}} = V_{\text{cond}}/V_{\text{tot}}$). A deterministic MSE/cosine predictor minimizes $\mathbb{E}[\|\hat{z} - z\|_2^2]$ by outputting the **conditional centroid** $\mathbb{E}[z \mid c]$:
  * **Pathology cascade:** elevated target variance $\to$ mutual information saturation $\to$ train-val instability $\to$ norm shrinkage / centroid blur $\to$ effective-rank degeneration & cosine collapse $\to$ catastrophic downstream transfer failure.
  * Even worse: because the encoder is trainable, it can "cheat" to lower MSE by shrinking `AltSpread`—pulling distinct valid completions together!
* **Diagnostic:** `centroid_blur_diagnostics` in [evals/diagnostics.py](../evals/diagnostics.py) (`rho_cond`, `norm_shrink < 0.7`, `centroid_bias < 0.5`, dropping `alt_spread`).
* **Paths forward:** Replace deterministic MSE with **distributional or branching predictors**:
  * **CALM Energy Score** (`arXiv:2510.27688` — strictly proper likelihood-free scoring rule over continuous samples).
  * **MoP-JEPA / Winner-Take-All** (`arXiv:2607.05238` — $K$ predictor heads with min-loss + load balance).
  * **Flow-JEPA / JEDI / JPEG-DLM** (`2608.29029`, `2605.13013`, `2609.33698` — flow matching / denoising in latent space).
  * **Discrete VQ/FSQ latent variable $z$** (`2506.14373`) or **Bidirectional InfoNCE** (`VL-JEPA`).

### 3. Isotropy vs. Multi-View Alignment Contradiction & Content–Geometry Tradeoff
* **Evidence:**
  * **Das & Chaudhari (Nov 2026, `arXiv:2611.31216`)**, *LeJEPA Features Are Not Isotropic, and Should Not Be*: Proves multi-view alignment mathematically couples embedding norms with directions, directly contradicting $\mathcal{N}(0, I_d)$'s requirement of norm-direction independence. Empirically, LeJEPA features are never isotropic; forcing strict isotropy fights real semantic cluster geometry (motivating **PolarReg**).
  * **Wu, Balestriero & Levine (Jun 2026, `arXiv:2606.02572`, VISReg):** SIGReg's Epps–Pulley characteristic-function gradients can vanish under severe collapse; decoupling scale (variance floor) and shape (Sliced Wasserstein Distance) fixes this.
  * **Ren, LeCun et al. (Nov 2026, `arXiv:2611.35007`, Slow SVReg):** Identifies the **Content–Geometry Tradeoff**: pure geometric isotropy/variance regularizers create smooth metric maps while erasing subtle slowly-varying object/entity state, whereas stop-gradient EMA preserves content at the cost of jagged, unplannable geometry.
* **Diagnostic:** Track `SIGReg`, `IsoScore`, norm-vs-direction correlation, and compare geometric retrieval (STS/mKNN) against fine-grained content probes (Entity Tracking / SentEval).

### 4. Failure of Smoothness (*Natura Non Facit Saltus* Breaks on Symbols)
* **Evidence:** **Klindt, LeCun & Balestriero (`arXiv:2605.26379`)** prove linear orthogonal identifiability requires stationary additive-noise Gaussian transitions; **Balestriero, LeCun & Varaku (`arXiv:2611.24778`)** prove counterfactual residual reuse requires smooth Lipschitz dynamics; **RiJEPA (`arXiv:2603.13265`)** documents the *logic-accuracy tradeoff*.
* **Mechanism:** Physical video obeys local continuity. Language, code, arithmetic, and formal logic are **maximally compressed discrete jump processes**:
  * Flipping one token (`not`, `!=`, `-`, `0→1`, one bracket, one variable name) causes a discontinuous semantic flip.
  * Euclidean proximity in continuous space $\neq$ logical/edit proximity; interpolating between two valid symbolic states produces logically invalid "chimeras."
  * In **Semantic Tube Prediction (`arXiv:2602.22617`)**, forcing linear "semantic tubes" across sampled token triplets $(s < r < t)$ breaks down across abrupt rhetorical pivots, topic switches, code branches, and unrelated concatenated clauses.
* **Diagnostic:** **CONDAQA**, **NaN-NLI**, **NevIR**, **Contrast Sets**, **BLiMP**, **GSM-Symbolic**, and **EvalPlus** edge-case failures despite high STS/perplexity.

### 5. Seven-Way Collapse & "Silent Loss Lies"
Training loss in JEPA is **non-diagnostic**—near-zero MSE hides seven distinct collapse modes:
1. **Complete (point) collapse** ($\text{RankMe} \to 1$).
2. **Dimensional (subspace) collapse** ($\alpha\text{-ReQ} \gg 1$, $\text{RankMe} \ll d$).
3. **Backbone-only collapse masked by projector** (`arXiv:2609.35288`, $\lambda$-JEPA): SIGReg/VICReg applied post-projector leaves the pre-projector backbone collapsed!
4. **High-rank noise inflation**: Random uninformative dimensions inflate `RankMe` while **LiDAR** stays flat.
5. **Narrow-cone anisotropy**: High mean random cosine ($\bar{c} > 0.5\text{–}0.9$) and rogue outlier channels (also fatal to INT4 quantization).
6. **Dead predictor / identity shortcut** (`LR-JEPA`, `IWM`): Predictor zeroes out or degenerates to $P(h_c) \approx h_c$ ($G_{\text{pred}} \le 0$).
7. **Slow-feature / static-distractor hijack** (`arXiv:2211.10831`, `Agentic-JEPA`): Encoder locks onto constant document headers, prompt templates, or boilerplate because they are the easiest-to-predict "slowest" features!
* **Diagnostic:** Always run **Tier-0** ([evals/diagnostics.py](../evals/diagnostics.py)) across **multiple backbone layers AND predictor output** every 500–1K steps.

### 6. The "Good Views" vs. "Bad Views" Data Problem on Unstructured Text
* **Evidence:** **Balestriero & LeCun (Oct 2026, `arXiv:2610.39302`)** prove JEPAs achieve massive sample efficiency ($42\times$) and Platonic convergence *only* under **"good views"** (two independent observations of the same underlying reality/concept), explicitly classifying next-token prediction over single-document fragments as a **"bad view."**
* **Practitioner bottleneck:**
  * *LLM-JEPA* (`2509.14252`) succeeds on **paired** datasets (NL↔Regex, NL↔SQL, Q↔A, Review↔Sentiment), which don't naturally exist across trillion-token raw web crawls.
  * Text lacks geometric invariances (random crops/color jitter); naive random token deletion destroys meaning.
  * *VL-JEPA* (`2512.10942`) has naturally paired `(video, caption)` views, sidestepping pure-text view design.
* **Open need:** Automated, cheap, domain-general **good-view constructors** for raw web text and code (e.g., cross-document clustering/entailment pairs, forward-summary/chunk-hierarchy views, code↔AST/bytecode/test-trace views, local window STP, multi-granularity masking).

### 7. Continuous-to-Discrete Decoding Bottleneck & Symbolic Precision Loss
* **Evidence:** **LCM (`2412.08821`)**, **VL-JEPA (`2512.10942`)**, **JEPA-Reasoner (`2512.19171`)**, **CALM (`2510.27688`)**.
* **Failure modes:**
  * **Sentence/Concept bottleneck (LCM / SONAR):** Fixed-width sentence embeddings smear dates, proper nouns, numbers, nested code syntax, and rare long-tail entities; frozen encoders create an unrecoverable error ceiling.
  * **Decoupled "Talker" gap (VL-JEPA / JEPA-Reasoner):** If the core latent drops a fine-grained constraint, the lightweight decoder hallucinates plausible-sounding but factually/syntactically wrong surface text.
  * **CALM replication cliff:** Compressing $K$ tokens into 1 vector hits a narrow sweet spot—$K=1$ underperforms standard tokens, $K \ge 8$ breaks autoencoder reconstruction (<99.9%), community replications often collapse into "word salad," and exact low-temperature sampling ($T \to 0$) suffers high rejection rates.
  * **Zero inference benefit if discarded:** *LLM-JEPA* and *STP* throw away the JEPA head at inference—giving zero decoding speedup or KV-cache reduction!

### 8. Latent Rollout Drift, Depth Inversion & Numerical Register Decay
* **Evidence:** **StepJEPA (`2611.40377`)**, **LR-JEPA (2026)**, **Drift-JEPA (`2612.22331`)**, **EB-JEPA issue `#10`**, **Coconut (`2412.06769`)**, **Huginn (2025–2026)**.
* **Mechanisms:**
  * **Exposure bias / off-manifold compounding:** Teacher-forced 1-step predictors ingest clean encoder states $s_t$, but multi-step open-loop rollouts feed predicted $\hat{s}_t$ back in. Small continuous errors compound exponentially—after ~8–10 hops in *StepJEPA*, accuracy falls back toward chance.
  * **Latent numerical register decay:** Hop-by-hop linear probing in *StepJEPA* reveals continuous latents struggle to maintain exact arithmetic registers across long chains (mirroring *Coconut*'s failure on strict GSM8K arithmetic despite beating CoT on DAG branching in ProsQA).
  * **Depth inversion (`LR-JEPA` on iGSM) & overthinking (`Huginn`):** Adding more latent search/loop steps past the training horizon actively *degrades* accuracy. In *LR-JEPA*, hindsight ranking penalizes alternative valid topological orderings of a DAG as "negative actions," poisoning search on branching reasoning graphs.
  * **Model exploitation (`CriticJEPA`, `2611.32357`):** Gradient-based latent planning exploits holes in the predictor manifold, finding adversarial trajectories with artificially low predicted energy.
* **Diagnostic:** Open-loop error $E(H)$, horizon half-life $H_{1/2}$, semigroup defect $\mathcal{D}_{\text{semi}}$ (`SG-JEPA`), off-manifold SIGReg/Mahalanobis drift, and Vafa's Myhill-Nerode consistency test.

### 9. Fixed-Latent Associative Memory & Long-Context Verbatim Bottleneck
* **Evidence:** **Repeat After Me (`2402.01032`)**, **MQAR (`2312.04927`)**, **RULER (`2404.06654`)**, **LCM (`2412.08821`)**.
* **Mechanism:** Any architecture that compresses context into a fixed-size latent state hits an information-theoretic ceiling on **arbitrary key-value lookup** (UUIDs, variable tracking, exact copying, long-tail citations). While chunk-level latents shrink sequence length by $K\times$ (a massive efficiency win!), they must still retain addressable chunk/token memory (or hybrid local-KV + global-chunk attention) to avoid collapsing on RULER/MQAR.

### 10. NTP vs. JEPA Gradient Conflict, Final-Layer Friction & Hyperparameter Fragility
* **Evidence:** **LLM-JEPA (`2509.14252`)** & **STP (`2602.22617`)** OpenReview/community audits.
* **Mechanisms:**
  * Minimizing $\mathcal{L}_{\text{NTP}}$ does *not* minimize $\mathcal{L}_{\text{JEPA}}$.
  * **Final-layer tug-of-war:** The final hidden layer must linearly separate 100k+ discrete vocabulary logits via `lm_head` (requiring sharp, high-rank, task-specific geometry), while JEPA/STP/SIGReg pulls that same layer toward smooth low-curvature trajectories or isotropic Gaussians.
  * **No hyperparameter transfer law:** Optimal $(\lambda, k)$ in *LLM-JEPA* swing unpredictably across Llama-3, Gemma-2, OpenELM, and OLMo; retrofitting pretrained backbones causes catastrophic forgetting unless encoder LR is heavily dampened (e.g., 10× split LR).

### 11. Training Systems Overhead: 3× FLOPs, Small-Batch Starvation & Kernel Breakage
Directly threatens our **lesser-hardware training goal**:
* **3× FLOPs penalty (`LLM-JEPA`):** Separately encoding View 1, View 2, and concatenated NTP triples compute; the repo uses a hacky `--jepa_ratio` stochastic dropout just to stay budget-competitive.
* **4D additive mask kills FlashAttention (`galilai-group/llm-jepa`):** Packing views via `[2B, 1, L, L]` float `-inf` masks breaks left-padding and forces fallback out of fast causal FlashAttention kernels.
* **Small-batch starvation (FATAL on consumer/single-GPU & long-context setups):** SIGReg (Epps–Pulley) and Bidirectional InfoNCE (`VL-JEPA`) lose statistical power at small micro-batches ($B \in \{1..16\}$ typical on a single GPU or 128 GB Mac), forcing either large global batches / cross-rank all-gather or variance-floor alternatives (**VISReg** / **SALT frozen teachers**).
* **EMA dual-stream VRAM blowup:** Maintaining student + EMA teacher + predictor doubles weight/activation memory on consumer hardware—eliminable via **SALT** (`arXiv:2509.24317`, small frozen Stage-1 teacher) or **SIGReg/VISReg** single-stream setups.
* **EBT second-order wall:** Energy-Based Transformers require Hessian-Vector Products through inner optimization steps, breaking FSDP/ZeRO/Megatron and suffering gradient sign-flips under truncated BPTT.
* **Silent implementation bugs:** Even official `galilai-group/lejepa` had silent numerical bugs (`#51`, `#53`) in Epps–Pulley integration arguments.

### 12. Inference Efficiency Traps: KV-Cache Breakage, Jagged Chunks & Quantization Fragility
Directly threatens our **lesser-hardware inference goal**:
* **KV-cache incompatibility:** Bidirectional predictors (`VL-JEPA`, Diffusion LMs) and iterative latent-mutation models (`EBT`) break standard causal KV caching.
* **Jagged dynamic chunking (`BLT`, `H-Net`):** Variable per-sample patch/chunk boundaries break paged KV-cache batching (vLLM / MLX serving) and degrade MFU without custom Triton/Metal kernels; BLT's auxiliary 14M entropy router even collapsed patches to ~1.2 bytes when a 512-token window bug hit (`HF #49185`).
* **Quantization of Continuous Latent Spaces (CRITICAL UNDER-STUDIED RISK):**
  * Consumer hardware runs models in **INT4 / Q4_K_M / FP8 / MXFP4**.
  * Standard LLMs survive INT4 well because softmax argmax over discrete tokens is forgiving of small logit jitter.
  * **Open question & risk for JEPA:** How sensitive are continuous latent predictors, flow-matching/energy heads, and multi-step open-loop rollouts to 4-bit weight & KV quantization?
  * **Flip-side hypothesis (huge opportunity!):** Standard Transformers suffer catastrophic INT4 degradation mainly because of **outlier activation channels** (massive activation spikes). Because SIGReg/VISReg explicitly penalize heavy tails and enforce near-Gaussian isotropy, **a properly regularized JEPA latent space may actually quantize *better* to INT4/INT2 than standard Transformers**—if rollout drift is bounded! This MUST be tested directly via `quantization_representation_drift` and $H_{1/2}^{\text{INT4}}$ in our eval suite.

### 13. Post-Training, RLVR & Alignment Fragility
* **Missing token probabilities (`CALM`, `LCM`):** No explicit softmax logits over vocabulary breaks perplexity (forcing BrierLM), grammar/JSON constrained decoding, logit biasing, and standard KL-regularized PPO/DPO/GRPO.
* **Continuous-thought RL collapse (`Coconut`, `Latent-GRPO`):** Applying GRPO/RLVR to continuous latent trajectories consistently underperforms discrete text CoT because sparse terminal rewards give noisy credit assignment over unanchored continuous paths, triggering entropy collapse unless propped up by brittle multi-stage text-to-latent curricula.
* **Auditability & safety debugging:** When a continuous latent trajectory hallucinates or fails a proof, there is no human-readable intermediate trace to inspect, verify with a compiler/linter, or audit unless on-demand step decoding (`StepJEPA`) or discrete checkpoints are built in.

### 14. Unproven Frontier Scaling Laws for Text-JEPA
* **What IS proven (as of Dec 2026):**
  * Video JEPA scaling laws (**LeVJEPA**, `2612.06223`, 5.5M–1.01B params): astonishing sublinear data scaling $T^\star \propto N^{\star\,0.489}$ (inverse of Chinchilla!).
  * Robotic latent world-model scaling (**RoboJEPA**, `2610.10515`, 22M–8B params).
  * Cross-modal Platonic alignment (**Balestriero & LeCun**, `2610.39302`, 109M text JEPA outperforming 72B LLMs on vision-text alignment with $42\times$ fewer samples).
  * Synthetic data efficiency (**STP**, `2602.22617`, $16\times$ on `NL-RX-SYNTH`) and small-scale reasoning (**StepJEPA**, `2611.40377`, 19M–1B).
* **What is NOT proven:** Any standalone or hybrid text-JEPA beating Chinchilla-optimal autoregressive LLMs on **strictly IsoFLOP-matched** general pretraining, coding, long-context, and post-trained reasoning across 1B $\to$ 70B+ scales. Proving clean IsoFLOP dominance from **50M $\to$ 150M $\to$ 500M $\to$ 1.5B** on common hardware is our concrete experimental proving ground.
