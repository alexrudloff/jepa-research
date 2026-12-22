# Comprehensive Evaluation & Diagnostic Architecture for Efficient Text-JEPA Models

> **North Star:** Radically reduce both **training** and **inference** resource requirements so smarter text models can be trained without hyperscaler budgets and run fast on common/consumer hardware (Apple Silicon unified memory, single consumer GPUs, low-bit quantized deployments).

Standard LLM benchmarks alone are **not enough** to build a JEPA-based text model:
1. **Training loss in JEPA is non-diagnostic.** Latent MSE can approach zero via trivial collapse, dimensional collapse, backbone-only collapse hidden by a healthy projector, or **centroid blur** across valid linguistic continuations.
2. **Pure representation metrics miss symbolic precision.** A model can ace STS/MTEB and Platonic alignment while failing on negation, exact syntax, variable names, or multi-hop state tracking.
3. **Raw accuracy hides the efficiency thesis.** If a JEPA hybrid beats a baseline by +2 points while costing 3× the training FLOPs or breaking under INT4 quantization, it fails our goal.

This document specifies a **6-layer, 4-tier evaluation architecture** designed to catch every known JEPA failure mode early, benchmark head-to-head against autoregressive LLMs, and measure **intelligence per byte, per FLOP, per watt, and per parameter** on consumer hardware.

---

## 1. Layer 0 — Representation Health, Collapse & Text-JEPA Geometry Diagnostics

Let $H \in \mathbb{R}^{N \times d}$ be a batch/probe matrix of $N$ representations ($N \gg d$, typically $N \in [2048, 25600]$), centered as $\tilde{H} = H - \mathbf{1}\bar{h}^\top$, with singular values $\sigma_1 \ge \dots \ge \sigma_r \ge 0$ ($r = \min(N, d)$) and empirical covariance $\hat{\Sigma} = \frac{1}{N}\tilde{H}^\top \tilde{H}$ with eigenvalues $\lambda_i = \sigma_i^2 / N$.

> **Critical rule:** Always compute spectral metrics on **both** the **backbone encoder** representations $h$ (multiple layers!) **and** the **projector/predictor** outputs $z$. As shown in **$\lambda$-JEPA / SACReg** (`arXiv:2609.35288`), regularizing only the final head often hides severe rank collapse inside the backbone.

### 1.1 Effective Rank, Singular Value Entropy & RankMe
* **Refs:** Roy & Vetterli (2007); Garrido et al. (2023), *RankMe* (`arXiv:2210.02885`).
* **Formula:** With $p_i = \frac{\sigma_i}{\sum_j \sigma_j} + \epsilon$:
  $$\mathcal{H}_{\text{sv}}(H) = -\sum_{i=1}^r p_i \log p_i, \qquad \text{RankMe}(H) = \exp(\mathcal{H}_{\text{sv}}(H)) \in [1, r]$$
* **Catches:** Complete collapse ($\text{RankMe} \to 1$), dimensional collapse ($\text{RankMe} \ll d$), dead dimensions, bad LR/regularization sweeps without running downstream probes.
* **Blind spot:** Can be inflated by uninformative isotropic noise. Always pair with **LiDAR**.

### 1.2 LiDAR (Linear Discriminant Analysis Rank)
* **Ref:** Thilak et al. (ICLR 2024, `arXiv:2312.04000`).
* **Idea:** Measures effective rank of *discriminative signal-to-noise* directions rather than raw variance. Treat each unlabeled text $c \in \{1,\dots,C\}$ as a surrogate class and its $q$ meaning-preserving views (span-mask variants, paraphrases, dual views like NL↔code) $\{h_{c,j}\}_{j=1}^q$ as within-class samples.
* **Formula:**
  $$\Sigma_b = \frac{1}{C}\sum_{c=1}^C (\mu_c - \mu)(\mu_c - \mu)^\top, \quad \Sigma_w = \frac{1}{Cq}\sum_{c=1}^C\sum_{j=1}^q (h_{c,j}-\mu_c)(h_{c,j}-\mu_c)^\top + \delta I$$
  $$\Sigma_{\text{LDA}} = \Sigma_w^{-1/2}\Sigma_b\Sigma_w^{-1/2}, \qquad \text{LiDAR} = \exp\!\left(-\sum_{i=1}^d \tilde{\eta}_i \log \tilde{\eta}_i\right)$$
* **Catches:** High-rank random noise (high RankMe, low LiDAR), view-invariance breakdown, semantic clumping.

### 1.3 $\alpha$-ReQ (Eigenspectrum Power-Law Decay)
* **Ref:** Agrawal et al. (NeurIPS 2022).
* **Formula:** Fit $\log \lambda_i = -\alpha \log i + c$ over the bulk covariance spectrum.
* **Healthy band:** $\alpha \approx 1.0$. $\alpha \gg 1$ flags dimensional collapse / over-compression; $\alpha \to 0$ flags under-trained white noise.

### 1.4 Alignment & Uniformity on the Hypersphere
* **Ref:** Wang & Isola (ICML 2020, `arXiv:2005.10242`).
* **Formulas** (for $L_2$-normalized $\hat{h}(x)$):
  $$\mathcal{L}_{\text{align}} = \mathbb{E}_{(x,y)\sim p_{\text{pos}}}\!\left[\|\hat{h}(x) - \hat{h}(y)\|_2^2\right], \qquad \mathcal{L}_{\text{uniform}} = \log \mathbb{E}_{x,y\stackrel{\text{i.i.d.}}{\sim}p_{\text{data}}}\!\left[\exp\!\left(-2\|\hat{h}(x)-\hat{h}(y)\|_2^2\right)\right]$$
* **JEPA note:** Compute $\mathcal{L}_{\text{align}}$ specifically between normalized predicted target $\widehat{P(h_c)}$ and actual target $\hat{h}_t$. Low alignment + bad uniformity = point/cone collapse; bad alignment + good uniformity = predictor failed to bind views.

### 1.5 SIGReg / Epps-Pulley Isotropic Gaussianity Diagnostic
* **Ref:** Balestriero & LeCun (2025), *LeJEPA* (`arXiv:2511.08544`).
* **Formula:** Project onto $M$ random unit slices $u_m \sim \text{Unif}(\mathbb{S}^{d-1})$, giving $z_j^{(m)} = u_m^\top h_j$, empirical CF $\phi_N^{(m)}(t) = \frac{1}{N}\sum_{j=1}^N e^{it z_j^{(m)}}$:
  $$\text{SIGReg}(H) = \frac{1}{M}\sum_{m=1}^M \int_{-\infty}^{\infty} \left|\phi_N^{(m)}(t) - e^{-t^2/2}\right|^2 e^{-t^2/2}\,dt$$
* **Catches:** Outlier/rogue dimensions (notorious in Transformers and lethal to INT4 quantization!), heavy tails, multi-modal clumping, variance drift, anisotropy. Linear $O(NM)$ cost.

### 1.6 IsoScore & Mean Random Cosine Similarity
* **Refs:** Rudman et al. (2022, `arXiv:2108.07344`); Ethayarajh (2019).
* **Formulas:** Let $\widehat{\Sigma}_D = \sqrt{d}\frac{\Sigma_D}{\|\Sigma_D\|_2}$, $\delta = \frac{\|\widehat{\Sigma}_D - \mathbf{1}\|_2}{\sqrt{2(d-\sqrt{d})}}$, $\phi = \frac{(d - \delta^2(d-\sqrt{d}))^2}{d^2}$:
  $$\text{IsoScore}(H) = \frac{d\phi - 1}{d - 1} \in [0, 1], \qquad \bar{c} = \mathbb{E}_{i\neq j}[\cos(h_i, h_j)]$$
* **Catches:** Transformer "narrow cone" anisotropy ($\bar{c} > 0.5$) and outlier axes that break dot-product retrieval and quantization.

### 1.7 Conditional Variance & Centroid Blur Diagnostics (Mandatory for Text-JEPA)
* **Ref:** Dinh & Vo (2026), *The JEPA Paradox in Language: The Geometry of Linguistic Alternatives* (`arXiv:2607.23531`).
* **Setup:** Curate a fixed 500-context probe set where each context $c$ has $K \ge 5\text{–}16$ distinct valid ground-truth completions $\{y_1, \dots, y_K\}$, target embeddings $z_k = f_{\text{tgt}}(y_k)$, mean $\bar{z}_c = \frac{1}{K}\sum_k z_k$, and predictor output $\hat{z}_c = P(f_{\text{ctx}}(c))$.
* **Formulas:**
  1. **Conditional Variance Ratio (Ambiguity Index):**
     $$\rho_{\text{cond}} = \frac{\mathbb{E}_c[\text{Tr}(\text{Cov}(Z \mid c))]}{\text{Tr}(\text{Cov}(Z))} \in [0, 1]$$
  2. **Centroid Blur & Norm Shrinkage:**
     $$\text{NormShrink}(c) = \frac{\|\hat{z}_c\|_2}{\frac{1}{K}\sum_{k=1}^K \|z_k\|_2}, \qquad \text{CentroidBias}(c) = \frac{\|\hat{z}_c - \bar{z}_c\|_2}{\min_k \|\hat{z}_c - z_k\|_2}$$
     $\text{CentroidBias} \ll 1$ and $\text{NormShrink} \ll 1$ prove the predictor is collapsing onto the invalid semantic average $\bar{z}_c$ rather than committing to a valid branch.
  3. **Alternative Dispersion (`AltSpread`):**
     $$\text{AltSpread}(c) = 1 - \frac{2}{K(K-1)}\sum_{j < k} \cos(z_j, z_k)$$
     Track across training: if `AltSpread` plunges toward 0 while prediction loss drops, the encoder is **cheating** by collapsing distinct valid continuations to the same point!
  4. **InfoNCE Mutual Information Proxy:** $\hat{I}(h_c; h_t) = \log B - \mathcal{L}_{\text{InfoNCE}}(\hat{z}_c, z_t)$ to catch early MI saturation.
  5. **Predictor-vs-Identity Gain:** $G_{\text{pred}} = 1 - \frac{\mathbb{E}[\|P(h_c) - h_t\|_2^2]}{\mathbb{E}[\|h_c - h_t\|_2^2]}$ (catches shortcut / dead-predictor collapse where $P \approx I$).

### 1.8 Cross-Model / Platonic Alignment (mKNN, Procrustes, Unbiased CKA)
* **Refs:** Kornblith et al. (2019); Huh et al. (ICML 2024, `arXiv:2405.07987`); Balestriero & LeCun (2026, `arXiv:2610.39302` & `arXiv:2611.41696`).
* **Metrics** on paired $N \in [2048, 5000]$ text/caption samples against reference vision encoders (DINOv2/CLIP) and strong reference LLMs:
  * **Mutual $k$-NN ($\text{mKNN}_k$, $k=10, 20$):** Local neighborhood agreement (less sensitive to outliers/width than CKA).
  * **Orthogonal Procrustes Out-of-Sample $R^2$:** Fit $R^* = UV^\top$ from $\tilde{X}^\top \tilde{Y} = U\Sigma V^\top$ on a train split, score held-out alignment (directly tests the 2026 *Platonic Representation Theorem* up to orthogonal rotation).
  * **Unbiased Linear CKA:** Global Gram-matrix similarity (always paired with mKNN).
* **Catches:** "Bad view" training where text-JEPA overfits to surface token n-grams instead of world semantics.

### 1.9 Latent-to-Text Round-Trip & Manifold Diagnostics (For Decoded / Chunk JEPAs)
* **Ref:** Meta AI (2024), *Large Concept Models* (`arXiv:2412.08821`); CALM (`arXiv:2510.27688`).
* **Metrics:** Direct distance $\ell_2 = \|\hat{z}_t - z_t\|_2$; round-trip distance $\ell_{2\text{-r}} = \|\text{enc}(\text{dec}(\hat{z}_t)) - z_t\|_2$; **off-manifold drift gap** $\Delta_{\text{rt}} = \|\text{enc}(\text{dec}(\hat{z}_t)) - \hat{z}_t\|_2$; **Contrastive Accuracy (CA)** (Top-1 ranking vs $B-1$ hard negatives); exact chunk token reconstruction rate (CALM target: $>99.9\%$).

> **Runnable implementation:** See [evals/diagnostics.py](../evals/diagnostics.py) and [evals/test_diagnostics.py](../evals/test_diagnostics.py).

---

## 2. Layer 1 — Text Representation, Linguistic & Minimal-Pair Benchmarks

Tests whether continuous representations retain syntax, word order, compositional semantics, retrieval geometry, and polarity—all places where naive embedding models collapse into bag-of-words or negation-blind blobs.

| Benchmark | Reference | Metrics | JEPA Failure Mode Caught | Tier |
| :--- | :--- | :--- | :--- | :--- |
| **MTEB / MMTEB** (`MTEB(eng, v2)` fast + full) | `2210.07316`, `2502.13595` | Retrieval, STS, Classification, Clustering, Reranking, PairClass | Poor pooling geometry, span-granularity overfitting | T1 (lite) / T3 (full) |
| **BEIR** (18 zero-shot IR tasks) | `2104.08663` | nDCG@10 | Domain-shift collapse, loss of rare-entity specificity | T2 / T3 |
| **STS12–16, STS-B, SICK-R** | SemEval | Spearman $\rho$ | Anisotropy, coarse distance calibration | T1 |
| **SentEval 10 Probing Tasks** | `1803.05449` | `SentLen`, `WC`, `TreeDepth`, `TopConst`, `BShift`, `Tense`, `SubjNum`, `ObjNum`, `OddManOut`, `CoordInv` | **Bag-of-words collapse** (low `BShift`/`TreeDepth` despite high topic clustering) | T1 |
| **BLiMP** (67 minimal-pair suites) | `1912.00582` | Pair accuracy via decoder NLL **or** JEPA predictor energy $-\|P(h_c)-h_{\text{cand}}\|_2^2$ | Grammar/syntax insensitivity, broken local dependencies | T2 |
| **CheckList** (MFT / INV / DIR) | `2005.04118` | Invariance & directional expectation pass rates | Fragility to typos/NER swaps vs blindness to meaning flips | T2 |
| **Contrast Sets** | `2004.02709` | Contrast Consistency (original + minimal flip both right) | Blurred local decision boundaries, artifact shortcutting | T2 |
| **ImpPres** | `2005.00733` | Presupposition & scalar implicature accuracy | Literal matching without pragmatic world-state inference | T2 |
| **NLI Stress Tests** | Naik et al. 2018 | Antonymy, Numerical, Word Overlap, Negation, Length, Spelling | Synonym/antonym conflation (classic distributional embedding bug) | T2 |
| **CONDAQA** | `2211.00295` | Cluster consistency (original, paraphrase, scope, reversal) | **Negation blindness** ($\cos(P, \neg P) > 0.95$) | T2 |
| **NaN-NLI** | Truong et al. 2022 | Sub-clausal negation minimal pairs | Localized negation scope failure | T2 |
| **NevIR** | `2305.07614` | Pairwise ranking accuracy on negated queries | Dense retrieval blindness to excluded constraints | T2 |
| **NegBench** | `2501.09425` | Negated cross-modal retrieval & MCQ | Cross-modal negation collapse | T2 / T3 |

---

## 3. Layer 2 — Latent Reasoning, State Tracking & World-Model Text Evals

Directly evaluates JEPA's headline claim: **better abstract state tracking, planning, and OOD reasoning depth per compute unit than autoregressive token-by-token CoT.**

### 3.1 Latent-Reasoning & Continuous-Thought Benchmarks
* **StepJEPA Suite** (`arXiv:2611.40377`):
  * **ProntoQA (from-scratch deduction):** Measures whether compact models learn clean deductive transitions in latent space.
  * **OOD Depth Extrapolation (GSM8K, GSM8K-Aug, SVAMP, MultiArith, GSM-Hard):** Train on depth $\le D_{\text{train}}$, test on $D_{\text{test}} > D_{\text{train}}$.
  * **Adaptive Halting & Compute Metrics:** Forward passes per solved problem, correlation between halting depth and problem difficulty, **on-demand step decoding faithfulness**.
* **ProsQA (Coconut, `arXiv:2412.06769`):** Synthetic DAG reachability with dead-end branches; tests whether continuous latents maintain a superposition of paths (implicit BFS) vs greedy AR commitment.
* **Corrupted-Token CFGs (JEPA-Reasoner, `arXiv:2512.19171`):** Injects surface noise into intermediate tokens to test error containment vs compounding autoregressive error cascades.

### 3.2 Graph, Algorithmic & Formal Deduction
* **NLGraph** (NeurIPS 2023): 8 graph algorithms in text (connectivity through max-flow/Hamiltonian path).
* **CLRS-Text** (2024): Algorithmic execution & length-OOD generalization (BFS, Dijkstra, DP, sorting).
* **GraphQA** (ICLR 2024): Invariance to graph-to-text serialization formats.
* **ProofWriter** (ACL 2021): Controlled proof depths 0–5 for exact depth-decay curves.
* **BoardgameQA** (NeurIPS 2023): Defeasible multi-hop reasoning under contradictory rules.

### 3.3 State Tracking & World-Model Coherence
* **Entity Tracking** (`arXiv:2305.02363`) & **bAbI**: Probe intermediate latent states after every `PUT`/`MOVE`/`REMOVE` step to distinguish incremental state tracking from lazy end-of-sequence attention.
* **Othello-GPT (`2210.13382`) / Chess-GPT (`2403.15498`) / Gridworld-in-Text:** Linear probes for latent board/grid state + **causal activation interventions** (edit latent square $\to$ verify valid-move distribution shifts).
* **Myhill-Nerode World-Model Coherence** (Vafa et al., NeurIPS 2024, `arXiv:2406.03689`): Essential sanity check proving probe accuracy isn't fake—tests **sequence compression** (equivalent histories $\to$ identical valid continuations), **sequence distinction**, and **detour/OOD traversal validity**.

### 3.4 Compositional & Stateful Micro-Benchmarks
* **SCAN**, **COGS**, **Dyck-$k$** (hierarchical stack tracking), **Flip-Flop LM** (NeurIPS 2023 — $O(1)$ persistent binary state across distractors, where Transformers suffer attention glitches), **GSM-Symbolic & GSM-NoOp** (`arXiv:2410.05229` — mean & variance across perturbed templates and irrelevant clauses).

### 3.5 Latent Rollout Drift & Semigroup Consistency Diagnostics
From **Drift-JEPA** (`arXiv:2612.22331`), **Semigroup-JEPA / SG-JEPA** (`arXiv:2609.10464`), **H-JEPA / CriticJEPA** (2026):
1. **Open-Loop vs Teacher-Forced Error Curve:**
   $$E(H) = \mathbb{E}\!\left[\|\hat{z}_{t+H} - z_{t+H}\|_2^2\right], \qquad S(H) = \mathbb{E}\!\left[\cos(\hat{z}_{t+H}, z_{t+H})\right]$$
   Track **Horizon Half-Life ($H_{1/2}$)**: max horizon $H$ where linear-probe state accuracy or gold-target Top-1 retrieval stays $\ge 50\%$ of its $H=1$ score.
2. **Semigroup Consistency Defect:**
   $$\mathcal{D}_{\text{semi}}(\Delta_1, \Delta_2) = \mathbb{E}\!\left[\|P_{\Delta_1 + \Delta_2}(z_t) - P_{\Delta_2}(P_{\Delta_1}(z_t))\|_2^2\right]$$
3. **Off-Manifold Rollout Drift:** Mahalanobis distance or SIGReg score of rolled-out states $\{\hat{z}_{t+H}\}$ relative to real encoder states $\{z_{t+H}\}$.

---

## 4. Layer 3 — Decoding, Symbolic Precision, Verbatim Memory & Long Context

Directly stress-tests JEPA's sharpest weakness: exact token-level fidelity, rare identifiers, strict grammars, long-tail facts, and associative memory bandwidth.

| Category | Benchmarks | Specific Failure Mode Caught | Tier |
| :--- | :--- | :--- | :--- |
| **Long Context** | **NIAH**, **RULER** (`2404.06654`, 13 tasks 4K–128K: multi-key UUIDs, VT, Aggregation, QA), **BABILong** (`2406.06551`), **NoLiMa** (`2502.05167`, zero-lexical-overlap semantic needles) | Fixed-latent bandwidth limits (UUID/VT), distraction drift (BABILong), **vs semantic advantage over lexical attention (NoLiMa!)** | T2 (4K–32K) / T3 (128K+) |
| **Verbatim Copy & Associative Memory** | **Repeat After Me / String Copying** (`2402.01032`), **MQAR / Zoology** (`2312.04927`), **Exact String Ops** (char count, reverse, regex extract, multi-digit arithmetic carry) | Information-theoretic bottleneck of fixed-size latent vectors vs KV cache; decoder smoothing | T1 |
| **Structured Output** | **IFEval** (`2311.07911`, 25 strict verifiable constraints), **JSONSchemaBench** (`2501.10868`, 10k real schemas) | Decoder inability to obey exact formal grammars and strict lexical counts | T2 / T3 |
| **Parametric Factual Recall** | **SimpleQA** (`2411.04368`, accuracy + abstention calibration), **PopQA** (`2212.10511`, stratified by Wikipedia popularity), **LAMA** (`1909.01066`) | Blurred factual centroids, long-tail entity loss (head vs tail gap in PopQA), miscalibrated hallucination | T2 (LAMA) / T3 |

---

## 5. Layer 4 — Competitive LLM, Code, Sample-Efficiency & Diversity Evals

### 5.1 Sample-Efficiency & Multi-Epoch Robustness (Core JEPA Value Prop)
* **LLM-JEPA Benchmark Suite** (`arXiv:2509.14252`): **NL-RX-SYNTH**, **NL-RX-TURK** (NL$\to$Regex exact match), **Spider** (NL$\to$SQL), **GSM8K**, **RottenTomatoes**, **Yelp**.
* **Data-Efficiency & Overfitting Curves:** Sweep training data fractions ($6.25\%, 12.5\%, 25\%, 50\%, 100\%$) and epochs ($E \in \{1, 2, 4, 8, 16\}$). Measure:
  * **Data-efficiency multiplier** (tokens required for AR baseline to match JEPA accuracy; e.g., STP claims 16× on synthetic data—verify on real FineWeb/code/math!).
  * **Post-peak overfitting drop:** $\max_e \text{Acc}(e) - \text{Acc}(E_{\max})$.

### 5.2 Standard Pretraining & Competitive Leaderboards
* **Early-Signal Pretraining (FineWeb 9 / Lighteval):** MMLU, HellaSwag, WinoGrande, PIQA, ARC-Easy, ARC-Challenge, OpenBookQA, CommonsenseQA, Social IQA (fast 1K-sample slices during training; full OLMES / DCLM Core at milestones).
* **Tokenizer-Agnostic Likelihood & Continuous-Space Equivalents:**
  * **Bits-Per-Byte (BPB)** (or ELBO upper bound in BPB for latent/chunk decoders):
    $$\text{BPB} = \frac{\mathcal{L}_{\text{NLL,nats}} \cdot N_{\text{tokens}}}{\ln(2) \cdot N_{\text{UTF-8 bytes}}}$$
  * **BrierLM & Energy Score** (*CALM*, `arXiv:2510.27688`): Likelihood-free strictly proper scoring rules for evaluating continuous chunk/latent predictors when exact token softmax likelihoods are unavailable (BrierLM correlates with perplexity at Pearson $\rho \approx -0.966$; `energy_score` is implemented in [evals/diagnostics.py](../evals/diagnostics.py)).
  * **Backbone-vs-Projector Rank Gap** (*$\lambda$-JEPA*, `arXiv:2609.35288`): Track `backbone_projector_rank_gap` so projector regularization never masks backbone collapse.
* **Hard Reasoning & Knowledge:** **MMLU-Pro**, **BBH**, **GPQA-Diamond**, **MATH-500**.
* **Code Execution:** **EvalPlus** (`HumanEval+`, `MBPP+`), **LiveCodeBench** (post-cutoff contamination-free split).

### 5.3 Exploration Diversity & Mode-Collapse Audit (`Pass@k`)
* **Refs:** Chen et al. (2021); Brown et al. (`2407.21787`); Yue et al. (NeurIPS 2025, `2504.13837`).
* Measure full **$\text{pass}@k$ curve** ($k \in \{1, 4, 16, 64, 256\}$) + **Maj@k** + AST/semantic solution diversity on GSM8K/MATH/EvalPlus.
* **Catches:** Mode sharpening / centroid collapse where a JEPA regularizer boosts `pass@1` while *shrinking* `pass@256` below the baseline.

---

## 6. Layer 5 — Radical Efficiency & Consumer-Hardware Eval Suite (Our North Star)

Every candidate architecture must be judged against a compute-optimal autoregressive LLM baseline on **real hardware efficiency**, not just raw benchmark points.

### 6.1 Training Efficiency Metrics ("Produce Smarter Models on Lesser Hardware")
| Metric | Definition | Why It Matters |
| :--- | :--- | :--- |
| **Strict IsoFLOP Frontier** | Downstream score & BPB vs **total active training FLOPs** $C_{\text{ctx}} + C_{\text{tgt}} + C_{\text{pred}} + C_{\text{dec}}$ | Prevents hiding a 3× multi-view overhead behind "fewer tokens seen." |
| **Data-Efficiency Multiplier ($M_{\text{data}}$)** | $\text{Tokens}_{\text{AR}} / \text{Tokens}_{\text{JEPA}}$ at matched validation score | Quantifies true sample efficiency on finite/high-quality corpora. |
| **Training Peak Memory Ratio** | Peak VRAM / Unified Memory vs matched-param AR baseline (at same batch/seq) | Catches EMA shadow weights (2× model RAM) or extra activation graphs killing single-GPU/Mac training. |
| **Wall-Clock Time to Target Quality** | Actual hours on target hardware (e.g., 128 GB Apple Silicon Mac / DGX Spark / single 24–80 GB GPU) | Exposes Python/kernel overhead (e.g., expensive slicing, un-fused attention masks, CPU syncs). |
| **Small-Batch Stability Curve** | Score at effective batch size $B \in \{16, 32, 64, 256, 1024\}$ | Consumer hardware trains with small batches; InfoNCE/VICReg often degrade at small $B$ while SIGReg/SALT stay stable. |

### 6.2 Inference & Consumer-Hardware Metrics ("Run Smarter Models on Lesser Hardware")
Because single-user inference on Apple Silicon, consumer GPUs, and edge devices is **memory-bandwidth-bound**, tokens-per-second alone is misleading—what matters is **solved tasks per GB streamed from RAM/VRAM**.

| Metric | Definition | Target / Advantage Mechanism |
| :--- | :--- | :--- |
| **Semantic Throughput (Problems/sec & Tokens/GB-read)** | End-to-end wall-clock speed and bytes read from RAM/HBM per solved reasoning problem | Measures real gains of $K$-token continuous chunks (CALM/H-Net), latent steps (StepJEPA ~3.2× fewer forward passes), and selective decoding (VL-JEPA). |
| **Intelligence-per-Active-Parameter** | Benchmark score at fixed active parameter tiers: **50M, 150M, 500M, 1.5B, 3B, 7B** | Tests whether JEPA lets a 500M–1.5B model beat a 7B–14B AR LLM. |
| **KV-Cache Footprint per 1K Tokens (MB)** | Total persistent state memory at 4K, 32K, 128K context | Chunk/concept-level backbones compress KV cache by $K\times$ (4×–16× smaller RAM footprint on consumer machines!). |
| **Quantization Robustness Curve** | Layer-0 geometry + Layer-2/3/4 benchmark degradation across **BF16 $\to$ FP8 $\to$ INT8 $\to$ INT4 (AWQ/GPTQ/Q4_K_M/MLX 4-bit)** | **Critical blind spot in JEPA literature:** discrete softmax logits tolerate 4-bit quantization well, but continuous latent predictors, flow-matching heads, and multi-step rollouts can amplify quantization noise! (Test whether SIGReg's Gaussian isotropy actually *helps* quantization by eliminating outlier channels!) |
| **Quantized Rollout Horizon Half-Life ($H_{1/2}^{\text{INT4}}$)** | $H_{1/2}$ at INT4 vs BF16 | Directly tests whether low-bit weights destroy multi-step latent reasoning. |
| **Test-Time Compute Pareto Frontier** | Accuracy vs inference FLOPs/wall-clock comparing **latent search / $z$-sampling / adaptive halting** vs **explicit token-CoT** | Proves whether JEPA beats AR test-time scaling on common hardware. |

---

## 7. Open-Source Harness Integration Plan

| Harness | Role in `~/sites/jepa` | Custom Adapter Needed |
| :--- | :--- | :--- |
| **`evals/diagnostics.py`** (local) | Tier 0 online geometry, collapse, centroid-blur, rollout drift, quantization drift | Native NumPy/PyTorch/MLX tensor inputs |
| **`MTEB`** | Pure JEPA encoder evals (no decoder needed!) | 1-method `encode()` wrapper |
| **`Lighteval`** | Fast FineWeb early-signal & pretraining ablations | Custom HF/PyTorch wrapper |
| **`lm-evaluation-harness`** | OLMES, BLiMP, MMLU-Pro, GSM8K, BBH, IFEval, bAbI | Subclass `LM` (`loglikelihood` via decoder NLL **or** negative JEPA predictor energy, plus `generate_until`) |
| **`Inspect AI`** | Interactive world-models, StepJEPA rollout verification, `pass@k` sweeps, SimpleQA grading | Custom `ModelAPI` provider |
| **`EvalPlus` & `LiveCodeBench`** | Rigorous code generation + edge-case tests | Decoupled `samples.jsonl` generation |
| **`RULER`** | 4K–128K synthetic context & variable tracking | Plug into generation wrapper |

---

## 8. Four-Tier Execution Cadence

1. **Tier 0 — Online Training Guardrails (every 500–1K steps, <2 min, zero decoding):**
   * Backbone + predictor `RankMe`, $\alpha$-ReQ, `SIGReg`, `IsoScore`, random cosine $\bar{c}$, Alignment/Uniformity, Predictor-vs-Identity gain $G_{\text{pred}}$, Centroid Blur (`rho_cond`, `NormShrink`, `CentroidBias`, `AltSpread`), $H$-step latent rollout drift $E(H)$ & semigroup defect, peak RAM & FLOPs/sec.
   * **Hard fail triggers:** $\text{RankMe}/d < 0.1$, $\alpha > 2.0$, $\text{IsoScore} < 0.05$, $G_{\text{pred}} \le 0$, or `AltSpread` dropping while MSE drops.
2. **Tier 1 — Fast Checkpoint Probes (every 5–10K steps, 5–15 min):**
   * `LiDAR`, STS-B / MTEB-Lite, SentEval (`BShift`/`TreeDepth`/`Tense`), MQAR, Flip-Flop, Copy length-OOD, Entity Tracking step probes, Lighteval FineWeb-9 (1K truncated), Validation BPB, round-trip $\Delta_{\text{rt}}$.
3. **Tier 2 — Architecture & Ablation Gate (end of proxy runs, 30–90 min):**
   * BLiMP, CONDAQA, NaN-NLI, NevIR, Contrast Sets, ProntoQA, ProsQA, GSM-Symbolic + NoOp, StepJEPA OOD depth extrapolation, Vafa Myhill-Nerode check, IFEval, RULER (4K–32K), LLM-JEPA multi-epoch sweeps (NL-RX, Spider, GSM8K), Platonic alignment (mKNN + Procrustes $R^2$), **INT4/INT8 quantization sweep & consumer-hardware throughput benchmark**.
4. **Tier 3 — Full Competitive Release Gate (major checkpoints, hours):**
   * OLMES / DCLM Core, MMLU-Pro, BBH, GPQA-Diamond, MATH-500, EvalPlus, LiveCodeBench, SimpleQA, PopQA, JSONSchemaBench, RULER (128K), NoLiMa, BABILong, full MTEB/BEIR, `pass@k` ($k=1\dots256$), and full **IsoFLOP + Consumer-Hardware Latency/Memory Pareto curves** against matched AR baselines.
