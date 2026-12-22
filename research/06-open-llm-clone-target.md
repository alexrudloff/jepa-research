# Open-LLM JEPA Clone Benchmark Plan (Head-to-Head Proof)

> **Goal:** Pick a **real, fully open small LLM** (open weights, open architecture, open training data, open intermediate checkpoints, and published benchmarks), build a **JEPA-based clone** trained on the **exact same open data**, and prove whether JEPA can **match or exceed its intelligence benchmarks using drastically fewer tokens, fewer FLOPs, smaller KV cache, and faster consumer-hardware inference.**

---

## 1. Candidate Open-LLM Targets Compared

| Model | Params | Architecture | Open Data? | Intermediate Checkpoints? | Training Tokens | Why Pick / Caveat |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- |
| **`allenai/olmicro-275m-base`** *(AI2, late 2026)* | **275M** (also 450M, 810M, 1.4B, 2.7B) | Hybrid 4:1 Gated DeltaNet + Full Attn, NoPE, 64K ctx | **100% Open** (Ai2 Dolma/Olmo-core exact mix + data loader states) | **1,707 checkpoints** (HF + optimizer/dataloader states!) | ~423B pretrain + 200B mid/long-ctx | **GOLD STANDARD #1:** Modern 2026 efficient baseline, Apache 2.0, exact token-for-token checkpoint curves from 1B $\to$ 400B+, RL-Zero MATH-500 proven! |
| **`HuggingFaceTB/SmolLM2-135M`** *(and `360M`)* | **135M** / **360M** | Standard Llama-style causal Transformer (GQA, RoPE) | **100% Open** (`FineWeb-Edu`, `DCLM-Edu`, `Stack-Edu`, `FineMath`, `Cosmopedia v2`) | Final + staged releases | **2T** (135M) / **4T** (360M) | **GOLD STANDARD #2:** Pure Transformer control with published LightEval scores. Because it burned **15,000 tok/param** (2T tokens!), matching its scores in **50B–200B tokens** proves a **10×–40× data-efficiency breakthrough!** |
| **`EleutherAI/pythia-160m`** *(and `410m`)* | 160M / 410M | GPT-NeoX Transformer | **100% Open** (The Pile, exact token order) | 154 checkpoints | 300B | Great legacy scaling control, but dated data/architecture—beating Pythia is too easy compared to `Olmicro` & `SmolLM2`. |

---

## 2. Recommended Two-Track Clone Protocol

### Track A — Exact Trajectory Clone vs. `allenai/olmicro-275m-base` (Fair Iso-Data & Iso-FLOP Race)
* **Why:** Eliminates *every* confounding variable (same data mix, same tokenizer, same exact token counts!).
* **Protocol:**
  1. Download `allenai/olmicro-275m-base` checkpoints at **1B, 5B, 10B, 25B, 50B, 100B** tokens and run our exact **Tier-1 + Tier-2 + OlmoBaseEval + Consumer-Hardware Latency/KV** suite to establish the true reference curve.
  2. Train two JEPA clones at matched **~275M active parameters** on the **exact same open token stream**:
     * **Clone A1 (`SP-JEPA-275M`):** Mid-layer single-pass JEPA + SADL (`2611.21596`) + VISReg/MoP/Energy-Score predictor (tests pure **training sample & FLOP efficiency**).
     * **Clone A2 (`HC-JEPA-275M`):** $K=4$ lossless Chunk-RAE + chunk-rate JEPA core + tiny 20M residual local decoder (tests **both** training efficiency AND **3×–4× consumer inference speedup + 4× smaller KV cache**).
  3. **Win condition:** Beat `olmicro-275m-base` on **strictly matched training FLOPs** (not just token count!) at 10B, 25B, 50B, and 100B tokens across OlmoBaseEval, FineWeb-9, BPB, RULER-16K, and INT4 quantization robustness.

### Track B — The "Beat Overtraining with 10×–40× Less Data" Challenge vs. `SmolLM2-135M`
* **Published Base Targets (`HuggingFaceTB/SmolLM2-135M`, LightEval, 2T tokens):**
  * **HellaSwag:** `42.1` | **ARC (avg):** `43.9` | **MMLU (cloze):** `31.5` | **PIQA:** `68.4` | **WinoGrande:** `51.3` | **OpenBookQA:** `34.6` | **CommonsenseQA:** `33.9` | **GSM8K (5-shot):** `1.4`
* **Protocol:**
  1. Train a **135M `HC-JEPA` / `SP-JEPA`** clone on the exact open `SmolLM2` data mix (`FineWeb-Edu` + `FineMath` + `Stack-Edu` + `Cosmopedia v2`) using **50B–200B tokens** (1/10th to 1/40th of SmolLM2-135M's 2T-token budget!) plus a matched-budget vanilla AR 135M control.
  2. **Stage-2 Reasoning Test (`Step-HC-JEPA` + RL-Zero):** Notice `SmolLM2-135M` gets only **1.4% on GSM8K** (and `360M` gets **3.2%**). Apply our **Anchored `Step-HC-JEPA`** latent reasoning + RL-Zero on top of the 135M–275M JEPA clone and test whether a 135M–275M model can leapfrog into **40%+ GSM8K / strong MATH-500** while running natively at INT4 on Apple Silicon / consumer GPUs!

---

## 3. Compute Budget Reality Check (Lesser / Common Hardware)

* **Stage 0 (Micro-Clone Sanity — 1B–5B tokens at 135M):**
  * ~1B tokens @ 135M params $\approx 8 \times 10^{17}$ FLOPs $\to$ **~2–6 hours** on a single consumer/prosumer GPU (or overnight on Apple Silicon / DGX Spark).
  * Sufficient to compare directly against `olmicro-275m-base`'s early checkpoints (1B & 5B tokens) and run our full **Phase-1 Predictor + Anti-Collapse (SADL/VISReg/SALT) Bake-Off**!
* **Stage 1 (Serious Clone Proof — 25B–50B tokens at 135M–275M):**
  * Feasible in days on a small multi-GPU / Spark rig or modest cloud burst (<$200–$500), directly testing whether a 25B–50B token JEPA clone matches a **200B–500B+ token** AR checkpoint!
* **Stage 2 (Headline Clone — 100B–200B tokens matching 2T-token `SmolLM2-135M` / full `olmicro-275m`):**
  * Only launch after Stage 0 and Stage 1 clear strict **IsoFLOP + INT4 + Tier-0–2** gates!
