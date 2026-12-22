# Verified Experiment Leaderboard (`jepa-research`)

> Auto-generated from `results/*.json` by `experiments/validate_and_aggregate.py`.
> **Policy:** Every JEPA claim MUST include Tier-0 representation health (`RankMe%`, `IsoScore`, `SIGReg`, alerts) and active compute accounting. **Falsified / negative results are first-class entries.**

## 1. Verified Runs

| Exp ID | Run | Modality | Params | Tokens | Val NLL / PPL | Primary Metric | KV MB/1K | RankMe% | IsoScore | Alerts | Verdict | Hardware |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `BASE-001` | `smollm2_135m_official_baseline` | text | 134.5M | 2.00T | 2.751 / 15.65 | ExactCopy 100% · Entity 57.5% · MQAR 47.5% · NegContrast 27.5% · FlipFlop 50% | 21.97 | 2.6% | 0.0000 | 3 | **baseline** | Apple Silicon MPS (128 GB UMA) |
| `EXP-000a` | `stage1_lossless_chunk_ae_k4_visreg` | text | 17.3M | 4.1M | — | BF16 99.85% tok / 99.40% chunk · INT4 99.84% tok / 99.37% chunk (44.6s!) | — | 84.2% | 0.5580 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-000b` | `bakeoff_30m_flow_sadl_visreg_vs_ar_500s` | text | 32.6M | 1.0M | 6.599 / 734.19 | 1.01x FLOPs · 0 PRED_COLLAPSE (MSE/SALT collapsed!) · ValNTP 6.599 vs AR 6.587 | 3.91 | 17.1% | 0.0161 | 2 | **mixed** | Apple Silicon MPS (128 GB UMA) |
| `EXP-000c` | `stage2_hc_jepa_30m_k4_flow_500s` | text | 27.4M | 1.0M | 7.269 / 1434.65 | 3.76x smaller KV · 1.81x less INT4 BW · 0 PRED/DIM collapse · ValNTP 7.269 (1M tok) | 1.04 | 15.4% | 0.0007 | 1 | **mixed** | Apple Silicon MPS (128 GB UMA) |

## 2. Open Distributed Work Queue (`experiments/queue.json`)

Agents and human contributors: pick any `open` unit below, follow [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md), and submit a PR with your `results/<exp_id>_<run>.json` card.

| ID | Priority | Modality | Hardware Tier | Est. Time | Status | Title |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `EXP-001` | P0 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 15-35 min | `open` | 30M Real FineWeb-Edu IsoFLOP Bake-Off (2,000–5,000 steps / 4M–10M tokens) |
| `EXP-002` | P0 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 20-40 min | `open` | HC-JEPA (K=4) vs Vanilla AR 30M Multi-Million-Token IsoFLOP & Throughput Race |
| `EXP-003` | P1 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 5-15 min | `open` | Stage-1 LosslessChunkAE K=8 Scaling & Code/JSON/Number Reconstruction Audit |
| `EXP-004` | P1 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 20 min | `open` | Small-Batch Anti-Collapse Stress Test (B in {4, 8, 16, 32, 64}): SIGReg vs VISReg vs SADL vs SACReg |
| `EXP-005` | P1 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 15-30 min | `open` | Backbone Anisotropy Breaker: Eliminating SmolLM2's 98.9% Top-1 Outlier Axis |
| `EXP-006` | P1 | text | `single_gpu_24gb_or_spark` | 1-2 hours | `open` | Multi-Epoch Overfitting Resistance & Data-Efficiency Curve (SmolLM2-135M Mix, 1-16 Epochs) |
| `EXP-007` | P1 | text | `single_gpu_24gb_or_spark` | 1-3 hours | `open` | Anchored Step-HC-JEPA: Killing Rollout Drift & Depth Inversion on ProntoQA / ProsQA / GSM8K |
| `EXP-008` | P1 | text | `single_gpu_24gb_or_spark` | 1 hour (eval) / multi-day (train) | `open` | Exact-Data Trajectory Clone Benchmark: allenai/olmicro-275m-base Checkpoints (1B, 5B, 10B tokens) |
| `EXP-009` | P2 | text | `prosumer_80gb_or_spark_cluster` | days | `open` | SmolLM2-135M Full Clone Run (50B-100B tokens vs 2T-token AR Original) |
| `EXP-010` | P1 | audio | `apple_silicon_16gb_or_single_gpu_16gb` | 1-2 hours | `open` | Soundwave Audio-RAE Baseline: Raw-Waveform WavJEPA + Vocos / Flow-Matching Reconstruction |
| `EXP-011` | P2 | image | `single_gpu_16gb_or_apple_silicon_32gb` | 2-4 hours | `open` | Image-Gen Consumer Benchmark: RAEv2 + MF-RAE 1-Step Flow under MLX INT4 / W4A4 |
| `EXP-012` | P2 | trimodal | `single_gpu_24gb_or_apple_silicon_32gb` | 2-4 hours | `open` | Tri-Modal Platonic Alignment Bridge (Text + Soundwaves + Images) with MM-LeJEPA Correlated Gaussian |
