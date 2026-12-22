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
| `EXP-001` | `crossdepth_infonce_k2_30m_12m_vs_ar_and_sacreg` | text | 31.7M | 12.2M | 5.341 / 208.83 | Beats AR (-9.9 PPL) & SACReg (-6.8 PPL) · 16.7% fewer tok to AR parity · ExactCopy 57.5% vs 27.5% | 3.91 | 85.0% | 0.4438 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-002` | `hc_jepa_k4_30m_244pflops_10k_steps` | text | 32.6M | 20.6M | 5.540 / 254.75 | 2.97x smaller KV · 1.63x less INT4 BW · 1.67x fewer FLOPs/tok · ValNTP 5.540 vs AR slice4 5.378 | 1.31 | 94.0% | 0.6791 | 1 | **mixed** | Apple Silicon MPS (128 GB UMA) |
| `EXP-005` | `sacreg_backbone_anisotropy_breaker_30m_4m` | text | 31.5M | 4.1M | 5.808 / 332.78 | IsoScore 0.065->0.215 · Top1 12.2%->3.2% · Beats AR by -28.4 PPL (5.807 vs 5.889) · 0 extra params | 3.91 | 65.8% | 0.2145 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-006` | `multiepoch_500k_8ep_infonce_jepa_vs_ar_and_sacreg` | text | 31.6M | 4.1M | 6.503 / 666.87 | Peak ValNTP 6.357 (576.7 PPL) beats AR (6.396 / 599.6) & SACReg (6.361 / 578.9) on 500K-tok 8-epoch slice | 3.91 | 86.3% | 0.4074 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-009a` | `smollm2_135m_from_scratch_crossdepth_infonce_k2_2m` | text | 135.0M | 2.0M | 6.138 / 462.95 | 135M scale-up: -83.0 PPL vs vanilla SmolLM2-135M AR (463.0 vs 546.0) · 11.8x larger gain than 30M | 21.97 | 76.4% | 0.2611 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-009b` | `smollm2_135m_continued_crossdepth_infonce_vs_official` | text | 135.0M | 1.0M | 2.936 / 18.84 | Beats official SmolLM2-135M & AR cont on BF16+INT4 PPL (18.84/24.74) & 3.4x L20 RankMe; +SACReg: MQAR +15pp, Entity +10pp | 21.97 | 44.1% | 0.0003 | 2 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-009c` | `smollm2_135m_from_scratch_crossdepth_infonce_k2_5m` | text | 135.0M | 5.1M | 5.712 / 302.53 | 135M 5/5 sweep: -58.8 PPL vs SmolLM2-135M AR (302.5 vs 361.4) & beats SACReg (307.4) · ~1.56x token/FLOP efficiency | 21.97 | 82.9% | 0.3715 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-013` | `pyramid_jepa_2_4_8_allsacreg_w4a4_30m_8m` | text | 32.1M | 8.1M | 5.507 / 246.46 | Beats AR (-11.5 BF16 PPL, -15.8 strict W4A4 PPL) & beats single-tap JEPA on 4/4 checkpoints · 0 alerts | 3.91 | 76.3% | 0.2405 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-014` | `bitnet_158b_pyramid_jepa_30m_8m` | text | 32.1M | 8.1M | 5.504 / 245.68 | Native 1.58-bit Ternary Pyramid JEPA (10x smaller backbone!) beats 1.58-bit AR (-10.5 PPL), 1.58-bit single-tap JEPA (-3.8 PPL) & BF16 AR (-12.2 PPL) · +0.0004 packed unpack parity · 0 alerts | 3.91 | 72.3% | 0.2003 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-015` | `bitnet_158b_pyramid_jepa_135m_5m` | text | 136.0M | 5.1M | 5.595 / 269.17 | 135M 1.58-bit Pyramid JEPA (10x smaller backbone!) 5/5 sweep: -49.4 PPL vs 1.58-bit AR (269.2 vs 318.6), -18.7 PPL vs single-tap JEPA, -92.2 PPL vs EXP-009c BF16 AR (361.4) · W1.58A4 289.1 PPL · 0 alerts | 21.97 | 69.6% | 0.2060 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-016` | `triple_crown_158b_mla_sw_jepa_mtp_30m_8m` | text | 31.7M | 8.5M | 5.554 / 258.26 | 10x smaller backbone + 15.3x smaller KV@4K (1.05 vs 16.0 MB) + Pyramid JEPA BEATS full-KV 16-bit BF16 AR (258.3 vs 262.1 PPL; -15.3 PPL vs 15x-KV AR) · +JEPA-MTP hits 2.36 tok/call (1.95x lossless speedup, 100% exact) · 0 alerts | 0.29 | 67.8% | 0.1674 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-018` | `triple_crown_158b_mla_sw_jepa_mtp_135m_5m` | text | 136.1M | 5.0M | 5.613 / 274.05 | 135M Triple-Crown JEPA (10.4x backbone + 14.4x KV@4K + 2.20x lossless decode, 100% exact): 5/5 sweep BEATING matched-LR 16-bit BF16 AR by -75.7 PPL (274.0 vs 349.7; 1.67x token efficiency) & 1.58-bit AR+MTP by -38.6 PPL · W1.58A4 298.1 PPL · 0 alerts | 1.72 | 61.4% | 0.1538 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |
| `EXP-019` | `triple_crown_158b_135m_50m_downstream_mps` | text | 136.1M | 50.7M | 4.678 / 107.57 | 50M-tok 135M Triple-Crown JEPA (0.9865x train FLOPs, 10.4x backbone, 13.8x KV@4K, 2.50 tok/call = 2.02x-2.17x lossless): BEATS 16-bit BF16 AR on 5-task LLM bench (37.32% vs 36.92%, ARC-E +2.6pp, FlipFlop +15pp, Negation +20pp) & CRUSHES W4A4 AR (-117.7 PPL; W1.58A4 -72.1 PPL) · honest tradeoffs: +0.096 NLL vs BF16 AR (107.6 vs 97.7 PPL) & Exact Copy 42.5% vs 97.5% | 1.98 | 79.3% | 0.2889 | 0 | **supported** | Apple Silicon MPS (128 GB UMA) |

## 2. Open Distributed Work Queue (`experiments/queue.json`)

Agents and human contributors: pick any `open` unit below, follow [CONTRIBUTING_AGENTS.md](CONTRIBUTING_AGENTS.md), and submit a PR with your `results/<exp_id>_<run>.json` card.

| ID | Priority | Modality | Hardware Tier | Est. Time | Status | Title |
| :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| `EXP-001` | P0 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 15-35 min | `completed` | 30M Real FineWeb-Edu IsoFLOP Bake-Off (2,000–6,000 steps / 4M–12.3M tokens) |
| `EXP-002` | P0 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 20-40 min | `in_progress` | HC-JEPA (K=4) vs Vanilla AR 30M Multi-Million-Token IsoFLOP & Throughput Race |
| `EXP-003` | P1 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 5-15 min | `open` | Stage-1 LosslessChunkAE K=8 Scaling & Code/JSON/Number Reconstruction Audit |
| `EXP-004` | P1 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 20 min | `open` | Small-Batch Anti-Collapse Stress Test (B in {4, 8, 16, 32, 64}): SIGReg vs VISReg vs SADL vs SACReg |
| `EXP-005` | P1 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 15-30 min | `completed` | Backbone Anisotropy Breaker: Eliminating SmolLM2's 98.9% Top-1 Outlier Axis |
| `EXP-006` | P1 | text | `single_gpu_24gb_or_spark` | 1-2 hours | `completed` | Multi-Epoch Overfitting Resistance & Data-Efficiency Curve (SmolLM2-135M Mix, 1-16 Epochs) |
| `EXP-007` | P1 | text | `single_gpu_24gb_or_spark` | 1-3 hours | `open` | Anchored Step-HC-JEPA: Killing Rollout Drift & Depth Inversion on ProntoQA / ProsQA / GSM8K |
| `EXP-008` | P1 | text | `single_gpu_24gb_or_spark` | 1 hour (eval) / multi-day (train) | `open` | Exact-Data Trajectory Clone Benchmark: allenai/olmicro-275m-base Checkpoints (1B, 5B, 10B tokens) |
| `EXP-009` | P2 | text | `prosumer_80gb_or_spark_cluster` | days | `in_progress` | SmolLM2-135M Full Clone Run (50B-100B tokens vs 2T-token AR Original) |
| `EXP-010` | P1 | audio | `apple_silicon_16gb_or_single_gpu_16gb` | 1-2 hours | `open` | Soundwave Audio-RAE Baseline: Raw-Waveform WavJEPA + Vocos / Flow-Matching Reconstruction |
| `EXP-011` | P2 | image | `single_gpu_16gb_or_apple_silicon_32gb` | 2-4 hours | `open` | Image-Gen Consumer Benchmark: RAEv2 + MF-RAE 1-Step Flow under MLX INT4 / W4A4 |
| `EXP-012` | P2 | trimodal | `single_gpu_24gb_or_apple_silicon_32gb` | 2-4 hours | `open` | Tri-Modal Platonic Alignment Bridge (Text + Soundwaves + Images) with MM-LeJEPA Correlated Gaussian |
| `EXP-013` | P0 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 15-20 min | `completed` | Multi-Timescale Cross-Depth JEPA Pyramid (K=2,4,8) + All-Layer Pre-RMSNorm SACReg + Strict W4A4 Audit |
| `EXP-014` | P0 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 15-20 min | `completed` | Native 1.58-Bit Ternary BitNet b1.58 Text-JEPA (30M, 8.2M FineWeb-Edu Tokens, Packed 5-Trits/Byte) |
| `EXP-015` | P0 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 30-40 min | `completed` | Native 1.58-Bit Ternary JEPA-BitNet at Exact SmolLM2-135M Scale (256.6 MB BF16 -> 35.5 MB Packed) + W1.58A4 |
| `EXP-016` | P0 | text | `apple_silicon_16gb_or_single_gpu_16gb` | 30-35 min | `completed` | Triple-Crown 30M Race: 10x Smaller 1.58-Bit Backbone + 15.3x Smaller KV (MLA+SW) + Lossless JEPA-MTP Speculative Decode |
| `EXP-017` | P0 | text | `apple_silicon_16gb_or_single_gpu_24gb` | 10 min (control) / 2-8 hrs (50M-200M tok) | `open` | Matched-LR (8e-4) BF16 Control, Native W1.58A4 QAT & 50M-1B Token Scaling of 135M JEPA-BitNet |
| `EXP-018` | P0 | text | `apple_silicon_16gb_or_single_gpu_24gb` | 35-45 min (5.1M tok) | `completed` | Scale Triple-Crown (10.4x 1.58-Bit Backbone + 14.4x Smaller MLA/SW KV + 2.20x Lossless JEPA-MTP) to Exact SmolLM2-135M (1.02x Train FLOPs!) |
| `EXP-019` | P0 | text | `apple_silicon_16gb_or_single_gpu_24gb` | 3 hours | `completed` | Long-Horizon 50M-Token 135M Triple-Crown Showdown (seq_len=512, W=128) + 6 Real LLM Benchmarks (HellaSwag/ARC/PIQA/WinoGrande/LAMBADA) |
| `EXP-020` | P0 | text | `apple_silicon_16gb_or_single_gpu_24gb` | 45-60 min | `open` | Pretrained Open-Weight Triple-Crown Retrofit: SVD TransMLA + 1.58-Bit QAT + Pyramid JEPA + JEPA-MTP on Official 2T-Token SmolLM2-135M |
