"""Layer-0 Representation Health, Collapse, Centroid-Blur, and Rollout Diagnostics for Text-JEPA.

Implements label-free online diagnostics required to debug JEPA-based language models before
wasting training compute or relying on non-diagnostic prediction MSE:
  - Spectral & Collapse: RankMe (effective rank), singular value entropy, alpha-ReQ, IsoScore,
    mean random pairwise cosine similarity.
  - Gaussianity & Isotropy: SIGReg (Epps-Pulley sketched characteristic-function test from LeJEPA).
  - View Geometry: Alignment & Uniformity on the hypersphere, LiDAR (LDA effective rank),
    Predictor-vs-Identity gain.
  - Text-JEPA Paradox Diagnostics (Dinh & Vo, 2026): Law-of-total-variance conditional ambiguity
    index (rho_cond), centroid norm shrinkage, centroid bias, and valid-alternative spread.
  - Platonic / Cross-Model Alignment: Unbiased Linear CKA, Mutual k-NN (mKNN), Orthogonal
    Procrustes out-of-sample R^2.
  - Latent Rollout & Quantization Health: Open-loop rollout error E(H), cosine decay S(H),
    semigroup composability defect, and quantization-induced representation drift.

All core functions operate on NumPy float64/float32 arrays (with helper conversion for PyTorch
or MLX arrays if installed), keeping zero heavy runtime dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def to_numpy(x: Any) -> np.ndarray:
    """Convert NumPy, PyTorch, or MLX array-like objects to a float64 NumPy array."""
    if isinstance(x, np.ndarray):
        return x.astype(np.float64, copy=False)
    # PyTorch tensor support without importing torch
    if hasattr(x, "detach") and hasattr(x, "cpu") and hasattr(x, "numpy"):
        return np.asarray(x.detach().cpu().numpy(), dtype=np.float64)
    # MLX array or generic array-like
    return np.asarray(x, dtype=np.float64)


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


# ---------------------------------------------------------------------------
# 1. Spectral, Rank & Anisotropy Diagnostics
# ---------------------------------------------------------------------------


def rankme_and_entropy(h: Any, center: bool = True, eps: float = 1e-12) -> dict[str, float]:
    """Compute RankMe (effective rank), normalized rank ratio, and singular value entropy.

    Ref: Garrido et al. (2023), arXiv:2210.02885; Roy & Vetterli (2007).
    """
    x = to_numpy(h)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D matrix (N, d), got shape {x.shape}")
    n, d = x.shape
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    s_sum = float(s.sum())
    if s_sum <= eps:
        return {
            "rankme": 1.0,
            "rankme_ratio": 1.0 / min(n, d),
            "sv_entropy": 0.0,
            "top1_energy_frac": 1.0,
        }
    p = s / s_sum
    p = np.clip(p, eps, 1.0)
    entropy = float(-np.sum(p * np.log(p)))
    rankme = float(np.exp(entropy))
    eig = s**2
    top1_frac = float(eig[0] / max(float(eig.sum()), eps))
    return {
        "rankme": rankme,
        "rankme_ratio": rankme / float(min(n, d)),
        "sv_entropy": entropy,
        "top1_energy_frac": top1_frac,
    }


def alpha_req(
    h: Any,
    skip_head: int = 1,
    tail_frac: float = 0.85,
    eps: float = 1e-12,
) -> float:
    """Compute alpha-ReQ eigenspectrum power-law decay exponent (lambda_i ~ i^-alpha).

    Healthy band is near alpha ~ 1.0.
    alpha >> 1 indicates dimensional collapse; alpha -> 0 indicates isotropic white noise.
    Ref: Agrawal et al. (NeurIPS 2022).
    """
    x = to_numpy(h)
    x = x - x.mean(axis=0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    eigs = (s**2) / max(x.shape[0], 1)
    # Keep strictly positive eigenvalues in the bulk spectrum
    end = max(int(len(eigs) * tail_frac), skip_head + 2)
    bulk = eigs[skip_head:end]
    valid = bulk > eps
    if valid.sum() < 2:
        return float("inf")
    indices = np.arange(skip_head + 1, skip_head + 1 + len(bulk), dtype=np.float64)[valid]
    log_idx = np.log(indices)
    log_eig = np.log(bulk[valid])
    slope, _ = np.polyfit(log_idx, log_eig, 1)
    return float(-slope)


def isoscore(h: Any, eps: float = 1e-12) -> float:
    """Compute IsoScore in [0, 1] measuring uniform utilization of all embedding dimensions.

    Ref: Rudman et al. (2022), arXiv:2108.07344.
    """
    x = to_numpy(h)
    n, d = x.shape
    if d < 2:
        return 1.0
    x = x - x.mean(axis=0, keepdims=True)
    cov = (x.T @ x) / max(n - 1, 1)
    eigs = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    norm = float(np.linalg.norm(eigs))
    if norm <= eps:
        return 0.0
    sigma_hat = np.sqrt(d) * (eigs / norm)
    denom = np.sqrt(2.0 * (d - np.sqrt(d)))
    defect = float(np.linalg.norm(sigma_hat - 1.0) / denom)
    phi = ((d - (defect**2) * (d - np.sqrt(d))) ** 2) / (d**2)
    score = (d * phi - 1.0) / (d - 1.0)
    return float(np.clip(score, 0.0, 1.0))


def mean_random_cosine(h: Any, max_samples: int = 2048, seed: int = 0) -> float:
    """Mean pairwise cosine similarity between random distinct embeddings.

    Values near 0 indicate isotropy; values > 0.5-0.9 indicate narrow-cone anisotropy/collapse.
    """
    x = to_numpy(h)
    n = x.shape[0]
    if n < 2:
        return 0.0
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        x = x[idx]
        n = max_samples
    xn = _l2_normalize(x)
    sim = xn @ xn.T
    total = float(sim.sum() - np.trace(sim))
    return total / float(n * (n - 1))


# ---------------------------------------------------------------------------
# 2. SIGReg / Epps-Pulley Normality Test (LeJEPA, Balestriero & LeCun 2025)
# ---------------------------------------------------------------------------


def sigreg_epps_pulley(
    h: Any,
    num_slices: int = 512,
    num_points: int = 17,
    t_max: float = 3.0,
    standardize: bool = False,
    seed: int = 0,
) -> float:
    """Compute Sketched Isotropic Gaussian Regularization (SIGReg) via Epps-Pulley test.

    Projects embeddings onto random unit directions u_m ~ Unif(S^{d-1}) and integrates
    |phi_N(t) - exp(-t^2/2)|^2 * exp(-t^2/2) over [-t_max, t_max] via trapezoidal rule.
    Approaches 0 iff h ~ N(0, I_d).

    Ref: Balestriero & LeCun (2025), LeJEPA (arXiv:2511.08544).
    """
    x = to_numpy(h)
    n, d = x.shape
    if standardize:
        x = (x - x.mean(axis=0, keepdims=True)) / np.maximum(x.std(axis=0, keepdims=True), 1e-8)

    rng = np.random.default_rng(seed)
    dirs = rng.standard_normal((d, num_slices))
    dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=0, keepdims=True), 1e-12)

    # Projections: (N, M)
    proj = x @ dirs

    # Symmetric quadrature grid on [0, t_max] (exploiting even symmetry of |phi(t) - phi_0(t)|^2)
    t = np.linspace(0.0, t_max, num_points)
    weights = np.exp(-0.5 * t**2)
    # Trapezoidal weights doubled for [-t_max, t_max], halving t=0
    dt = t_max / max(num_points - 1, 1)
    quad_w = np.full_like(t, 2.0 * dt)
    quad_w[0] = dt
    quad_w[-1] = dt
    combined_w = weights * quad_w

    # Characteristic function evaluated slice-by-slice in vectorized form:
    # proj[:, :, None] * t[None, None, :] -> compute cos & sin means over N
    total_ep = 0.0
    phi0 = np.exp(-0.5 * t**2)
    # Chunk over slices to keep memory tiny even for large N
    chunk = 64
    for start in range(0, num_slices, chunk):
        p_chunk = proj[:, start : start + chunk]  # (N, C)
        angles = p_chunk[:, :, None] * t[None, None, :]  # (N, C, T)
        real_mean = np.cos(angles).mean(axis=0)  # (C, T)
        imag_mean = np.sin(angles).mean(axis=0)  # (C, T)
        sq_err = (real_mean - phi0[None, :]) ** 2 + imag_mean**2  # (C, T)
        ep_slice = sq_err @ combined_w  # (C,)
        total_ep += float(ep_slice.sum())

    return total_ep / float(num_slices)


# ---------------------------------------------------------------------------
# 3. View Geometry: Alignment, Uniformity, LiDAR, Predictor Gain
# ---------------------------------------------------------------------------


def alignment_and_uniformity(
    z_pred: Any,
    z_target: Any,
    alpha: float = 2.0,
    t: float = 2.0,
    max_samples: int = 2048,
    seed: int = 0,
) -> dict[str, float]:
    """Compute Wang & Isola (2020) hyperspherical alignment and uniformity.

    For JEPA, pass z_pred = Pred(Enc(ctx)) and z_target = Enc(tgt).
    """
    p = _l2_normalize(to_numpy(z_pred))
    y = _l2_normalize(to_numpy(z_target))
    if p.shape != y.shape:
        raise ValueError(f"Shape mismatch: {p.shape} vs {y.shape}")

    align = float(np.mean(np.linalg.norm(p - y, axis=-1) ** alpha))

    n = y.shape[0]
    if n > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_samples, replace=False)
        y_sub = y[idx]
    else:
        y_sub = y
    m = y_sub.shape[0]
    # Squared Euclidean distance on unit sphere: 2 - 2 cos
    sq_dists = np.maximum(2.0 - 2.0 * (y_sub @ y_sub.T), 0.0)
    mask = ~np.eye(m, dtype=bool)
    uniformity = float(np.log(np.mean(np.exp(-t * sq_dists[mask]))))
    return {"alignment": align, "uniformity": uniformity}


def lidar(views: Any, ridge: float = 1e-4, eps: float = 1e-12) -> float:
    """Compute LiDAR (Linear Discriminant Analysis Effective Rank).

    Args:
        views: Array of shape (C, q, d) where C is the number of surrogate classes (distinct
            texts) and q >= 2 is the number of meaning-preserving views per text.
        ridge: Tikhonov regularization delta*I for Sigma_w invertibility.

    Ref: Thilak et al. (ICLR 2024), arXiv:2312.04000.
    """
    v = to_numpy(views)
    if v.ndim != 3:
        raise ValueError(f"Expected 3D array (C, q, d), got shape {v.shape}")
    c_num, q_num, d = v.shape
    if c_num < 2 or q_num < 2:
        raise ValueError("LiDAR requires C >= 2 classes and q >= 2 views per class.")

    class_means = v.mean(axis=1)  # (C, d)
    global_mean = class_means.mean(axis=0, keepdims=True)  # (1, d)

    diff_b = class_means - global_mean  # (C, d)
    sigma_b = (diff_b.T @ diff_b) / float(c_num)

    diff_w = (v - class_means[:, None, :]).reshape(c_num * q_num, d)
    sigma_w = (diff_w.T @ diff_w) / float(c_num * q_num) + ridge * np.eye(d)

    # Symmetric eigendecomposition of Sigma_w for Sigma_w^{-1/2}
    w_vals, w_vecs = np.linalg.eigh(sigma_w)
    inv_sqrt = (w_vecs * (1.0 / np.sqrt(np.maximum(w_vals, eps)))) @ w_vecs.T
    sigma_lda = inv_sqrt @ sigma_b @ inv_sqrt
    sigma_lda = 0.5 * (sigma_lda + sigma_lda.T)

    eta = np.maximum(np.linalg.eigvalsh(sigma_lda), 0.0)
    eta_sum = float(eta.sum())
    if eta_sum <= eps:
        return 1.0
    p = np.clip(eta / eta_sum, eps, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def predictor_vs_identity_gain(h_ctx: Any, z_pred: Any, h_tgt: Any, eps: float = 1e-12) -> float:
    """Measure fractional MSE reduction of predictor over a trivial identity shortcut (P(h)=h).

    Values <= 0 indicate the predictor is no better than copying the context representation.
    """
    c = to_numpy(h_ctx)
    p = to_numpy(z_pred)
    t = to_numpy(h_tgt)
    mse_pred = float(np.mean(np.sum((p - t) ** 2, axis=-1)))
    mse_id = float(np.mean(np.sum((c - t) ** 2, axis=-1)))
    return 1.0 - (mse_pred / max(mse_id, eps))


# ---------------------------------------------------------------------------
# 4. Text-JEPA Paradox: Conditional Variance & Centroid Blur (Dinh & Vo 2026)
# ---------------------------------------------------------------------------


def centroid_blur_diagnostics(
    z_pred: Any,
    z_valid_targets: Any,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Diagnose the JEPA Paradox in Language (conditional ambiguity & centroid blur).

    Args:
        z_pred: Predictor outputs of shape (M, d) for M distinct contexts.
        z_valid_targets: Target encoder embeddings of shape (M, K, d) for K >= 2 distinct
            valid ground-truth completions per context.

    Returns:
        - rho_cond: Conditional variance ratio V_cond / V_tot in [0, 1].
        - norm_shrink: Mean ||z_pred|| / mean_k ||z_k|| (< 1 signals centroid norm collapse).
        - centroid_bias: Mean ||z_pred - mean_k(z_k)|| / min_k ||z_pred - z_k||
          (<< 1 proves predictor regresses to the invalid centroid instead of a valid branch).
        - alt_spread: Mean pairwise cosine distance across valid alternatives (tracks whether
          the encoder cheats by collapsing distinct valid completions together).

    Ref: Dinh & Vo (2026), arXiv:2607.23531.
    """
    pred = to_numpy(z_pred)
    tgts = to_numpy(z_valid_targets)
    if pred.ndim != 2 or tgts.ndim != 3:
        raise ValueError(f"Expected z_pred (M, d) and z_valid_targets (M, K, d), got {pred.shape}, {tgts.shape}")
    m, k, d = tgts.shape
    if pred.shape != (m, d) or k < 2:
        raise ValueError("Incompatible shapes or K < 2 valid targets.")

    # Law of total variance trace decomposition
    flat = tgts.reshape(m * k, d)
    v_tot = float(np.mean(np.sum((flat - flat.mean(axis=0, keepdims=True)) ** 2, axis=-1)))
    cond_means = tgts.mean(axis=1)  # (M, d)
    v_cond = float(np.mean(np.sum((tgts - cond_means[:, None, :]) ** 2, axis=-1)))
    rho_cond = v_cond / max(v_tot, eps)

    # Norm shrinkage ratio
    pred_norms = np.linalg.norm(pred, axis=-1)  # (M,)
    tgt_norms = np.linalg.norm(tgts, axis=-1).mean(axis=-1)  # (M,)
    norm_shrink = float(np.mean(pred_norms / np.maximum(tgt_norms, eps)))

    # Centroid bias ratio: distance to centroid vs distance to nearest valid target
    dist_centroid = np.linalg.norm(pred - cond_means, axis=-1)  # (M,)
    dist_nearest = np.linalg.norm(pred[:, None, :] - tgts, axis=-1).min(axis=-1)  # (M,)
    centroid_bias = float(np.mean(dist_centroid / np.maximum(dist_nearest, eps)))

    # Dispersion among valid alternatives (1 - mean off-diagonal cosine)
    tgts_n = _l2_normalize(tgts)
    gram = np.einsum("mkd,mjd->mkj", tgts_n, tgts_n)  # (M, K, K)
    off_diag_sum = gram.sum(axis=(1, 2)) - np.trace(gram, axis1=1, axis2=2)
    mean_cos = off_diag_sum / float(k * (k - 1))
    alt_spread = float(np.mean(1.0 - mean_cos))

    return {
        "rho_cond": rho_cond,
        "norm_shrink": norm_shrink,
        "centroid_bias": centroid_bias,
        "alt_spread": alt_spread,
    }


# ---------------------------------------------------------------------------
# 5. Platonic / Cross-Model Alignment (Unbiased CKA, mKNN, Procrustes)
# ---------------------------------------------------------------------------


def unbiased_linear_cka(x: Any, y: Any, eps: float = 1e-12) -> float:
    """Compute debiased linear CKA (Song et al. 2012; Kornblith et al. 2019)."""
    a = to_numpy(x)
    b = to_numpy(y)
    n = a.shape[0]
    if n < 4 or b.shape[0] != n:
        raise ValueError("CKA requires matched N >= 4 samples.")

    def _hsic1(k_mat: np.ndarray, l_mat: np.ndarray) -> float:
        k_t = k_mat.copy()
        l_t = l_mat.copy()
        np.fill_diagonal(k_t, 0.0)
        np.fill_diagonal(l_t, 0.0)
        term1 = float(np.sum(k_t * l_t))
        term2 = float(k_t.sum() * l_t.sum()) / float((n - 1) * (n - 2))
        term3 = 2.0 * float(np.sum(k_t.sum(axis=1) * l_t.sum(axis=1))) / float(n - 2)
        return (term1 + term2 - term3) / float(n * (n - 3))

    k_mat = a @ a.T
    l_mat = b @ b.T
    hsic_xy = _hsic1(k_mat, l_mat)
    hsic_xx = max(_hsic1(k_mat, k_mat), eps)
    hsic_yy = max(_hsic1(l_mat, l_mat), eps)
    return float(hsic_xy / np.sqrt(hsic_xx * hsic_yy))


def mutual_knn(x: Any, y: Any, k: int = 10) -> float:
    """Compute Mutual k-Nearest Neighbor alignment (Huh et al., ICML 2024)."""
    a = _l2_normalize(to_numpy(x))
    b = _l2_normalize(to_numpy(y))
    n = a.shape[0]
    if b.shape[0] != n or k >= n:
        raise ValueError("Matched sample count N > k required.")

    sim_a = a @ a.T
    sim_b = b @ b.T
    np.fill_diagonal(sim_a, -np.inf)
    np.fill_diagonal(sim_b, -np.inf)

    nn_a = np.argpartition(-sim_a, k, axis=1)[:, :k]
    nn_b = np.argpartition(-sim_b, k, axis=1)[:, :k]

    overlaps = [len(set(nn_a[i]).intersection(nn_b[i])) / float(k) for i in range(n)]
    return float(np.mean(overlaps))


def procrustes_oos_r2(x: Any, y: Any, train_frac: float = 0.7, eps: float = 1e-12) -> float:
    """Out-of-sample R^2 under orthogonal Procrustes rotation (tests Platonic Theorem).

    Fits orthogonal rotation R minimizing ||X_tr R - Y_tr||_F (when dims match; zero-pads
    the smaller dimension otherwise) and scores R^2 on the held-out split.
    """
    a = to_numpy(x)
    b = to_numpy(y)
    n = a.shape[0]
    if b.shape[0] != n or n < 10:
        raise ValueError("Matched N >= 10 samples required.")

    d_max = max(a.shape[1], b.shape[1])
    if a.shape[1] < d_max:
        a = np.pad(a, ((0, 0), (0, d_max - a.shape[1])))
    if b.shape[1] < d_max:
        b = np.pad(b, ((0, 0), (0, d_max - b.shape[1])))

    split = int(n * train_frac)
    a_tr, a_te = a[:split], a[split:]
    b_tr, b_te = b[:split], b[split:]

    a_mean, b_mean = a_tr.mean(axis=0, keepdims=True), b_tr.mean(axis=0, keepdims=True)
    a_tr_c, a_te_c = a_tr - a_mean, a_te - a_mean
    b_tr_c, b_te_c = b_tr - b_mean, b_te - b_mean

    u, _, vt = np.linalg.svd(a_tr_c.T @ b_tr_c, full_matrices=False)
    rot = u @ vt
    pred_te = a_te_c @ rot

    ss_res = float(np.sum((pred_te - b_te_c) ** 2))
    ss_tot = float(np.sum(b_te_c**2))
    return 1.0 - ss_res / max(ss_tot, eps)


# ---------------------------------------------------------------------------
# 6. Rollout Drift & Quantization Drift Diagnostics
# ---------------------------------------------------------------------------


def rollout_drift_curve(z_rollout: Any, z_gold: Any) -> dict[str, list[float] | float]:
    """Compute open-loop latent rollout MSE and cosine decay across horizons H=1..T.

    Args:
        z_rollout: Rolled-out latent states of shape (N, T, d).
        z_gold: Ground-truth encoder latent states of shape (N, T, d).
    """
    r = to_numpy(z_rollout)
    g = to_numpy(z_gold)
    if r.ndim != 3 or r.shape != g.shape:
        raise ValueError(f"Expected matched 3D arrays (N, T, d), got {r.shape} and {g.shape}")

    t_steps = r.shape[1]
    mse_h = [float(np.mean(np.sum((r[:, h, :] - g[:, h, :]) ** 2, axis=-1))) for h in range(t_steps)]
    r_n = _l2_normalize(r)
    g_n = _l2_normalize(g)
    cos_h = [float(np.mean(np.sum(r_n[:, h, :] * g_n[:, h, :], axis=-1))) for h in range(t_steps)]

    # Horizon half-life on cosine similarity relative to step 0
    base = cos_h[0]
    half_life = float(t_steps)
    for h, c_val in enumerate(cos_h):
        if base > 0 and c_val < 0.5 * base:
            half_life = float(h)
            break

    return {
        "mse_by_horizon": mse_h,
        "cos_by_horizon": cos_h,
        "cos_half_life": half_life,
    }


def semigroup_defect(z_direct: Any, z_composed: Any) -> float:
    """Semigroup composability defect ||P_{d1+d2}(z) - P_{d2}(P_{d1}(z))||_2^2 (SG-JEPA)."""
    d = to_numpy(z_direct)
    c = to_numpy(z_composed)
    return float(np.mean(np.sum((d - c) ** 2, axis=-1)))


def quantization_representation_drift(z_fp: Any, z_quant: Any, eps: float = 1e-12) -> dict[str, float]:
    """Measure latent space distortion caused by weight/KV quantization (BF16 -> FP8/INT4)."""
    fp = to_numpy(z_fp)
    q = to_numpy(z_quant)
    if fp.shape != q.shape:
        raise ValueError(f"Shape mismatch: {fp.shape} vs {q.shape}")
    rel_l2 = float(
        np.mean(
            np.linalg.norm(fp - q, axis=-1) / np.maximum(np.linalg.norm(fp, axis=-1), eps)
        )
    )
    cos_sim = float(np.mean(np.sum(_l2_normalize(fp) * _l2_normalize(q), axis=-1)))
    rank_fp = rankme_and_entropy(fp)["rankme"]
    rank_q = rankme_and_entropy(q)["rankme"]
    return {
        "rel_l2_drift": rel_l2,
        "mean_cosine_preservation": cos_sim,
        "rankme_delta": rank_q - rank_fp,
        "rankme_ratio_q_over_fp": rank_q / max(rank_fp, eps),
    }


def backbone_projector_rank_gap(h_backbone: Any, z_projector: Any, eps: float = 1e-12) -> dict[str, float]:
    """Detect backbone dimensional collapse hidden behind a healthy projector (lambda-JEPA, 2609.35288)."""
    rm_b = rankme_and_entropy(h_backbone)
    rm_p = rankme_and_entropy(z_projector)
    return {
        "backbone_rankme_ratio": rm_b["rankme_ratio"],
        "projector_rankme_ratio": rm_p["rankme_ratio"],
        "backbone_over_projector_ratio": rm_b["rankme_ratio"] / max(rm_p["rankme_ratio"], eps),
    }


def sadl_supply_demand_diagnostics(
    h_encoder: Any,
    z_projector: Any,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Track SADL Demand-Supply Geometry diagnostics (Sun et al., arXiv:2611.21596).

    At initialization, sample-to-sample variance carries only ~0.01% of encoder energy,
    and BatchNorm projectors strip the dominant shared mean, hiding encoder collapse.
    Tracks:
      - encoder_sample_energy_ratio: Tr(Cov(H)) / E[||H||^2] in [0, 1] (supply excitation).
      - projector_sample_energy_ratio: Tr(Cov(Z)) / E[||Z||^2] in [0, 1] (downstream demand).
      - sadl_log_hinge_deficit: [log((q + eps) / (k + eps))]_+^2 (zero when supply >= demand).
    """
    h = to_numpy(h_encoder)
    z = to_numpy(z_projector)
    if h.ndim != 2 or z.ndim != 2 or h.shape[0] != z.shape[0]:
        raise ValueError(f"Expected 2D matrices with matched batch N, got {h.shape} and {z.shape}")

    def _sample_energy_frac(x: np.ndarray) -> float:
        total_e = float(np.mean(np.sum(x**2, axis=-1)))
        xc = x - x.mean(axis=0, keepdims=True)
        var_e = float(np.mean(np.sum(xc**2, axis=-1)))
        return var_e / max(total_e, eps)

    supply_k = _sample_energy_frac(h)
    demand_q = _sample_energy_frac(z)
    log_ratio = float(np.log((demand_q + eps) / (supply_k + eps)))
    hinge_deficit = float(max(0.0, log_ratio) ** 2)

    return {
        "encoder_sample_energy_ratio": supply_k,
        "projector_sample_energy_ratio": demand_q,
        "sadl_log_hinge_deficit": hinge_deficit,
    }


def energy_score(z_samples: Any, z_target: Any, beta: float = 1.0) -> dict[str, float]:
    """Strictly proper Energy Score for evaluating distributional/stochastic JEPA predictors.

    S(P, y) = E[||X - y||^beta] - 0.5 * E[||X - X'||^beta]
    Lower is better; penalizes both inaccuracy and collapsed sample diversity.
    Used in CALM (arXiv:2510.27688) and directly evaluates Flow/MoP/VQ-z JEPA heads.

    Args:
        z_samples: M predicted samples per context, shape (N, M, d) with M >= 2.
        z_target: Ground-truth target embeddings, shape (N, d).
    """
    samples = to_numpy(z_samples)
    target = to_numpy(z_target)
    if samples.ndim != 3 or target.ndim != 2:
        raise ValueError(f"Expected z_samples (N, M, d) and z_target (N, d), got {samples.shape}, {target.shape}")
    n, m, d = samples.shape
    if target.shape != (n, d) or m < 2:
        raise ValueError("Incompatible shapes or M < 2 samples.")

    # Fidelity term: mean_m ||x_m - y||^beta
    fidelity = float(np.mean(np.linalg.norm(samples - target[:, None, :], axis=-1) ** beta))

    # Diversity term: mean_{i != j} ||x_i - x_j||^beta
    diff = samples[:, :, None, :] - samples[:, None, :, :]  # (N, M, M, d)
    dists = np.linalg.norm(diff, axis=-1) ** beta  # (N, M, M)
    mask = ~np.eye(m, dtype=bool)
    diversity = float(np.mean(dists[:, mask]))

    return {
        "energy_score": fidelity - 0.5 * diversity,
        "fidelity_term": fidelity,
        "sample_diversity": diversity,
    }


# ---------------------------------------------------------------------------
# 7. Unified Tier-0 Summary & Health Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HealthReport:
    metrics: dict[str, float]
    alerts: list[str]

    @property
    def healthy(self) -> bool:
        return len(self.alerts) == 0


def run_tier0_health_check(
    h_backbone: Any,
    z_pred: Any | None = None,
    z_target: Any | None = None,
    h_ctx: Any | None = None,
    seed: int = 0,
) -> HealthReport:
    """Run all cheap online Tier-0 diagnostics and flag hard collapse/pathology alerts."""
    m: dict[str, float] = {}
    alerts: list[str] = []

    rm = rankme_and_entropy(h_backbone)
    m.update({f"backbone_{k}": v for k, v in rm.items()})
    m["backbone_alpha_req"] = alpha_req(h_backbone)
    m["backbone_isoscore"] = isoscore(h_backbone)
    m["backbone_mean_rand_cos"] = mean_random_cosine(h_backbone, seed=seed)
    m["backbone_sigreg"] = sigreg_epps_pulley(h_backbone, seed=seed)

    if rm["rankme_ratio"] < 0.10:
        alerts.append(f"COLLAPSE: backbone_rankme_ratio={rm['rankme_ratio']:.3f} < 0.10")
    if m["backbone_alpha_req"] > 2.0:
        alerts.append(f"DIM_COLLAPSE: backbone_alpha_req={m['backbone_alpha_req']:.2f} > 2.0")
    if m["backbone_isoscore"] < 0.05:
        alerts.append(f"ANISOTROPY: backbone_isoscore={m['backbone_isoscore']:.3f} < 0.05")
    if m["backbone_mean_rand_cos"] > 0.5:
        alerts.append(f"NARROW_CONE: backbone_mean_rand_cos={m['backbone_mean_rand_cos']:.3f} > 0.5")

    if z_pred is not None and z_target is not None:
        au = alignment_and_uniformity(z_pred, z_target, seed=seed)
        m.update(au)
        rm_p = rankme_and_entropy(z_pred)
        rm_t = rankme_and_entropy(z_target)
        m["pred_rankme"] = rm_p["rankme"]
        m["pred_rankme_ratio"] = rm_p["rankme_ratio"]
        m["target_rankme"] = rm_t["rankme"]
        m["target_rankme_ratio"] = rm_t["rankme_ratio"]
        pred_over_tgt = rm_p["rankme"] / max(rm_t["rankme"], 1e-12)
        m["pred_over_target_rank_ratio"] = pred_over_tgt
        if rm_p["rankme"] < 2.0 or (rm_p["rankme_ratio"] < 0.10 and pred_over_tgt < 0.50):
            alerts.append(
                f"PRED_COLLAPSE: pred_rankme={rm_p['rankme']:.1f} (ratio={rm_p['rankme_ratio']:.3f}, pred/tgt={pred_over_tgt:.2f})"
            )
        if h_ctx is not None:
            gain = predictor_vs_identity_gain(h_ctx, z_pred, z_target)
            m["predictor_vs_identity_gain"] = gain
            if gain <= 0.0:
                alerts.append(f"DEAD_PREDICTOR: predictor_vs_identity_gain={gain:.3f} <= 0")

    return HealthReport(metrics=m, alerts=alerts)
