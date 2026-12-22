"""Differentiable PyTorch JEPA prediction losses and anti-collapse regularizers (2025-2026 SOTA).

Implements:
  - SIGReg (LeJEPA, Balestriero & LeCun, arXiv:2511.08544)
  - VISReg (Wu, Balestriero & Levine, arXiv:2606.02572) — variance floor + Sliced Wasserstein
  - SADL (Sun et al., arXiv:2611.21596) — zero-param one-sided encoder supply-demand hinge
  - SACReg (lambda-JEPA, Demirel et al., arXiv:2609.35288) — backbone spectral covariance balance
  - MoP-JEPA WTA (Song et al., arXiv:2607.05238) — K-head winner-take-all + load balancing
  - CALM Energy Score (Shao et al., arXiv:2510.27688) — strictly proper distributional loss
  - Flow-JEPA CFM (Huo et al., arXiv:2608.29029) — conditional flow matching velocity loss
  - Boundary-Aware Local Mid-Layer STP (fixing arXiv:2602.22617 global-linearity & last-layer bugs)
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Anti-Collapse & Backbone Geometry Regularizers
# ---------------------------------------------------------------------------


def sigreg_loss(
    z: torch.Tensor,
    num_slices: int = 128,
    num_points: int = 17,
    t_max: float = 3.0,
) -> torch.Tensor:
    """LeJEPA SIGReg: Sketched Isotropic Gaussian Regularization via Epps-Pulley test.

    O(N * M * K) linear in batch size N and dimension D; avoids O(D^2) covariance matrices.
    Ref: Balestriero & LeCun (2025), arXiv:2511.08544.
    """
    z = z.float()
    n, d = z.shape
    if n < 2:
        return z.new_zeros(())

    dirs = torch.randn((d, num_slices), device=z.device, dtype=z.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj = z @ dirs  # (N, M)

    t = torch.linspace(0.0, t_max, num_points, device=z.device, dtype=z.dtype)
    phi0 = torch.exp(-0.5 * t * t)
    dt = t_max / max(num_points - 1, 1)
    quad_w = torch.full_like(t, 2.0 * dt)
    quad_w[0] = dt
    quad_w[-1] = dt
    w = phi0 * quad_w  # Gaussian weight * trapezoidal weight

    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # (N, M, K)
    real_m = torch.cos(angles).mean(dim=0)  # (M, K)
    imag_m = torch.sin(angles).mean(dim=0)  # (M, K)
    sq_err = (real_m - phi0.view(1, -1)).pow(2) + imag_m.pow(2)
    return (sq_err @ w).mean()


def visreg_loss(
    z: torch.Tensor,
    num_slices: int = 128,
    var_target: float = 1.0,
    swd_weight: float = 0.5,
) -> torch.Tensor:
    """VISReg: Variance floor + 1D Sliced Wasserstein Distance to N(0, 1).

    Fixes SIGReg's vanishing ECF gradients near severe collapse and stays stable at small batches.
    Ref: Wu, Balestriero & Levine (2026), arXiv:2606.02572.
    """
    z = z.float()
    n, d = z.shape
    if n < 2:
        return z.new_zeros(())

    # Per-dimension hinge variance floor (prevents vanishing gradients near collapse)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(var_target - std).mean()

    # Sliced 1D Wasserstein-2 distance to standard normal quantiles
    dirs = torch.randn((d, num_slices), device=z.device, dtype=z.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj_sorted, _ = torch.sort(z @ dirs, dim=0)  # (N, M)

    # Exact standard normal quantiles via erfinv: Phi^{-1}((i + 0.5) / N)
    probs = (torch.arange(n, device=z.device, dtype=z.dtype) + 0.5) / float(n)
    quantiles = math.sqrt(2.0) * torch.erfinv(2.0 * probs - 1.0).unsqueeze(1)  # (N, 1)
    swd = F.mse_loss(proj_sorted, quantiles.expand_as(proj_sorted))

    return var_loss + swd_weight * swd


def sadl_loss(
    h_encoder: torch.Tensor,
    z_projector: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """SADL: One-sided Supply-And-Demand encoder hinge loss (Excitation + CCA Transmission).

    Measures downstream projector demand q (detached) vs upstream encoder supply
    k = min(k_exc, k_tr):
      - k_exc (Excitation): fraction of encoder energy carried by sample variation.
      - k_tr (Transmission): regularized canonical-correlation fraction of H variance
        reaching projector Z (stops projectors from collapsing H onto a low-rank slice).
    Activates ONLY when k < q so healthy encoders incur zero distortion.
    Ref: Sun et al. (Nov 2026), arXiv:2611.21596 (`zju3dv/SADL`).
    """
    h = h_encoder.float()
    z = z_projector.detach().float()
    n = h.shape[0]
    if n < 2:
        return h.new_zeros(())

    # 1. Supply Excitation k_exc: sample variance / total energy in encoder H
    h_total = (h * h).sum(dim=-1).mean()
    hc = h - h.mean(dim=0, keepdim=True)
    h_var = (hc * hc).sum(dim=-1).mean()
    k_exc = h_var / h_total.clamp_min(eps)

    # 2. Supply Transmission k_tr: regularized canonical correlation energy from H -> Z
    zc = z - z.mean(dim=0, keepdim=True)
    h_std = hc / (hc.norm(dim=0, keepdim=True) + 1e-4)
    z_std = zc / (zc.norm(dim=0, keepdim=True) + 1e-4)
    # Cross-correlation matrix C_hz = H_std^T Z_std; mean squared correlation tracks transmitted rank
    cross = h_std.T @ z_std  # (Dh, Dz)
    k_tr = (cross.pow(2).sum() / float(min(h.shape[1], z.shape[1]))).clamp(0.0, 1.0)

    supply_k = torch.minimum(k_exc, k_tr)

    # 3. Demand q: sample variance fraction at projector output (detached)
    z_total = (z * z).sum(dim=-1).mean()
    z_var = (zc * zc).sum(dim=-1).mean()
    demand_q = (z_var / z_total.clamp_min(eps)).clamp_min(0.5)

    deficit = F.relu(torch.log((demand_q + eps) / (supply_k + eps)))
    return deficit.pow(2)


def sacreg_loss(h_backbone: torch.Tensor, target_var: float = 1.0) -> torch.Tensor:
    """SACReg-style backbone covariance isotropy & off-diagonal decorrelation regularizer.

    Directly prevents pre-projector backbone dimensional collapse (lambda-JEPA, arXiv:2609.35288).
    """
    h = h_backbone.float()
    n, d = h.shape
    if n < 2:
        return h.new_zeros(())
    hc = h - h.mean(dim=0, keepdim=True)
    cov = (hc.T @ hc) / float(n)
    diag = torch.diagonal(cov)
    diag_loss = F.relu(target_var - torch.sqrt(diag + 1e-4)).mean()
    off_diag = cov - torch.diag(diag)
    off_loss = off_diag.pow(2).sum() / float(d)
    return diag_loss + 0.04 * off_loss


# ---------------------------------------------------------------------------
# 2. Distributional / Branching Text-JEPA Prediction Losses
# ---------------------------------------------------------------------------


def cosine_jepa_loss(z_pred: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    """1 - cosine similarity (shown in LLM-JEPA arXiv:2509.14252 to beat raw L2)."""
    p = F.normalize(z_pred.float(), dim=-1)
    t = F.normalize(z_target.detach().float(), dim=-1)
    return (1.0 - (p * t).sum(dim=-1)).mean()


def infonce_jepa_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    temp: float = 0.07,
    max_pairs: int = 512,
    symmetric: bool = True,
) -> torch.Tensor:
    """Contrastive InfoNCE / CPC-JEPA loss maximizing I(z_pred; z_target) with zero centroid blur.

    Unlike MSE/Flow, InfoNCE maximizes the log density ratio log p(future|ctx)/p(future), so it is
    mathematically immune to multimodal conditional-mean collapse, adds zero Gaussian sampling noise,
    and automatically enforces uniformity via in-batch negatives (VL-JEPA / CPC paradigm).
    """
    n = z_pred.shape[0]
    if n < 2:
        return z_pred.new_zeros(())
    if n > max_pairs:
        idx = torch.randperm(n, device=z_pred.device)[:max_pairs]
        z_pred = z_pred[idx]
        z_target = z_target[idx]
        n = max_pairs
    p = F.normalize(z_pred.float(), dim=-1)
    t = F.normalize(z_target.detach().float(), dim=-1)
    logits = (p @ t.T) / temp
    labels = torch.arange(n, device=p.device)
    loss = F.cross_entropy(logits, labels)
    if symmetric:
        loss = 0.5 * (loss + F.cross_entropy(logits.T, labels))
    return loss


def mse_jepa_loss(z_pred: torch.Tensor, z_target: torch.Tensor) -> torch.Tensor:
    """Deterministic MSE in normalized latent space (control expected to exhibit centroid blur)."""
    p = F.normalize(z_pred.float(), dim=-1)
    t = F.normalize(z_target.detach().float(), dim=-1)
    return F.mse_loss(p, t)


def mop_wta_loss(
    pred_heads: torch.Tensor,
    z_target: torch.Tensor,
    balance_weight: float = 0.05,
    temp: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """MoP-JEPA Winner-Take-All K-head prediction loss + head load balancing.

    Prevents conditional-mean centroid collapse by letting K specialized predictor heads cover
    multiple distinct valid continuations in a single forward pass.
    Ref: Song et al. (Jul 2026), arXiv:2607.05238.

    Args:
        pred_heads: (N, K, D) predicted hypotheses.
        z_target: (N, D) target chunk representation.
    Returns:
        (total_loss, best_pred (N, D))
    """
    pred_f = pred_heads.float()
    p = F.normalize(pred_f, dim=-1)
    t = F.normalize(z_target.detach().float(), dim=-1).unsqueeze(1)  # (N, 1, D)
    # Cosine distance per head: (N, K)
    dists = 1.0 - (p * t).sum(dim=-1)
    min_dist, winner_idx = dists.min(dim=-1)  # (N,)
    wta_loss = min_dist.mean()

    # Soft assignment load-balancing penalty (maximizes entropy across K heads so none die)
    soft_assign = F.softmax(-dists / temp, dim=-1).mean(dim=0)  # (K,)
    k_heads = pred_heads.shape[1]
    uniform = 1.0 / float(k_heads)
    balance_loss = ((soft_assign - uniform) ** 2).sum() * float(k_heads)

    # Use gather in fp32 (MPS bfloat16 fancy-indexing backward bug safe!)
    idx = winner_idx.view(-1, 1, 1).expand(-1, 1, pred_f.shape[-1])
    best_pred = torch.gather(pred_f, dim=1, index=idx).squeeze(1)
    return wta_loss + balance_weight * balance_loss, best_pred


def energy_score_loss(
    z_samples: torch.Tensor,
    z_target: torch.Tensor,
    beta: float = 1.0,
) -> torch.Tensor:
    """CALM Energy Score strictly proper distributional loss (likelihood-free).

    S(P, y) = E[||X - y||^beta] - 0.5 * E[||X - X'||^beta]
    Rewarding both proximity to target and calibrated sample spread across valid branches.
    Ref: Shao et al. (Oct 2025), arXiv:2510.27688.

    Args:
        z_samples: (N, M, D) M stochastic samples drawn per context (M >= 2).
        z_target: (N, D) ground-truth target representation.
    """
    s = F.normalize(z_samples.float(), dim=-1)
    t = F.normalize(z_target.detach().float(), dim=-1).unsqueeze(1)  # (N, 1, D)
    m = s.shape[1]
    # Add small eps inside norm for smooth gradient at 0
    fidelity = torch.sqrt(((s - t) ** 2).sum(dim=-1) + 1e-6).pow(beta).mean()

    diff = s.unsqueeze(2) - s.unsqueeze(1)  # (N, M, M, D)
    pair_dist = torch.sqrt((diff**2).sum(dim=-1) + 1e-6).pow(beta)  # (N, M, M)
    eye = torch.eye(m, device=s.device, dtype=torch.bool).unsqueeze(0)
    diversity = pair_dist.masked_select(~eye).mean()
    return fidelity - 0.5 * diversity


def flow_matching_loss(
    velocity_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    cond: torch.Tensor,
    z_target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Conditional Flow Matching (CFM) loss in unit-variance-scaled JEPA latent space.

    Scales unit-sphere target by sqrt(D) so E[x1_i^2] == 1.0 == E[x0_i^2] (exact 1:1 SNR!).
    Without sqrt(D) scaling, x1 has variance 1/D vs x0 variance 1.0, drowning signal in noise.
    Transports x_0 ~ N(0, I) to x_1 along linear path x_t = (1 - t) x_0 + t x_1 with v* = x_1 - x_0.
    Ref: Flow-JEPA (arXiv:2608.29029).
    """
    d = float(z_target.shape[-1])
    x1 = F.normalize(z_target.detach().float(), dim=-1) * math.sqrt(d)
    x0 = torch.randn_like(x1)
    t = torch.rand((x1.shape[0], 1), device=x1.device, dtype=x1.dtype)
    xt = (1.0 - t) * x0 + t * x1
    v_target = x1 - x0
    v_pred = velocity_fn(xt, t, cond.float())
    loss = F.mse_loss(v_pred, v_target)
    # 1-step Euler estimate for diagnostic tracking
    z_est = xt + (1.0 - t) * v_pred
    return loss, z_est


def local_stp_loss(
    h_mid: torch.Tensor,
    window: int = 8,
    num_triplets: int = 32,
) -> torch.Tensor:
    """Boundary-aware LOCAL mid-layer Semantic Tube Prediction (STP).

    Fixes arXiv:2602.22617's two critiques:
      1. Applied at mid-layer (never fighting lm_head at final layer).
      2. Strictly local spans (t - s <= window) so unrelated distant clauses aren't straightened.
    """
    b, seq_len, d = h_mid.shape
    if seq_len < 3:
        return h_mid.new_zeros(())
    max_span = min(window, seq_len - 1)
    if max_span < 2:
        return h_mid.new_zeros(())

    h = F.normalize(h_mid.float(), dim=-1)
    # Sample local triplets s < r < t with t - s <= max_span
    s_idx = torch.randint(0, seq_len - max_span, (num_triplets,), device=h.device)
    span = torch.randint(2, max_span + 1, (num_triplets,), device=h.device)
    t_idx = s_idx + span
    # Midpoint alpha in (0, 1)
    offset = (torch.rand((num_triplets,), device=h.device) * (span.float() - 1.0)).long().clamp_min(1)
    r_idx = torch.minimum(s_idx + offset, t_idx - 1)
    alpha = ((r_idx - s_idx).float() / span.float()).view(1, num_triplets, 1)

    hs = h[:, s_idx, :]  # (B, T, D)
    hr = h[:, r_idx, :]
    ht = h[:, t_idx, :]
    interp = (1.0 - alpha) * hs + alpha * ht
    return F.mse_loss(hr, interp.detach())
