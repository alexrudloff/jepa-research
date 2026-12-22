"""Unit tests verifying that each Layer-0 JEPA diagnostic catches its target failure mode."""

import numpy as np

from evals.diagnostics import (
    alignment_and_uniformity,
    alpha_req,
    backbone_projector_rank_gap,
    centroid_blur_diagnostics,
    energy_score,
    isoscore,
    lidar,
    mean_random_cosine,
    mutual_knn,
    predictor_vs_identity_gain,
    procrustes_oos_r2,
    quantization_representation_drift,
    rankme_and_entropy,
    rollout_drift_curve,
    run_tier0_health_check,
    sadl_supply_demand_diagnostics,
    semigroup_defect,
    sigreg_epps_pulley,
    unbiased_linear_cka,
)


def test_isotropic_gaussian_passes_health_check():
    rng = np.random.default_rng(42)
    h = rng.standard_normal((1024, 32))
    report = run_tier0_health_check(h, seed=0)
    assert report.healthy, f"Unexpected alerts on isotropic Gaussian: {report.alerts}"
    assert report.metrics["backbone_rankme_ratio"] > 0.85
    assert report.metrics["backbone_isoscore"] > 0.7
    assert abs(report.metrics["backbone_mean_rand_cos"]) < 0.05
    assert report.metrics["backbone_sigreg"] < 0.05


def test_point_and_dimensional_collapse_detected():
    rng = np.random.default_rng(1)
    # 2 active dims out of 32
    low_rank = rng.standard_normal((512, 2)) @ rng.standard_normal((2, 32))
    report = run_tier0_health_check(low_rank, seed=0)
    assert not report.healthy
    assert any("COLLAPSE" in a for a in report.alerts)
    assert isoscore(low_rank) < 0.1


def test_narrow_cone_anisotropy_detected():
    rng = np.random.default_rng(2)
    base = np.ones((512, 32))
    noisy_cone = base + 0.05 * rng.standard_normal((512, 32))
    assert mean_random_cosine(noisy_cone) > 0.95
    report = run_tier0_health_check(noisy_cone, seed=0)
    assert any("NARROW_CONE" in a for a in report.alerts)


def test_lidar_separates_semantic_signal_from_isotropic_noise():
    rng = np.random.default_rng(3)
    c_num, q_num, d = 64, 6, 16
    # Pure noise: high RankMe, low LiDAR
    noise_views = rng.standard_normal((c_num, q_num, d))
    # Clustered semantic classes: high LiDAR
    centers = rng.standard_normal((c_num, 1, d)) * 5.0
    semantic_views = centers + 0.1 * rng.standard_normal((c_num, q_num, d))

    rm_noise = rankme_and_entropy(noise_views.reshape(-1, d))["rankme"]
    lidar_noise = lidar(noise_views)
    lidar_sem = lidar(semantic_views)

    assert rm_noise > 12.0
    assert lidar_sem > lidar_noise


def test_sigreg_distinguishes_gaussian_from_outliers():
    rng = np.random.default_rng(4)
    gauss = rng.standard_normal((1024, 32))
    clumped = np.sign(gauss) * 2.0  # bimodal non-Gaussian
    assert sigreg_epps_pulley(gauss, seed=0) < sigreg_epps_pulley(clumped, seed=0) * 0.2


def test_centroid_blur_caught_on_multimodal_continuations():
    rng = np.random.default_rng(5)
    m, k, d = 100, 8, 32
    # Valid completions spread cleanly on sphere around each context
    tgts = rng.standard_normal((m, k, d))
    tgts /= np.linalg.norm(tgts, axis=-1, keepdims=True)

    # Blurry MSE predictor outputs the conditional centroid
    blurry_pred = tgts.mean(axis=1)
    # Sharp branch-committing predictor picks one valid continuation
    sharp_pred = tgts[:, 0, :] + 0.02 * rng.standard_normal((m, d))

    blur = centroid_blur_diagnostics(blurry_pred, tgts)
    sharp = centroid_blur_diagnostics(sharp_pred, tgts)

    assert blur["norm_shrink"] < 0.6
    assert blur["centroid_bias"] < 0.1
    assert sharp["norm_shrink"] > 0.9
    assert sharp["centroid_bias"] > 5.0
    assert blur["alt_spread"] > 0.8


def test_platonic_alignment_recovers_orthogonal_rotation():
    rng = np.random.default_rng(6)
    x = rng.standard_normal((300, 16))
    q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    y = x @ q + 0.01 * rng.standard_normal((300, 16))

    assert unbiased_linear_cka(x, y) > 0.99
    assert mutual_knn(x, y, k=10) > 0.95
    assert procrustes_oos_r2(x, y) > 0.99


def test_rollout_drift_semigroup_and_quantization():
    rng = np.random.default_rng(7)
    n, t, d = 64, 10, 16
    gold = rng.standard_normal((n, t, d))
    # Progressively drifting rollout
    rollout = np.stack([gold[:, h, :] + (0.6 * h) * rng.standard_normal((n, d)) for h in range(t)], axis=1)
    curve = rollout_drift_curve(rollout, gold)
    assert curve["mse_by_horizon"][-1] > curve["mse_by_horizon"][0]
    assert curve["cos_half_life"] < t

    assert semigroup_defect(gold[:, 2, :], gold[:, 2, :]) == 0.0
    assert predictor_vs_identity_gain(gold[:, 0, :], gold[:, 1, :], gold[:, 1, :]) == 1.0

    au = alignment_and_uniformity(gold[:, 0, :], gold[:, 0, :])
    assert au["alignment"] < 1e-10

    # Quantization drift
    quant = np.round(gold[:, 0, :] * 4.0) / 4.0
    qdrift = quantization_representation_drift(gold[:, 0, :], quant)
    assert 0.0 < qdrift["rel_l2_drift"] < 0.2
    assert qdrift["mean_cosine_preservation"] > 0.98


def test_backbone_projector_rank_gap_and_energy_score():
    rng = np.random.default_rng(8)
    collapsed_backbone = rng.standard_normal((512, 2)) @ rng.standard_normal((2, 32))
    healthy_projector = rng.standard_normal((512, 32))
    gap = backbone_projector_rank_gap(collapsed_backbone, healthy_projector)
    assert gap["backbone_over_projector_ratio"] < 0.2

    # Proper scoring rule: calibrated distributional samples beat collapsed mean samples
    n, m, d = 128, 12, 16
    true_modes = rng.choice([-1.0, 1.0], size=(n, 1)) * np.ones((n, d)) / np.sqrt(d)
    target = true_modes + 0.05 * rng.standard_normal((n, d))

    # Calibrated bimodal samples covering both modes
    signs = rng.choice([-1.0, 1.0], size=(n, m, 1))
    good_samples = signs * np.ones((n, m, d)) / np.sqrt(d) + 0.05 * rng.standard_normal((n, m, d))
    # Collapsed centroid samples sitting near 0
    bad_samples = 0.01 * rng.standard_normal((n, m, d))

    es_good = energy_score(good_samples, target)
    es_bad = energy_score(bad_samples, target)
    assert es_good["energy_score"] < es_bad["energy_score"]
    assert es_good["sample_diversity"] > es_bad["sample_diversity"]


def test_sadl_catches_batchnorm_masked_encoder_collapse():
    rng = np.random.default_rng(9)
    # Encoder dominated by static mean (sample variation ~0.01% of energy, per arXiv:2611.21596)
    mean_vec = np.ones((1, 32)) * 10.0
    h_flat = mean_vec + 0.1 * rng.standard_normal((512, 32))
    # BatchNorm projector strips mean and rescales to unit variance
    z_bn = (h_flat - h_flat.mean(axis=0, keepdims=True)) / (h_flat.std(axis=0, keepdims=True) + 1e-8)

    sadl_bad = sadl_supply_demand_diagnostics(h_flat, z_bn)
    assert sadl_bad["encoder_sample_energy_ratio"] < 0.001
    assert sadl_bad["projector_sample_energy_ratio"] > 0.99
    assert sadl_bad["sadl_log_hinge_deficit"] > 30.0

    # Healthy zero-mean encoder meets projector demand -> deficit == 0
    h_ok = rng.standard_normal((512, 32))
    sadl_ok = sadl_supply_demand_diagnostics(h_ok, h_ok)
    assert sadl_ok["sadl_log_hinge_deficit"] == 0.0


