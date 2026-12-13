# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn import preprocessing
import standins

import lazy
from lazy import grid as grid_lib
from lazy import metrics

GRID = np.linspace(0.0, 2.0, 401)


def _gaussian_grid_pdfs(centres, sigma):
    return stats.norm.pdf(GRID[None, :], loc=centres[:, None], scale=sigma)


def test_point_metrics_match_challenge_definitions():
    rng = np.random.default_rng(1)
    y_true = rng.uniform(0.1, 1.5, 20000)
    ez = rng.normal(0.01, 0.02, y_true.size)
    ez[:400] = 0.5  # gross outliers
    y_pred = y_true + ez * (1 + y_true)
    result = metrics.point_metrics(y_true, y_pred, scale="1+y")
    assert result.bias == pytest.approx(0.01, abs=1e-3)
    assert result.sigma_mad == pytest.approx(0.02, abs=2e-3)
    assert result.sigma_iqr == pytest.approx(0.02, abs=2e-3)
    assert result.outlier_threshold == pytest.approx(
        max(0.06, 3 * result.sigma_iqr)
    )
    # injected outliers plus the N(0.01, 0.02) tail beyond |ez| > 0.06
    tail = stats.norm.sf((0.06 - 0.01) / 0.02) + stats.norm.cdf(
        (-0.06 - 0.01) / 0.02
    )
    assert result.outlier_rate == pytest.approx(0.02 + 0.98 * tail, abs=3e-3)
    assert result.outlier_rate_015 == pytest.approx(0.02, abs=1e-3)


def test_outlier_threshold_has_006_floor():
    y_true = np.linspace(0.2, 1.0, 1000)
    y_pred = y_true * (1 + 1e-4 * np.sign(np.sin(np.arange(1000))))
    assert metrics.point_metrics(y_true, y_pred).outlier_threshold == 0.06


def test_normalization_and_point_estimates():
    centres = np.array([0.3, 0.9, 1.5])
    _, density = metrics.normalize_grid_pdfs(
        GRID, 5.0 * _gaussian_grid_pdfs(centres, 0.05)
    )
    np.testing.assert_allclose(
        np.trapezoid(density, GRID, axis=1), 1.0, atol=1e-10
    )
    estimates = metrics.grid_point_estimates(GRID, density)
    for key in ("mode", "peak_mean", "mean", "median"):
        np.testing.assert_allclose(estimates[key], centres, atol=0.006)


def test_calibrated_gaussians_give_uniform_pit_and_correct_cde_loss():
    rng = np.random.default_rng(2)
    sigma = 0.05
    centres = rng.uniform(0.4, 1.6, 20000)
    y_true = rng.normal(centres, sigma)
    pdfs = _gaussian_grid_pdfs(centres, sigma)
    scores, pit = metrics.pdf_metrics(y_true, GRID, pdfs)
    assert scores.pit_ks < 0.012
    assert scores.pit_ks_pvalue > 0.01
    assert scores.pit_rmse < 0.01
    assert scores.pit_kl < 0.005
    assert abs(scores.pit_cvm) < 0.5
    assert scores.pit_ad1 < 3.0 and scores.pit_ad2 < 5.0
    # E[int p^2] - 2 E[p(y_true)] for the true Gaussian model:
    expected = 1 / (2 * np.sqrt(np.pi) * sigma) - 2 / (
        2 * np.sqrt(np.pi) * sigma
    )
    assert scores.cde_loss == pytest.approx(expected, rel=0.02)
    assert np.all((pit >= 0) & (pit <= 1))


def test_cde_loss_prefers_correct_width():
    rng = np.random.default_rng(3)
    centres = rng.uniform(0.4, 1.6, 5000)
    y_true = rng.normal(centres, 0.05)
    right = metrics.cde_loss(y_true, GRID, _gaussian_grid_pdfs(centres, 0.05))
    too_wide = metrics.cde_loss(y_true, GRID, _gaussian_grid_pdfs(centres, 0.2))
    too_narrow = metrics.cde_loss(
        y_true, GRID, _gaussian_grid_pdfs(centres, 0.01)
    )
    assert right < too_wide and right < too_narrow


def test_anderson_darling_is_small_for_uniform_and_large_for_skewed():
    rng = np.random.default_rng(4)
    uniform = rng.uniform(size=20000)
    skewed = rng.beta(2.0, 5.0, size=20000)
    for cut in metrics.AD_CUTS:
        assert metrics.anderson_darling_dc1(uniform, *cut) < 3.0
        assert metrics.anderson_darling_dc1(skewed, *cut) > 100.0


def test_z_weight_ignores_a_secondary_peak():
    """z_WEIGHT averages only over the main peak.

    So a far secondary peak that drags the full-PDF mean must leave it alone.
    """
    grid = GRID
    main = stats.norm.pdf(grid, 0.5, 0.03)
    secondary = 0.3 * stats.norm.pdf(grid, 1.6, 0.03)
    _, dens = metrics.normalize_grid_pdfs(grid, (main + secondary)[None, :])
    est = metrics.grid_point_estimates(grid, dens)
    assert est["peak_mean"][0] == pytest.approx(0.5, abs=0.01)
    assert est["mean"][0] > 0.7  # the secondary peak moves the mean


def test_cde_loss_uses_the_nearest_grid_point():
    """DC1 and Cal-PIT read the density at the nearest grid point.

    That is the exact bin value for a piecewise-constant density.
    """
    grid = np.array([0.0, 1.0, 2.0])
    pdfs = np.array([[0.0, 1.0, 0.0]])
    pdfs = metrics.normalize_grid_pdfs(grid, pdfs)[1]
    # 0.6 is nearest to grid point 1.0, so the likelihood is that bin's density
    at_truth = (
        np.trapezoid(pdfs[0] ** 2, grid)
        - metrics.cde_loss(np.array([0.6]), grid, pdfs)
    ) / 2
    assert at_truth == pytest.approx(pdfs[0, 1])


def test_a_non_finite_truth_is_refused_rather_than_scored():
    """A NaN truth used to match the last grid point and score finitely."""
    centers = np.linspace(0.005, 1.995, 200)
    pdfs = np.ones((2, 200))
    with pytest.raises(ValueError, match="non-finite"):
        metrics.cde_loss(np.array([0.5, np.nan]), centers, pdfs)


def _histogram_case():
    edges = np.concatenate([[0.0], np.cumsum(np.geomspace(0.002, 0.2, 40))])
    grid = grid_lib.Grid.from_edges(edges, normalization="histogram")
    rng = np.random.default_rng(3)
    pdfs = rng.gamma(2.0, size=(25, grid.n_bins))
    y_true = rng.uniform(grid.y_min, grid.y_max, 25)
    return grid, pdfs, y_true


def test_a_trapezoid_grid_scores_like_its_centres():
    grid = grid_lib.Grid.linear(0.0, 2.0, 100, normalization="trapezoid")
    rng = np.random.default_rng(4)
    pdfs = rng.gamma(2.0, size=(10, 100))
    y_true = rng.uniform(0.0, 2.0, 10)
    assert metrics.cde_loss(y_true, grid, pdfs) == metrics.cde_loss(
        y_true, grid.centers, pdfs
    )


def test_point_metrics_leave_residuals_unscaled_by_default():
    y_true = np.array([0.0, 1.0, 3.0, 10.0])
    y_pred = np.array([0.1, 1.2, 3.1, 14.0])
    plain = metrics.point_metrics(y_true, y_pred)
    assert plain == metrics.point_metrics(y_true, y_pred, scale="none")
    scaled = metrics.point_metrics(y_true, y_pred, scale="1+y")
    assert scaled.scale == "1+y"
    assert scaled.bias == np.median((y_pred - y_true) / (1 + y_true))
    assert plain.scale == "none"
    residual = y_pred - y_true
    assert plain.bias == np.median(residual)
    assert plain.outlier_rate_015 == np.mean(np.abs(residual) > 0.15)
    assert plain.median_abs_error == np.median(np.abs(residual))
    with pytest.raises(ValueError, match="scale must be one of"):
        metrics.point_metrics(y_true, y_pred, scale="log")


def test_the_summary_table_records_the_residual_scale():
    grid, pdfs, y_true = _histogram_case()
    table = metrics.summarize(y_true, grid, pdfs, scale="1+y", point="mode")
    assert table.columns[:2].tolist() == ["point_estimate", "scale"]
    assert table["scale"].iloc[0] == "1+y"
    plain = metrics.summarize(y_true, grid, pdfs, point="mode")
    assert plain["scale"].iloc[0] == "none"
    y_pred = metrics.grid_point_estimates(grid, pdfs)["mode"]
    assert plain["bias"].iloc[0] == np.median(y_pred - y_true)
    pdf_columns = ["cde_loss", "pit_ks", "pit_ad1"]
    pd.testing.assert_frame_equal(plain[pdf_columns], table[pdf_columns])


FINE_GRID = np.linspace(0.0, 2.0, 4001)


def _gaussian_crps(y_true, mean, sigma):
    z = (y_true - mean) / sigma
    return sigma * (
        z * (2 * stats.norm.cdf(z) - 1)
        + 2 * stats.norm.pdf(z)
        - 1 / np.sqrt(np.pi)
    )


def test_crps_of_a_gaussian_matches_the_closed_form():
    rng = np.random.default_rng(5)
    sigma = 0.05
    centres = rng.uniform(0.5, 1.5, 200)
    y_true = centres + rng.normal(0.0, 2.0 * sigma, centres.size)
    pdfs = stats.norm.pdf(FINE_GRID[None, :], loc=centres[:, None], scale=sigma)
    expected = _gaussian_crps(y_true, centres, sigma)
    np.testing.assert_allclose(
        metrics.per_object_crps(y_true, FINE_GRID, pdfs),
        expected,
        rtol=1e-5,
        atol=1e-7,
    )
    assert metrics.crps(y_true, FINE_GRID, pdfs) == pytest.approx(
        expected.mean(), rel=1e-5
    )


def test_crps_of_a_point_mass_is_the_absolute_error():
    # All mass in one histogram bin of width 1e-6 at 1.0.
    edges = np.array([0.0, 1.0, 1.0 + 1e-6, 2.0])
    grid = grid_lib.Grid.from_edges(edges, normalization="histogram")
    pdfs = np.array([[0.0, 1.0, 0.0]] * 3)
    y_true = np.array([0.25, 1.75, 3.0])
    np.testing.assert_allclose(
        metrics.per_object_crps(y_true, grid, pdfs),
        np.abs(y_true - 1.0),
        atol=1e-6,
    )


def test_crps_is_exact_on_a_histogram_grid():
    # U(0, 3) as two unequal bins: the CDF is linear, and the CRPS at t is
    # ((t - a)^3 + (b - t)^3) / (3 L^2) inside, plus the distance outside.
    grid = grid_lib.Grid.from_edges([0.0, 1.0, 3.0], normalization="histogram")
    y_true = np.array([0.5, 2.2, -1.0, 4.0])
    inside = np.clip(y_true, 0.0, 3.0)
    expected = (inside**3 + (3.0 - inside) ** 3) / 27.0 + np.abs(
        y_true - inside
    )
    np.testing.assert_allclose(
        metrics.per_object_crps(y_true, grid, np.ones((4, 2))),
        expected,
        rtol=1e-14,
    )


def test_crps_on_a_random_histogram_matches_brute_force():
    grid, pdfs, y_true = _histogram_case()
    y_true[:3] = [-0.5, grid.y_max + 0.3, grid.edges[7]]
    density = grid.normalize(pdfs)
    cdf_at_edges = np.column_stack(
        (np.zeros(len(density)), np.cumsum(density * grid.widths, axis=1))
    )
    expected = []
    for row, truth in zip(cdf_at_edges, y_true):
        # Midpoint sums on a fine grid holding the step and every kink.
        fine = np.union1d(
            np.linspace(-1.0, grid.y_max + 1.0, 200001),
            np.append(grid.edges, truth),
        )
        middles = 0.5 * (fine[1:] + fine[:-1])
        cdf = np.interp(middles, grid.edges, row, left=0.0, right=1.0)
        step = (middles >= truth).astype(float)
        expected.append(np.sum((cdf - step) ** 2 * np.diff(fine)))
    np.testing.assert_allclose(
        metrics.per_object_crps(y_true, grid, pdfs), expected, rtol=1e-8
    )


def test_crps_prefers_the_correct_width():
    rng = np.random.default_rng(6)
    centres = rng.uniform(0.4, 1.6, 5000)
    y_true = rng.normal(centres, 0.05)
    right = metrics.crps(y_true, GRID, _gaussian_grid_pdfs(centres, 0.05))
    for sigma in (0.01, 0.2):
        wrong = metrics.crps(y_true, GRID, _gaussian_grid_pdfs(centres, sigma))
        assert right < wrong


def test_nll_of_a_gaussian_is_minus_its_log_density():
    sigma = 0.05
    centres = np.array([0.5, 1.0, 1.4])
    # Truths on grid points, where the nearest-point density is exact.
    y_true = FINE_GRID[[1100, 2050, 3100]]
    pdfs = stats.norm.pdf(FINE_GRID[None, :], loc=centres[:, None], scale=sigma)
    expected = -stats.norm.logpdf(y_true, centres, sigma)
    np.testing.assert_allclose(
        metrics.per_object_nll(y_true, FINE_GRID, pdfs), expected, rtol=1e-9
    )
    assert metrics.nll(y_true, FINE_GRID, pdfs) == pytest.approx(
        expected.mean(), rel=1e-9
    )


def test_nll_reads_the_density_the_cde_loss_reads():
    grid, pdfs, y_true = _histogram_case()
    _, _, at_truth, _ = metrics.evaluate_grid_at_truth(y_true, grid, pdfs)
    np.testing.assert_allclose(
        metrics.per_object_nll(y_true, grid, pdfs), -np.log(at_truth)
    )


def test_nll_clips_a_zero_density_at_the_floor():
    grid = grid_lib.Grid.linear(0.0, 2.0, 100, normalization="histogram")
    pdfs = np.ones((2, 100))
    y_true = np.array([1.0, 5.0])  # The second lies off the grid.
    scores = metrics.per_object_nll(y_true, grid, pdfs)
    assert scores[0] == pytest.approx(np.log(2.0))
    assert scores[1] == pytest.approx(-np.log(metrics.NLL_DENSITY_FLOOR))
    assert np.isfinite(metrics.nll(y_true, grid, pdfs))
    assert metrics.per_object_nll(y_true, grid, pdfs, floor=1e-3)[
        1
    ] == pytest.approx(-np.log(1e-3))
    with pytest.raises(ValueError, match="floor must be positive"):
        metrics.nll(y_true, grid, pdfs, floor=0.0)


def test_pinball_loss_matches_a_hand_computation():
    y_true = np.array([1.0, 2.0])
    quantiles = np.array([[0.5, 1.5], [2.5, 3.0]])
    levels = np.array([0.1, 0.9])
    # Residuals y - q: [[0.5, -0.5], [-0.5, -1.0]].
    # Losses: [[0.1 * 0.5, 0.1 * 0.5], [0.9 * 0.5, 0.1 * 1.0]].
    expected = (0.05 + 0.05 + 0.45 + 0.1) / 4
    assert metrics.pinball_loss(y_true, quantiles, levels) == pytest.approx(
        expected
    )
    # One level, as a 1-D array of quantiles and a scalar level.
    assert metrics.pinball_loss(y_true, quantiles[:, 0], 0.1) == pytest.approx(
        (0.05 + 0.45) / 2
    )
    assert metrics.pinball_loss(
        y_true, quantiles[:, 0], [0.1]
    ) == metrics.pinball_loss(y_true, quantiles[:, :1], [0.1])
    # At the median it is half the absolute error.
    assert metrics.pinball_loss(y_true, quantiles[:, 1], 0.5) == pytest.approx(
        0.5 * np.mean(np.abs(y_true - quantiles[:, 1]))
    )


def test_pinball_loss_is_minimised_at_the_true_quantile():
    rng = np.random.default_rng(7)
    y_true = rng.normal(0.0, 1.0, 200000)
    for tau in (0.1, 0.5, 0.84):
        true_quantile = stats.norm.ppf(tau)
        shifts = np.linspace(-0.5, 0.5, 21)
        losses = [
            metrics.pinball_loss(
                y_true, np.full(y_true.size, true_quantile + shift), tau
            )
            for shift in shifts
        ]
        assert abs(shifts[np.argmin(losses)]) < 0.06


def test_twice_the_mean_pinball_loss_over_levels_is_the_crps():
    sigma = 0.05
    centres = np.array([0.6, 1.0, 1.3])
    y_true = np.array([0.65, 0.9, 1.3])
    levels = (np.arange(20000) + 0.5) / 20000
    quantiles = stats.norm.ppf(
        levels[None, :], loc=centres[:, None], scale=sigma
    )
    pdfs = stats.norm.pdf(FINE_GRID[None, :], loc=centres[:, None], scale=sigma)
    assert 2 * metrics.pinball_loss(y_true, quantiles, levels) == pytest.approx(
        metrics.crps(y_true, FINE_GRID, pdfs), rel=1e-4
    )


def test_pinball_loss_validates_its_inputs():
    y_true = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="one column per level"):
        metrics.pinball_loss(y_true, np.zeros((2, 3)), [0.1, 0.9])
    with pytest.raises(ValueError, match="one row per truth"):
        metrics.pinball_loss(y_true, np.zeros((3, 2)), [0.1, 0.9])
    with pytest.raises(ValueError, match="within"):
        metrics.pinball_loss(y_true, np.zeros((2, 1)), [1.5])
    with pytest.raises(ValueError, match="non-finite"):
        metrics.pinball_loss(y_true, np.array([0.0, np.nan]), 0.5)
    with pytest.raises(ValueError, match="1D"):
        metrics.pinball_loss(np.zeros((2, 1)), np.zeros((2, 1)), [0.5])


def test_crps_and_nll_validate_their_inputs():
    pdfs = np.ones((2, GRID.size))
    with pytest.raises(ValueError, match="one value per PDF"):
        metrics.crps(np.array([0.5]), GRID, pdfs)
    with pytest.raises(ValueError, match="non-finite"):
        metrics.nll(np.array([0.5, np.inf]), GRID, pdfs)
    with pytest.raises(ValueError, match="shape"):
        metrics.crps(np.array([0.5, 1.0]), GRID, pdfs[:, :-1])


@pytest.mark.parametrize("histogram", [False, True])
def test_per_object_metrics_equals_the_three_functions_to_the_bit(histogram):
    grid, pdfs, y_true = _histogram_case()
    # Two truths off the grid, where the density and PIT are clipped.
    y_true[:2] = grid.y_min - 1.0, grid.y_max + 1.0
    if not histogram:
        grid = grid.centers
    cde_terms, pit = metrics.per_object_scores(y_true, grid, pdfs)
    expected = (
        cde_terms,
        pit,
        metrics.per_object_crps(y_true, grid, pdfs),
        metrics.per_object_nll(y_true, grid, pdfs, floor=1e-3),
    )
    got = metrics.per_object_metrics(y_true, grid, pdfs, floor=1e-3)
    for value, reference in zip(got, expected, strict=True):
        np.testing.assert_array_equal(value, reference)


def test_the_summary_table_adds_crps_and_nll():
    grid, pdfs, y_true = _histogram_case()
    table = metrics.summarize(y_true, grid, pdfs, point="mode")
    assert table.columns[-2:].tolist() == ["crps", "nll"]
    assert table["crps"].iloc[0] == metrics.crps(y_true, grid, pdfs)
    assert table["nll"].iloc[0] == metrics.nll(y_true, grid, pdfs)
    scores, _ = metrics.pdf_metrics(y_true, grid, pdfs)
    assert scores.crps == table["crps"].iloc[0]
    assert scores.nll == table["nll"].iloc[0]
    y_pred = metrics.grid_point_estimates(grid, pdfs)["mode"]
    cde_terms, pit = metrics.per_object_scores(y_true, grid, pdfs)
    pd.testing.assert_frame_equal(
        metrics.summarize_scores(
            y_true,
            y_pred,
            cde_terms,
            pit,
            crps_terms=metrics.per_object_crps(y_true, grid, pdfs),
            nll_terms=metrics.per_object_nll(y_true, grid, pdfs),
        ),
        table,
    )
    # Without the per-object terms the columns are there, as NaN.
    partial = metrics.summarize_scores(y_true, y_pred, cde_terms, pit)
    assert partial.columns.tolist() == table.columns.tolist()
    assert partial[["crps", "nll"]].isna().all(axis=None)
    with pytest.raises(ValueError, match="one value per object"):
        metrics.summarize_scores(
            y_true, y_pred, cde_terms, pit, crps_terms=np.zeros(3)
        )


@pytest.mark.parametrize("histogram", [False, True])
def test_normalizing_leaves_the_callers_densities_unchanged(histogram):
    pdfs = np.array([[np.nan, -1.0, 2.0, np.inf], [0.0, 0.0, 0.0, 0.0]])
    before = pdfs.copy()
    grid = grid_lib.Grid.linear(
        0.0, 4.0, 4, normalization="histogram" if histogram else "trapezoid"
    )
    metrics.normalize_grid_pdfs(grid, pdfs)
    np.testing.assert_array_equal(pdfs, before)


@pytest.mark.parametrize("normalization", ["trapezoid", "histogram"])
def test_pit_never_exceeds_one_by_rounding(normalization):
    grid = grid_lib.Grid.linear(0.0, 1.0, 50, normalization=normalization)
    pdfs = np.random.default_rng(0).random((2000, 50))
    # Just below the last node of the CDF, where the cumulative sum ends.
    last = grid.y_max if normalization == "histogram" else grid.centers[-1]
    y_true = np.full(2000, np.nextafter(last, 0.0))
    pit = metrics.evaluate_grid_at_truth(y_true, grid, pdfs)[3]
    assert pit.max() <= 1.0


def test_a_truth_on_the_last_edge_of_a_histogram_grid_is_inside():
    """As in np.histogram, the last edge closes the last bin."""
    grid = grid_lib.Grid.linear(0.0, 3.0, 30, normalization="histogram")
    pdfs = np.ones((3, 30))
    y_true = np.array([0.0, 1.5, 3.0])
    np.testing.assert_allclose(
        metrics.per_object_nll(y_true, grid, pdfs), np.log(3.0)
    )
    density = metrics.evaluate_grid_at_truth(y_true, grid, pdfs)[2]
    np.testing.assert_allclose(density, 1.0 / 3.0)
    scores = metrics.per_object_scores(y_true, grid, pdfs)[0]
    np.testing.assert_allclose(scores, scores[1])


@pytest.mark.parametrize("normalization", ["trapezoid", "histogram"])
def test_one_point_estimate_equals_its_entry_in_the_full_set(normalization):
    rng = np.random.default_rng(3)
    edges = np.sort(rng.normal(size=41))
    grid = grid_lib.Grid.from_edges(edges, normalization=normalization)
    pdfs = rng.random((20, grid.n_bins)) ** 8
    pdfs[3] = 0.0  # An empty row takes the uniform fallback.
    every = metrics.grid_point_estimates(grid, pdfs)
    for method in metrics.POINT_ESTIMATORS:
        np.testing.assert_array_equal(
            metrics.grid_point_estimate(grid, pdfs, method), every[method]
        )


def test_an_unknown_point_estimate_is_refused():
    with pytest.raises(ValueError, match="method must be one of"):
        metrics.grid_point_estimate(np.linspace(0, 1, 5), np.ones((1, 5)), "x")


@pytest.mark.parametrize(
    "function", [metrics.evaluate_grid_pdfs, metrics.summarize]
)
def test_a_bad_grid_is_reported_before_a_bad_point(function):
    with pytest.raises(ValueError, match="expected y_grid shape"):
        function(np.ones(2), np.linspace(0, 1, 5), np.ones((2, 4)), point="x")


@pytest.mark.parametrize("score", metrics.DENSITY_SCORES)
def test_a_density_scorer_is_minus_the_score_of_the_densities(score):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3))
    y = 2.0 * X[:, 0] + rng.normal(0.0, 0.1, 60)
    model = standins.HistogramStandIn(n_estimators=2, progress=False)
    model.fit(X, y)
    grid = grid_lib.Grid.linear(-6.0, 6.0, 40, normalization="trapezoid")
    scorer = pickle.loads(pickle.dumps(metrics.density_scorer(score, grid)))
    direct = getattr(metrics, score)(y, grid, model.predict_proba(X, grid))
    np.testing.assert_allclose(scorer(model, X, y), -direct, rtol=1e-12)


def test_a_density_scorer_computes_only_its_own_score(monkeypatch):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 2))
    y = X[:, 0] + rng.normal(0.0, 0.1, 30)
    pipe = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.HistogramStandIn(n_estimators=1, progress=False),
    ).fit(X, y)
    expected = -pipe.evaluate(X, y, method="mode")["nll"].iloc[0]
    asked = []
    row_terms = metrics._row_terms

    def recorded(truth, grid, density, names):
        asked.append(tuple(names))
        return row_terms(truth, grid, density, names)

    monkeypatch.setattr(metrics, "_row_terms", recorded)
    monkeypatch.setattr(metrics, "summarize_scores", None)
    assert metrics.density_scorer("nll")(pipe, X, y) == expected
    assert set(asked) == {("nll",)}


def test_an_unknown_density_score_is_refused():
    with pytest.raises(ValueError, match="score must be one of"):
        metrics.density_scorer("mae")


def test_a_density_scorer_refuses_a_bad_grid_before_any_scoring():
    metrics.density_scorer("crps", np.array([0.0, 1.0, 2.0]))
    metrics.density_scorer("crps", "native")
    with pytest.raises(ValueError, match="evenly spaced"):
        metrics.density_scorer("crps", np.array([0.0, 1.0, 3.0]))
    with pytest.raises(ValueError, match="bogus"):
        metrics.density_scorer("crps", "bogus")


def test_a_density_scorer_names_an_estimator_it_cannot_score():
    scorer = metrics.density_scorer("crps")
    with pytest.raises(TypeError, match="needs a lazy model or a LazyPipeline"):
        scorer(object(), np.zeros((2, 1)), np.zeros(2))


@pytest.mark.parametrize(
    "function", [metrics.summarize, metrics.evaluate_grid_pdfs]
)
def test_a_point_estimate_left_out_of_a_summary_warns_once(function):
    grid, pdfs, y_true = _histogram_case()
    with pytest.warns(FutureWarning, match="lazy 0.8.0") as record:
        function(y_true, grid, pdfs)
    assert len(record) == 1
    assert "point was not passed" in str(record[0].message)
    assert "'mode' to 'median'" in str(record[0].message)
    assert "point='mode' to keep" in str(record[0].message)
    assert record[0].filename == __file__
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        function(y_true, grid, pdfs, point="mode")
