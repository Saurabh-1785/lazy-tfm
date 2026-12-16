# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The differentiable forward pass that every backend may offer.

Each backend's own pass is tested beside it (``test_tabpfn.py``); here are
the base class's checks and the torch densities.
"""

import functools
import itertools
import types

import fakes
from fakes import causilo as fake_causilo
import numpy as np
import pytest
from scipy import optimize
from scipy import special
from scipy import stats
import standins

from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy.models import _differentiable
from lazy.models import _transforms
from lazy.models import registry

torch = pytest.importorskip("torch")


def test_a_torch_histogram_has_the_log_density_of_its_numpy_twin():
    # Zero-width buckets inside and at the end: the last edge closes the
    # last bucket of non-zero width.
    edges = np.array([0.0, 1.0, 1.0, 3.0, 4.0, 4.0])
    masses = np.array([[0.2, 0.0, 0.5, 0.3, 0.0], [0.1, 0.0, 0.1, 0.8, 0.0]])
    twin = distributions.HistogramDistribution(edges, masses)
    histogram = _differentiable.TorchHistogram(
        edges, torch.log(torch.tensor(masses))
    )
    for y in ([0.5, 4.0], [1.0, 3.5], [-1.0, 4.5], [3.0, 0.0]):
        with np.errstate(divide="ignore"):  # A density of 0 logs to -inf.
            expected = np.log(np.diag(twin.pdf(y)))
        np.testing.assert_allclose(histogram.log_prob(y).numpy(), expected)


def test_the_mean_fill_is_scikit_learns_imputer_with_no_gradient_in_a_gap():
    impute = pytest.importorskip("sklearn.impute")
    nan = np.nan
    # The last column has no value in the context.
    context = np.array(
        [[1.0, nan, nan], [3.0, 2.0, nan], [nan, 4.0, nan], [5.0, 6.0, nan]]
    )
    query = np.array([[nan, 1.0, 7.0], [2.0, nan, nan]])
    imputer = impute.SimpleImputer(keep_empty_features=True).fit(context)
    context_t = torch.tensor(context, requires_grad=True)
    query_t = torch.tensor(query, requires_grad=True)
    filled = _differentiable.mean_filled(context_t, query_t)
    for got, part in zip(filled, (context, query), strict=True):
        np.testing.assert_array_equal(
            got.detach().numpy(), imputer.transform(part)
        )
    sum(part.sum() for part in filled).backward()
    # A missing cell reads nothing. A present context cell counts once
    # itself, and 1/3 for each of the two cells its column's mean fills.
    np.testing.assert_array_equal(query_t.grad.numpy(), ~np.isnan(query))
    np.testing.assert_allclose(
        context_t.grad.numpy(),
        np.where(np.isnan(context), 0.0, [[1 + 2 / 3, 1 + 2 / 3, 0.0]]),
        rtol=1e-15,
    )


def test_the_yeo_johnson_transform_is_scipys():
    x = np.linspace(-5.0, 5.0, 41)
    # Each branch: a power of 0 for the positive values, of 2 for the
    # negative, and others.
    lmbda = np.array([0.0, 0.7, 2.0, -1.3])
    got = _differentiable.yeo_johnson(
        torch.tensor(np.tile(x[:, None], (1, 4))), torch.tensor(lmbda)
    )
    for column, power in enumerate(lmbda):
        np.testing.assert_allclose(
            got[:, column].numpy(),
            stats.yeojohnson(x, power),
            rtol=1e-14,
            atol=1e-15,
        )


def test_the_yeo_johnson_power_has_the_gradient_of_its_refit():
    rng = np.random.default_rng(4)
    # A skewed column; one with values at exactly 0, where sign(x) has no
    # derivative; and one near 1e100, whose powered variance near 1e200
    # would overflow the square that autograd of its log forms.
    zeros = rng.normal(size=50)
    zeros[[0, 17]] = 0.0
    scales = np.array([1.0, 1.0, 1.0, 1e100])
    # A finite difference across 0 errs by its step times the jump in
    # psi's third derivative there, so that column takes a smaller step.
    steps = np.array([1e-4, 1e-4, 1e-6, 1e-4]) * scales
    x = (
        np.column_stack(
            [
                rng.normal(size=50),
                np.exp(rng.normal(size=50)),
                zeros,
                rng.normal(size=50),
            ]
        )
        * scales
    )
    fitted = np.array([stats.yeojohnson_normmax(column) for column in x.T])
    assert not _differentiable.yeo_johnson_lambda(
        torch.tensor(x), fitted
    ).requires_grad
    context = torch.tensor(x, requires_grad=True)
    lmbda = _differentiable.yeo_johnson_lambda(context, fitted)
    np.testing.assert_array_equal(lmbda.detach().numpy(), fitted)

    def maximum(values):
        """Where the log-likelihood's slope is 0, to float64 precision.

        The slope in closed form, -n/2 dvar/dlmbda / var + sum(sign(x)
        log1p|x|), each value's dpsi/dlmbda that of (expm1(p a) / p) in
        its power p, lmbda or 2 - lmbda, where a = log1p|x|: brent's
        maximum, scipy's, stops at about 1e-8, too coarse for a finite
        difference.
        """
        log1p = np.log1p(np.abs(values))
        sign = np.where(values >= 0, 1.0, -1.0)

        def slope(power):
            p = np.where(values >= 0, power, 2 - power)
            psi = sign * np.expm1(p * log1p) / p
            dpsi = (p * log1p * np.exp(p * log1p) - np.expm1(p * log1p)) / p**2
            centered = psi - psi.mean()
            dvar = 2 * (centered * dpsi).mean()
            return (
                -len(values) / 2 * dvar / (centered**2).mean()
                + (np.sign(values) * log1p).sum()
            )

        start = stats.yeojohnson_normmax(values)
        return optimize.brentq(slope, start - 0.5, start + 0.5, xtol=1e-15)

    for column, step in enumerate(steps):
        (gradient,) = torch.autograd.grad(
            lmbda[column], context, retain_graph=True
        )
        # Another column's values do not move this column's power.
        others = np.arange(len(scales)) != column
        assert (gradient[:, others] == 0).all()
        for row in (0, 17, 33):
            up, down = x[:, column].copy(), x[:, column].copy()
            up[row] += step
            down[row] -= step
            difference = (maximum(up) - maximum(down)) / (2 * step)
            # Measured within 1.6e-7 of the finite difference, and within
            # 6e-6 near 1e100, where brent's maximum is coarser.
            np.testing.assert_allclose(
                gradient[row, column].item(), difference, rtol=1e-5
            )


def test_a_power_off_its_maximum_or_of_a_constant_column_takes_no_gradient():
    rng = np.random.default_rng(4)
    x = np.column_stack([np.exp(rng.normal(size=50)), np.full(50, 0.3)])
    # The first power is not the first column's maximum, so the implicit
    # function theorem does not hold there; the second column is constant.
    fitted = np.array([stats.yeojohnson_normmax(x[:, 0]) + 0.5, 1.0])
    context = torch.tensor(x, requires_grad=True)
    lmbda = _differentiable.yeo_johnson_lambda(context, fitted)
    np.testing.assert_array_equal(lmbda.detach().numpy(), fitted)
    lmbda.sum().backward()
    np.testing.assert_array_equal(context.grad.numpy(), 0.0)


def test_standardizing_skips_a_gap_and_gives_it_no_gradient():
    nan = np.nan
    # The last column has no value in the context.
    context = np.array(
        [[1.0, nan, nan], [3.0, 2.0, nan], [nan, 4.0, nan], [5.0, 6.0, nan]]
    )
    query = np.array([[nan, 1.0, 7.0], [2.0, nan, nan]])
    eps = 1e-6
    with np.errstate(all="ignore"):
        mean = np.nan_to_num(np.nanmean(context, axis=0))
        std = np.nan_to_num(np.nanstd(context, axis=0)) + eps
    context_t = torch.tensor(context, requires_grad=True)
    query_t = torch.tensor(query, requires_grad=True)
    scaled = _differentiable.standardized(context_t, query_t, eps)
    for got, part in zip(scaled, (context, query), strict=True):
        np.testing.assert_allclose(
            got.detach().numpy(), (part - mean) / std, rtol=1e-14
        )

    def total(context, query, columns=slice(None)):
        """The sum of the present z-scores of ``columns``."""
        parts = _differentiable.standardized(context, query, eps)
        return sum(part[:, columns].nansum() for part in parts)

    total(context_t, query_t).backward()
    # A query cell counts 1/std; a missing cell nothing.
    np.testing.assert_allclose(
        query_t.grad.numpy(),
        np.where(np.isnan(query), 0.0, 1 / std),
        rtol=1e-14,
    )
    fakes.assert_no_gradient_in_gaps(context_t.grad, context)
    # A present context cell's gradient is the central difference. The
    # empty last column, scaled by eps alone, reads no other column, and its
    # 7e6 would round the difference away.
    step = 1e-6
    for cell in zip(*np.nonzero(~np.isnan(context)), strict=True):
        shifted = [context.copy(), context.copy()]
        shifted[0][cell] += step
        shifted[1][cell] -= step
        up, down = (
            float(total(torch.tensor(part), torch.tensor(query), slice(2)))
            for part in shifted
        )
        np.testing.assert_allclose(
            context_t.grad.numpy()[cell], (up - down) / (2 * step), atol=1e-6
        )


def test_a_backend_without_a_rule_for_missing_values_refuses_them(
    monkeypatch,
):
    model, X, y, queries = _fake(
        "tabpfn", monkeypatch, transforms=("none",), outlier_threshold=None
    )
    monkeypatch.setattr(type(model), "differentiable_missing", False)
    context = torch.tensor(X)
    context[0, 1] = float("nan")
    with pytest.raises(ValueError, match="no rule for a missing value"):
        model._differentiable_density(torch.tensor(queries), context, y)


def test_a_value_in_an_empty_bucket_leaves_finite_gradients():
    log_masses = torch.log(torch.tensor([[0.5, 0.0, 0.5]])).requires_grad_()
    histogram = _differentiable.TorchHistogram(
        np.array([0.0, 1.0, 2.0, 3.0]), log_masses
    )
    mixture = _differentiable.TorchMixture((histogram,), np.array([1.0]))
    log_density = mixture.log_prob([1.5])
    log_density.sum().backward()
    assert log_density.item() == -np.inf
    assert log_masses.grad.isfinite().all()


def test_a_torch_mixture_weights_its_parts():
    edges = np.array([0.0, 1.0, 2.0])
    parts = tuple(
        _differentiable.TorchHistogram(
            edges, torch.log(torch.tensor(m, dtype=torch.float64))
        )
        for m in ([[0.5, 0.5]], [[0.9, 0.1]])
    )
    mixture = _differentiable.TorchMixture(parts, np.array([0.25, 0.75]))
    expected = np.log(0.25 * 0.5 + 0.75 * 0.9)
    np.testing.assert_allclose(mixture.log_prob([0.5]).numpy(), [expected])


def _fit(**params):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2))
    model = standins.HistogramStandIn(n_estimators=2, progress=False, **params)
    return model.fit(X, X[:, 0]), X


def test_a_backend_without_the_pass_says_so():
    model, X = _fit(transforms=("none",))
    tensor = torch.tensor(X)
    with pytest.raises(NotImplementedError, match="no differentiable"):
        model._differentiable_density(tensor, tensor, X[:, 0])


def _fake(name, monkeypatch, **params):
    """A backend's fake fitted on 40 rows, with 20 more as queries."""
    rng = np.random.default_rng(1)
    X = rng.lognormal(size=(60, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=60)
    model = fakes.install(name, monkeypatch)(
        n_estimators=4, device="cpu", progress=False, **params
    ).fit(X[:40], y[:40])
    return model, X[:40], y[:40], X[40:]


def _scale(y):
    """The targets' scale, as explain's context check measures it.

    A mean near 0 differs from predict's by float32 rounding of values at
    this scale, so a tolerance relative to the mean alone is too tight.
    """
    return np.std(y) + np.abs(np.mean(y))


@pytest.mark.parametrize(
    "params",
    [
        {"version": "v3", "transforms": "auto"},
        {"version": "v2.5", "transforms": "auto"},
        {"transforms": ("none+original",)},
    ],
)
def test_a_transform_of_the_models_own_package_is_refused(monkeypatch, params):
    model, X, y, queries = _fake("tabpfn", monkeypatch, **params)
    with pytest.raises(ValueError, match="TabPFN.s own package applies"):
        model._differentiable_density(torch.tensor(queries), torch.tensor(X), y)


@pytest.mark.parametrize(
    "params",
    [
        {"transforms": "auto"},
        {"transforms": ("none",), "outlier_threshold": 3.0},
    ],
)
def test_tabpfns_fingerprint_and_soft_clip_run_as_predict_runs_them(
    monkeypatch, params
):
    model, X, y, queries = _fake("tabpfn", monkeypatch, **params)
    queries[0, 1] = 50.0  # Beyond the clip's bounds.
    query = torch.tensor(queries, requires_grad=True)
    density = model._differentiable_density(query, torch.tensor(X), y)
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(queries).mean(),
        rtol=1e-5,
        atol=1e-6 * _scale(y),
    )
    density.mean().sum().backward()
    assert query.grad.isfinite().all() and query.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "transforms",
    [
        ("power",),
        ("quantile", "quantile_uniform+original"),
        ("robust", "quantile_rtdl", "none"),
    ],
)
def test_the_pass_runs_through_the_transforms_that_lazy_applies(
    monkeypatch, transforms
):
    model, X, y, queries = _fake(
        "tabpfn", monkeypatch, transforms=transforms, outlier_threshold=None
    )
    assert any(t is not None for t in model.transformers_)
    query = torch.tensor(queries, requires_grad=True)
    density = model._differentiable_density(query, torch.tensor(X), y)
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(queries).mean(),
        rtol=1e-4,
        atol=1e-6 * _scale(y),
    )
    density.mean().sum().backward()
    assert query.grad.isfinite().all() and query.grad.abs().sum() > 0


def test_the_soft_clip_gives_a_tensor_what_it_gives_an_array():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    X[:, 2] = np.nan  # No standard deviation: the column passes through.
    queries = np.array([[0.0, 40.0, 1.0], [-30.0, 0.5, -7.0]])
    clip = _transforms.SoftClip(2.0).fit(X)
    point = torch.tensor(queries, requires_grad=True)
    clipped = clip.transform(point)
    np.testing.assert_allclose(
        clipped.detach().numpy(), clip.transform(queries)
    )
    clipped.sum().backward()
    # Beyond a bound, the slope is that of the logarithm of the magnitude.
    assert point.grad[0, 1].item() == pytest.approx(1 / 41)
    assert point.grad[1, 0].item() == pytest.approx(1 / 31)
    assert point.grad[:, 2].tolist() == [1.0, 1.0]


def test_a_context_of_another_size_is_refused():
    model, X = _fit(transforms=("none",))
    tensor = torch.tensor(X)
    with pytest.raises(ValueError, match="n_context_"):
        model._differentiable_density(tensor, tensor[:10], X[:10, 0])


def test_torch_quantiles_have_the_log_density_of_their_numpy_twin():
    levels = np.array([0.1, 0.3, 0.5, 0.9])
    # Rows: plain; a tie inside; a tie at each end, so a tail takes the
    # nearest non-zero spacing; values out of order, made monotone.
    locs = np.array(
        [
            [0.0, 1.0, 2.0, 4.0],
            [0.0, 1.0, 1.0, 4.0],
            [1.0, 1.0, 2.0, 2.0],
            [0.0, 2.0, 1.0, 4.0],
        ]
    )
    twin = distributions.QuantileDistribution(levels, locs)
    quantiles = _differentiable.TorchQuantiles(
        levels, torch.tensor(locs, dtype=torch.float64)
    )
    for y in (
        [-0.5, -0.9, 0.5, 2.5],
        [1.0, 1.0, 2.0, 6.5],
        [4.5, 5.0, 2.9, -2.1],
    ):
        with np.errstate(divide="ignore"):  # A density of 0 logs to -inf.
            expected = np.log(np.diag(twin.pdf(y)))
        np.testing.assert_allclose(quantiles.log_prob(y).numpy(), expected)


def test_torch_quantiles_average_as_their_numpy_twins():
    levels = np.array([0.25, 0.5, 0.75])
    parts = [np.array([[0.0, 1.0, 2.0]]), np.array([[1.0, 3.0, 4.0]])]
    expected = distributions.QuantileDistribution.average(
        [distributions.QuantileDistribution(levels, p) for p in parts],
        [0.25, 0.75],
    )
    average = _differentiable.TorchQuantiles.average(
        [
            _differentiable.TorchQuantiles(levels, torch.tensor(p))
            for p in parts
        ],
        np.array([0.25, 0.75]),
    )
    np.testing.assert_allclose(average.locs.numpy(), expected.locs)


def test_torch_quantiles_at_other_levels_are_not_averaged():
    parts = [
        _differentiable.TorchQuantiles(levels, torch.zeros(1, 2))
        for levels in (np.array([0.25, 0.75]), np.array([0.2, 0.8]))
    ]
    with pytest.raises(ValueError, match="same levels"):
        _differentiable.TorchQuantiles.average(parts, np.array([0.5, 0.5]))


def test_torch_quantiles_trim_as_their_numpy_twins():
    levels = np.array([0.25, 0.5, 0.75])
    parts = [np.array([[v, v + 1.0, v + 3.0]]) for v in (0.0, 1.0, 9.0, -4.0)]
    expected = distributions.QuantileDistribution.trimmed_average(
        [distributions.QuantileDistribution(levels, p) for p in parts], 0.3
    )
    trimmed = _differentiable.TorchQuantiles.trimmed_average(
        [
            _differentiable.TorchQuantiles(levels, torch.tensor(p))
            for p in parts
        ],
        0.3,
    )
    np.testing.assert_allclose(trimmed.locs.numpy(), expected.locs)


def _twins():
    """Torch densities and their numpy twins, from leaves with gradients.

    A histogram with zero-width buckets, inside and at the end; quantiles
    with ties, a row of equal values and values out of order; a mixture of
    a histogram with buckets of its own and one on the grid's own edges.
    """
    edges = np.array([0.0, 1.0, 1.0, 3.0, 4.0, 4.0])
    masses = np.array([[0.2, 0.1, 0.4, 0.3, 0.0], [0.1, 0.0, 0.1, 0.7, 0.1]])
    log_masses = torch.log(torch.tensor(masses)).requires_grad_()
    probabilities = torch.exp(log_masses).detach().numpy()
    yield (
        _differentiable.TorchHistogram(edges, log_masses),
        distributions.HistogramDistribution(edges, probabilities),
        [log_masses],
    )
    levels = np.array([0.1, 0.3, 0.5, 0.9])
    locs = np.array(
        [[0.0, 1.0, 1.0, 4.0], [2.0, 2.0, 2.0, 2.0], [0.5, 2.0, 1.0, 3.5]]
    )
    leaf = torch.tensor(locs, requires_grad=True)
    yield (
        _differentiable.TorchQuantiles(levels, leaf),
        distributions.QuantileDistribution(levels, locs),
        [leaf],
    )
    own = np.linspace(-1.0, 5.0, 7)
    parts = [(edges, masses), (own, np.full((2, 6), 1.0 / 6.0))]
    leaves = [torch.log(torch.tensor(m)).requires_grad_() for _, m in parts]
    weights = np.array([0.25, 0.75])
    yield (
        _differentiable.TorchMixture(
            tuple(
                _differentiable.TorchHistogram(e, leaf)
                for (e, _), leaf in zip(parts, leaves, strict=True)
            ),
            weights,
        ),
        distributions.MixtureDistribution(
            tuple(
                distributions.HistogramDistribution(
                    e, torch.exp(leaf).detach().numpy()
                )
                for (e, _), leaf in zip(parts, leaves, strict=True)
            ),
            weights,
        ),
        leaves,
    )


_GRIDS = [
    grid_lib.Grid.linear(-1.0, 5.0, 6, normalization="trapezoid"),
    grid_lib.Grid.linear(-1.0, 5.0, 6, normalization="histogram"),
    grid_lib.Grid.linear(0.5, 3.0, 9, normalization="trapezoid"),
]


@pytest.mark.parametrize("grid", _GRIDS, ids=["trapezoid", "own", "inner"])
def test_torch_densities_have_the_grid_statistics_of_their_numpy_twins(grid):
    for density, twin, _ in _twins():
        y = np.linspace(-2.0, 6.0, density.mean().shape[0])
        on_grid = density.on_grid(grid)
        pit, terms = metrics._row_terms(
            y, grid, on_grid, metrics.DENSITY_SCORES
        )
        expected = twin.on_grid(grid)
        cde, twin_pit, crps, nll = metrics.per_object_metrics(y, grid, expected)
        np.testing.assert_allclose(on_grid.detach().numpy(), expected)
        np.testing.assert_allclose(density.mean().detach().numpy(), twin.mean())
        for ours, twin_terms in [
            (terms["cde_loss"], cde),
            (pit, twin_pit),
            (terms["crps"], crps),
            (terms["nll"], nll),
        ]:
            np.testing.assert_allclose(
                ours.detach().numpy(), twin_terms, atol=1e-12
            )


@pytest.mark.parametrize("grid", _GRIDS, ids=["trapezoid", "own", "inner"])
def test_the_grid_statistics_of_torch_densities_have_gradients(grid):
    for density, _, leaves in _twins():
        y = np.linspace(0.7, 2.8, density.mean().shape[0])
        _, terms = metrics._row_terms(
            y, grid, density.on_grid(grid), metrics.DENSITY_SCORES
        )
        for statistic in (
            terms["cde_loss"],
            terms["crps"],
            terms["nll"],
            density.mean(),
        ):
            gradients = torch.autograd.grad(
                statistic.sum(), leaves, retain_graph=True, allow_unused=True
            )
            flat = torch.cat([g.ravel() for g in gradients if g is not None])
            assert torch.isfinite(flat).all()
            assert flat.abs().sum() > 0


def test_a_context_that_moves_refuses_a_transform_fitted_on_the_context(
    monkeypatch,
):
    model, X, y, queries = _fake(
        "tabpfn", monkeypatch, transforms=("quantile",), outlier_threshold=None
    )
    tensors = torch.tensor(queries), torch.tensor(X)
    model._differentiable_density(*tensors, y)
    with pytest.raises(ValueError, match="would not follow a context that"):
        model._differentiable_density(*tensors, y, context_moves=True)


def _ranked_context():
    """Two columns' edges, as upstream summarizes a context of five rows.

    Column 0 holds 0, 1, 1, 2, 4, its edges 0, 1, 1, 2, 4, 4 (upstream
    repeats an edge when it has more edges than distinct values); column 1
    holds 3 five times. Returns the edges, the rows below and at most at
    each edge, all of shape (1, 2, 6), and column 0's distinct values with
    their multiplicities.
    """
    edges = torch.tensor(
        [[[0.0, 1, 1, 2, 4, 4], [3.0] * 6]], dtype=torch.float64
    )
    below = torch.tensor(
        [[[0.0, 1, 1, 3, 4, 4], [0.0] * 6]], dtype=torch.float64
    )
    at_most = torch.tensor(
        [[[1.0, 3, 3, 4, 5, 5], [5.0] * 6]], dtype=torch.float64
    )
    return (
        (edges, below, at_most),
        np.array([0.0, 1, 2, 4]),
        np.array([1, 2, 1, 1]),
    )


# Column 0 of _ranked_context has 4 distinct values and gaps 1, 1, 2, so its
# bandwidth is min(1/2, 4 / (2 m)) median gaps of 1, m = max(1, n_points -
# 1), or half the largest step of the query's path if more.
_SIX = [-1.0, 0.0, 0.7, 1.0, 3.0, 5.0]


@pytest.mark.parametrize(
    ("values", "n_points", "bandwidth"),
    [
        (_SIX, 1, [0.5] * 6),
        # 3 paths: -1 to 1, 0 to 3 and 0.7 to 5.
        (_SIX, 2, [1.0, 1.5, 2.15] * 2),
        # One path, whose largest step is 2.
        (_SIX, 6, [1.0] * 6),
        # One path of 8 steps of 1/4: min(1/2, 4 / 16) = 1/4 is more.
        (np.arange(9) / 4 - 0.5, 9, [0.25] * 9),
    ],
)
def test_soft_ranks_are_a_normal_cdf_at_each_distinct_context_value(
    values, n_points, bandwidth
):
    (edges, below, at_most), distinct, counts = _ranked_context()
    values = np.asarray(values)
    queries = torch.tensor(np.stack([values, values])[None])
    offsets = _differentiable.soft_rank_offsets(
        queries, edges, below, at_most, n_points
    ).numpy()[0]
    exact = ((values[:, None] > distinct) * counts).sum(1) + 0.5 * (
        (values[:, None] == distinct) * counts
    ).sum(1)
    z = (values[:, None] - distinct) / np.array(bandwidth)[:, None]
    soft = (stats.norm.cdf(z) * counts).sum(1)
    np.testing.assert_allclose(exact + offsets[0], soft, atol=1e-12)
    # Column 1 has one value, no gap to scale by: it stays exact.
    np.testing.assert_array_equal(offsets[1], 0.0)


def test_soft_ranks_have_the_gradient_of_their_values(monkeypatch):
    ranked, _, _ = _ranked_context()
    values = torch.tensor(
        [[[-0.3, 0.2, 0.9, 1.6, 3.1, 3.6], [2.0, 3.0, 3.5, 4.0, 9.0, 9.5]]],
        dtype=torch.float64,
        requires_grad=True,
    )

    def offsets(queries, n_points=1):
        return _differentiable.soft_rank_offsets(queries, *ranked, n_points)

    # The bandwidth of a path of several points moves with its values, and
    # is held constant: gradcheck takes paths of one point.
    assert torch.autograd.gradcheck(offsets, (values,))
    # 3 paths of 2 points per column, each with its own bandwidth.
    whole = offsets(values, 2)
    (gradient,) = torch.autograd.grad(whole.sum(), values)
    # One query value at a time, in the forward and the backward pass.
    monkeypatch.setattr(_differentiable, "_SOFT_RANK_BUDGET", 1)
    chunked = offsets(values, 2)
    np.testing.assert_array_equal(chunked.detach(), whole.detach())
    np.testing.assert_array_equal(
        torch.autograd.grad(chunked.sum(), values)[0], gradient
    )


def test_a_loaded_network_keeps_no_gradient_on_its_weights():
    torch = pytest.importorskip("torch")
    network = torch.nn.Linear(2, 1)
    members = [torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)]
    pipeline = types.SimpleNamespace(model=torch.nn.Linear(2, 1))
    for loaded in (
        network,
        ("a config", network),
        (members, "a config"),
        pipeline,
    ):
        assert _differentiable.frozen_on_load(loaded) is loaded
    for module in (network, *members, pipeline.model):
        assert not any(p.requires_grad for p in module.parameters())


_BACKENDS = ("tabpfn", "tabicl", "limix", "kumo", "causilo", "tabfm")

_MIXTURE_ATOL = {"tabpfn": 1e-6, "limix": 1e-12, "tabfm": 1e-12}
"""How closely a mixture of single members' log-densities is the pass of
them together: TabPFN's members' log-probabilities are float32, upstream's
and its fake's alike, about 6e-8 of each, and their mean then rounds
otherwise than each alone's."""


def _backend(name, monkeypatch, tmp_path):
    """A backend's class on its fake, called with its fake's settings.

    Causilo's pass runs upstream's own code, on a small random network of
    Causilo 1.5.
    """
    if name != "causilo":
        return fakes.Backend(name, monkeypatch)
    fake_causilo.install_random_network(monkeypatch, tmp_path, "v1.5")
    return functools.partial(
        registry.ESTIMATORS["causilo"],
        version="v1.5",
        device="cpu",
        progress=False,
    )


def _two_groups(name, monkeypatch, tmp_path, transforms=("quantile", "none")):
    """A backend of 4 members in two groups, and a pass's arguments.

    Members 0 and 2 read a quantile transform that lazy applies, and members
    1 and 3 the backend's "none", so that the groups' members differ.

    Returns:
        A tuple (model, args, y): the fitted model, the pass's query,
        context and context targets, and the queries' targets.
    """
    rng = np.random.default_rng(1)
    X = rng.lognormal(size=(60, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=60)
    model = _backend(name, monkeypatch, tmp_path)(
        n_estimators=4, transforms=transforms, outlier_threshold=None
    ).fit(X[:40], y[:40])
    args = (torch.tensor(X[40:]), torch.tensor(X[:40]), y[:40])
    return model, args, torch.tensor(y[40:])


def _values(density, y):
    """What a pass gives: its quantiles, or its log-density at ``y``."""
    if hasattr(density, "locs"):
        return density.locs.detach().numpy()
    return density.log_prob(y).detach().numpy()


@pytest.mark.parametrize("name", _BACKENDS)
def test_a_pass_that_names_every_member_is_the_pass_of_every_member(
    name, monkeypatch, tmp_path
):
    model, args, y = _two_groups(name, monkeypatch, tmp_path)
    every = model._differentiable_density(*args)
    named = model._differentiable_density(*args, members=[3, 0, 1, 2])
    np.testing.assert_array_equal(_values(named, y), _values(every, y))


@pytest.mark.parametrize(
    ("name", "members"),
    # One member of each group; and two of one group, but for TabFM, which
    # averages a group's members' logits, not their densities.
    [(name, [0, 1]) for name in _BACKENDS]
    + [(name, [0, 1, 3]) for name in _BACKENDS if name != "tabfm"],
)
def test_a_pass_of_some_members_is_the_ensemble_of_those_members(
    name, members, monkeypatch, tmp_path
):
    model, args, y = _two_groups(name, monkeypatch, tmp_path)
    some = _values(model._differentiable_density(*args, members=members), y)
    singles = np.array(
        [
            _values(model._differentiable_density(*args, members=[m]), y)
            for m in members
        ]
    )
    # The groups' members differ, so the test tells them apart.
    assert not np.allclose(singles[0], singles[1])
    if model.member_combination == "mixture":
        expected = np.logaddexp.reduce(singles, axis=0) - np.log(len(members))
        np.testing.assert_allclose(
            some, expected, rtol=0, atol=_MIXTURE_ATOL[name]
        )
        return
    if model.member_combination == "quantile_trimmed_average":
        cut = int(model._member_trim_fraction() * len(members))
        singles = np.sort(singles, axis=0)[cut : len(members) - cut]
    # TabICL averages a group's members in float32, as upstream does.
    np.testing.assert_allclose(
        some,
        singles.mean(axis=0),
        rtol=0,
        atol=1e-6 * np.abs(singles).max(),
    )


@pytest.mark.parametrize(
    "members", [[], [0, 99], [-1], [0, 0], [0.5], [True], [np.int64(4)]]
)
def test_a_pass_refuses_members_that_are_not_distinct_indices(
    members, monkeypatch, tmp_path
):
    model, args, _ = _two_groups("limix", monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="distinct indices"):
        model._differentiable_density(*args, members=members)


def test_a_pass_takes_numpys_integers_as_members(monkeypatch, tmp_path):
    model, args, y = _two_groups("limix", monkeypatch, tmp_path)
    np.testing.assert_array_equal(
        _values(model._differentiable_density(*args, members=[0, 2]), y),
        _values(
            model._differentiable_density(*args, members=np.array([0, 2])), y
        ),
    )


def _one_group(name, monkeypatch, tmp_path):
    """A backend of 4 members in one group, and a pass's arguments.

    On the backend's own recipe and 4 columns, where every backend runs 4
    members of its package that differ: on fewer columns, TabICL plans
    fewer orders of the columns than members, and under "none" Causilo
    runs one member for all.

    Returns:
        A tuple (model, args, y), as :func:`_two_groups`.
    """
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 4))
    y = X[:, 0] + np.sin(X[:, 1]) + 0.1 * rng.normal(size=60)
    model = _backend(name, monkeypatch, tmp_path)(
        n_estimators=4, transforms="auto", outlier_threshold=None
    ).fit(X[:40], y[:40])
    assert [group.n_members for group in model.member_groups_] == [4]
    args = (torch.tensor(X[40:]), torch.tensor(X[:40]), y[:40])
    return model, args, torch.tensor(y[40:])


def _histogram(density):
    """The histogram of a pass of one group, which may come as a mixture."""
    if isinstance(density, _differentiable.TorchMixture):
        (density,) = density.parts
    return density


@pytest.mark.parametrize("name", _BACKENDS)
def test_each_member_of_a_group_gives_a_pass_of_its_own(
    name, monkeypatch, tmp_path
):
    # A pass handed some members of a group runs those, and not the
    # group's first ones nor every one.
    model, args, y = _one_group(name, monkeypatch, tmp_path)
    singles = [
        _values(model._differentiable_density(*args, members=[m]), y)
        for m in range(4)
    ]
    for first, second in itertools.combinations(singles, 2):
        assert not np.allclose(first, second)


def _logit_average(model, singles):
    """TabFM's pass of members together, from their single passes.

    A member's density is a coarse level's softmax times a fine level's,
    each of its logits; members together average each level's logits. A
    member's log-masses give each level's log-softmax, which is its logits
    less a constant, so each level's mean of them is the mean logits less a
    constant, which a softmax drops.

    Args:
        model: The fitted TabFM, of one dither.
        singles: Each member's pass, a ``TorchHistogram``.

    Returns:
        The log-masses of the members together, shape (n_queries,
        n_buckets).
    """
    assert model.n_dither == 1
    _, _, fine = model._edges(model.y_context_, model._shifts()[0])
    bounds = np.cumsum([0, *(edges.size - 1 for edges in fine)])
    blocks = list(zip(bounds[:-1], bounds[1:], strict=True))
    masses = [
        _histogram(single).log_masses.detach().numpy() for single in singles
    ]
    coarse = [
        np.stack(
            [special.logsumexp(m[:, a:b], axis=1) for a, b in blocks], axis=1
        )
        for m in masses
    ]

    def log_softmax(logits):
        return logits - special.logsumexp(logits, axis=1, keepdims=True)

    levels = log_softmax(np.mean(coarse, axis=0))
    return np.concatenate(
        [
            log_softmax(
                np.mean(
                    [m[:, a:b] - c[:, [j]] for m, c in zip(masses, coarse)],
                    axis=0,
                )
            )
            + levels[:, [j]]
            for j, (a, b) in enumerate(blocks)
        ],
        axis=1,
    )


@pytest.mark.parametrize("name", _BACKENDS)
def test_a_pass_of_two_members_of_a_group_is_their_ensemble(
    name, monkeypatch, tmp_path
):
    model, args, y = _one_group(name, monkeypatch, tmp_path)
    pair = model._differentiable_density(*args, members=[1, 3])
    singles = [
        model._differentiable_density(*args, members=[m]) for m in (1, 3)
    ]
    if name == "tabfm":
        # TabFM's members average their logits, level by level.
        np.testing.assert_allclose(
            _histogram(pair).log_masses.detach().numpy(),
            _logit_average(model, singles),
            rtol=0,
            atol=1e-6,
        )
    elif model.member_combination == "mixture":
        expected = np.logaddexp(
            *(
                _histogram(single).log_masses.detach().numpy()
                for single in singles
            )
        ) - np.log(2)
        np.testing.assert_allclose(
            _histogram(pair).log_masses.detach().numpy(),
            expected,
            rtol=0,
            atol=_MIXTURE_ATOL[name],
        )
    else:
        # Two members trim none (Causilo's k // 4, and Kumo's fraction of
        # 2); TabICL averages its members in float32, as upstream does.
        locs = np.array([single.locs.detach().numpy() for single in singles])
        np.testing.assert_allclose(
            pair.locs.detach().numpy(),
            locs.mean(axis=0),
            rtol=0,
            atol=1e-6 * np.abs(locs).max(),
        )


@pytest.mark.parametrize("name", ["tabpfn", "limix", "kumo", "tabfm"])
def test_the_graph_of_a_pass_grows_by_one_members_share_per_member(
    name, monkeypatch, tmp_path
):
    # The bytes that autograd saves for the backward pass, of one group of
    # 4 members. TabICL's fake network saves too little per member to show
    # it, and Causilo's pass recomputes each member's activations in the
    # backward pass.
    model, (query, *rest), y = _two_groups(
        name, monkeypatch, tmp_path, transforms=("none",)
    )
    saved = []

    def pack(tensor):
        """Counts a tensor that autograd saves, and saves it."""
        saved[-1] += tensor.numel() * tensor.element_size()
        return tensor

    for k in range(1, 5):
        saved.append(0)
        query = query.detach().requires_grad_()
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            model._differentiable_density(
                query, *rest, members=list(range(k))
            ).log_prob(y).sum()
    growth = np.diff(saved)
    assert growth[0] > 0 and (growth == growth[0]).all()
