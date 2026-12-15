# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Causilo's differentiable pass: upstream's arithmetic, on the graph.

Most tests run upstream's own code on a small random network of Causilo 1.0's
architecture, which needs no download; the checkpoint tests run the pinned
weights.
"""

import pickle
import unittest

import fakes
from fakes import causilo as fake_causilo
import numpy as np
import pytest

import lazy
from lazy import testing
from lazy.models import _differentiable
from lazy.models import causilo


@pytest.fixture
def random_network(monkeypatch, tmp_path):
    """Upstream's own code on a small random 1.0 network; see the fake."""
    return fake_causilo.install_random_network(monkeypatch, tmp_path)


def _data(n_rows=80, n_queries=20, seed=0):
    """A small table, a constant column among its features."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows + n_queries, 4))
    X[:, 1] = np.exp(X[:, 1])
    X[:, 3] = 2.0
    y = X[:, 0] + np.log(X[:, 1]) + 0.3 * rng.normal(size=n_rows + n_queries)
    return X[:n_rows], y[:n_rows], X[n_rows:], y[n_rows:]


def _cases():
    """Tables for the "none" view: ties, far outliers, and gaps."""
    rng = np.random.default_rng(0)
    X = rng.lognormal(size=(200, 5))
    X[:, 1] = np.round(X[:, 1])
    X[:3, 2] = 80.0
    X[:, 4] = 3.0
    gaps = X.copy()
    gaps[rng.random(gaps.shape) < 0.1] = np.nan
    gaps[:, 3] = np.nan
    gaps[5, 3] = 1.0
    return {"ties and outliers": X, "gaps": gaps, "two rows": X[:2]}


@pytest.mark.parametrize("name", ["ties and outliers", "gaps", "two rows"])
def test_the_none_view_is_upstreams_normalizer_to_the_float32_bit(name):
    pytest.importorskip("causilo")
    torch = pytest.importorskip("torch")
    from causilo.v1_0.data import normalization  # noqa: PLC0415

    context = _cases()[name]
    query = np.random.default_rng(1).lognormal(size=(30, 5)) * 3
    query[0] = np.nan
    query[1, 0] = 1e3
    fitted = normalization.Normalizer.fit(context, "none")
    views = causilo._none_view(torch.tensor(context), torch.tensor(query))
    for view, table in zip(views, (context, query), strict=True):
        np.testing.assert_array_equal(
            view.float().numpy(), fitted.transform(table)
        )


def test_the_none_view_gives_missing_values_no_gradient_and_others_finite():
    torch = pytest.importorskip("torch")
    gaps = _cases()["gaps"]
    context = torch.tensor(gaps, requires_grad=True)
    query = torch.tensor(gaps[:20] * 2, requires_grad=True)
    views = causilo._none_view(context, query)
    sum(view.nan_to_num().sum() for view in views).backward()
    for table in (context, query):
        assert table.grad.isfinite().all()
        assert (table.grad[table.isnan()] == 0).all()
        assert table.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "params",
    [
        {"n_estimators": 1},
        {"n_estimators": 3, "bag_size": 50},
        {"n_estimators": 2, "transforms": ("quantile", "none")},
    ],
)
def test_the_pass_matches_predict_on_upstreams_network(random_network, params):
    torch = pytest.importorskip("torch")
    X, y, X_test, y_test = _data()
    model = lazy.CausiloQuantile(
        **{"transforms": ("none",), **params},
        version="v1.0",
        device="cpu",
        progress=False,
    ).fit(X, y)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    # The network is float32: upstream's cached context, and its query
    # chunks, which it sizes by the free memory, round apart from the pass.
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(X_test).mean(),
        rtol=0,
        atol=1e-5 * y.std(),
    )
    density.log_prob(torch.tensor(y_test)).sum().backward()
    for grad in (query.grad, context.grad):
        assert grad.isfinite().all() and grad.abs().sum() > 0
    # The constant column, which upstream drops, has no gradient.
    assert (query.grad[:, 3] == 0).all() and (context.grad[:, 3] == 0).all()
    assert all(p.grad is None for p in random_network[0].parameters())


def test_a_constant_context_reads_upstreams_cache_as_predict_does(
    random_network,
):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _data()
    model = lazy.CausiloQuantile(
        n_estimators=2,
        transforms=("none",),
        version="v1.0",
        device="cpu",
        progress=False,
    ).fit(X, y)
    with _differentiable.constant_context():
        density = model._differentiable_density(
            torch.tensor(X_test, requires_grad=True), torch.tensor(X), y
        )
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(X_test).mean(),
        rtol=0,
        atol=1e-6 * y.std(),
    )


def test_an_unpickled_model_refits_its_regressor_for_the_pass(random_network):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _data()
    model = lazy.CausiloQuantile(
        n_estimators=1,
        transforms=("none",),
        version="v1.0",
        device="cpu",
        progress=False,
    ).fit(X, y)
    expected = model.predict_distribution(X_test).mean()
    restored = pickle.loads(pickle.dumps(model))
    density = restored._differentiable_density(
        torch.tensor(X_test), torch.tensor(X), y
    )
    np.testing.assert_allclose(
        density.mean().numpy(), expected, rtol=0, atol=1e-6 * y.std()
    )


def test_lazys_gradient_check_passes_on_upstreams_network(random_network):
    testing.backend_checks(
        "causilo", version="v1.0", n_estimators=2, device="cpu"
    )["the_gradient_pass_matches_predict"]()


def test_causilo_15_has_no_pass_yet(monkeypatch):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _data()
    model = fakes.Backend("causilo", monkeypatch)(
        version="v1.5", transforms=("none",), outlier_threshold=None
    ).fit(X, y)
    with pytest.raises(NotImplementedError, match="v1.5 has no differentiable"):
        model._differentiable_density(torch.tensor(X_test), torch.tensor(X), y)


def test_lazys_gradient_checks_skip_causilo_15(monkeypatch):
    fakes.install("causilo", monkeypatch)
    check = testing.backend_checks(
        "causilo", version="v1.5", n_estimators=2, device="cpu"
    )["the_gradient_pass_matches_predict"]
    with pytest.raises(unittest.SkipTest, match="v1.5 has no differentiable"):
        check()


def test_the_pass_reads_the_targets_it_is_given(random_network):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _data()
    model = lazy.CausiloQuantile(
        n_estimators=1,
        transforms=("none",),
        version="v1.0",
        device="cpu",
        progress=False,
    ).fit(X, y)
    context, query = torch.tensor(X), torch.tensor(X_test)
    density = model._differentiable_density(query, context, y)
    # Upstream standardizes the targets, so a shift moves every quantile.
    shifted = model._differentiable_density(query, context, y + 10.0)
    np.testing.assert_allclose(
        shifted.mean().numpy(), density.mean().numpy() + 10.0, atol=1e-9
    )


def test_causilos_own_recipe_is_refused_before_the_pass_runs(monkeypatch):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _data()
    model = fakes.Backend("causilo", monkeypatch)().fit(X, y)
    with pytest.raises(ValueError, match="transforms"):
        model._differentiable_density(torch.tensor(X_test), torch.tensor(X), y)


@pytest.mark.checkpoint
@pytest.mark.parametrize("params", [{}, {"bag_size": 60, "n_estimators": 3}])
def test_the_pass_matches_predict_on_the_checkpoint(params):
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    X, y, X_test, y_test = _data(n_rows=100)
    # Without the cache, predict runs the same arithmetic, to float32
    # rounding in its query chunks.
    model = lazy.CausiloQuantile(
        **{"n_estimators": 1, **params},
        version="v1.0",
        device="cpu",
        progress=False,
        kv_cache=False,
        transforms=("none",),
    ).fit(X, y)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(X_test).mean(),
        rtol=0,
        atol=1e-6 * y.std(),
    )
    density.log_prob(torch.tensor(y_test)).sum().backward()
    assert query.grad.isfinite().all() and context.grad.isfinite().all()
    # The shared network collects no gradient for its weights.
    assert all(p.grad is None for p in model._network().parameters())
