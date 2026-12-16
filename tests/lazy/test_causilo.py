# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Causilo's differentiable pass: upstream's arithmetic, on the graph.

Most tests run upstream's own code on a small random network of either
release's architecture, which needs no download; the checkpoint tests run
the pinned weights.
"""

import contextlib
import pickle
import types
import unittest

import fakes
from fakes import causilo as fake_causilo
import numpy as np
import pytest

import lazy
from lazy import testing
from lazy.models import _differentiable
from lazy.models import causilo

_VERSIONS = ["v1.0", "v1.5"]
"""Both releases, each of which has a pass."""


@pytest.fixture(params=_VERSIONS)
def version(request):
    """Each release in turn."""
    return request.param


@pytest.fixture
def random_network(monkeypatch, tmp_path, version):
    """Upstream's own code on a small random network; see the fake.

    Returns:
        A namespace of the release's ``version`` and the ``networks`` the
        backend loaded, a list.
    """
    return types.SimpleNamespace(
        version=version,
        networks=fake_causilo.install_random_network(
            monkeypatch, tmp_path, version
        ),
    )


def _data(n_rows=80, n_queries=20, seed=0):
    """A small table: a constant column, and two equal in the context only.

    Causilo 1.5 sorts the two equal columns within each query row.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows + n_queries, 5))
    X[:, 1] = np.exp(X[:, 1])
    X[:, 3] = 2.0
    X[:n_rows, 4] = X[:n_rows, 0]
    y = X[:, 0] + np.log(X[:, 1]) + 0.3 * rng.normal(size=n_rows + n_queries)
    return X[:n_rows], y[:n_rows], X[n_rows:], y[n_rows:]


def _gaps():
    """:func:`_data` with missing values in the context and the queries.

    Columns 0 and 4 stay equal in the context, gaps included, so Causilo
    1.5 sorts a missing value within a query row; one query row is all
    missing.
    """
    X, y, X_test, y_test = _data()
    X[::7, [0, 4]] = np.nan
    X[::5, 1] = np.nan
    X[3::6, 2] = np.nan
    X_test[::3, 1] = np.nan
    X_test[1::4, 0] = np.nan
    X_test[2] = np.nan
    return X, y, X_test, y_test


def _fit(version, n_estimators=1, **params):
    """A model of the version under an explicit ``transforms``, fitted."""
    X, y, _, _ = _data()
    return lazy.CausiloQuantile(
        **{"transforms": ("none",), **params},
        n_estimators=n_estimators,
        version=version,
        device="cpu",
        progress=False,
    ).fit(X, y)


def _cases():
    """Tables for the views: ties, outliers, constants, gaps, overflow."""
    rng = np.random.default_rng(0)
    X = rng.lognormal(size=(200, 6))
    X[:, 1] = np.round(X[:, 1])
    X[:3, 2] = 80.0
    X[:, 4] = 3.0
    # Equal columns, which Causilo 1.5 sorts within each query row.
    X[:, 5] = X[:, 0]
    X[7, [0, 5]] = 0.0
    gaps = X.copy()
    gaps[rng.random(gaps.shape) < 0.1] = np.nan
    gaps[:, 3] = np.nan
    gaps[5, 3] = 1.0
    return {
        "ties and outliers": X,
        "gaps": gaps,
        "two rows": X[:2],
        "one row": X[:1],
        # A column with no present value, which one row keeps.
        "one row with gaps": gaps[:1],
        # Its sum of squares overflows float64.
        "huge": X * np.array([1.0, 1e160, 1.0, 1.0, 1.0, 1.0]),
        # A standard deviation of about 2e-3, over which a far query's
        # difference from the mean overflows float64.
        "narrow": X * np.array([1.0, 1.0, 1.0, 1e-3, 1.0, 1.0]),
    }


def _queries():
    """Queries for :func:`_cases`: a missing row, a far value, signed zeros."""
    query = np.random.default_rng(1).lognormal(size=(30, 6)) * 3
    query[0] = np.nan
    query[1, 0] = 1e3
    query[2, [0, 5]] = [-0.0, 0.0]
    return query


@pytest.mark.parametrize("name", ["ties and outliers", "gaps", "two rows"])
def test_the_none_view_is_upstreams_normalizer_to_the_float32_bit(name):
    pytest.importorskip("causilo")
    torch = pytest.importorskip("torch")
    from causilo.v1_0.data import normalization  # noqa: PLC0415

    context = _cases()[name][:, :5]
    query = _queries()[:, :5]
    fitted = normalization.Normalizer.fit(context, "none")
    views = causilo._none_view(torch.tensor(context), torch.tensor(query))
    for view, table in zip(views, (context, query), strict=True):
        np.testing.assert_array_equal(
            view.float().numpy(), fitted.transform(table)
        )


def test_the_none_view_gives_missing_values_no_gradient_and_others_finite():
    pytest.importorskip("causilo")
    torch = pytest.importorskip("torch")
    gaps = _cases()["gaps"][:, :5]
    context = torch.tensor(gaps, requires_grad=True)
    query = torch.tensor(gaps[:20] * 2, requires_grad=True)
    views = causilo._none_view(context, query)
    sum(view.nan_to_num().sum() for view in views).backward()
    for table in (context, query):
        assert table.grad.isfinite().all()
        assert (table.grad[table.isnan()] == 0).all()
        assert table.grad.abs().sum() > 0


_METHODS_10 = ["none", "rank2gaussian", "robust", "power"]
"""Causilo 1.0's views, in the order its members cycle through them."""


def _queries_10(context):
    """:func:`_queries`, the context's first rows, and a far negative value.

    The power of -1e300 overflows in a column of a power below 1, so the
    ``"power"`` view leaves it undefined.
    """
    query = np.vstack([_queries(), context[:5]])
    query[3, :3] = -1e300
    return query


@pytest.mark.parametrize("method", _METHODS_10)
@pytest.mark.parametrize("name", list(_cases()))
def test_each_10_view_is_upstreams_to_the_float32_bit(name, method):
    pytest.importorskip("causilo")
    torch = pytest.importorskip("torch")
    from causilo.v1_0.data import encoding  # noqa: PLC0415
    from causilo.v1_0.data import normalization  # noqa: PLC0415

    # Upstream's own tables: the columns it retains, laid out as its
    # encoder lays them out, by which numpy's sums round.
    schema, context = encoding.FeatureEncoder.fit(_cases()[name])
    query = schema.transform(_queries_10(_cases()[name]))
    fitted = normalization.Normalizer.fit(context, method)
    views = causilo._views_v1_0(
        torch.tensor(context), torch.tensor(query), [method]
    )[method]
    for view, table in zip(views, (context, query), strict=True):
        np.testing.assert_array_equal(
            view.float().numpy(), fitted.transform(table)
        )


@pytest.mark.parametrize("method", _METHODS_10)
def test_a_10_view_of_a_column_too_large_to_square_has_finite_gradients(
    method,
):
    pytest.importorskip("causilo")
    torch = pytest.importorskip("torch")
    context = _cases()["huge"]
    context_t = torch.tensor(context, requires_grad=True)
    query = torch.tensor(_queries_10(context), requires_grad=True)
    views = causilo._views_v1_0(context_t, query, [method])[method]
    sum(view.nan_to_num().sum() for view in views).backward()
    assert context_t.grad.isfinite().all() and query.grad.isfinite().all()


def test_the_10_power_view_leaves_an_overflowing_power_undefined():
    pytest.importorskip("causilo")
    torch = pytest.importorskip("torch")
    context = _cases()["ties and outliers"]
    query = torch.tensor(_queries_10(context))
    _, view = causilo._power_view(torch.tensor(context), query)
    assert view[3, :3].isnan().any()
    assert not view[~query.isnan()].isnan().all()


# A context of one row has one value per column to rank against, so its
# Gaussian ranks are constant: they have no gradient at all.
@pytest.mark.parametrize(
    ("name", "method"),
    [("gaps", method) for method in _METHODS_10]
    + [("one row with gaps", method) for method in ("none", "robust", "power")],
)
def test_the_10_views_give_missing_values_no_gradient_and_others_finite(
    name, method
):
    pytest.importorskip("causilo")
    torch = pytest.importorskip("torch")
    table = _cases()[name]
    context = torch.tensor(table, requires_grad=True)
    query = torch.tensor(_queries_10(table), requires_grad=True)
    view = causilo._views_v1_0(context, query, [method])[method]
    sum(part.nan_to_num().sum() for part in view).backward()
    for tensor in (context, query):
        assert tensor.grad.isfinite().all()
        assert (tensor.grad[tensor.isnan()] == 0).all()
    # The context's Gaussian ranks have no gradient, but the queries'
    # interpolation moves with the context's values.
    assert query.grad.abs().sum() > 0
    assert context.grad.abs().sum() > 0


@pytest.mark.parametrize("method", _METHODS_10)
def test_each_10_views_gradient_is_its_finite_difference(method):
    pytest.importorskip("causilo")
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    # Distinct values, a far outlier that the bounds compress, and gaps,
    # which stay missing as the values around them move.
    table = rng.lognormal(size=(40, 3))
    table[0, 1] = 60.0
    missing = torch.from_numpy(rng.random((40, 3)) < 0.1)
    query = rng.lognormal(size=(12, 3)) * 1.5

    def view(context, query):
        """The view of both tables, with a missing value as 0."""
        context = torch.where(missing, torch.nan, context)
        return tuple(
            part.nan_to_num()
            for part in causilo._views_v1_0(context, query, [method])[method]
        )

    # A finite difference of the power view fits the powers again, by
    # scipy's Brent search, to about 1.5e-8 of the power: a noise of that
    # over the step. A step of 1e-3 keeps it near 1e-5. Without the powers'
    # own term, the gradient of the queries' sum misses by 0.26, against a
    # largest gradient of 0.40.
    tolerances = {"eps": 1e-3, "atol": 1e-4} if method == "power" else {}
    assert torch.autograd.gradcheck(
        view,
        (
            torch.tensor(table, requires_grad=True),
            torch.tensor(query, requires_grad=True),
        ),
        **tolerances,
    )


def _queries_15(context):
    """:func:`_queries`, the context's first rows, and far values of each sign.

    A value of 1e306 standardized on a column of a scale below about 5e-3
    overflows float64: in the ``"narrow"`` case, in a constant column with
    gaps, which Causilo 1.5 keeps, and in a context of one row, whose
    scales are 1e-6.
    """
    query = np.vstack([_queries(), context[:5]])
    query[3] = 1e306
    query[4] = -1e306
    return query


def _views_15(context, query):
    """Causilo 1.5's three views of both tables, lazy's and upstream's.

    Returns:
        A tuple (ours, upstream's), each a list of a tuple (context, query)
        per view.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    from causilo.v1_5.data import columns as columns_lib  # noqa: PLC0415
    from causilo.v1_5.data import feature_views  # noqa: PLC0415

    columns = columns_lib.CanonicalColumns.fit(
        context, effective_rows=len(context)
    )
    fitted, views = feature_views.FeatureViews.fit_transform(
        columns.transform(context), view_count=3
    )
    query_views = fitted.transform(columns.transform(query))
    ours = causilo._views_v1_5(
        causilo._canonical(torch.tensor(context), columns),
        causilo._canonical(torch.tensor(query), columns),
        3,
    )
    return ours, list(zip(views, query_views, strict=True))


@pytest.mark.parametrize("name", list(_cases()))
def test_each_15_view_is_upstreams_to_the_float32_bit(name):
    context = _cases()[name]
    # Queries at the context's own values too, where the ranks interpolate
    # to a context value's midrank.
    ours, upstream = _views_15(context, _queries_15(context))
    for view, expected in zip(ours, upstream, strict=True):
        for table, table_expected in zip(view, expected, strict=True):
            np.testing.assert_array_equal(table.float().numpy(), table_expected)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_a_15_view_of_a_column_too_large_to_square_has_finite_gradients(
    index,
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    from causilo.v1_5.data import columns as columns_lib  # noqa: PLC0415

    table = _cases()["huge"]
    columns = columns_lib.CanonicalColumns.fit(table, effective_rows=len(table))
    context = torch.tensor(table, requires_grad=True)
    query = torch.tensor(np.vstack([_queries(), table[:5]]), requires_grad=True)
    view = causilo._views_v1_5(
        causilo._canonical(context, columns),
        causilo._canonical(query, columns),
        3,
    )[index]
    sum(part.nan_to_num().sum() for part in view).backward()
    assert context.grad.isfinite().all() and query.grad.isfinite().all()


@pytest.mark.parametrize("index", [0, 1, 2])
@pytest.mark.parametrize("name", ["narrow", "gaps"])
def test_a_15_view_of_a_query_too_far_to_standardize_has_finite_gradients(
    name, index
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    from causilo.v1_5.data import columns as columns_lib  # noqa: PLC0415

    table = _cases()[name]
    columns = columns_lib.CanonicalColumns.fit(table, effective_rows=len(table))
    context = torch.tensor(table, requires_grad=True)
    query = torch.tensor(_queries_15(table), requires_grad=True)
    view = causilo._views_v1_5(
        causilo._canonical(context, columns),
        causilo._canonical(query, columns),
        3,
    )[index]
    assert not view[1].isinf().any()
    sum(part.nan_to_num().sum() for part in view).backward()
    assert context.grad.isfinite().all() and query.grad.isfinite().all()


# A context of one row has one value per column to rank against, so its
# Gaussian ranks are constant: they have no gradient at all.
@pytest.mark.parametrize(
    ("name", "index"),
    [("gaps", 0), ("gaps", 1), ("gaps", 2)]
    + [("one row with gaps", 0), ("one row with gaps", 1)],
)
def test_the_15_views_give_missing_values_no_gradient_and_others_finite(
    name, index
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    from causilo.v1_5.data import columns as columns_lib  # noqa: PLC0415

    table = _cases()[name]
    columns = columns_lib.CanonicalColumns.fit(table, effective_rows=len(table))
    context = torch.tensor(table, requires_grad=True)
    query = torch.tensor(_queries(), requires_grad=True)
    view = causilo._views_v1_5(
        causilo._canonical(context, columns),
        causilo._canonical(query, columns),
        3,
    )[index]
    sum(part.nan_to_num().sum() for part in view).backward()
    # The context's Gaussian ranks have no gradient, but the queries'
    # interpolation moves with the context's values.
    for tensor in (context, query):
        assert tensor.grad.isfinite().all()
        assert (tensor.grad[tensor.isnan()] == 0).all()
        assert tensor.grad.abs().sum() > 0


# A unit of 2**530 puts column 1 beyond the square root of float64's
# largest value, so its standardization takes upstream's scaled moments;
# the finite difference stays relative, as the unit multiplies inside the
# view. The Gaussian ranks take no standardization, and at that unit the
# gradient of their interpolation's slope, about 1 / x**2, is subnormal, so
# they are checked at a unit of 1 only.
@pytest.mark.parametrize(
    ("index", "unit"),
    [(0, 1.0), (1, 1.0), (2, 1.0), (0, 2.0**530), (1, 2.0**530)],
)
def test_each_15_views_gradient_is_its_finite_difference(index, unit):
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    from causilo.v1_5.data import columns as columns_lib  # noqa: PLC0415

    rng = np.random.default_rng(3)
    # Distinct values, a far outlier that the bounds compress, and gaps,
    # which stay missing as the values around them move.
    table = rng.lognormal(size=(40, 3))
    table[0, 1] = 60.0
    missing = torch.from_numpy(rng.random((40, 3)) < 0.1)
    query = rng.lognormal(size=(12, 3)) * 1.5
    units = torch.tensor([1.0, unit, 1.0], dtype=torch.float64)
    columns = columns_lib.CanonicalColumns.fit(
        table * units.numpy(), effective_rows=40
    )

    def view(context, query):
        """The view of both tables, with a missing value as 0."""
        context = torch.where(missing, torch.nan, context * units)
        return tuple(
            part.nan_to_num()
            for part in causilo._views_v1_5(
                causilo._canonical(context, columns),
                causilo._canonical(query * units, columns),
                3,
            )[index]
        )

    assert torch.autograd.gradcheck(
        view,
        (
            torch.tensor(table, requires_grad=True),
            torch.tensor(query, requires_grad=True),
        ),
    )


# A step of 1e-6 leaves a query of 1e306 unchanged, so the finite
# difference checks the gradients of the far queries' views in the context
# only; the gradient of the identity view's tail in the query is checked
# against upstream's below.
@pytest.mark.parametrize("index", [0, 1, 2])
def test_each_15_views_gradient_at_a_far_query_is_its_finite_difference(
    index,
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    from causilo.v1_5.data import columns as columns_lib  # noqa: PLC0415

    rng = np.random.default_rng(3)
    # Column 2 has a standard deviation of about 2e-3.
    table = rng.lognormal(size=(40, 3)) * np.array([1.0, 1.0, 1e-3])
    missing = torch.from_numpy(rng.random((40, 3)) < 0.1)
    query = rng.lognormal(size=(12, 3)) * 1.5
    query[:2, 2] = [1e306, -1e306]
    columns = columns_lib.CanonicalColumns.fit(
        np.where(missing.numpy(), np.nan, table), effective_rows=40
    )

    def view(context, query):
        """The view of both tables, with a missing value as 0."""
        context = torch.where(missing, torch.nan, context)
        return tuple(
            part.nan_to_num()
            for part in causilo._views_v1_5(
                causilo._canonical(context, columns),
                causilo._canonical(query, columns),
                3,
            )[index]
        )

    assert torch.autograd.gradcheck(
        view,
        (
            torch.tensor(table, requires_grad=True),
            torch.tensor(query, requires_grad=True),
        ),
    )


def _far_query_table(name):
    """A context and queries whose column 2 overflows when standardized.

    In ``"narrow"`` column 2 has a standard deviation of about 2e-3 and the
    queries are 1e306 and -1e306. In ``"extreme"`` it is 1e307 with a gap,
    which Causilo 1.5 keeps: its sum overflows, so it takes the scaled
    moments, of a scale of 1e-6, and the queries 2e307 and 1.0 overflow
    on the halved path.

    Returns:
        A tuple (context, query), of shapes (60, 3) and (8, 3).
    """
    rng = np.random.default_rng(5)
    context = rng.lognormal(size=(60, 3))
    query = rng.lognormal(size=(8, 3)) * 2
    if name == "narrow":
        context[:, 2] *= 1e-3
        query[:2, 2] = [1e306, -1e306]
    else:
        context[:, 2] = 1e307
        context[3, 2] = np.nan
        query[:2, 2] = [2e307, 1.0]
    return context, query


# Upstream's identity view of a far query is the bound plus or minus
# log|x / 2 - c / 2| - log(s) + log(4), of the sign of x - c, so its
# gradient in x is 1 / 2 / |x / 2 - c / 2|; its robust view is 3 of the
# sign, before the bounds. The Gaussian ranks of "extreme" are refused
# (#648).
@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("name", ["narrow", "extreme"])
def test_15s_views_of_a_far_query_are_upstreams_with_its_tails_gradient(
    name, index
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    from causilo.v1_5.data import columns as columns_lib  # noqa: PLC0415
    from causilo.v1_5.data import feature_views  # noqa: PLC0415

    context, query = _far_query_table(name)
    columns = columns_lib.CanonicalColumns.fit(context, effective_rows=60)
    fitted, views = feature_views.FeatureViews.fit_transform(
        columns.transform(context), view_count=2
    )
    expected = (views[index], fitted.transform(columns.transform(query))[index])
    query_t = torch.tensor(query, requires_grad=True)
    ours = (causilo._identity_view, causilo._robust_view)[index](
        causilo._canonical(torch.tensor(context), columns),
        causilo._canonical(query_t, columns),
    )
    for table, table_expected in zip(ours, expected, strict=True):
        np.testing.assert_array_equal(
            table.detach().float().numpy(), table_expected
        )
    ours[1].nan_to_num().sum().backward()
    assert query_t.grad.isfinite().all()
    # Column 2's place among upstream's ordered columns.
    (place,) = np.flatnonzero(columns.transform(np.arange(3.0)[None])[0] == 2)
    center = fitted.blocks[0].center[place]
    half = np.abs(query[:2, 2] * 0.5 - center * 0.5)
    tail = 0.5 / half if index == 0 else 0.0
    np.testing.assert_allclose(query_t.grad[:2, 2], tail, rtol=1e-12)


@pytest.mark.parametrize(
    "params",
    [
        {"n_estimators": 1},
        {"n_estimators": 1, "kv_cache": False},
        {"n_estimators": 3, "bag_size": 50},
        {"n_estimators": 2, "transforms": ("quantile", "none")},
    ],
)
def test_the_pass_matches_predict_on_upstreams_network(random_network, params):
    torch = pytest.importorskip("torch")
    X, y, X_test, y_test = _data()
    model = lazy.CausiloQuantile(
        **{"transforms": ("none",), **params},
        version=random_network.version,
        device="cpu",
        progress=False,
    ).fit(X, y)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    # The network is float32: 1.0's cached context, and its query chunks,
    # which it sizes by the free memory, round apart from the pass.
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(X_test).mean(),
        rtol=0,
        atol=1e-5 * y.std(),
    )
    density.log_prob(torch.tensor(y_test)).sum().backward()
    for grad in (query.grad, context.grad):
        assert grad.isfinite().all() and grad.abs().sum() > 0
    # The constant column, which upstream drops, has no gradient, and the
    # column equal to another in the context has one.
    assert (query.grad[:, 3] == 0).all() and (context.grad[:, 3] == 0).all()
    assert query.grad[:, 4].abs().sum() > 0
    assert all(p.grad is None for p in random_network.networks[0].parameters())


def _assert_missing_values_have_no_gradient(*tables):
    """Each table's gradient is finite, 0 where it is missing, not all 0."""
    for table in tables:
        assert table.grad.isfinite().all()
        assert (table.grad[table.isnan()] == 0).all()
        assert table.grad[~table.isnan()].abs().sum() > 0


@pytest.mark.parametrize(
    "params",
    [
        {"n_estimators": 1},
        {"n_estimators": 1, "kv_cache": False},
        {"n_estimators": 3, "bag_size": 50},
    ],
)
def test_the_pass_reads_missing_values_as_predict_does_with_no_gradient(
    random_network, params
):
    torch = pytest.importorskip("torch")
    X, y, X_test, y_test = _gaps()
    model = lazy.CausiloQuantile(
        transforms=("none",),
        **params,
        version=random_network.version,
        device="cpu",
        progress=False,
    ).fit(X, y)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(X_test).mean(),
        rtol=0,
        atol=1e-5 * y.std(),
    )
    density.log_prob(torch.tensor(y_test)).sum().backward()
    _assert_missing_values_have_no_gradient(query, context)


def test_a_constant_context_with_missing_values_reads_the_cache_as_predict(
    random_network,
):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _gaps()
    model = _fit(random_network.version)
    model.fit(X, y)
    query = torch.tensor(X_test, requires_grad=True)
    with _differentiable.constant_context():
        density = model._differentiable_density(query, torch.tensor(X), y)
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(X_test).mean(),
        rtol=0,
        atol=1e-6 * y.std(),
    )
    density.mean().sum().backward()
    assert query.grad.isfinite().all()
    assert (query.grad[query.isnan()] == 0).all()


def test_a_constant_context_reads_upstreams_cache_as_predict_does(
    random_network,
):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _data()
    model = _fit(random_network.version, n_estimators=2)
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
    model = _fit(random_network.version)
    expected = model.predict_distribution(X_test).mean()
    restored = pickle.loads(pickle.dumps(model))
    density = restored._differentiable_density(
        torch.tensor(X_test), torch.tensor(X), y
    )
    np.testing.assert_allclose(
        density.mean().numpy(), expected, rtol=0, atol=1e-6 * y.std()
    )


@pytest.mark.parametrize(
    "check",
    [
        "the_gradient_pass_matches_predict",
        "the_gradient_pass_reads_missing_values",
        "the_gradient_pass_follows_a_context_that_moves",
        "explain_gives_gradients",
    ],
)
def test_lazys_gradient_checks_pass_on_upstreams_network(random_network, check):
    testing.backend_checks(
        "causilo", version=random_network.version, n_estimators=2, device="cpu"
    )[check]()


def test_a_version_without_a_pass_is_refused_before_it_runs(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(
        causilo.CausiloQuantile, "differentiable_versions", ("v1.0",)
    )
    X, y, X_test, _ = _data()
    model = fakes.Backend("causilo", monkeypatch)(
        version="v1.5", transforms=("none",), outlier_threshold=None
    ).fit(X, y)
    with pytest.raises(NotImplementedError, match="v1.5 has no differentiable"):
        model._differentiable_density(torch.tensor(X_test), torch.tensor(X), y)


def test_lazys_gradient_checks_skip_a_version_without_a_pass(monkeypatch):
    monkeypatch.setattr(
        causilo.CausiloQuantile, "differentiable_versions", ("v1.0",)
    )
    fakes.install("causilo", monkeypatch)
    check = testing.backend_checks(
        "causilo", version="v1.5", n_estimators=2, device="cpu"
    )["the_gradient_pass_matches_predict"]
    with pytest.raises(unittest.SkipTest, match="v1.5 has no differentiable"):
        check()


def test_the_pass_reads_the_targets_it_is_given(random_network):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _data()
    model = _fit(random_network.version)
    context, query = torch.tensor(X), torch.tensor(X_test)
    density = model._differentiable_density(query, context, y)
    # Upstream standardizes the targets, so a shift moves every quantile.
    shifted = model._differentiable_density(query, context, y + 10.0)
    np.testing.assert_allclose(
        shifted.mean().numpy(), density.mean().numpy() + 10.0, atol=1e-9
    )


_OWN_RECIPE = [
    {},
    {"n_estimators": 4},
    {"n_estimators": 6},
    {"n_estimators": 16},
    {"kv_cache": False},
    {"n_estimators": 3, "bag_size": 50},
]
"""Fits of each version's own recipe: the default ensemble of 8 members, 4,
6, 16, no cache, and bags, each of which runs every member as upstream's.
In Causilo 1.5, 8 members trim two at each end, 4 read one view less, and 6
read one of Gaussian ranks; in Causilo 1.0, 4 members read each view once,
and 6 read two views twice."""


def _plan(model):
    """What a fit of the own recipe fixed by its context and seed.

    Causilo 1.5's order of the columns, or Causilo 1.0's members.
    """
    dataset = causilo._dataset(model.handles_[0].regressor)
    plan = getattr(dataset, "columns", None)
    return dataset.members if plan is None else tuple(plan.order)


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("params", _OWN_RECIPE)
def test_the_own_recipe_pass_matches_predict_on_upstreams_network(
    random_network, params, gaps
):
    torch = pytest.importorskip("torch")
    X, y, X_test, y_test = _gaps() if gaps else _data()
    model = lazy.CausiloQuantile(
        **params, version=random_network.version, device="cpu", progress=False
    ).fit(X, y)
    expected = model.predict_distribution(X_test).mean()
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    # Measured within 5e-16 of the targets' spread in 1.0 on a CPU, with
    # every member count here; the tolerance leaves room for float32 kernels
    # that round apart on other platforms.
    np.testing.assert_allclose(
        density.mean().detach().numpy(), expected, rtol=0, atol=1e-6 * y.std()
    )
    density.log_prob(torch.tensor(y_test)).sum().backward()
    _assert_missing_values_have_no_gradient(query, context)
    # The constant column, which upstream drops, has no gradient.
    assert (query.grad[:, 3] == 0).all() and (context.grad[:, 3] == 0).all()
    assert all(p.grad is None for p in random_network.networks[0].parameters())
    with _differentiable.constant_context():
        cached = model._differentiable_density(
            torch.tensor(X_test), torch.tensor(X), y
        )
    np.testing.assert_allclose(
        cached.mean().numpy(), expected, rtol=0, atol=1e-6 * y.std()
    )


@pytest.mark.parametrize("version", ["v1.5"])
@pytest.mark.parametrize("n_estimators", [2, 3])
def test_15s_untrimmed_own_recipe_pass_gives_predicts_every_quantile(
    random_network, n_estimators
):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _gaps()
    model = lazy.CausiloQuantile(
        n_estimators=n_estimators, version="v1.5", device="cpu", progress=False
    ).fit(X, y)
    plan = causilo._dataset(model.handles_[0].regressor).ensemble
    # A member with its target flipped, and no trim, which would hide a
    # quantile function that is not reversed.
    assert plan.trim_count == 0 and (plan.target_signs < 0).any()
    density = model._differentiable_density(
        torch.tensor(X_test), torch.tensor(X), y
    )
    np.testing.assert_allclose(
        density.locs.numpy(),
        model.predict_distribution(X_test).locs,
        rtol=0,
        atol=1e-6 * y.std(),
    )


@pytest.mark.parametrize("version", ["v1.5"])
@pytest.mark.parametrize("members", [[0, 2, 5], [1, 2, 4, 6]])
def test_15s_pass_of_some_members_trims_as_upstream_trims_as_many(
    random_network, members
):
    # Upstream drops one member at each end of each level for every four:
    # two of 8, none of 3 and one of 4.
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _data()
    model = lazy.CausiloQuantile(
        n_estimators=8, version="v1.5", device="cpu", progress=False
    ).fit(X, y)
    args = (torch.tensor(X_test), torch.tensor(X), y)
    singles = np.array(
        [
            model._differentiable_density(*args, members=[m]).locs.numpy()
            for m in members
        ]
    )
    cut = len(members) // 4
    kept = np.sort(singles, axis=0)[cut : len(members) - cut]
    np.testing.assert_allclose(
        model._differentiable_density(*args, members=members).locs.numpy(),
        kept.mean(axis=0),
        rtol=0,
        atol=1e-12 * y.std(),
    )


def test_the_own_recipe_follows_a_context_that_moves(random_network):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _gaps()
    model = lazy.CausiloQuantile(
        version=random_network.version, device="cpu", progress=False
    ).fit(X, y)
    model._check_differentiable(context_moves=True)
    moved = X * 1.5 + 0.2
    # The constant column varies, and the two equal columns part, so that
    # upstream retains, orders and signs the columns otherwise.
    moved[:, 3] = np.random.default_rng(5).normal(size=len(X))
    moved[:, 4] = np.where(np.isnan(X[:, 4]), np.nan, -(X[:, 2] ** 2))
    context = torch.tensor(moved, requires_grad=True)
    density = model._differentiable_density(
        torch.tensor(X_test), context, y, context_moves=True
    )
    density.mean().sum().backward()
    assert context.grad.isfinite().all()
    assert context.grad[~context.isnan()].abs().sum() > 0
    # Upstream's plan, views and members fitted on the moved context.
    refit = lazy.CausiloQuantile(
        version=random_network.version, device="cpu", progress=False
    ).fit(moved, y)
    assert _plan(refit) != _plan(model)
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        refit.predict_distribution(X_test).mean(),
        rtol=0,
        atol=1e-6 * y.std(),
    )


@pytest.mark.parametrize("version", ["v1.5"])
def test_smoothing_15s_own_recipe_keeps_its_means_close(random_network):
    torch = pytest.importorskip("torch")
    X, y, X_test, y_test = _gaps()
    model = lazy.CausiloQuantile(
        version="v1.5", device="cpu", progress=False
    ).fit(X, y)
    query = torch.tensor(X_test, requires_grad=True)
    with _differentiable.smoothed_ranks(1):
        density = model._differentiable_density(query, torch.tensor(X), y)
    density.log_prob(torch.tensor(y_test)).sum().backward()
    _assert_missing_values_have_no_gradient(query)
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(X_test).mean(),
        rtol=0,
        atol=0.1 * y.std(),
    )


def _own_recipe_gradients(model, cached=False):
    """The own-recipe pass's means and gradients on :func:`_gaps`.

    Smoothed ranks (Causilo 1.5's), so the backward pass must run each
    batch again with the smoothing of the forward pass. Under ``cached``,
    the context is a constant, which each batch encodes into upstream's
    cache.
    """
    torch = pytest.importorskip("torch")
    X, y, X_test, y_test = _gaps()
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=not cached)
    with (
        _differentiable.smoothed_ranks(4),
        _differentiable.constant_context()
        if cached
        else contextlib.nullcontext(),
    ):
        density = model._differentiable_density(query, context, y)
    density.log_prob(torch.tensor(y_test)).sum().backward()
    grads = [query.grad] if cached else [query.grad, context.grad]
    return [density.mean().detach(), *grads]


@pytest.mark.parametrize("cached", [False, True])
def test_checkpointed_member_batches_give_the_unbatched_gradients(
    random_network, monkeypatch, cached
):
    torch = pytest.importorskip("torch")
    from torch.utils import checkpoint  # noqa: PLC0415

    X, y, _, _ = _gaps()
    model = lazy.CausiloQuantile(
        version=random_network.version, device="cpu", progress=False
    ).fit(X, y)
    batched = _own_recipe_gradients(model, cached)
    # The same batches, kept until the backward pass.
    with monkeypatch.context() as patch:
        patch.setattr(
            checkpoint,
            "checkpoint",
            lambda run, *args, use_reentrant: run(*args),
        )
        kept = _own_recipe_gradients(model, cached)
        # All 8 members in one batch, which rounds apart in float32.
        patch.setattr(causilo, "_MEMBER_BATCH", 8)
        whole = _own_recipe_gradients(model, cached)
    # Of the largest gradient. The batch of 8 runs SiLU on larger tensors,
    # which split into chunks with scalar tails where one member's do not
    # (_SPLIT_ROUNDING). With SiLU held at one thread, or computed in
    # float64, the two agree exactly at 3 to 8 threads. On an AMD Ryzen 7
    # 9800X3D (AVX512) at 1 to 8 threads, 1.5 measured up to 1.1e-5 (at 3
    # threads only) and 2.2e-6 under the cache, and 1.0 measured 0;
    # GitHub's Linux runner measured 4.8e-5 for 1.0. Moving one to eight
    # SiLU outputs of each call in the batch of 8 by an ulp, over 30 draws,
    # moved the gradients by up to 6.2e-5 in 1.5 and 3.1e-5 in 1.0.
    rounding = 1e-4
    for part, kept_part, whole_part in zip(batched, kept, whole, strict=True):
        torch.testing.assert_close(part, kept_part, rtol=0, atol=0)
        torch.testing.assert_close(
            part,
            whole_part,
            rtol=0,
            atol=rounding * float(whole_part.abs().max()),
        )


def test_the_pass_reads_upstreams_budget_once_for_forward_and_backward(
    random_network, monkeypatch
):
    torch = pytest.importorskip("torch")
    release = random_network.version.replace(".", "_")
    chunks = pytest.importorskip(f"causilo.{release}.execution.chunks")
    X, y, _, _ = _gaps()
    model = lazy.CausiloQuantile(
        version=random_network.version, device="cpu", progress=False
    ).fit(X, y)
    calls = []

    def changing(device):
        """A budget of 1 byte, the smallest chunks, then one of a TiB."""
        calls.append(device)
        return 1 if len(calls) == 1 else 2**40

    monkeypatch.setattr(chunks, "execution_budget", changing)
    changed = _own_recipe_gradients(model)
    # Forward and backward read the first budget, kept on the pass.
    assert len(calls) == 1
    monkeypatch.setattr(chunks, "execution_budget", lambda device: 1)
    smallest = _own_recipe_gradients(model)
    for part, expected in zip(changed, smallest, strict=True):
        torch.testing.assert_close(part, expected, rtol=0, atol=0)


@pytest.mark.parametrize("version", ["v1.5"])
def test_15s_pass_caches_on_the_device_and_streams_no_layer_outside_predict(
    random_network, monkeypatch
):
    torch = pytest.importorskip("torch")
    runner = pytest.importorskip("causilo.v1_5.execution.runner")
    chunks = pytest.importorskip("causilo.v1_5.execution.chunks")
    calls = []

    def spy(name, upstream):
        """Upstream's function, recording each call by ``name``."""

        def recorded(*args, **kwargs):
            calls.append(name)
            return upstream(*args, **kwargs)

        return recorded

    for name in ("build_cache", "_build_cache_direct"):
        monkeypatch.setattr(
            runner.ModelRunner,
            name,
            spy(name, getattr(runner.ModelRunner, name)),
        )
    monkeypatch.setattr(
        chunks,
        "streamable_layers",
        spy("streamable_layers", chunks.streamable_layers),
    )
    X, y, X_test, _ = _gaps()
    model = lazy.CausiloQuantile(
        n_estimators=2, version="v1.5", device="cpu", progress=False
    ).fit(X, y)
    # Upstream's own fit chooses its cache, which it may keep on the host.
    assert "build_cache" in calls
    calls.clear()
    with _differentiable.constant_context():
        model._differentiable_density(
            torch.tensor(X_test, requires_grad=True), torch.tensor(X), y
        ).mean().sum().backward()
    # The pass's caches, in the forward pass and again in the backward,
    # are upstream's direct ones, on the device, and none is streamed.
    assert calls == ["_build_cache_direct"] * 4
    calls.clear()
    model.predict_distribution(X_test)
    # Upstream's own predict still asks whether to stream.
    assert "streamable_layers" in calls


@pytest.mark.parametrize(
    "check",
    [
        "the_gradient_pass_matches_predict",
        "the_gradient_pass_reads_missing_values",
        "the_gradient_pass_follows_a_context_that_moves",
        "explain_gives_gradients",
    ],
)
def test_lazys_gradient_checks_pass_on_the_own_recipe(random_network, check):
    testing.backend_checks(
        "causilo",
        version=random_network.version,
        transforms="auto",
        device="cpu",
    )[check]()


def _ranks_15(values, context, n_points, whole=True):
    """Upstream's 1.5 ranks of values in one column, exact and smoothed.

    Args:
        values: The query values, shape (n_queries,).
        context: The context values, shape (n_context,).
        n_points: The points of each path among the queries.
        whole: Whether upstream ranks the context rows and the queries, as
            in a whole pass, or the queries alone, as against a cache.

    Returns:
        A tuple (exact, smoothed) of the queries' ranks, each of shape
        (n_queries,).
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    from causilo.v1_5.nn import ecdf  # noqa: PLC0415
    from causilo.v1_5.nn import embeddings  # noqa: PLC0415

    causilo._install_graph_hooks()
    cells = torch.tensor(np.concatenate([context, values]), dtype=torch.float32)
    cells = cells[None, :, None]
    fitted = ecdf.fit_ecdf_context(cells, len(context))
    if not whole:
        cells = cells[:, len(context) :]
    queries = slice(len(cells[0]) - len(values), None)
    exact = embeddings.ecdf_ranks(cells, fitted)[0, queries, 0]
    graph = causilo._GraphPass(len(context), len(values), n_points)
    with causilo._graph_pass(graph):
        soft = embeddings.ecdf_ranks(cells, fitted)[0, queries, 0]
    return exact.numpy(), soft.numpy()


@pytest.mark.parametrize("n_missing", [0, 5])
def test_15s_smoothed_ranks_are_continuous_and_tend_to_its_exact_ranks(
    n_missing,
):
    # Three rows tie at the minimum and four at the maximum. Upstream ranks
    # among the 10 present values; missing ones, if any, are interleaved.
    context = np.insert(
        np.array([0.0, 0, 0, 1, 2, 3, 4, 4, 4, 4]),
        np.arange(n_missing) * 2,
        np.nan,
    )
    values = np.arange(-2.0, 6.0, 0.001) + 0.0005
    # 5 distinct values a gap of 1 apart: h = 1/2 at one step.
    exact, soft = _ranks_15(values, context, 1)
    # The steepest slope is (4 phi(0) / h) / 10 rows, below 0.33 a unit.
    assert np.abs(np.diff(soft)).max() < 0.001
    # Upstream's rank is 0 below the range and 1 above it; three bandwidths
    # beyond, the smoothed rank is within 4 Phi(-3) / 10 rows of it.
    far = (values < -1.5) | (values > 5.5)
    np.testing.assert_array_equal(exact[far], values[far] > 0)
    np.testing.assert_allclose(soft[far], exact[far], atol=6e-4)
    # As h goes to 0, it is upstream's everywhere, the extremes included:
    # paths that stay put over 10**6 points have h = 5 / (2 (10**6 - 1)).
    values = np.array([-1.0, 0.0, 0.5, 2.5, 4.0, 5.0])
    exact, soft = _ranks_15(np.tile(values, 10**6), context, 10**6)
    np.testing.assert_allclose(soft, exact, atol=1e-5)


def test_15s_queries_ranked_against_a_cache_get_the_whole_passs_ranks():
    rng = np.random.default_rng(0)
    context = np.round(rng.normal(size=50), 1)
    # Three paths of 4 points, point by point, as explain lays them out.
    values = (np.linspace(-2, 2, 4)[:, None] * rng.normal(size=3) + 0.3).ravel()
    exact, whole = _ranks_15(values, context, 4)
    _, alone = _ranks_15(values, context, 4, whole=False)
    np.testing.assert_array_equal(alone, whole)
    assert not np.array_equal(whole, exact)


def test_smoothing_changes_15s_query_gradient_and_nothing_outside_it(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    fake_causilo.install_random_network(monkeypatch, tmp_path, "v1.5")
    X, y, X_test, y_test = _data()
    model = _fit("v1.5")
    expected = model.predict_distribution(X_test).mean()

    def gradient():
        """The pass's means and the gradient of its log-likelihood."""
        query = torch.tensor(X_test, requires_grad=True)
        density = model._differentiable_density(query, torch.tensor(X), y)
        density.log_prob(torch.tensor(y_test)).sum().backward()
        return density.mean().detach().numpy(), query.grad.numpy()

    means, exact = gradient()
    with _differentiable.smoothed_ranks(1):
        smoothed_means, smoothed = gradient()
        # Upstream's own predict ranks exactly, whatever the context.
        np.testing.assert_array_equal(
            model.predict_distribution(X_test).mean(), expected
        )
    assert np.isfinite(smoothed).all()
    assert not np.allclose(smoothed, exact)
    # Smoothed ranks stay close to the exact ones.
    np.testing.assert_allclose(
        smoothed_means, means, rtol=0, atol=0.1 * y.std()
    )
    # Outside the block the ranks are exact again.
    again_means, again = gradient()
    np.testing.assert_array_equal(again, exact)
    np.testing.assert_array_equal(again_means, means)
    np.testing.assert_allclose(means, expected, rtol=0, atol=1e-6 * y.std())


def test_15s_pass_is_the_same_when_upstream_runs_each_stage_in_chunks(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    chunks = pytest.importorskip("causilo.v1_5.execution.chunks")
    fake_causilo.install_random_network(monkeypatch, tmp_path, "v1.5")
    model = _fit("v1.5")
    X, y, X_test, _ = _data()

    def run():
        """The pass's means, and the gradients of their sum."""
        query = torch.tensor(X_test, requires_grad=True)
        context = torch.tensor(X, requires_grad=True)
        mean = model._differentiable_density(query, context, y).mean()
        mean.sum().backward()
        return mean.detach(), query.grad, context.grad

    whole = run()
    budgets = []
    # A budget of one byte makes upstream run every stage in its smallest
    # chunks, which it copies into one buffer.
    monkeypatch.setattr(
        chunks, "execution_budget", lambda device: budgets.append(device) or 1
    )
    chunked = run()
    assert budgets
    # The network is float32, and a chunk's matrix products can sum in
    # another order: the means within 1e-6 of the targets' spread, and the
    # gradients, which the backward pass rounds again, within 1e-5 of the
    # largest gradient (GitHub's runners measured 2.5e-6).
    for part, whole_part, scale in zip(
        chunked,
        whole,
        (
            1e-6 * y.std(),
            1e-5 * whole[1].abs().max(),
            1e-5 * whole[2].abs().max(),
        ),
        strict=True,
    ):
        torch.testing.assert_close(part, whole_part, rtol=0, atol=float(scale))


def _smoothed_15(values, context, n_points):
    """Upstream's 1.5 smoothed ranks of values in one column, with gradients.

    Args:
        values: The query values, shape (n_queries,), NaN where missing.
        context: The context values, shape (n_context,), NaN where missing.
        n_points: The points of each path among the queries.

    Returns:
        A tuple (smoothed, gradient) of the queries' ranks and the gradient
        of their sum (missing ranks left out) for each query value, each of
        shape (n_queries,).
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    from causilo.v1_5.nn import ecdf  # noqa: PLC0415
    from causilo.v1_5.nn import embeddings  # noqa: PLC0415

    causilo._install_graph_hooks()
    queries = torch.tensor(values, dtype=torch.float32, requires_grad=True)
    cells = torch.cat([torch.tensor(context, dtype=torch.float32), queries])
    cells = cells[None, :, None]
    fitted = ecdf.fit_ecdf_context(cells, len(context))
    graph = causilo._GraphPass(len(context), len(values), n_points)
    with causilo._graph_pass(graph):
        soft = embeddings.ecdf_ranks(cells, fitted)[0, len(context) :, 0]
    soft.nan_to_num().sum().backward()
    return soft.detach().numpy(), queries.grad.numpy()


def test_15s_smoothed_ranks_with_missing_context_values_rank_the_present_ones():
    rng = np.random.default_rng(0)
    present = np.round(rng.normal(size=40), 1)
    # Half the column missing, at random rows.
    gaps = np.full(80, np.nan)
    gaps[np.sort(rng.choice(80, size=40, replace=False))] = present
    values = np.linspace(-3.0, 3.0, 61) + 0.01
    values[::10] = np.nan
    soft, grad = _smoothed_15(values, present, 1)
    soft_gaps, grad_gaps = _smoothed_15(values, gaps, 1)
    np.testing.assert_allclose(soft_gaps, soft, rtol=0, atol=1e-6)
    np.testing.assert_allclose(grad_gaps, grad, rtol=1e-6, atol=0)
    # A missing query value keeps upstream's missing rank, with no gradient.
    missing = np.isnan(values)
    assert np.isnan(soft_gaps[missing]).all()
    assert np.isfinite(soft_gaps[~missing]).all()
    assert (grad_gaps[missing] == 0).all() and np.isfinite(grad_gaps).all()
    inside = (values > present.min()) & (values < present.max())
    assert (grad_gaps[inside] > 0).all()


def test_15s_smoothed_ranks_of_a_column_of_one_present_value_are_exact():
    values = np.array([1.0, 2.0, 3.0, np.nan])
    soft, grad = _smoothed_15(values, np.array([2.0, np.nan, 2.0, np.nan]), 1)
    # Upstream's midranks among the two present values: no gap to smooth.
    np.testing.assert_array_equal(soft, [0.0, 0.5, 1.0, np.nan])
    assert (grad == 0).all()


def test_15s_smoothed_ranks_of_a_column_with_no_present_value_are_missing():
    soft, grad = _smoothed_15(
        np.array([0.0, 1.0, np.nan]), np.full(4, np.nan), 1
    )
    assert np.isnan(soft).all()
    assert (grad == 0).all()


def test_15s_smoothed_ranks_give_missing_values_no_gradient_in_the_pass(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    fake_causilo.install_random_network(monkeypatch, tmp_path, "v1.5")
    X, y, X_test, y_test = _gaps()
    model = _fit("v1.5")
    model.fit(X, y)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    with _differentiable.smoothed_ranks(1):
        density = model._differentiable_density(query, context, y)
        density.log_prob(torch.tensor(y_test)).sum().backward()
    _assert_missing_values_have_no_gradient(query, context)
    # Smoothed ranks stay close to the exact ones.
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(X_test).mean(),
        rtol=0,
        atol=0.1 * y.std(),
    )


_SPLIT_ROUNDING = 2e-5
"""How far the pass's means may round from predict's on the checkpoints, of
the targets' spread, where the two run the network on tensors of different
sizes: a context on the graph against upstream's cache, or one member at a
time against upstream's batch of them.

Torch's CPU SiLU splits a tensor among the threads in chunks of a size set
by the tensor's size and the thread count, and runs each chunk's last few
elements through its scalar kernel rather than its vector one; the two
round apart by up to an ulp. Between tensors of different sizes these
choices differ, and an ulp in a few activations reaches the means. With
SiLU alone held at one thread, both sides equal their 1-thread values
exactly, at 8 and 16 threads. On an AMD Ryzen 7 9800X3D (AVX512) at 1 to
16 threads the gap is at most 2.8e-6, at 8 and 16 threads only. Moving one
to eight SiLU outputs of a call by an ulp, over 30 draws, moved the means by
up to 1.5e-5, which bounds this rounding on a machine of another vector width
or core count. Where the two run tensors of the same sizes, the rounding
cancels and 1e-6 holds.
"""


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


@pytest.mark.checkpoint
@pytest.mark.parametrize("kv_cache", [False, True])
def test_15s_pass_matches_predict_on_the_checkpoint(kv_cache):
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    X, y, X_test, y_test = _data(n_rows=100)
    # Three columns, two of them equal in the context.
    X, X_test = X[:, [0, 1, 4]], X_test[:, [0, 1, 4]]
    model = lazy.CausiloQuantile(
        n_estimators=1,
        version="v1.5",
        device="cpu",
        progress=False,
        kv_cache=kv_cache,
        transforms=("none",),
    ).fit(X, y)
    expected = model.predict_distribution(X_test).mean()
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    # A context on the graph runs upstream's direct path, and predict its
    # cache, which round apart (_SPLIT_ROUNDING).
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        expected,
        rtol=0,
        atol=(_SPLIT_ROUNDING if kv_cache else 1e-6) * y.std(),
    )
    density.log_prob(torch.tensor(y_test)).sum().backward()
    for grad in (query.grad, context.grad):
        assert grad.isfinite().all() and grad.abs().sum() > 0
    assert all(p.grad is None for p in model._network().parameters())
    with _differentiable.constant_context():
        cached = model._differentiable_density(
            torch.tensor(X_test), torch.tensor(X), y
        )
    np.testing.assert_allclose(
        cached.mean().numpy(), expected, rtol=0, atol=1e-6 * y.std()
    )


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    ("version", "kv_cache"), [("v1.0", False), ("v1.5", True)]
)
def test_the_pass_reads_missing_values_as_predict_does_on_the_checkpoint(
    version, kv_cache
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    X, y, X_test, y_test = _gaps()
    model = lazy.CausiloQuantile(
        n_estimators=1,
        version=version,
        device="cpu",
        progress=False,
        kv_cache=kv_cache,
        transforms=("none",),
    ).fit(X, y)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    # As in test_15s_pass_matches_predict_on_the_checkpoint.
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        model.predict_distribution(X_test).mean(),
        rtol=0,
        atol=(_SPLIT_ROUNDING if kv_cache else 1e-6) * y.std(),
    )
    density.log_prob(torch.tensor(y_test)).sum().backward()
    _assert_missing_values_have_no_gradient(query, context)
    assert all(p.grad is None for p in model._network().parameters())


@pytest.mark.checkpoint
@pytest.mark.parametrize("version", _VERSIONS)
@pytest.mark.parametrize(("kv_cache", "gaps"), [(True, False), (False, True)])
def test_the_own_recipe_pass_matches_predict_on_the_checkpoint(
    version, kv_cache, gaps
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("causilo")
    X, y, X_test, y_test = _gaps() if gaps else _data(n_rows=100)
    # Three columns, two of them equal in the context.
    X, X_test = X[:, [0, 1, 4]], X_test[:, [0, 1, 4]]
    model = lazy.CausiloQuantile(
        version=version, device="cpu", progress=False, kv_cache=kv_cache
    ).fit(X, y)
    expected = model.predict_distribution(X_test).mean()
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    # A context on the graph runs upstream's direct path, whose float32
    # rounding differs from its cache's: upstream's own predict differs by
    # up to 8e-7 of the targets' spread with and without it. Through the
    # same path, the pass runs the members one at a time and predict
    # batches them, which round apart (_SPLIT_ROUNDING).
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        expected,
        rtol=0,
        atol=(1e-5 if kv_cache else _SPLIT_ROUNDING) * y.std(),
    )
    density.log_prob(torch.tensor(y_test)).sum().backward()
    _assert_missing_values_have_no_gradient(query, context)
    assert all(p.grad is None for p in model._network().parameters())
    if kv_cache:
        with _differentiable.constant_context():
            cached = model._differentiable_density(
                torch.tensor(X_test), torch.tensor(X), y
            )
        np.testing.assert_allclose(
            cached.mean().numpy(), expected, rtol=0, atol=1e-6 * y.std()
        )


def test_predict_is_the_same_before_and_after_a_differentiable_pass(
    random_network,
):
    torch = pytest.importorskip("torch")
    X, y, X_test, _ = _gaps()
    model = lazy.CausiloQuantile(
        n_estimators=2,
        version=random_network.version,
        transforms=("none",),
        outlier_threshold=None,
        device="cpu",
        progress=False,
    ).fit(X, y)
    # Upstream's own kernels, chosen by whether a weight collects a gradient,
    # round differently in float32, so the network is frozen as it loads.
    before = model.predict_distribution(X_test).locs
    model._differentiable_density(
        torch.tensor(X_test, requires_grad=True), torch.tensor(X), y
    ).mean().sum().backward()
    np.testing.assert_array_equal(
        model.predict_distribution(X_test).locs, before
    )
