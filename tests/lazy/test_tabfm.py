# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabFM's differentiable forward pass.

The hermetic test runs upstream's classifier on the fake backbone
(tests/lazy/fakes/tabfm.py); the last loads TabFM on the CPU, and runs only
with ``LAZY_RUN_CHECKPOINT_TESTS=1``.
"""

import fakes
import numpy as np
import pytest

import lazy
from lazy.models import _differentiable
from lazy.models import _icl_stream
from lazy.models import tabfm

_PLAIN = {"transforms": ("none",), "outlier_threshold": None}
"""A recipe without TabFM's own norm methods or clip."""


def _density_and_reference(model, X, y, X_test, y_test):
    """The differentiable log-density at ``y_test``, and predict's density.

    Returns:
        A tuple (log_density, reference, query, context), the last two the
        tensors that collect the gradients.
    """
    torch = pytest.importorskip("torch")
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    log_density = model._differentiable_density(query, context, y).log_prob(
        y_test
    )
    reference = np.diag(model.predict_distribution(X_test).pdf(y_test))
    return log_density, reference, query, context


def _has_gradients(*tensors):
    """Whether each tensor collected a finite, non-zero gradient."""
    return all(
        bool(t.grad.isfinite().all()) and bool(t.grad.abs().sum() > 0)
        for t in tensors
    )


def _skewed_with_outlier(X):
    """``X`` with a skewed column and an outlier that the clip bends."""
    X = X.copy()
    X[:, 1] = np.exp(2 * X[:, 1])
    X[3, 2] = 30.0
    return X


@pytest.mark.parametrize(
    ("n_dither", "gaps", "recipe"),
    [
        (1, False, _PLAIN),
        (2, False, _PLAIN),
        (1, True, _PLAIN),
        (1, False, {}),
        (2, True, {}),
    ],
)
def test_the_differentiable_pass_matches_predict_and_has_gradients(
    monkeypatch, n_dither, gaps, recipe
):
    # Three classes per level, so that a class shift undone the wrong way
    # shows, and three members, each with its own column order; under
    # TabFM's own recipe, "none" and "power" members and the clip.
    rng = np.random.default_rng(4)
    X = _skewed_with_outlier(rng.normal(size=(70, 3)))
    if gaps:
        X = fakes.with_gaps(np.random.default_rng(11), X)
    y = np.nan_to_num(X[:, 0]) + 0.3 * rng.normal(size=70)
    model = fakes.install("tabfm", monkeypatch)(
        n_estimators=3,
        n_coarse_bins=3,
        n_fine_bins=3,
        n_dither=n_dither,
        device="cpu",
        progress=False,
        **recipe,
    ).fit(X[:60], y[:60])
    log_density, reference, query, context = _density_and_reference(
        model, X[:60], y[:60], X[60:], y[60:]
    )
    # The fake's logits are float32 on both paths.
    np.testing.assert_allclose(
        log_density.exp().detach().numpy(), reference, rtol=1e-5
    )
    # The members' features and logits are predict's to the bit, so the
    # means differ by the float64 rounding of the levels' products.
    density = model._differentiable_density(
        query.detach(), context.detach(), y[:60]
    )
    np.testing.assert_allclose(
        density.mean().numpy(),
        model.predict_distribution(X[60:]).mean(),
        rtol=0,
        atol=1e-14 * y.std(),
    )
    log_density.sum().backward()
    assert _has_gradients(query, context)
    assert model._network().scale.grad is None
    if gaps:
        assert (query.grad.numpy()[np.isnan(X[60:])] == 0).all()


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    ("n_dither", "recipe"), [(1, _PLAIN), (2, _PLAIN), (1, {})]
)
def test_the_differentiable_pass_matches_predict_on_the_checkpoint(
    n_dither, recipe
):
    # Small, since loading the checkpoint alone takes about 13 GB of a CPU
    # machine's memory.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    if not recipe:
        X = _skewed_with_outlier(X)
    y = 2.0 + X[:, 0] + 0.1 * rng.normal(size=50)
    model = lazy.TabFMHistogram(
        n_estimators=2,
        n_dither=n_dither,
        device="cpu",
        progress=False,
        **recipe,
    ).fit(X[:40], y[:40])
    log_density, reference, query, context = _density_and_reference(
        model, X[:40], y[:40], X[40:], y[40:]
    )
    # Predict decodes against a prefilled cache and this pass runs the
    # whole forward, so the two differ by float32 rounding, a few parts in
    # a million of the density.
    np.testing.assert_allclose(
        log_density.exp().detach().numpy(), reference, rtol=1e-4
    )
    log_density.sum().backward()
    assert _has_gradients(query, context)


def test_the_pass_leaves_predict_unchanged(monkeypatch):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    X = _skewed_with_outlier(rng.normal(size=(70, 3)))
    y = X[:, 0] + 0.3 * rng.normal(size=70)
    model = fakes.install("tabfm", monkeypatch)(
        n_estimators=3, n_dither=2, device="cpu", progress=False
    ).fit(X[:60], y[:60])
    before = model.predict_distribution(X[60:])
    density = model._differentiable_density(
        torch.tensor(X[60:], requires_grad=True),
        torch.tensor(X[:60], requires_grad=True),
        y[:60],
    )
    density.log_prob(y[60:]).sum().backward()
    after = model.predict_distribution(X[60:])
    for part_before, part_after in zip(
        before.components, after.components, strict=True
    ):
        np.testing.assert_array_equal(part_after.masses, part_before.masses)


def _views_case(name):
    """A context, its queries and their classes, for the views' tests."""
    rng = np.random.default_rng(5)
    X = _skewed_with_outlier(rng.normal(size=(40, 4)))
    X_test = _skewed_with_outlier(rng.normal(size=(12, 4)))
    X_test[0, 0], X_test[1, 3] = 1e3, -1e4
    labels = np.arange(40) % 3
    if name == "ties":
        X, X_test = np.round(X), np.round(X_test)
    elif name == "constant column":
        X[:, 3] = 2.0
    elif name == "missing values":
        rng = np.random.default_rng(6)
        X, X_test = fakes.with_gaps(rng, X), fakes.with_gaps(rng, X_test)
    elif name == "a column no context row has":
        X[:, 2] = np.nan
    elif name == "two rows":
        X, labels = X[:2], labels[:2]
    elif name == "large offset":
        X, X_test = X + 1e6, X_test + 1e6
    elif name == "columns subsampled":
        # Above the recipe's 500 columns, each member reads 500 of them.
        X = rng.normal(size=(40, 520))
        X_test = rng.normal(size=(12, 520))
    return X, X_test, labels


def _recipe_classifier(monkeypatch):
    """An unfitted ``TabFMClassifier`` of TabFM's own recipe, four members."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 2))
    model = fakes.install("tabfm", monkeypatch)(
        n_estimators=4, device="cpu", progress=False
    ).fit(X, X[:, 0])
    return model._classifier(model._network(), model.member_groups_[0], 0)


_VIEW_CASES = [
    "outliers",
    "ties",
    "constant column",
    "missing values",
    "a column no context row has",
    "two rows",
    "large offset",
    "columns subsampled",
]
"""The tables of the views' tests (:func:`_views_case`)."""


# Upstream's imputer warns of the column that no context row has.
@pytest.mark.filterwarnings("ignore:Skipping features without any observed")
@pytest.mark.parametrize("case", _VIEW_CASES)
def test_the_members_features_are_upstreams_to_the_bit(monkeypatch, case):
    torch = pytest.importorskip("torch")
    X, X_test, labels = _views_case(case)
    classifier = _recipe_classifier(monkeypatch)
    classifier.fit(tabfm._frame(X), labels)
    generator = classifier.ensemble_generator_
    assert list(generator.ensemble_configs_) == ["none", "power"]
    views = tabfm._views(classifier, torch.tensor(X), torch.tensor(X_test))
    features = _differentiable.ensemble_members(views, generator)
    # What the streamed predict hands the network.
    context = _icl_stream.context_tensors(generator)[0].astype(np.float32)
    query = _icl_stream.QueryViews(
        generator, classifier.X_encoder_.transform(tabfm._frame(X_test))
    ).members(0, classifier.n_estimators)
    np.testing.assert_array_equal(
        features.numpy(), np.concatenate([context, query], axis=1)
    )


@pytest.mark.filterwarnings("ignore:Skipping features without any observed")
@pytest.mark.parametrize("case", _VIEW_CASES)
def test_the_views_steps_on_the_graph_follow_upstreams_values_and_refit(
    monkeypatch, case
):
    torch = pytest.importorskip("torch")
    X, X_test, labels = _views_case(case)
    classifier = _recipe_classifier(monkeypatch)

    def views(context, query, pinned=True):
        """Each norm method's view, fitted on ``context``, as a tuple."""
        classifier.fit(tabfm._frame(context.detach().numpy()), labels)
        with monkeypatch.context() as patch:
            if not pinned:
                patch.setattr(_differentiable, "pinned", lambda _, graph: graph)
            return tuple(tabfm._views(classifier, context, query).values())

    context, query = torch.tensor(X), torch.tensor(X_test)
    # The torch steps, without upstream's values, round apart from them by
    # the float64 rounding of the context's values over their spread, which
    # standardizing an offset of 1e6 magnifies.
    spread = np.nanstd(X, axis=0)
    ratio = np.nanmax(np.abs(X), axis=0)[spread > 0] / spread[spread > 0]
    rounding = 16 * np.finfo(np.float64).eps * max(1.0, np.max(ratio))
    for graph, exact in zip(
        views(context, query, pinned=False),
        views(context, query),
        strict=True,
    ):
        np.testing.assert_allclose(graph, exact, rtol=0, atol=rounding)
    # A directional derivative, against upstream's refit along it. A
    # constant column stays so, since a column that varies would be kept.
    rng = np.random.default_rng(7)
    direction = np.nan_to_num(rng.normal(size=X.shape) * (X == X))
    direction[:, np.nanstd(X, axis=0) == 0] = 0.0
    query_direction = np.nan_to_num(
        rng.normal(size=X_test.shape) * (X_test == X_test)
    )
    context.requires_grad_()
    query.requires_grad_()
    parts = views(context, query)
    weights = [torch.tensor(rng.normal(size=part.shape)) for part in parts]
    total = sum(
        (part * w).sum() for part, w in zip(parts, weights, strict=True)
    )
    context_grad, query_grad = torch.autograd.grad(total, (context, query))
    derivative = (np.nan_to_num(context_grad.numpy()) * direction).sum() + (
        query_grad.numpy() * query_direction
    ).sum()

    def along(step):
        moved = views(
            torch.tensor(X + step * direction),
            torch.tensor(X_test + step * query_direction),
        )
        return sum(
            float((part * w).sum())
            for part, w in zip(moved, weights, strict=True)
        )

    # A step of 1e-3 keeps the noise of the refitted powers (Brent's, about
    # 1.5e-8) and the second-order error near 1e-5 of the derivative.
    step = 1e-3
    difference = (along(step) - along(-step)) / (2 * step)
    np.testing.assert_allclose(derivative, difference, rtol=1e-4)


def test_the_views_gradient_is_upstreams_finite_difference(monkeypatch):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    # Skewed columns, a far outlier that the clip bends, and gaps.
    table = rng.lognormal(size=(30, 3))
    table[0, 1] = 40.0
    missing = torch.from_numpy(rng.random((30, 3)) < 0.1)
    query = rng.lognormal(size=(8, 3)) * 1.5
    labels = np.arange(30) % 3
    classifier = _recipe_classifier(monkeypatch)

    def views(context, query):
        """Each norm method's view, upstream's, fitted on ``context``."""
        context = torch.where(missing, torch.nan, context)
        classifier.fit(tabfm._frame(context.detach().numpy()), labels)
        return tuple(tabfm._views(classifier, context, query).values())

    # A finite difference fits the powers again, by scipy's Brent search, to
    # about 1.5e-8 of the power: a noise of that over the step, which a step
    # of 1e-3 keeps near 1e-5.
    assert torch.autograd.gradcheck(
        views,
        (
            torch.tensor(table, requires_grad=True),
            torch.tensor(query, requires_grad=True),
        ),
        eps=1e-3,
        atol=1e-4,
    )


@pytest.mark.parametrize("n_dither", [1, 2])
def test_a_constant_context_is_prefilled_once_and_decoded_on_the_graph(
    monkeypatch, n_dither
):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    X = fakes.with_gaps(np.random.default_rng(11), rng.normal(size=(70, 3)))
    y = np.nan_to_num(X[:, 0]) + 0.3 * rng.normal(size=70)
    model = fakes.install("tabfm", monkeypatch)(
        n_estimators=3,
        n_coarse_bins=3,
        n_fine_bins=3,
        n_dither=n_dither,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:60], y[:60])
    args = (model, X[:60], y[:60], X[60:])
    log_density = lambda density: density.log_prob(y[60:])  # noqa: E731
    whole = fakes.query_pass(*args, log_density, constant=False)
    cached = fakes.query_pass(*args, log_density, constant=True)
    torch.testing.assert_close(cached, whole)
    assert whole[1].abs().sum() > 0


def test_kv_cache_false_keeps_the_whole_pass_in_a_constant_context(
    monkeypatch,
):
    pytest.importorskip("torch")
    rng = np.random.default_rng(4)
    X = rng.normal(size=(70, 3))
    y = X[:, 0] + 0.3 * rng.normal(size=70)
    model = fakes.install("tabfm", monkeypatch)(
        n_estimators=3,
        n_coarse_bins=3,
        n_fine_bins=3,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
        kv_cache=False,
    ).fit(X[:60], y[:60])
    monkeypatch.setattr(type(model._network()), "prefill", _refuse)
    value, gradient = fakes.query_pass(
        model,
        X[:60],
        y[:60],
        X[60:],
        lambda density: density.log_prob(y[60:]),
        constant=True,
    )
    assert gradient.abs().sum() > 0


def _refuse(*args, **kwargs):
    raise AssertionError("the cached pass ran with kv_cache=False")


@pytest.mark.checkpoint
def test_tabfm_with_a_constant_context_gives_the_densities_of_a_whole_pass():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = 2.0 + X[:, 0] + 0.1 * rng.normal(size=60)
    model = lazy.TabFMHistogram(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:40], y[:40])
    args = (model, X[:40], y[:40], X[40:])
    log_density = lambda density: density.log_prob(y[40:])  # noqa: E731
    whole = fakes.query_pass(*args, log_density, constant=False)
    cached = fakes.query_pass(*args, log_density, constant=True)
    # Prefill pads the context to a multiple of 128 rows and decode reads
    # the cache, as predict does; float32 rounding apart.
    torch.testing.assert_close(cached[0], whole[0], rtol=0, atol=1e-4)
    torch.testing.assert_close(cached[1], whole[1], rtol=1e-3, atol=1e-4)
