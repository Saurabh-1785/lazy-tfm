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


@pytest.mark.parametrize(
    ("n_dither", "gaps"), [(1, False), (2, False), (1, True)]
)
def test_the_differentiable_pass_matches_predict_and_has_gradients(
    monkeypatch, n_dither, gaps
):
    # Three classes per level, so that a class shift undone the wrong way
    # shows, and three members, each with its own column order.
    rng = np.random.default_rng(4)
    X = rng.normal(size=(70, 3))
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
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:60], y[:60])
    log_density, reference, query, context = _density_and_reference(
        model, X[:60], y[:60], X[60:], y[60:]
    )
    # The fake's logits are float32 on both paths.
    np.testing.assert_allclose(
        log_density.exp().detach().numpy(), reference, rtol=1e-5
    )
    log_density.sum().backward()
    assert _has_gradients(query, context)
    assert model._network().scale.grad is None
    if gaps:
        assert (query.grad.numpy()[np.isnan(X[60:])] == 0).all()


@pytest.mark.checkpoint
@pytest.mark.parametrize("n_dither", [1, 2])
def test_the_differentiable_pass_matches_predict_on_the_checkpoint(n_dither):
    # Small, since loading the checkpoint alone takes about 13 GB of a CPU
    # machine's memory.
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3))
    y = 2.0 + X[:, 0] + 0.1 * rng.normal(size=50)
    model = lazy.TabFMHistogram(
        n_estimators=2,
        n_dither=n_dither,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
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


def _log_density_and_gradient(model, X, y, X_test, y_test, constant):
    """The pass's log-density at ``y_test`` and its gradient in the queries."""
    import contextlib  # noqa: PLC0415 - two tests.

    torch = pytest.importorskip("torch")
    from lazy.models import _differentiable  # noqa: PLC0415 - two tests.

    query = torch.tensor(X_test, requires_grad=True)
    block = (
        _differentiable.constant_context()
        if constant
        else contextlib.nullcontext()
    )
    with torch.enable_grad(), block:
        log_density = model._differentiable_density(
            query, torch.tensor(X), y
        ).log_prob(y_test)
        (gradient,) = torch.autograd.grad(log_density.sum(), query)
    return log_density.detach(), gradient


@pytest.mark.parametrize("n_dither", [1, 2])
def test_a_constant_context_is_prefilled_once_and_decoded_with_the_queries_graph(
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
    args = (model, X[:60], y[:60], X[60:], y[60:])
    whole = _log_density_and_gradient(*args, constant=False)
    cached = _log_density_and_gradient(*args, constant=True)
    torch.testing.assert_close(cached, whole)
    assert whole[1].abs().sum() > 0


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
    args = (model, X[:40], y[:40], X[40:], y[40:])
    whole = _log_density_and_gradient(*args, constant=False)
    cached = _log_density_and_gradient(*args, constant=True)
    # Prefill pads the context to a multiple of 128 rows and decode reads
    # the cache, as predict does; float32 rounding apart.
    torch.testing.assert_close(cached[0], whole[0], rtol=0, atol=1e-4)
    torch.testing.assert_close(cached[1], whole[1], rtol=1e-3, atol=1e-4)
