# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The exported checks of lazy.testing, on a backend that meets the contract."""

import unittest

import fakes
import numpy as np
import pandas as pd
import pytest

import lazy
from lazy import testing
from lazy.models import registry

# The fake LimiX needs no upstream package, and its densities, unlike the
# fake quantile backends', move with the features.
LABELS = list(testing.backend_checks("limix"))


@pytest.mark.parametrize("label", LABELS)
def test_every_check_passes_on_a_backend_that_meets_the_contract(
    label, monkeypatch
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    testing.backend_checks("limix", **fakes.settings("limix"))[label]()


def test_the_gradient_checks_skip_a_backend_without_the_pass(monkeypatch):
    monkeypatch.delattr(lazy.LimiXBarDistribution, "_forward_group")
    for label in (
        "the_gradient_pass_matches_predict",
        "explain_gives_gradients",
    ):
        with pytest.raises(unittest.SkipTest, match="no differentiable"):
            testing.backend_checks("limix")[label]()


def test_the_gradient_checks_fit_none_where_the_own_recipe_has_no_pass(
    monkeypatch,
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    settings = {**fakes.settings("limix"), "transforms": "auto"}
    # LimiX's pass runs its own recipe; here it stands for one that does not.
    assert testing._differentiable_fit("limix", settings).transforms == "auto"
    monkeypatch.setattr(
        lazy.LimiXBarDistribution, "_differentiates_own_recipe", lambda _: False
    )
    model = testing._differentiable_fit("limix", settings)
    assert not model._differentiates_own_recipe()
    assert model.transforms == ("none",)
    assert model.outlier_threshold is None
    testing.backend_checks("limix", **settings)[
        "the_gradient_pass_matches_predict"
    ]()


def test_an_unknown_backend_is_named(monkeypatch):
    with pytest.raises(lazy.UnknownNameError, match="mymodel"):
        testing.backend_checks("mymodel")
    assert "mymodel" not in registry.ESTIMATORS


# Each fake whose differentiable pass predicts as its predict, with what
# its fake installs and the settings over its own: the fake TabICL's
# predict reads upstream's member views only with from_views, and its own
# recipe has "power" members.
MOVING = {
    "limix": ({}, {}),
    "tabpfn": ({}, {}),
    "tabicl": ({"from_views": True}, {}),
    "tabicl-auto": ({"from_views": True}, {"transforms": "auto"}),
    "tabfm": ({}, {}),
    "kumo": ({}, {}),
}


@pytest.mark.parametrize("case", sorted(MOVING))
def test_each_backends_pass_on_a_moved_context_predicts_as_a_fit_on_it(
    case, monkeypatch
):
    pytest.importorskip("torch")
    name = case.removesuffix("-auto")
    options, settings = MOVING[case]
    fakes.install(name, monkeypatch, **options)
    testing.backend_checks(name, **fakes.settings(name), **settings)[
        "the_gradient_pass_follows_a_context_that_moves"
    ]()


def test_the_moved_context_check_fails_a_pass_that_keeps_the_fits_steps(
    monkeypatch,
):
    pytest.importorskip("torch")
    from lazy.models import tabicl  # noqa: PLC0415 - only for this test.

    fakes.install("tabicl", monkeypatch, from_views=True)
    real = tabicl._members_features
    monkeypatch.setattr(
        tabicl,
        "_members_features",
        lambda regressor, X, query, moves: real(regressor, X, query, False),
    )
    check = testing.backend_checks(
        "tabicl", **fakes.settings("tabicl"), transforms="auto"
    )["the_gradient_pass_follows_a_context_that_moves"]
    with pytest.raises(AssertionError, match="not the prediction of a fit"):
        check()


def _without_context_moves(monkeypatch):
    """LimiX's pass as a backend wrote it before ``context_moves``.

    Both hooks a backend may override: ``_forward_group`` and
    ``_differentiable_density``.
    """
    forward = lazy.LimiXBarDistribution._forward_group
    density = lazy.LimiXBarDistribution._differentiable_density

    def old_forward(self, handle, X, y, query, group):
        return forward(self, handle, X, y, query, group)

    def old_density(self, query, X, y):
        return density(self, query, X, y)

    monkeypatch.setattr(
        lazy.LimiXBarDistribution, "_forward_group", old_forward
    )
    monkeypatch.setattr(
        lazy.LimiXBarDistribution, "_differentiable_density", old_density
    )


def test_a_pass_written_before_context_moves_still_serves_a_fixed_context(
    monkeypatch,
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    _without_context_moves(monkeypatch)
    checks = testing.backend_checks("limix", **fakes.settings("limix"))
    checks["the_gradient_pass_matches_predict"]()
    checks["explain_gives_gradients"]()
    X, y, X_test, y_test = testing._data()
    model = testing._differentiable_fit("limix", fakes.settings("limix"))
    for method in ("gradient", "integrated_gradients"):
        values = lazy.interp.explain(
            model, X_test, y_test, X, y, method=method
        ).values
        assert np.isfinite(np.asarray(values)).all()
    with pytest.raises(TypeError, match="context_moves"):
        checks["the_gradient_pass_follows_a_context_that_moves"]()


def _fit_behind_a_reducer(**reducer):
    """Fits LimiX's fake, of 2 members, behind an adaptive reducer."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"curve": [rng.normal(size=(1, 1, 4)) for _ in range(60)]})
    pipeline = lazy.make_pipeline(
        lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=4)},
            n_columns=2,
            reducer=lazy.encoders.AdaptiveReducer(n_steps=1, **reducer),
        ),
        lazy.LazyModel(
            "limix",
            **fakes.settings("limix"),
            device="cpu",
            progress=False,
            transforms=("none",),
            outlier_threshold=None,
        ),
    )
    return pipeline.fit(X, rng.normal(size=60))


def test_an_adaptive_reducer_refuses_a_pass_that_takes_no_context_moves(
    monkeypatch,
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    _without_context_moves(monkeypatch)
    with pytest.raises(
        ValueError, match="_forward_group takes no context_moves"
    ):
        _fit_behind_a_reducer()


def test_a_reducer_runs_some_members_only_of_a_pass_that_takes_members(
    monkeypatch,
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    forward = lazy.LimiXBarDistribution._forward_group

    def without_members(
        self, handle, X, y, query, group, *, context_moves=False
    ):
        """LimiX's pass as a backend wrote it before ``members``."""
        return forward(
            self, handle, X, y, query, group, context_moves=context_moves
        )

    monkeypatch.setattr(
        lazy.LimiXBarDistribution, "_forward_group", without_members
    )
    with pytest.raises(ValueError, match="_forward_group takes no members"):
        _fit_behind_a_reducer()
    _fit_behind_a_reducer(members_per_step=None)
