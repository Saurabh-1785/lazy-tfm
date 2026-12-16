# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Checks that a registered backend meets lazy's contract.

A package that adds a backend (:func:`lazy.models.register`) runs these
checks in its own test suite, as lazy runs them on its own backends. They
check the registration, scikit-learn's constructor rules, the common API,
the uniform features (the cache, chunking, bagging, the transforms),
classification (the class API on a backend with a class head, and on every
backend the class limit and a context of one class, which load no weights)
and, for a backend with a differentiable forward pass, gradients through
:func:`lazy.interp.explain`. All but the first two fit the model, so they
load its real weights; each check fits on 200 rows and 2 features, on a CPU
unless the parameters set a ``device``.

A check raises :class:`AssertionError` when the backend falls short, and
:class:`unittest.SkipTest`, which pytest reports as a skip, when the
backend's package is not installed or the backend has no differentiable
forward pass.

Typical usage example, in the plugin's tests::

  import pytest
  from lazy import testing

  CHECKS = testing.backend_checks("mymodel", version="v1", n_estimators=2)

  @pytest.mark.parametrize("check", CHECKS.values(), ids=CHECKS.keys())
  def test_mymodel_meets_the_contract(check):
      check()
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import functools
import pickle
from typing import Any
import unittest
import warnings

import numpy as np
import numpy.typing as npt
from sklearn import base as sklearn_base
from sklearn import exceptions
from sklearn.utils import estimator_checks

from lazy import base
from lazy import datasets
from lazy import distributions
from lazy import interp
from lazy import metrics
from lazy.models import _conformance
from lazy.models import _differentiable
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _transforms
from lazy.models import lazy_model
from lazy.models import registry

__all__ = ["backend_checks"]

_Check = Callable[[str, Mapping[str, Any]], None]

_GRID = datasets.DC1_GRID
"""The grid the checks compare densities on."""

_CONSTRUCTOR_CHECKS: tuple[Callable[[str, Any], None], ...] = (
    estimator_checks.check_no_attributes_set_in_init,
    estimator_checks.check_parameters_default_constructible,
    estimator_checks.check_get_params_invariance,
    estimator_checks.check_set_params,
    estimator_checks.check_do_not_raise_errors_in_init_or_set_params,
)
"""The checks of scikit-learn's that an unfitted estimator of lazy's meets."""


def backend_checks(name: str, **params: Any) -> dict[str, Callable[[], None]]:
    """Returns every check of a registered backend, by name.

    Building them runs nothing; each check fits its own model when called.

    Args:
        name: A registered backend name, one of
            :func:`lazy.list_estimators`.
        **params: Constructor parameters every check's model takes, such as
            a small ``n_estimators`` and a ``version`` that runs fast.

    Returns:
        Each check's name, mapped to a function of no arguments that
        raises :class:`AssertionError` if the backend fails it.

    Raises:
        UnknownNameError: If no backend is registered under ``name``.
    """
    if name not in registry.ESTIMATORS:
        raise _hub.unknown_name("backend", name, registry.list_estimators())
    return {
        check.__name__.removeprefix("_check_"): functools.partial(
            check, name, params
        )
        for check in _CHECKS
    }


@functools.cache
def _data() -> tuple[npt.NDArray[np.float64], ...]:
    """Two smooth features of a target, split into 200 and 40 rows."""
    rng = np.random.default_rng(4)
    y = rng.uniform(0.2, 1.6, 240)
    X = np.column_stack(
        [np.sin(y * k) + 0.2 * y + rng.normal(0, 0.05, y.size) for k in (1, 2)]
    )
    return X[:200], y[:200], X[200:], y[200:]


def _settings(params: Mapping[str, Any], **overrides: Any) -> dict[str, Any]:
    """The checks' parameters: on a CPU, without a progress bar."""
    return {"device": "cpu", "progress": False, **params, **overrides}


def _fit(
    name: str,
    params: Mapping[str, Any],
    *,
    by_name: bool = False,
    X: npt.NDArray[np.float64] | None = None,
    **overrides: Any,
) -> base.BaseDensityRegressor:
    """The backend fitted on the checks' context; skips if not installed.

    Args:
        name: The backend name.
        params: The caller's parameters.
        by_name: Whether to build it as ``LazyModel(name)`` rather than
            from its class.
        X: Context features in place of the checks' own.
        **overrides: Parameters over ``params``.

    Returns:
        The fitted model.

    Raises:
        unittest.SkipTest: If the backend's package is not installed.
    """
    cls = _installed(name)
    settings = _settings(params, **overrides)
    model = (
        lazy_model.LazyModel(name, **settings) if by_name else cls(**settings)
    )
    context, y, _, _ = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", _ensemble.PerformanceWarning)
        return model.fit(context if X is None else X, y)


def _installed(name: str) -> type[_ensemble.ContextEnsembleEstimator]:
    """The backend's class, once its package imports; skips if it does not.

    Raises:
        unittest.SkipTest: If the backend's package is not installed.
    """
    cls = registry.ESTIMATORS[name]
    try:
        cls()._import_backend()  # noqa: SLF001 - what fit imports first.
    except ImportError as error:
        raise unittest.SkipTest(f"{name} is not installed: {error}") from None
    return cls


def _labels(n_classes: int = 3) -> npt.NDArray[np.str_]:
    """Labels of the checks' context rows: ``n_classes`` strings.

    Three classes follow the target, in thirds of its range; more cycle
    through the rows, so that each has at least one.
    """
    _, y, _, _ = _data()
    if n_classes == 3:
        codes = np.digitize(y, [0.65, 1.15])
    else:
        codes = np.arange(y.size) % n_classes
    return np.array([f"c{code:03d}" for code in codes])


def _refuse_to_load() -> None:
    """Stands for ``_load_checkpoint`` in a fit that must load nothing.

    Raises:
        AssertionError: Always.
    """
    raise AssertionError("the fit loaded weights")


def _class_fit(
    name: str,
    params: Mapping[str, Any],
    labels: npt.ArrayLike,
    *,
    load: bool = True,
    **overrides: Any,
) -> _ensemble.ContextEnsembleEstimator:
    """The backend fitted on the checks' context with class labels.

    Args:
        name: The backend name.
        params: The caller's parameters.
        labels: One label per context row.
        load: Whether the fit may load the checkpoint; if not, loading it
            fails the check.
        **overrides: Parameters over ``params``.

    Returns:
        The fitted model.

    Raises:
        unittest.SkipTest: If the backend's package is not installed.
    """
    model = _installed(name)(**_settings(params, **overrides))
    if not load:
        model._load_checkpoint = _refuse_to_load  # type: ignore[method-assign]  # noqa: SLF001 - the hook a fit loads by.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", _ensemble.PerformanceWarning)
        return model.fit(_data()[0], labels)


def _means(
    model: base.BaseDensityRegressor, X: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """The means of a regressor's predicted distributions, shape (n_rows,)."""
    dist = model.predict_distribution(X)
    if isinstance(dist, distributions.CategoricalDistribution):
        raise AssertionError("a regressor predicted classes")
    return dist.mean()


def _densities(model: base.BaseDensityRegressor) -> npt.NDArray[np.float64]:
    """The model's densities of the query rows on the checks' grid."""
    return model.predict_proba(_data()[2], _GRID)


def _require(condition: bool, message: str) -> None:
    """Fails a check with ``message`` unless ``condition`` holds.

    Raises:
        AssertionError: If ``condition`` is false, even under ``python -O``.
    """
    if not condition:
        raise AssertionError(message)


def _assert_close(
    actual: npt.ArrayLike, expected: npt.ArrayLike, rtol: float
) -> None:
    """Asserts agreement relatively, and absolutely to ``rtol`` of the peak."""
    expected = np.asarray(expected)
    np.testing.assert_allclose(
        np.asarray(actual),
        expected,
        rtol=rtol,
        atol=rtol * np.abs(expected).max(),
    )


def _check_registration(name: str, params: Mapping[str, Any]) -> None:
    """The backend is found by its name.

    :func:`lazy.get_estimator` and :class:`~lazy.LazyModel` build it, and
    :func:`lazy.get_checkpoint` finds its default version.
    """
    cls = registry.ESTIMATORS[name]
    _require(name in registry.list_estimators(), "not in list_estimators()")
    _require(
        isinstance(registry.get_estimator(name, **params), cls),
        f"get_estimator({name!r}) does not build {cls.__name__}",
    )
    _require(
        lazy_model.LazyModel(name, **params).get_params()["model"] == name,
        f"LazyModel({name!r}) does not name the backend",
    )
    pinned, default = _conformance.pins(cls, name)
    _require(
        _hub.get_checkpoint(name).version == default,
        f"get_checkpoint({name!r}) is not the default version {default!r}",
    )
    _require(
        set(_hub.list_versions(name)) == set(pinned),
        f"list_versions({name!r}) is not the pinned {sorted(pinned)}",
    )


def _check_scikit_learn_constructor(
    name: str, params: Mapping[str, Any]
) -> None:
    """The constructor follows scikit-learn's rules, alone and by name."""
    model = registry.ESTIMATORS[name](**_settings(params))
    for estimator in (model, lazy_model.LazyModel(name, **params)):
        for check in _CONSTRUCTOR_CHECKS:
            check(type(estimator).__name__, estimator)
    try:
        model.predict(_data()[2], method="median")
    except exceptions.NotFittedError:
        pass
    else:
        raise AssertionError("predict before fit did not raise NotFittedError")


def _check_common_api(name: str, params: Mapping[str, Any]) -> None:
    """Every prediction method answers in its shape, range and units.

    The native grid is the default, its densities integrate to one, and
    quantiles invert the native distribution.
    """
    model = _fit(name, params)
    _, _, X_test, y_test = _data()
    n_rows = len(X_test)
    missing = set(_ensemble.REQUIRED_PROVENANCE) - set(model.provenance_)
    _require(not missing, f"provenance_ lacks {sorted(missing)}")
    _require(model.provenance_["backend"] == name, "provenance_ backend")
    for method in base.POINT_ESTIMATORS:
        point = model.predict(X_test, method=method)
        _require(
            point.shape == (n_rows,) and bool(np.isfinite(point).all()),
            f"predict(method={method!r}) is not finite, shape ({n_rows},)",
        )
    _require(model.grid_ == model.native_grid_, "grid_ is not native_grid_")
    _require(
        model.grid_.normalization == "histogram",
        "the native grid is not normalized as a histogram",
    )
    np.testing.assert_allclose(
        model.predict_proba(X_test) @ model.grid_.widths, 1.0
    )
    pdfs = _densities(model)
    _require(
        pdfs.shape == (n_rows, _GRID.n_bins) and bool((pdfs >= 0).all()),
        "predict_proba is negative or of the wrong shape",
    )
    np.testing.assert_allclose(_GRID.cdf(pdfs)[:, -1], 1.0, rtol=1e-6)
    levels = np.array([0.16, 0.5, 0.84])
    quantiles = model.predict_quantiles(X_test, levels)
    _require(
        quantiles.shape == (n_rows, levels.size)
        and bool((np.diff(quantiles, axis=1) >= 0).all()),
        "predict_quantiles decreases or has the wrong shape",
    )
    dist = model.predict_distribution(X_test)
    for row in range(n_rows):
        np.testing.assert_allclose(
            dist[row].cdf(quantiles[row])[0], levels, atol=1e-6
        )
    cdfs = model.predict_cdf(X_test, _GRID)
    _require(
        cdfs.shape == pdfs.shape
        and bool((np.diff(cdfs, axis=1) >= -1e-12).all()),
        "predict_cdf decreases or has the wrong shape",
    )
    pit = model.predict_pit(X_test, y_test)
    _require(
        pit.shape == (n_rows,) and bool(((pit >= 0) & (pit <= 1)).all()),
        "predict_pit is outside [0, 1] or of the wrong shape",
    )
    _require(
        bool(np.isfinite(model.score(X_test, y_test, y_grid=_GRID))),
        "score is not finite",
    )
    table = model.evaluate(X_test, y_test, method="median", y_grid=_GRID)
    _require(len(table) == 1, "evaluate does not give one row")
    points = model.point_estimates(pdfs, _GRID)
    _require(
        set(points) == set(base.POINT_ESTIMATORS),
        "point_estimates does not give every point estimate",
    )


def _check_lazy_model_agrees(name: str, params: Mapping[str, Any]) -> None:
    """The model by name predicts what the class predicts."""
    np.testing.assert_array_equal(
        _densities(_fit(name, params, by_name=True)),
        _densities(_fit(name, params)),
    )


def _check_clone_and_pickle(name: str, params: Mapping[str, Any]) -> None:
    """A clone keeps every parameter, and a pickled fit predicts the same."""
    model = _fit(name, params)
    _require(
        sklearn_base.clone(model).get_params() == model.get_params(),
        "a clone changes the parameters",
    )
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(_densities(again), _densities(model))


def _check_cache_changes_nothing(name: str, params: Mapping[str, Any]) -> None:
    """The key-value cache changes the densities only by float rounding."""
    cached = _densities(_fit(name, params, kv_cache=True))
    uncached = _densities(_fit(name, params, kv_cache=False))
    _assert_close(cached, uncached, registry.ESTIMATORS[name].kv_cache_rtol)


def _check_chunking_changes_nothing(
    name: str, params: Mapping[str, Any]
) -> None:
    """A query's density does not depend on the other queries in its chunk."""
    whole = _densities(_fit(name, params, chunk_size=0, kv_cache=False))
    chunked = _densities(_fit(name, params, chunk_size=7, kv_cache=False))
    # Batched differently: float rounding.
    _assert_close(chunked, whole, 1e-4)


def _check_a_bag_of_the_whole_context_is_no_bag(
    name: str, params: Mapping[str, Any]
) -> None:
    """A bag as large as the context gives what no bag gives."""
    np.testing.assert_array_equal(
        _densities(_fit(name, params)),
        _densities(_fit(name, params, bag_size=10**6)),
    )


def _check_the_seed_controls_bagging(
    name: str, params: Mapping[str, Any]
) -> None:
    """Bagging repeats under one seed and changes under another."""
    first = _densities(_fit(name, params, bag_size=0.5))
    again = _densities(_fit(name, params, bag_size=0.5))
    other = _densities(_fit(name, params, bag_size=0.5, random_state=7))
    np.testing.assert_array_equal(first, again)
    _require(bool(np.isfinite(first).all()), "bagged densities are not finite")
    _require(
        not np.array_equal(first, other), "another seed gives the same bags"
    )


def _check_every_transform_runs(name: str, params: Mapping[str, Any]) -> None:
    """Every uniform feature transform gives finite densities."""
    for transforms in (*_transforms.BASE_TRANSFORMS, "limix"):
        pdfs = _densities(_fit(name, params, transforms=transforms))
        _require(
            bool(np.isfinite(pdfs).all()),
            f"transforms={transforms!r} gives densities that are not finite",
        )


def _check_the_auto_recipe_is_the_default(
    name: str, params: Mapping[str, Any]
) -> None:
    """``transforms="auto"`` is what the default runs."""
    np.testing.assert_array_equal(
        _densities(_fit(name, params)),
        _densities(_fit(name, params, transforms="auto")),
    )


def _check_missing_values_run(name: str, params: Mapping[str, Any]) -> None:
    """Missing values, with unshuffled columns, give finite densities."""
    X = _data()[0].copy()
    X[::5, 1] = np.nan
    model = _fit(name, params, X=X, feature_shuffle=False)
    _require(
        bool(np.isfinite(_densities(model)).all()),
        "missing values give densities that are not finite",
    )


def _check_class_api(name: str, params: Mapping[str, Any]) -> None:
    """The backend classifies with the class API, or refuses before loading.

    A backend with a class head reads labels as ``classes_``, answers with
    probabilities in their order, chunks, pickles and bags (stratified)
    them as it does densities, and agrees with ``LazyClassifier``. One
    without refuses a fit on classes with ``NotImplementedError`` before
    any weights load.
    """
    labels = _labels()
    cls = _installed(name)
    # By version: a backend may classify at some of its versions alone.
    if not cls(**_settings(params))._has_class_head():  # noqa: SLF001 - the hook the base asks.
        try:
            _class_fit(name, params, labels, load=False)
        except NotImplementedError:
            return
        raise AssertionError("a backend without classes fitted classes")
    model = _class_fit(name, params, labels)
    X_test = _data()[2]
    _require(
        list(model.classes_) == sorted(set(labels)),
        "classes_ is not the sorted labels",
    )
    probabilities = model.predict_proba(X_test)
    _require(
        probabilities.shape == (len(X_test), 3)
        and bool((probabilities >= 0).all()),
        "predict_proba is negative or not of shape (n, n_classes)",
    )
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-12)
    predicted = model.predict(X_test)
    _require(
        predicted.dtype == model.classes_.dtype
        and bool(np.isin(predicted, model.classes_).all()),
        "predict does not give labels of classes_",
    )
    dist = model.predict_distribution(X_test)
    if not isinstance(dist, distributions.CategoricalDistribution):
        raise AssertionError(
            "predict_distribution is not a CategoricalDistribution"
        )
    np.testing.assert_array_equal(dist.probabilities, probabilities)
    sets = model.predict_set(X_test, 0.9)
    _require(
        bool(sets[np.arange(len(sets)), dist.codes(predicted)].all()),
        "a credible set lacks the most probable class",
    )
    _assert_close(
        model.score(X_test, labels[: len(X_test)]),
        -metrics.class_cde_loss(
            labels[: len(X_test)], probabilities, model.classes_
        ),
        1e-12,
    )
    _require(
        len(model.evaluate(X_test, labels[: len(X_test)])) == 1,
        "evaluate does not give one row",
    )
    _require(
        model.provenance_.get("class_shuffle") is model.class_shuffle,
        "provenance_ does not record class_shuffle",
    )
    _require(
        model.provenance_.get("class_extension") == model.class_extension,
        "provenance_ does not record class_extension",
    )
    recorded_prior = model.provenance_.get("class_prior")
    expected_prior = model.class_prior
    if isinstance(recorded_prior, str | Mapping) or isinstance(
        expected_prior, str | Mapping
    ):
        same_prior = recorded_prior == expected_prior
    else:
        same_prior = bool(
            np.array_equal(
                np.asarray(recorded_prior), np.asarray(expected_prior)
            )
        )
    _require(same_prior, "provenance_ does not record class_prior")
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(again.predict_proba(X_test), probabilities)
    np.testing.assert_array_equal(again.predict(X_test), predicted)
    _require_class_ensemble(name, params, labels, probabilities)


def _require_class_ensemble(
    name: str,
    params: Mapping[str, Any],
    labels: npt.NDArray[np.str_],
    probabilities: npt.NDArray[np.float64],
) -> None:
    """A classifier chunks, is reached by name, and stratifies its bags.

    Args:
        name: The backend name.
        params: The caller's parameters.
        labels: The context's labels, shape (n_rows,).
        probabilities: The model's probabilities of the checks' queries,
            shape (n_queries, 3).
    """
    X_test = _data()[2]
    chunked = _class_fit(name, params, labels, chunk_size=7, kv_cache=False)
    whole = _class_fit(name, params, labels, chunk_size=0, kv_cache=False)
    _assert_close(
        chunked.predict_proba(X_test), whole.predict_proba(X_test), 1e-4
    )
    by_name = lazy_model.LazyClassifier(name, **_settings(params))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", _ensemble.PerformanceWarning)
        by_name.fit(_data()[0], labels)
    np.testing.assert_array_equal(by_name.predict_proba(X_test), probabilities)
    bagged = _class_fit(name, params, labels, bag_size=0.1)
    codes = np.searchsorted(np.unique(labels), labels)
    for group in bagged.member_groups_:
        for rows in group.member_rows or (group.rows,):
            _require(
                rows is None or np.unique(codes[rows]).size == 3,
                "a bag lacks a class",
            )


def _check_the_class_limit_is_checked_before_loading(
    name: str, params: Mapping[str, Any]
) -> None:
    """A target with more classes than the model takes fails before loading.

    The error names the limit. Skips a version that declares no limit, or
    whose package goes past it.
    """
    cls = _installed(name)
    version = cls(**_settings(params)).version
    limit = cls.max_classes.get(version)
    if limit is None or version in cls.many_classes:
        raise unittest.SkipTest(
            f"{name} {version} refuses no number of classes"
        )
    try:
        _class_fit(name, params, _labels(limit + 1), load=False)
    except ValueError as error:
        _require(str(limit) in str(error), "the error does not name the limit")
    else:
        raise AssertionError(f"{limit + 1} classes fitted")


def _check_a_single_class_loads_no_weights(
    name: str, params: Mapping[str, Any]
) -> None:
    """A context of one class answers it with probability 1, loading nothing."""
    model = _class_fit(name, params, ["only"] * len(_data()[0]), load=False)
    X_test = _data()[2]
    np.testing.assert_array_equal(
        model.predict_proba(X_test), np.ones((len(X_test), 1))
    )
    _require(
        bool((model.predict(X_test) == "only").all()),
        "a single class is not predicted",
    )


def _differentiable_fit(
    name: str,
    params: Mapping[str, Any],
    X: npt.NDArray[np.float64] | None = None,
) -> _ensemble.ContextEnsembleEstimator:
    """A fit whose prediction is differentiable; skips if there is none.

    ``X`` replaces the checks' context features, as in :func:`_fit`. The
    fit is without a key/value cache, and under ``transforms=("none",)``
    and ``outlier_threshold=None``, unless ``params`` sets either and the
    pass runs the steps of the model's own package for that fit
    (``_differentiates_own_recipe``): so the checks run on a backend's own
    recipe where its pass covers it, and on ``"none"`` elsewhere.
    """
    cls = registry.ESTIMATORS[name]
    hooks = ("_forward_group", "_forward_members", "_differentiable_density")
    if not any(_conformance.overrides(cls, hook) for hook in hooks):
        raise unittest.SkipTest(f"{name} has no differentiable forward pass")
    try:
        import torch  # noqa: F401, PLC0415 - only to skip without it.
    except ImportError:
        raise unittest.SkipTest("torch is not installed") from None
    plain: dict[str, Any] = {"transforms": ("none",), "outlier_threshold": None}
    model = _fit(name, {**plain, **params}, X=X, kv_cache=False)
    if not isinstance(model, _ensemble.ContextEnsembleEstimator):
        raise AssertionError(f"{name} is not a ContextEnsembleEstimator")
    own = model._differentiates_own_recipe()  # noqa: SLF001 - lazy's own.
    if plain.keys() & params.keys() and not own:
        model = _fit(name, params, X=X, kv_cache=False, **plain)
    versions = model.differentiable_versions
    if versions is not None and model.version not in versions:
        raise unittest.SkipTest(
            f"{name} {model.version} has no differentiable forward pass"
        )
    return model


def _check_the_gradient_pass_matches_predict(
    name: str, params: Mapping[str, Any]
) -> None:
    """The differentiable pass predicts what ``predict`` does, with gradients.

    Its means are the native distribution's to within 1e-4 of the context
    targets' standard deviation: float rounding, which a quantile model's
    density, an inverse of its quantiles' spacing, would magnify. Its
    log-likelihood is finite and has finite gradients, not all zero, for the
    queries and for the context. The pass and its backward leave
    ``predict_distribution`` as it was, bit for bit.
    """
    model = _differentiable_fit(name, params)
    import torch  # noqa: PLC0415 - optional; the fit checked it is installed.

    X, y, X_test, y_test = _data()
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    # The pass that lazy.interp's gradient methods run.
    before = _means(model, X_test)
    density = model._differentiable_density(query, context, y)  # noqa: SLF001
    if isinstance(density, _differentiable.TorchCategorical):
        raise AssertionError("a regressor predicted classes")
    np.testing.assert_allclose(
        density.mean().detach().numpy(), before, rtol=0, atol=1e-4 * y.std()
    )
    log_likelihood = density.log_prob(torch.tensor(y_test))
    _require(
        bool(log_likelihood.isfinite().all()),
        "the log-likelihood of the pass is not finite",
    )
    log_likelihood.sum().backward()
    for label, grad in (("query", query.grad), ("context", context.grad)):
        _require(
            grad is not None
            and bool(grad.isfinite().all())
            and bool(grad.abs().sum() > 0),
            f"the {label} gradients are missing, not finite, or all zero",
        )
    np.testing.assert_array_equal(
        _means(model, X_test),
        before,
        err_msg="a prediction changed after the differentiable pass",
    )


def _check_the_gradient_pass_reads_missing_values(
    name: str, params: Mapping[str, Any]
) -> None:
    """The pass reads a missing value as ``predict`` does, or refuses it.

    With ``differentiable_missing``, a context and queries with missing
    values give the means of :meth:`predict_distribution`, to the tolerance
    of :func:`_check_the_gradient_pass_matches_predict`, and a missing query
    value a gradient of exactly 0. Without it, a missing value is refused.
    """
    X, y, X_test, y_test = _data()
    X, X_test = X.copy(), X_test.copy()
    X[::5, 1] = np.nan
    X_test[::3, 1] = np.nan
    model = _differentiable_fit(name, params, X=X)
    import torch  # noqa: PLC0415 - optional; the fit checked it is installed.

    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X)
    if not model.differentiable_missing:
        try:
            model._differentiable_density(query, context, y)  # noqa: SLF001
        except ValueError:
            return
        raise AssertionError(
            "the pass takes a missing value, but the backend does not set"
            " differentiable_missing"
        )
    density = model._differentiable_density(query, context, y)  # noqa: SLF001
    if isinstance(density, _differentiable.TorchCategorical):
        raise AssertionError("a regressor predicted classes")
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        _means(model, X_test),
        rtol=0,
        atol=1e-4 * y.std(),
    )
    density.log_prob(torch.tensor(y_test)).sum().backward()
    grad = query.grad
    _require(
        grad is not None
        and bool(grad.isfinite().all())
        and bool((grad[torch.from_numpy(np.isnan(X_test))] == 0).all()),
        "a missing query value's gradient is not 0, or a gradient is not"
        " finite",
    )


def _check_the_gradient_pass_follows_a_context_that_moves(
    name: str, params: Mapping[str, Any]
) -> None:
    """The pass on another context predicts as a fit on that context.

    Given a context of other values than the fit's, with
    ``context_moves=True``, as an adaptive reducer gives it, the pass's
    means are those of :meth:`predict_distribution` of the same model
    fitted on that context, to 1e-5 of the targets' standard deviation:
    every step that the backend fitted on the fit's context is fitted again
    on the one passed.
    The context moves nonlinearly, so that a step fitted on it, such as a
    power or a rank, changes.
    """
    X, y, X_test, _ = _data()
    model = _differentiable_fit(name, params)
    import torch  # noqa: PLC0415 - optional; the fit checked it is installed.

    moved = np.column_stack([np.exp(2.0 * X[:, 0]), X[:, 1] ** 3 + X[:, 0]])
    refitted = _differentiable_fit(name, params, X=moved)
    density = model._differentiable_density(  # noqa: SLF001
        torch.tensor(X_test), torch.tensor(moved), y, context_moves=True
    )
    if isinstance(density, _differentiable.TorchCategorical):
        raise AssertionError("a regressor predicted classes")
    # The pass's float32 arithmetic in torch against predict's: on lazy's
    # checkpoints on a CPU, at most 2.6e-6 of std(y) here (LimiX), and 1.4e-6
    # on the fit's own context (TabPFN, the_gradient_pass_matches_predict).
    # A pass that keeps Causilo 1.5's plan of the fit's columns is 3.9e-4
    # off, on its own recipe and a random network of 8 members.
    np.testing.assert_allclose(
        density.mean().detach().numpy(),
        _means(refitted, X_test),
        rtol=0,
        atol=1e-5 * y.std(),
        err_msg="the pass on a moved context is not the prediction of a fit"
        " on it",
    )


def _check_the_gradient_pass_runs_the_members_it_is_given(
    name: str, params: Mapping[str, Any]
) -> None:
    """A pass of some of the members runs those members alone.

    An adaptive reducer's step names the members to run (``members``), and
    a group of two or more members whose hook ignores them would run them
    all. Of a group of at least two members (``n_estimators`` at least 2),
    the passes of its first and its last member differ; where the group's
    members combine as the groups do (``members_pool_as_groups``), the pass
    of the two is the two single passes combined as ``member_combination``
    says: the mixture of their densities, to 1e-4 in log-density, or the
    average of their quantiles, to 1e-5 of the targets' standard
    deviation, the float32 rounding of members run together and one at a
    time on lazy's checkpoints. The model runs its own recipe
    (``transforms="auto"``) where its pass covers it, as a package may run
    one member for a group under ``"none"``, as Causilo does, and its
    members are then alike. A model whose groups each hold one member at
    these settings is skipped.
    """
    n_estimators = max(2, int(params.get("n_estimators", 2)))
    own = {"transforms": "auto", "outlier_threshold": "auto"}
    model = _differentiable_fit(
        name, {**own, **params, "n_estimators": n_estimators}
    )
    import torch  # noqa: PLC0415 - optional; the fit checked it is installed.

    group = next(
        (group for group in model.member_groups_ if group.n_members >= 2),
        None,
    )
    if group is None:
        raise unittest.SkipTest(f"{name} has no group of two members here")
    X, y, X_test, y_test = _data()
    pair = [group.members[0].index, group.members[-1].index]

    def values(members: list[int]) -> npt.NDArray[np.float64]:
        density = model._differentiable_density(  # noqa: SLF001
            torch.tensor(X_test), torch.tensor(X), y, members=members
        )
        if isinstance(density, _differentiable.TorchQuantiles):
            return density.locs.detach().cpu().numpy()
        return density.log_prob(torch.tensor(y_test)).detach().cpu().numpy()

    singles = np.array([values([member]) for member in pair])
    quantiles = singles.ndim == 3
    _require(
        not np.allclose(singles[0], singles[1], rtol=0, atol=1e-6),
        "two members of a group give the same pass: does the pass run the"
        " members it is given (members)?",
    )
    if not model.members_pool_as_groups:
        return
    if not quantiles:
        expected = np.logaddexp.reduce(singles, axis=0) - np.log(2)
        tolerance = 1e-4
    else:
        if model.member_combination == "quantile_trimmed_average":
            cut = int(model._member_trim_fraction() * 2)  # noqa: SLF001
            singles = np.sort(singles, axis=0)[cut : 2 - cut]
        expected = singles.mean(axis=0)
        tolerance = 1e-5 * float(y.std())
    np.testing.assert_allclose(
        values(pair),
        expected,
        rtol=0,
        atol=tolerance,
        err_msg="the pass of two members is not their single passes combined",
    )


def _class_differentiable_fit(
    name: str,
    params: Mapping[str, Any],
    X: npt.NDArray[np.float64] | None = None,
    labels: npt.ArrayLike | None = None,
) -> _ensemble.ContextEnsembleEstimator:
    """Classifier fit whose forward pass is differentiable; skips otherwise."""
    cls = registry.ESTIMATORS[name]
    if not _conformance.overrides(cls, "_forward_class_group"):
        raise unittest.SkipTest(
            f"{name} has no differentiable classification pass"
        )
    instance = cls(**_settings(params))
    if not instance._has_class_head():
        raise unittest.SkipTest(f"{name} {instance.version} has no class head")
    try:
        import torch  # noqa: F401, PLC0415 - only to skip without it.
    except ImportError:
        raise unittest.SkipTest("torch is not installed") from None
    plain: dict[str, Any] = {"transforms": ("none",), "outlier_threshold": None}
    y_fit = _labels() if labels is None else labels
    overrides = {**plain, **params, "kv_cache": False}
    model = _installed(name)(**_settings(overrides))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", _ensemble.PerformanceWarning)
        model.fit(_data()[0] if X is None else X, y_fit)
    if not isinstance(model, _ensemble.ContextEnsembleEstimator):
        raise AssertionError(f"{name} is not a ContextEnsembleEstimator")
    if plain.keys() & params.keys() and not model._differentiates_own_recipe():  # noqa: SLF001
        model = _class_fit(name, params, y_fit, kv_cache=False, **plain)
    versions = model.differentiable_versions
    if versions is not None and model.version not in versions:
        raise unittest.SkipTest(
            f"{name} {model.version} has no differentiable forward pass"
        )
    return model


def _check_the_class_gradient_pass_matches_predict(
    name: str, params: Mapping[str, Any]
) -> None:
    """Differentiable class pass agrees with ``predict_proba`` with grads."""
    model = _class_differentiable_fit(name, params)
    import torch  # noqa: PLC0415 - optional; the fit checked it is installed.

    X, _, X_test, _ = _data()
    labels = _labels()
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    before = model.predict_proba(X_test)
    dist = model._differentiable_density(query, context, labels)  # noqa: SLF001
    if not isinstance(dist, _differentiable.TorchCategorical):
        raise AssertionError(
            f"expected TorchCategorical, got {type(dist).__name__}"
        )
    np.testing.assert_allclose(
        dist.probabilities().detach().numpy(), before, rtol=0, atol=1e-4
    )
    codes = np.arange(len(X_test)) % len(model.classes_)
    log_likelihood = dist.log_prob(codes)
    _require(
        bool(log_likelihood.isfinite().all()),
        "the log-likelihood of the class pass is not finite",
    )
    log_likelihood.sum().backward()
    _require_finite_non_zero_grads(
        ("query", query.grad), ("context", context.grad)
    )
    n_members = sum(group.n_members for group in model.member_groups_)
    if n_members >= 2:
        pair_probs: list[npt.NDArray[np.float64]] = []
        for member in (0, n_members - 1):
            q_m = torch.tensor(X_test, requires_grad=True)
            c_m = torch.tensor(X, requires_grad=True)
            dist_m = _require_categorical(
                model._differentiable_density(  # noqa: SLF001
                    q_m, c_m, labels, members=[member]
                )
            )
            dist_m.log_prob(codes).sum().backward()
            _require_finite_non_zero_grads(
                (f"member {member} query", q_m.grad),
                (f"member {member} context", c_m.grad),
            )
            pair_probs.append(
                np.asarray(
                    dist_m.probabilities().detach().cpu().numpy(),
                    dtype=np.float64,
                )
            )
        dist_all = _require_categorical(
            model._differentiable_density(  # noqa: SLF001
                torch.tensor(X_test),
                torch.tensor(X),
                labels,
                members=list(range(n_members)),
            )
        )
        np.testing.assert_allclose(
            np.asarray(
                dist_all.probabilities().detach().cpu().numpy(),
                dtype=np.float64,
            ),
            before,
            rtol=0,
            atol=1e-4,
            err_msg="the class pass of all members is not predict_proba",
        )
        if len(model.member_groups_) >= 2:
            dist_pair = _require_categorical(
                model._differentiable_density(  # noqa: SLF001
                    torch.tensor(X_test),
                    torch.tensor(X),
                    labels,
                    members=[0, n_members - 1],
                )
            )
            expected: npt.NDArray[np.float64] = (
                pair_probs[0] + pair_probs[1]
            ) * 0.5
            np.testing.assert_allclose(
                np.asarray(
                    dist_pair.probabilities().detach().cpu().numpy(),
                    dtype=np.float64,
                ),
                expected,
                rtol=0,
                atol=1e-4,
                err_msg="the class pass of two groups is not their mixture",
            )
    np.testing.assert_array_equal(
        model.predict_proba(X_test),
        before,
        err_msg="predict_proba changed after the differentiable class pass",
    )


def _require_categorical(dist: Any) -> _differentiable.TorchCategorical:
    """Narrows a differentiable pass output to ``TorchCategorical``."""
    if not isinstance(dist, _differentiable.TorchCategorical):
        raise AssertionError(
            f"expected TorchCategorical, got {type(dist).__name__}"
        )
    return dist


def _require_finite_non_zero_grads(
    *grads: tuple[str, Any],
) -> None:
    """Checks that each gradient tensor is present, finite and non-zero."""
    for label, grad in grads:
        _require(
            grad is not None
            and bool(grad.isfinite().all())
            and bool(grad.abs().sum() > 0),
            f"the {label} gradients are missing, not finite, or all zero",
        )


def _check_explain_gives_gradients(
    name: str, params: Mapping[str, Any]
) -> None:
    """``explain(method="gradient")`` attributes each row to the features."""
    model = _differentiable_fit(name, params)
    X, y, X_test, y_test = _data()
    explanation = interp.explain(model, X_test, y_test, X, y, method="gradient")
    values = np.asarray(explanation.values)
    _require(
        values.shape[-1] == X_test.shape[1],
        "explain gives no value per feature",
    )
    _require(
        bool(np.isfinite(values).all() and np.abs(values).sum() > 0),
        "explain's gradients are not finite, or all zero",
    )


_CHECKS: tuple[_Check, ...] = (
    _check_registration,
    _check_scikit_learn_constructor,
    _check_common_api,
    _check_lazy_model_agrees,
    _check_clone_and_pickle,
    _check_cache_changes_nothing,
    _check_chunking_changes_nothing,
    _check_a_bag_of_the_whole_context_is_no_bag,
    _check_the_seed_controls_bagging,
    _check_every_transform_runs,
    _check_the_auto_recipe_is_the_default,
    _check_missing_values_run,
    _check_class_api,
    _check_the_class_limit_is_checked_before_loading,
    _check_a_single_class_loads_no_weights,
    _check_the_gradient_pass_matches_predict,
    _check_the_gradient_pass_reads_missing_values,
    _check_the_gradient_pass_follows_a_context_that_moves,
    _check_the_gradient_pass_runs_the_members_it_is_given,
    _check_the_class_gradient_pass_matches_predict,
    _check_explain_gives_gradients,
)
"""Every check, in the order :func:`backend_checks` lists them."""
