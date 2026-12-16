# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Native classification: targets, labels, distributions, scores, models.

The stand-ins' class head (a k-nearest-neighbour vote) runs the shared path
end to end, and any version without a pinned classifier is checked to refuse a
target of classes before any weights load.
"""

import inspect
import pickle
import unittest
import warnings

import fakes
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import metrics as sklearn_metrics
from sklearn import model_selection
import standins

import lazy
from lazy import _inputs
from lazy import distributions
from lazy import metrics
from lazy import testing
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _members
from lazy.models import registry


@pytest.fixture
def labelled():
    """Two features, and three string classes set by the first."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(240, 2))
    labels = np.where(
        X[:, 0] > 0.4, "hi", np.where(X[:, 0] < -0.4, "lo", "mid")
    )
    return X[:180], labels[:180], X[180:], labels[180:]


def _refuse(self):
    """Stands for a method that loads weights, in a fit that must not."""
    raise AssertionError("loaded weights")


def _model(**params):
    return standins.HistogramStandIn(
        **{"n_estimators": 3, "device": "cpu", "progress": False, **params}
    )


# -- reading the target ----------------------------------------------------


@pytest.mark.parametrize(
    "y",
    [
        np.array(["a", "b", "a"]),
        np.array([b"a", b"b", b"a"]),
        pd.Series(["x", "y", "x"], dtype="category"),
        np.array(["a", 1, 2.5], dtype=object),
        pd.Series([True, False, True]),
    ],
    ids=["str", "bytes", "categorical", "mixed-object", "bool"],
)
def test_auto_reads_explicit_classes_as_classification(y):
    assert _inputs.resolve_task("auto", y) == "classification"


@pytest.mark.parametrize(
    "y",
    [np.arange(100) % 3, np.linspace(0, 1, 50), np.array([1.0, 2.0, 1.0])],
    ids=["integers", "floats", "integral-floats"],
)
def test_auto_keeps_numbers_as_regression(y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        assert _inputs.resolve_task("auto", y) == "regression"


@pytest.mark.parametrize(
    "y",
    [
        np.array(["1.5", "2", "-3e2"]),
        np.array([b"1.5", b"2", b"-3e2"]),
        np.array(["1.5", 2.0, "-3e2"], dtype=object),
    ],
    ids=["str", "bytes", "mixed"],
)
def test_text_of_numbers_stays_a_regression_with_a_warning(y):
    with pytest.warns(lazy.LazyWarning, match="task='classification'"):
        assert _inputs.resolve_task("auto", y) == "regression"


def test_text_of_numbers_fits_as_the_numbers_it_holds(labelled):
    X, _, X_test, _ = labelled
    z = np.round(X[:, 0], 3)
    with pytest.warns(lazy.LazyWarning, match="parses as numbers"):
        text = _model().fit(X, z.astype(str))
    numbers = _model().fit(X, z)
    assert text.task_ == "regression"
    np.testing.assert_array_equal(
        text.predict_proba(X_test), numbers.predict_proba(X_test)
    )


def test_text_with_a_word_or_a_nan_is_classes():
    assert _inputs.resolve_task("auto", np.array(["1", "x"])) == (
        "classification"
    )
    assert _inputs.resolve_task("auto", np.array(["1", "nan"])) == (
        "classification"
    )


def test_a_categorical_of_numbers_is_classes():
    y = pd.Series([1.5, 2.0, 1.5], dtype="category")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _inputs.resolve_task("auto", y) == "classification"


def test_the_warnings_advise_a_cast_to_a_model_without_task():
    with pytest.warns(lazy.LazyWarning, match="Cast y to float") as caught:
        _inputs.resolve_task("auto", np.arange(400) % 4, takes_task=False)
    assert "task=" not in str(caught[0].message)
    with pytest.warns(lazy.LazyWarning, match="Cast y to float"):
        _inputs.resolve_task("auto", np.array(["1", "2"]), takes_task=False)


def test_a_model_without_task_is_advised_to_cast_a_boolean(monkeypatch):
    monkeypatch.setattr(
        lazy.BaseDensityRegressor, "_takes_task", lambda self: False
    )
    X = np.random.default_rng(0).normal(size=(40, 2))
    with pytest.warns(FutureWarning, match="Cast y to float") as caught:
        _model().fit(X, X[:, 0] > 0)
    assert "task=" not in str(caught[0].message)


def test_integers_with_few_values_warn_and_stay_regression():
    with pytest.warns(lazy.LazyWarning, match="task='classification'"):
        assert _inputs.resolve_task("auto", np.arange(400) % 4) == "regression"


def test_integers_with_many_values_or_dense_rows_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # 21 values: past CLASS_LIKE_VALUES.
        _inputs.resolve_task("auto", np.arange(2_100) % 21)
        # 3 values in 40 rows: 7.5% of them, past CLASS_LIKE_FRACTION.
        _inputs.resolve_task("auto", np.arange(40) % 3)


@pytest.mark.parametrize(
    ("y", "expected"),
    [
        (np.array([True, False]), True),
        (pd.Series([True, None, False], dtype=object), True),
        (np.array([1, 0]), False),
        (np.array(["True", "False"]), False),
    ],
    ids=["bool", "object-bool", "integers", "strings"],
)
def test_is_boolean_reads_bools_of_either_dtype(y, expected):
    assert _inputs.is_boolean(y) is expected


def test_booleans_are_classes_with_a_future_warning_on_a_classifier(
    labelled,
):
    X, _, X_test, _ = labelled
    with pytest.warns(FutureWarning, match="read as two classes"):
        model = _model().fit(X, X[:, 0] > 0)
    assert model.task_ == "classification"
    np.testing.assert_array_equal(model.classes_, [False, True])
    assert model.predict(X_test).dtype == bool


# Backends, and a version, that do not classify yet, on their fakes.
FAKED = (("tabpfn", {"version": "v3"}),)


@pytest.mark.parametrize(
    ("name", "params"), FAKED, ids=[name for name, _ in FAKED]
)
def test_booleans_regress_as_before_on_a_backend_that_cannot_classify(
    name, params, monkeypatch
):
    pytest.importorskip("torch")
    fakes.install(name, monkeypatch)
    rng = np.random.default_rng(2)
    X, X_test = rng.normal(size=(120, 2)), rng.normal(size=(20, 2))
    settings = {
        **fakes.settings(name),
        **params,
        "device": "cpu",
        "progress": False,
    }
    cls = registry.ESTIMATORS[name]
    with pytest.warns(FutureWarning, match="supports classification"):
        model = cls(**settings).fit(X, X[:, 0] > 0)
    assert model.task_ == "regression"
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        numbers = cls(**settings, task="regression").fit(
            X, (X[:, 0] > 0).astype(float)
        )
    np.testing.assert_array_equal(
        model.predict_proba(X_test), numbers.predict_proba(X_test)
    )


def test_lazy_model_regresses_on_booleans_its_backend_cannot_classify(
    monkeypatch,
):
    pytest.importorskip("torch")
    fakes.install("tabpfn", monkeypatch)
    X = np.random.default_rng(2).normal(size=(120, 2))
    params = {
        **fakes.settings("tabpfn"),
        "version": "v3",
        "device": "cpu",
        "progress": False,
    }
    with pytest.warns(FutureWarning) as caught:
        model = lazy.LazyModel("tabpfn", **params).fit(X, X[:, 0] > 0)
    assert model.task_ == "regression"
    assert model.estimator_.task_ == "regression"
    # One warning, from the wrapper: the backend is handed numbers.
    assert sum("y is boolean" in str(w.message) for w in caught) == 1


def test_an_explicit_task_is_taken_as_given_and_an_unknown_one_raises():
    y = np.array(["a", "b"])
    assert _inputs.resolve_task("regression", y) == "regression"
    assert _inputs.resolve_task("classification", np.arange(4.0)) == (
        "classification"
    )
    with pytest.raises(ValueError, match="task must be one of"):
        _inputs.resolve_task("ranking", y)


def test_labels_are_encoded_sorted_with_codes_in_that_order():
    target = _inputs.encode_classes(np.array(["b", "c", "a", "b"]), 4)
    assert list(target.classes) == ["a", "b", "c"]
    np.testing.assert_array_equal(target.codes, [1, 2, 0, 1])
    assert not target.ordered


def test_a_categorical_keeps_its_category_order_and_drops_unused_ones():
    y = pd.Categorical(
        ["lo", "hi", "lo"], categories=["hi", "mid", "lo"], ordered=True
    )
    target = _inputs.encode_classes(y, 3)
    assert list(target.classes) == ["hi", "lo"]
    np.testing.assert_array_equal(target.codes, [1, 0, 1])
    assert target.ordered


@pytest.mark.parametrize("missing", [None, np.nan], ids=["None", "NaN"])
def test_a_missing_label_is_refused_at_fit_and_at_scoring(labelled, missing):
    X, y, X_test, y_test = labelled
    broken = y.astype(object)
    broken[0] = missing
    with pytest.raises(ValueError, match="missing classes"):
        _model().fit(X, broken)
    model = _model().fit(X, y)
    broken = y_test.astype(object)
    broken[0] = missing
    for unseen in ("raise", "floor"):
        with pytest.raises(ValueError, match="missing labels"):
            model.evaluate(X_test, broken, unseen=unseen)


def test_an_unseen_label_makes_the_rps_nan_under_floor(labelled):
    X, y, X_test, y_test = labelled
    order = pd.Categorical(y, categories=["lo", "mid", "hi"], ordered=True)
    model = _model().fit(X, order)
    y_test = y_test.astype(object)
    y_test[0] = "new"
    with pytest.warns(lazy.LazyWarning, match="outside the classes"):
        table = model.evaluate(X_test, y_test, unseen="floor")
    assert np.isnan(table["rps"].iloc[0])
    assert np.isfinite(table["cde_loss"].iloc[0])


def test_a_missing_label_raises():
    with pytest.raises(ValueError, match="missing classes"):
        _inputs.encode_classes(np.array(["a", None], dtype=object), 2)


def test_the_tabularizer_reads_classes_through_the_shared_rule():
    from lazy.encoders import tabularizer  # noqa: PLC0415 - only here.

    assert not hasattr(tabularizer, "_are_classes")
    assert _inputs.are_classes(pd.Series(["a", "b"]))
    assert not _inputs.are_classes(np.arange(3))


# -- the categorical distribution ------------------------------------------


@pytest.fixture
def categorical():
    p = np.array([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3], [0.0, 0.0, 1.0]])
    return distributions.CategoricalDistribution(
        p, np.array(["a", "b", "c"], dtype=object), ordered=True
    )


def test_the_mode_is_the_most_probable_class(categorical):
    np.testing.assert_array_equal(categorical.mode(), ["b", "a", "c"])


def test_log_prob_is_the_log_of_each_rows_label(categorical):
    np.testing.assert_allclose(
        categorical.log_prob(["a", "a", "c"]),
        np.log([0.2, 0.6, 1.0]),
        rtol=0,
        atol=1e-15,
    )


def test_an_unknown_label_raises(categorical):
    with pytest.raises(ValueError, match="not among the classes"):
        categorical.codes(["z"])


def test_sampling_follows_the_probabilities_and_the_generator(categorical):
    draws = categorical.rvs(20_000, random_state=np.random.default_rng(1))
    again = categorical.rvs(20_000, random_state=np.random.default_rng(1))
    np.testing.assert_array_equal(draws, again)
    share = (draws[0] == "b").mean()
    # Four binomial standard errors of 0.5 in 20,000 draws.
    assert abs(share - 0.5) < 4 * np.sqrt(0.25 / 20_000)
    assert set(draws[2]) == {"c"}


def test_the_credible_set_takes_the_most_probable_classes_to_coverage(
    categorical,
):
    np.testing.assert_array_equal(
        categorical.credible_set(0.55),
        [[False, True, True], [True, False, False], [False, False, True]],
    )


def test_an_ordinal_cdf_and_ppf_invert_each_other(categorical):
    np.testing.assert_allclose(
        categorical.cdf(["a", "b"]),
        [[0.2, 0.7], [0.6, 0.7], [0.0, 0.0]],
        rtol=0,
        atol=1e-15,
    )
    np.testing.assert_array_equal(
        categorical.ppf([0.5, 0.65]), [["b", "b"], ["a", "b"], ["c", "c"]]
    )
    np.testing.assert_array_equal(categorical.median(), ["b", "a", "c"])
    np.testing.assert_array_equal(
        categorical.interval(0.5),
        categorical.ppf([0.25, 0.75]),
    )


def test_an_unordered_distribution_refuses_ordinal_methods():
    dist = distributions.CategoricalDistribution(
        np.array([[0.5, 0.5]]), np.array(["a", "b"])
    )
    for method, arg in (
        ("cdf", ["a"]),
        ("ppf", 0.5),
        ("interval", 0.8),
        ("pit", ["a"]),
    ):
        with pytest.raises(TypeError, match="ordered"):
            getattr(dist, method)(arg)


def test_the_randomized_pit_of_draws_is_uniform():
    rng = np.random.default_rng(5)
    p = rng.dirichlet(np.ones(4), size=4_000)
    dist = distributions.CategoricalDistribution(p, np.arange(4), ordered=True)
    draws = np.array([rng.choice(4, p=row) for row in p])
    pit = dist.pit(draws, random_state=np.random.default_rng(6))
    # Kolmogorov-Smirnov at the 0.1% level for n = 4,000.
    grid = np.sort(pit)
    ks = np.max(np.abs(grid - np.arange(1, grid.size + 1) / grid.size))
    assert ks < 1.95 / np.sqrt(grid.size)


def test_categorical_distributions_concatenate_by_rows(categorical):
    both = distributions.concatenate([categorical[:1], categorical[1:]])
    np.testing.assert_array_equal(both.probabilities, categorical.probabilities)


# -- class scores ----------------------------------------------------------


@pytest.fixture
def scored():
    rng = np.random.default_rng(11)
    p = rng.dirichlet(np.ones(4), size=500)
    classes = np.array(["w", "x", "y", "z"])
    y = classes[rng.integers(0, 4, 500)]
    return y, p, classes


def test_the_class_cde_loss_is_the_brier_score_minus_one(scored):
    y, p, classes = scored
    assert (
        abs(
            metrics.class_cde_loss(y, p, classes)
            - (metrics.brier_score(y, p, classes) - 1)
        )
        <= 1e-10
    )


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (
            metrics.brier_score,
            lambda y, p, c: sklearn_metrics.brier_score_loss(
                y, p, labels=c, scale_by_half=False
            ),
        ),
        (
            metrics.log_loss,
            lambda y, p, c: sklearn_metrics.log_loss(y, p, labels=c),
        ),
        (
            metrics.accuracy,
            lambda y, p, c: sklearn_metrics.accuracy_score(
                y, c[p.argmax(axis=1)]
            ),
        ),
        (
            metrics.balanced_accuracy,
            lambda y, p, c: sklearn_metrics.balanced_accuracy_score(
                y, c[p.argmax(axis=1)]
            ),
        ),
    ],
    ids=["brier", "log_loss", "accuracy", "balanced_accuracy"],
)
def test_each_class_score_matches_scikit_learn(scored, ours, theirs, request):
    if request.node.callspec.id == "brier" and "labels" not in (
        inspect.signature(sklearn_metrics.brier_score_loss).parameters
    ):
        pytest.skip("scikit-learn's multiclass Brier score needs 1.7 or later")
    y, p, classes = scored
    assert abs(ours(y, p, classes) - theirs(y, p, classes)) <= 1e-10


def test_the_brier_score_matches_its_definition(scored):
    y, p, classes = scored
    onehot = np.eye(len(classes))[np.searchsorted(classes, y)]
    expected = np.mean(np.sum((p - onehot) ** 2, axis=1))
    assert abs(metrics.brier_score(y, p, classes) - expected) <= 1e-10


def test_the_ranked_probability_score_matches_its_definition(scored):
    y, p, classes = scored
    codes = np.searchsorted(classes, y)
    onehot = np.eye(4)[codes]
    expected = np.mean(
        np.sum((np.cumsum(p, 1) - np.cumsum(onehot, 1)) ** 2, axis=1)
    )
    assert abs(metrics.ranked_probability_score(y, p, classes) - expected) <= (
        1e-10
    )


def test_the_calibration_error_keeps_ties_in_one_bin():
    p = np.array([[0.6, 0.4]] * 4)
    first = metrics.expected_calibration_error([0, 0, 1, 1], p, n_bins=2)
    second = metrics.expected_calibration_error([0, 1, 0, 1], p, n_bins=2)
    # One bin of confidence 0.6 and accuracy 0.5.
    assert abs(first - 0.1) <= 1e-12 and abs(second - 0.1) <= 1e-12


def test_the_calibration_error_does_not_depend_on_the_row_order(scored):
    y, p, classes = scored
    # Rounded, so that many rows tie.
    p = np.round(p, 1) + 1e-3
    rng = np.random.default_rng(4)
    expected = metrics.expected_calibration_error(y, p, classes)
    for _ in range(5):
        order = rng.permutation(len(y))
        assert (
            abs(
                metrics.expected_calibration_error(y[order], p[order], classes)
                - expected
            )
            <= 1e-12
        )


def test_a_perfect_calibration_has_no_calibration_error():
    p = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    assert metrics.expected_calibration_error([0, 1, 0], p) == 0.0


def test_an_unseen_label_raises_unless_floored(scored):
    _, p, classes = scored
    y = np.array(["w"] * 499 + ["q"])
    with pytest.raises(ValueError, match="unseen='floor'"):
        metrics.class_cde_loss(y, p, classes)
    with pytest.warns(lazy.LazyWarning):
        floored = metrics.per_object_class_scores(y, p, classes, unseen="floor")
    # A class of probability 0: its Brier term is sum(p^2) + 1.
    assert abs(floored["brier"][-1] - (np.sum(p[-1] ** 2) + 1)) <= 1e-12
    assert abs(floored["log_loss"][-1] + np.log(metrics.NLL_DENSITY_FLOOR)) <= (
        1e-12
    )


def test_the_torch_categorical_matches_the_numpy_scores(scored):
    torch = pytest.importorskip("torch")
    from lazy.models import _differentiable  # noqa: PLC0415 - as torch.

    y, p, classes = scored
    codes = np.searchsorted(classes, y)
    density = _differentiable.TorchCategorical(torch.tensor(np.log(p)))
    np.testing.assert_allclose(
        density.probabilities().numpy(), p, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        density.log_prob(torch.tensor(codes)).numpy(),
        np.log(p[np.arange(len(p)), codes]),
        rtol=0,
        atol=1e-12,
    )
    assert (
        abs(
            float(density.brier(torch.tensor(codes)).mean())
            - metrics.brier_score(y, p, classes)
        )
        <= 1e-10
    )


# -- stratified bags -------------------------------------------------------


def test_stratum_counts_give_every_class_one_row_then_share_by_size():
    rng = np.random.default_rng(0)
    np.testing.assert_array_equal(
        _members.stratum_counts(np.array([90, 9, 1]), 10, rng), [8, 1, 1]
    )
    np.testing.assert_array_equal(
        _members.stratum_counts(np.array([150, 40, 10]), 20, rng), [15, 4, 1]
    )


def test_a_small_bag_takes_the_largest_classes_ties_at_random():
    sizes = np.array([1, 1, 1, 97])
    picked = set()
    rng = np.random.default_rng(1)
    for _ in range(50):
        counts = _members.stratum_counts(sizes, 3, rng)
        assert counts.sum() == 3 and (counts <= 1).all()
        assert counts[3] == 1
        picked.add(tuple(counts[:3]))
    # Each pair of the three ties is drawn.
    assert picked == {(0, 1, 1), (1, 0, 1), (1, 1, 0)}


def test_stratum_counts_hold_as_many_classes_as_fit_within_sizes():
    rng = np.random.default_rng(2)
    for _ in range(2_000):
        sizes = rng.integers(1, 30, rng.integers(1, 8))
        bag_rows = int(rng.integers(1, sizes.sum() + 1))
        counts = _members.stratum_counts(sizes, bag_rows, rng)
        assert counts.sum() == bag_rows
        assert ((counts >= 0) & (counts <= sizes)).all()
        assert (counts > 0).sum() >= min(bag_rows, sizes.size)


def test_stratified_bags_hold_every_class_in_proportion():
    strata = np.repeat([0, 1, 2], [150, 40, 10])
    bags = _members.draw_bags(6, 20, 200, 0, strata=strata)
    for bag in bags:
        np.testing.assert_array_equal(
            np.bincount(strata[bag], minlength=3), [15, 4, 1]
        )


# -- the model -------------------------------------------------------------


def test_string_labels_fit_and_predict_labels(labelled):
    X, y, X_test, y_test = labelled
    model = _model().fit(X, y)
    assert model.task_ == "classification"
    assert list(model.classes_) == ["hi", "lo", "mid"]
    predicted = model.predict(X_test)
    assert set(predicted) <= set(model.classes_)
    assert (predicted == y_test).mean() > 0.8


def test_predict_proba_is_in_the_order_of_classes(labelled):
    X, y, X_test, _ = labelled
    model = _model().fit(X, y)
    p = model.predict_proba(X_test)
    assert p.shape == (len(X_test), 3)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        model.predict(X_test), model.classes_[p.argmax(axis=1)]
    )
    np.testing.assert_allclose(
        np.exp(model.predict_log_proba(X_test)), p, rtol=1e-12
    )


def test_predict_proba_is_exactly_the_distributions_probabilities():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(300, 3))
    y = np.array([f"c{k}" for k in range(10)])[np.arange(300) % 10]
    model = _model(n_estimators=5, bag_size=0.7).fit(X, y)
    X_test = rng.normal(size=(200, 3))
    np.testing.assert_array_equal(
        model.predict_proba(X_test),
        model.predict_distribution(X_test).probabilities,
    )


def test_predict_set_matches_the_distributions_credible_set(labelled):
    X, y, X_test, _ = labelled
    model = _model().fit(X, y)
    np.testing.assert_array_equal(
        model.predict_set(X_test, 0.8),
        model.predict_distribution(X_test).credible_set(0.8),
    )


def test_score_is_minus_the_class_cde_loss(labelled):
    X, y, X_test, y_test = labelled
    model = _model().fit(X, y)
    expected = -metrics.class_cde_loss(
        y_test, model.predict_proba(X_test), model.classes_
    )
    assert abs(model.score(X_test, y_test) - expected) <= 1e-12


def test_evaluate_gives_the_class_scores(labelled):
    X, y, X_test, y_test = labelled
    table = _model().fit(X, y).evaluate(X_test, y_test)
    for column in ("cde_loss", "brier", "log_loss", "accuracy", "ece"):
        assert column in table.columns


def test_score_floors_an_unseen_label_only_when_asked(labelled):
    X, y, X_test, y_test = labelled
    model = _model().fit(X, y)
    y_test = y_test.copy()
    y_test[0] = "new"
    with pytest.raises(ValueError, match="unseen='floor'"):
        model.score(X_test, y_test)
    with pytest.warns(lazy.LazyWarning):
        assert np.isfinite(model.score(X_test, y_test, unseen="floor"))


def test_a_classifier_refuses_the_density_methods(labelled):
    X, y, X_test, y_test = labelled
    model = _model().fit(X, y)
    for call in (
        lambda: model.predict_quantiles(X_test, [0.5]),
        lambda: model.predict_interval(X_test, 0.8),
        lambda: model.predict_cdf(X_test),
        lambda: model.predict_pit(X_test, y_test),
        lambda: model.predict_pdf(X_test),
    ):
        with pytest.raises(TypeError):
            call()
    with pytest.raises(ValueError, match="'mode'"):
        model.predict(X_test, method="median")


def test_an_ordinal_classifier_supports_quantiles_interval_cdf_pit_and_median(
    labelled,
):
    from sklearn import preprocessing  # noqa: PLC0415 - only here.

    X, y, X_test, y_test = labelled
    cats = ["lo", "mid", "hi"]
    y_ord = pd.Categorical(y, categories=cats, ordered=True)
    y_test_ord = pd.Categorical(y_test, categories=cats, ordered=True)
    model = _model().fit(X, y_ord)
    dist = model.predict_distribution(X_test)
    assert model.ordered_ is True
    assert list(model.classes_) == cats

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        np.testing.assert_array_equal(model.predict(X_test), dist.mode())
    np.testing.assert_array_equal(
        model.predict(X_test, method="median"), dist.median()
    )
    with pytest.raises(ValueError, match="'mode' or 'median'"):
        model.predict(X_test, method="mean")

    np.testing.assert_array_equal(
        model.predict_quantiles(X_test, [0.16, 0.5, 0.84]),
        dist.ppf([0.16, 0.5, 0.84]),
    )
    np.testing.assert_array_equal(
        model.predict_interval(X_test, 0.8), dist.interval(0.8)
    )
    np.testing.assert_array_equal(
        model.predict_cdf(X_test), dist.cdf(model.classes_)
    )
    with pytest.raises(ValueError, match="not on a grid"):
        model.predict_cdf(X_test, [0.0, 1.0])

    pit = model.predict_pit(X_test, y_test_ord, random_state=7)
    assert pit.shape == (len(X_test),)
    assert np.all((pit >= 0.0) & (pit <= 1.0))
    np.testing.assert_array_equal(pit, dist.pit(y_test_ord, random_state=7))
    assert not np.array_equal(
        pit, model.predict_pit(X_test, y_test_ord, random_state=8)
    )

    piped = lazy.make_pipeline(preprocessing.StandardScaler(), _model())
    piped.fit(X, y_ord)
    np.testing.assert_array_equal(
        piped.predict(X_test, method="median"),
        piped.predict_distribution(X_test).median(),
    )
    np.testing.assert_array_equal(
        piped.predict_quantiles(X_test, [0.25, 0.75]),
        piped.predict_interval(X_test, 0.5),
    )
    np.testing.assert_array_equal(
        piped.predict_cdf(X_test),
        piped.predict_distribution(X_test).cdf(piped.classes_),
    )
    np.testing.assert_array_equal(
        piped.predict_pit(X_test, y_test_ord, random_state=11),
        piped.predict_distribution(X_test).pit(y_test_ord, random_state=11),
    )


def test_a_pickled_classifier_predicts_the_same(labelled):
    X, y, X_test, _ = labelled
    model = _model(bag_size=0.5).fit(X, y)
    again = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        again.predict_proba(X_test), model.predict_proba(X_test)
    )
    np.testing.assert_array_equal(again.classes_, model.classes_)


def test_an_old_pickle_without_the_class_parameters_unpickles(labelled):
    X, y, X_test, _ = labelled
    model = _model().fit(X, np.where(y == "hi", 1.0, 0.0))
    state = model.__getstate__()
    for key in (
        "task",
        "class_shuffle",
        "class_prior",
        "class_extension",
        "task_",
    ):
        state.pop(key)
    old = standins.HistogramStandIn.__new__(standins.HistogramStandIn)
    old.__setstate__(state)
    assert old.task == "auto"
    assert old.class_shuffle is True
    assert old.class_prior == "context"
    assert old.class_extension == "auto"
    assert old.task_ == "regression"
    np.testing.assert_array_equal(
        old.predict_proba(X_test), model.predict_proba(X_test)
    )


def test_class_shuffle_changes_the_members_and_is_recorded(labelled):
    X, y, X_test, _ = labelled
    shuffled = _model().fit(X, y)
    fixed = _model(class_shuffle=False).fit(X, y)
    assert shuffled.provenance_["class_shuffle"] is True
    assert fixed.provenance_["class_shuffle"] is False
    assert not np.array_equal(
        shuffled.predict_proba(X_test), fixed.predict_proba(X_test)
    )


def test_bags_of_a_classifier_are_stratified(labelled):
    X, y, _, _ = labelled
    model = _model(n_estimators=4, bag_size=0.2).fit(X, y)
    codes = np.searchsorted(model.classes_, y)
    for group in model.member_groups_:
        for rows in group.member_rows or (group.rows,):
            assert np.unique(codes[rows]).size == 3


def test_chunked_predictions_match_one_pass(labelled):
    X, y, X_test, _ = labelled
    whole = _model(chunk_size=0).fit(X, y).predict_proba(X_test)
    chunked = _model(chunk_size=7).fit(X, y).predict_proba(X_test)
    np.testing.assert_allclose(chunked, whole, rtol=0, atol=1e-12)


def test_a_single_class_answers_it_with_certainty_and_loads_nothing(
    labelled, monkeypatch
):
    X, _, X_test, _ = labelled

    monkeypatch.setattr(standins.HistogramStandIn, "_load_checkpoint", _refuse)
    model = _model().fit(X, ["only"] * len(X))
    np.testing.assert_array_equal(
        model.predict_proba(X_test), np.ones((len(X_test), 1))
    )
    assert (model.predict(X_test) == "only").all()


def test_too_many_classes_fail_before_loading_naming_the_limit(
    labelled, monkeypatch
):
    X, _, _, _ = labelled

    monkeypatch.setattr(standins.HistogramStandIn, "_load_checkpoint", _refuse)
    with pytest.raises(ValueError, match=r"at most 12 classes.*tabpfn"):
        _model(task="classification").fit(X, np.arange(len(X)) % 13)


def test_the_limit_names_the_backends_that_go_further():
    message = _ensemble._class_alternatives(40, "tabfm", "v1.1")
    assert "causilo (ECOC)" in message
    assert "kumo (ECOC)" in message
    assert "tabicl (hierarchical)" in message
    assert "tabpfn at v3.5 or v3.5-fast (up to 160)" in message
    assert "tabfm" not in message
    assert "limix" not in message
    assert "These will too" not in message


def test_the_limit_names_the_backends_own_other_versions():
    X = np.random.default_rng(0).normal(size=(220, 2))
    with pytest.raises(ValueError) as caught:
        lazy.TabPFNBarDistribution(
            version="v2.5", device="cpu", task="classification"
        ).fit(X, np.arange(220) % 11)
    assert "tabpfn at v3.5 or v3.5-fast (up to 160)" in str(caught.value)


def test_an_unconfirmed_limit_says_so():
    X = np.random.default_rng(0).normal(size=(220, 2))
    with pytest.raises(ValueError, match="at most 10 classes .unconfirmed"):
        lazy.TabPFNBarDistribution(
            version="v3", device="cpu", task="classification"
        ).fit(X, np.arange(220) % 11)


def test_the_limit_names_a_backend_that_classifies_apart(monkeypatch):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    planned_cls = type(
        "FutureModel",
        (standins.HistogramStandIn,),
        {
            "max_classes": {"v0": 20},
            "_has_class_head": lambda self: False,
        },
    )
    monkeypatch.setitem(registry.ESTIMATORS, "planned", planned_cls)
    message = _ensemble._class_alternatives(11, "tabfm", "v1.1")
    ready, planned = message.split("once their classifiers")
    assert "standin at v0 (up to 12)" in ready
    assert "tabpfn at v3.5" in ready
    assert "kumo (ECOC)" in ready
    assert "planned at v0 (up to 20)" in planned


_REFUSING = [
    (name, {})
    for name, cls in sorted(registry.ESTIMATORS.items())
    if not cls()._has_class_head()
] + [("tabpfn", {"version": "v3"})]
"""Backends, and versions, without a class head yet."""


@pytest.mark.parametrize(
    ("name", "params"), _REFUSING, ids=[name for name, _ in _REFUSING]
)
def test_a_real_backend_refuses_classes_before_loading(
    name, params, monkeypatch
):
    cls = registry.ESTIMATORS[name]

    monkeypatch.setattr(cls, "_load_checkpoint", _refuse)
    monkeypatch.setattr(cls, "_import_backend", _refuse)
    X = np.random.default_rng(0).normal(size=(30, 2))
    with pytest.raises(NotImplementedError, match="issues/695"):
        cls(**params).fit(X, np.array(["a", "b", "c"] * 10))
    with pytest.raises(NotImplementedError, match="issues/695"):
        cls(**params, task="classification").fit(X, np.arange(30) % 2 == 0)


@pytest.mark.parametrize("name", sorted(registry.ESTIMATORS))
def test_every_backend_takes_task_and_class_shuffle(name):
    params = registry.ESTIMATORS[name]().get_params()
    assert params["task"] == "auto"
    assert params["class_shuffle"] is True
    assert params["class_prior"] == "context"
    assert params["class_extension"] == "auto"


def test_task_regression_fits_labels_that_are_numbers_as_numbers(labelled):
    X, _, _, _ = labelled
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        model = _model(task="regression").fit(X, X[:, 0] > 0)
    assert model.task_ == "regression"
    assert not hasattr(model, "classes_")


def test_a_regression_is_unchanged_by_the_class_parameters(labelled):
    X, _, X_test, _ = labelled
    z = X[:, 0] + 0.1 * X[:, 1]
    default = _model().fit(X, z).predict_proba(X_test)
    other = _model(
        class_shuffle=False, class_extension="ecoc", task="regression"
    ).fit(X, z)
    np.testing.assert_array_equal(other.predict_proba(X_test), default)


def test_a_pipeline_forwards_the_class_methods(labelled):
    from sklearn import preprocessing  # noqa: PLC0415 - only here.

    X, y, X_test, y_test = labelled
    piped = lazy.make_pipeline(preprocessing.StandardScaler(), _model())
    piped.fit(X, y)
    scaler, model = piped.steps[0][1], piped.steps[-1][1]
    scaled = scaler.transform(X_test)
    np.testing.assert_array_equal(
        piped.predict_set(X_test, 0.8), model.predict_set(scaled, 0.8)
    )
    np.testing.assert_array_equal(
        piped.predict_log_proba(X_test), model.predict_log_proba(scaled)
    )
    assert piped.score(X_test, y_test) == model.score(scaled, y_test)
    assert np.array_equal(piped.classes_, model.classes_)


# -- LazyClassifier --------------------------------------------------------


def test_lazy_classifier_prints_its_own_name_without_its_task():
    assert repr(lazy.LazyClassifier("tabicl", n_estimators=4)) == (
        "LazyClassifier('tabicl', n_estimators=4)"
    )
    assert "task='classification'" in repr(
        lazy.LazyModel("tabicl", task="classification")
    )


def test_lazy_classifier_is_a_classifier_before_it_is_fitted():
    model = lazy.LazyClassifier("tabpfn")
    assert sklearn_base.is_classifier(model)
    assert not sklearn_base.is_regressor(model)
    assert model.get_params()["task"] == "classification"
    assert sklearn_base.clone(model).get_params() == model.get_params()


def test_lazy_classifier_refuses_another_task(labelled):
    X, y, _, _ = labelled
    with pytest.raises(ValueError, match="must be 'classification'"):
        lazy.LazyClassifier("tabpfn", task="regression").fit(X, y)


def test_lazy_classifier_delegates_to_the_backend(labelled, monkeypatch):
    X, y, X_test, _ = labelled
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    model = lazy.LazyClassifier("standin", n_estimators=3, progress=False)
    model.fit(X, y)
    direct = _model(task="classification").fit(X, y)
    np.testing.assert_array_equal(
        model.predict_proba(X_test), direct.predict_proba(X_test)
    )
    np.testing.assert_array_equal(model.classes_, direct.classes_)
    assert (
        abs(
            model.score(X_test, y[: len(X_test)])
            - direct.score(X_test, y[: len(X_test)])
        )
        <= 1e-12
    )


def test_cross_val_score_splits_a_lazy_classifier_by_class(
    labelled, monkeypatch
):
    X, y, _, _ = labelled
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    seen = []
    original = standins.HistogramStandIn._fit_class_group

    def record(self, X, codes, group):
        seen.append(np.bincount(codes, minlength=3))
        return original(self, X, codes, group)

    monkeypatch.setattr(standins.HistogramStandIn, "_fit_class_group", record)
    model = lazy.LazyClassifier("standin", n_estimators=1, progress=False)
    scores = model_selection.cross_val_score(model, X, y, cv=3)
    assert np.isfinite(scores).all()
    counts = np.bincount(np.searchsorted(["hi", "lo", "mid"], y))
    for fold in seen:
        np.testing.assert_allclose(fold, counts * 2 / 3, atol=1)


# -- checkpoints -----------------------------------------------------------


def test_every_pinned_checkpoint_keeps_its_key_and_task():
    both = {
        "limix:v2",
        "tabfm:v1.0",
        "tabfm:v1.1",
        "tabpfn:v3.5",
        "tabpfn:v3.5-fast",
    }
    for key, spec in _hub.CHECKPOINTS.items():
        assert spec.key == key
        if spec.task == "classification":
            assert key.endswith(":classifier")
            assert f"{spec.backend}:{spec.version}" in _hub.CHECKPOINTS
        else:
            assert spec.task == ("both" if key in both else "regression")
            assert key == f"{spec.backend}:{spec.version}"


def test_a_classifier_checkpoint_is_filed_apart_from_its_regressor():
    spec = _hub.get_checkpoint("tabpfn")
    import dataclasses  # noqa: PLC0415 - only here.

    classifier = dataclasses.replace(spec, task="classification")
    assert classifier.key == f"{spec.key}:classifier"
    assert dataclasses.replace(spec, task="both").key == spec.key


# -- the exported checks ---------------------------------------------------


CLASS_CHECKS = (
    "class_api",
    "the_class_limit_is_checked_before_loading",
    "a_single_class_loads_no_weights",
)


@pytest.mark.parametrize("label", CLASS_CHECKS)
def test_the_class_checks_pass_on_the_stand_in(label, monkeypatch):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    testing.backend_checks("standin", n_estimators=2)[label]()


# The fakes have no classifier, so a backend whose default version
# classifies (TabICL, TabPFN) runs class_api on upstream's code, on small
# random networks, in test_upstream_classifiers.py, which also runs it on
# TabPFN v3, which refuses.
_FAKE_CLASS_CHECKS = []
for _name, _cls in sorted(registry.ESTIMATORS.items()):
    _skipped = {"class_api"} if _cls()._has_class_head() else set()
    _FAKE_CLASS_CHECKS.extend(
        (_name, label) for label in CLASS_CHECKS if label not in _skipped
    )


@pytest.mark.parametrize(("name", "label"), _FAKE_CLASS_CHECKS)
def test_the_class_checks_pass_on_every_backend_without_a_class_head(
    name, label, monkeypatch
):
    pytest.importorskip("torch")
    fakes.install(name, monkeypatch)
    try:
        testing.backend_checks(name, **fakes.settings(name))[label]()
    except unittest.SkipTest:
        # Only a limit the version's package goes past is skipped.
        assert label == "the_class_limit_is_checked_before_loading"
        cls = registry.ESTIMATORS[name]
        assert cls(**fakes.settings(name)).version in cls.many_classes


def test_the_class_api_check_fails_a_backend_that_ignores_class_shuffle(
    monkeypatch,
):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    original = _ensemble.ContextEnsembleEstimator._fit_classes

    def forget(self, X, y):
        original(self, X, y)
        self.provenance_.pop("class_shuffle")

    monkeypatch.setattr(standins.HistogramStandIn, "_fit_classes", forget)
    with pytest.raises(AssertionError, match="class_shuffle"):
        testing.backend_checks("standin", n_estimators=2)["class_api"]()
