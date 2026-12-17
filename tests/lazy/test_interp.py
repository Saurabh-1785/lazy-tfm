# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""lazy.interp: the Shapley arithmetic on known games, and explain itself."""

import contextlib
import dataclasses
import functools
import itertools
import warnings

import fakes
from matplotlib import colors
from matplotlib import container
from matplotlib import markers
from matplotlib import ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import special
from scipy import stats
from sklearn import base as sklearn_base
from sklearn import compose
from sklearn import decomposition
from sklearn import dummy
from sklearn import exceptions
from sklearn import impute
from sklearn import preprocessing
import standins

import lazy
from lazy import _paths
from lazy import interp
from lazy import plotting
from lazy.plotting import _interp_style
from lazy.plotting import attribution


def _game(n_features, seed, pairwise_only):
    """A value function with known values, and its table by bit mask.

    The values have shape (2**p, 2, 3): two statistics of three rows.
    """
    rng = np.random.default_rng(seed)
    masks = np.arange(1 << n_features)
    members = (masks[:, None] >> np.arange(n_features)) & 1 == 1
    if pairwise_only:
        single = rng.normal(size=(n_features, 2, 3))
        pair = np.triu(rng.normal(size=(n_features, n_features)), 1)
        table = np.einsum("mj,jsn->msn", members, single)
        table += np.einsum("mj,mk,jk->m", members, members, pair)[:, None, None]
    else:
        table = rng.normal(size=(1 << n_features, 2, 3))

    def value_function(coalitions):
        return table[coalitions @ (1 << np.arange(n_features))]

    return value_function, table


def _shapley_by_definition(table, n_features):
    """The mean gain of each feature over every order of the features."""
    orders = list(itertools.permutations(range(n_features)))
    values = np.zeros((*table.shape[1:], n_features))
    for order in orders:
        mask = 0
        for j in order:
            values[..., j] += table[mask | (1 << j)] - table[mask]
            mask |= 1 << j
    return values / len(orders)


def test_exact_shapley_values_are_the_mean_gain_over_every_order():
    value_function, table = _game(4, seed=0, pairwise_only=False)
    values, full, empty = interp._exact_shapley(value_function, 4)
    np.testing.assert_allclose(
        values, _shapley_by_definition(table, 4), atol=1e-12
    )
    np.testing.assert_array_equal(full, table[-1])
    np.testing.assert_array_equal(empty, table[0])


def test_antithetic_pairs_are_exact_when_features_interact_in_pairs():
    value_function, table = _game(5, seed=1, pairwise_only=True)
    values, full, empty, draws = interp._sampled_shapley(
        value_function, 5, 4, np.random.default_rng(0)
    )
    expected = _shapley_by_definition(table, 5)
    np.testing.assert_allclose(values, expected, atol=1e-12)
    # Each pair alone is exact, so a draw that splits a pair is not.
    assert draws.shape == (*expected.shape, 2)
    np.testing.assert_allclose(
        draws, np.broadcast_to(expected[..., None], draws.shape), atol=1e-12
    )
    np.testing.assert_array_equal(full, table[-1])
    np.testing.assert_array_equal(empty, table[0])


@pytest.fixture(name="data")
def _data():
    """A target that follows ``signal``; ``noise`` and ``zero`` say nothing.

    Returns the context features and targets, then those of the 40 rows to
    explain.
    """
    rng = np.random.default_rng(5)
    X = pd.DataFrame(
        {
            "signal": rng.normal(size=240),
            "noise": rng.normal(size=240),
            "zero": np.zeros(240),
        }
    )
    y = 3.0 * X["signal"].to_numpy() + rng.normal(0.0, 0.1, 240)
    return X[:200], y[:200], X[200:], y[200:]


@pytest.fixture(name="model")
def _model():
    return standins.HistogramStandIn(n_estimators=2, progress=False)


@pytest.mark.parametrize(
    "options",
    [
        {"method": "shapley"},
        {"method": "shapley", "n_permutations": 4},
        {"method": "loco"},
        {"method": "permutation"},
    ],
    ids=["exact", "sampled", "loco", "permutation"],
)
def test_the_feature_that_sets_the_target_is_the_most_important(
    data, model, options
):
    X_context, y_context, X, y = data
    model.fit(X_context, y_context)
    explanation = interp.explain(
        model, X, y, X_context, y_context, metric=interp.METRICS, **options
    )
    importance = explanation.importance()
    assert list(importance.index) == ["signal", "noise", "zero"]
    assert list(importance.columns) == list(interp.METRICS)
    scores = [name for name in interp.METRICS if name not in interp.PREDICTIONS]
    assert (importance[scores].idxmax() == "signal").all()
    # Contributions to the mean cancel over rows, so it is ranked by their
    # magnitudes.
    absolute = explanation.importance("mean", signed=False)
    assert absolute["mean"].idxmax() == "signal"
    # The stand-in's CRPS without the signal is the spread of the target,
    # about 3, so the signal gains more than 1 by any method.
    assert importance.loc["signal", "crps"] > 1.0
    assert explanation.table("nll").shape == (40, 3)


def test_shapley_values_sum_to_what_the_features_add(data, model):
    X_context, y_context, X, y = data
    explanation = interp.explain(
        model, X, y, X_context, y_context, method="shapley"
    )
    np.testing.assert_allclose(
        explanation.values.sum(axis=-1),
        explanation.full_values - explanation.base_values,
        atol=1e-10,
    )


def test_loco_is_the_loss_of_a_refit_without_the_feature(data, model):
    X_context, y_context, X, y = data
    grid = lazy.Grid.linear(-12.0, 12.0, 300, normalization="trapezoid")
    explanation = interp.explain(
        model,
        X,
        y,
        X_context,
        y_context,
        metric="crps",
        method="loco",
        y_grid=grid,
    )
    kept = ["noise", "zero"]
    pdfs = model.fit(X_context[kept], y_context).predict_proba(X[kept], grid)
    without = -lazy.metrics.per_object_crps(y, grid, pdfs)
    np.testing.assert_allclose(
        explanation.table("crps")["signal"],
        explanation.full_values[0] - without,
        atol=1e-12,
    )


def test_permuting_a_constant_feature_changes_nothing(data, model):
    X_context, y_context, X, y = data
    model.fit(X_context, y_context)
    before = X.copy()
    explanation = interp.explain(model, X, y, n_repeats=2)
    assert explanation.method == "permutation"
    assert explanation.base_values is None
    np.testing.assert_array_equal(explanation.values[..., 2], 0.0)
    pd.testing.assert_frame_equal(X, before)


@pytest.mark.parametrize("method", ["loco", "shapley"])
def test_a_group_of_columns_is_one_feature(data, model, method):
    X_context, y_context, X, y = data
    grouped = interp.explain(
        model,
        X,
        y,
        X_context,
        y_context,
        method=method,
        groups={"rest": ["zero", "noise"]},
    )
    assert grouped.feature_names == ("signal", "rest")
    assert grouped.values.shape == (1, 40, 2)
    singles = interp.explain(
        model,
        X,
        y,
        X_context,
        y_context,
        method=method,
        groups={"s": ["signal"]},
    )
    plain = interp.explain(model, X, y, X_context, y_context, method=method)
    np.testing.assert_array_equal(singles.values, plain.values)


def test_the_same_seed_gives_the_same_values(data, model):
    X_context, y_context, X, y = data
    first, second = (
        interp.explain(
            model,
            X,
            y,
            X_context,
            y_context,
            method="shapley",
            n_permutations=2,
            random_state=7,
        )
        for _ in range(2)
    )
    np.testing.assert_array_equal(first.values, second.values)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"method": "shap"}, "method must be"),
        ({"method": "loco", "X_context": None}, "given together"),
        ({"method": "loco", "X_context": None, "y_context": None}, "needs X_"),
        ({"method": "shapley", "n_permutations": 3}, "must be even"),
        ({"groups": {"g": ["missing"]}}, "not a feature at the input"),
        ({"groups": {"a": ["zero"], "b": ["zero"]}}, "in two groups"),
        ({"groups": {"noise": ["zero"]}}, "name of a feature"),
        ({"n_repeats": 3}, "n_repeats does not apply"),
        ({"method": "loco", "n_permutations": 2}, "does not apply"),
        ({"method": "gradient", "n_steps": 4}, "n_steps does not apply"),
        ({"baseline": np.zeros(3)}, "baseline does not apply"),
        ({"metric": "r2"}, r"metric must be one of \('cde_loss', 'crps'"),
        ({"metric": []}, "metric must be one of"),
        ({"metric": ["nll", "nll"]}, "names a metric twice"),
        ({"method": "permutation", "exact": True}, "exact does not apply"),
        ({"exact": 1}, "exact must be True, False or None"),
    ],
)
def test_a_bad_argument_is_refused_by_name(data, model, options, message):
    X_context, y_context, X, y = data
    arguments = {"X_context": X_context, "y_context": y_context} | options
    with pytest.raises(ValueError, match=message):
        interp.explain(model, X, y, **arguments)


def test_a_context_with_other_columns_is_refused(data, model):
    X_context, y_context, X, y = data
    with pytest.raises(ValueError, match="must have the columns of X"):
        interp.explain(model, X, y, X_context[["signal", "zero"]], y_context)


def test_permutation_needs_a_fitted_model(data, model):
    _, _, X, y = data
    with pytest.raises(exceptions.NotFittedError):
        interp.explain(model, X, y)


def test_a_metric_that_was_not_attributed_is_refused():
    explanation = interp.Explanation(
        "loco",
        interp._check_metric("crps"),
        ("a",),
        np.zeros((1, 2, 1)),
        np.zeros((1, 2)),
        None,
    )
    for show in (explanation.table, explanation.plot):
        with pytest.raises(ValueError, match="metric must be one of"):
            show("nll")


def _explanation(names=("crps", "mean"), n_rows=40, seed=0):
    """An explanation of random values of three features, a to c."""
    values = np.random.default_rng(seed).normal(size=(len(names), n_rows, 3))
    # Feature c matters most to the first metric, and a least.
    values[0] += [[0.0, -1.0, 2.0]]
    return interp.Explanation(
        "shapley",
        interp._check_metric(names),
        ("a", "b", "c"),
        values,
        np.zeros((len(names), n_rows)),
        None,
    )


def _labels(ax):
    """The features labelled on a bar chart, from top to bottom."""
    ticks = zip(ax.get_yticks(), ax.get_yticklabels(), strict=True)
    return [label.get_text() for _, label in sorted(ticks, reverse=True)]


def _widths(ax):
    """The lengths of the bars of a bar chart, from top to bottom."""
    bars = sorted(ax.patches, key=lambda bar: -bar.get_y())
    return [bar.get_width() for bar in bars]


@pytest.mark.parametrize("signed", [True, False])
def test_importance_is_the_mean_of_the_values_or_of_their_magnitudes(signed):
    explanation = _explanation()
    importance = explanation.importance(signed=signed)
    transform = (lambda values: values) if signed else np.abs
    expected = transform(explanation.values).mean(axis=1).T
    np.testing.assert_allclose(importance.to_numpy(), expected)
    assert list(importance.columns) == ["crps", "mean"]
    assert importance.attrs["signed"] is signed


def test_the_bootstrap_interval_is_seeded_and_holds_the_importance():
    explanation = _explanation()
    first, again, other = (
        explanation.importance("mean", uncertainty="bootstrap", seed=seed)
        for seed in (0, 0, 1)
    )
    pd.testing.assert_frame_equal(first, again)
    assert not first.equals(other)
    assert list(first.columns) == ["mean", "mean_lower", "mean_upper"]
    assert (first["mean_lower"] < first["mean"]).all()
    assert (first["mean"] < first["mean_upper"]).all()


def test_the_bootstrap_interval_has_the_width_of_the_standard_error():
    # The 16-84% interval of a mean spans about two standard errors.
    explanation = _explanation(n_rows=400)
    importance = explanation.importance("crps", uncertainty="bootstrap")
    width = importance["crps_upper"] - importance["crps_lower"]
    error = explanation.values[0].std(axis=0) / np.sqrt(400)
    # With 2,000 resamples, the quantiles of the width scatter by about 3%.
    np.testing.assert_allclose(width, 2 * error, rtol=0.1)


def test_exact_values_have_no_error_of_the_methods_own():
    with pytest.raises(ValueError, match="'shapley' keeps none"):
        _explanation().importance(uncertainty="method")


@pytest.mark.parametrize("signed", [True, False])
def test_the_method_interval_is_the_jackknife_over_the_shuffles(
    data, model, signed
):
    X_context, y_context, X, y = data
    model.fit(X_context, y_context)
    explanation = interp.explain(model, X, y, method="permutation", n_repeats=4)
    draws = explanation.draws
    assert draws.shape == (*explanation.values.shape, 4)
    np.testing.assert_allclose(draws.mean(axis=-1), explanation.values)
    importance = explanation.importance(
        signed=signed, uncertainty="method", interval=(0.16, 0.84)
    )
    # Each shuffle left out in turn, by its definition.
    left_out = [np.delete(draws, r, axis=-1).mean(axis=-1) for r in range(4)]
    if not signed:
        left_out = [np.abs(one) for one in left_out]
    estimates = np.stack([one.mean(axis=1) for one in left_out])
    error = np.sqrt(3 / 4 * ((estimates - estimates.mean(0)) ** 2).sum(0))
    centre = importance["cde_loss"].to_numpy()
    np.testing.assert_allclose(
        importance["cde_loss_upper"] - centre, special.ndtri(0.84) * error[0]
    )
    np.testing.assert_allclose(
        centre - importance["cde_loss_lower"], special.ndtri(0.84) * error[0]
    )
    assert importance.attrs["n_draws"] == 4
    one = interp.explain(model, X, y, method="permutation", n_repeats=1)
    with pytest.raises(ValueError, match="keeps 1"):
        one.importance(uncertainty="method")
    # A normal interval is infinite at 0 and misses its point off-centre.
    for interval in ((0.0, 0.84), (0.6, 0.9)):
        with pytest.raises(ValueError, match="0 < lower < 0.5 < upper < 1"):
            explanation.importance(uncertainty="method", interval=interval)


@pytest.mark.parametrize(
    "options",
    [
        {"metric": []},
        {"metric": ["crps", "crps"]},
        {"signed": "yes"},
        {"uncertainty": "jackknife"},
        {"n_resamples": 0},
        {"seed": 0.5},
        {"interval": (0.84, 0.16)},
        {"interval": (0.16,)},
    ],
)
def test_importance_refuses_bad_arguments(options):
    with pytest.raises(ValueError, match="must"):
        _explanation().importance(**options)


@pytest.mark.parametrize("signed", [True, False])
@pytest.mark.parametrize("uncertainty", [None, "bootstrap"])
@pytest.mark.parametrize(
    "names", [("nll",), ("crps", "nll", "mean", "cde_loss")]
)
def test_plot_draws_a_panel_a_metric_in_one_order(names, signed, uncertainty):
    explanation = _explanation(names)
    drawn = explanation.plot(signed=signed, uncertainty=uncertainty)
    plt.close(drawn.figure)
    importance = explanation.importance(signed=signed, uncertainty=uncertainty)
    assert len(drawn.axes) == len(names) == len(drawn.figure.axes)
    assert list(drawn.importance.index) == ["c", "b", "a"]
    pd.testing.assert_frame_equal(
        drawn.importance, importance.loc[["c", "b", "a"]]
    )
    for ax, metric in zip(drawn.axes, explanation.metrics, strict=True):
        np.testing.assert_allclose(_widths(ax), drawn.importance[metric.name])
        assert ax.get_title(loc="left") == metric.label
        assert metric.units in ax.get_xlabel()
        error_bars = [
            one
            for one in ax.containers
            if isinstance(one, container.ErrorbarContainer)
        ]
        assert len(error_bars) == bool(uncertainty)
    assert _labels(drawn.axes[0]) == ["c", "b", "a"]
    kind = "attribution" if signed else "absolute attribution"
    assert drawn.figure.get_suptitle() == (
        f"Shapley values at the input: mean {kind}"
    )
    assert ("bootstrap interval" in drawn.caption) is bool(uncertainty)


@pytest.mark.parametrize("crops", [{"img": ((1, 3), (0, 2))}, None])
def test_the_plot_names_an_ensemble_and_the_pixels_its_encoder_crops(crops):
    values = np.random.default_rng(0).normal(size=(1, 5, 9))
    metrics = interp._check_metric("crps")
    columns = interp.Explanation(
        "gradient",
        metrics,
        ("img",),
        values.sum(axis=-1, keepdims=True),
        np.zeros((1, 5)),
        None,
        levels=("column",),
        sources=("img",),
    )
    explanation = dataclasses.replace(
        columns,
        feature_names=tuple(f"img[{i}, {j}]" for i, j in np.ndindex(3, 3)),
        values=values,
        levels=("element",) * 9,
        sources=("img",) * 9,
        columns=columns,
        n_members=2,
        element_grids={"img": ((3, 3), None)},
        crops=crops,
    )
    with pytest.raises(ValueError, match="element_grids must give"):
        dataclasses.replace(explanation, element_grids=None).plot()
    drawn = explanation.plot()
    plt.close(drawn.figure)
    assert drawn.figure.get_suptitle().endswith(
        "at the input, by column and element (ensemble of 2): mean attribution"
    )
    sentence = (
        "The encoder of img reads its rows 1 to 2 and columns 0 to 1,"
        " counted from 0: the pixels outside get no attribution."
    )
    assert (sentence in drawn.caption) is (crops is not None)


def test_plot_takes_the_order_and_the_most_features_to_draw():
    drawn = _explanation().plot(order=["a", "c", "b"], max_features=2)
    plt.close(drawn.figure)
    assert _labels(drawn.axes[0]) == ["a", "c"]
    expected = drawn.importance.loc[["a", "c"], "mean"]
    np.testing.assert_allclose(_widths(drawn.axes[1]), expected)


def test_plot_takes_the_order_as_an_index():
    explanation = _explanation()
    order = explanation.importance().sort_values("mean").index
    drawn = explanation.plot(order=order)
    plt.close(drawn.figure)
    assert _labels(drawn.axes[0]) == list(order)


@pytest.mark.parametrize("metric", [None, 3])
def test_a_metric_that_is_not_names_is_refused(metric):
    with pytest.raises(ValueError, match="metric must"):
        interp._check_metric(metric)


def test_a_plot_of_zeros_draws_empty_panels():
    explanation = _explanation()
    zeros = dataclasses.replace(
        explanation, values=np.zeros_like(explanation.values)
    )
    drawn = zeros.plot()
    plt.close(drawn.figure)
    assert _labels(drawn.axes[0]) == []


def test_a_plot_fits_a_subfigure_and_keeps_given_axes_labelled():
    figure = plt.figure()
    drawn = _explanation().plot(fig=figure.subfigures(1, 2)[0])
    assert len(drawn.axes) == 2
    _, stacked = plt.subplots(2, 1)
    given = _explanation().plot(ax=list(stacked))
    plt.close("all")
    assert _labels(given.axes[1]) == ["c", "b", "a"]
    assert all(label.get_visible() for label in given.axes[1].get_yticklabels())


def test_a_hand_made_explanation_without_sources_opens_no_row():
    top = _explanation()
    finer = dataclasses.replace(
        top,
        feature_names=("a[0]", "a[1]", "c"),
        levels=("element", "element", "column"),
        columns=top,
    )
    drawn = finer.plot()
    plt.close(drawn.figure)
    assert drawn.rows == {}


def test_each_metric_keeps_one_colour_whatever_else_is_drawn():
    colours = _interp_style.METRIC_COLORS
    assert set(colours) == set(interp.METRICS)
    assert len(set(colours.values())) == len(colours)
    for names in [("nll",), ("crps", "nll", "mean", "cde_loss")]:
        drawn = _explanation(names).plot()
        plt.close(drawn.figure)
        for ax, name in zip(drawn.axes, names, strict=True):
            for bar in ax.patches:
                assert bar.get_facecolor() == colors.to_rgba(colours[name])


def test_plot_draws_into_given_axes():
    figure, axes = plt.subplots(1, 2)
    plt.close(figure)
    drawn = _explanation().plot(ax=axes)
    assert drawn.axes == tuple(axes)
    assert drawn.figure is figure
    figure = plt.figure()
    plt.close(figure)
    assert _explanation().plot("crps", fig=figure).figure is figure


def test_plot_sums_a_gradients_pixels_into_the_patches_asked_for():
    pixels = np.random.default_rng(0).normal(size=(1, 3, 4, 6, 2))
    explanation = interp.Explanation(
        "gradient",
        interp._check_metric("crps"),
        ("poster",),
        pixels.sum(axis=(2, 3, 4))[..., None],
        np.zeros((1, 3)),
        None,
        item_values={"poster": pixels},
    )
    drawn = explanation.plot(patch=(2, 3))
    plt.close(drawn.figure)
    shown = drawn.rows["poster"][0].images[0].get_array()
    # Each row's sum over a patch's pixels and channels, then their mean.
    expected = pixels[0].reshape(3, 2, 2, 2, 3, 2).sum(axis=(2, 4, 5))
    np.testing.assert_allclose(shown, expected.mean(axis=0))
    with pytest.raises(ValueError, match="explain.expand="):
        dataclasses.replace(explanation, method="permutation").plot(patch=2)
    with pytest.raises(ValueError, match="item_values hold none"):
        dataclasses.replace(explanation, item_values=None).plot(patch=2)


def test_patches_replace_an_images_column_and_sum_to_it():
    pixels = np.random.default_rng(0).normal(size=(1, 3, 4, 6, 2))
    values = np.concatenate(
        [np.ones((1, 3, 1)), pixels.sum(axis=(2, 3, 4))[..., None]], axis=-1
    )
    explanation = interp.Explanation(
        "gradient",
        interp._check_metric("crps"),
        ("year", "poster"),
        values,
        values.sum(axis=-1),
        np.zeros((1, 3)),
        item_values={"poster": pixels},
    )
    patched = explanation.patches((2, 3))
    assert patched.feature_names == (
        "year",
        "poster[0:2, 0:3]",
        "poster[0:2, 3:6]",
        "poster[2:4, 0:3]",
        "poster[2:4, 3:6]",
    )
    assert patched.levels == ("column",) + ("patch",) * 4
    assert patched.element_grids == {"poster": ((4, 6, 2), (2, 3))}
    assert patched.columns is explanation
    np.testing.assert_allclose(patched.sum_error, 0.0, atol=1e-12)
    one = patched.row(1)
    np.testing.assert_array_equal(one.values, patched.values[:, 1:2])
    np.testing.assert_array_equal(one.columns.values, values[:, 1:2])
    np.testing.assert_array_equal(one.item_values["poster"], pixels[:, 1:2])
    with pytest.raises(ValueError, match="row must be a row of the 3"):
        patched.row(3)


def test_plot_draws_its_own_fonts_whatever_the_style():
    names = []
    for styled in (False, True):
        with plt.rc_context():
            if styled:
                plotting.use_style()
            drawn = _explanation().plot()
        # Drawn later, under another style, as a saved figure would be.
        with plt.rc_context({"font.sans-serif": ["DejaVu Serif"]}):
            drawn.figure.canvas.draw()
        plt.close(drawn.figure)
        texts = [
            drawn.figure._suptitle,
            *drawn.axes[0].get_yticklabels(),
            *drawn.axes[0].get_xticklabels(),
        ]
        names.append({text.get_fontname() for text in texts})
    # One named font in both, the first of the figures' own list that is
    # installed, whatever the machine has.
    assert names[0] == names[1]
    assert len(names[0]) == 1
    assert names[0] <= set(_interp_style.RC_PARAMS["font.family"])


@pytest.mark.parametrize(
    "options",
    [
        {"kind": "pie"},
        {"order": ["a", "z"]},
        {"order": "abc"},
        {"order": ["a", "a"]},
        {"max_features": 0},
        {"ax": "single"},
        {"ax": "single", "fig": "new"},
    ],
)
def test_plot_refuses_bad_arguments(options):
    figure, ax = plt.subplots()
    plt.close(figure)
    if options.get("ax") == "single":
        options["ax"] = ax
    if options.get("fig") == "new":
        options["fig"] = figure
    with pytest.raises(ValueError, match="must|not both"):
        _explanation().plot(**options)


def test_unnamed_rows_reach_a_model_fitted_on_unnamed_rows(data, model):
    X_context, y_context, X, y = data
    named = interp.explain(model, X, y, X_context, y_context, method="loco")
    arrays = interp.explain(
        model,
        X.to_numpy(),
        y,
        X_context.to_numpy(),
        y_context,
        method="loco",
    )
    assert arrays.feature_names == ("x0", "x1", "x2")
    assert arrays.index is None
    np.testing.assert_array_equal(arrays.values, named.values)
    model.fit(X_context.to_numpy(), y_context)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        interp.explain(model, X.to_numpy(), y, n_repeats=1)


def test_permutation_scores_a_row_the_same_whatever_rows_come_with_it(
    data, model
):
    X_context, y_context, X, y = data
    model.fit(X_context, y_context)
    few = interp.explain(model, X[:3], y[:3])
    many = interp.explain(model, X, y)
    np.testing.assert_allclose(
        few.full_values, many.full_values[:, :3], atol=1e-12
    )


def test_half_a_context_and_no_rows_are_refused(data, model):
    X_context, y_context, X, y = data
    with pytest.raises(ValueError, match="given together"):
        interp.explain(model, X, y, y_context=y_context)
    with pytest.raises(ValueError, match="X has no rows"):
        interp.explain(model, X[:0], y[:0], X_context, y_context)
    with pytest.raises(ValueError, match="X_context has 200 rows but y_con"):
        interp.explain(model, X, y, X_context, y_context[:-1])


# -- the gradient methods ----------------------------------------------------


def _fitted_fake(monkeypatch, version):
    """TabPFN's fake of ``version``, fitted with a differentiable pass.

    A batch holds 7 query points, so that "gradient" spans three batches.
    Returns the model, the context's 40 rows of features and targets, then
    those of the 20 rows to explain.
    """
    pytest.importorskip("torch")
    monkeypatch.setattr(interp, "_QUERY_BUDGET", 7)
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    y = X["a"].to_numpy() + 0.1 * rng.normal(size=60)
    model = fakes.install("tabpfn", monkeypatch)(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
        version=version,
    ).fit(X[:40], y[:40])
    return model, X[:40], y[:40], X[40:], y[40:]


@pytest.fixture(name="differentiable")
def _differentiable(monkeypatch):
    """A fake whose network does not rank the cells: TabPFN v3."""
    return _fitted_fake(monkeypatch, "v3")


@pytest.fixture(name="ranking")
def _ranking(monkeypatch):
    """A fake whose network ranks each cell in the context: TabPFN v3.5."""
    return _fitted_fake(monkeypatch, "v3.5")


def test_integrated_gradients_sum_to_what_the_features_add(
    differentiable, monkeypatch
):
    model, X_context, y_context, X, y = differentiable
    # A batch of 24 rows at 32 steps, and of 3 rows at 256, the last of 2: a
    # batch's points mixed up between its rows would break the sum.
    monkeypatch.setattr(interp, "_QUERY_BUDGET", 768)
    errors = []
    for n_steps in (32, 256):
        explanation = interp.explain(
            model,
            X,
            y,
            X_context,
            y_context,
            method="integrated_gradients",
            n_steps=n_steps,
        )
        gap = explanation.full_values - explanation.base_values
        errors.append(np.abs(explanation.values.sum(axis=-1) - gap).max())
    # A right Riemann sum's error falls as 1 / n_steps: by 8 here, while
    # the fake's float32 logits add about 1e-6.
    assert errors[1] < errors[0] / 4
    assert errors[1] < 0.02 * np.abs(gap).max()


def test_a_missing_value_gets_zero_and_the_rest_sum_to_the_gain(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(interp, "_QUERY_BUDGET", 768)
    rng = np.random.default_rng(12)
    X = pd.DataFrame(
        fakes.with_gaps(rng, rng.normal(size=(60, 3))), columns=["a", "b", "c"]
    )
    y = np.nan_to_num(X["a"].to_numpy()) + 0.1 * rng.normal(size=60)
    model = fakes.install("tabpfn", monkeypatch)(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
        version="v3",
    ).fit(X[:40], y[:40])
    missing = X[40:].isna().to_numpy()
    for method, options in (
        ("gradient", {}),
        ("integrated_gradients", {"n_steps": 256}),
    ):
        explanation = interp.explain(
            model, X[40:], y[40:], X[:40], y[:40], method=method, **options
        )
        assert np.isfinite(explanation.values).all()
        assert missing.any() and (explanation.values[:, missing] == 0).all()
        assert np.abs(explanation.values[:, ~missing]).sum() > 0
    gap = explanation.full_values - explanation.base_values
    error = np.abs(explanation.values.sum(axis=-1) - gap).max()
    assert error < 0.02 * np.abs(gap).max()
    context = interp.explain_context(
        model, X[40:], y[40:], X[:40], y[:40], metric=interp.METRICS
    )
    assert np.isfinite(context.values).all()


def test_two_columns_of_one_name_add_up_in_their_feature(monkeypatch):
    pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    data = rng.normal(size=(30, 3))
    y = data[:, 0] + data[:, 2]
    make = fakes.install("tabpfn", monkeypatch)
    explained = []
    for columns in (["a", "b", "c"], ["a", "b", "b"]):
        X = pd.DataFrame(data, columns=columns)
        model = make(
            n_estimators=2,
            device="cpu",
            progress=False,
            transforms=("none",),
            outlier_threshold=None,
            version="v3",
        ).fit(X[:20], y[:20])
        explained.append(
            interp.explain(
                model, X[20:], y[20:], X[:20], y[:20], method="gradient"
            )
        )
    apart, together = explained
    assert together.feature_names == ("a", "b")
    np.testing.assert_allclose(
        together.values[..., 1],
        apart.values[..., 1] + apart.values[..., 2],
        rtol=1e-10,
    )


def test_integrated_gradients_of_ranks_sum_to_the_smoothed_gain(
    ranking, monkeypatch
):
    model, X_context, y_context, X, y = ranking
    monkeypatch.setattr(interp, "_QUERY_BUDGET", 768)
    errors = []
    for n_steps in (32, 256):
        explanation = interp.explain(
            model,
            X,
            y,
            X_context,
            y_context,
            method="integrated_gradients",
            n_steps=n_steps,
        )
        gain = explanation.full_values - explanation.base_values
        errors.append(np.abs(explanation.sum_error).max())
    assert errors[1] < errors[0] / 4
    assert errors[1] < 0.02 * np.abs(gain).max()


def test_integrated_gradients_of_ranks_converge_behind_a_nonlinear_step(
    monkeypatch,
):
    pytest.importorskip("torch")
    monkeypatch.setattr(interp, "_QUERY_BUDGET", 768)
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
    y = X["a"].to_numpy() + 0.1 * rng.normal(size=60)
    # exp moves the model's input unevenly along the straight path in X:
    # the last steps cross the context's sparse upper tail in few, long
    # strides, which the bandwidth must span.
    model = lazy.make_pipeline(
        preprocessing.FunctionTransformer(np.exp),
        fakes.install("tabpfn", monkeypatch)(
            n_estimators=1,
            device="cpu",
            progress=False,
            transforms=("none",),
            outlier_threshold=None,
            version="v3.5",
        ),
    ).fit(X[:40], y[:40])
    errors = []
    for n_steps in (32, 256):
        explanation = interp.explain(
            model,
            X[40:],
            y[40:],
            X[:40],
            y[:40],
            method="integrated_gradients",
            n_steps=n_steps,
        )
        gain = explanation.full_values - explanation.base_values
        errors.append(np.abs(explanation.sum_error).max())
    assert errors[1] < errors[0] / 4
    assert errors[1] < 0.02 * np.abs(gain).max()


def test_the_smoothing_gap_is_how_far_the_smoothed_statistics_are_from_predicts(
    ranking, differentiable
):
    grid = lazy.Grid.linear(-4.0, 4.0, 200, normalization="trapezoid")
    for fitted, smoothed in ((ranking, True), (differentiable, False)):
        model, X_context, y_context, X, y = fitted
        explanation = interp.explain(
            model, X, y, X_context, y_context, method="gradient", y_grid=grid
        )
        if not smoothed:
            assert explanation.smoothing_gap is None
            continue
        predicted = interp._metric_values(
            model, X, y, True, grid, explanation.metrics, None
        )
        np.testing.assert_allclose(
            explanation.full_values - explanation.smoothing_gap,
            predicted,
            rtol=1e-5,
            atol=1e-6,
        )
        assert np.abs(explanation.smoothing_gap).max() > 1e-4


def test_ties_in_the_context_warn_that_smoothed_ranks_depart_most(ranking):
    model, X_context, y_context, X, y = ranking
    options = {"method": "gradient"}
    with warnings.catch_warnings():
        warnings.simplefilter("error", lazy.LazyWarning)
        interp.explain(model, X, y, X_context, y_context, **options)
    tied = X_context.assign(b=X_context["b"].round())
    model = sklearn_base.clone(model).fit(tied, y_context)
    with pytest.warns(lazy.LazyWarning, match="smoothing_gap"):
        interp.explain(model, X, y, tied, y_context, **options)


def test_only_a_ranking_members_table_counts_its_ties_once(ranking):
    torch = pytest.importorskip("torch")
    model, X_context, y_context, X, y = ranking
    tied = X_context.assign(b=X_context["b"].round())
    members = [
        sklearn_base.clone(model).set_params(version=version)
        for version in ("v3", "v3.5", "v3.5")
    ]
    ensemble = lazy.LazyEnsembleModel(members, pooling="linear")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.EnsembleSizeWarning)
        ensemble.fit(tied, y_context)
    path = _paths.build(ensemble, X, tied, y_context, label="test")
    tables = path.table([torch.tensor(leaf.context) for leaf in path.leaves])
    assert [id(t) for t in path.ranked(tables)] == [id(t) for t in tables[1:]]
    # The two v3.5 members share the tied column: it counts once.
    with pytest.warns(lazy.LazyWarning, match=r"in 1 column\(s\)"):
        interp.explain(ensemble, X, y, tied, y_context, method="gradient")


def test_context_gradients_warn_that_they_miss_the_ranks(ranking):
    model, X_context, y_context, X, y = ranking
    with pytest.warns(lazy.LazyWarning, match="exact ranks"):
        interp.explain_context(model, X[:2], y[:2], X_context, y_context)


def test_gradient_times_input_is_the_derivative_times_the_offset(
    differentiable,
):
    model, X_context, y_context, X, y = differentiable
    grid = lazy.Grid.linear(-4.0, 4.0, 200, normalization="trapezoid")
    baseline = np.array([0.5, -1.0, 2.0])
    explanation = interp.explain(
        model,
        X,
        y,
        X_context,
        y_context,
        metric=interp.METRICS,
        method="gradient",
        baseline=baseline,
        y_grid=grid,
    )
    # Central differences of the metrics as predict gives them.
    step = 1e-3
    expected = np.empty_like(explanation.values)
    for j, column in enumerate(X.columns):
        moved = [
            X.assign(**{column: X[column] + sign * step}) for sign in (1, -1)
        ]
        up, down = (
            interp._metric_values(
                model, m, y, True, grid, explanation.metrics, None
            )
            for m in moved
        )
        expected[..., j] = (
            (up - down) / (2 * step) * (X[column] - baseline[j]).to_numpy()
        )
    # The fake's float32 logits make the differences good to 1e-3.
    np.testing.assert_allclose(explanation.values, expected, atol=2e-3)
    np.testing.assert_allclose(
        explanation.full_values,
        interp._metric_values(
            model, X, y, True, grid, explanation.metrics, None
        ),
        rtol=1e-5,
        atol=1e-6,
    )
    assert explanation.base_values is None


def test_a_context_other_than_the_fits_is_refused(differentiable):
    model, X_context, y_context, X, y = differentiable
    with pytest.raises(ValueError, match="the context the model was fitted"):
        interp.explain(
            model, X, y, X_context, y_context + 1.0, method="gradient"
        )


@pytest.mark.parametrize(
    "options",
    [{"method": "gradient"}, {"method": "integrated_gradients", "n_steps": 2}],
)
def test_a_refused_context_suggests_float32_for_a_mixed_precision_model(
    differentiable, options
):
    model, X_context, y_context, X, y = differentiable
    # As if fitted on a GPU, where predict rounds in float16.
    model.mixed_precision_ = True
    with pytest.raises(ValueError, match="fit it with mixed_precision=False"):
        interp.explain(model, X, y, X_context, y_context + 1.0, **options)


@pytest.mark.parametrize(
    ("mixed", "dtype", "rounding"),
    [
        (False, "bfloat16", 1e-3),
        (True, "float16", 2.0**-8),
        (True, "bfloat16", 2.0**-5),
    ],
)
def test_a_model_in_mixed_precision_is_allowed_8_of_its_roundoffs(
    differentiable, monkeypatch, mixed, dtype, rounding
):
    model = differentiable[0]
    model.mixed_precision_ = mixed
    monkeypatch.setattr(type(model), "mixed_precision_dtype", dtype)
    assert interp._rounding(model) == rounding


def test_the_context_check_refuses_a_mean_beyond_its_rounding():
    # Targets of scale 1 (standard deviation 1, mean 0): a mean off by
    # 2e-3 passes under float16's 2**-8 and is refused under 1e-3.
    y_context = np.array([-1.0, 1.0])
    means = np.zeros(3)
    check = functools.partial(
        interp._check_context, "test", y_context, means, means + 2e-3
    )
    check(rounding=2.0**-8)
    with pytest.raises(ValueError, match="differ from predict's by up to"):
        check(rounding=1e-3)


def test_an_ensemble_or_a_pipeline_takes_its_coarsest_members_rounding(
    differentiable, monkeypatch
):
    model, X_context, y_context, *_ = differentiable
    pair = lazy.LazyEnsembleModel([sklearn_base.clone(model)] * 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.EnsembleSizeWarning)
        pair.fit(X_context, y_context)
    piped = _scaled(pair).fit(X_context, y_context)
    for whole in (pair, piped):
        members = interp._backends(whole)
        # The members that fit trained, which set mixed_precision_.
        fitted = _paths._flattened(piped)[1] if whole is piped else pair
        assert [id(b) for b in members] == [id(b) for b in fitted.estimators_]
        assert all(hasattr(b, "mixed_precision_") for b in members)
        assert interp._rounding(whole) == 1e-3
        assert interp._precision_remedy(whole) == ""
        monkeypatch.setattr(
            type(members[0]), "mixed_precision_dtype", "bfloat16"
        )
        members[0].mixed_precision_ = True
        assert interp._rounding(whole) == 2.0**-5
        assert "mixed_precision=False" in interp._precision_remedy(whole)
        members[0].mixed_precision_ = False


def test_gradients_are_taken_inside_no_grad(differentiable):
    torch = pytest.importorskip("torch")
    model, X_context, y_context, X, y = differentiable
    options = {
        "method": "gradient",
        "y_grid": lazy.Grid.linear(-4, 4, 50, normalization="trapezoid"),
    }
    plain = interp.explain(model, X, y, X_context, y_context, **options)
    with torch.no_grad():
        inside = interp.explain(model, X, y, X_context, y_context, **options)
    np.testing.assert_array_equal(plain.values, inside.values)


def test_a_lazy_model_explains_as_its_backend_does(differentiable):
    model, X_context, y_context, X, y = differentiable
    wrapped = lazy.LazyModel("tabpfn", **model.get_params())
    wrapped.fit(X_context, y_context)
    first, second = (
        interp.explain(m, X, y, X_context, y_context, method="gradient")
        for m in (model, wrapped)
    )
    np.testing.assert_array_equal(first.values, second.values)


def test_reordered_columns_keep_their_gradients(differentiable):
    model, X_context, y_context, X, y = differentiable
    order = ["c", "a", "b"]
    options = {"method": "integrated_gradients", "n_steps": 4}
    plain = interp.explain(model, X, y, X_context, y_context, **options)
    moved = interp.explain(
        model, X[order], y, X_context[order], y_context, **options
    )
    assert moved.feature_names == tuple(order)
    np.testing.assert_allclose(moved.values, plain.values[..., [2, 0, 1]])
    np.testing.assert_allclose(moved.base_values, plain.base_values)


def test_a_group_takes_the_sum_of_its_columns_gradients(differentiable):
    model, X_context, y_context, X, y = differentiable
    options = {
        "method": "gradient",
        "y_grid": lazy.Grid.linear(-4, 4, 50, normalization="trapezoid"),
    }
    plain = interp.explain(model, X, y, X_context, y_context, **options)
    grouped = interp.explain(
        model, X, y, X_context, y_context, groups={"ac": ["a", "c"]}, **options
    )
    assert grouped.feature_names == ("ac", "b")
    np.testing.assert_allclose(
        grouped.values,
        np.stack([plain.values[..., [0, 2]].sum(-1), plain.values[..., 1]], -1),
    )


@pytest.mark.parametrize(
    ("model", "message", "needs_torch"),
    [
        (dummy.DummyRegressor(), "needs a lazy backend", False),
        (
            standins.HistogramStandIn(n_estimators=2, progress=False),
            r"'gradient': .*fit with transforms=\('none',\)",
            True,
        ),
        (
            standins.HistogramStandIn(
                n_estimators=2, progress=False, transforms=("none",)
            ),
            "'gradient': .*no differentiable forward pass",
            True,
        ),
    ],
    ids=["no-pass", "transformed", "no-forward"],
)
def test_a_model_without_a_differentiable_pass_is_refused(
    data, model, message, needs_torch
):
    X_context, y_context, X, y = data
    if needs_torch:  # The pass itself refuses.
        pytest.importorskip("torch")
    model.fit(X_context, y_context)
    with pytest.raises(ValueError, match=message):
        interp.explain(model, X, y, X_context, y_context, method="gradient")


@pytest.mark.checkpoint
def test_integrated_gradients_find_tabpfns_signal():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = 2.0 * X[:, 0] + 0.1 * rng.normal(size=120)
    model = lazy.TabPFNBarDistribution(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:100], y[:100])
    explanation = interp.explain(
        model,
        X[100:],
        y[100:],
        X[:100],
        y[:100],
        metric="mean",
        method="integrated_gradients",
        n_steps=8,
    )
    importance = explanation.importance(signed=False)
    assert np.isfinite(explanation.values).all()
    assert importance["mean"].idxmax() == "x0"
    # y = 2 x0 + noise of 0.1, so the mean moves with x0 alone: x0's
    # importance is near 2 and the others' near 0 (measured: 1.92 against
    # below 0.002), and a factor of 5 leaves room for a different seed.
    assert importance.loc["x0", "mean"] > 5 * importance["mean"][1:].max()


@pytest.mark.checkpoint
def test_explain_on_a_cached_context_gives_a_whole_passs_attributions(
    monkeypatch,
):
    pytest.importorskip("torch")
    from lazy.models import _differentiable  # noqa: PLC0415 - one test.

    X, y = _lognormal_problem()
    model = lazy.TabPFNBarDistribution(
        n_estimators=1,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
        version="v3.5-fast",
    ).fit(X[:200], y[:200])

    def explained():
        return interp.explain(
            model,
            X[200:],
            y[200:],
            X[:200],
            y[:200],
            metric=("crps", "mean"),
            method="integrated_gradients",
            n_steps=8,
        )

    cached = explained()
    monkeypatch.setattr(
        _differentiable, "constant_context", contextlib.nullcontext
    )
    whole = explained()
    # Float32 attention in another order, as the cache's own tests allow.
    np.testing.assert_allclose(
        cached.values, whole.values, rtol=1e-3, atol=1e-4
    )
    np.testing.assert_allclose(
        cached.full_values, whole.full_values, rtol=1e-4, atol=1e-5
    )


def _lognormal_problem():
    """206 rows of 4 lognormal columns and a linear target, seeded.

    The first 200 are the context and the last 6 the rows to explain.
    """
    rng = np.random.default_rng(0)
    X = rng.lognormal(size=(206, 4))
    return X, X @ np.array([1.0, 0.5, -0.3, 0.0]) + 0.1 * rng.normal(size=206)


@pytest.mark.checkpoint
def test_integrated_gradients_sum_to_the_gain_through_tabpfns_ranks():
    pytest.importorskip("torch")
    # TabPFN v3.5 ranks each cell among the context's values, a step whose
    # gradient is zero, which explain smooths.
    X, y = _lognormal_problem()
    model = lazy.TabPFNBarDistribution(
        n_estimators=1,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
        version="v3.5-fast",
    ).fit(X[:200], y[:200])
    explanation = interp.explain(
        model,
        X[200:],
        y[200:],
        X[:200],
        y[:200],
        metric=("crps", "nll", "mean"),
        method="integrated_gradients",
        n_steps=128,
    )
    gain = np.abs(explanation.full_values - explanation.base_values).sum(1)
    error = np.abs(explanation.sum_error).sum(1)
    gap = np.abs(explanation.smoothing_gap).sum(1)
    # Measured on a CPU, per statistic: errors of 0.2% to 1.2% of the gain,
    # against 2.9% to 4.4% unsmoothed, and gaps below 0.05%.
    assert (error < 0.02 * gain).all()
    assert (gap < 0.005 * gain).all()


@pytest.mark.checkpoint
def test_integrated_gradients_of_a_quantile_model_sum_to_the_gain():
    pytest.importorskip("torch")
    pytest.importorskip("tabicl")
    X, y = _lognormal_problem()
    model = lazy.TabICLQuantile(
        n_estimators=1,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:200], y[:200])
    # Not the NLL: from the context mean, the truth lies outside TabICL's
    # support, so the NLL is clipped at its floor, which has no gradient.
    explanation = interp.explain(
        model,
        X[200:],
        y[200:],
        X[:200],
        y[:200],
        metric=("crps", "mean"),
        method="integrated_gradients",
        n_steps=128,
    )
    gain = np.abs(explanation.full_values - explanation.base_values).sum(1)
    error = np.abs(explanation.sum_error).sum(1)
    # Measured on a CPU: 0.8% of the gain for the CRPS, 0.04% for the mean.
    assert (error < 0.02 * gain).all()


# -- the context rows ---------------------------------------------------------


def test_leaving_a_context_row_out_is_what_a_refit_without_it_loses(
    data, model
):
    X_context, y_context, X, y = data
    X_context, y_context = X_context[:30], y_context[:30]
    grid = lazy.Grid.linear(-12.0, 12.0, 300, normalization="trapezoid")
    explanation = interp.explain_context(
        model,
        X,
        y,
        X_context,
        y_context,
        metric=("crps", "mean"),
        method="loo",
        rows=[17, 4],
        y_grid=grid,
    )
    np.testing.assert_array_equal(explanation.context_rows, [17, 4])

    def crps_and_mean(keep):
        fitted = model.fit(X_context[keep], y_context[keep])
        pdfs = fitted.predict_proba(X, grid)
        crps = -lazy.metrics.per_object_crps(y, grid, pdfs)
        return np.stack([crps, fitted.predict_distribution(X).mean()])

    full = crps_and_mean(np.ones(30, dtype=bool))
    np.testing.assert_allclose(explanation.full_values, full, atol=1e-12)
    for k, row in enumerate([17, 4]):
        expected = full - crps_and_mean(np.arange(30) != row)
        assert np.abs(expected).max() > 0  # The stand-in's neighbours move.
        np.testing.assert_allclose(
            explanation.values[..., k], expected, atol=1e-12
        )


def test_a_number_of_rows_draws_the_same_rows_for_the_same_seed(data, model):
    X_context, y_context, X, y = data
    X_context, y_context = X_context[:30], y_context[:30]
    first, second, other = (
        interp.explain_context(
            model,
            X[:5],
            y[:5],
            X_context,
            y_context,
            method="loo",
            rows=4,
            random_state=seed,
        )
        for seed in (3, 3, 4)
    )
    assert len(np.unique(first.context_rows)) == 4
    np.testing.assert_array_equal(first.context_rows, second.context_rows)
    assert not np.array_equal(first.context_rows, other.context_rows)
    given = interp.explain_context(
        model,
        X[:5],
        y[:5],
        X_context,
        y_context,
        method="loo",
        rows=first.context_rows,
    )
    np.testing.assert_array_equal(given.values, first.values)


def test_context_gradients_are_the_derivative_along_the_rows_offset(
    differentiable,
):
    model, X_context, y_context, X, y = differentiable
    grid = lazy.Grid.linear(-4.0, 4.0, 200, normalization="trapezoid")
    baseline = np.array([0.5, -1.0, 2.0])
    explanation = interp.explain_context(
        model,
        X,
        y,
        X_context,
        y_context,
        metric=interp.METRICS,
        baseline=baseline,
        y_grid=grid,
    )
    assert explanation.values.shape == (4, 20, 40)
    np.testing.assert_array_equal(explanation.context_rows, np.arange(40))
    np.testing.assert_allclose(
        explanation.full_values,
        interp._metric_values(
            model, X, y, True, grid, explanation.metrics, None
        ),
        rtol=1e-5,
        atol=1e-6,
    )
    # The sum over a row's features of the derivative times the offset is
    # the derivative along the offset: central differences of predict's
    # metrics, refitting with the row moved along it. The fake's float32
    # logits err by about 1e-7 / step (measured: 1e-5 at this step, values
    # up to 0.8); a smaller step only raises that.
    step = 1e-2
    for row in (0, 13, 39):
        offset = X_context.iloc[row].to_numpy() - baseline
        moved = []
        for sign in (1, -1):
            context = X_context.copy()
            context.iloc[row] += sign * step * offset
            refit = sklearn_base.clone(model).fit(context, y_context)
            moved.append(
                interp._metric_values(
                    refit, X, y, True, grid, explanation.metrics, None
                )
            )
        expected = (moved[0] - moved[1]) / (2 * step)
        np.testing.assert_allclose(
            explanation.values[..., row], expected, atol=1e-4
        )


def test_top_ranks_context_rows_by_absolute_value():
    values = np.array([[[0.1, -0.5, 0.3], [0.0, 0.2, -0.1]]])
    explanation = interp.ContextExplanation(
        "loo",
        interp._check_metric("nll"),
        values,
        np.array([10, 20, 30]),
        np.zeros((1, 2)),
    )
    top = explanation.top(2, "nll")
    assert list(top.columns) == ["row", "rank", "context_row", "value"]
    assert top["row"].tolist() == [0, 0, 1, 1]
    assert top["rank"].tolist() == [1, 2, 1, 2]
    assert top["context_row"].tolist() == [20, 30, 20, 30]
    assert top["value"].tolist() == [-0.5, 0.3, 0.2, -0.1]
    assert len(explanation.top(5, "nll")) == 6
    with pytest.raises(ValueError, match="metric must be one of"):
        explanation.top(1, "crps")


@pytest.mark.parametrize(
    ("sign", "context_rows"),
    [
        ("absolute", [20, 30, 40, 0, 10]),
        ("positive", [30, 0]),
        ("negative", [20, 40]),
    ],
)
def test_top_ranks_an_infinite_value_first_and_nan_last(sign, context_rows):
    values = np.array([[[0.1, np.nan, -np.inf, np.inf, -0.5]]])
    explanation = interp.ContextExplanation(
        "loo",
        interp._check_metric("nll"),
        values,
        np.array([0, 10, 20, 30, 40]),
        np.zeros((1, 1)),
    )
    top = explanation.top(5, "nll", sign=sign)
    assert top["context_row"].tolist() == context_rows


@pytest.mark.parametrize(
    ("sign", "rows", "ranks", "context_rows"),
    [
        ("positive", [0, 0, 1], [1, 2, 1], [30, 10, 20]),
        ("negative", [0, 1], [1, 1], [20, 30]),
    ],
)
def test_top_with_a_sign_ranks_only_the_context_rows_of_that_sign(
    sign, rows, ranks, context_rows
):
    values = np.array([[[0.1, -0.5, 0.3], [0.0, 0.2, -0.1]]])
    explanation = interp.ContextExplanation(
        "loo",
        interp._check_metric("nll"),
        values,
        np.array([10, 20, 30]),
        np.zeros((1, 2)),
    )
    top = explanation.top(2, "nll", sign=sign)
    assert top["row"].tolist() == rows
    assert top["rank"].tolist() == ranks
    assert top["context_row"].tolist() == context_rows
    assert np.all(np.sign(top["value"]) == (1 if sign == "positive" else -1))
    with pytest.raises(ValueError, match="sign must be one of"):
        explanation.top(2, "nll", sign="largest")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"method": "shapley"}, "method must be one of"),
        ({"rows": 3}, "rows does not apply"),
        ({"method": "loo", "baseline": np.zeros(3)}, "baseline does not"),
        ({"baseline": np.zeros((2, 2))}, "baseline must be finite"),
        ({"method": "loo", "rows": 0}, "rows == 0, must be >= 1"),
        ({"method": "loo", "rows": [1, 1]}, "rows repeats rows"),
        ({"method": "loo", "rows": [200]}, r"rows must be row positions in"),
        ({"method": "loo", "rows": [0.5]}, "rows must be integer row"),
        ({"method": "loo", "rows": [[1, 2]]}, "a 1-D array of positions"),
        ({"method": "loo", "rows": []}, "a 1-D array of positions"),
        ({"random_state": 5}, "random_state does not apply"),
        ({"metric": "median"}, "metric must be one of"),
    ],
)
def test_a_bad_context_argument_is_refused_by_name(
    data, model, options, message
):
    X_context, y_context, X, y = data
    with pytest.raises(ValueError, match=message):
        interp.explain_context(model, X, y, X_context, y_context, **options)


@pytest.mark.parametrize(
    ("model", "message", "needs_torch"),
    [
        (dummy.DummyRegressor(), "needs a lazy backend", False),
        (
            standins.HistogramStandIn(n_estimators=2, progress=False),
            r"'gradient': .*fit with transforms=\('none',\)",
            True,
        ),
    ],
    ids=["no-pass", "transformed"],
)
def test_context_gradients_refuse_a_model_without_a_differentiable_pass(
    data, model, message, needs_torch
):
    X_context, y_context, X, y = data
    if needs_torch:  # The pass itself refuses.
        pytest.importorskip("torch")
    model.fit(X_context, y_context)
    with pytest.raises(ValueError, match=message):
        interp.explain_context(model, X, y, X_context, y_context)


def test_context_gradients_refuse_a_context_other_than_the_fits(
    differentiable,
):
    model, X_context, y_context, X, y = differentiable
    with pytest.raises(ValueError, match="the context the model was fitted"):
        interp.explain_context(model, X, y, X_context, y_context + 1.0)


@pytest.mark.checkpoint
def test_a_context_outlier_moves_tabpfns_prediction_beside_it_most():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(65, 3))
    X[0] = [1.5, -1.0, 0.5]  # The outlier, off the mean of the context.
    X[60] = X[0] + 0.05  # The explained row beside it.
    y = 2.0 * X[:, 0] + 0.1 * rng.normal(size=65)
    y[0] += 10.0
    model = lazy.TabPFNBarDistribution(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:60], y[:60])
    explanation = interp.explain_context(
        model,
        X[60:],
        y[60:],
        X[:60],
        y[:60],
        metric=("crps", "nll", "mean"),
    )
    assert np.isfinite(explanation.values).all()
    # The outlier pulls the mean of the row beside it most: 20 times more
    # than that of any other explained row here (measured: 3.0 against
    # 0.15). It did so for 18 of 18 data sets measured, by as little as 1.1
    # times. Its rank among that row's context rows by NLL varies more: in
    # the top 5 for 5 of seeds 0 to 9, and as low as 13th.
    outlier = np.abs(explanation.values[2, :, 0])
    assert outlier[0] > 2 * outlier[1:].max()


def test_the_error_of_the_sum_is_zero_for_exact_shapley_values(data, model):
    X_context, y_context, X, y = data
    exact = interp.explain(model, X, y, X_context, y_context, method="shapley")
    assert exact.sum_error.shape == exact.full_values.shape
    np.testing.assert_allclose(exact.sum_error, 0.0, atol=1e-12)
    removed = interp.explain(model, X, y, X_context, y_context, method="loco")
    assert removed.sum_error is None


def test_top_shows_each_context_rows_features_when_given_the_context():
    explanation = interp.ContextExplanation(
        "loo",
        interp._check_metric("crps"),
        np.array([[[0.1, -0.9], [0.5, 0.2]]]),
        np.array([3, 1]),
        np.zeros((1, 2)),
    )
    context = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": list("wxyz")})
    top = explanation.top(1, "crps", context)
    assert top["context_row"].tolist() == [1, 3]
    assert top["a"].tolist() == [1.0, 3.0] and top["b"].tolist() == ["x", "z"]
    unnamed = explanation.top(1, "crps", context[["a"]].to_numpy())
    assert unnamed["x0"].tolist() == [1.0, 3.0]
    with pytest.raises(ValueError, match="context row 3 was explained"):
        explanation.top(1, "crps", context[:3])


# -- the metrics --------------------------------------------------------------

_ALL = ("cde_loss", "crps", "nll", "mean")


def _per_row(model, X, y, grid):
    """Each metric of ``_ALL`` at each row, as lazy.metrics gives it.

    The scores are negated, as explain attributes them.
    """
    pdfs = model.predict_proba(X, grid)
    cde_terms, _, crps, nll = lazy.metrics.per_object_metrics(y, grid, pdfs)
    mean = model.predict_distribution(X).mean()
    return np.stack([-cde_terms, -crps, -nll, mean])


def test_the_cde_loss_is_attributed_by_default(data, model):
    X_context, y_context, X, y = data
    cde_loss = interp.Metric(
        "cde_loss", "minus CDE loss", "inverse target units", directed=True
    )
    explanation = interp.explain(model, X, y, X_context, y_context)
    assert explanation.metrics == (cde_loss,)
    context = interp.explain_context(
        model, X, y, X_context, y_context, method="loo", rows=1
    )
    assert context.metrics == (cde_loss,)
    drawn = explanation.plot()
    plt.close(drawn.figure)
    assert drawn.axes[0].get_title(loc="left") == "minus CDE loss"


@pytest.mark.parametrize("method", ["shapley", "loco", "permutation"])
def test_a_removal_method_attributes_each_metric_as_lazy_metrics_gives_it(
    data, model, method
):
    X_context, y_context, X, y = data
    grid = lazy.Grid.linear(-12.0, 12.0, 300, normalization="trapezoid")
    model.fit(X_context, y_context)
    context = (
        {}
        if method == "permutation"
        else {"X_context": X_context, "y_context": y_context}
    )
    options = {"method": method, "y_grid": grid, **context}
    explanation = interp.explain(model, X, y, metric=_ALL, **options)
    assert tuple(metric.name for metric in explanation.metrics) == _ALL
    np.testing.assert_allclose(
        explanation.full_values, _per_row(model, X, y, grid), atol=1e-12
    )
    # Each metric's values are those it gets alone, in the order asked.
    for index, name in enumerate(_ALL):
        alone = interp.explain(model, X, y, metric=name, **options)
        np.testing.assert_array_equal(
            alone.values[0], explanation.values[index]
        )


@pytest.mark.parametrize("method", ["gradient", "integrated_gradients"])
def test_a_gradient_method_attributes_each_metric_as_lazy_metrics_gives_it(
    differentiable, method
):
    model, X_context, y_context, X, y = differentiable
    grid = lazy.Grid.linear(-4.0, 4.0, 200, normalization="trapezoid")
    options = {"method": method, "y_grid": grid}
    if method == "integrated_gradients":
        options["n_steps"] = 4
    explanation = interp.explain(
        model, X, y, X_context, y_context, metric=_ALL, **options
    )
    # The fake's float32 logits make the pass differ from predict by 1e-6.
    np.testing.assert_allclose(
        explanation.full_values,
        _per_row(model, X, y, grid),
        rtol=1e-5,
        atol=1e-6,
    )
    if method == "integrated_gradients":
        at_baseline = pd.DataFrame(
            np.tile(X_context.mean().to_numpy(), (len(X), 1)), columns=X.columns
        )
        np.testing.assert_allclose(
            explanation.base_values,
            _per_row(model, at_baseline, y, grid),
            rtol=1e-5,
            atol=1e-6,
        )
    for index, name in enumerate(_ALL):
        alone = interp.explain(
            model, X, y, X_context, y_context, metric=name, **options
        )
        np.testing.assert_allclose(alone.values[0], explanation.values[index])


@pytest.mark.parametrize("method", ["gradient", "loo"])
def test_a_context_method_attributes_each_metric_as_lazy_metrics_gives_it(
    differentiable, method
):
    model, X_context, y_context, X, y = differentiable
    grid = lazy.Grid.linear(-4.0, 4.0, 200, normalization="trapezoid")
    options = {"method": method, "y_grid": grid}
    if method == "loo":
        options["rows"] = [3, 11]
    explanation = interp.explain_context(
        model, X, y, X_context, y_context, metric=_ALL, **options
    )
    np.testing.assert_allclose(
        explanation.full_values,
        _per_row(model, X, y, grid),
        rtol=1e-5,
        atol=1e-6,
    )
    for index, name in enumerate(_ALL):
        alone = interp.explain_context(
            model, X, y, X_context, y_context, metric=name, **options
        )
        np.testing.assert_allclose(alone.values[0], explanation.values[index])


def _scaled(model):
    """``model`` behind a scaler, a step that keeps each source column."""
    return lazy.make_pipeline(preprocessing.StandardScaler(), model)


def test_frozen_steps_that_learn_each_column_alone_agree_with_a_refit(
    data, model
):
    # A scaler learns each column from that column alone, so dropping a
    # column after it is refitting it without the column.
    X_context, y_context, X, y = data
    pipe = _scaled(model).fit(X_context, y_context)
    frozen, exact = (
        interp.explain(
            pipe, X, y, X_context, y_context, method="loco", exact=exact
        )
        for exact in (False, True)
    )
    assert (frozen.exact, exact.exact) == (False, True)
    np.testing.assert_array_equal(frozen.values, exact.values)
    np.testing.assert_array_equal(frozen.full_values, exact.full_values)


def test_a_refit_through_a_named_column_selector_names_the_remedy(data, model):
    X_context, y_context, X, y = data
    pipe = lazy.make_pipeline(
        compose.ColumnTransformer(
            [("s", preprocessing.StandardScaler(), ["signal", "noise"])],
            remainder="passthrough",
        ),
        model,
    ).fit(X_context, y_context)
    with pytest.raises(ValueError, match="permutation"):
        interp.explain(
            pipe, X, y, X_context, y_context, method="loco", exact=True
        )
    permuted = interp.explain(
        pipe, X, y, X_context, y_context, method="permutation"
    )
    assert np.isfinite(permuted.values).all()


def test_a_model_without_steps_refits_whole_and_says_so(data, model):
    X_context, y_context, X, y = data
    explanation = interp.explain(model, X, y, X_context, y_context)
    assert explanation.exact is True
    assert interp.explain(model.fit(X_context, y_context), X, y).exact is None


def test_frozen_steps_need_the_context_the_pipeline_was_fitted_on(
    data, model, monkeypatch
):
    X_context, y_context, X, y = data
    # An unfitted pipeline refits whole, as before frozen steps.
    unfitted = interp.explain(
        _scaled(model), X, y, X_context, y_context, method="loco"
    )
    assert unfitted.exact is True
    with pytest.raises(ValueError, match="a pipeline that is not fitted"):
        interp.explain(_scaled(model), X, y, X_context, y_context, exact=False)
    pipe = _scaled(model).fit(X_context, y_context)
    scored = []
    score = interp._distribution_metrics
    monkeypatch.setattr(
        interp,
        "_distribution_metrics",
        lambda *args: scored.append(1) or score(*args),
    )
    with pytest.raises(ValueError, match="the context the model was fitted"):
        interp.explain(pipe, X, y, X_context, y_context + 5.0, method="shapley")
    # The whole coalition is checked first, before any is scored.
    assert not scored


def _with_labels(frame, prefix):
    """``frame`` with the row labels ``<prefix>0``, ``<prefix>1``, ..."""
    return frame.set_axis([f"{prefix}{i}" for i in range(len(frame))])


def _spy_on_index(monkeypatch, owner, name):
    """The row labels of each table that ``owner.name`` gets, in order."""
    seen = []
    method = getattr(owner, name)

    def recorded(self, table, *args, **kwargs):
        seen.append(table.index.tolist())
        return method(self, table, *args, **kwargs)

    monkeypatch.setattr(owner, name, recorded)
    return seen


@pytest.mark.parametrize("method", ["shapley", "loco", "permutation"])
def test_an_explanation_keeps_the_labels_of_the_explained_rows(
    data, model, method
):
    X_context, y_context, X, y = data
    labelled, unlabelled = (
        interp.explain(
            sklearn_base.clone(model).fit(context, y_context),
            rows,
            y,
            context,
            y_context,
            method=method,
        )
        for context, rows in (
            (_with_labels(X_context, "c"), _with_labels(X, "r")),
            (X_context, X),
        )
    )
    np.testing.assert_array_equal(labelled.values, unlabelled.values)
    assert labelled.table().index.tolist() == [f"r{i}" for i in range(len(X))]
    assert labelled.row(3).table().index.tolist() == ["r3"]


@pytest.mark.parametrize("exact", [True, False], ids=["refit", "frozen"])
def test_a_step_gets_each_row_by_its_label_and_a_copy_by_its_rows(
    data, model, monkeypatch, exact
):
    X_context, y_context, X, y = data
    X_context, X = _with_labels(X_context, "c"), _with_labels(X, "r")
    pipe = _scaled(model).fit(X_context, y_context)
    seen = _spy_on_index(monkeypatch, preprocessing.StandardScaler, "transform")
    interp.explain(pipe, X, y, X_context, y_context, method="loco", exact=exact)
    assert X.index.tolist() in seen
    for labels in seen:
        assert set(labels) <= set(X.index) or set(labels) <= set(
            X_context.index
        )


def test_a_model_gets_shuffled_rows_by_the_labels_of_their_rows(
    data, model, monkeypatch
):
    X_context, y_context, X, y = data
    X = _with_labels(X, "r")
    fitted = model.fit(X_context, y_context)
    seen = _spy_on_index(
        monkeypatch, standins.HistogramStandIn, "predict_distribution"
    )
    interp.explain(fitted, X, y, method="permutation", n_repeats=2)
    # The rows as they are, then two shuffles of each of three features.
    assert seen == [X.index.tolist()] * 7


def test_a_gradient_method_predicts_the_rows_by_their_labels(
    differentiable, monkeypatch
):
    model, X_context, y_context, X, y = differentiable
    X = _with_labels(X, "r")
    seen = _spy_on_index(monkeypatch, type(model), "predict_distribution")
    interp.explain(
        model,
        X,
        y,
        X_context,
        y_context,
        method="integrated_gradients",
        n_steps=4,
    )
    assert seen == [X.index.tolist()]


@pytest.mark.parametrize("exact", [True, False], ids=["refit", "frozen"])
def test_context_leave_one_out_gives_every_table_the_callers_labels(
    data, model, monkeypatch, exact
):
    X_context, y_context, X, y = data

    def explained(context, rows):
        """Context leave one out of two rows, on a fresh pipeline."""
        return interp.explain_context(
            _scaled(model).fit(context, y_context),
            rows,
            y,
            context,
            y_context,
            method="loo",
            rows=[0, 3],
            exact=exact,
        )

    unlabelled = explained(X_context, X)
    X_context, X = _with_labels(X_context, "c"), _with_labels(X, "r")
    steps = _spy_on_index(
        monkeypatch, preprocessing.StandardScaler, "transform"
    )
    labelled = explained(X_context, X)
    np.testing.assert_array_equal(labelled.values, unlabelled.values)
    rows, context = X.index.tolist(), X_context.index.tolist()
    assert rows in steps
    assert context in steps
    if exact:
        # A clone fitted without a row gets the others by their labels.
        assert [label for label in context if label != "c3"] in steps


def test_context_gradients_predict_the_rows_by_their_labels(
    differentiable, monkeypatch
):
    model, X_context, y_context, X, y = differentiable
    X = _with_labels(X, "r")
    seen = _spy_on_index(monkeypatch, type(model), "predict_distribution")
    interp.explain_context(model, X, y, _with_labels(X_context, "c"), y_context)
    assert seen == [X.index.tolist()]


def test_exact_false_is_refused_where_only_the_whole_model_refits(data, model):
    X_context, y_context, X, y = data
    pipe = _scaled(model).fit(X_context, y_context)
    arguments = (X, y, X_context, y_context)
    with pytest.raises(ValueError, match="exact=False cannot be given at="):
        interp.explain(
            pipe, *arguments, method="loco", at="standardscaler", exact=False
        )
    staged = interp.explain(
        pipe, *arguments, method="loco", at="standardscaler"
    )
    assert staged.exact is True
    pair = lazy.LazyEnsembleModel([pipe, sklearn_base.clone(model)])
    with pytest.raises(ValueError, match="exact=False cannot be given on an"):
        interp.explain(pair, *arguments, method="loco", exact=False)
    # An ensemble of pipelines at the end of a pipeline refits its steps.
    nested = _scaled(lazy.LazyEnsembleModel([_scaled(model)] * 2))
    nested.fit(X_context, y_context)
    assert interp.explain(nested, *arguments, method="loco").exact is True
    with pytest.raises(ValueError, match="no steps"):
        interp.explain(
            sklearn_base.clone(model).fit(X_context, y_context),
            *arguments,
            method="loco",
            exact=False,
        )


@pytest.mark.parametrize(
    "step",
    [
        decomposition.PCA(2),
        preprocessing.Normalizer(),
        impute.SimpleImputer(add_indicator=True),
        preprocessing.OneHotEncoder(
            sparse_output=False, handle_unknown="ignore"
        ),
    ],
)
def test_steps_that_mix_or_rename_columns_refit_whole(data, model, step):
    # A Normalizer names its columns after its input's, yet scales each
    # row by all of them; a one-hot encoder's columns cannot be traced
    # to their source by name.
    X_context, y_context, X, y = data
    pipe = lazy.make_pipeline(step, model).fit(X_context, y_context)
    arguments = (pipe, X, y, X_context, y_context)
    assert interp.explain(*arguments, method="loco").exact is True
    with pytest.raises(ValueError, match="not known to keep each column"):
        interp.explain(*arguments, method="loco", exact=False)


def test_permutation_scores_a_pipeline_on_its_models_grid(data, model):
    X_context, y_context, X, y = data
    pipe = _scaled(model).fit(X_context, y_context)
    default = interp.explain(pipe, X, y, method="permutation")
    given = interp.explain(
        pipe, X, y, method="permutation", y_grid=pipe[-1].grid_
    )
    np.testing.assert_array_equal(default.values, given.values)


@pytest.mark.parametrize("exact", [None, True, False])
def test_the_caption_says_whether_the_steps_were_refitted(exact):
    explanation = dataclasses.replace(_explanation(), exact=exact)
    drawn = explanation.plot()
    plt.close(drawn.figure)
    assert ("final model alone" in drawn.caption) is (exact is False)
    assert ("whole model" in drawn.caption) is (exact is True)


def test_plot_leaves_out_features_with_no_effect_and_counts_them():
    explanation = _explanation()
    explanation.values[..., 0] = 0.0
    drawn = explanation.plot(max_features=1)
    plt.close(drawn.figure)
    assert "a" not in _labels(drawn.axes[0])
    assert len(_labels(drawn.axes[0])) == 1
    assert "Not shown: 1 with no effect and 1 smaller ones." in drawn.caption


def test_plot_puts_a_dominated_panel_on_a_symlog_scale():
    explanation = _explanation()
    explanation.values[..., 2] *= 1e3
    drawn = explanation.plot()
    plt.close(drawn.figure)
    assert drawn.axes[0].get_xscale() == "symlog"
    assert "symlog" in drawn.caption
    linear = explanation.plot(scale="linear")
    plt.close(linear.figure)
    assert linear.axes[0].get_xscale() == "linear"


def test_the_default_method_is_loco_with_a_context_and_else_permutation(
    data, model
):
    X_context, y_context, X, y = data
    given = interp.explain(model, X, y, X_context, y_context)
    assert given.method == "loco"
    fitted = sklearn_base.clone(model).fit(X_context, y_context)
    assert interp.explain(fitted, X, y).method == "permutation"


def _opened_explanation(n_rows=30):
    """An explanation of a column, an image's pixels and an embedding's dims.

    Column x, an image of 3 by 3 pixels opened into its elements, and an
    embedding of four dimensions opened into them.
    """
    rng = np.random.default_rng(1)
    pixels = [f"img[{i}, {j}]" for i, j in np.ndindex(3, 3)]
    dims = [f"emb__{k}" for k in range(4)]
    values = rng.normal(size=(2, n_rows, 14)) * np.r_[3.0, [0.2] * 9, [1] * 4]
    sources = ("x",) + ("img",) * 9 + ("emb",) * 4
    sums = np.stack(
        [values[..., 0], values[..., 1:10].sum(-1), values[..., 10:].sum(-1)],
        axis=-1,
    )
    columns = interp.Explanation(
        "gradient",
        interp._check_metric(["crps", "nll"]),
        ("x", "img", "emb"),
        sums,
        np.zeros((2, n_rows)),
        None,
        levels=("column",) * 3,
        sources=("x", "img", "emb"),
    )
    return dataclasses.replace(
        columns,
        feature_names=("x", *pixels, *dims),
        values=values,
        levels=("column",) + ("element",) * 9 + ("embedding",) * 4,
        sources=sources,
        columns=columns,
        element_grids={"img": ((3, 3), None)},
    )


def _gid(ax, gid):
    """The collections of an axes with a gid."""
    return [one for one in ax.collections if one.get_gid() == gid]


@pytest.mark.parametrize("kind", ["violin", "beeswarm"])
def test_every_row_of_every_feature_is_drawn_and_images_stay_maps(kind):
    explanation = _opened_explanation()
    drawn = explanation.plot(kind=kind)
    plt.close(drawn.figure)
    n_rows = explanation.values.shape[1]
    rows = [*((ax, 3) for ax in drawn.axes)]
    rows += [(ax, 4) for ax in drawn.rows["emb"]]
    for ax, n_features in rows:
        if kind == "violin":
            assert len(_gid(ax, "violin")) == n_features
        else:
            (swarm,) = _gid(ax, "swarm")
            assert len(swarm.get_offsets()) == n_rows * n_features
    for ax in drawn.rows["img"]:
        assert len(ax.images) == 1
        assert not _gid(ax, "violin") and not _gid(ax, "swarm")
    assert ("Violins" if kind == "violin" else "Dots") in drawn.caption


def test_a_violin_on_a_symlog_panel_is_the_density_on_that_axis():
    explanation = _explanation()
    explanation.values[0, :, 2] = np.exp(
        np.random.default_rng(2).normal(3.0, 1.5, size=40)
    )
    drawn = explanation.plot("crps", kind="violin", scale="symlog")
    plt.close(drawn.figure)
    ax = drawn.axes[0]
    values = explanation.values[0, :, 2]
    # Feature c, drawn first, is the top row, at height 2 of the three.
    body = _gid(ax, "violin")[0]
    x, y = body.get_paths()[0].vertices.T
    np.testing.assert_allclose([x.min(), x.max()], [values.min(), values.max()])
    upper = y > 2.0
    forward = ax.xaxis.get_transform().transform
    placed = forward(values)
    expected = stats.gaussian_kde(placed)(forward(x[upper]))
    grid = np.linspace(placed.min(), placed.max(), 128)
    expected *= 0.4 / stats.gaussian_kde(placed)(grid).max()
    np.testing.assert_allclose(y[upper] - 2.0, expected, rtol=1e-6)


def test_value_colours_dots_by_rank_and_greys_features_with_no_value():
    explanation = _explanation(n_rows=6)
    X = pd.DataFrame(
        {
            "a": [0, 1, 1, 0, 0, 1],
            "b": [5.0, 1e3, 2.0, 2.0, 7.0, 1.0],
            "c": [np.zeros(2)] * 6,
        }
    )
    drawn = explanation.plot(
        "crps", kind="beeswarm", color_by="value", X=X, order=["a", "b", "c"]
    )
    plt.close(drawn.figure)
    (swarm,) = _gid(drawn.axes[0], "swarm")
    faces = swarm.get_facecolors().reshape(6, 3, 4)
    rank = _interp_style.RANK
    np.testing.assert_allclose(faces[:, 0], rank(X["a"].to_numpy(float)))
    # Dense ranks: 1, 2, 2, 5, 7, 1000 -> 0, 1/4, ..., 1, ties together.
    places = np.array([2, 4, 1, 1, 3, 0]) / 4
    np.testing.assert_allclose(faces[:, 1], rank(places))
    neutral = colors.to_rgba(_interp_style.NEUTRAL)
    np.testing.assert_allclose(faces[:, 2], np.tile(neutral, (6, 1)))
    assert "ranked within the explained rows" in drawn.caption
    array = explanation.plot(
        "crps", kind="beeswarm", color_by="value", X=X.to_numpy()
    )
    plt.close(array.figure)
    assert "ranked within" in array.caption


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"color_by": "value", "kind": "beeswarm"}, "needs X"),
        (
            {"color_by": "value", "X": np.zeros((40, 3)), "kind": "violin"},
            "kind",
        ),
        ({"color_by": "value", "X": np.zeros((40, 3))}, "kind"),
        (
            {"color_by": "value", "X": np.zeros((39, 3)), "kind": "beeswarm"},
            "40",
        ),
        ({"color_by": "rank", "kind": "beeswarm"}, "color_by must"),
        ({"X": np.zeros((40, 3))}, "color_by='value'"),
        ({"kind": "violin", "uncertainty": "bootstrap"}, "kind='violin'"),
        ({"kind": "beeswarm", "example": 3}, "highlight=3"),
        ({"highlight": 40}, "highlight must be a row of the 40"),
        ({"highlight": -1}, "highlight must"),
        ({"highlight": True}, "highlight must"),
        ({"highlight": 1, "example": 1}, "not both"),
    ],
)
def test_plot_refuses_what_its_kind_cannot_draw(options, match):
    with pytest.raises(ValueError, match=match):
        _explanation().plot(**options)


@pytest.mark.parametrize("kind", ["bar", "violin", "beeswarm"])
@pytest.mark.parametrize("signed", [True, False])
def test_highlight_marks_one_rows_own_attribution_in_every_panel(kind, signed):
    explanation = _opened_explanation()
    drawn = explanation.plot(kind=kind, highlight=7, signed=signed)
    plt.close(drawn.figure)
    top = [
        explanation.columns.feature_names.index(name)
        for name in drawn.importance.index
    ]
    rows = [(ax, explanation.columns, top) for ax in drawn.axes]
    rows += [(ax, explanation, None) for ax in drawn.rows["emb"]]
    for k, (ax, source, index) in enumerate(rows):
        own = source.values[k % 2, 7]
        if index is None:
            # The embedding's dimensions, by the first metric's importance.
            mean = explanation.importance(signed=signed)["crps"].to_numpy()
            index = 10 + np.argsort(-np.abs(mean[10:]), kind="stable")
        own = own[index] if signed else np.abs(own[index])
        if kind == "bar":
            outlined = [
                one for one in ax.patches if one.get_gid() == "highlight"
            ]
            bars = sorted(outlined, key=lambda bar: -bar.get_y())
            np.testing.assert_allclose([bar.get_width() for bar in bars], own)
        else:
            (diamond,) = _gid(ax, "highlight")
            np.testing.assert_allclose(diamond.get_offsets()[:, 0], own)
            (marker,) = diamond.get_paths()
            # A diamond, distinct from the round mean of a violin.
            style = markers.MarkerStyle("D")
            expected = style.get_path().transformed(style.get_transform())
            np.testing.assert_allclose(marker.vertices, expected.vertices)
    for ax in drawn.rows["img"]:
        assert not _gid(ax, "highlight")
    assert "explained row 7's own" in drawn.caption


def test_auto_scale_of_rows_follows_their_spread_not_their_means():
    explanation = _explanation()
    rows = np.random.default_rng(4).normal(size=(40, 3))
    # Means 1, 2 and 1.5, but feature c swings by a thousand either way.
    rows += [1.0, 2.0, 1.5]
    rows[:, 2] += 1e3 * np.resize([1.0, -1.0], 40)
    explanation.values[0] = rows
    for kind in ("violin", "beeswarm"):
        drawn = explanation.plot("crps", kind=kind)
        plt.close(drawn.figure)
        assert drawn.axes[0].get_xscale() == "symlog"
        assert "median feature's largest absolute attribution" in drawn.caption
    bars = explanation.plot("crps")
    plt.close(bars.figure)
    assert bars.axes[0].get_xscale() == "linear"


def test_a_beeswarm_counts_exact_zeros_with_one_tick_not_dots():
    explanation = _explanation()
    explanation.values[0, :30, 1] = 0.0
    drawn = explanation.plot(
        "crps", kind="beeswarm", order=["a", "b", "c"], highlight=3
    )
    plt.close(drawn.figure)
    ax = drawn.axes[0]
    (tick,) = _gid(ax, "zeros")
    (segment,) = tick.get_segments()
    # Feature b is the middle row, at height 1.
    np.testing.assert_allclose(segment[:, 0], 0.0)
    assert segment[:, 1].min() < 1.0 < segment[:, 1].max()
    (count,) = [one for one in ax.texts if one.get_gid() == "zero_count"]
    assert count.get_text() == "0\N{MULTIPLICATION SIGN}30"
    (swarm,) = _gid(ax, "swarm")
    assert len(swarm.get_offsets()) == 40 * 3 - 30
    assert not (swarm.get_offsets()[:, 0] == 0.0).any()
    (diamond,) = _gid(ax, "highlight")
    np.testing.assert_allclose(diamond.get_offsets()[1], [0.0, 1.0])
    assert "A tick at zero counts the rows with no effect." in drawn.caption


def test_beeswarm_dots_do_not_overlap_in_the_figure_as_laid_out():
    explanation = _explanation(n_rows=12)
    X = np.random.default_rng(5).normal(size=(12, 3))
    # The colour bar, added after the dots, narrows the panels.
    drawn = explanation.plot("crps", kind="beeswarm", color_by="value", X=X)
    drawn.figure.canvas.draw()
    plt.close(drawn.figure)
    ax = drawn.axes[0]
    (swarm,) = _gid(ax, "swarm")
    dots = ax.transData.transform(swarm.get_offsets())
    rows = np.round(swarm.get_offsets()[:, 1])
    # Few enough dots that no row is squeezed into its band.
    assert np.abs(swarm.get_offsets()[:, 1] - rows).max() < attribution._HALF
    diameter = attribution._DOT * drawn.figure.dpi / 72.0
    for row in np.unique(rows):
        mine = dots[rows == row]
        gaps = np.hypot(*(mine[:, None] - mine).T)
        np.fill_diagonal(gaps, np.inf)
        assert gaps.min() >= diameter


def test_a_swarms_dots_do_not_overlap_until_they_fill_their_band():
    x = np.random.default_rng(3).normal(scale=5.0, size=200)
    x[:50] = 0.0
    offsets = attribution._swarm(x, 1.0, band=np.inf)
    gaps = np.hypot(x[:, None] - x, offsets[:, None] - offsets)
    np.fill_diagonal(gaps, np.inf)
    assert gaps.min() >= 1.0 - 1e-9
    squeezed = attribution._swarm(x, 1.0, band=3.0)
    assert np.abs(squeezed).max() == pytest.approx(3.0)


def _two_features(values):
    """An explanation of one metric by features a and b, rows by columns."""
    values = np.asarray(values, dtype=float)[None]
    return interp.Explanation(
        "shapley",
        interp._check_metric(("crps",)),
        ("a", "b"),
        values,
        np.zeros(values.shape[:2]),
        None,
    )


def test_violins_of_two_features_go_symlog_when_one_dwarfs_the_other():
    rng = np.random.default_rng(0)
    values = np.column_stack([1e3 * rng.normal(size=40), rng.normal(size=40)])
    drawn = _two_features(values).plot(kind="violin")
    plt.close(drawn.figure)
    assert drawn.axes[0].get_xscale() == "symlog"


def test_a_symlog_axis_labels_its_outermost_decade_as_drawn():
    explanation = _explanation()
    explanation.values[..., 2] *= 1e3
    drawn = explanation.plot("crps")
    drawn.figure.canvas.draw()
    ticks = drawn.axes[0].get_xticks()
    plt.close(drawn.figure)
    high = drawn.axes[0].get_xlim()[1]
    assert 10.0 ** np.floor(np.log10(high)) in ticks
    assert 0.0 in ticks


def test_a_beeswarm_keeps_zero_in_view():
    explanation = _explanation()
    explanation.values[:] = np.abs(explanation.values) + 5.0
    drawn = explanation.plot("crps", kind="beeswarm")
    plt.close(drawn.figure)
    low, high = drawn.axes[0].get_xlim()
    assert low <= 0.0 < high


def test_the_caption_says_why_every_dot_is_grey():
    explanation = _explanation(n_rows=6)
    X = pd.DataFrame({name: [np.zeros(2)] * 6 for name in "abc"})
    drawn = explanation.plot("crps", kind="beeswarm", color_by="value", X=X)
    plt.close(drawn.figure)
    assert "Colour: grey" in drawn.caption
    assert drawn.figure.axes == list(drawn.axes)


def test_no_colour_bar_is_added_to_axes_the_caller_laid_out():
    explanation = _explanation(n_rows=6)
    X = pd.DataFrame(np.arange(18.0).reshape(6, 3), columns=list("abc"))
    fig, ax = plt.subplots()
    explanation.plot("crps", kind="beeswarm", color_by="value", X=X, ax=ax)
    plt.close(fig)
    assert fig.axes == [ax]


@pytest.mark.parametrize("piped", [False, True], ids=["model", "pipeline"])
def test_a_buildup_runs_from_shapleys_base_to_the_full_score(
    data, model, piped
):
    X_context, y_context, X, y = data
    if piped:
        model = _scaled(model).fit(X_context, y_context)
    arguments = (model, X, y, X_context, y_context)
    names = ["cde_loss", "crps"]
    explanation = interp.explain(*arguments, method="shapley", metric=names)
    built = interp.buildup(
        *arguments, row=3, order=["zero", "signal", "noise"], metric=names
    )
    assert built.exact is not piped
    assert built.steps == ("no features", "+ zero", "+ signal", "+ noise")
    np.testing.assert_allclose(
        built.scores[:, 0], explanation.base_values[:, 3]
    )
    np.testing.assert_allclose(
        built.scores[:, -1], explanation.full_values[:, 3]
    )
    assert built.y == y[3]


def test_max_features_adds_the_rest_together_in_a_last_step(data, model):
    X_context, y_context, X, y = data
    arguments = (model, X, y, X_context, y_context)
    order = ["zero", "signal", "noise"]
    built = interp.buildup(*arguments, row=0, order=order, max_features=1)
    assert built.steps == ("no features", "+ zero", "+ 2 others")
    assert built.features_added == ((), ("zero",), ("signal", "noise"))
    whole = interp.buildup(*arguments, row=0, order=order)
    np.testing.assert_allclose(built.scores[:, -1], whole.scores[:, -1])
    partial = interp.buildup(*arguments, row=0, order=["zero", "signal"])
    assert partial.steps[-1] == "+ noise"


def test_the_order_defaults_to_the_bar_plots_ranking_and_can_be_the_rows(
    data, model
):
    X_context, y_context, X, y = data
    arguments = (model, X, y, X_context, y_context)
    explanation = interp.explain(*arguments, method="shapley")
    # Signed values that cancel over the rows rank low in the bar plot,
    # whatever their sizes.
    values = explanation.values.copy()
    values[0, :, 0] = np.where(np.arange(len(X)) % 2, 5.0, -4.99)
    explanation = dataclasses.replace(explanation, values=values)

    def added(built):
        return tuple(f for (f,) in built.features_added[1:])

    drawn = explanation.plot(explanation.metrics[0].name)
    plt.close(drawn.figure)
    population = interp.buildup(*arguments, row=5, explanation=explanation)
    assert list(added(population)) == _labels(drawn.axes[0])
    loco = interp.explain(*arguments, method="loco")
    # Row 6's own attributions rank signal over noise; the mean's do not.
    ranked = interp.buildup(*arguments, row=6)
    order = np.argsort(-np.abs(loco.values[0].mean(axis=0)), kind="stable")
    assert added(ranked) == tuple(loco.feature_names[i] for i in order)
    row = interp.buildup(
        *arguments, row=5, explanation=explanation, order="row"
    )
    order = np.argsort(-np.abs(values[0, 5]), kind="stable")
    assert added(row) == tuple(explanation.feature_names[i] for i in order)
    # The row's own order needs only the row explained.
    alone = interp.buildup(*arguments, row=5, order="row")
    order = np.argsort(-np.abs(loco.values[0, 5]), kind="stable")
    assert added(alone) == tuple(loco.feature_names[i] for i in order)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"order": ["signal", "signal"]}, "each once"),
        ({"order": ["nope"]}, "each once"),
        ({"order": ["signal"], "max_features": 0}, "max_features"),
        ({"order": ["signal"], "row": 40}, "row"),
        ({"groups": {"both": ["signal", "noise"]}}, "explanation must"),
    ],
)
def test_a_bad_buildup_argument_is_refused_by_name(
    data, model, options, message
):
    X_context, y_context, X, y = data
    arguments = (model, X, y, X_context, y_context)
    if "groups" in options:
        options["explanation"] = interp.explain(*arguments, method="loco")
    with pytest.raises(ValueError, match=message):
        interp.buildup(*arguments, **{"row": 0, **options})


def test_buildup_densities_integrate_to_one_as_the_grid_states(data, model):
    X_context, y_context, X, y = data
    grid = lazy.Grid.linear(-12.0, 12.0, 300, normalization="trapezoid")
    built = interp.buildup(
        model, X, y, X_context, y_context, row=1, order=["signal"], y_grid=grid
    )
    assert built.densities.shape == (3, grid.n_bins)
    np.testing.assert_allclose(
        np.trapezoid(built.densities, grid.centers, axis=1), 1.0
    )


def test_the_buildup_plot_draws_a_ridge_a_step_the_truth_and_each_change(
    data, model
):
    X_context, y_context, X, y = data
    built = interp.buildup(
        model,
        X,
        y,
        X_context,
        y_context,
        row=2,
        order=["signal", "noise", "zero"],
        max_features=1,
    )
    drawn = built.plot()
    plt.close(drawn.figure)
    ridges, sidebar = drawn.axes
    truth = [line for line in ridges.lines if line.get_gid() == "truth"]
    assert len(ridges.lines) - len(truth) == len(built.steps) == 3
    assert truth[0].get_xdata()[0] == built.y
    widths = [bar.get_width() for bar in sidebar.patches]
    np.testing.assert_allclose(widths, np.diff(built.scores[0]))
    np.testing.assert_allclose(drawn.steps["cde_loss_change"][1:], widths)
    assert [t.get_text() for t in ridges.get_yticklabels()] == list(built.steps)
    ends = {t.get_gid(): t.get_text() for t in sidebar.texts if t.get_gid()}
    assert ends == {
        "base": f"base {built.scores[0, 0]:.3g}",
        "full": f"full {built.scores[0, -1]:.3g}",
    }
    assert "adds the 2 remaining features together" in drawn.caption
    assert "Features in a given order." in drawn.caption


def test_each_buildup_metric_gets_a_sidebar_of_bars_in_its_colour(data, model):
    X_context, y_context, X, y = data
    metrics = ["cde_loss", "crps", "nll"]
    built = interp.buildup(
        model, X, y, X_context, y_context, row=2, metric=metrics
    )
    drawn = built.plot()
    plt.close(drawn.figure)
    assert len(drawn.axes) == 1 + len(metrics)
    for metric, sidebar, scores in zip(
        built.metrics, drawn.axes[1:], built.scores, strict=True
    ):
        assert sidebar.get_title(loc="left") == metric.label
        assert type(sidebar.xaxis.get_major_locator()) is ticker.MaxNLocator
        low, high = sidebar.get_xlim()
        visible = [tick for tick in sidebar.get_xticks() if low <= tick <= high]
        assert len(visible) <= 3
        np.testing.assert_allclose(
            [bar.get_width() for bar in sidebar.patches], np.diff(scores)
        )
        assert {
            colors.to_hex(bar.get_facecolor()) for bar in sidebar.patches
        } == {_interp_style.METRIC_COLORS[metric.name]}

    # Small 4-decimal changes still render compactly without colliding labels.
    small = dataclasses.replace(
        built,
        scores=np.array([[1.0, 0.99985, 0.99972, 0.99970]] * len(metrics)),
    )
    small_plot = small.plot()
    small_plot.figure.canvas.draw()
    renderer = small_plot.figure.canvas.get_renderer()
    for sidebar in small_plot.axes[1:]:
        low, high = sidebar.get_xlim()
        boxes = [
            tick.label1.get_window_extent(renderer)
            for tick in sidebar.xaxis.get_major_ticks()
            if low <= tick.get_loc() <= high and tick.label1.get_text()
        ]
        assert len(boxes) <= 3
        for left, right in zip(boxes, boxes[1:], strict=False):
            assert left.x1 < right.x0
    plt.close(small_plot.figure)


def test_the_buildup_plot_names_the_units_the_stage_and_the_order(data, model):
    X_context, y_context, X, y = data
    built = interp.buildup(
        model, X, y, X_context, y_context, row=4, metric=["cde_loss", "crps"]
    )
    drawn = built.plot("crps")
    plt.close(drawn.figure)
    (crps,) = (one for one in built.metrics if one.name == "crps")
    assert drawn.axes[1].get_xlabel().startswith(f"change\n({crps.units})")
    assert drawn.figure.get_suptitle() == (
        "Density build-up at the input, by column: explained row 4"
    )
    assert built.order_by == "population"
    assert "absolute value of their mean attribution over the explained" in (
        drawn.caption
    )
    row = dataclasses.replace(built, order_by="row", n_members=3)
    drawn = row.plot("crps")
    plt.close(drawn.figure)
    assert "(ensemble of 3): explained row 4" in drawn.figure.get_suptitle()
    assert "this row's own attributions" in drawn.caption


def test_a_buildup_counts_the_members_of_an_ensemble_inside_a_pipeline(
    data, model
):
    X_context, y_context, X, y = data
    piped = _scaled(lazy.LazyEnsembleModel([sklearn_base.clone(model)] * 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.EnsembleSizeWarning)
        piped.fit(X_context, y_context)
        arguments = (piped, X, y, X_context, y_context)
        built = interp.buildup(*arguments, row=0, order=["signal"])
        explanation = interp.explain(*arguments, method="loco")
    assert built.n_members == explanation.n_members == 2


def test_a_buildup_drawn_into_given_axes_keeps_the_figures_title(data, model):
    X_context, y_context, X, y = data
    built = interp.buildup(
        model, X, y, X_context, y_context, row=0, order=["signal"]
    )
    fig, axes = plt.subplots(1, 1 + len(built.metrics))
    fig.suptitle("mine")
    built.plot(ax=axes)
    plt.close(fig)
    assert fig.get_suptitle() == "mine"


def test_a_buildup_refuses_an_explanation_it_would_not_use(data, model):
    X_context, y_context, X, y = data
    arguments = (model, X, y, X_context, y_context)
    explanation = interp.explain(*arguments, method="loco")
    with pytest.raises(ValueError, match="not used"):
        interp.buildup(
            *arguments, row=0, order=["signal"], explanation=explanation
        )


def test_a_buildup_on_another_context_names_buildup(data, model):
    X_context, y_context, X, y = data
    piped = _scaled(model).fit(X_context, y_context)
    with pytest.raises(ValueError, match="^buildup needs X_context"):
        interp.buildup(
            piped, X, y, X_context, y_context + 5.0, row=0, order=["signal"]
        )


# -- frozen leave one out -----------------------------------------------------


def test_frozen_leave_one_out_refits_only_the_model_behind_the_steps(
    data, model, monkeypatch
):
    X_context, y_context, X, y = data
    X_context, y_context, X, y = X_context[:30], y_context[:30], X[:6], y[:6]
    pipe = _scaled(model).fit(X_context, y_context)
    grid = lazy.Grid.linear(-12.0, 12.0, 300, normalization="trapezoid")
    options = {"metric": "crps", "method": "loo", "rows": [17, 4]}
    fits = []
    fit = preprocessing.StandardScaler.fit

    def counted(self, *args, **kwargs):
        fits.append(self)
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(preprocessing.StandardScaler, "fit", counted)
    frozen = interp.explain_context(
        pipe, X, y, X_context, y_context, y_grid=grid, **options
    )
    assert not fits and frozen.exact is False
    scaler, end = pipe[0], pipe[-1]

    def losses(estimator, context, queries):
        """What each left-out row loses, refitting a clone of estimator."""
        scores = []
        for keep in [slice(None)] + [np.arange(30) != r for r in (17, 4)]:
            fitted = sklearn_base.clone(estimator)
            fitted.fit(context[keep], y_context[keep])
            scores.append(
                interp._metric_values(
                    fitted,
                    pd.DataFrame(queries),
                    y,
                    True,
                    grid,
                    frozen.metrics,
                    None,
                )
            )
        return np.stack([scores[0] - one for one in scores[1:]], axis=-1)

    np.testing.assert_allclose(
        frozen.values,
        losses(end, scaler.transform(X_context), scaler.transform(X)),
        atol=1e-12,
    )
    exact = interp.explain_context(
        pipe, X, y, X_context, y_context, y_grid=grid, exact=True, **options
    )
    assert exact.exact is True and len(fits) == 3
    np.testing.assert_allclose(
        exact.values, losses(pipe, X_context, X), atol=1e-12
    )


def test_frozen_leave_one_out_needs_the_pipelines_own_context(data, model):
    X_context, y_context, X, y = data
    X_context, y_context = X_context[:20], y_context[:20]
    arguments = (X[:3], y[:3], X_context, y_context)
    # An unfitted pipeline refits whole, as explain does.
    unfitted = interp.explain_context(
        _scaled(model), *arguments, method="loo", rows=1
    )
    assert unfitted.exact is True
    with pytest.raises(ValueError, match="pipeline that is not fitted"):
        interp.explain_context(
            _scaled(model), *arguments, method="loo", exact=False
        )
    pipe = _scaled(model).fit(X_context, y_context)
    with pytest.raises(ValueError, match="the context the model was fitted"):
        interp.explain_context(
            pipe, X[:3], y[:3], X_context, y_context + 5.0, method="loo"
        )
    alone = interp.explain_context(model, *arguments, method="loo", rows=1)
    assert alone.exact is True
    np.testing.assert_array_equal(alone.y_context, y_context)
    np.testing.assert_array_equal(alone.y, y[:3])
    with pytest.raises(ValueError, match="exact does not apply"):
        interp.explain_context(pipe, *arguments, exact=True)


# -- context rows in the column plots -----------------------------------------


def _context_explanation(n_rows=12, n_context=6):
    """Random leave-one-out values of context rows 10 to 15 of 20."""
    rng = np.random.default_rng(3)
    return interp.ContextExplanation(
        "loo",
        interp._check_metric("cde_loss"),
        rng.normal(size=(1, n_rows, n_context)),
        np.arange(10, 10 + n_context),
        np.zeros((1, n_rows)),
        exact=False,
        y_context=np.linspace(0.0, 1.9, 20),
        y=rng.normal(size=n_rows),
    )


def test_context_rows_are_the_features_of_the_column_plots():
    explanation = _context_explanation()
    names = explanation.as_explanation().feature_names
    assert names[0] == "context 10 (y=1)"
    drawn = explanation.plot(max_features=4)
    plt.close(drawn.figure)
    means = explanation.values[0].mean(axis=0)
    top = np.argsort(-np.abs(means), kind="stable")[:4]
    assert _labels(drawn.axes[0]) == [names[k] for k in top]
    np.testing.assert_allclose(_widths(drawn.axes[0]), means[top])
    title = drawn.figure.get_suptitle()
    assert title == (
        "Leave one out at the context, by context row: mean influence"
    )
    assert "each context row's mean influence" in drawn.caption
    assert "minus that without the row" in drawn.caption
    assert "Each fit without a row refit the final model" in drawn.caption
    assert "Not shown: 2 smaller ones." in drawn.caption
    with pytest.raises(ValueError, match="'loo' keeps none"):
        explanation.importance(uncertainty="method")
    bootstrap = explanation.importance(uncertainty="bootstrap")
    assert list(bootstrap.columns) == [
        "cde_loss",
        "cde_loss_lower",
        "cde_loss_upper",
    ]


@pytest.mark.parametrize("kind", ["bar", "beeswarm"])
def test_a_context_plot_highlights_a_row_and_draws_a_dot_per_row(kind):
    explanation = _context_explanation()
    drawn = explanation.plot(kind=kind, highlight=5)
    plt.close(drawn.figure)
    assert drawn.figure.get_suptitle().endswith(
        "mean influence" if kind == "bar" else "influence on each explained row"
    )
    assert "explained row 5's own influence." in drawn.caption
    ax = drawn.axes[0]
    names = explanation.as_explanation().feature_names
    index = [names.index(n) for n in drawn.importance.index]
    own = explanation.values[0, 5, index]
    if kind == "bar":
        outlined = [one for one in ax.patches if one.get_gid() == "highlight"]
        bars = sorted(outlined, key=lambda bar: -bar.get_y())
        np.testing.assert_allclose([bar.get_width() for bar in bars], own)
    else:
        (swarm,) = _gid(ax, "swarm")
        assert len(swarm.get_offsets()) == 12 * 6
        (diamond,) = _gid(ax, "highlight")
        np.testing.assert_allclose(diamond.get_offsets()[:, 0], own)


def test_the_density_plot_puts_a_tick_per_context_row_in_its_lane(data, model):
    X_context, y_context, X, y = data
    X_context, y_context, X, y = X_context[:30], y_context[:30], X[:4], y[:4]
    model.fit(X_context, y_context)
    explanation = interp.explain_context(
        model, X, y, X_context, y_context, method="loo"
    )
    values = explanation.values.copy()
    values[0, 2, :5] = 0.0
    explanation = dataclasses.replace(explanation, values=values)
    drawn = explanation.plot_density(2, model=model, X=X)
    plt.close(drawn.figure)
    influence = values[0, 2]
    for lane, sign in (("up", 1.0), ("down", -1.0)):
        rows = np.flatnonzero(np.sign(influence) == sign)
        (ticks,) = _gid(drawn.axes[1], lane)
        positions = sorted(segment[0, 0] for segment in ticks.get_segments())
        np.testing.assert_allclose(positions, np.sort(y_context[rows]))
    assert len(drawn.context) == np.count_nonzero(influence)
    assert drawn.figure.get_suptitle() == (
        "Explained row 2: predicted density and the context rows' targets,"
        "\nby influence on minus CDE loss"
    )
    assert "Not shown: 5 with no influence." in drawn.caption
    two = explanation.plot_density(2, model=model, X=X, max_context=2)
    plt.close(two.figure)
    largest = np.argsort(-np.abs(influence), kind="stable")[:2]
    assert set(two.context.index) == set(largest)
    with pytest.raises(ValueError, match="needs the targets"):
        dataclasses.replace(explanation, y_context=None).plot_density(
            0, model=model, X=X
        )


def test_the_density_plot_draws_on_the_grid_that_scored_the_rows(data, model):
    X_context, y_context, X, y = data
    X_context, y_context, X, y = X_context[:30], y_context[:30], X[:4], y[:4]
    model.fit(X_context, y_context)
    grid = lazy.base.default_grid(-20.0, 20.0)
    explanation = interp.explain_context(
        model, X, y, X_context, y_context, method="loo", y_grid=grid
    )
    assert explanation.grid is grid
    drawn = explanation.plot_density(1, model=model, X=X)
    plt.close(drawn.figure)
    # The first line drawn is the density.
    density = drawn.axes[0].lines[0]
    np.testing.assert_array_equal(density.get_xdata(), grid.centers)


@pytest.mark.parametrize(
    "random_state", [None, np.random.default_rng(3)], ids=["none", "generator"]
)
def test_removal_and_buildup_take_a_seed_that_is_none_or_a_generator(
    data, model, random_state
):
    X_context, y_context, X, y = data
    arguments = (model, X[:4], y[:4], X_context, y_context)
    explanation = interp.explain(
        *arguments, method="shapley", random_state=random_state
    )
    assert np.isfinite(explanation.base_values).all()
    built = interp.buildup(*arguments, row=1, random_state=random_state)
    assert np.isfinite(built.scores).all()


def test_a_rows_noise_is_the_same_whichever_other_rows_are_asked(data):
    X_context, _, X, _ = data
    context, rows = (interp._frame(frame)[0] for frame in (X_context, X))
    every = interp._noise(7, context, rows)
    some = interp._noise(7, context, rows.iloc[[5, 3]])
    pd.testing.assert_frame_equal(some[0], every[0])
    pd.testing.assert_frame_equal(some[1], every[1].iloc[[5, 3]])
    # The context's noise is drawn apart from the rows'.
    assert not np.isin(every[1]["noise"], every[0]["noise"]).any()


def test_the_density_plot_keeps_the_60_most_influential_rows_by_default(
    data, model
):
    X_context, y_context, X, y = data
    model.fit(X_context, y_context)
    influence = np.random.default_rng(4).normal(size=(1, 4, len(X_context)))
    explanation = interp.ContextExplanation(
        "loo",
        interp._check_metric("cde_loss"),
        influence,
        np.arange(len(X_context)),
        np.zeros((1, 4)),
        y_context=y_context,
        y=y[:4],
    )
    drawn = explanation.plot_density(1, model=model, X=X[:4])
    plt.close(drawn.figure)
    largest = np.argsort(-np.abs(influence[0, 1]), kind="stable")[:60]
    assert set(drawn.context.index) == set(largest)
    assert f"Not shown: {len(X_context) - 60} of smaller" in drawn.caption
    assert drawn.axes[1].get_xlabel() == "target"
    every = explanation.plot_density(1, model=model, X=X[:4], max_context=None)
    plt.close(every.figure)
    assert len(every.context) == len(X_context)


def test_the_context_plots_of_an_ensemble_name_its_members(data, model):
    X_context, y_context, X, y = data
    X_context, y_context, X, y = X_context[:30], y_context[:30], X[:4], y[:4]
    piped = _scaled(lazy.LazyEnsembleModel([sklearn_base.clone(model)] * 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.EnsembleSizeWarning)
        piped.fit(X_context, y_context)
        explanation = interp.explain_context(
            piped, X, y, X_context, y_context, method="loo", rows=3
        )
        density = explanation.plot_density(0, model=piped, X=X)
    assert explanation.n_members == explanation.as_explanation().n_members == 2
    for drawn in (
        explanation.plot(),
        explanation.plot_neighbors(0, X=X, X_context=X_context),
        density,
    ):
        plt.close(drawn.figure)
        assert "(ensemble of 2): " in drawn.figure.get_suptitle()


# -- the half-step sums of integrated gradients ------------------------------


def test_the_draws_of_integrated_gradients_are_its_half_step_sums(
    differentiable,
):
    model, X_context, y_context, X, y = differentiable
    arguments = (model, X, y, X_context, y_context)
    options = {"method": "integrated_gradients"}
    sizes = []
    for n_steps in (8, 64):
        fine, coarse = (
            interp.explain(*arguments, n_steps=steps, **options)
            for steps in (n_steps, n_steps // 2)
        )
        odd, even = np.moveaxis(fine.draws, -1, 0)
        # The fake's network has no ranks to smooth, so the sum of the
        # even steps is the sum of half the steps.
        np.testing.assert_allclose(even, coarse.values, atol=1e-6)
        np.testing.assert_allclose((odd + even) / 2, fine.values, atol=1e-12)
        sizes.append(np.abs(odd - even).mean())
        importance = fine.importance(
            uncertainty="method", interval=(0.16, 0.84)
        )
        # Over two draws, the jackknife's error is half their gap.
        error = np.abs((odd - even)[0].mean(axis=0)) / 2
        np.testing.assert_allclose(
            importance["cde_loss_upper"] - importance["cde_loss"],
            special.ndtri(0.84) * error,
        )
    # A right Riemann sum's error falls as 1 / n_steps: by 8 here.
    assert sizes[1] < sizes[0] / 4
    drawn = fine.plot(uncertainty="method")
    plt.close(drawn.figure)
    assert "over its 2 interleaved half-step Riemann sums" in drawn.caption
    odd_steps = interp.explain(*arguments, n_steps=5, **options)
    assert odd_steps.draws is None
    with pytest.raises(ValueError, match="'integrated_gradients' keeps none"):
        odd_steps.importance(uncertainty="method")


def test_leave_one_out_keeps_steps_that_mix_columns_as_fitted(data, model):
    X_context, y_context, X, y = data
    X_context, y_context = X_context[:20], y_context[:20]
    mixed = lazy.make_pipeline(
        decomposition.PCA(n_components=2), sklearn_base.clone(model)
    ).fit(X_context, y_context)
    arguments = (mixed, X[:3], y[:3], X_context, y_context)
    # A row left out of the context leaves every column; a column left
    # out of the features would leave the PCA's components mixed.
    assert (
        interp.explain_context(*arguments, method="loo", rows=1).exact is False
    )
    assert interp.explain(*arguments, method="loco").exact is True


@pytest.mark.parametrize("context", [False, True], ids=["features", "rows"])
def test_frozen_refits_take_the_fitted_models_seed(data, context):
    X_context, y_context, X, y = data
    X_context, y_context, X, y = X_context[:30], y_context[:30], X[:4], y[:4]
    # A seed of None draws a new one at each fit; the frozen refits must
    # take the fitted model's, or the whole context predicts otherwise.
    # Bagged rows depend on the seed.
    unseeded = standins.HistogramStandIn(
        n_estimators=2, progress=False, random_state=None, bag_size=20
    )
    pipe = _scaled(unseeded).fit(X_context, y_context)
    if context:
        found = interp.explain_context(
            pipe, X, y, X_context, y_context, method="loo", rows=1
        )
    else:
        found = interp.explain(
            pipe, X, y, X_context, y_context, method="loco", exact=False
        )
    assert found.exact is False


def test_a_symlog_caption_of_context_rows_says_influence():
    explanation = _context_explanation()
    explanation.values[..., 0] *= 1e3
    drawn = explanation.plot(kind="beeswarm", scale="symlog")
    plt.close(drawn.figure)
    assert "median context row's largest absolute influence" in drawn.caption
