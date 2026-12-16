# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The Tabularizer's adaptive reducer, trained through a pipeline's model."""

import dataclasses
import pickle
import re
import warnings

import fakes
from fakes import causilo as fake_causilo
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn import base as sklearn_base
from sklearn import compose
from sklearn import exceptions
from sklearn import preprocessing
import standins
import tiny_classifiers

import lazy
from lazy import _inputs
from lazy import _stages
from lazy import encoders
from lazy import interp
from lazy.encoders import _adaptive
from lazy.encoders import tabularizer
from lazy.models import registry

torch = pytest.importorskip("torch")

# The settings of a model with a differentiable forward pass.
DIFFERENTIABLE = {"transforms": ("none",), "outlier_threshold": None}


@pytest.fixture(name="model")
def _model(monkeypatch):
    """TabPFN's fake, unfitted, as a model with a differentiable pass."""
    fakes.install("tabpfn", monkeypatch)
    return lazy.LazyModel(
        "tabpfn", n_estimators=2, device="cpu", progress=False, **DIFFERENTIABLE
    )


@pytest.fixture(name="data")
def _data():
    """A context of 120 rows and 40 more, each with a series and a number.

    The fake predicts from the mean of a row's columns, and the target is
    a nonlinear function of two values of the series, which no principal
    component carries alone.
    """
    rng = np.random.default_rng(0)
    curves = rng.normal(size=(160, 6))
    X = pd.DataFrame({"curve": list(curves), "number": rng.normal(size=160)})
    y = np.sin(2.0 * curves[:, 0]) + curves[:, 1] ** 2
    y = y + 0.05 * rng.normal(size=160)
    return X[:120], y[:120], X[120:], y[120:]


def _pipeline(model, **reducer):
    """The model behind the series' values, reduced to 3 columns."""
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=3,
        reducer=encoders.AdaptiveReducer(**reducer) if reducer else "pca",
        table="reduce",
        statistics=False,
    )
    return lazy.make_pipeline(tab, sklearn_base.clone(model))


def _as_images(X):
    """Each series as an image of one pixel and six channels."""
    return X.assign(curve=[curve.reshape(1, 1, 6) for curve in X["curve"]])


def test_a_network_that_does_not_beat_the_default_leaves_the_default(
    model, data, monkeypatch
):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: False)
    adaptive = _pipeline(model, n_steps=3).fit(X, y)
    fixed = _pipeline(model).fit(X, y)
    tab = adaptive[0]
    assert tab.kept_ == "default" and tab.network_ is None
    assert len(tab.history_) == 4 and np.isfinite(tab.default_loss_)
    pd.testing.assert_frame_equal(
        tab.transform(X_test), fixed[0].transform(X_test)
    )
    np.testing.assert_allclose(
        adaptive.predict_proba(X_test), fixed.predict_proba(X_test)
    )
    assert tab.methods_ == fixed[0].methods_
    assert not tab.mixes_columns
    assert adaptive.provenance_["trained"] == {"tabularizer": "default"}


@pytest.mark.parametrize("architecture", _adaptive.ARCHITECTURES)
def test_each_architecture_trains_and_reduces_to_the_defaults_width(
    model, data, beaten, architecture
):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    fitted = _pipeline(
        model, architecture=architecture, n_steps=3, learning_rate=1e-2
    ).fit(X, y)
    tab = fitted[0]
    assert tab.kept_ == "network"
    assert fitted.provenance_["trained"] == {"tabularizer": "network"}
    assert np.isfinite(tab.history_["validation_nll"][tab.best_step_])
    out = tab.transform(X_test)
    assert out.shape == (len(X_test), 3) and np.isfinite(out).all().all()
    separate = architecture == "separate"
    assert tab.mixes_columns is not separate
    assert list(out.columns) == (
        ["curve__z0", "curve__z1", "table__z0"]
        if separate
        else ["embedding__z0", "embedding__z1", "embedding__z2"]
    )
    # The model was fitted again on what the trained network gives of the
    # rows that are not training queries.
    rows = tab.context_rows_
    np.testing.assert_allclose(
        fitted.predict(X_test[:5], method="mode"),
        sklearn_base.clone(model)
        .fit(tab.transform(X).iloc[rows], np.asarray(y)[rows])
        .predict(out[:5], method="mode"),
    )


def test_a_network_starts_with_each_column_standardized_on_the_context(
    model, data, beaten
):
    X, y = _as_images(data[0]), data[1]
    for architecture in _adaptive.ARCHITECTURES:
        tab = _pipeline(model, architecture=architecture, n_steps=0).fit(X, y)
        out = tab[0].transform(X)
        np.testing.assert_allclose(out.mean(), 0.0, atol=1e-12)
        np.testing.assert_allclose(out.std(ddof=0), 1.0, rtol=1e-12)


def test_the_separate_networks_columns_each_read_their_own_source(
    model, data, beaten
):
    X, y = _as_images(data[0]), data[1]
    columns = {}
    for architecture in ("separate", "joint"):
        tab = _pipeline(model, architecture=architecture, n_steps=2).fit(X, y)
        moved = X.assign(number=X["number"] + 1.0)
        changed = tab[0].transform(moved) - tab[0].transform(X)
        columns[architecture] = (changed.abs() > 1e-12).any().to_dict()
    # A column of the curve reads the curve alone; mixed, every column
    # reads the number.
    assert columns["separate"] == {
        "curve__z0": False,
        "curve__z1": False,
        "table__z0": True,
    }
    assert all(columns["joint"].values())


def test_the_separate_networks_columns_follow_the_defaults_order(
    model, data, beaten
):
    X, y = _as_images(data[0]), data[1]
    # "corr" keeps some of the curve's columns raw, after the table's
    # component.
    curve = lazy.Source(lazy.image.Pixels(size=1, n_channels=6), method="corr")
    fixed = lazy.Tabularizer(
        {"curve": curve}, n_columns=3, table="reduce", statistics=False
    ).fit(X, y)
    tab = lazy.Tabularizer(
        {"curve": curve},
        n_columns=3,
        reducer=encoders.AdaptiveReducer(n_steps=2),
        table="reduce",
        statistics=False,
    )
    trained = lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, y)[0]
    assert fixed.sources_ == [
        ("table", None),
        ("items", "curve"),
        ("items", "curve"),
    ]
    assert trained.sources_ == fixed.sources_
    assert list(trained.get_feature_names_out()) == [
        "table__z0",
        "curve__z0",
        "curve__z1",
    ]
    moved = X.assign(number=X["number"] + 1.0)
    changed = trained.transform(moved) - trained.transform(X)
    assert (changed.abs() > 1e-12).any().tolist() == [True, False, False]


@pytest.mark.parametrize("kept", ["network", "default"])
@pytest.mark.parametrize("architecture", _adaptive.ARCHITECTURES)
def test_a_table_within_its_own_budget_is_read_by_each_network(
    model, data, monkeypatch, architecture, kept
):
    X, y = _as_images(data[0]), data[1]
    monkeypatch.setattr(
        _adaptive, "improves", lambda losses, floor: kept == "network"
    )
    settings = {
        "n_columns": 3,
        "table": lazy.Source(columns=5),
        "statistics": False,
    }
    curve = {"curve": lazy.image.Pixels(size=1, n_channels=6)}
    fixed = lazy.Tabularizer(curve, **settings).fit(X, y)
    reducer = encoders.AdaptiveReducer(architecture=architecture, n_steps=2)
    tab = lazy.make_pipeline(
        lazy.Tabularizer(curve, reducer=reducer, **settings),
        sklearn_base.clone(model),
    ).fit(X, y)[0]
    out = tab.transform(X)
    # The budget covers the table's one column, which the default passes
    # whole; a budget sets only the default, so the network reads the
    # table too, and gives as many columns as the default.
    assert tab.kept_ == kept
    assert fixed.methods_["table", None] == ("pass", 1)
    if kept == "default":
        pd.testing.assert_frame_equal(out, fixed.transform(X))
        return
    assert out.shape[1] == len(fixed.get_feature_names_out()) == 3
    assert tab.methods_["table", None] == (
        ("mlp", 1) if architecture == "separate" else ("mlp", None)
    )
    assert _reads(tab, X, "number")
    if architecture == "separate":
        assert tab.origins_ == fixed.origins_


@pytest.mark.parametrize("architecture", _adaptive.ARCHITECTURES)
def test_a_selection_that_keeps_the_whole_table_is_read_by_each_network(
    model, data, beaten, architecture
):
    X, y = _as_images(data[0]), data[1]
    X = X.assign(other=np.random.default_rng(4).normal(size=len(X)))
    settings = {"n_columns": 8, "table": "corr", "statistics": False}
    curve = {"curve": lazy.image.Pixels(size=1, n_channels=6)}
    fixed = lazy.Tabularizer(curve, **settings).fit(X, y)
    reducer = encoders.AdaptiveReducer(architecture=architecture, n_steps=2)
    tab = lazy.make_pipeline(
        lazy.Tabularizer(curve, reducer=reducer, **settings),
        sklearn_base.clone(model),
    ).fit(X, y)[0]
    # "corr"'s share covers the table's 2 columns, which the default passes
    # whole. A selection sets only the default: the network reads the
    # table as a source, and gives as many columns as the default.
    assert list(fixed.get_feature_names_out()[-2:]) == [
        "remainder__number",
        "remainder__other",
    ]
    assert tab.kept_ == "network"
    names = list(tab.get_feature_names_out())
    assert len(names) == len(fixed.get_feature_names_out())
    assert not any(name.startswith("remainder__") for name in names)
    if architecture == "separate":
        assert tab.origins_ == fixed.origins_
    for column in ("number", "other"):
        assert _reads(tab, X, column), column


def test_a_category_of_a_table_that_a_selection_covers_is_read_by_the_network(
    model, data, beaten
):
    # The table, a number and a category, is covered by "corr"'s share:
    # the network reads the category, one-hot, as it reads that of a
    # table it selects from, and the model reads no column of it raw.
    X = _as_images(data[0]).assign(kind=pd.Categorical(["a", "b"] * 60))
    settings = {"n_columns": 4, "statistics": False}
    curve = {"curve": lazy.image.Pixels(size=1, n_channels=6)}
    fixed = lazy.Tabularizer(curve, **settings).fit(X, data[1])
    # The default, "corr", keeps both columns, so it passes them whole.
    assert fixed.methods_["table", None] == ("pass", 2)
    tab = lazy.make_pipeline(
        lazy.Tabularizer(curve, reducer="mlp", **settings),
        sklearn_base.clone(model),
    ).fit(X, data[1])[0]
    assert tab.kept_ == "network"
    assert tab.transform(X).dtypes.eq(np.float64).all()
    flipped = X.assign(
        kind=X["kind"].map({"a": "b", "b": "a"}).astype(X["kind"].dtype)
    )
    change = (tab.transform(flipped) - tab.transform(X)).abs()
    assert change.to_numpy().max() > 1e-9


def _reads(tab, X, column, part=None):
    """Whether the Tabularizer's columns move with a column of ``X``.

    With ``part``, with that channel of each item of the column.
    """
    if part is None:
        moved = X.assign(**{column: X[column] * 3.0 + 1.0})
    else:
        items = []
        for item in X[column]:
            item = item.copy()
            item[..., part] = item[..., part] * 3.0 + 1.0
            items.append(item)
        moved = X.assign(**{column: items})
    change = (tab.transform(moved) - tab.transform(X)).abs()
    return bool(change.to_numpy().max() > 1e-9)


def _with_a_wider_table(X, y):
    """``X`` with 3 more numbers, one of them telling of ``y``."""
    noise = np.random.default_rng(1).normal(size=(len(X), 3))
    X = X.assign(a=noise[:, 0], b=noise[:, 1] + 0.3 * y, c=noise[:, 2])
    return X, y


_SELECTED_TABLES = {
    "corr": {"n_columns": 3, "table": "corr"},
    "corr-budget": {
        "n_columns": 4,
        "table": lazy.Source(method="corr", columns=2),
    },
}


@pytest.mark.parametrize("table", sorted(_SELECTED_TABLES))
@pytest.mark.parametrize("architecture", _adaptive.ARCHITECTURES)
def test_each_network_reads_every_column_of_a_table_the_default_selects_from(
    model, data, beaten, architecture, table
):
    X, y = _with_a_wider_table(_as_images(data[0]), data[1])
    settings = _SELECTED_TABLES[table] | {"statistics": False}
    curve = {"curve": lazy.image.Pixels(size=1, n_channels=6)}
    fixed = lazy.Tabularizer(curve, **settings).fit(X, y)
    # The default keeps 2 of the table's 4 columns, raw.
    assert len(fixed.selected_["table", None]) == 2
    reducer = encoders.AdaptiveReducer(architecture=architecture, n_steps=2)
    tab = lazy.make_pipeline(
        lazy.Tabularizer(curve, reducer=reducer, **settings),
        sklearn_base.clone(model),
    ).fit(X, y)[0]
    assert tab.kept_ == "network"
    # The network gives as many columns as the default, of each source
    # for "separate", and reads every column of the table.
    out = tab.get_feature_names_out()
    assert len(out) == len(fixed.get_feature_names_out())
    if architecture == "separate":
        assert tab.origins_ == fixed.origins_
    for column in ("number", "a", "b", "c"):
        assert _reads(tab, X, column), column


@pytest.mark.parametrize("columns", [None, 2])
@pytest.mark.parametrize("architecture", _adaptive.ARCHITECTURES)
def test_each_network_reads_every_column_of_an_item_its_method_selects_from(
    model, data, beaten, architecture, columns
):
    # The table's 4 columns are more than its share, so that the default
    # of "pca" reduces it, as the network's default does.
    X, y = _with_a_wider_table(_as_images(data[0]), data[1])
    budget = {} if columns is None else {"columns": columns}
    curve = lazy.Source(
        lazy.image.Pixels(size=1, n_channels=6), method="corr", **budget
    )
    settings = {"n_columns": 4}
    fixed = lazy.Tabularizer({"curve": curve}, **settings).fit(X, y)
    selected = fixed.selected_["items", "curve"]
    assert 0 < len(selected) < 6
    reducer = encoders.AdaptiveReducer(architecture=architecture, n_steps=2)
    tab = lazy.make_pipeline(
        lazy.Tabularizer({"curve": curve}, reducer=reducer, **settings),
        sklearn_base.clone(model),
    ).fit(X, y)[0]
    assert tab.kept_ == "network"
    assert len(tab.get_feature_names_out()) == len(
        fixed.get_feature_names_out()
    )
    if architecture == "separate":
        assert tab.origins_ == fixed.origins_
    # The method cuts the default's share; the network reads every channel.
    for channel in range(6):
        assert _reads(tab, X, "curve", channel), channel


@pytest.mark.parametrize("architecture", _adaptive.ARCHITECTURES)
def test_a_source_of_weight_0_that_the_default_reads_is_read_by_the_network(
    model, data, beaten, architecture
):
    X, y = _as_images(data[0]), data[1]
    pixels = lazy.image.Pixels(size=1, n_channels=6)
    columns = {"curve": lazy.Source(pixels, weight=0.0)}
    fixed = lazy.Tabularizer(columns, n_columns=3).fit(X, y)
    # The weight ranks the curve's components last, but the budget still
    # gives it columns.
    assert fixed.methods_["items", "curve"][1] > 0
    tab = lazy.make_pipeline(
        lazy.Tabularizer(
            columns,
            n_columns=3,
            reducer=encoders.AdaptiveReducer(
                architecture=architecture, n_steps=2
            ),
        ),
        sklearn_base.clone(model),
    ).fit(X, y)[0]
    assert tab.weights_[0] == 0.0
    out = tab.transform(X)
    curves = [curve * 3.0 + 1.0 for curve in X["curve"]]
    moved = tab.transform(X.assign(curve=curves))
    origins = tab.origins_
    reads = [origin != ("table", None) for origin in origins]
    assert not np.allclose(moved.loc[:, reads], out.loc[:, reads])


def test_a_default_that_cannot_be_fitted_without_the_validation_rows_is_kept(
    model, data
):
    X, y = _as_images(data[0]), data[1]
    reducer = encoders.AdaptiveReducer(n_steps=2, random_state=0)
    held = np.concatenate(reducer.split(len(y), np.random.default_rng(0))[2:])
    # Two rows have a second item: one is a validation query, so the rows
    # that the default is fitted on again hold one.
    other = [None] * len(y)
    rows = [int(held[0]), int(np.setdiff1d(np.arange(len(y)), held)[0])]
    for row in rows:
        other[row] = np.full((1, 1, 2), float(row))
    X = X.assign(other=other)
    pixels = {
        "curve": lazy.image.Pixels(size=1, n_channels=6),
        "other": lazy.image.Pixels(size=1, n_channels=2),
    }
    fixed = lazy.Tabularizer(pixels, n_columns=3).fit(X, y)
    with pytest.warns(lazy.LazyWarning, match="cannot be fitted again"):
        tab = lazy.make_pipeline(
            lazy.Tabularizer(pixels, n_columns=3, reducer=reducer),
            sklearn_base.clone(model),
        ).fit(X, y)[0]
    assert tab.kept_ == "default" and np.isnan(tab.default_loss_)
    assert tab.history_.empty and tab.best_step_ == 0
    pd.testing.assert_frame_equal(tab.transform(X), fixed.transform(X))


def _refits_without_the_curve(model, data, monkeypatch, table):
    """The networks that loco's refits build, by the columns they encode.

    Returns:
        A tuple (built, explanation): the columns of items of each fit
        that built a network, the full fit's first; and loco's
        explanation at the encodings.
    """
    X, y = _as_images(data[0]), data[1]
    built = []
    network = tabularizer.Tabularizer._network

    def counted(self, *args):
        built.append(list(self.encoders_))
        return network(self, *args)

    monkeypatch.setattr(tabularizer.Tabularizer, "_network", counted)
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=3,
        table=table,
        reducer=encoders.AdaptiveReducer(n_steps=2),
    )
    fitted = lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, y)
    explanation = interp.explain(
        fitted,
        X[:4],
        y[:4],
        X,
        y,
        method="loco",
        at="tabularizer[*]",
        exact=True,
    )
    assert explanation.feature_names == ("curve", "number")
    assert np.isfinite(explanation.values).all()
    return built, explanation


def test_a_refit_with_no_item_beside_a_kept_table_trains_nothing(
    model, data, monkeypatch, beaten
):
    built, _ = _refits_without_the_curve(model, data, monkeypatch, "keep")
    # Without the curve, the kept table passes beside no network, so the
    # refit builds none; the refits with the curve each build one.
    assert built[0] == ["curve"]
    assert [] not in built


def test_a_refit_with_no_item_beside_a_selected_table_trains_on_the_table(
    model, data, monkeypatch, beaten
):
    built, _ = _refits_without_the_curve(model, data, monkeypatch, "corr")
    # Without the curve, "corr" keeps the table's one column, which the
    # network reads, as it reads a table that a selection covers: the
    # refit trains on the table alone.
    assert built[0] == ["curve"]
    assert [] in built


@pytest.mark.parametrize("kept", ["network", "default"])
@pytest.mark.parametrize("architecture", _adaptive.ARCHITECTURES)
def test_a_category_that_the_default_selects_reaches_its_score_as_it_is(
    model, data, monkeypatch, architecture, kept
):
    X, y = _as_images(data[0]), data[1]
    monkeypatch.setattr(
        _adaptive, "improves", lambda losses, floor: kept == "network"
    )
    # A category that tells the target's half, which "corr" selects among
    # columns of noise.
    halves = np.where(y > np.median(y), "high", "low")
    noise = np.random.default_rng(1).normal(size=(len(X), 3))
    X = X.assign(half=pd.Categorical(halves), a=noise[:, 0], b=noise[:, 1])
    X = X.assign(c=noise[:, 2])
    settings = {"n_columns": 3, "table": "corr"}
    curve = {"curve": lazy.image.Pixels(size=1, n_channels=6)}
    fixed = lazy.Tabularizer(curve, **settings).fit(X, y)
    assert "remainder__half" in fixed.selected_["table", None]
    reducer = encoders.AdaptiveReducer(
        architecture=architecture, n_steps=2, objective="crps"
    )
    fitted = lazy.make_pipeline(
        lazy.Tabularizer(curve, reducer=reducer, **settings),
        sklearn_base.clone(model),
    ).fit(X, y)
    tab = fitted[0]
    assert tab.kept_ == kept and np.isfinite(tab.default_loss_)
    out = tab.transform(X)
    if kept == "default":
        pd.testing.assert_frame_equal(out, fixed.transform(X))
    else:
        # The network reads the category as the table's one-hot columns.
        assert (out.dtypes == np.float64).all()
    assert np.isfinite(fitted.predict(X[:5], method="mode")).all()


@pytest.mark.parametrize("kept", ["network", "default"])
@pytest.mark.parametrize("architecture", _adaptive.ARCHITECTURES)
def test_a_block_of_statistics_is_one_more_source_of_each_network(
    model, data, monkeypatch, architecture, kept
):
    monkeypatch.setattr(
        _adaptive, "improves", lambda losses, floor: kept == "network"
    )
    rng = np.random.default_rng(2)
    posters = [rng.uniform(size=(4, 4, 3)) for _ in range(len(data[1]))]
    posters[5] = None
    X = data[0][["number"]].assign(poster=posters)
    y = data[1] + np.array([0.0 if p is None else p.mean() for p in posters])
    columns = {"poster": lazy.Source("image_pixels", statistics=True)}
    # The table reduced, as the networks' sources.
    fixed = lazy.Tabularizer(columns, n_columns=4, table="reduce").fit(X, y)
    reducer = encoders.AdaptiveReducer(architecture=architecture, n_steps=2)
    tab = lazy.make_pipeline(
        lazy.Tabularizer(columns, n_columns=4, reducer=reducer, table="reduce"),
        sklearn_base.clone(model),
    ).fit(X, y)[0]
    out = tab.transform(X)
    assert tab.kept_ == kept
    if kept == "default":
        pd.testing.assert_frame_equal(out, fixed.transform(X))
        assert tab.origins_ == fixed.origins_
        return
    keys = [("items", "poster"), ("statistics", "poster"), ("table", None)]
    if architecture != "separate":
        assert list(out.columns) == [f"embedding__z{i}" for i in range(4)]
        assert tab.origins_ == [(None, None)] * 4
        assert tab.methods_ == {key: ("mlp", None) for key in keys}
        return
    # Each source keeps the default's share, in the default's order.
    assert tab.origins_ == fixed.origins_
    assert tab.methods_ == {
        key: ("mlp", count) for key, (_, count) in fixed.methods_.items()
    }
    labels = {
        ("items", "poster"): "poster",
        ("statistics", "poster"): "poster__statistics",
        ("table", None): "table",
    }
    seen = dict.fromkeys(keys, 0)
    expected = []
    for key in tab.origins_:
        expected.append(f"{labels[key]}__z{seen[key]}")
        seen[key] += 1
    assert list(out.columns) == expected
    assert set(tab.sources_) == {("items", "poster"), ("table", None)}
    # The missing poster leaves its embedding's and its block's columns
    # NaN, and the table's as they are.
    items = [key != ("table", None) for key in tab.origins_]
    assert out.iloc[5][items].isna().all()
    assert out.iloc[5][[not item for item in items]].notna().all()


def test_training_keeps_the_step_with_the_lowest_validation_nll(model, data):
    X, y = _as_images(data[0]), data[1]
    # The former schedule: 31 steps run, and the minimum is over the
    # validated steps 0, 10, 20 and 30.
    fitted = _pipeline(
        model, n_steps=30, learning_rate=1e-2, validate_first=0, patience=10
    ).fit(X, y)
    nll = fitted[0].history_["validation_nll"]
    assert len(nll) == 31
    assert fitted[0].best_step_ == nll.idxmin()
    # The fake reads the mean of the new columns, so training finds the
    # target's nonlinear function of the values.
    assert nll[fitted[0].best_step_] < nll[0] - 0.3
    # The model was fitted again on what the trained reducer gives of the
    # rows that it leaves the model.
    rows = fitted[0].context_rows_
    np.testing.assert_allclose(
        fitted.predict(X[:5], method="mode"),
        sklearn_base.clone(model)
        .fit(fitted[0].transform(X).iloc[rows], np.asarray(y)[rows])
        .predict(fitted[0].transform(X[:5]), method="mode"),
    )


def test_a_training_that_only_worsens_keeps_the_start(model, data):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    # Through every member, as main trains it: at this seed its one step
    # worsens the validation NLL, 3.61 to 3.92, where one member's step
    # lowers it, to 3.38.
    worse = _pipeline(
        model, n_steps=1, learning_rate=10.0, members_per_step=None
    ).fit(X, y)
    nll = worse[0].history_["validation_nll"]
    assert nll[1] > nll[0]
    assert worse[0].best_step_ == 0
    np.testing.assert_allclose(
        worse[0].transform(X_test),
        _pipeline(model, n_steps=0).fit(X, y)[0].transform(X_test),
    )


def test_the_same_seed_gives_the_same_fit_and_another_seed_another(
    model, data, beaten
):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    fits = [
        _pipeline(model, n_steps=3, random_state=seed).fit(X, y)[0]
        for seed in (0, 0, 1)
    ]
    np.testing.assert_array_equal(
        fits[0].transform(X_test), fits[1].transform(X_test)
    )
    assert not np.allclose(fits[0].transform(X_test), fits[2].transform(X_test))


def test_a_module_is_trained_as_the_reducer_and_the_given_one_is_not(
    model, data
):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    torch.manual_seed(0)
    # Its input is the six standardized columns, the standardized number,
    # then the mask of items; its output is every column the model reads.
    module = torch.nn.Linear(8, 3).double()
    before = module.weight.detach().clone()
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=None,
        reducer=encoders.AdaptiveReducer(
            module, n_steps=10, learning_rate=1e-2
        ),
        table="reduce",
        statistics=False,
    )
    fitted = lazy.make_pipeline(tab, model).fit(X, y)
    # The module given is left as it is; a copy of it is trained.
    assert torch.equal(module.weight, before)
    assert fitted[0].network_ is not module
    out = fitted[0].transform(X_test)
    assert list(out.columns[:2]) == ["embedding__z0", "embedding__z1"]
    assert (
        fitted[0].history_["train_nll"].iloc[-1]
        < (fitted[0].history_["train_nll"].iloc[0])
    )
    with pytest.raises(ValueError, match="gives 3 columns, more than n_col"):
        lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=6)},
            n_columns=1,
            reducer=module,
            table="reduce",
            statistics=False,
        ).fit(X)


def test_a_gradient_method_passes_the_trained_reducer(model, data):
    X, y, X_test, y_test = data
    X, X_test = _as_images(X), _as_images(X_test)
    fitted = _pipeline(model, n_steps=2).fit(X, y)
    rows = fitted[0].context_rows_
    explanation = interp.explain(
        fitted,
        X_test[:4],
        y_test[:4],
        X.iloc[rows],
        np.asarray(y)[rows],
        method="gradient",
    )
    assert explanation.feature_names == ("curve", "number")
    assert explanation.item_values["curve"].shape == (1, 4, 1, 1, 6)


def test_a_trained_reducer_encodes_once_and_fits_on_the_support_then_after(
    model, data, monkeypatch
):
    X, y = _as_images(data[0]), data[1]
    calls = {"items": 0, "fits": 0}
    transform, fit = lazy.image.Pixels.transform, type(model).fit

    def counted_transform(self, items):
        calls["items"] += len(items)
        return transform(self, items)

    def counted_fit(self, *args):
        calls["fits"] += 1
        return fit(self, *args)

    monkeypatch.setattr(lazy.image.Pixels, "transform", counted_transform)
    monkeypatch.setattr(type(model), "fit", counted_fit)
    _pipeline(model, n_steps=2).fit(X, y)
    # Once on the support rows for the training, once on them and a draw of
    # the training queries for the default's score, and once after it.
    assert calls == {"items": len(X), "fits": 3}


def test_a_cached_tabularizer_is_trained_as_a_fresh_one(model, data, tmp_path):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    fresh = _pipeline(model, n_steps=3, learning_rate=1e-2).fit(X, y)
    cached = sklearn_base.clone(fresh).set_params(memory=str(tmp_path))
    cached.fit(X, y)
    # The second fit takes the Tabularizer from the cache, so the training
    # encodes the context itself.
    cached.fit(X, y)
    np.testing.assert_array_equal(
        cached[0].transform(X_test), fresh[0].transform(X_test)
    )
    np.testing.assert_array_equal(cached[0].history_, fresh[0].history_)


def test_the_embeddings_kept_for_training_are_never_pickled_or_kept_by_fit(
    data,
):
    X = _as_images(data[0])
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)}, reducer="mlp"
    )
    tab.fit_transform(X)
    assert "_context" in vars(tab)
    assert "_context" not in vars(pickle.loads(pickle.dumps(tab)))
    assert "_context" not in vars(tab.fit(X))


def test_training_after_a_step_encodes_what_the_step_transform_gives(
    model, data, monkeypatch
):
    X, y = _as_images(data[0]), data[1]
    # Its fit_transform cross-fits, so it differs from its transform.
    target = compose.ColumnTransformer(
        [("number", preprocessing.TargetEncoder(), ["number"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    pipe = lazy.make_pipeline(target, *_pipeline(model, n_steps=1))
    seen = []
    encoded = lazy.Tabularizer._encoded

    def spy(self, X):
        seen.append(X)
        return encoded(self, X)

    monkeypatch.setattr(lazy.Tabularizer, "_encoded", spy)
    pipe.fit(X, y)
    pd.testing.assert_frame_equal(seen[0], pipe[0].transform(X))


def test_the_reducer_trains_and_reduces_outside_the_callers_autocast(
    model, data, monkeypatch
):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    seen = []
    train = _adaptive.train

    def spy(*args, **kwargs):
        """The reducer's training, recording whether an autocast is on."""
        seen.append(torch.is_autocast_enabled("cpu"))
        return train(*args, **kwargs)

    monkeypatch.setattr(_adaptive, "train", spy)

    def reduced():
        """A float32 module's columns, which an autocast would round."""
        torch.manual_seed(0)
        tab = lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=6)},
            n_columns=None,
            reducer=encoders.AdaptiveReducer(torch.nn.Linear(8, 3), n_steps=2),
            table="reduce",
            statistics=False,
        )
        pipe = lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, y)
        return pipe[0].transform(X_test)

    plain = reduced()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        cast = reduced()
    assert seen == [False, False]
    pd.testing.assert_frame_equal(cast, plain)


def test_a_bad_target_is_refused_before_any_training(model, data, monkeypatch):
    X, y = _as_images(data[0]), data[1]

    def refused(*args):
        raise AssertionError("trained")

    monkeypatch.setattr(lazy.Tabularizer, "_fit_through", refused)
    pipe = _pipeline(model, n_steps=1)
    for bad, message in (
        (None, "requires y"),
        (y[:-1], "has 119 values"),
        (np.where(np.arange(len(y)) == 3, np.inf, y), "non-finite"),
    ):
        with pytest.raises(ValueError, match=message):
            pipe.fit(X, bad)


def test_routed_metadata_reaches_a_model_behind_a_trained_reducer(model, data):
    X, y = _as_images(data[0]), data[1]
    weights = np.arange(1.0, len(y) + 1.0)
    seen = []

    class _Weighted(lazy.LazyModel):
        """A model whose fit takes sample weights, which it records."""

        def fit(self, X, y, sample_weight=None):
            seen.append(sample_weight)
            return super().fit(X, y)

    with sklearn.config_context(enable_metadata_routing=True):
        weighted = _Weighted(**model.get_params()).set_fit_request(
            sample_weight=True
        )
        pipe = lazy.make_pipeline(_pipeline(model, n_steps=1)[0], weighted)
        pipe.fit(X, y, sample_weight=weights)
    # With them before the training, without them on the support rows, for
    # the default's score and after the training.
    np.testing.assert_array_equal(seen[0], weights)
    assert seen[1:] == [None, None, None]
    assert np.isfinite(pipe.predict(X, method="mode")).all()


def test_later_steps_are_trained_through_and_fitted_again(model, data):
    X, y = _as_images(data[0]), data[1]
    tab = _pipeline(model, n_steps=5, learning_rate=1e-2)[0]
    fitted = lazy.make_pipeline(tab, preprocessing.StandardScaler(), model).fit(
        X, y
    )
    # The scaler is fitted on the trained reducer's columns.
    np.testing.assert_allclose(
        fitted[1].mean_, fitted[0].transform(X).mean().to_numpy()
    )
    blocked = lazy.make_pipeline(
        sklearn_base.clone(tab),
        preprocessing.KBinsDiscretizer(3, encode="ordinal"),
        model,
    )
    with pytest.raises(ValueError, match="KBinsDiscretizer has no differenti"):
        blocked.fit(X, y)


def test_a_failed_training_leaves_the_pipeline_unfitted(monkeypatch, data):
    X, y = _as_images(data[0]), data[1]
    fakes.install("tabpfn", monkeypatch)
    # v3's recipe has no differentiable pass.
    model = lazy.LazyModel(
        "tabpfn", version="v3", n_estimators=2, device="cpu", progress=False
    )
    pipe = _pipeline(model, n_steps=1)
    with pytest.raises(ValueError, match="an adaptive reducer"):
        pipe.fit(X, y)
    with pytest.raises(exceptions.NotFittedError):
        pipe.predict(X, method="mode")
    with pytest.raises(exceptions.NotFittedError):
        pipe[0].transform(X)


def test_a_module_of_the_wrong_width_leaves_the_tabularizer_unfitted(data):
    X = _as_images(data[0])
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=None,
        reducer=torch.nn.Linear(5, 3).double(),
        table="reduce",
        statistics=False,
    )
    # 6 columns of the curve, 1 of the table and 1 of the mask.
    with pytest.raises(
        ValueError,
        match=r"cannot read its input, of 8 columns per row: the standardized"
        r" sources \('curve' 6, 'table' 1\) and the mask, one column per"
        r" source of items, 1; its first layer reads 5\..*statistics=False",
    ):
        tab.fit(X)
    with pytest.raises(exceptions.NotFittedError):
        tab.transform(X)


def test_a_module_sized_without_the_default_block_says_so(data):
    X = _as_images(data[0])
    # Sized for the curve, the table and the mask, without the curve's
    # block of statistics, which the defaults add.
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=None,
        reducer=torch.nn.Linear(8, 3).double(),
        table="reduce",
    )
    # 6 columns of the curve, 48 of its block, 1 of the table, and the
    # mask's 2, one per source of items.
    with pytest.raises(
        ValueError,
        match=r"of 57 columns per row: the standardized sources \('curve' 6,"
        r" 'curve__statistics' 48, 'table' 1\) and the mask, one column per"
        r" source of items, 2; its first layer reads 8\..*statistics=False",
    ):
        tab.fit(X)
    tab.set_params(reducer=torch.nn.Linear(57, 3).double()).fit(X)
    assert tab.transform(X).shape == (len(X), 3)
    tab.set_params(
        reducer=torch.nn.Linear(8, 3).double(), statistics=False
    ).fit(X)


@pytest.mark.parametrize(
    ("options", "offenders", "advice"),
    [
        (
            {"table": "corr"},
            "['table'] (table='corr', the default)",
            "give the table table='reduce', for the module to read it, or"
            " table='keep', for it to pass beside the module",
        ),
        (
            {
                "columns": {
                    "curve": lazy.Source(
                        lazy.image.Pixels(size=1, n_channels=6),
                        method="pca",
                    )
                }
            },
            "[\"columns['curve']\"]",
            "give the other sources' Source no method and columns='share'",
        ),
        (
            {"statistics": lazy.Source(columns=2)},
            "['statistics']",
            "give the other sources' Source no method and columns='share'",
        ),
    ],
    ids=["table", "column", "block"],
)
def test_a_module_refuses_each_source_with_a_method_of_its_own_and_says_how(
    data, options, offenders, advice
):
    X = _as_images(data[0])
    options = {
        "columns": {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        "table": "reduce",
        "statistics": False,
    } | options
    tab = lazy.Tabularizer(
        n_columns=None, reducer=torch.nn.Linear(8, 3).double(), **options
    )
    with pytest.raises(ValueError) as raised:
        tab.fit(X)
    message = str(raised.value)
    assert f"so {offenders} can set no method and no budget" in message
    assert message.endswith(f"of its own: {advice}")


def test_a_modules_own_error_of_a_right_width_is_raised_as_it_is(data):
    X = _as_images(data[0])

    class Refuses(torch.nn.Module):
        """A module of the right width that refuses to run."""

        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(8, 3).double()

        def forward(self, inputs):
            raise RuntimeError("this module is not ready")

    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=None,
        reducer=Refuses(),
        table="reduce",
        statistics=False,
    )
    with pytest.raises(RuntimeError, match="^this module is not ready$"):
        tab.fit(X)


def test_a_refit_at_a_stage_trains_the_reducer_through_the_model(
    model, data, beaten
):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    pipe = _pipeline(model, n_steps=30, learning_rate=1e-2)
    fitted = sklearn_base.clone(pipe).fit(X, y)
    assert fitted[0].best_step_ > 0 and fitted[0].kept_ == "network"
    _, stage, context, _, rows = _stages.cut(
        pipe, "tabularizer", X_test, X, y, True
    )
    # The rest is fitted on the rows that the network leaves the model, as
    # the pipeline's fit fits its model: not the training queries.
    np.testing.assert_array_equal(rows, fitted[0].context_rows_)
    assert len(rows) < len(y)
    np.testing.assert_allclose(context, fitted[0].transform(X).iloc[rows])
    np.testing.assert_allclose(stage, fitted[0].transform(X_test))


def test_a_refit_of_an_ensemble_fits_the_rest_on_the_rows_every_member_leaves(
    model, data, beaten
):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    members = [
        _pipeline(model, n_steps=30, learning_rate=1e-2, random_state=seed)
        for seed in (0, 1)
    ]
    ensemble = lazy.LazyEnsembleModel(members)
    # Reducers of other seeds split the rows otherwise, so the rows that
    # every member leaves are fewer than any one leaves.
    with pytest.warns(lazy.LazyWarning, match=r"every member leaves, \d+%"):
        _, _, context, _, rows = _stages.cut(
            ensemble, "tabularizer", X_test, X, y, True
        )
    held = [
        sklearn_base.clone(member).fit(X, y)[0].context_rows_
        for member in members
    ]
    assert all(len(one) < len(y) for one in held)
    np.testing.assert_array_equal(rows, np.intersect1d(*held))
    assert len(context) == len(rows)


def test_an_ensembles_reducers_of_one_seed_leave_the_rest_their_rows(
    model, data, beaten
):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    member = _pipeline(model, n_steps=30, learning_rate=1e-2)
    ensemble = lazy.LazyEnsembleModel([member, sklearn_base.clone(member)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", lazy.LazyWarning)
        _, _, context, _, rows = _stages.cut(
            ensemble, "tabularizer", X_test, X, y, True
        )
    own = sklearn_base.clone(member).fit(X, y)[0].context_rows_
    assert len(own) < len(y)
    np.testing.assert_array_equal(rows, own)
    assert len(context) == len(rows)


def test_a_model_with_a_transform_fitted_on_the_context_is_refused(
    monkeypatch, data
):
    X, y = _as_images(data[0]), data[1]
    fakes.install("tabpfn", monkeypatch)
    model = lazy.LazyModel(
        "tabpfn",
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("quantile",),
        outlier_threshold=None,
    )
    with pytest.raises(ValueError, match="would not follow a context that"):
        _pipeline(model, n_steps=1).fit(X, y)


def test_a_model_without_a_differentiable_pass_is_refused(data):
    X, y = _as_images(data[0]), data[1]
    standin = standins.HistogramStandIn(
        n_estimators=2, progress=False, transforms=("none",)
    )
    with pytest.raises(ValueError, match="no differentiable forward pass"):
        _pipeline(standin, n_steps=1).fit(X, y)


def _two_items(data):
    """The context and the queries with the series as two columns of items."""
    tables = []
    for part in (data[0], data[2]):
        tables.append(
            pd.DataFrame(
                {
                    "left": [c[:3].reshape(1, 1, 3) for c in part["curve"]],
                    "right": [c[3:].reshape(1, 1, 3) for c in part["curve"]],
                }
            )
        )
    return tables


@pytest.mark.parametrize("architecture", _adaptive.ARCHITECTURES)
def test_a_network_reads_a_mask_or_leaves_a_missing_items_columns_nan(
    model, data, beaten, architecture
):
    X, X_test = _two_items(data)
    X.loc[[4, 11], "right"] = None
    X_test.loc[0, "left"] = None
    pixels = lazy.image.Pixels(size=1, n_channels=3)
    reducer = encoders.AdaptiveReducer(
        architecture=architecture,
        n_steps=20,
        learning_rate=1e-2,
        block_dropout=0.3,
    )
    tab = lazy.Tabularizer(
        {"left": pixels, "right": pixels},
        n_columns=4,
        reducer=reducer,
        table="reduce",
        statistics=False,
    )
    fitted = lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, data[1])
    network = fitted[0].network_
    # A step may be infinite, a query outside that step's buckets, and
    # then makes no update; the mask never makes the training NaN.
    assert not np.isnan(fitted[0].history_["train_nll"]).any()
    out = fitted[0].transform(X_test)
    whole = X_test.copy()
    whole.loc[0, "left"] = X.loc[0, "left"]
    assert fitted.predict(X_test, method="mode").shape == (len(X_test),)
    if architecture != "separate":
        # The first layer reads the six standardized columns and, but the
        # shared one's encoders, the two masks; no column is NaN.
        first, width = {
            "linear": ("output_weight", 8),
            "joint": ("hidden_weight", 8),
            # Each source's 32 codes, then the masks.
            "shared": ("output_weight", 2 * 32 + 2),
        }[architecture]
        assert network[first].shape[1] == width
        assert not out.isna().any().any()
        # Every column of the row depends on the missing item.
        assert not np.isclose(
            out.iloc[0], fitted[0].transform(whole).iloc[0]
        ).any()
        return
    # Each source's network reads its own embedding alone.
    assert network["hidden0_weight"].shape == (32, 3)
    assert network["hidden1_weight"].shape == (32, 3)
    left = [name for name in out.columns if name.startswith("left__")]
    right = [name for name in out.columns if name.startswith("right__")]
    assert out.loc[0, left].isna().all() and not out.loc[0, right].isna().any()
    # The other item's columns do not depend on the missing one.
    np.testing.assert_array_equal(
        out.loc[0, right], fitted[0].transform(whole).loc[0, right]
    )


def test_a_bad_reducer_is_refused(data):
    X = _as_images(data[0])
    columns = {"curve": lazy.image.Pixels(size=1, n_channels=6)}
    with pytest.raises(
        ValueError, match="reducer must be 'pca', 'pls', 'random', 'mlp'"
    ):
        lazy.Tabularizer(columns, reducer="svd").fit(X)


@pytest.mark.checkpoint
def test_tabpfn_behind_a_trained_reducer_scores_better_than_behind_pca():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(500, 40))
    direction = rng.normal(size=40)
    projection = values @ (direction / np.linalg.norm(direction))
    y = projection + np.sin(2.0 * projection) + 0.1 * rng.normal(size=500)
    X = pd.DataFrame({"item": [row.reshape(1, 1, 40) for row in values]})
    model = lazy.LazyModel(
        "tabpfn",
        version="v3.5-fast",
        n_estimators=1,
        device="cpu",
        progress=False,
        **DIFFERENTIABLE,
    )

    def held_out_nll(n_steps):
        reducer = encoders.AdaptiveReducer(
            hidden=16, n_steps=n_steps, learning_rate=3e-2, query_fraction=0.3
        )
        tab = lazy.Tabularizer(
            {"item": lazy.image.Pixels(size=1, n_channels=40)},
            n_columns=4,
            reducer=reducer,
        )
        fitted = lazy.make_pipeline(tab, model).fit(X[:300], y[:300])
        density = fitted.predict_distribution(X[300:]).pdf(y[300:])
        return -np.log(np.diag(density)).mean()

    pca, trained = held_out_nll(0), held_out_nll(30)
    # The target follows one direction of 40 that no principal component of
    # isotropic columns follows, so the trained network finds what PCA
    # misses.
    assert trained < pca - 0.5


@pytest.mark.checkpoint
@pytest.mark.filterwarnings("ignore:the reducer's validation:lazy.LazyWarning")
@pytest.mark.parametrize("architecture", ["joint", "separate"])
def test_tabicls_best_loss_behind_a_trained_reducer_is_what_predict_scores(
    monkeypatch, architecture
):
    # TabICL's own recipe, whose "power" members' powers are fitted on the
    # context: the network's best validation CRPS is that of the model
    # fitted on the support rows of its columns, predicting the validation
    # rows.
    rng = np.random.default_rng(0)
    left, right = rng.normal(size=(200, 4)), rng.normal(size=(200, 6))
    X = pd.DataFrame(
        {
            "left": [row.reshape(1, 1, 4) for row in left],
            "right": [row.reshape(1, 1, 6) for row in right],
        }
    )
    y = np.sin(2 * left[:, 0]) + right[:, 1] ** 2 + 0.1 * rng.normal(size=200)
    model = lazy.LazyModel("tabicl", device="cpu", progress=False)
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: True)
    reducer = encoders.AdaptiveReducer(
        n_steps=30,
        learning_rate=3e-2,
        validate_first=30,
        patience=None,
        architecture=architecture,
        block_dropout=0.0,
        random_state=0,
    )
    tab = lazy.Tabularizer(
        {
            "left": lazy.image.Pixels(size=1, n_channels=4),
            "right": lazy.image.Pixels(size=1, n_channels=6),
        },
        n_columns=5,
        reducer=reducer,
    )
    fitted = lazy.make_pipeline(tab, model).fit(X, y)
    tab = fitted[0]
    assert tab.kept_ == "network" and tab.best_step_ > 0
    support, _, choosing, _ = reducer.split(
        len(y), np.random.default_rng(reducer.random_state)
    )
    oracle = _predicted_loss(
        model, tab.transform(X), y, support, choosing, "crps"
    )
    # Upstream's cache and shared column embeddings round in float32
    # (test_tabicl's checkpoint tests), and so do the powers.
    np.testing.assert_allclose(
        tab.history_["validation_crps"].iloc[tab.best_step_], oracle, rtol=1e-5
    )


class _Recorder(torch.nn.Module):
    """A linear module that records the mode of each forward pass."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(8, 2).double()
        self.modes = []

    def forward(self, x):
        self.modes.append((self.training, torch.is_grad_enabled()))
        return self.linear(x)


def test_a_module_is_in_training_mode_for_the_training_pass_alone(model, data):
    X, y = _as_images(data[0]), data[1]
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=None,
        reducer=encoders.AdaptiveReducer(_Recorder(), n_steps=2),
        table="reduce",
        statistics=False,
    )
    fitted = lazy.make_pipeline(tab, model).fit(X, y)
    modes = fitted[0].network_.modes
    # Training mode exactly when the pass is differentiated.
    assert {True, False} == {training for training, _ in modes}
    assert all(training == graded for training, graded in modes)
    assert not fitted[0].network_.training


def test_block_dropout_leaves_a_row_an_item_that_it_has(
    model, data, monkeypatch
):
    X, _ = _two_items(data)
    # Every row has the right item, and half lack the left one.
    X.loc[range(0, 120, 2), "left"] = None
    seen = []
    reduce = tabularizer._Network.__call__

    def spy(self, joined, absent, fill=np.nan):
        # Training's calls, on torch: no row lacks every item.
        if not isinstance(absent, np.ndarray):
            seen.append(absent.all(dim=1))
        return reduce(self, joined, absent, fill)

    monkeypatch.setattr(tabularizer._Network, "__call__", spy)
    pixels = lazy.image.Pixels(size=1, n_channels=3)
    tab = lazy.Tabularizer(
        {"left": pixels, "right": pixels},
        n_columns=4,
        reducer=encoders.AdaptiveReducer(n_steps=5, block_dropout=0.5),
    )
    lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, data[1])
    assert seen and not any(bool(rows.any()) for rows in seen)


@pytest.mark.parametrize("n_columns", [1, 2])
def test_block_dropout_drops_an_items_embedding_and_its_statistics_together(
    model, data, monkeypatch, n_columns
):
    seen = []
    reduce = tabularizer._Network.__call__

    def spy(self, joined, absent, fill=np.nan):
        if not isinstance(absent, np.ndarray):
            seen.append(absent.clone())
        return reduce(self, joined, absent, fill)

    monkeypatch.setattr(tabularizer._Network, "__call__", spy)
    rng = np.random.default_rng(2)
    X = pd.DataFrame(
        {
            name: [rng.uniform(size=(2, 2, 3)) for _ in range(len(data[1]))]
            for name in ["poster", "cover"][:n_columns]
        }
    )
    source = lazy.Source("image_pixels", statistics=True)
    tab = lazy.Tabularizer(
        dict.fromkeys(X.columns, source),
        n_columns=4,
        reducer=encoders.AdaptiveReducer(n_steps=5, block_dropout=0.5),
    )
    fitted = lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, data[1])
    keys = fitted[0]._item_keys()
    assert len(keys) == 2 * n_columns
    absent = torch.cat(seen)
    # No item is missing, so each dropped one is dropped whole: its
    # embedding and its block of statistics together.
    for column in X.columns:
        np.testing.assert_array_equal(
            absent[:, keys.index(("items", column))],
            absent[:, keys.index(("statistics", column))],
        )
    # One column of items drops nothing, and two drop some.
    assert bool(absent.any()) == (n_columns == 2)


def test_a_module_whose_rows_depend_on_each_other_trains_on_every_row(
    model, data
):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    torch.manual_seed(0)
    # Batch normalization reads the batch: a pass on fewer rows differs.
    module = torch.nn.Sequential(
        torch.nn.Linear(8, 3), torch.nn.BatchNorm1d(3)
    ).double()
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=None,
        reducer=encoders.AdaptiveReducer(
            module,
            n_steps=3,
            learning_rate=1e-2,
            validate_every=1,
            members_per_step=None,
        ),
        table="reduce",
        statistics=False,
    )
    fitted = lazy.make_pipeline(tab, model).fit(X, y)
    # Recorded with every row mapped, and every member run, in each pass of
    # training; mapping only the rows a pass reads moves them by about
    # 1e-2. Machines differ
    # by about 1e-8, through float rounding over the training steps.
    pinned = [
        [-0.2517290135105605, -0.49043962786189904, 0.45734075680872627],
        [-0.25009927231178025, 0.21109147671615452, -0.35132547486828264],
    ]
    np.testing.assert_allclose(
        fitted[0].transform(X_test[:2]).iloc[:, :3], pinned, rtol=1e-5
    )


def test_training_never_copies_a_weight_off_the_graph(model, data, monkeypatch):
    asarray = torch.asarray

    def checked(obj, *args, **kwargs):
        assert not (isinstance(obj, torch.Tensor) and obj.requires_grad)
        return asarray(obj, *args, **kwargs)

    monkeypatch.setattr(torch, "asarray", checked)
    fitted = _pipeline(model, n_steps=2).fit(_as_images(data[0]), data[1])
    # A step ran backward; a step whose loss is infinite runs none.
    assert np.isfinite(fitted[0].history_["train_nll"][:2]).any()


def test_a_missing_tabular_value_trains_as_its_mean(model, data):
    X, y = _as_images(data[0]), data[1]
    X = X.assign(number=X["number"].where(np.arange(len(X)) != 3))
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=None,
        reducer=encoders.AdaptiveReducer(
            torch.nn.Linear(8, 3).double(), n_steps=1
        ),
        table="reduce",
        statistics=False,
    )
    # The table is a source of the reduction, which reads a missing value
    # as its mean, 0 once standardized, at training as at prediction.
    fitted = lazy.make_pipeline(tab, model).fit(X, y)
    assert np.isfinite(fitted[0].transform(X).to_numpy()).all()


def _recorded_passes(monkeypatch):
    """Records the context targets and query count of each model pass."""
    passes = []
    density = encoders._adaptive.differentiable.density

    def recorded(backend, label, query, context, y_context, **kwargs):
        passes.append(
            (
                torch.is_grad_enabled(),
                tuple(np.round(y_context, 12)),
                len(query),
            )
        )
        return density(backend, label, query, context, y_context, **kwargs)

    monkeypatch.setattr(encoders._adaptive.differentiable, "density", recorded)
    return passes


def test_episodic_training_draws_each_step_a_fresh_support_and_queries(
    model, data, monkeypatch
):
    X, y = _as_images(data[0]), data[1]
    passes = _recorded_passes(monkeypatch)
    _pipeline(model, n_steps=4, support_size=10, query_size=4).fit(X, y)
    training = [p for p in passes if p[0]]
    checking = [p for p in passes if not p[0]]
    assert len(training) == 5
    # Each step: 10 support rows and at most 4 queries, drawn anew.
    assert all(len(c) == 10 and 0 < n <= 4 for _, c, n in training)
    assert len({c for _, c, _ in training}) == 5
    # Validation reads one support of the same size and the 24 held-out
    # rows at each step.
    assert len({c for _, c, _ in checking}) == 1
    assert all(len(c) == 10 and n == 24 for _, c, n in checking)
    # The validation queries never enter an episode.
    held = set(np.round(y, 12)) - set().union(*(c for _, c, _ in training))
    assert len(held) >= 24


def test_episode_sizes_are_capped_by_the_rows_of_the_split(
    model, data, monkeypatch
):
    X, y = _as_images(data[0]), data[1]
    passes = _recorded_passes(monkeypatch)
    # The defaults, no cap and 256, on 120 rows: 24 validation queries,
    # then 24 training queries (query_fraction) and the other 72 as support.
    _pipeline(model, n_steps=3).fit(X, y)
    training = [p for p in passes if p[0]]
    assert all(len(c) == 72 and n == 24 for _, c, n in training)
    # Each step reads every support row and every training query.
    assert len({c for _, c, _ in training}) == 1


def test_no_row_is_both_a_support_row_and_a_training_query_in_any_steps(
    model, data, monkeypatch
):
    X, y = _as_images(data[0]), data[1]
    passes = _recorded_passes(monkeypatch)
    drawn = []
    episode = encoders._adaptive._episode

    def recorded(*args, **kwargs):
        drawn.append(episode(*args, **kwargs))
        return drawn[-1]

    monkeypatch.setattr(encoders._adaptive, "_episode", recorded)
    # Small episodes, so that the steps draw different rows.
    _pipeline(
        model, n_steps=6, support_size=30, query_size=8, patience=None
    ).fit(X, y)
    queries = set(np.round(y[np.concatenate([q for _, q in drawn])], 12))
    # The support of every pass, of training and of validation.
    supports = set().union(*(c for _, c, _ in passes))
    assert len(queries) > 8 and len(supports) > 30
    assert not queries & supports


@pytest.mark.parametrize(
    ("kept", "n_steps"), [("network", 2), ("network", 0), ("default", 2)]
)
def test_a_trained_networks_model_reads_every_row_but_the_training_queries(
    model, data, monkeypatch, kept, n_steps
):
    X, y = _as_images(data[0]), data[1]
    monkeypatch.setattr(
        _adaptive, "improves", lambda losses, floor: kept == "network"
    )
    fit = type(model).fit
    contexts = []

    def recorded(self, X, y, *args, **kwargs):
        contexts.append(np.asarray(y))
        return fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(type(model), "fit", recorded)
    reducer = encoders.AdaptiveReducer(
        n_steps=n_steps, learning_rate=1e-2, random_state=5
    )
    fitted = _pipeline(model, **reducer.get_params()).fit(X, y)
    tab = fitted[0]
    assert tab.kept_ == kept and (tab.best_step_ > 0) == bool(n_steps)
    queries = reducer.split(len(y), np.random.default_rng(5))[1]
    # A network kept at step 0 read no target, so the model reads every row.
    expected = (
        np.setdiff1d(np.arange(len(y)), queries)
        if kept == "network" and n_steps
        else np.arange(len(y))
    )
    # The last fit is the pipeline's model's.
    np.testing.assert_array_equal(contexts[-1], y[expected])
    np.testing.assert_array_equal(tab.context_rows_, expected)


class _ArrayStep(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    """A step trained through the model, whose table is an array.

    Its training leaves the model every row but the first.
    """

    trains_through_model = True

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(X, dtype=np.float64)

    def _fit_through(self, X, y, later, model):
        self.context_rows_ = np.arange(1, len(y))
        return self.transform(X)


def test_a_trained_step_whose_table_is_an_array_leaves_the_model_its_rows(
    model,
):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(30, 2)), rng.normal(size=30)
    fitted = lazy.make_pipeline(_ArrayStep(), sklearn_base.clone(model))
    fitted.fit(X, y)
    assert fitted[-1].n_context_ == 29


@pytest.mark.parametrize(
    ("setting", "error"),
    [
        ({"support_size": 0}, ValueError),
        ({"query_size": 2.5}, TypeError),
        ({"validate_first": -1}, ValueError),
        ({"validate_first": 2.5}, TypeError),
        ({"validate_every": 0}, ValueError),
        ({"patience": 0}, ValueError),
        ({"members_per_step": 0}, ValueError),
        ({"members_per_step": 1.5}, TypeError),
    ],
)
def test_a_size_or_count_that_is_not_a_positive_integer_is_refused(
    setting, error
):
    # Set after construction, so that check() alone refuses it.
    reducer = encoders.AdaptiveReducer()
    for name, value in setting.items():
        setattr(reducer, name, value)
    with pytest.raises(error):
        reducer.check()


def test_a_pickle_without_the_later_settings_gets_those_of_its_training():
    # A reducer pickled by 0.7.0 holds only the settings it had then.
    reducer = encoders.AdaptiveReducer()
    for name in _adaptive.FORMER_SETTINGS:
        delattr(reducer, name)
    restored = pickle.loads(pickle.dumps(reducer))
    params = restored.get_params()
    assert {name: params[name] for name in _adaptive.FORMER_SETTINGS} == (
        _adaptive.FORMER_SETTINGS
    )
    assert sklearn_base.clone(restored).get_params() == params
    assert "validate_every=1" in repr(restored)


def test_a_pickle_from_before_members_per_step_runs_every_member():
    reducer = encoders.AdaptiveReducer()
    del reducer.members_per_step
    restored = pickle.loads(pickle.dumps(reducer))
    assert restored.get_params()["members_per_step"] is None


def _member_passes(model, data, monkeypatch, **reducer):
    """The members that each pass of a reducer's training runs.

    Returns:
        A tuple (training, validation, history): the members of each
        training pass, a tuple of their indices, or None for every member;
        those of each validation pass; and the reducer's ``history_``.
    """
    X, y = _as_images(data[0]), data[1]
    passes = []
    density = _adaptive.differentiable.density

    def recorded(*args, members=None, **kwargs):
        passes.append(
            (
                torch.is_grad_enabled(),
                None if members is None else tuple(members),
            )
        )
        return density(*args, members=members, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(_adaptive.differentiable, "density", recorded)
        history = _pipeline(model, **reducer).fit(X, y)[0].history_
    return (
        [members for grad, members in passes if grad],
        [members for grad, members in passes if not grad],
        history,
    )


@pytest.mark.parametrize("per_step", [1, None])
def test_a_constant_target_is_refused_with_the_reducers_error(
    model, data, per_step
):
    # A model fitted on a constant target has no members to draw from.
    X = _as_images(data[0])
    with pytest.raises(ValueError, match="needs a target that is not constant"):
        _pipeline(model, n_steps=1, members_per_step=per_step).fit(
            X, np.ones(len(X))
        )


def test_each_training_step_runs_members_drawn_by_the_seed(
    model, data, monkeypatch
):
    training, validation, _ = _member_passes(
        model, data, monkeypatch, n_steps=9
    )
    # One of the model's 2 members per step, by default; every member
    # for the validation loss.
    assert len(training) == 10 and set(training) == {(0,), (1,)}
    assert validation and all(members is None for members in validation)
    again, _, _ = _member_passes(model, data, monkeypatch, n_steps=9)
    assert again == training


@pytest.mark.parametrize(("n_estimators", "per_step"), [(2, 2), (2, 3), (1, 1)])
def test_steps_of_every_member_train_as_members_per_step_none(
    model, data, monkeypatch, n_estimators, per_step
):
    model = sklearn_base.clone(model).set_params(n_estimators=n_estimators)
    every, _, history = _member_passes(
        model, data, monkeypatch, n_steps=3, members_per_step=None
    )
    drawn, _, same = _member_passes(
        model, data, monkeypatch, n_steps=3, members_per_step=per_step
    )
    # No member is drawn, so the steps' episodes are those of None too.
    assert every == drawn == [None] * 4
    pd.testing.assert_frame_equal(same, history)


def test_a_narrow_output_grid_does_not_narrow_the_training_queries(
    data, monkeypatch
):
    X, y = _as_images(data[0]), data[1]
    fakes.install("tabpfn", monkeypatch)
    # An output grid over the middle of the targets alone.
    middle = np.linspace(*np.quantile(y, [0.25, 0.75]), 50)
    model = lazy.LazyModel(
        "tabpfn",
        n_estimators=2,
        device="cpu",
        progress=False,
        y_grid=middle,
        **DIFFERENTIABLE,
    )
    drawn = []
    episode = encoders._adaptive._episode

    def recorded(*args, **kwargs):
        support, queries = episode(*args, **kwargs)
        drawn.append(queries)
        return support, queries

    monkeypatch.setattr(encoders._adaptive, "_episode", recorded)
    # Small episodes, so that enough rows inside the buckets remain.
    _pipeline(model, n_steps=3, support_size=20, query_size=5).fit(X, y)
    targets = y[np.concatenate(drawn[1:])]
    # Outside the output grid's edges, half a bin past its centres.
    margin = middle[1] - middle[0]
    outside = (targets < middle[0] - margin) | (targets > middle[-1] + margin)
    assert outside.any()


def test_an_episode_draws_only_preferred_queries_if_any_are():
    rng = np.random.default_rng(0)
    askable = np.zeros(50, dtype=bool)
    askable[[3, 7, 40]] = True
    episode = encoders._adaptive._episode
    support, queries = episode(
        np.arange(30, 50), np.arange(30), 10, 5, rng, askable
    )
    assert len(support) == 10 and set(support) <= set(range(30, 50))
    # Of the training queries, 3 and 7 alone are preferred.
    np.testing.assert_array_equal(queries, [3, 7])
    # With none preferred, the others are drawn.
    _, queries = episode(
        np.arange(30, 50), np.arange(8, 30), 10, 5, rng, askable
    )
    assert len(queries) == 5 and set(queries) <= set(range(8, 30))


def test_a_few_far_targets_among_the_queries_leave_every_step_finite(
    model, monkeypatch
):
    # A context of 120 rows, 4 of whose targets lie far above the others.
    # 24 training queries, fewer than query_size: a step would draw them
    # all, those outside the buckets of the support's targets too, whose
    # NLL is infinite, and no step would update.
    rng = np.random.default_rng(0)
    curves = rng.normal(size=(120, 6))
    X = pd.DataFrame(
        {
            "curve": [curve.reshape(1, 1, 6) for curve in curves],
            "number": rng.normal(size=120),
        }
    )
    y = np.sin(2.0 * curves[:, 0]) + curves[:, 1] ** 2
    y[rng.choice(120, 4, replace=False)] += 30.0
    fitted = _pipeline(model, n_steps=10, random_state=0).fit(X, y)
    assert np.isfinite(fitted[0].history_["train_nll"]).all()


def test_validation_runs_at_each_first_step_then_every_few_and_at_the_last(
    model, data
):
    X, y = _as_images(data[0]), data[1]
    fitted = _pipeline(
        model, n_steps=10, validate_first=2, validate_every=3, patience=None
    ).fit(X, y)
    validated = fitted[0].history_["validation_nll"].notna()
    assert list(validated[validated].index) == [0, 1, 2, 3, 6, 9, 10]
    assert validated[fitted[0].best_step_]


def test_training_stops_after_patience_validations_without_a_lower_nll(
    model, data
):
    X, y = _as_images(data[0]), data[1]
    # A step this large mostly worsens the validation NLL.
    worse = _pipeline(
        model,
        n_steps=30,
        learning_rate=10.0,
        validate_first=0,
        validate_every=1,
        patience=2,
    ).fit(X, y)
    # Every step is validated: training stops 2 steps after its best.
    assert len(worse[0].history_) == worse[0].best_step_ + 3 < 31


def _scripted_training(monkeypatch, losses, floor=None, **settings):
    """Trains a reducer whose validation loss is ``losses``, in order.

    The model's pass is replaced: a training pass's loss is the weight's
    square, and the k-th validation pass's loss is ``losses[k]``; the
    default's loss of each validation query, if ``floor`` is given, is
    ``floor``.

    Returns:
        A tuple (history, kept step) of :func:`_adaptive.train`, or, with
        ``floor``, (kept, step), ``kept`` ``"network"`` or ``None``.
    """
    scripted = iter(losses)

    class Density:
        """A density whose log-probability is a given loss's negative."""

        def __init__(self, nll):
            self.nll = nll

        def log_prob(self, y):
            return -self.nll * torch.ones(len(y), dtype=torch.float64)

    def density(backend, label, query, context, y_context, **kwargs):
        if torch.is_grad_enabled():
            return Density((query**2).mean())
        return Density(next(scripted))

    monkeypatch.setattr(encoders._adaptive.differentiable, "density", density)
    reducer = encoders.AdaptiveReducer(**settings)
    weight = torch.ones(1, dtype=torch.float64, requires_grad=True)
    y = np.zeros(50)
    rng = np.random.default_rng(0)
    parts = reducer.split(len(y), rng)
    kept, history, step = encoders._adaptive.train(
        reducer,
        [weight],
        lambda drop, rows: weight * torch.ones(len(rows), 1),
        y,
        parts,
        None,
        lambda: "network",
        rng,
        None,
        "nll",
        None,
        False,
        None if floor is None else np.full(len(parts[2]), floor),
    )
    if floor is None:
        return history, step
    return kept, step


@pytest.mark.parametrize(("floor", "kept"), [(0.4, None), (0.6, "network")])
def test_the_network_is_kept_only_if_its_best_beats_the_defaults_loss(
    monkeypatch, floor, kept
):
    # The network's loss is lowest at step 3, 0.5.
    losses = [1.0, 0.9, 0.8, 0.5] + [0.6 + 0.01 * k for k in range(200)]
    assert _scripted_training(monkeypatch, losses, floor) == (kept, 3)


def test_the_keep_decision_reads_validation_queries_that_did_not_choose(
    monkeypatch,
):
    reducer = encoders.AdaptiveReducer(n_steps=0)
    y = np.arange(50.0)
    rng = np.random.default_rng(0)
    parts = reducer.split(len(y), rng)
    choosing = y[parts[2]]

    class Density:
        """The loss of a validation query that chooses is 0, else 1."""

        def log_prob(self, targets):
            return -torch.as_tensor(
                ~np.isin(targets, choosing), dtype=torch.float64
            )

    monkeypatch.setattr(
        encoders._adaptive.differentiable,
        "density",
        lambda *args, **kwargs: Density(),
    )
    weight = torch.ones(1, dtype=torch.float64, requires_grad=True)
    kept, history, step = encoders._adaptive.train(
        reducer,
        [weight],
        lambda drop, rows: weight * torch.ones(len(rows), 1),
        y,
        parts,
        None,
        lambda: "network",
        rng,
        None,
        "nll",
        None,
        False,
        np.full(len(parts[3]), 0.5),
    )
    # The step is chosen at a loss of 0, but on the queries that decide,
    # the network's loss, 1, is above the default's, 0.5.
    assert (history[0][1], step, kept) == (0.0, 0, None)
    assert len(parts[2]) == len(parts[3]) == 5
    assert not np.intersect1d(parts[2], parts[3]).size


@pytest.mark.parametrize(
    ("n_rows", "support_size"), [(5000, 256), (20000, 512), (5000, None)]
)
def test_the_defaults_context_is_as_much_larger_as_when_deployed(
    n_rows, support_size
):
    reducer = encoders.AdaptiveReducer(support_size=support_size)
    support, queries, choosing, deciding = reducer.split(
        n_rows, np.random.default_rng(0)
    )
    rows = _adaptive.default_context(support, queries, n_rows, 0)
    # Deployed, a kept default's model reads every row and a kept trained
    # network's every row but the training queries.
    deployed = n_rows / (n_rows - len(queries))
    assert abs(len(rows) - deployed * len(support)) <= 0.5
    assert set(support) <= set(rows) <= set(support) | set(queries)
    assert len(rows) == len(np.unique(rows))
    assert np.all(np.diff(rows) > 0)


def test_the_defaults_draw_of_queries_is_seeded_apart_from_the_training():
    reducer = encoders.AdaptiveReducer(support_size=100)
    support, queries, _, _ = reducer.split(5000, np.random.default_rng(3))
    first = _adaptive.default_context(support, queries, 5000, 3)
    np.testing.assert_array_equal(
        first, _adaptive.default_context(support, queries, 5000, 3)
    )
    # It is not the stream that the training draws from.
    rng = np.random.default_rng(3)
    shared = np.union1d(
        support, rng.choice(queries, len(first) - len(support), replace=False)
    )
    assert not np.array_equal(first, shared)


def test_a_capped_supports_default_is_scored_on_the_deployed_ratio(
    model, data, monkeypatch
):
    X, y = _as_images(data[0]), data[1]
    sizes = []
    fit = type(model).fit

    def recorded(self, X, y, *args, **kwargs):
        sizes.append(len(y))
        return fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(type(model), "fit", recorded)
    reducer = encoders.AdaptiveReducer(n_steps=1, support_size=10)
    _pipeline(model, **reducer.get_params()).fit(X, y)
    queries = reducer.split(len(y), np.random.default_rng(0))[1]
    deployed = len(y) / (len(y) - len(queries))
    # The training's model reads the 10 support rows; the default's 10 and
    # a draw of the training queries.
    assert sizes[0] == 10
    assert abs(sizes[1] - deployed * 10) <= 0.5


def test_an_mlp_split_with_fewer_than_2_deciding_queries_is_refused():
    reducer = encoders.AdaptiveReducer()
    # 17 rows hold 3 validation queries, of which 1 would decide, and could
    # never pass the test of one standard error; 18 rows hold 4.
    with pytest.raises(ValueError, match="the validation queries need 4"):
        reducer.split(17, np.random.default_rng(0))
    parts = reducer.split(18, np.random.default_rng(0))
    assert [len(part) for part in parts] == [10, 4, 2, 2]
    assert sorted(np.concatenate(parts)) == list(range(18))


def test_a_modules_split_needs_one_validation_query_and_none_that_decides():
    # A module is compared with no default: 7 rows, 1 validation query.
    module = encoders.AdaptiveReducer(torch.nn.Linear(2, 1))
    parts = module.split(7, np.random.default_rng(0))
    assert [len(part) for part in parts] == [5, 1, 1, 0]


def test_a_network_must_beat_the_default_by_more_than_the_noise():
    rng = np.random.default_rng(0)
    default = rng.gamma(2.0, size=200)
    noise = rng.normal(scale=0.5, size=200)
    # A mean 0.01 lower, well within one standard error of about 0.035.
    assert not _adaptive.improves(
        default + noise - noise.mean() - 0.01, default
    )
    assert _adaptive.improves(default + noise - noise.mean() - 0.1, default)
    # An infinite loss compares the means alone.
    assert _adaptive.improves(default, np.append(default[1:], np.inf))
    assert not _adaptive.improves(np.append(default[1:], np.inf), default)
    assert not _adaptive.improves(None, default)
    # With fewer than 2 queries there is no standard error: the default
    # stays, however much lower the network's loss is.
    assert not _adaptive.improves(np.array([0.0]), np.array([1.0]))
    assert not _adaptive.improves(np.array([]), np.array([]))


def test_a_validation_minimum_in_the_first_steps_is_kept(monkeypatch):
    # The loss falls to step 3, then only rises, and never falls below it.
    losses = [1.0, 0.9, 0.8, 0.5] + [0.6 + 0.01 * k for k in range(200)]
    history, step = _scripted_training(monkeypatch, losses)
    assert step == 3
    assert len(history) == 21
    assert np.isfinite([held for _, held in history]).all()


def test_a_training_that_never_improves_stops_at_the_first_steps_end(
    monkeypatch,
):
    losses = [1.0] + [1.0 + 0.01 * k for k in range(1, 200)]
    history, step = _scripted_training(monkeypatch, losses)
    assert step == 0
    # Steps 0 to 20, each validated.
    assert len(history) == 21
    assert np.isfinite([held for _, held in history]).all()


def test_patience_counts_the_validations_after_the_first_steps(monkeypatch):
    # The minimum at step 20; then 30, 40 and 50 are three validations
    # without a lower loss.
    losses = [1.0 - 0.01 * k for k in range(21)] + [0.9, 0.9, 0.9, 0.9]
    history, step = _scripted_training(monkeypatch, losses)
    assert step == 20
    assert len(history) == 51
    held = np.array([held for _, held in history])
    assert list(np.flatnonzero(np.isfinite(held))) == [*range(21), 30, 40, 50]


def test_a_reducer_still_improving_at_its_last_step_warns(
    model, data, monkeypatch
):
    X, y = _as_images(data[0]), data[1]
    train = encoders._adaptive.train

    def improving(reducer, *args, **kwargs):
        kept, history, _ = train(reducer, *args, **kwargs)
        return kept, history, reducer.n_steps

    monkeypatch.setattr(encoders._adaptive, "train", improving)
    with pytest.warns(lazy.LazyWarning, match="still falling at its last"):
        _pipeline(model, n_steps=2).fit(X, y)


def test_an_unknown_objective_is_refused():
    with pytest.raises(ValueError, match="objective must be one of"):
        encoders.AdaptiveReducer(objective="mae").check()


@pytest.mark.parametrize(
    ("backend", "objective", "expected"),
    [
        ("tabicl", "auto", "crps"),
        ("tabpfn", "auto", "nll"),
        ("tabpfn", "crps", "crps"),
    ],
)
def test_the_validation_loss_at_step_zero_is_lazys_metric_of_the_model(
    monkeypatch, data, backend, objective, expected
):
    # The CRPS is lazy.metrics.crps, and the NLL the mean of -log p, of the
    # model fitted on the support rows reading the validation rows, both
    # mapped by the network at step 0, whose loss is history_'s. The
    # model's differentiable density is the one compared: the fake
    # TabICL's predict is another function.
    model = fakes.install(backend, monkeypatch)(
        n_estimators=2, device="cpu", progress=False, **DIFFERENTIABLE
    )
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: True)
    X, y = _as_images(data[0]), data[1]
    reducer = {"n_steps": 0, "objective": objective, "random_state": 3}
    fitted = _pipeline(model, **reducer).fit(X, y)
    history = fitted[0].history_
    assert list(history.columns) == [
        f"train_{expected}",
        f"validation_{expected}",
    ]
    assert fitted[0].kept_ == "network"
    oracle = _validation_loss(
        model, fitted[0].transform(X), y, reducer, expected
    )
    np.testing.assert_allclose(history.iloc[0, 1], oracle, rtol=1e-10)


@pytest.mark.parametrize(
    ("backend", "objective", "expected"),
    [
        ("tabicl", "auto", "crps"),
        ("tabpfn", "auto", "nll"),
        ("tabpfn", "crps", "crps"),
    ],
)
@pytest.mark.parametrize("method", ["pca", "pls"])
def test_the_defaults_loss_is_of_a_default_fitted_without_the_validation_rows(
    monkeypatch, data, backend, objective, expected, method
):
    # default_loss_ is the CRPS or the NLL of the model's predictions of
    # the validation rows that decide, fitted on the support rows and the
    # training queries, which a kept default's model reads, all mapped by a
    # default fitted on the rows that are not validation queries: "pls"
    # reads no validation query's target.
    model = fakes.install(backend, monkeypatch)(
        n_estimators=2, device="cpu", progress=False, **DIFFERENTIABLE
    )
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: False)
    X = _as_images(data[0])
    # A linear part, which "pls" keeps.
    y = data[1] + np.stack(data[0]["curve"])[:, 2]
    reducer = encoders.AdaptiveReducer(
        n_steps=0, objective=objective, random_state=3
    )
    tab = lazy.Tabularizer(
        {
            "curve": lazy.Source(
                lazy.image.Pixels(size=1, n_channels=6), method=method
            )
        },
        n_columns=3,
        reducer=reducer,
    )
    fitted = lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, y)
    assert fitted[0].kept_ == "default"
    support, queries, choosing, deciding = reducer.split(
        len(y), np.random.default_rng(reducer.random_state)
    )
    fitting = np.setdiff1d(np.arange(len(y)), [*choosing, *deciding])
    # Outside a pipeline, the Tabularizer fits its default alone.
    apart = sklearn_base.clone(tab).fit(X.iloc[fitting], y[fitting])
    columns = apart.transform(X)
    reads = _adaptive.default_context(
        support, queries, len(y), reducer.random_state
    )
    # The CRPS is on the grid of the model fitted on the support rows, on
    # which the network's is.
    grid = sklearn_base.clone(model).fit(columns.iloc[support], y[support]).grid
    oracle = _predicted_loss(model, columns, y, reads, deciding, expected, grid)
    np.testing.assert_allclose(fitted[0].default_loss_, oracle, rtol=1e-10)
    # A default fitted on every row, the validation rows too, is another.
    whole = sklearn_base.clone(tab).fit(X, y)
    assert whole.methods_ == apart.methods_
    assert apart.methods_["items", "curve"][0] == method
    assert not np.allclose(whole.transform(X), apart.transform(X))


@pytest.mark.parametrize("backend", ["tabicl", "causilo-v1.0", "causilo-v1.5"])
@pytest.mark.parametrize("architecture", ["joint", "separate"])
def test_a_trained_networks_best_loss_is_what_predict_scores_on_its_columns(
    monkeypatch, tmp_path, data, backend, architecture
):
    # Each backend's own recipe fits steps on the context: TabICL the
    # powers of its "power" members, and Causilo its columns' order, ties
    # and signs, and its views. A network that has moved is scored by a
    # model whose steps are fitted on its columns, as a fit on them fits
    # them. The fake TabICL's predict runs on the same member views as its
    # pass, and Causilo runs upstream's own code on a random network.
    validations = []
    density = encoders._adaptive.differentiable.density

    def recorded(backend, label, query, context, y_context, **kwargs):
        if not torch.is_grad_enabled():
            validations.append((context.numpy(), query.numpy()))
        return density(backend, label, query, context, y_context, **kwargs)

    monkeypatch.setattr(encoders._adaptive.differentiable, "density", recorded)
    if backend == "tabicl":
        model = fakes.install("tabicl", monkeypatch, from_views=True)(
            n_estimators=4, device="cpu", progress=False
        )
    else:
        version = backend.removeprefix("causilo-")
        fake_causilo.install_random_network(monkeypatch, tmp_path, version)
        model = lazy.LazyModel(
            "causilo", version=version, device="cpu", progress=False
        )
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: True)
    X, y = _as_images(data[0]), data[1]
    reducer = encoders.AdaptiveReducer(
        n_steps=20,
        learning_rate=3e-2,
        validate_first=20,
        patience=None,
        architecture=architecture,
        random_state=3,
        # Every member, as the scenario was written: with one member a
        # step, Causilo 1.5's network finds no better step than the start.
        members_per_step=None,
    )
    fitted = _pipeline(model, **reducer.get_params()).fit(X, y)
    tab = fitted[0]
    assert tab.kept_ == "network" and tab.best_step_ > 0
    if backend == "tabicl":
        regressor = fitted[-1].handles_[0].regressors[0]
        assert list(regressor.ensemble_generator_.ensemble_configs_) == [
            "none",
            "power",
        ]
    support, _, choosing, deciding = reducer.split(
        len(y), np.random.default_rng(reducer.random_state)
    )
    # The columns that the best step's validation read: its context, then
    # the validation queries, those that choose first. Every step is
    # validated, so the k-th validation is step k's.
    context, queries = validations[tab.best_step_]
    columns = tab.transform(X).to_numpy(copy=True)
    held = np.concatenate([choosing, deciding])
    # transform maps them again, by numpy: to float rounding.
    np.testing.assert_allclose(context, columns[support], rtol=0, atol=1e-12)
    np.testing.assert_allclose(queries, columns[held], rtol=0, atol=1e-12)
    # The oracle reads the bits the pass read: Causilo 1.5 orders the
    # columns by the bytes of their first values, so a context that differs
    # by a unit in the last place may order them otherwise.
    columns[support], columns[held] = context, queries
    oracle = _predicted_loss(
        model, pd.DataFrame(columns), y, support, choosing, "crps"
    )
    # Float rounding: 1e-9 of the loss here. TabICL's powers left as they
    # were fitted at step 0 are 0.2% to 0.3% too low.
    np.testing.assert_allclose(
        tab.history_["validation_crps"].iloc[tab.best_step_], oracle, rtol=1e-6
    )


def _predicted_loss(model, columns, y, support, held, objective, grid=None):
    """The loss of the model's predictions of some rows, fitted on others.

    Args:
        model: The pipeline's model, unfitted.
        columns: The features of every row, as the model reads them.
        y: The targets of the rows.
        support: The rows the model is fitted on.
        held: The rows it predicts.
        objective: ``"crps"`` or ``"nll"``.
        grid: The grid of the CRPS; ``None`` for the fitted model's.

    Returns:
        The mean loss, of the model's predicted distributions.
    """
    alone = sklearn_base.clone(model).fit(columns.iloc[support], y[support])
    distribution = alone.predict_distribution(columns.iloc[held])
    if objective == "crps":
        grid = alone.grid if grid is None else grid
        return lazy.metrics.crps(y[held], grid, distribution.on_grid(grid))
    return -np.log(np.diagonal(distribution.pdf(y[held]))).mean()


def _validation_loss(model, columns, y, reducer, objective):
    """The loss of the validation rows that choose, given the support.

    Args:
        model: The pipeline's model, unfitted: a backend or a LazyModel.
        columns: The features of every row, as the model reads them.
        y: The targets of the rows.
        reducer: The settings of the ``AdaptiveReducer``, which split the
            rows; every validation row chooses the step of a module.
        objective: ``"crps"`` or ``"nll"``.

    Returns:
        The mean loss, of the model's differentiable density.
    """
    settings = encoders.AdaptiveReducer(**reducer)
    support, _, held, deciding = settings.split(
        len(y), np.random.default_rng(settings.random_state)
    )
    if _adaptive.is_module(settings.network):
        held = np.sort(np.concatenate([held, deciding]))
    columns = np.asarray(columns, dtype=np.float64)
    alone = sklearn_base.clone(model).fit(columns[support], y[support])
    # A LazyModel's backend holds the pass.
    alone = getattr(alone, "estimator_", alone)
    with torch.no_grad():
        density = alone._differentiable_density(
            torch.tensor(columns[held]),
            torch.tensor(columns[support]),
            y[support],
            context_moves=True,
        )
        if objective == "crps":
            return lazy.metrics.crps(
                y[held], alone.grid, density.on_grid(alone.grid).numpy()
            )
        return -density.log_prob(y[held]).mean().item()


@pytest.mark.parametrize("network", ["mlp", "module"])
def test_a_kept_table_is_read_by_the_model_beside_the_network_in_training(
    model, data, beaten, network
):
    X, y = _as_images(data[0]), data[1]
    X = X.assign(count=np.arange(len(X)) % 7)
    # The CRPS is finite for every query, where the NLL can be infinite.
    settings = {"n_steps": 0, "random_state": 3, "objective": "crps"}
    # The module reads the six standardized columns and the mask alone.
    if network == "module":
        settings["network"] = torch.nn.Linear(7, 3).double()
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=3,
        table="keep",
        reducer=encoders.AdaptiveReducer(**settings),
        statistics=False,
    )
    fitted = lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, y)
    out = fitted[0].transform(X)
    assert out.shape[1] == 5
    pd.testing.assert_frame_equal(
        out.iloc[:, 3:], X[["number", "count"]].add_prefix("remainder__")
    )
    assert fitted[0].sources_[3:] == [
        ("table", "number"),
        ("table", "count"),
    ]
    # The model in training read the table: its loss at step 0 is that of
    # the model on the five columns.
    oracle = _validation_loss(model, out, y, settings, "crps")
    assert np.isfinite(oracle)
    np.testing.assert_allclose(
        fitted[0].history_.iloc[0, 1], oracle, rtol=1e-10
    )


@pytest.mark.filterwarnings("ignore:the reducer's validation:lazy.LazyWarning")
@pytest.mark.parametrize("network", ["mlp", "module"])
def test_a_table_source_of_no_budget_trains_as_a_kept_table(
    model, data, network
):
    X, y = _as_images(data[0]), data[1]
    X = X.assign(count=np.arange(len(X)) % 7)
    settings = {"n_steps": 2, "random_state": 3, "objective": "crps"}

    def fitted(**budget):
        """The pipeline fitted with a fresh network, and this budget."""
        if network == "module":
            torch.manual_seed(0)
            settings["network"] = torch.nn.Linear(7, 3).double()
        tab = lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=6)},
            reducer=encoders.AdaptiveReducer(**settings),
            statistics=False,
            **budget,
        )
        return lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, y)

    kept = fitted(n_columns=3, table="keep")
    passed = fitted(n_columns=3, table=lazy.Source(columns=None))
    pd.testing.assert_frame_equal(passed[0].history_, kept[0].history_)
    pd.testing.assert_frame_equal(passed[0].transform(X), kept[0].transform(X))
    if network == "module":
        # The module's 3 columns do not fit in 2.
        with pytest.raises(
            ValueError, match="3 columns, more than n_columns=2"
        ):
            fitted(n_columns=2, table=lazy.Source(columns=None))


def test_a_pickle_from_before_table_reduces_the_table_and_explains(model, data):
    X, y = _as_images(data[0]), data[1]
    fitted = _pipeline(model, n_steps=1).fit(X, y)
    expected = fitted[0].transform(X)
    # A pickle of a Tabularizer that had no table parameter.
    state = fitted[0].__getstate__()
    del state["table"]
    old = tabularizer.Tabularizer.__new__(tabularizer.Tabularizer)
    old.__setstate__(state)
    fitted.steps[0] = (fitted.steps[0][0], old)
    fitted = pickle.loads(pickle.dumps(fitted))
    assert fitted[0].get_params()["table"] == "reduce"
    assert sklearn_base.clone(fitted[0]).table == "reduce"
    assert "Tabularizer" in repr(fitted[0])
    pd.testing.assert_frame_equal(fitted[0].transform(X), expected)
    explanation = interp.explain(
        fitted, X[:3], y[:3], X[:40], y[:40], method="shapley", exact=True
    )
    assert explanation.feature_names == ("curve", "number")


@pytest.mark.parametrize("table", ["keep", lazy.Source(columns=None)])
def test_a_table_passing_whole_beside_a_network_must_be_numeric(data, table):
    # Only a table that passes by columns=None goes beside the network; one
    # that a selection covers is read by it (above).
    X = _as_images(data[0]).assign(kind=pd.Categorical(["a", "b"] * 60))
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=3,
        table=table,
        reducer="mlp",
        statistics=False,
    )
    with pytest.raises(
        ValueError,
        match=re.escape(f"table={table!r}, whose table passes whole beside")
        + r" the network.*these are not: \['k",
    ):
        tab.fit(X, data[1])
    # A fixed reducer passes the category for the model to read.
    assert (
        tab.set_params(reducer="pca")
        .fit_transform(X, data[1])["remainder__kind"]
        .equals(X["kind"].rename("remainder__kind"))
    )


def test_a_quantile_model_whose_queries_leave_its_support_still_learns(
    monkeypatch, data
):
    # A query beyond a quantile model's tails has an infinite NLL, which
    # stops every step's update; its CRPS is finite.
    model = fakes.install("tabicl", monkeypatch)(
        n_estimators=2, device="cpu", progress=False, **DIFFERENTIABLE
    )
    X, y = _as_images(data[0]), data[1].copy()
    y[::7] += 50.0
    fitted = _pipeline(model, n_steps=20, validate_every=1, patience=None).fit(
        X, y
    )
    history = fitted[0].history_
    assert np.isfinite(history.to_numpy()).all()
    assert history["train_crps"].iloc[-1] < history["train_crps"].iloc[0]


@pytest.mark.parametrize("reads", [True, False])
def test_a_missing_item_trains_as_predict_reads_it_if_the_model_can(
    model, data, monkeypatch, reads
):
    # A model whose pass reads NaN trains on the columns predict gives a
    # row that lacks an item; another reads them as 0, their mean.
    monkeypatch.setattr(
        lazy.models.TabPFNBarDistribution, "differentiable_missing", reads
    )
    X, _ = _two_items(data)
    X.loc[[4, 11, 30], "right"] = None
    queries = []
    density = encoders._adaptive.differentiable.density

    def recorded(backend, label, query, context, y_context, **kwargs):
        queries.append(query.detach().numpy().copy())
        return density(backend, label, query, context, y_context, **kwargs)

    monkeypatch.setattr(encoders._adaptive.differentiable, "density", recorded)
    pixels = lazy.image.Pixels(size=1, n_channels=3)
    tab = lazy.Tabularizer(
        {"left": pixels, "right": pixels},
        n_columns=4,
        reducer=encoders.AdaptiveReducer(n_steps=3, validate_every=1),
    )
    lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, data[1])
    assert np.isnan(np.concatenate(queries)).any() == reads


def test_a_pickle_of_the_former_residual_network_transforms_as_it_did(data):
    X, X_test = _as_images(data[0]), _as_images(data[2])
    # The state of a Tabularizer trained before the networks of full width:
    # its principal components, plus a residual MLP that reads the
    # standardized sources and the mask; its reducer lacks the settings
    # added since.
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=3,
        table="reduce",
        statistics=False,
    ).fit(X)
    rng = np.random.default_rng(0)
    network = {
        "components": tab.components_.copy(),
        "hidden_weight": rng.normal(size=(4, 8)),
        "hidden_bias": rng.normal(size=4),
        "output_weight": rng.normal(size=(3, 4)),
        "output_bias": rng.normal(size=3),
    }
    state = tab.__getstate__()
    reducer = encoders.AdaptiveReducer()
    for name in _adaptive.LATER_SETTINGS:
        delattr(reducer, name)
    state["reducer"] = reducer
    state["_map"] = dataclasses.replace(
        tab._map, network=network, kinds=("mlp", "mlp")
    )
    state["history_"] = pd.DataFrame(
        {"train_nll": [1.0], "validation_nll": [1.0]}
    )
    state["best_step_"] = 0
    old = tabularizer.Tabularizer.__new__(tabularizer.Tabularizer)
    old.__setstate__(state)
    old = pickle.loads(pickle.dumps(old))
    # h + B tanh(A x + a) + b, x the standardized sources and the mask.
    standardized = np.column_stack(
        [
            (np.stack([c.ravel() for c in X_test["curve"]]) - tab.mean_)
            / tab.scale_,
            (X_test["number"] - tab.remainder_mean_) / tab.remainder_scale_,
            np.ones(len(X_test)),
        ]
    )
    hidden = np.tanh(
        standardized @ network["hidden_weight"].T + network["hidden_bias"]
    )
    expected = (
        tab.transform(X_test).to_numpy()
        + hidden @ network["output_weight"].T
        + network["output_bias"]
    )
    out = old.transform(X_test)
    np.testing.assert_allclose(out, expected, rtol=1e-12)
    assert list(out.columns) == ["curve__z0", "curve__z1", "table__z0"]
    assert old.kept_ == "network" and np.isnan(old.default_loss_)
    assert old.mixes_columns
    assert old.methods_["items", "curve"] == ("mlp", 2)
    # The reducer gets the settings added since, at their defaults.
    assert old.reducer.architecture == "separate"
    assert old.reducer.weight_decay is None


def test_classifier_objectives_and_stratified_split():
    cls_nominal = standins.SoftKNNStandIn(n_estimators=1)
    cls_nominal.task_ = "classification"
    cls_nominal.ordered_ = False
    assert encoders.AdaptiveReducer().objective_for(cls_nominal) == "log_loss"
    assert (
        encoders.AdaptiveReducer(objective="brier").objective_for(cls_nominal)
        == "brier"
    )
    with pytest.raises(ValueError, match="needs ordered classes"):
        encoders.AdaptiveReducer(objective="rps").objective_for(cls_nominal)
    with pytest.raises(ValueError, match="for regression"):
        encoders.AdaptiveReducer(objective="nll").objective_for(cls_nominal)

    cls_ordered = standins.SoftKNNStandIn(n_estimators=1)
    cls_ordered.task_ = "classification"
    cls_ordered.ordered_ = True
    assert (
        encoders.AdaptiveReducer(objective="rps").objective_for(cls_ordered)
        == "rps"
    )

    reg = standins.HistogramStandIn(n_estimators=1)
    reg.task_ = "regression"
    reg.native_output = "quantiles"
    with pytest.raises(ValueError, match="for classifiers"):
        encoders.AdaptiveReducer(objective="log_loss").objective_for(reg)

    # Stratified split keeps every class in support, including singletons.
    codes = np.array([0] * 30 + [1] * 29 + [2])
    reducer = encoders.AdaptiveReducer(
        validation_fraction=0.2, query_fraction=0.2
    )
    support, queries, choosing, deciding = reducer.split(
        len(codes), np.random.default_rng(7), stratify=codes
    )
    assert set(np.unique(codes[support])) == {0, 1, 2}
    singleton = int(np.flatnonzero(codes == 2)[0])
    assert singleton in support
    assert singleton not in queries
    assert singleton not in choosing
    assert singleton not in deciding
    all_parts = np.concatenate([support, queries, choosing, deciding])
    assert len(all_parts) == len(np.unique(all_parts)) == len(codes)

    with pytest.raises(ValueError, match="at least one support row per class"):
        encoders.AdaptiveReducer(support_size=2).split(
            len(codes), np.random.default_rng(0), stratify=codes
        )


@pytest.mark.parametrize(
    ("objective", "ordered"),
    [("log_loss", False), ("brier", False), ("rps", True)],
)
def test_classifier_validation_and_default_loss_oracles(
    monkeypatch, data, objective, ordered
):
    monkeypatch.setitem(registry.ESTIMATORS, "tabpfn", standins.SoftKNNStandIn)
    X_raw, cont_y = _as_images(data[0]), data[1]
    bins = np.quantile(cont_y, [1 / 3, 2 / 3])
    labels = np.array(["lo", "mid", "hi"])[np.searchsorted(bins, cont_y)]
    y_cls = (
        pd.Categorical(labels, categories=["lo", "mid", "hi"], ordered=ordered)
        if ordered
        else labels
    )
    model = lazy.LazyClassifier(
        "tabpfn",
        n_estimators=2,
        class_prior={"lo": 0.6, "mid": 0.25, "hi": 0.15},
        progress=False,
    )
    # Force kept = "network" for validation loss oracle, then kept = "default".
    monkeypatch.setattr(_adaptive, "improves", lambda losses, floor: True)
    reducer = encoders.AdaptiveReducer(
        n_steps=0, objective=objective, random_state=3
    )
    fitted = _pipeline(model, **reducer.get_params()).fit(X_raw, y_cls)
    history = fitted[0].history_
    assert list(history.columns) == [
        f"train_{objective}",
        f"validation_{objective}",
    ]
    stratify = _inputs.encode_classes(y_cls, len(y_cls)).codes
    support, queries, choosing, deciding = reducer.split(
        len(y_cls),
        np.random.default_rng(reducer.random_state),
        stratify=stratify,
    )
    cols = fitted[0].transform(X_raw)
    alone = sklearn_base.clone(model).fit(cols.iloc[support], y_cls[support])
    oracle_val = _adaptive.scored(
        alone.predict_distribution(cols.iloc[choosing]),
        y_cls[choosing],
        objective,
        None,
    ).mean()
    np.testing.assert_allclose(history.iloc[0, 1], oracle_val, rtol=1e-10)

    fitting = np.setdiff1d(np.arange(len(y_cls)), [*choosing, *deciding])
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=3,
        reducer=reducer,
        table="reduce",
        statistics=False,
    )
    apart = sklearn_base.clone(tab).fit(X_raw.iloc[fitting], y_cls[fitting])
    default_cols = apart.transform(X_raw)
    reads = _adaptive.default_context(
        support, queries, len(y_cls), reducer.random_state
    )
    scorer = sklearn_base.clone(model).fit(
        default_cols.iloc[reads], y_cls[reads]
    )
    oracle_default = _adaptive.scored(
        scorer.predict_distribution(default_cols.iloc[deciding]),
        y_cls[deciding],
        objective,
        None,
    ).mean()
    np.testing.assert_allclose(
        fitted[0].default_loss_, oracle_default, rtol=1e-10
    )


def test_classifier_network_beats_default_and_handles_integer_and_module(
    monkeypatch,
):
    rng = np.random.default_rng(11)
    n = 240
    curves = rng.normal(size=(n, 10))
    direction = rng.normal(size=10)
    proj = curves @ (direction / np.linalg.norm(direction))
    y_int = np.where(proj > 0.45, 2, np.where(proj < -0.45, 0, 1))
    X = pd.DataFrame(
        {
            "curve": [c.reshape(1, 1, 10) for c in curves],
            "noise": rng.normal(size=n),
        }
    )
    monkeypatch.setitem(registry.ESTIMATORS, "tabpfn", standins.SoftKNNStandIn)
    clf = lazy.LazyClassifier("tabpfn", n_estimators=2, progress=False)
    piped = lazy.make_pipeline(
        lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=10)},
            n_columns=3,
            reducer=encoders.AdaptiveReducer(
                hidden=8,
                n_steps=25,
                learning_rate=5e-2,
                validate_first=25,
                patience=None,
                architecture="joint",
                random_state=2,
            ),
            table="reduce",
            statistics=False,
        ),
        clf,
    ).fit(X, y_int)
    tab = fitted_tab = piped[0]
    assert fitted_tab.kept_ == "network"
    assert fitted_tab.best_step_ > 0
    assert fitted_tab.history_["validation_log_loss"].iloc[tab.best_step_] < (
        fitted_tab.default_loss_
    )
    assert piped[-1].n_context_ == len(tab.context_rows_)
    assert piped.predict_proba(X.iloc[:5]).shape == (5, 3)

    # Custom torch.nn.Module reducer.
    net = torch.nn.Linear(12, 2)
    mod_pipe = lazy.make_pipeline(
        lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=10)},
            n_columns=2,
            reducer=encoders.AdaptiveReducer(
                network=net, n_steps=4, validate_first=4, random_state=0
            ),
            table="reduce",
            statistics=False,
        ),
        standins.SoftKNNStandIn(
            n_estimators=2, task="classification", progress=False
        ),
    ).fit(X[:80], y_int[:80])
    assert mod_pipe[0].kept_ == "network"


def test_classifier_adaptive_reducer_smoke_on_tiny_tabicl(
    data, monkeypatch, tmp_path
):
    tiny_classifiers.install_tabicl(monkeypatch, tmp_path)
    X_raw, cont_y = _as_images(data[0].iloc[:50]), data[1][:50]
    y_int = (cont_y > np.median(cont_y)).astype(int)
    piped = _pipeline(
        lazy.LazyClassifier(
            "tabicl", n_estimators=2, device="cpu", progress=False
        ),
        n_steps=2,
        validate_first=2,
        random_state=0,
    ).fit(X_raw, y_int)
    assert list(piped[0].history_.columns) == [
        "train_log_loss",
        "validation_log_loss",
    ]
    assert np.isfinite(piped[0].history_["validation_log_loss"]).all()
