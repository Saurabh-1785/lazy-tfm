# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The Tabularizer's sources: lazy.Source, its methods and its budgets."""

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import linalg
from scipy import stats

import lazy
from lazy.encoders import tabularizer

N_ROWS = 60

ITEMS = {"curve": "time_statistics", "notes": "text_hashing"}


@pytest.fixture(name="data")
def _data():
    """A table of items, six numbers and a category, and a target.

    The target follows the number ``x2`` and the category's value ``c``.
    """
    rng = np.random.default_rng(0)
    words = ["lazy", "model", "frozen", "context"]
    X = pd.DataFrame(
        {f"x{i}": rng.normal(size=N_ROWS) * (i + 1) for i in range(6)}
        | {
            "kind": pd.Categorical(rng.choice(list("abcde"), size=N_ROWS)),
            "curve": [rng.normal(size=30).cumsum() for _ in range(N_ROWS)],
            "notes": [
                " ".join(rng.choice(words, size=3)) for _ in range(N_ROWS)
            ],
        }
    )
    y = (
        X["x2"].to_numpy()
        + 4.0 * (X["kind"] == "c").to_numpy()
        + 0.3 * rng.normal(size=N_ROWS)
    )
    return X, y


def _numeric(data):
    """``data`` without its category, for the gradient pass."""
    X, y = data
    return X.drop(columns="kind"), y


@pytest.mark.parametrize(
    ("shortcut", "source"),
    [
        ("reduce", lazy.Source()),
        ("keep", lazy.Source(columns=None)),
        *(
            (method, lazy.Source(method=method))
            for method in ("pca", "pls", "random", "corr", "qr", "leverage")
        ),
    ],
)
def test_each_shortcut_of_table_is_the_source_it_names(data, shortcut, source):
    X, y = data
    options = {"n_columns": 10, "random_state": 2}
    by_name = lazy.Tabularizer(ITEMS, table=shortcut, **options)
    by_source = lazy.Tabularizer(ITEMS, table=source, **options)
    pd.testing.assert_frame_equal(
        by_name.fit_transform(X, y), by_source.fit_transform(X, y)
    )
    assert by_name.methods_ == by_source.methods_


def test_pca_named_for_the_table_is_the_default_bit_for_bit(data):
    X, y = data
    default = lazy.Tabularizer(ITEMS, n_columns=10).fit_transform(X, y)
    named = lazy.Tabularizer(ITEMS, n_columns=10, table="pca")
    pd.testing.assert_frame_equal(named.fit_transform(X, y), default)


@pytest.mark.parametrize("reducer", ["pls", "random"])
def test_reducer_is_the_method_of_every_source_that_sets_none(data, reducer):
    X, y = data
    tab = lazy.Tabularizer(
        ITEMS, n_columns=10, reducer=reducer, table="pca", random_state=2
    ).fit(X, y)
    methods = {method for method, _ in tab.methods_.values()}
    assert methods == {reducer, "pca"}
    assert tab.methods_["table", None][0] == "pca"
    assert "table__pc0" in tab.get_feature_names_out()


@pytest.mark.parametrize("method", ["pls", "random"])
def test_a_sources_own_projection_is_what_the_reducer_gives_it(data, method):
    X, y = data
    options = {"n_columns": 10, "random_state": 2}
    # A budget of its own, so that the table's columns do not depend on
    # how the others rank theirs.
    alone = lazy.Tabularizer(
        ITEMS, reducer=method, table=lazy.Source(columns=3), **options
    ).fit_transform(X, y)
    mixed = lazy.Tabularizer(
        ITEMS, table=lazy.Source(method=method, columns=3), **options
    ).fit_transform(X, y)
    table = [name for name in alone.columns if name.startswith("table__")]
    assert table
    pd.testing.assert_frame_equal(mixed[table], alone[table])


def test_corr_keeps_the_columns_that_go_with_the_target_raw(data):
    X, y = data
    tab = lazy.Tabularizer(
        ITEMS, n_columns=6, table=lazy.Source(method="corr", columns=2)
    )
    out = tab.fit_transform(X, y)
    # The number and the category that the target follows, as given.
    assert tab.selected_["table", None] == ["remainder__x2", "remainder__kind"]
    assert list(out.columns[-2:]) == ["remainder__x2", "remainder__kind"]
    pd.testing.assert_series_equal(
        out["remainder__kind"], X["kind"].rename("remainder__kind")
    )
    np.testing.assert_array_equal(out["remainder__x2"], X["x2"])
    assert tab.sources_[-2:] == [("table", "x2"), ("table", "kind")]


def test_corr_ranks_numbers_by_spearman_and_categories_by_the_ratio():
    rng = np.random.default_rng(1)
    y = rng.normal(size=50)
    numbers = rng.normal(size=(50, 3))
    numbers[:, 1] += y
    kinds = (y > 0).astype(float)
    # The category, of two values, as two columns read as numbers.
    source = np.column_stack([numbers, kinds, 1 - kinds])
    owners = np.array([0, 1, 2, 3, 3])
    scores = tabularizer._association(source, owners, {3}, y, 4)
    expected = [abs(stats.spearmanr(column, y)[0]) for column in numbers.T]
    np.testing.assert_allclose(scores[:3], expected, rtol=1e-12)
    # The correlation ratio of two values is their absolute Spearman.
    np.testing.assert_allclose(
        scores[3], abs(stats.spearmanr(kinds, y)[0]), rtol=1e-12
    )


@pytest.mark.parametrize("method", ["qr", "leverage"])
def test_qr_and_leverage_choose_as_a_direct_computation_does(data, method):
    X, y = _numeric(data)
    tab = lazy.Tabularizer(
        ITEMS, n_columns=8, table=lazy.Source(method=method, columns=3)
    ).fit(X, y)
    table = X.drop(columns=list(ITEMS)).to_numpy()
    standardized = (table - table.mean(axis=0)) / table.std(axis=0)
    if method == "qr":
        _, pivots = linalg.qr(standardized, mode="r", pivoting=True)
        expected = pivots[:3]
    else:
        _, _, vt = linalg.svd(standardized, full_matrices=False)
        expected = np.argsort(-(vt[:3] ** 2).sum(axis=0), kind="stable")[:3]
    names = list(X.drop(columns=list(ITEMS)).columns)
    assert tab.selected_["table", None] == [
        f"remainder__{names[k]}" for k in expected
    ]


def test_corr_selects_the_columns_of_an_embedding_too(data):
    X, y = data
    curve = lazy.time.Statistics().fit_transform(X["curve"])
    tab = lazy.Tabularizer(
        {"curve": lazy.Source("time_statistics", method="corr", columns=3)},
        n_columns=5,
        remainder="drop",
    )
    out = tab.fit_transform(X, y)
    scores = np.nan_to_num(
        [abs(stats.spearmanr(column, y)[0]) for column in curve.T]
    )
    chosen = np.argsort(-scores, kind="stable")[:3]
    names = tab.embedding_names_["curve"]
    assert tab.selected_["items", "curve"] == [names[k] for k in chosen]
    # Raw, in the embedding's order.
    np.testing.assert_array_equal(out.to_numpy(), curve[:, np.sort(chosen)])
    assert tab.sources_ == [("items", "curve")] * 3


@pytest.mark.parametrize("method", ["corr", "qr", "leverage"])
def test_a_selection_keeps_as_many_columns_as_pca_keeps_components(
    data, method
):
    X, y = data
    pca = lazy.Tabularizer(ITEMS, n_columns=10).fit(X, y)
    selected = lazy.Tabularizer(ITEMS, n_columns=10, table=method).fit(X, y)
    assert selected.methods_ == {
        **pca.methods_,
        ("table", None): (method, pca.methods_["table", None][1]),
    }
    assert len(selected.selected_["table", None]) == len(
        selected.get_feature_names_out()
    ) - len(selected.components_)


@pytest.mark.parametrize("method", ["corr", "qr", "leverage"])
def test_a_selection_whose_share_covers_it_passes_and_returns_the_rest(
    data, method
):
    X, y = data
    # The table's 7 columns, read as 11, take a share of more than 7 of 30.
    selected = lazy.Tabularizer(ITEMS, n_columns=30, table=method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        out = selected.fit_transform(X, y)
        # The items then share what the table's 7 columns leave.
        kept = lazy.Tabularizer(ITEMS, n_columns=23, table="keep")
        expected = kept.fit_transform(X, y)
    assert (
        lazy.Tabularizer(ITEMS, n_columns=30)
        .fit(X, y)
        .methods_["table", None][1]
        > 7
    )
    pd.testing.assert_frame_equal(out, expected)
    assert selected.methods_["table", None] == ("pass", 7)
    assert selected.selected_ == {}


def test_shares_return_until_no_selection_covers_its_columns():
    # Source 0 is selected and passes 2 columns whole, as a table that
    # reads 4; its share of 3 covers it at once. Source 1 is selected too,
    # of 3 columns: its share is 2 until source 0 returns a column.
    values = {
        0: np.array([0.5, 0.4, 0.3, 0.05]),
        1: np.array([0.4, 0.2, 0.085]),
        2: np.array([0.3, 0.1, 0.09, 0.08, 0.07, 0.06]),
    }
    pooled, target, whole, (kept, _, owners, _) = tabularizer._allocated(
        [0, 1, 2],
        values,
        [4, 3, 6],
        [0, 1, 2],
        {},
        8,
        [2, 3, 6],
        ["corr", "qr", "pca"],
    )
    assert whole == [0, 1]
    assert (pooled, target) == ([2], 3)
    # The last source shares the 3 columns that the others leave.
    np.testing.assert_array_equal(np.array(owners)[kept], [2, 2, 2])


def test_a_selection_with_a_budget_of_its_own_keeps_that_many(data):
    X, y = data
    tab = lazy.Tabularizer(
        {"curve": lazy.Source("time_statistics", "leverage", columns=4)},
        n_columns=6,
    ).fit(X, y)
    assert tab.methods_["items", "curve"] == ("leverage", 4)
    assert len(tab.selected_["items", "curve"]) == 4


def test_corr_without_targets_falls_back_to_pca_and_says_so(data):
    X, _ = data
    tab = lazy.Tabularizer(ITEMS, n_columns=10, table="corr")
    with pytest.warns(
        lazy.LazyWarning,
        match=r"method 'corr' of \['table'\] reads the targets, which fit was"
        r" not given, so those sources are reduced by 'pca' instead",
    ):
        out = tab.fit_transform(X)
    expected = lazy.Tabularizer(ITEMS, n_columns=10).fit_transform(X)
    pd.testing.assert_frame_equal(out, expected)
    assert tab.methods_["table", None][0] == "pca"


def test_corr_refuses_targets_that_are_not_finite(data):
    X, y = data
    y = y.copy()
    y[3] = np.nan
    tab = lazy.Tabularizer(ITEMS, n_columns=10, table="corr")
    with pytest.raises(ValueError, match="method 'corr' needs the targets"):
        tab.fit(X, y)


def test_a_sources_weight_replaces_its_entry_of_weights(data):
    X, y = data
    expected = lazy.Tabularizer(
        ITEMS, n_columns=8, weights=[3.0, 1.0, 0.5]
    ).fit_transform(X, y)
    columns = {**ITEMS, "curve": lazy.Source("time_statistics", weight=3.0)}
    tab = lazy.Tabularizer(
        columns,
        n_columns=8,
        weights=[1.0, 1.0, 1.0],
        table=lazy.Source(weight=0.5),
    )
    pd.testing.assert_frame_equal(tab.fit_transform(X, y), expected)
    # A weight of 0 ranks a source's components after every other's.
    columns["curve"] = lazy.Source("time_statistics", weight=0.0)
    tab.set_params(columns=columns).fit(X, y)
    assert ("items", "curve") not in {
        key for key, (_, k) in tab.methods_.items() if k
    }


@pytest.mark.parametrize("method", ["corr", "qr", "leverage"])
def test_the_gradient_pass_of_selected_sources_is_transform(data, method):
    torch = pytest.importorskip("torch")
    X, y = _numeric(data)
    tab = lazy.Tabularizer(
        {**ITEMS, "curve": lazy.Source("time_statistics", method)},
        n_columns=9,
        table=method,
    ).fit(X, y)
    assert set(tab.selected_) == {("items", "curve"), ("table", None)}
    leaves, through, _ = tab._leaves(X, X, False, "t")
    forward = tab._forward_leaves(
        [torch.as_tensor(leaf.queries) for leaf in leaves], through
    )
    np.testing.assert_allclose(
        forward.detach().numpy(),
        tab.transform(X).to_numpy(dtype=float),
        rtol=1e-12,
    )


def test_a_fit_from_before_sources_has_its_methods_and_transforms_alike(data):
    X, y = data
    for params in (
        {"n_columns": 8},
        {"n_columns": 8, "reducer": "random", "table": "keep"},
        {"n_columns": None},
    ):
        tab = lazy.Tabularizer(ITEMS, random_state=2, **params).fit(X, y)
        expected, methods = tab.transform(X), tab.methods_
        # A pickle of a fit without the fields that Sources added.
        state = pickle.loads(pickle.dumps(tab)).__getstate__()
        old = vars(state["_map"])
        for name in ("kinds", "raw_columns", "table_positions"):
            old.pop(name, None)
        if "prefix" in old:
            old["prefix"] = "rp" if params.get("reducer") else "pc"
        restored = pickle.loads(pickle.dumps(state["_map"]))
        state["_map"] = restored
        again = tabularizer.Tabularizer.__new__(tabularizer.Tabularizer)
        again.__setstate__(state)
        pd.testing.assert_frame_equal(again.transform(X), expected)
        assert again.methods_ == methods
        assert again.selected_ == {}
