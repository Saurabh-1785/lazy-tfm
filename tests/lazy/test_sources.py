# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The Tabularizer's sources: lazy.Source, its methods and its budgets."""

import pickle
import re
import warnings

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy import linalg
from scipy import stats
from sklearn import base as sklearn_base
from sklearn import preprocessing

import lazy
from lazy import _steps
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


def test_pca_named_for_the_table_is_reduce_by_pca_bit_for_bit(data):
    X, y = data
    reduced = lazy.Tabularizer(ITEMS, n_columns=10, table="reduce")
    named = lazy.Tabularizer(ITEMS, n_columns=10, table="pca")
    pd.testing.assert_frame_equal(
        named.fit_transform(X, y), reduced.fit_transform(X, y)
    )


@pytest.mark.parametrize("reducer", ["pls", "random"])
def test_reducer_is_the_method_of_every_source_that_sets_none(data, reducer):
    X, y = data
    # A target that the curve predicts, so that "pls" keeps a column of one
    # of its sources and does not fall back to "pca".
    y = y + 3 * np.array([curve.mean() for curve in X["curve"]])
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


def test_corr_scores_numbers_and_categories_by_the_log_p_values_of_scipy():
    rng = np.random.default_rng(1)
    n_rows = 50
    # Rounded, so that the targets and the numbers have ties.
    y = np.round(rng.normal(size=n_rows), 1)
    numbers = np.round(rng.normal(size=(n_rows, 3)), 1)
    numbers[:, 1] += y
    kinds = np.digitize(y + rng.normal(size=n_rows), [-0.5, 0.5])
    # The category, of three values, as three columns read as numbers.
    onehot = (kinds[:, None] == np.arange(3)).astype(float)
    source = np.column_stack([numbers, onehot])
    owners = np.array([0, 1, 2, 3, 3, 3])
    log_p = tabularizer._association(
        source, owners, {3}, y, 4, np.ones(6, dtype=bool)
    )
    expected = [
        np.log(stats.spearmanr(column, y).pvalue) for column in numbers.T
    ]
    expected.append(
        np.log(stats.kruskal(*(y[kinds == k] for k in range(3))).pvalue)
    )
    np.testing.assert_allclose(log_p, expected, rtol=1e-12)


def test_corr_ranks_numbers_whose_p_values_underflow_by_their_log_p():
    rng = np.random.default_rng(6)
    y = rng.normal(size=2000)
    noise = rng.normal(size=2000)
    numbers = np.column_stack([y + 0.5 * noise, y + 0.1 * noise, -y])
    # Spearman's p-value of each is 0 in float64; their log p-values are
    # finite but the last, of rho = -1, and keep their order.
    assert all(stats.spearmanr(column, y).pvalue == 0 for column in numbers.T)
    log_p = tabularizer._association(
        numbers, np.arange(3), set(), y, 3, np.ones(3, dtype=bool)
    )
    assert np.isfinite(log_p[:2]).all()
    assert log_p[0] > log_p[1] > log_p[2] == -np.inf
    assert tabularizer._selection(
        "corr", numbers, np.arange(3), set(), 3, y, 3, np.ones(3, dtype=bool)
    ) == [2, 1, 0]


@pytest.mark.parametrize("seed", range(3))
def test_the_log_tails_match_an_arbitrary_precision_computation(seed):
    mpmath = pytest.importorskip("mpmath")
    mpmath.mp.dps = 50
    rng = np.random.default_rng(seed)
    for _ in range(40):
        # Spread so that most of the draws fall where scipy underflows.
        dof = int(rng.integers(1, 20_000))
        rho_squared = float(rng.uniform() ** 0.3)
        exact = mpmath.log(
            mpmath.betainc(
                dof / 2, 0.5, 0, 1 - mpmath.mpf(rho_squared), regularized=True
            )
        )
        np.testing.assert_allclose(
            tabularizer._log_t_tail(rho_squared, dof), float(exact), rtol=1e-12
        )
        dof = int(rng.integers(1, 3000))
        statistic = float(rng.uniform(0, 20_000))
        exact = mpmath.log(
            mpmath.gammainc(
                dof / 2, statistic / 2, mpmath.inf, regularized=True
            )
        )
        np.testing.assert_allclose(
            tabularizer._log_chi2_tail(statistic, dof),
            float(exact),
            rtol=1e-12,
            atol=1e-12,
        )


def test_a_category_of_two_values_takes_its_0_1_columns_statistic():
    # H is (n - 1) rho squared, its p-value under chi-squared of 1 degree
    # of freedom; Spearman's is under t of n - 2. Over 200 draws of 80
    # rows whose Spearman p-value is 1e-3 or more, the two log p-values
    # are within 5% of each other: at p = 0.05 they differ by a factor of
    # 1.01, at 1e-3 by 1.33.
    rng = np.random.default_rng(2)
    n_rows = 80
    compared = 0
    for _ in range(200):
        y = rng.normal(size=n_rows)
        kinds = (rng.uniform(0, 0.5) * y + rng.normal(size=n_rows) > 0).astype(
            float
        )
        as_category = tabularizer._association(
            np.column_stack([kinds, 1 - kinds]),
            np.array([0, 0]),
            {0},
            y,
            1,
            np.ones(2, dtype=bool),
        )[0]
        as_number = tabularizer._association(
            kinds[:, None], np.array([0]), set(), y, 1, np.ones(1, dtype=bool)
        )[0]
        rho = stats.spearmanr(kinds, y).statistic
        np.testing.assert_allclose(
            as_category,
            stats.chi2.logsf((n_rows - 1) * rho**2, 1),
            rtol=1e-12,
        )
        if as_number >= np.log(1e-3):
            compared += 1
            np.testing.assert_allclose(as_category, as_number, rtol=0.05)
    assert compared >= 150


def test_corr_ranks_a_category_of_60_noisy_values_below_a_weak_number():
    # Its squared correlation ratio by chance, about (60 - 1) / (n - 1),
    # is above the rho squared of a number of rho about 0.15, which the
    # ratio ranked below it in each of 20 draws; by p-values, the
    # category wins only when chance lifts it.
    rng = np.random.default_rng(3)
    n_rows = 1000
    wins = 0
    for _ in range(20):
        x = rng.normal(size=n_rows)
        X = pd.DataFrame(
            {
                "x": x,
                "z": rng.normal(size=n_rows),
                "noise": pd.Categorical(
                    rng.integers(0, 60, n_rows).astype(str)
                ),
                "curve": [rng.normal(size=10).cumsum() for _ in range(n_rows)],
            }
        )
        y = 0.15 * x + rng.normal(size=n_rows)
        tab = lazy.Tabularizer(
            {"curve": "time_statistics"},
            n_columns=2,
            table=lazy.Source(method="corr", columns=1),
        ).fit(X, y)
        wins += tab.selected_["table", None] == ["remainder__noise"]
    assert wins <= 4


def test_corr_ranks_a_noisy_category_below_a_number_at_100_rows():
    # A category of 50 values that is noise, against a number of rho about
    # 0.33: chance corrected, the epsilon squared of a one-way ANOVA on
    # the ranks, clipped at 0, ranked the category first in about 21% of
    # draws; its p-value does in about 1%, so 3 or fewer of 40 here.
    rng = np.random.default_rng(7)
    n_rows = 100
    wins = 0
    for _ in range(40):
        x = rng.normal(size=n_rows)
        X = pd.DataFrame(
            {
                "x": x,
                "z": rng.normal(size=n_rows),
                "noise": pd.Categorical(
                    rng.integers(0, 50, n_rows).astype(str)
                ),
                "curve": [rng.normal(size=8).cumsum() for _ in range(n_rows)],
            }
        )
        y = 0.35 * x + rng.normal(size=n_rows)
        tab = lazy.Tabularizer(
            {"curve": "time_statistics"},
            n_columns=3,
            table=lazy.Source(method="corr", columns=1),
        ).fit(X, y)
        wins += tab.selected_["table", None] == ["remainder__noise"]
    assert wins <= 3


def test_corr_scores_a_column_constant_but_for_rounding_0(data):
    X, y = data
    rng = np.random.default_rng(4)
    # It follows the target, but in the rounding of 1e8 alone, which
    # standardizing reads as constant.
    above = (y > np.median(y)) & (rng.random(len(y)) > 0.1)
    X = X.assign(rounding=1e8 + above * 1e-8)
    tab = lazy.Tabularizer(
        ITEMS, n_columns=8, table=lazy.Source(method="corr", columns=3)
    ).fit(X, y)
    assert "remainder__rounding" not in tab.selected_["table", None]


@pytest.mark.parametrize("method", ["qr", "leverage"])
def test_qr_and_leverage_choose_as_a_direct_computation_does(data, method):
    X, y = _numeric(data)
    tab = lazy.Tabularizer(
        ITEMS, n_columns=8, table=lazy.Source(method=method, columns=3)
    ).fit(X, y)
    table = X.drop(columns=list(ITEMS)).to_numpy()
    standardized = (table - table.mean(axis=0)) / table.std(axis=0)
    if method == "qr":
        # The column of the largest residual norm, ties within a relative
        # 1e-9 to the first: the columns standardized tie at first.
        expected = []
        residual = standardized.copy()
        for _ in range(3):
            norms = (residual**2).sum(axis=0)
            norms[expected] = -1.0
            best = int(np.flatnonzero(norms >= norms.max() * (1 - 1e-9))[0])
            expected.append(best)
            column = residual[:, best] / np.linalg.norm(residual[:, best])
            residual -= np.outer(column, column @ residual)
        assert expected[0] == 0
    else:
        _, _, vt = linalg.svd(standardized, full_matrices=False)
        expected = np.argsort(-(vt[:3] ** 2).sum(axis=0), kind="stable")[:3]
    names = list(X.drop(columns=list(ITEMS)).columns)
    assert tab.selected_["table", None] == [
        f"remainder__{names[k]}" for k in expected
    ]


def _with_category(n_levels, seed=0, n_rows=200):
    """Five numbers and a category of ``n_levels`` values, and a series."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {f"t{i}": rng.normal(size=n_rows) * (i + 1) for i in range(5)}
    )
    X["cat"] = pd.Categorical(
        np.array(list("abcdefgh"))[rng.integers(0, n_levels, n_rows)]
    )
    X["t1"] += 0.8 * (X["cat"] == "a")
    X["curve"] = [rng.normal(size=20).cumsum() for _ in range(n_rows)]
    return X, rng.normal(size=n_rows)


def _units_directly(X):
    """The table of ``_with_category``, its category orthonormal.

    Each number standardized; the category's indicators less their means,
    an orthonormal basis of their span by a QR, times sqrt(n).
    """
    numbers = X[[f"t{i}" for i in range(5)]].to_numpy()
    numbers = (numbers - numbers.mean(axis=0)) / numbers.std(axis=0)
    levels = X["cat"].cat.categories
    indicators = (X["cat"].to_numpy()[:, None] == levels.to_numpy()).astype(
        float
    )
    centred = indicators - indicators.mean(axis=0)
    basis, _ = np.linalg.qr(centred[:, :-1])
    return np.column_stack([numbers, basis * np.sqrt(len(X))])


@pytest.mark.parametrize("n_levels", [2, 3])
def test_leverage_scores_a_category_per_dimension_of_its_span(n_levels):
    X, y = _with_category(n_levels)
    tab = lazy.Tabularizer(
        {"curve": "time_statistics"},
        n_columns=4,
        table=lazy.Source(method="leverage", columns=3),
    ).fit(X, y)
    units = _units_directly(X)
    _, _, vt = linalg.svd(units, full_matrices=False)
    loadings = (vt[:3] ** 2).sum(axis=0)
    scores = [*loadings[:5], loadings[5:].mean()]
    names = [*(f"t{i}" for i in range(5)), "cat"]
    expected = np.argsort(-np.array(scores), kind="stable")[:3]
    assert tab.selected_["table", None] == [
        f"remainder__{names[k]}" for k in expected
    ]


@pytest.mark.parametrize("n_levels", [2, 3])
def test_qr_picks_a_category_by_its_residual_norm_per_dimension(n_levels):
    X, y = _with_category(n_levels)
    tab = lazy.Tabularizer(
        {"curve": "time_statistics"},
        n_columns=5,
        table=lazy.Source(method="qr", columns=4),
    ).fit(X, y)
    units = _units_directly(X)
    columns = [[0], [1], [2], [3], [4], list(range(5, units.shape[1]))]
    picked: list[int] = []
    residual = units.copy()
    for _ in range(4):
        per = [
            -1.0 if k in picked else (residual[:, c] ** 2).sum() / len(c)
            for k, c in enumerate(columns)
        ]
        # Norms that tie but for rounding go in the columns' order.
        best = int(np.flatnonzero(np.array(per) >= max(per) * (1 - 1e-9))[0])
        picked.append(best)
        basis, _ = np.linalg.qr(residual[:, columns[best]])
        residual -= basis @ (basis.T @ residual)
    names = [*(f"t{i}" for i in range(5)), "cat"]
    assert tab.selected_["table", None] == [
        f"remainder__{names[k]}" for k in picked
    ]


@pytest.mark.parametrize("n_levels", [2, 3])
def test_qr_and_leverage_keep_a_noisy_category_about_as_often_as_chance(
    n_levels,
):
    # Six numbers and a category of noise, of which 4 of the 7 are kept:
    # chance keeps the category in about 4 / 7 of the draws.
    rng = np.random.default_rng(5)
    kept = {"qr": 0, "leverage": 0}
    for _ in range(20):
        X = pd.DataFrame({f"t{i}": rng.normal(size=400) for i in range(6)})
        X["cat"] = pd.Categorical(rng.integers(0, n_levels, 400).astype(str))
        X["curve"] = [rng.normal(size=20).cumsum() for _ in range(400)]
        y = rng.normal(size=400)
        for method in kept:
            tab = lazy.Tabularizer(
                {"curve": "time_statistics"},
                n_columns=6,
                table=lazy.Source(method=method, columns=4),
            ).fit(X, y)
            kept[method] += "remainder__cat" in tab.selected_["table", None]
    assert all(3 <= count <= 18 for count in kept.values()), kept


def test_a_selected_table_reads_no_column_it_does_not_keep(data):
    X, y = data
    tab = lazy.Tabularizer(
        ITEMS,
        n_columns=6,
        table=lazy.Source(method="corr", columns=1),
        categorical_encoder=preprocessing.OneHotEncoder(sparse_output=False),
    )
    tab.fit(X, y)
    assert tab.selected_["table", None] == ["remainder__x2"]
    # A value its encoder never saw, in a column not kept, is no error.
    unseen = X.assign(kind=pd.Categorical(["unseen"] * len(X)))
    pd.testing.assert_frame_equal(
        tab.transform(unseen), tab.transform(X), check_exact=True
    )


def test_corr_selects_the_columns_of_an_embedding_too(data):
    X, y = data
    curve = lazy.time.Statistics().fit_transform(X["curve"])
    tab = lazy.Tabularizer(
        {"curve": lazy.Source("time_statistics", method="corr", columns=3)},
        n_columns=5,
        remainder="drop",
    )
    out = tab.fit_transform(X, y)
    # A constant column, of no p-value, comes last.
    log_p = [
        np.log(np.nan_to_num(stats.spearmanr(column, y).pvalue, nan=np.inf))
        for column in curve.T
    ]
    chosen = np.argsort(log_p, kind="stable")[:3]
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
    selected = lazy.Tabularizer(
        ITEMS, n_columns=30, table=method, statistics=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        out = selected.fit_transform(X, y)
        # The items then share what the table's 7 columns leave.
        kept = lazy.Tabularizer(
            ITEMS, n_columns=23, table="keep", statistics=False
        )
        expected = kept.fit_transform(X, y)
    assert (
        lazy.Tabularizer(ITEMS, n_columns=30, table="reduce", statistics=False)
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
        match=r"'corr', from table='corr' \(the default\), reads the targets,"
        r" which fit was not given, so \['table'\] are reduced by 'pca'"
        r" instead; for 'corr', pass y to fit, or set table='reduce'",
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
    with pytest.raises(
        ValueError,
        match=r"'corr', from table='corr' \(the default\), needs the targets",
    ):
        tab.fit(X, y)
    with pytest.raises(ValueError, match="y contains missing classes"):
        tab.fit(X, np.where(np.isnan(y), None, "lo").astype(object))


def test_corr_without_targets_names_a_sources_way_out():
    X = pd.DataFrame({"x": np.arange(30.0), "curve": [np.arange(5.0)] * 30})
    tab = lazy.Tabularizer(
        {"curve": lazy.Source("time_statistics", "corr")},
        n_columns=3,
        table="reduce",
    )
    with pytest.warns(
        lazy.LazyWarning,
        match=r"'corr', from columns\['curve'\]=Source\(method='corr'\),"
        r" reads .*; for 'corr', pass y to fit, or give their Source another"
        r" method",
    ):
        tab.fit(X)


# A column of items that passes unchanged, beside the table, which is
# selected alone.
_ASIDE = {"curve": lazy.Source("time_statistics", columns=None)}


def _classes(n_rows, seed):
    """Rows of numbers and categories, some of them tied to three classes.

    Returns:
        A tuple (numbers, kinds, classes): numbers, shape (n_rows, 3), the
        second shifted by each row's class; a category of four values,
        shape (n_rows,), that follows the class; and the classes, 0 to 2,
        shape (n_rows,).
    """
    rng = np.random.default_rng(seed)
    classes = rng.integers(0, 3, size=n_rows)
    # Rounded, so that the numbers have ties.
    numbers = np.round(rng.normal(size=(n_rows, 3)), 1)
    numbers[:, 1] += 0.4 * classes
    kinds = np.where(rng.uniform(size=n_rows) < 0.4, classes, 3)
    return numbers, kinds, classes


def _with_curves(X):
    """``X`` with a column of series, ``curve``, last."""
    curves = np.random.default_rng(0).normal(size=(len(X), 8))
    return X.assign(curve=list(curves))


def test_corr_scores_columns_against_classes_on_the_log_p_scale():
    numbers, kinds, classes = _classes(150, 7)
    onehot = (kinds[:, None] == np.arange(4)).astype(float)
    source = np.column_stack([numbers, onehot])
    owners = np.array([0, 1, 2, 3, 3, 3, 3])
    log_p = tabularizer._association(
        source, owners, {3}, classes, 4, np.ones(7, dtype=bool)
    )
    # Kruskal-Wallis of each number over the classes, with ties; Pearson's
    # chi-squared of the category against them.
    expected = [
        np.log(stats.kruskal(*(c[classes == k] for k in range(3))).pvalue)
        for c in numbers.T
    ]
    table = np.array(pd.crosstab(kinds, classes))
    expected.append(
        np.log(stats.chi2_contingency(table, correction=False).pvalue)
    )
    np.testing.assert_allclose(log_p, expected, rtol=1e-12)
    assert np.argmin(log_p[:3]) == 1


def test_corr_of_classes_ranks_what_underflows_by_its_log_p():
    rng = np.random.default_rng(8)
    classes = np.repeat([0, 1], 1000)
    numbers = np.column_stack([classes + 0.05 * rng.normal(size=2000)])
    category = (classes[:, None] == [0, 1]).astype(float)
    source = np.column_stack([numbers, category])
    log_p = tabularizer._association(
        source,
        np.array([0, 1, 1]),
        {1},
        classes,
        2,
        np.ones(3, dtype=bool),
    )
    # Each p-value is 0 in float64; the log p-values are finite, those of
    # scipy's statistics.
    kruskal = stats.kruskal(*(numbers[classes == k, 0] for k in (0, 1)))
    table = np.array(pd.crosstab(classes, classes))
    contingency = stats.chi2_contingency(table, correction=False)
    assert kruskal.pvalue == contingency.pvalue == 0
    assert np.isfinite(log_p).all()
    np.testing.assert_allclose(
        log_p,
        [
            tabularizer._log_chi2_tail(kruskal.statistic, 1),
            tabularizer._log_chi2_tail(contingency.statistic, 1),
        ],
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "spelled",
    [
        lambda c: np.array(["lo", "mid", "hi"])[c],
        lambda c: pd.Series(np.array(["lo", "mid", "hi"])[c], dtype="category"),
        lambda c: pd.Series(c).astype("category"),
        lambda c: np.array(["lo", "mid", "hi"], dtype=object)[c],
        lambda c: list(np.array(["lo", "mid", "hi"])[c]),
    ],
    ids=[
        "strings",
        "categorical",
        "categorical-of-integers",
        "objects",
        "list",
    ],
)
def test_corr_reads_targets_that_are_not_numbers_as_classes(spelled):
    numbers, kinds, classes = _classes(120, 9)
    X = _with_curves(pd.DataFrame(numbers, columns=["a", "b", "c"])).assign(
        kind=pd.Categorical(kinds)
    )
    tab = lazy.Tabularizer(_ASIDE, n_columns=2).fit(X, spelled(classes))
    owners = np.array([0, 1, 2, 3, 3, 3, 3])
    onehot = (kinds[:, None] == np.arange(4)).astype(float)
    log_p = tabularizer._association(
        np.column_stack([numbers, onehot]),
        owners,
        {3},
        classes,
        4,
        np.ones(7, dtype=bool),
    )
    best = np.argsort(log_p, kind="stable")[:2]
    assert tab.methods_["table", None] == ("corr", 2)
    assert list(tab.selected_["table", None]) == [
        f"remainder__{['a', 'b', 'c', 'kind'][i]}" for i in best
    ]


def test_corr_reads_booleans_as_two_classes_and_integers_as_numbers():
    numbers, _, classes = _classes(120, 10)
    X = _with_curves(pd.DataFrame(numbers, columns=["a", "b", "c"]))
    two = classes > 0
    by_bool = lazy.Tabularizer(_ASIDE, n_columns=1).fit(X, two)
    by_name = lazy.Tabularizer(_ASIDE, n_columns=1).fit(
        X, np.where(two, "yes", "no")
    )
    assert by_bool.selected_ == by_name.selected_
    # Integers are numbers, ranked by Spearman's test as before.
    by_int = lazy.Tabularizer(_ASIDE, n_columns=1).fit(X, classes)
    log_p = tabularizer._association(
        numbers,
        np.arange(3),
        set(),
        classes.astype(float),
        3,
        np.ones(3, dtype=bool),
    )
    assert list(by_int.selected_["table", None]) == [
        f"remainder__{'abc'[int(np.argmin(log_p))]}"
    ]


def test_corr_of_classes_fits_in_pipelines_with_a_classifier():
    linear_model = pytest.importorskip("sklearn.linear_model")
    pipeline = pytest.importorskip("sklearn.pipeline")
    numbers, kinds, classes = _classes(120, 11)
    X = _with_curves(pd.DataFrame(numbers, columns=["a", "b", "c"])).assign(
        kind=pd.Categorical(kinds)
    )
    names = np.array(["lo", "mid", "hi"])[classes]
    for make in (pipeline.make_pipeline, lazy.make_pipeline):
        pipe = make(
            lazy.Tabularizer(_ASIDE, n_columns=2),
            linear_model.LogisticRegression(max_iter=1000),
        ).fit(X, names)
        assert pipe[0].methods_["table", None] == ("corr", 2)
        # LazyPipeline's predict is a density model's; the classifier's is
        # its last step's.
        assert set(pipe[-1].predict(pipe[:-1].transform(X))) <= set(names)


def test_pls_refuses_classes_that_corr_reads():
    numbers, _, classes = _classes(60, 12)
    X = _with_curves(pd.DataFrame(numbers, columns=["a", "b", "c"]))
    names = np.array(["lo", "mid", "hi"])[classes]
    with pytest.raises(
        ValueError,
        match=r"from table='pls', needs the targets .* one finite number per",
    ):
        lazy.Tabularizer(_ASIDE, n_columns=2, table="pls").fit(X, names)


def test_a_sources_weight_replaces_its_entry_of_weights(data):
    X, y = data
    expected = lazy.Tabularizer(
        ITEMS,
        n_columns=8,
        weights=[3.0, 1.0, 0.5],
        table="reduce",
        statistics=False,
    ).fit_transform(X, y)
    columns = {**ITEMS, "curve": lazy.Source("time_statistics", weight=3.0)}
    tab = lazy.Tabularizer(
        columns,
        n_columns=8,
        weights=[1.0, 1.0, 1.0],
        table=lazy.Source(weight=0.5),
        statistics=False,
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
        # Before Sources, the table was reduced or kept.
        params = {"table": "reduce"} | params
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


def test_projections_of_several_methods_take_shares_by_pca_variance():
    rng = np.random.default_rng(0)
    n_rows = 300
    X = pd.DataFrame({f"t{i}": rng.normal(size=n_rows) for i in range(40)})
    X["curve"] = [rng.normal(size=40).cumsum() for _ in range(n_rows)]
    X["notes"] = [
        " ".join(rng.choice(list("abcdefg"), size=6)) for _ in range(n_rows)
    ]
    y = X["t0"].to_numpy() + rng.normal(size=n_rows)
    pca = lazy.Tabularizer(ITEMS, n_columns=30).fit(X, y)
    share = pca.methods_["table", None][1]
    for method in ("pls", "random"):
        mixed = lazy.Tabularizer(
            ITEMS, n_columns=30, table=method, random_state=0
        ).fit(X, y)
        # The items keep what PCA gives them, and the table its share at
        # most, cut by its own method.
        assert {
            key: value
            for key, value in mixed.methods_.items()
            if key != ("table", None)
        } == {
            key: value
            for key, value in pca.methods_.items()
            if key != ("table", None)
        }
        table_method, k = mixed.methods_["table", None]
        assert table_method == method
        assert 1 <= k <= share
        if method == "random":
            assert k == share


def _signal_in_the_curve():
    """Twelve numbers of noise, and a curve whose last value is the signal."""
    rng = np.random.default_rng(0)
    n_rows = 300
    X = pd.DataFrame({f"t{i}": rng.normal(size=n_rows) for i in range(12)})
    curves = rng.normal(size=(n_rows, 30)).cumsum(axis=1)
    X["curve"] = list(curves)
    return X, curves[:, -1] / 5 + 0.5 * rng.normal(size=n_rows)


def _fit_warned(X, y, **options):
    """A Tabularizer fitted, and the messages it warned of."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tab = lazy.Tabularizer(n_columns=8, random_state=0, **options)
        tab.fit(X, y)
    return tab, [str(warning.message) for warning in caught]


@pytest.mark.parametrize("table", ["corr", "qr", "leverage"])
def test_a_selection_beside_pls_takes_its_share_by_pca_variance(table):
    X, y = _signal_in_the_curve()
    pls = {"curve": lazy.Source("time_statistics", method="pls")}
    # A selection counts as "pca", so its share is what "pca" gets beside
    # "pls", the principal components ranking both.
    selected, _ = _fit_warned(X, y, columns=pls, table=table)
    pca, _ = _fit_warned(X, y, columns=pls, table="pca")
    assert selected.methods_["table", None] == (
        table,
        pca.methods_["table", None][1],
    )
    assert selected.methods_["items", "curve"] == pca.methods_["items", "curve"]


@pytest.mark.parametrize("table", ["pca", "corr"])
def test_a_mixed_pool_that_pls_leaves_short_warns_of_it(table):
    X, y = _signal_in_the_curve()
    by_pca, _ = _fit_warned(
        X, y, columns={"curve": "time_statistics"}, table=table
    )
    share = by_pca.methods_["items", "curve"][1]
    tab, messages = _fit_warned(
        X,
        y,
        columns={"curve": lazy.Source("time_statistics", method="pls")},
        table=table,
    )
    kept = tab.methods_["items", "curve"][1]
    # PLS keeps fewer than the share that PCA gives the curve.
    assert 1 <= kept < share
    width = kept + tab.methods_["table", None][1]
    assert width < 8
    assert (
        f"the sources reduced to n_columns=8 keep {width} columns: 'pls',"
        " from columns['curve']=Source(method='pls'), keeps"
        f" {kept} of the {share} columns of the share of 'curve',"
    ) in " ".join(messages)


def test_a_pool_of_pls_alone_does_not_warn_of_its_shares():
    X, y = _signal_in_the_curve()
    _, messages = _fit_warned(
        X,
        y,
        columns={"curve": "time_statistics"},
        reducer="pls",
        table="reduce",
    )
    assert not any("of the share of" in message for message in messages)


@pytest.mark.parametrize("where", ["items", "table"])
def test_a_numpy_integer_budget_is_a_budget_as_an_int_is(data, where):
    X, y = data
    budget = {
        "int": 3,
        "numpy": np.int64(3),
    }
    out = {}
    for kind, columns in budget.items():
        if where == "items":
            options = {
                "columns": {
                    **ITEMS,
                    "curve": lazy.Source("time_statistics", columns=columns),
                }
            }
        else:
            options = {
                "columns": ITEMS,
                "table": lazy.Source(method="corr", columns=columns),
            }
        tab = lazy.Tabularizer(n_columns=10, **options)
        out[kind] = (tab.fit_transform(X, y), tab.methods_)
    pd.testing.assert_frame_equal(out["numpy"][0], out["int"][0])
    assert out["numpy"][1] == out["int"][1]
    assert type(lazy.Source(columns=np.int64(3)).columns) is int


@pytest.mark.parametrize(
    "table",
    [lazy.Source(columns=np.int64(3)), "corr"],
    ids=["numpy-budget", "method"],
)
def test_a_module_refuses_a_budget_or_a_method_of_its_own(data, table):
    torch = pytest.importorskip("torch")
    X, y = data
    tab = lazy.Tabularizer(
        ITEMS,
        n_columns=10,
        reducer=torch.nn.Linear(4, 2),
        table=table,
    )
    with pytest.raises(
        ValueError,
        match=r"a module .* so \['table'\]( \(table='corr', the default\))?"
        r" can set no method",
    ):
        tab.fit(X, y)


@pytest.mark.parametrize("columns", [None, 4])
def test_a_source_that_shares_no_budget_refuses_a_weight(columns):
    with pytest.raises(
        ValueError, match="weight only ranks its components within the shared"
    ):
        lazy.Source("text", columns=columns, weight=2.0)


@pytest.mark.parametrize(
    ("options", "origin"),
    [
        ({"reducer": "pls"}, "reducer='pls'"),
        ({"table": "pls"}, "'pls', from table='pls',"),
        (
            {"table": lazy.Source(method="pls")},
            "'pls', from table=Source(method='pls'),",
        ),
    ],
)
def test_the_pls_warning_and_error_name_what_set_pls(data, options, origin):
    X, y = data
    noise = np.random.default_rng(9).normal(size=len(y))
    tab = lazy.Tabularizer(ITEMS, n_columns=6, **options)
    with pytest.warns(lazy.LazyWarning, match=re.escape(f"{origin} keeps no")):
        tab.fit(X, noise)
    with pytest.raises(ValueError, match=re.escape(f"{origin} needs")):
        tab.fit(X, np.r_[np.nan, y[1:]])


def test_the_pls_of_a_block_beside_a_pls_table_is_named_by_reducer(images):
    X, _ = images
    X = _pictured(X)
    # A target that the block predicts, each poster's mean brightness, so
    # that "pls" keeps a column of it and does not fall back to "pca".
    bright = np.array(
        [
            np.nan if np.ndim(poster) == 0 else np.mean(poster)
            for poster in X["poster"]
        ]
    )
    bright = np.where(np.isnan(bright), np.nanmean(bright), bright)
    tab = lazy.Tabularizer(
        {"poster": lazy.Source("image_pixels", method="pca")},
        n_columns=6,
        reducer="pls",
        table="pls",
    )
    origin = "'pls', from reducer='pls' and table='pls',"
    with pytest.raises(ValueError, match=re.escape(f"{origin} needs")):
        tab.fit(X, np.r_[np.nan, bright[1:]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        tab.fit(X, bright)
    assert tab.methods_["statistics", "poster"][0] == "pls"


def test_a_column_of_image_statistics_has_no_block_unless_its_source_asks(
    images,
):
    X, y = images
    X = _pictured(X)
    # The block would repeat the column's own statistics, column for column.
    for statistics in (True, lazy.Source(method="pls")):
        tab = lazy.Tabularizer(
            {"poster": "image_statistics"},
            n_columns=None,
            statistics=statistics,
        ).fit(X, y)
        assert tab.statistics_ == {}
        assert list(tab.methods_) == [("items", "poster"), ("table", None)]

    # A subclass is the same encoder; a Source of the column's own asks.
    class Own(lazy.image.Statistics):
        pass

    assert lazy.Tabularizer({"poster": Own()}).fit(X, y).statistics_ == {}
    asked = lazy.Tabularizer(
        {"poster": lazy.Source("image_statistics", statistics=True)},
        n_columns=None,
    ).fit(X, y)
    assert list(asked.statistics_) == ["poster"]


def test_pls_with_no_room_keeps_its_method_and_no_column(images):
    X, y = images
    X = _pictured(X)
    noise = np.random.default_rng(9).normal(size=len(y))
    # The one column goes to the table; the sources of "pls" get none, so
    # none falls back to "pca".
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        tab = lazy.Tabularizer(
            {"poster": "image_pixels"}, n_columns=1, reducer="pls"
        ).fit(X, noise)
    assert tab.methods_ == {
        ("items", "poster"): ("pls", 0),
        ("statistics", "poster"): ("pls", 0),
        ("table", None): ("corr", 1),
    }
    # Beside a source of "pca" that ranks first, likewise.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        tab = lazy.Tabularizer(
            {"poster": lazy.Source("image_pixels", method="pls")},
            n_columns=1,
            table="pca",
            statistics=False,
        ).fit(X, noise)
    assert tab.methods_["items", "poster"] == ("pls", 0)


class _Bands(lazy.encoders.BaseEncoder):
    """An encoder of images: each item's mean along its first two axes."""

    modality = "image"

    def __init__(self, width=3, batch_size=64, cache=False):
        self.width = width
        self.batch_size = batch_size
        self.cache = cache

    def _width(self):
        return self.width

    def _encode(self, items):
        return np.stack(
            [np.asarray(item, float).mean(axis=(0, 1)) for item in items]
        )


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((3, 16, 16), r"got shape \(3, 16, 16\), which looks like \(channels,"),
        ((1, 8, 8), r"got shape \(1, 8, 8\), which looks like \(channels,"),
        ((16,), r"type ndarray and shape \(16,\)"),
    ],
)
def test_a_block_of_images_it_cannot_read_raises_naming_the_column(
    shape, message
):
    rng = np.random.default_rng(3)
    items = [rng.uniform(size=shape) for _ in range(20)]
    X = pd.DataFrame({"x": rng.normal(size=20), "cube": items})
    encoder = _Bands(width=shape[-1] if len(shape) == 3 else 1)
    with pytest.raises(
        ValueError,
        match=r"columns\['cube'\] has a block of statistics.*" + message,
    ) as raised:
        lazy.Tabularizer({"cube": encoder}, n_columns=2).fit(X)
    assert "statistics=False" in str(raised.value)
    # Without the block, the column's own encoder reads them, channels
    # first or not.
    if len(shape) < 3:
        return
    for options in (
        {"columns": {"cube": encoder}, "statistics": False},
        {"columns": {"cube": lazy.Source(encoder, statistics=False)}},
    ):
        lazy.Tabularizer(n_columns=2, table="reduce", **options).fit(X)


def test_a_block_reads_images_of_one_row_of_pixels_and_many_channels():
    rng = np.random.default_rng(4)
    # Channels last, a first axis of 1 or 3 before a short one.
    for shape in ((1, 1, 5), (3, 4, 6)):
        items = [rng.uniform(size=shape) for _ in range(20)]
        X = pd.DataFrame({"x": rng.normal(size=20), "im": items})
        tab = lazy.Tabularizer(
            {"im": _Bands(width=shape[-1])}, n_columns=2, table="reduce"
        ).fit(X)
        assert tab.statistics_["im"].n_channels == shape[-1]


def test_a_block_refuses_items_that_are_not_images():
    X = pd.DataFrame({"x": np.arange(6.0), "im": [{"a": 1}] * 6})
    with pytest.raises(
        ValueError, match=r"columns\['im'\] .*type dict and shape \(\)"
    ):
        lazy.Tabularizer({"im": _Bands(width=1)}, n_columns=2).fit(X)


def test_pls_of_the_defaults_that_keeps_nothing_leaves_the_table_no_more(
    images,
):
    X, y = images
    X = X.drop(columns="curve")
    noise = np.random.default_rng(9).normal(size=len(y))
    columns = {"poster": "image_pixels", "notes": "text_hashing"}
    # The table selected by "corr" beside sources that PLS keeps nothing of:
    # those take their principal components, not none.
    tab = lazy.Tabularizer(columns, n_columns=10, reducer="pls")
    with pytest.warns(lazy.LazyWarning, match="reduced by 'pca' instead"):
        out = tab.fit_transform(X, noise)
    expected = lazy.Tabularizer(columns, n_columns=10).fit_transform(X, noise)
    pd.testing.assert_frame_equal(out, expected)
    assert tab.methods_["table", None][0] == "corr"
    for key in (
        ("items", "poster"),
        ("statistics", "poster"),
        ("items", "notes"),
    ):
        assert tab.methods_[key][0] == "pca"
        assert tab.methods_[key][1] >= 1


@pytest.fixture(name="images")
def _images(data):
    """``data`` with an image per row, one of them missing.

    The target also follows the mean of the image's first band.
    """
    X, y = data
    rng = np.random.default_rng(5)
    posters = [rng.uniform(size=(5, 5, 3)) for _ in range(N_ROWS)]
    posters[3] = None
    brightness = [0.0 if p is None else p[..., 0].mean() for p in posters]
    return X.assign(poster=posters), y + 6.0 * np.array(brightness)


def _pictured(X):
    """``X`` with the poster as its one column of items."""
    return X.drop(columns=list(ITEMS))


def _beside_a_copy(X, **options):
    """A Tabularizer whose image is a second column of items, ``copy``.

    It sees what a Tabularizer that gives the poster a block of statistics
    sees: the same sources, in the same order, the copy cut by ``reducer``
    as the block is, whatever the table's method.
    """
    columns = {"poster": "image_pixels", "copy": "image_statistics"}
    options = {"statistics": False} | options
    return lazy.Tabularizer(columns, **options), X.assign(copy=X["poster"])


def _as_copy(name):
    """A name of the poster's block, or of ``copy``'s, as ``copy__<name>``."""
    for prefix in ("poster__statistics__", "copy__image_statistics_"):
        name = name.replace(prefix, "copy__")
    return name


@pytest.mark.parametrize(
    "options",
    [
        {"n_columns": 10},
        {"n_columns": 10, "table": "keep"},
        {"n_columns": 10, "table": "corr"},
        {"n_columns": 10, "table": "qr"},
        {"n_columns": 10, "table": "leverage"},
        {"n_columns": 10, "weights": None},
        {"n_columns": 10, "weights": [2.0, 2.0, 0.5]},
        {"n_columns": None},
        {"n_columns": 500},
    ],
)
def test_a_block_of_statistics_is_reduced_as_a_column_of_its_statistics(
    images, options
):
    X, y = images
    tab = lazy.Tabularizer(
        {"poster": lazy.Source("image_pixels", statistics=True)}, **options
    )
    reference, X_copy = _beside_a_copy(X, **options)
    if isinstance(options.get("weights"), list):
        # The poster's entry weighs its embedding and its statistics.
        options = options | {"weights": [2.0, 0.5]}
        tab.set_params(weights=options["weights"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        out = tab.fit_transform(X[["x0", "x1", "x2", "poster"]], y)
        expected = reference.fit_transform(
            X_copy[["x0", "x1", "x2", "poster", "copy"]], y
        )
    np.testing.assert_array_equal(
        out.to_numpy(dtype=float), expected.to_numpy(dtype=float)
    )
    assert [*map(_as_copy, out)] == [*map(_as_copy, expected)]
    np.testing.assert_array_equal(tab.weights_, reference.weights_)
    rename = {("statistics", "poster"): ("items", "copy")}
    assert {rename.get(k, k): v for k, v in tab.methods_.items()} == (
        reference.methods_
    )
    assert {
        rename.get(k, k): [*map(_as_copy, v)] for k, v in tab.selected_.items()
    } == {k: [*map(_as_copy, v)] for k, v in reference.selected_.items()}
    assert [rename.get(k, k) for k in tab.origins_] == reference.origins_
    assert set(tab.sources_) <= {("items", "poster"), ("table", None)} | {
        ("table", name) for name in ("x0", "x1", "x2")
    }
    assert list(tab.statistics_) == ["poster"]
    assert tab.table_block_ == 2


def test_a_default_block_files_its_statistics_where_its_column_files(
    images, tmp_path
):
    X, y = images
    X = X[["x0", "poster"]]
    cached = lazy.image.Pixels(cache=str(tmp_path))
    tab = lazy.Tabularizer(
        {"poster": lazy.Source(cached, statistics=True)}, n_columns=None
    )
    tab.fit(X, y)
    assert tab.statistics_["poster"].cache == str(tmp_path)
    # A column that files nothing gives a block that files nothing.
    tab = lazy.Tabularizer(
        {"poster": lazy.Source("image_pixels", statistics=True)},
        n_columns=None,
    )
    tab.fit(X, y)
    assert tab.statistics_["poster"].cache is False
    # A block that names its encoder keeps that encoder's setting.
    own = lazy.image.Statistics(cache=False)
    tab = lazy.Tabularizer(
        {"poster": lazy.Source(cached, statistics=own)}, n_columns=None
    )
    tab.fit(X, y)
    assert tab.statistics_["poster"].cache is False


def test_a_block_has_its_own_names_origins_and_encoder(images):
    X, y = images
    X = X.drop(columns="curve")
    tab = lazy.Tabularizer(
        {"poster": "image_pixels", "notes": "text_hashing"},
        statistics=True,
        n_columns=None,
    ).fit(X, y)
    names = list(tab.get_feature_names_out())
    block = [f"poster__statistics__{name}" for name in _image_statistics()]
    assert tab.embedding_names_["poster"][-len(block) :] == block
    assert names[192 : 192 + len(block)] == block
    assert isinstance(tab.statistics_["poster"], lazy.image.Statistics)
    origins = dict(zip(names, tab.origins_, strict=True))
    sources = dict(zip(names, tab.sources_, strict=True))
    assert origins[block[0]] == ("statistics", "poster")
    assert origins["poster__image_pixels_y0x0c0"] == ("items", "poster")
    assert (
        sources[block[0]]
        == sources["poster__image_pixels_y0x0c0"]
        == (
            "items",
            "poster",
        )
    )
    assert list(tab.methods_) == [
        ("items", "poster"),
        ("statistics", "poster"),
        ("items", "notes"),
        ("table", None),
    ]
    # The block is the statistics of the images, NaN for the missing one.
    out = tab.transform(X)
    statistics = lazy.image.Statistics().fit_transform(X["poster"])
    np.testing.assert_array_equal(out[block].to_numpy(), statistics)
    assert np.isnan(out[block].loc[3].to_numpy(dtype=float)).all()


def _image_statistics():
    """The names of image.Statistics' columns of an RGB image."""
    return [
        name.removeprefix("image_statistics_")
        for name in lazy.image.Statistics().fit([]).get_feature_names_out()
    ]


@pytest.mark.parametrize(
    ("options", "method"),
    [
        ({}, "pca"),
        ({"table": "corr"}, "pca"),
        ({"table": "qr"}, "pca"),
        ({"table": "pls"}, "pca"),
        ({"table": "keep"}, "pca"),
        ({"table": "keep", "reducer": "random"}, "random"),
        ({"table": "corr", "reducer": "random"}, "random"),
        ({"table": "corr", "statistics": lazy.Source(method="qr")}, "qr"),
        ({"table": "pca", "statistics": lazy.Source(method="corr")}, "corr"),
        ({"statistics": lazy.Source(columns=3)}, "pca"),
    ],
)
def test_a_block_takes_reducer_not_the_tables_method_unless_its_source_sets_one(
    images, options, method
):
    X, y = images
    X = _pictured(X)
    tab = lazy.Tabularizer(
        {"poster": "image_pixels"},
        **{"statistics": True, "n_columns": 10} | options,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        tab.fit(X, y)
    assert tab.methods_["statistics", "poster"][0] == method
    assert tab.methods_["items", "poster"][0] == options.get("reducer", "pca")
    table = options.get("table", "corr")
    assert tab.methods_["table", None][0] == (
        "pass" if table == "keep" else table
    )


def test_a_block_takes_its_own_budget_and_weight(images):
    X, y = images
    X = _pictured(X)
    budgeted = lazy.Tabularizer(
        {"poster": "image_pixels"},
        statistics=lazy.Source(columns=3),
        n_columns=10,
        table="reduce",
    ).fit(X, y)
    assert budgeted.methods_["statistics", "poster"] == ("pca", 3)
    assert sum(budgeted.methods_[k][1] for k in budgeted.methods_) == 10
    passed = lazy.Tabularizer(
        {"poster": "image_pixels"},
        statistics=lazy.Source(columns=None),
        n_columns=10,
        table="reduce",
    ).fit(X, y)
    assert passed.methods_["statistics", "poster"] == ("pass", 24)
    assert list(passed.get_feature_names_out()[-24:]) == [
        f"poster__statistics__{name}" for name in _image_statistics()
    ]
    weighted = lazy.Tabularizer(
        {"poster": "image_pixels"},
        statistics=lazy.Source(weight=5.0),
        weights=[2.0, 1.0],
        n_columns=10,
        table="reduce",
    ).fit(X, y)
    # The poster's entry of weights is its embedding's, as without a block.
    alone = lazy.Tabularizer(
        {"poster": "image_pixels"},
        weights=[2.0, 1.0],
        n_columns=10,
        table="reduce",
        statistics=False,
    ).fit(X, y)
    block = weighted.statistics_["poster"].transform(X["poster"].dropna())
    varying = int((np.ptp(block, axis=0) > 0).sum())
    np.testing.assert_allclose(
        weighted.weights_,
        [alone.weights_[0], np.sqrt(5.0 / varying), alone.weights_[1]],
    )


def test_a_columns_source_weighs_its_block_as_its_entry_of_weights_does(
    images,
):
    X, y = images
    X = _pictured(X)
    by_entry = lazy.Tabularizer(
        {"poster": "image_pixels"},
        statistics=True,
        weights=[3.0, 1.0],
        n_columns=10,
    ).fit(X, y)
    by_source = lazy.Tabularizer(
        {"poster": lazy.Source("image_pixels", weight=3.0)},
        statistics=True,
        weights=[1.0, 1.0],
        n_columns=10,
    ).fit(X, y)
    np.testing.assert_array_equal(by_source.weights_, by_entry.weights_)
    pd.testing.assert_frame_equal(
        by_source.transform(X), by_entry.transform(X), check_exact=True
    )


def test_a_blocks_own_weight_or_budget_wins_over_its_columns_weight(images):
    X, y = images
    X = _pictured(X)
    by_entry = lazy.Tabularizer(
        {"poster": "image_pixels"},
        statistics=True,
        weights=[3.0, 1.0],
        n_columns=10,
    ).fit(X, y)
    own = lazy.Tabularizer(
        {
            "poster": lazy.Source(
                "image_pixels",
                weight=3.0,
                statistics=lazy.Source(weight=0.5),
            )
        },
        weights=[1.0, 1.0],
        n_columns=10,
    ).fit(X, y)
    np.testing.assert_array_equal(own.weights_[0], by_entry.weights_[0])
    assert own.weights_[1] < by_entry.weights_[1]
    budgeted = lazy.Tabularizer(
        {
            "poster": lazy.Source(
                "image_pixels",
                weight=3.0,
                statistics=lazy.Source(columns=2),
            )
        },
        n_columns=10,
    ).fit(X, y)
    assert budgeted.methods_["statistics", "poster"] == ("pca", 2)


@pytest.mark.parametrize(
    ("encoder", "shape", "bands"),
    [
        (lazy.image.Pixels(size=2, n_channels=1), (5, 5), 1),
        (lazy.image.Pixels(size=2, n_channels=1), (5, 5, 1), 1),
        (lazy.image.Pixels(size=2), (5, 5, 3), 3),
    ],
)
def test_a_blocks_statistics_read_the_columns_channels(
    data, encoder, shape, bands
):
    X, y = data
    rng = np.random.default_rng(7)
    posters = [rng.uniform(size=shape) for _ in range(N_ROWS)]
    posters[2] = None
    X = X.drop(columns=list(ITEMS)).assign(poster=posters)
    tab = lazy.Tabularizer(
        {"poster": encoder}, statistics=True, n_columns=None
    ).fit(X, y)
    assert tab.statistics_["poster"].n_channels == bands
    out = tab.transform(X)
    expected = lazy.image.Statistics(n_channels=bands).fit_transform(posters)
    block = [name for name in out if name.startswith("poster__statistics__")]
    np.testing.assert_array_equal(out[block].to_numpy(dtype=float), expected)


@pytest.mark.parametrize(
    ("first", "bands"),
    [
        (np.zeros((4, 4)), 1),
        (np.zeros((4, 4, 1)), 1),
        (np.zeros((4, 4, 3)), 3),
        (Image.new("L", (4, 4)), 1),
        (Image.new("I;16", (4, 4)), 1),
        (Image.new("RGBA", (4, 4)), 3),
    ],
)
def test_a_block_beside_no_n_channels_takes_the_first_images(first, bands):
    # An encoder without n_channels, as a network's, leaves it to the
    # first image that is not missing.
    beside = lazy.text.Hashing()
    items = [None, np.full((4, 4, 5), np.nan), first, np.zeros((4, 4, 3))]
    block = lazy.image.Statistics()._as_block_beside(beside, items)
    assert block.n_channels == bands
    # With every image missing, the block reads RGB.
    alone = lazy.image.Statistics()._as_block_beside(beside, [None])
    assert alone.fit([None]).n_channels_ == 3


def test_the_tabularizers_statistics_reach_columns_of_images_alone(images):
    X, y = images
    columns = {**ITEMS, "poster": "image_pixels"}
    tab = lazy.Tabularizer(columns, statistics=True, n_columns=12).fit(X, y)
    assert list(tab.statistics_) == ["poster"]
    columns["notes"] = lazy.Source("text_hashing", statistics=True)
    columns["poster"] = lazy.Source("image_pixels", statistics=False)
    tab = lazy.Tabularizer(columns, statistics=True, n_columns=12).fit(X, y)
    assert list(tab.statistics_) == ["notes"]
    assert isinstance(tab.statistics_["notes"], lazy.text.Statistics)
    assert ("statistics", "notes") in tab.methods_


@pytest.mark.parametrize(
    "options",
    [
        {"n_columns": 8},
        {"n_columns": 8, "reducer": "pls"},
        {"n_columns": 8, "reducer": "random", "table": "keep"},
        {"n_columns": 8, "table": "corr"},
        {"n_columns": 8, "reducer": "mlp"},
        {"n_columns": None},
    ],
)
def test_statistics_that_reach_no_column_leave_the_output_bit_for_bit(
    images, options
):
    X, y = images
    columns = {**ITEMS, "poster": "image_pixels"}
    none = lazy.Tabularizer(
        columns, statistics=False, random_state=1, **options
    )
    opted_out = {
        **columns,
        "poster": lazy.Source("image_pixels", statistics=False),
    }
    off = [
        # The Tabularizer's statistics reach no text and no time series.
        lazy.Tabularizer(ITEMS, statistics=True, random_state=1, **options),
        lazy.Tabularizer(opted_out, statistics=True, random_state=1, **options),
        # The default, True, reaches no column that opts out.
        lazy.Tabularizer(opted_out, random_state=1, **options),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        expected = none.fit_transform(X, y)
        alone = lazy.Tabularizer(
            ITEMS, statistics=False, random_state=1, **options
        )
        expected_alone = alone.fit_transform(X.drop(columns="poster"), y)
        for tab in off:
            given = X.drop(columns="poster") if tab.columns is ITEMS else X
            out = tab.fit_transform(given, y)
            reference = expected_alone if tab.columns is ITEMS else expected
            pd.testing.assert_frame_equal(out, reference, check_exact=True)
            assert not tab.statistics_


def test_a_fit_from_before_statistics_loads_and_transforms_alike(images):
    X, y = images
    for statistics in (False, True):
        tab = lazy.Tabularizer(
            {**ITEMS, "poster": "image_pixels"},
            statistics=statistics,
            n_columns=8,
        ).fit(X, y)
        restored = pickle.loads(pickle.dumps(tab))
        pd.testing.assert_frame_equal(restored.transform(X), tab.transform(X))
        assert restored.methods_ == tab.methods_
        assert restored.origins_ == tab.origins_
    # A pickle of a fit from before statistics lacks both attributes.
    old = tab.set_params(statistics=False).fit(X, y)
    state = pickle.loads(pickle.dumps(old)).__getstate__()
    del state["statistics"], state["statistics_"]
    again = tabularizer.Tabularizer.__new__(tabularizer.Tabularizer)
    again.__setstate__(state)
    pd.testing.assert_frame_equal(again.transform(X), old.transform(X))
    assert again.methods_ == old.methods_
    assert again.get_params()["statistics"] is False
    assert not again.statistics_


def test_the_defaults_select_the_table_and_reduce_an_images_block_by_pca(
    images,
):
    X, y = images
    columns = {**ITEMS, "poster": "image_pixels"}
    tab = lazy.Tabularizer(columns, n_columns=12)
    assert tab.get_params()["table"] == "corr"
    assert tab.get_params()["statistics"] is True
    tab.fit(X, y)
    # Only the column of images has a block, reduced as the embeddings are.
    assert list(tab.statistics_) == ["poster"]
    assert {key: method for key, (method, _) in tab.methods_.items()} == {
        ("items", "curve"): "pca",
        ("items", "notes"): "pca",
        ("items", "poster"): "pca",
        ("statistics", "poster"): "pca",
        ("table", None): "corr",
    }
    spelled = lazy.Tabularizer(
        columns, n_columns=12, table=lazy.Source(method="corr"), statistics=True
    )
    pd.testing.assert_frame_equal(
        spelled.fit_transform(X, y), tab.transform(X), check_exact=True
    )


def test_reduce_without_statistics_reads_no_target_and_makes_no_block(images):
    X, y = images
    columns = {**ITEMS, "poster": "image_pixels"}
    tab = lazy.Tabularizer(
        columns, n_columns=12, table="reduce", statistics=False
    )
    # Classes as targets, as of a classifier: PCA reads none of them.
    classes = np.digitize(y, np.quantile(y, [0.3, 0.6]))
    out = tab.fit_transform(X, classes)
    assert not tab.statistics_
    assert {method for method, _ in tab.methods_.values()} == {"pca"}
    assert "table__pc0" in out.columns
    pd.testing.assert_frame_equal(
        tab.fit_transform(X, y), out, check_exact=True
    )
    pd.testing.assert_frame_equal(tab.fit_transform(X), out, check_exact=True)


def test_a_pickle_from_before_table_and_statistics_keeps_reduce_and_no_block(
    images,
):
    X, y = images
    fitted = lazy.Tabularizer(
        {**ITEMS, "poster": "image_pixels"},
        n_columns=8,
        table="reduce",
        statistics=False,
    ).fit(X, y)
    state = pickle.loads(pickle.dumps(fitted)).__getstate__()
    del state["table"], state["statistics"], state["statistics_"]
    old = tabularizer.Tabularizer.__new__(tabularizer.Tabularizer)
    old.__setstate__(state)
    old = pickle.loads(pickle.dumps(old))
    for tab in (old, sklearn_base.clone(old)):
        assert tab.get_params()["table"] == "reduce"
        assert tab.get_params()["statistics"] is False
    pd.testing.assert_frame_equal(
        old.transform(X), fitted.transform(X), check_exact=True
    )
    assert old.methods_ == fitted.methods_


def test_a_fit_whose_block_took_the_tables_method_keeps_it_when_loaded(
    images,
):
    X, y = images
    columns = {**ITEMS, "poster": "image_pixels"}
    # A fit by the former rule, under which the block took the table's
    # "corr": its state holds statistics=True beside a block selected.
    fitted = lazy.Tabularizer(
        columns,
        n_columns=12,
        table="corr",
        statistics=lazy.Source(method="corr"),
    ).fit(X, y)
    state = pickle.loads(pickle.dumps(fitted)).__getstate__()
    state["statistics"] = True
    old = tabularizer.Tabularizer.__new__(tabularizer.Tabularizer)
    old.__setstate__(state)
    old = pickle.loads(pickle.dumps(old))
    assert old.methods_["statistics", "poster"][0] == "corr"
    assert old.selected_ == fitted.selected_
    pd.testing.assert_frame_equal(
        old.transform(X), fitted.transform(X), check_exact=True
    )
    # A new fit takes the rule of today: the block by "pca".
    assert old.fit(X, y).methods_["statistics", "poster"][0] == "pca"


def test_each_item_is_encoded_once_by_its_block(images, monkeypatch, tmp_path):
    X, y = images
    X = _pictured(X)
    counted = []
    encode = lazy.image.Statistics._encode

    def counting(self, items):
        counted.append(len(items))
        return encode(self, items)

    monkeypatch.setattr(lazy.image.Statistics, "_encode", counting)
    present = int(X["poster"].notna().sum())
    statistics = lazy.image.Statistics(cache=tmp_path)
    tab = lazy.Tabularizer({"poster": "image_pixels"}, statistics=statistics)
    tab.fit_transform(X, y)
    assert sum(counted) == present
    # Another fit reads each block from the cache.
    lazy.Tabularizer({"poster": "image_pixels"}, statistics=statistics).fit(
        X, y
    )
    assert sum(counted) == present


@pytest.mark.parametrize(
    ("statistics", "match"),
    [
        (3, "must be True, False, an encoder, its name or a lazy.Source"),
        (lazy.Source(statistics=True), "has no block of its own"),
        (
            lazy.Source(["dihedral", "image_statistics"]),
            "after the column's augmentations",
        ),
    ],
)
def test_a_source_refuses_a_block_it_cannot_make(statistics, match):
    with pytest.raises(ValueError, match=match):
        lazy.Source("image", statistics=statistics)


def test_the_tabularizer_refuses_a_block_it_cannot_make(images):
    X, y = images
    X = _pictured(X)
    columns = {"poster": "image_pixels"}
    refused = [
        (lazy.Tabularizer(columns, statistics=None), "statistics must be"),
        (
            lazy.Tabularizer(columns, table=lazy.Source(statistics=True)),
            "takes no block of statistics",
        ),
        (
            lazy.Tabularizer(
                columns, reducer="mlp", statistics=lazy.Source(columns=None)
            ),
            r"\['statistics'\] cannot pass unchanged with columns=None",
        ),
        (
            lazy.Tabularizer(
                {"poster": lazy.Source("image_pixels", statistics="nothing")}
            ),
            "nothing",
        ),
    ]
    for tab, match in refused:
        with pytest.raises(ValueError, match=match):
            tab.fit(X, y)
    with pytest.raises(ValueError, match="only valid on Tabularizer"):
        lazy.Source("spectrum", statistics="all")


class _SpectrumMock(lazy.encoders.BaseEncoder):
    """Minimal spectrum encoder for testing Tabularizer statistics routing."""

    modality = "spectrum"
    batch_size = 64
    cache = False

    def _width(self):
        return 2

    def _encode(self, items):
        return np.array(
            [
                [float(np.nanmean(item)), float(np.nanstd(item))]
                for item in items
            ]
        )


def test_default_and_all_statistics_cover_spectrum_and_opt_out(images):
    X, y = images
    rng = np.random.default_rng(19)
    frame = X.assign(
        spec=[rng.normal(size=24) for _ in range(len(X))],
        spec_stats=[rng.normal(size=24) for _ in range(len(X))],
    )
    cols = {
        "poster": "image_pixels",
        "spec": _SpectrumMock(),
        "spec_stats": "spectrum_statistics",
        "curve": "time_power_spectrum",
        "notes": "text_hashing",
    }
    default_tab = lazy.Tabularizer(cols, n_columns=16).fit(frame, y)
    assert set(default_tab.statistics_) == {"poster", "spec"}
    assert isinstance(default_tab.statistics_["spec"], lazy.spectrum.Statistics)

    all_tab = lazy.Tabularizer(cols, statistics="all", n_columns=20).fit(
        frame, y
    )
    assert set(all_tab.statistics_) == {"poster", "spec", "curve", "notes"}
    assert isinstance(all_tab.statistics_["curve"], lazy.time.Statistics)
    assert isinstance(all_tab.statistics_["notes"], lazy.text.Statistics)

    opt_out = lazy.Tabularizer(
        {**cols, "spec": lazy.Source(_SpectrumMock(), statistics=False)},
        n_columns=16,
    ).fit(frame, y)
    assert list(opt_out.statistics_) == ["poster"]

    explicit_img = lazy.Tabularizer(
        {"poster": "image_pixels", "spec": _SpectrumMock()},
        statistics=lazy.image.Statistics(),
        n_columns=12,
    ).fit(frame[["x0", "poster", "spec"]], y)
    assert list(explicit_img.statistics_) == ["poster"]


def test_statistics_resolves_modalities_aliases_and_unknown_names(images):
    X, y = images
    ts_cols = {"poster": "image_pixels", "curve": "time_power_spectrum"}
    for bad in ("nonexistent", lazy.Source("nonexistent")):
        with pytest.raises(lazy.UnknownNameError, match="nonexistent"):
            lazy.Tabularizer(
                {"curve": "time_power_spectrum"}, statistics=bad
            ).fit(X[["x0", "curve"]], y)
    for mod in ("image", "time"):
        for stat in (mod, lazy.Source(mod)):
            assert lazy.Tabularizer(
                ts_cols, statistics=stat
            )._statistics_modalities() == (mod,)
    routed = lazy.Tabularizer(
        ts_cols, statistics="time_power_spectrum", n_columns=12
    ).fit(X, y)
    assert list(routed.statistics_) == ["curve"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        aliased = lazy.Tabularizer(
            ts_cols, statistics="time_spectrum", n_columns=12
        ).fit(X, y)
    assert list(aliased.statistics_) == ["curve"]
    assert any(isinstance(w.message, FutureWarning) for w in caught)


def test_statistics_source_scope_barrier_and_all_pickle(images):
    X, y = images
    frame = X.assign(
        spec=[np.random.default_rng(23).normal(size=24) for _ in range(len(X))]
    )
    both = lazy.Tabularizer(
        {"poster": "image_pixels", "spec": _SpectrumMock()},
        statistics=lazy.Source(method="corr"),
        n_columns=12,
    ).fit(frame[["x0", "poster", "spec"]], y)
    assert set(both.statistics_) == {"poster", "spec"}
    found = _steps.barrier("spec", both.statistics_["spec"])
    assert found is not None and "spectral statistics" in found.reason.lower()

    all_tab = lazy.Tabularizer(
        {"poster": "image_pixels", "curve": "time_power_spectrum"},
        statistics="all",
        n_columns=12,
    ).fit(X, y)
    cloned = sklearn_base.clone(all_tab).fit(X, y)
    unpickled = pickle.loads(pickle.dumps(all_tab))
    pd.testing.assert_frame_equal(unpickled.transform(X), cloned.transform(X))
