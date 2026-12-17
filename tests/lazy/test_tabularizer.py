# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The Tabularizer: columns of items to encoded, reduced columns."""

import itertools
import pickle
import warnings

import fakes as backend_fakes
import numpy as np
import pandas as pd
import pytest
from scipy import linalg
from sklearn import base as sklearn_base
from sklearn import cross_decomposition
from sklearn import decomposition
from sklearn import exceptions
from sklearn import linear_model
from sklearn import model_selection
from sklearn import preprocessing
import standins

import lazy
from lazy import encoders
from lazy.encoders import _reading
from lazy.encoders import tabularizer

N_ROWS = 40


@pytest.fixture(name="table")
def _table():
    """A table with a number, time series, texts and images per row."""
    rng = np.random.default_rng(1)
    words = ["lazy", "model", "frozen", "context", "grid"]
    return pd.DataFrame(
        {
            "number": rng.normal(size=N_ROWS),
            "curve": [
                rng.normal(size=rng.integers(5, 60)).cumsum()
                for _ in range(N_ROWS)
            ],
            "notes": [
                " ".join(rng.choice(words, size=rng.integers(1, 6)))
                for _ in range(N_ROWS)
            ],
            "cutout": [rng.uniform(size=(6, 6, 3)) for _ in range(N_ROWS)],
        }
    )


def test_the_columns_are_encoded_reduced_and_named_by_their_column(table):
    tab = lazy.Tabularizer(
        {
            "curve": "time_statistics",
            "notes": "text_hashing",
            "cutout": "image_statistics",
        },
        n_columns=5,
    ).fit(table)
    names = list(tab.get_feature_names_out())
    assert len(names) == 5 and names[-1] == "table__pc0"
    # Every source keeps its first component, and all share the rest.
    assert {name.split("__")[0] for name in names[:4]} == {
        "curve",
        "notes",
        "cutout",
    }
    assert names[0] == "curve__pc0"
    assert list(tab.encoders_) == ["curve", "notes", "cutout"]
    out = tab.transform(table.set_axis(range(100, 100 + N_ROWS)))
    assert list(out.columns) == names
    assert out.index.tolist() == list(range(100, 100 + N_ROWS))
    # The table of one column is that column, standardized, up to sign.
    number = table["number"]
    np.testing.assert_allclose(
        np.abs(out["table__pc0"]),
        np.abs((number - number.mean()) / number.std(ddof=0)),
    )


def test_the_output_is_n_columns_wide_with_the_table_reduced_too(table):
    wide = table.assign(
        **{f"x{i}": np.arange(N_ROWS) % (i + 2) for i in range(6)}
    )
    for reducer in ("pca", "mlp"):
        tab = lazy.Tabularizer(
            {"curve": "time_statistics"}, n_columns=4, reducer=reducer
        )
        out = tab.fit_transform(wide.drop(columns=["notes", "cutout"]))
        assert out.shape == (N_ROWS, 4)
        assert {name.split("__")[0] for name in out.columns} == {
            "curve",
            "table",
        }


@pytest.mark.parametrize(
    ("weights", "n_table"), [([1.0, 1e-6], 1), ([1e-6, 1.0], 5)]
)
def test_the_table_competes_for_the_budget_and_keeps_its_first(
    table, weights, n_table
):
    rng = np.random.default_rng(3)
    wide = table[["curve"]].assign(
        **{f"x{i}": rng.normal(size=N_ROWS) for i in range(8)}
    )
    wide.loc[3, "x0"] = np.nan
    tab = lazy.Tabularizer(
        {"curve": "time_statistics"}, n_columns=6, weights=weights
    )
    out = tab.fit_transform(wide)
    names = list(out.columns)
    assert sum(name.startswith("table__") for name in names) == n_table
    assert names[0] == "curve__pc0"
    # A missing value of the table is read as its column's mean.
    assert not out.isna().any(axis=None)


def test_a_category_passes_unless_the_table_is_reduced(table):
    kinds = pd.Categorical(["a", "b", "c"] * (N_ROWS // 3 + 1))[:N_ROWS]
    typed = table[["number", "notes"]].assign(kind=kinds)
    # With no reduction, the category reaches the model as it is.
    passed = lazy.Tabularizer({"notes": "text_hashing"}, n_columns=None)
    out = passed.fit(typed).transform(typed)
    assert out["remainder__kind"].tolist() == list(kinds)
    # Reduced, it is one-hot: three columns, each scaled by 1 / sqrt(2)
    # after standardizing, so that it counts as one column.
    reduced = lazy.Tabularizer({"notes": "text_hashing"}, n_columns=2)
    reduced.fit(typed)
    ((column, _, width),) = reduced.table_encoders_
    assert (column, width) == (1, 3)  # The table's second column.
    dummies = reduced._others(typed.drop(columns="notes"))[:, 1:]
    np.testing.assert_allclose(
        reduced.remainder_scale_[1:], dummies.std(axis=0) * np.sqrt(2)
    )
    # Another encoder is fitted per column, with no scaling at width 1.
    ordinal = lazy.Tabularizer(
        {"notes": "text_hashing"},
        n_columns=2,
        categorical_encoder=preprocessing.OrdinalEncoder(),
    ).fit(typed)
    assert ordinal.table_encoders_[0][2] == 1
    assert ordinal.remainder_scale_[1] == pytest.approx(
        ordinal._others(typed.drop(columns="notes"))[:, 1].std()
    )


def _mixed(table):
    """The table's items beside numbers, a category, and missing values."""
    kinds = pd.Categorical(["a", "b", "c"] * (N_ROWS // 3 + 1))[:N_ROWS]
    typed = table.assign(kind=kinds, count=np.arange(N_ROWS))
    typed.loc[[3, 8], "number"] = np.nan
    typed.loc[5, "kind"] = np.nan
    return typed


def test_the_default_reduces_the_table_as_table_reduce_does(table):
    typed = _mixed(table).drop(columns="cutout")
    columns = {"curve": "time_statistics", "notes": "text_hashing"}
    default = lazy.Tabularizer(columns, n_columns=5).fit_transform(typed)
    reduced = lazy.Tabularizer(columns, n_columns=5, table="reduce")
    pd.testing.assert_frame_equal(default, reduced.fit_transform(typed))
    assert "table__pc0" in default.columns


@pytest.mark.filterwarnings("ignore:reducer='pls' keeps no:lazy.LazyWarning")
@pytest.mark.parametrize("reducer", ["pca", "pls", "random"])
def test_a_kept_table_passes_unchanged_after_the_items_reduced_alone(
    table, reducer
):
    typed = _mixed(table)
    items = ["curve", "notes", "cutout"]
    columns = {
        "curve": "time_statistics",
        "notes": "text_hashing",
        "cutout": "image_statistics",
    }
    # A target that the items predict, as PLS keeps only such columns.
    y = lazy.Tabularizer(columns, n_columns=4, remainder="drop").fit_transform(
        typed
    )
    y = y.sum(axis=1).to_numpy() + np.random.default_rng(2).normal(size=N_ROWS)
    options = {"n_columns": 4, "reducer": reducer, "random_state": 3}
    kept = lazy.Tabularizer(columns, table="keep", **options)
    out = kept.fit_transform(typed, y)
    # The items alone share the budget, as without the table.
    alone = lazy.Tabularizer(columns, remainder="drop", **options)
    expected = alone.fit_transform(typed[items], y)
    assert 0 < expected.shape[1] <= 4
    pd.testing.assert_frame_equal(out.iloc[:, : expected.shape[1]], expected)
    # The table's columns follow as given: types, categories and NaN.
    rest = out.iloc[:, expected.shape[1] :]
    pd.testing.assert_frame_equal(
        rest,
        typed.drop(columns=items).add_prefix("remainder__"),
    )
    assert list(kept.get_feature_names_out()) == list(out.columns)
    assert kept.sources_[expected.shape[1] :] == [
        ("table", "number"),
        ("table", "kind"),
        ("table", "count"),
    ]
    assert kept.remainder_scale_.size == 0
    pd.testing.assert_frame_equal(kept.transform(typed), out)
    again = pickle.loads(pickle.dumps(kept))
    pd.testing.assert_frame_equal(again.transform(typed), out)
    assert sklearn_base.clone(kept).get_params()["table"] == "keep"


def test_a_kept_table_leaves_items_within_the_budget_unreduced(table):
    typed = _mixed(table)[["curve", "number", "kind", "count"]]
    # The 13 statistics fit in 13 columns; the table is outside them.
    tab = lazy.Tabularizer(
        {"curve": "time_statistics"}, n_columns=13, table="keep"
    )
    out = tab.fit_transform(typed)
    assert tab.components_ is None
    np.testing.assert_array_equal(
        out.iloc[:, :13], lazy.time.Statistics().fit_transform(typed["curve"])
    )
    assert out["remainder__kind"].dtype == typed["kind"].dtype


def test_a_kept_table_is_differentiated_as_transform_gives_it(table):
    torch = pytest.importorskip("torch")
    typed = _mixed(table)[["curve", "notes", "number", "count"]]
    tab = lazy.Tabularizer(
        {"curve": "time_statistics", "notes": "text_hashing"},
        n_columns=3,
        table="keep",
    ).fit(typed)
    leaves, through, _ = tab._leaves(typed, typed, False, "t")
    forward = tab._forward_leaves(
        [torch.as_tensor(leaf.queries) for leaf in leaves], through
    )
    np.testing.assert_allclose(
        forward.detach().numpy(),
        tab.transform(typed).to_numpy(dtype=float),
        rtol=1e-12,
    )


# The columns of items of the table, in the order the budgets below name
# them first.
THREE = {
    "notes": "text_hashing",
    "curve": "time_statistics",
    "cutout": "image_statistics",
}


def _predictable(table):
    """A target that the items predict, as PLS keeps only such columns."""
    y = lazy.Tabularizer(THREE, n_columns=4, remainder="drop").fit_transform(
        table
    )
    return y.sum(axis=1).to_numpy() + np.random.default_rng(2).normal(
        size=N_ROWS
    )


def _budgeted(**budgets):
    """THREE, with each column named a Source of that budget."""
    return {
        column: lazy.Source(spec, columns=budgets[column])
        if column in budgets
        else spec
        for column, spec in THREE.items()
    }


@pytest.mark.filterwarnings("ignore:reducer='pls' keeps no:lazy.LazyWarning")
@pytest.mark.parametrize("reducer", ["pca", "pls", "random"])
def test_a_source_with_a_budget_is_reduced_alone_and_the_rest_share_the_rest(
    table, reducer
):
    y = _predictable(table)
    options = {
        "reducer": reducer,
        "random_state": 3,
        "table": "reduce",
        "statistics": False,
    }
    tab = lazy.Tabularizer(_budgeted(notes=2), n_columns=8, **options)
    out = tab.fit_transform(table, y)
    # The notes, first in columns and so seeded alike, are reduced as if
    # alone with a budget of 2.
    alone = lazy.Tabularizer(
        {"notes": "text_hashing"}, n_columns=2, remainder="drop", **options
    ).fit_transform(table[["notes"]], y)
    assert alone.shape[1] == 2 or reducer == "pls"
    notes = [name for name in out.columns if name.startswith("notes__")]
    pd.testing.assert_frame_equal(out[notes], alone)
    assert out.shape[1] <= 8
    if reducer == "pca":
        # The others share the 6 columns left, as without the notes.
        rest = lazy.Tabularizer(
            {"curve": "time_statistics", "cutout": "image_statistics"},
            n_columns=6,
            table="reduce",
            statistics=False,
        ).fit_transform(table.drop(columns="notes"))
        pd.testing.assert_frame_equal(out.drop(columns=notes), rest)


@pytest.mark.parametrize(("cap", "n_columns"), [(None, 7), (13, 20), (20, 20)])
def test_a_source_of_no_budget_passes_outside_and_one_within_its_cap_inside(
    table, cap, n_columns
):
    tab = lazy.Tabularizer(
        _budgeted(curve=cap),
        n_columns=n_columns,
        table="reduce",
        statistics=False,
    )
    out = tab.fit_transform(table)
    # The 13 statistics take 13 of the 20 columns, or none of 7 with no
    # budget, and follow the 7 reduced columns of the other sources.
    assert out.shape == (N_ROWS, 20)
    np.testing.assert_array_equal(
        out.iloc[:, 7:], lazy.time.Statistics().fit_transform(table["curve"])
    )
    assert out.columns[7] == "curve__time_statistics_mean"
    assert tab.sources_[7:] == [("items", "curve")] * 13
    assert tab.components_.shape[0] == 7
    assert set(tab.blocks_) == {0, 2, 3}
    assert tab.methods_["items", "curve"] == ("pass", 13)


@pytest.mark.filterwarnings("ignore:reducer='pls' keeps no:lazy.LazyWarning")
@pytest.mark.parametrize("reducer", ["pca", "pls", "random"])
def test_a_table_source_of_no_budget_is_a_kept_table(table, reducer):
    typed = _mixed(table)
    y = _predictable(table)
    options = {"n_columns": 4, "reducer": reducer, "random_state": 3}
    kept = lazy.Tabularizer(THREE, table="keep", **options)
    passed = lazy.Tabularizer(THREE, table=lazy.Source(columns=None), **options)
    pd.testing.assert_frame_equal(
        passed.fit_transform(typed, y), kept.fit_transform(typed, y)
    )
    assert passed.sources_ == kept.sources_
    assert passed.methods_["table", None] == ("pass", 3)


@pytest.mark.filterwarnings("ignore:reducer='pls' keeps no:lazy.LazyWarning")
@pytest.mark.filterwarnings("ignore:the sources reduced to:lazy.LazyWarning")
@pytest.mark.parametrize("reducer", ["pca", "pls", "random", "mlp"])
@pytest.mark.parametrize("n_columns", [4, None])
@pytest.mark.parametrize("weights", ["equal", None, [1.0, 2.0, 0.5, 3.0]])
def test_a_source_of_every_default_gives_what_its_bare_encoder_gives(
    table, reducer, n_columns, weights
):
    typed = _mixed(table)
    y = _predictable(table)
    options = {
        "n_columns": n_columns,
        "reducer": reducer,
        "weights": weights,
        "random_state": 3,
    }
    expected = lazy.Tabularizer(THREE, **options).fit_transform(typed, y)
    spelled = lazy.Tabularizer(
        {column: lazy.Source(spec) for column, spec in THREE.items()},
        table=lazy.Source(method="corr"),  # The default, "corr".
        **options,
    )
    pd.testing.assert_frame_equal(spelled.fit_transform(typed, y), expected)


@pytest.mark.filterwarnings("ignore:reducer='pls' keeps no:lazy.LazyWarning")
@pytest.mark.parametrize("reducer", ["pca", "pls", "random"])
def test_budgets_that_cover_every_source_pass_them_as_no_budget_does(
    table, reducer
):
    typed = _mixed(table)
    y = _predictable(table)
    options = {"reducer": reducer, "random_state": 3}
    expected = lazy.Tabularizer(THREE, n_columns=None, **options)
    tab = lazy.Tabularizer(
        _budgeted(notes=None, curve=13, cutout=10**6),
        n_columns=None,
        table=lazy.Source(columns=4),
        **options,
    )
    pd.testing.assert_frame_equal(
        tab.fit_transform(typed, y), expected.fit_transform(typed, y)
    )


def test_sources_with_budgets_of_their_own_share_n_columns_with_none_left(
    table,
):
    tab = lazy.Tabularizer(
        _budgeted(notes=3, curve=2, cutout=1),
        n_columns=7,
        table=lazy.Source(columns=1),
        statistics=False,
    )
    out = tab.fit_transform(table)
    assert [name.split("__")[0] for name in out.columns] == [
        *["notes"] * 3,
        *["curve"] * 2,
        "cutout",
        "remainder",
    ]


def test_a_source_survives_clone_set_params_and_pickle(table):
    columns = _budgeted(curve=2)
    tab = lazy.Tabularizer(columns, n_columns=6, table="corr")
    cloned = sklearn_base.clone(tab).get_params()
    assert cloned["columns"] == columns and cloned["table"] == "corr"
    out = tab.fit_transform(table, _predictable(table))
    again = pickle.loads(pickle.dumps(tab))
    pd.testing.assert_frame_equal(again.transform(table), out)
    assert again.methods_ == tab.methods_
    assert columns["curve"] == lazy.Source("time_statistics", columns=2)
    tab.set_params(columns=_budgeted(curve=1), table="reduce").fit(table)
    assert list(tab.get_feature_names_out()).count("curve__pc0") == 1
    assert "curve__pc1" not in tab.get_feature_names_out()


def test_an_embedding_beside_reduced_ones_is_differentiated_as_transform(
    table,
):
    torch = pytest.importorskip("torch")
    typed = _mixed(table)[["curve", "notes", "number", "count"]]
    tab = lazy.Tabularizer(
        {
            "curve": lazy.Source("time_statistics", columns=None),
            "notes": lazy.Source("text_hashing", columns=2),
        },
        n_columns=3,
        table=lazy.Source(columns=1),
    ).fit(typed)
    assert tab.sources_[:3] == [("items", "notes")] * 2 + [("table", None)]
    leaves, through, _ = tab._leaves(typed, typed, False, "t")
    forward = tab._forward_leaves(
        [torch.as_tensor(leaf.queries) for leaf in leaves], through
    )
    np.testing.assert_allclose(
        forward.detach().numpy(),
        tab.transform(typed).to_numpy(dtype=float),
        rtol=1e-12,
    )


@pytest.mark.filterwarnings("ignore:the sources reduced to:lazy.LazyWarning")
def test_a_refit_without_some_sources_keeps_each_sources_own_budget(table):
    tab = lazy.Tabularizer(_budgeted(curve=2), n_columns=10)
    full = tab.fit_transform(table)
    curve = ["curve__pc0", "curve__pc1"]
    # A refit of explain, which reads only the columns it is given.
    refit = _reading.reading(tab, {})
    without = refit.fit_transform(table.drop(columns="cutout"))
    pd.testing.assert_frame_equal(without[curve], full[curve])
    # The notes and the table share the 8 columns left, as alone.
    rest = lazy.Tabularizer({"notes": "text_hashing"}, n_columns=8)
    pd.testing.assert_frame_equal(
        without.drop(columns=curve),
        rest.fit_transform(table[["number", "notes"]]),
    )
    # Without the curve, the others share the whole total.
    assert refit.fit_transform(table.drop(columns="curve")).shape[1] == 10
    # Without any item, the table alone passes.
    alone = refit.fit_transform(table[["number"]])
    assert list(alone.columns) == ["remainder__number"]


@pytest.mark.parametrize(
    ("params", "message"),
    [
        (
            {"n_columns": {"curve": 2, "total": 9}},
            r"n_columns must be a positive integer or None; give a source a"
            r" budget of its own with lazy.Source\(columns=...\)",
        ),
        (
            {"columns": {"curve": 20, "notes": 5}, "n_columns": 10},
            "with a budget of their own take 18 columns of n_columns=10,"
            " which is more than that",
        ),
        (
            {"columns": {"curve": 2, "notes": 3}, "n_columns": 5},
            r"take 5 columns of n_columns=5, which leaves none for"
            r" \['table'\]",
        ),
        (
            {"columns": {"curve": None}, "n_columns": 4, "reducer": "mlp"},
            r"reducer='mlp' reads every source of the columns of items, so"
            r" \[\"columns\['curve'\]\"\] cannot pass unchanged",
        ),
        (
            {"table": lazy.Source("image")},
            "the table has no encoder, so its Source takes none",
        ),
        (
            {"table": "select"},
            r"table must be a lazy.Source or one of \['reduce', 'keep',",
        ),
    ],
)
def test_budgets_and_methods_that_conflict_are_refused_at_fit_by_name(
    table, params, message
):
    spec = {"curve": "time_statistics", "notes": "text_hashing"}
    budgets = params.pop("columns", {})
    columns = {
        column: lazy.Source(encoder, columns=budgets[column])
        if column in budgets
        else encoder
        for column, encoder in spec.items()
    }
    tab = lazy.Tabularizer(columns, **params)
    with pytest.raises(ValueError, match=message):
        tab.fit(table[["number", "curve", "notes"]])
    with pytest.raises(exceptions.NotFittedError):
        tab.transform(table)


@pytest.mark.filterwarnings("ignore:reducer='pls' keeps no:lazy.LazyWarning")
@pytest.mark.parametrize(
    "sources",
    [
        {"columns": {"curve": lazy.Source("time_statistics", method="pls")}},
        {
            "columns": {"curve": lazy.Source("time_statistics", columns=2)},
            "table": "corr",
        },
        {
            "columns": {"curve": lazy.Source("time_statistics", weight=2.0)},
            "table": lazy.Source(columns=1),
        },
    ],
)
def test_the_mlps_default_cuts_each_source_as_pca_does(table, sources):
    X = _mixed(table)[["number", "count", "curve"]]
    y = _predictable(table)
    options = {"n_columns": 4, "random_state": 3, **sources}
    adaptive = lazy.Tabularizer(reducer="mlp", **options).fit(X, y)
    fixed = lazy.Tabularizer(reducer="pca", **options).fit(X, y)
    # Until a pipeline trains its network, the mlp gives its default.
    pd.testing.assert_frame_equal(adaptive.transform(X), fixed.transform(X))
    assert adaptive.methods_ == fixed.methods_


def test_a_source_without_an_encoder_is_refused_for_a_column_of_items(table):
    tab = lazy.Tabularizer({"curve": lazy.Source(method="pca")})
    with pytest.raises(TypeError, match=r"columns\['curve'\] is a Source"):
        tab.fit(table[["number", "curve"]])


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"method": "select"}, "Source's method must be None or one of"),
        ({"columns": 0}, "Source's columns must be a positive integer"),
        ({"columns": 2.0}, "Source's columns must be a positive integer"),
        ({"columns": True}, "Source's columns must be a positive integer"),
        ({"columns": "all"}, "Source's columns must be a positive integer"),
        ({"weight": -1.0}, "Source's weight must be None or a finite"),
        ({"weight": float("nan")}, "Source's weight must be None or a finite"),
        ({"weight": True}, "Source's weight must be None or a finite"),
        ({"weight": "1"}, "Source's weight must be None or a finite"),
        (
            {"method": "corr", "columns": None},
            "a Source with columns=None passes unchanged, so it takes no",
        ),
    ],
)
def test_a_source_refuses_a_setting_that_is_not_valid_by_name(
    settings, message
):
    with pytest.raises(ValueError, match=message):
        lazy.Source("image", **settings)


def test_an_integer_budget_holds_when_the_table_encodes_narrower():
    # A category of one value, which drop="first" encodes as no column:
    # the table's two columns read as one number.
    rng = np.random.default_rng(0)
    typed = pd.DataFrame(
        {
            "number": rng.normal(size=N_ROWS),
            "const": pd.Categorical(["z"] * N_ROWS),
            "curve": [rng.normal(size=20).cumsum() for _ in range(N_ROWS)],
        }
    )
    tab = lazy.Tabularizer(
        {"curve": "time_statistics"},
        n_columns=14,
        reducer="random",
        categorical_encoder=preprocessing.OneHotEncoder(
            drop="first", sparse_output=False
        ),
        table="reduce",
        statistics=False,
    )
    out = tab.fit_transform(typed)
    # The 13 statistics and 2 columns of the table do not fit in 14.
    assert out.shape == (N_ROWS, 14)
    assert out.columns[-1] == "table__rp0"


def test_a_budget_that_its_source_cannot_fill_is_named_in_the_warning(table):
    # The notes' five words span fewer than 8 directions.
    tab = lazy.Tabularizer(_budgeted(notes=8), n_columns=20)
    with pytest.warns(
        lazy.LazyWarning,
        match=r"reduced to the budget of 'notes', 8, span only [1-7]",
    ):
        tab.fit(table)


def _components(table, column, encoder):
    """A column's principal components, and the variance of each."""
    embedding = encoder.fit_transform(table[column])
    scaler = preprocessing.StandardScaler().fit(embedding)
    pca = decomposition.PCA(svd_solver="full").fit(scaler.transform(embedding))
    scores = pca.transform(scaler.transform(embedding))
    n_varying = int((scaler.var_ > 0).sum())
    return scores, pca.explained_variance_, n_varying


@pytest.mark.parametrize(
    ("weights", "totals"),
    [("equal", (1.0, 1.0)), (None, None), ([4.0, 0.25, 1.0], (4.0, 0.25))],
)
def test_the_best_weighted_components_of_each_embedding_are_kept(
    table, weights, totals
):
    tab = lazy.Tabularizer(
        {"curve": "time_statistics", "cutout": "image_pixels"},
        n_columns=6,
        weights=weights,
        remainder="drop",
        table="reduce",
        statistics=False,
    ).fit(table)
    out = tab.transform(table)
    ranked, scores = [], {}
    for index, (column, encoder) in enumerate(
        (("curve", lazy.time.Statistics()), ("cutout", lazy.image.Pixels()))
    ):
        scores[column], variance, n_varying = _components(
            table, column, encoder
        )
        weight = 1.0 if totals is None else totals[index] / n_varying
        ranked += [
            # An embedding's first component is kept before any other.
            (np.inf if j == 0 else weight * value, column, j)
            for j, value in enumerate(variance)
        ]
    kept = sorted(ranked, key=lambda entry: -entry[0])[:6]
    expected = sorted((column, j) for _, column, j in kept)
    expected = [entry for entry in expected if entry[0] == "curve"] + [
        entry for entry in expected if entry[0] == "cutout"
    ]
    assert list(out.columns) == [
        f"{column}__pc{i}"
        for i, (column, _) in zip(_running(expected), expected, strict=True)
    ]
    for name, (column, j) in zip(out.columns, expected, strict=True):
        np.testing.assert_allclose(out[name], scores[column][:, j], atol=1e-10)


def _running(entries):
    """The position of each entry among those of its own column."""
    seen = {}
    for column, _ in entries:
        seen[column] = seen.get(column, -1) + 1
        yield seen[column]


def test_narrow_embeddings_keep_their_columns_and_names(table):
    tab = lazy.Tabularizer(
        {"curve": "time_statistics"}, n_columns=None, remainder="drop"
    ).fit(table)
    np.testing.assert_array_equal(
        tab.transform(table),
        lazy.time.Statistics().fit_transform(table["curve"]),
    )
    assert tab.get_feature_names_out()[0] == "curve__time_statistics_mean"
    assert tab.components_ is None
    # The 13 statistics and the 2 columns of the table pass unchanged.
    wide = lazy.Tabularizer({"curve": "time_statistics"}, n_columns=15)
    typed = table[["number", "curve"]].assign(count=np.arange(N_ROWS))
    out = wide.fit_transform(typed)
    assert out.shape == (N_ROWS, 15)
    assert out["remainder__count"].dtype == np.int64


def test_a_missing_item_is_nan_in_its_own_columns_alone(table):
    gappy = table.copy()
    gappy.loc[[2, 7], "notes"] = None
    gappy.loc[[7, 9], "curve"] = None
    columns = {"notes": "text_hashing", "curve": "time_statistics"}
    tab = lazy.Tabularizer(columns, n_columns=4, remainder="drop").fit(gappy)
    out = tab.transform(gappy)
    notes = [name for name in out.columns if name.startswith("notes__")]
    curve = [name for name in out.columns if name.startswith("curve__")]
    assert notes and curve
    assert out.loc[[2, 7], notes].isna().all(axis=None)
    assert out.loc[[7, 9], curve].isna().all(axis=None)
    assert not out.loc[2, curve].isna().any()
    assert not out.loc[9, notes].isna().any()
    assert not out.drop(index=[2, 7, 9]).isna().any(axis=None)
    # A row's columns of one item do not depend on its other items, and
    # the rows without an item are left out of that item's fit.
    alone = lazy.Tabularizer(
        {"curve": "time_statistics"}, n_columns=len(curve), remainder="drop"
    ).fit(gappy.drop(index=[7, 9]))
    np.testing.assert_allclose(
        out.loc[[2, 5], curve], alone.transform(gappy.loc[[2, 5]])
    )


@pytest.mark.parametrize("reducer", ["pca", "pls", "random"])
def test_the_products_by_source_are_the_dense_projection_and_the_forward(
    table, reducer
):
    torch = pytest.importorskip("torch")
    gappy = table.drop(columns="cutout").assign(kind=np.arange(N_ROWS) % 3 == 0)
    gappy.loc[[2, 7], "notes"] = None
    columns = {"notes": "text_hashing", "curve": "time_statistics"}
    # A target that every source predicts, as PLS keeps only such.
    principal = lazy.Tabularizer(
        columns, n_columns=6, table="reduce", statistics=False
    ).fit_transform(gappy)
    y = principal.fillna(0.0).sum(axis=1).to_numpy()
    y = y + np.random.default_rng(4).normal(size=N_ROWS)
    tab = lazy.Tabularizer(
        columns, n_columns=6, reducer=reducer, table="reduce", statistics=False
    )
    tab.fit(gappy, y)
    names = tab.get_feature_names_out()
    prefix = {"pca": "pc", "pls": "pls", "random": "rp"}[reducer]
    assert names[0] == f"notes__{prefix}0"
    assert tab.components_.shape == (len(names), tab.mean_.size + 2)
    blocks, rest = tab._encoded(gappy)
    sources = np.hstack(blocks)
    absent = np.isnan(sources)
    sources = np.where(absent, 0.0, (sources - tab.mean_) / tab.scale_)
    others = (tab._others(rest) - tab.remainder_mean_) / tab.remainder_scale_
    dense = np.hstack([sources, others]) @ tab.components_.T - tab.offset_
    # A column of the missing notes is NaN, as a component of them.
    gone = np.isin(tab.blocks_, [0]) & absent[:, :1]
    np.testing.assert_allclose(
        tab.transform(gappy), np.where(gone, np.nan, dense), rtol=1e-12
    )
    # The differentiable path gives the same columns.
    leaves, through, _ = tab._leaves(gappy, gappy, False, "t")
    forward = tab._forward_leaves(
        [torch.as_tensor(leaf.queries) for leaf in leaves], through
    )
    np.testing.assert_allclose(
        forward.detach().numpy(), tab.transform(gappy), rtol=1e-12
    )


def test_the_reduction_is_fitted_on_the_context_only(table):
    context, queries = table.iloc[:30], table.iloc[30:]
    tab = lazy.Tabularizer(
        {"curve": "time_statistics"}, n_columns=3, remainder="drop"
    ).fit(context)
    one_at_a_time = [tab.transform(queries.iloc[[i]]) for i in range(10)]
    np.testing.assert_allclose(np.vstack(one_at_a_time), tab.transform(queries))


def test_an_encoder_given_is_cloned_and_a_name_builds_one(table):
    given = lazy.time.PowerSpectrum(n_octaves=3)
    tab = lazy.Tabularizer(
        {"curve": given, "notes": "text_statistics"},
        n_columns=None,
        remainder="drop",
    ).fit(table)
    encoders_used = list(tab.encoders_.values())
    assert encoders_used[0].get_params() == given.get_params()
    assert isinstance(encoders_used[1], lazy.text.Statistics)
    assert not hasattr(given, "_n_features_out")


def test_a_model_behind_it_predicts_and_a_search_tunes_it(table):
    table = table.drop(columns="cutout")
    y = 3 * table["number"] + np.random.default_rng(2).normal(0, 0.1, N_ROWS)
    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {"curve": "time_statistics", "notes": "text_hashing"},
            n_columns=3,
        ),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    )
    model.fit(table, y)
    assert model[-1].feature_names_in_[0] == "curve__pc0"
    assert model.predict_quantiles(table, [0.5]).shape == (N_ROWS, 1)
    search = model_selection.GridSearchCV(
        model, {"tabularizer__n_columns": [3, 4]}, cv=2
    ).fit(table, y)
    assert search.best_params_["tabularizer__n_columns"] in (3, 4)


class _Recording(lazy.text.Statistics):
    """Text statistics that count the items they encode."""

    def _encode(self, items):
        self.n_encoded_ = getattr(self, "n_encoded_", 0) + len(items)
        return super()._encode(items)


def test_fitting_in_a_pipeline_encodes_each_item_once(table):
    tab = lazy.Tabularizer({"notes": _Recording()}, remainder="drop")
    tab.fit_transform(table)
    assert tab.encoders_["notes"].n_encoded_ == N_ROWS


@pytest.mark.parametrize(
    ("params", "error", "message"),
    [
        ({"columns": ["curve"]}, TypeError, "columns must map a column"),
        ({"columns": {}}, ValueError, "at least one column"),
        ({"columns": {"curve": 3}}, TypeError, r"columns\['curve'\] must be"),
        (
            {"columns": {"curve": "times"}},
            lazy.UnknownNameError,
            "unknown encoder 'times';"
            " known: .'image', 'spectrum', 'text', 'time'",
        ),
        (
            {"columns": {"curve": "time_statistics"}, "n_columns": 0},
            ValueError,
            "n_columns must be a positive integer",
        ),
        (
            {"columns": {"curve": "time_statistics"}, "weights": "even"},
            ValueError,
            "weights must be 'equal', None or a list",
        ),
        (
            {
                "columns": {"curve": "time_statistics"},
                "weights": [1.0, 2.0, 3.0],
            },
            ValueError,
            "then one for the table, last: 2 numbers here",
        ),
        (
            {"columns": {"curve": "time_statistics"}, "weights": [0.0]},
            ValueError,
            "one positive number per column of items",
        ),
        (
            {"columns": {"curve": "time_statistics"}, "remainder": "keep"},
            ValueError,
            "remainder",
        ),
        (
            {"columns": {"curve": "time_statistics"}, "table": "drop"},
            ValueError,
            "table must be a lazy.Source or one of",
        ),
    ],
)
def test_bad_arguments_are_refused_at_fit_by_name(
    table, params, error, message
):
    with pytest.raises(error, match=message):
        lazy.Tabularizer(**params).fit(table[["number", "curve"]])


def test_a_short_context_keeps_fewer_components_and_says_so(table):
    few = table.copy()
    few.loc[5:, "notes"] = None
    # "frozen frozen" hashes as "frozen" does, a direction fewer.
    few.loc[3, "notes"] = "grid"
    tab = lazy.Tabularizer({"notes": "text_hashing"}, remainder="drop")
    with pytest.warns(lazy.LazyWarning, match="so they keep 4 columns"):
        out = tab.fit_transform(few)
    assert out.shape == (N_ROWS, 4)
    assert not out[:5].isna().any(axis=None)
    with pytest.raises(ValueError, match="has 1 rows with an item"):
        tab.fit(table.assign(notes=[*table["notes"][:1], *[None] * 39]))


class _ThreeDirections(lazy.time.Statistics):
    """A float32 network's embedding: 3 directions and a near-constant."""

    precision = np.float32

    def _encode(self, items):
        """Statistics times fixed loadings, the last column 5 ± 1 ulp."""
        loadings = np.random.default_rng(0).normal(size=(3, self._width()))
        rows = super()._encode(items)[:, :3] @ loadings
        ulp = np.spacing(np.float32(5.0))
        rows[:, -1] = 5.0 + (np.floor(rows[:, 0]) % 3 - 1) * ulp
        return rows.astype(np.float32)


def test_a_rank_deficient_embedding_keeps_no_columns_of_rounding(table):
    tab = lazy.Tabularizer(
        {"curve": _ThreeDirections()}, n_columns=6, remainder="drop"
    )
    with pytest.warns(lazy.LazyWarning, match="span only 3 directions"):
        out = tab.fit_transform(table)
    assert list(out.columns) == ["curve__pc0", "curve__pc1", "curve__pc2"]


def test_the_table_keeps_a_direction_below_float32_rounding(table):
    x = table["number"].to_numpy()
    z = np.random.default_rng(2).normal(size=N_ROWS)
    near = table[["curve"]].assign(a=x, b=x + 1e-7 * z)
    width = len(lazy.time.STATISTICS)
    tab = lazy.Tabularizer(
        {"curve": "time_statistics"}, n_columns=width + 1, weights=[1, 1e12]
    )
    assert "table__pc1" in tab.fit_transform(near).columns


def test_a_column_in_small_units_varies():
    values = np.random.default_rng(0).normal(size=(40, 2)) * 1e-17
    _, scale, varies = tabularizer._finite_moments(values, np.finfo(float).eps)
    assert varies.all()
    np.testing.assert_allclose(scale, values.std(axis=0))


def test_a_column_of_equal_values_is_constant_however_its_mean_rounds():
    # A 0/1 column with one 1, standardized: its 0s hold a value that
    # float64 does not, and their mean summed over 4,000 rows is 90 ulps
    # off, a scale ten times float64's rounding of it.
    x = np.zeros(5000)
    x[0] = 1
    z = (x - x.mean()) / x.std()
    rng = np.random.default_rng(0)
    values = np.column_stack([np.full(4000, z[1]), rng.normal(size=4000)])
    _, scale, varies = tabularizer._finite_moments(values, np.finfo(float).eps)
    np.testing.assert_array_equal(varies, [False, True])
    assert scale[0] == 1.0


def test_the_principal_components_are_scikit_learns_full_pca():
    rows = np.random.default_rng(0).normal(size=(60, 8)) * np.arange(1, 9)
    pca = decomposition.PCA(5, svd_solver="full").fit(rows)
    got = tabularizer._principal_components(rows, 5, np.finfo(float).eps)
    want = (pca.mean_, pca.components_, pca.explained_variance_)
    for got_array, want_array in zip(got, want, strict=True):
        np.testing.assert_array_equal(got_array, want_array)


def test_more_rows_never_drop_a_direction_above_rounding():
    rng = np.random.default_rng(0)
    # A second direction at 1e-4 of the first: a thousand times float32's
    # rounding, which a threshold that grew with the 5,000 rows would cut.
    rows = rng.normal(size=(5000, 4)) * [1.0, 1e-4, 0.0, 0.0]
    _, components, _ = tabularizer._principal_components(
        rows, 3, np.finfo(np.float32).eps
    )
    assert len(components) == 2


def test_a_constant_source_keeps_its_first_component():
    _, components, variances = tabularizer._principal_components(
        np.zeros((10, 4)), 3, np.finfo(float).eps
    )
    assert components.shape == (1, 4)
    np.testing.assert_array_equal(variances, [0.0])


def _press(rows, y, folds, n_components, scale=True):
    """PLS1's squared errors out of fold, by scikit-learn.

    Args:
        rows: Standardized rows, shape (n_rows, n_columns).
        y: Their targets, shape (n_rows,).
        folds: The rows each fold holds out.
        n_components: The most components.
        scale: Whether each fit standardizes its own rows.

    Returns:
        The sum of each fold's squared errors with ``a = 0, 1, ...,
        n_components`` components, shape (n_components + 1, n_folds); with
        none, a fold is predicted by the other rows' mean target.
    """
    every = np.arange(len(rows))
    press = np.empty((n_components + 1, len(folds)))
    for k, held in enumerate(folds):
        rest = np.setdiff1d(every, held)
        press[0, k] = ((y[held] - y[rest].mean()) ** 2).sum()
        for a in range(1, n_components + 1):
            pls = cross_decomposition.PLSRegression(a, scale=scale)
            guess = pls.fit(rows[rest], y[rest]).predict(rows[held])
            press[a, k] = ((y[held] - guess.ravel()) ** 2).sum()
    return press


def test_the_gains_are_the_slopes_of_the_concave_majorant_to_the_peak():
    # The first component predicts nothing alone, the second the most.
    slopes = tabularizer._concave_slopes(np.array([-0.01, 0.9, 0.95, 0.5]))
    np.testing.assert_allclose(slopes, [0.45, 0.45, 0.05], rtol=1e-12)
    assert not len(tabularizer._concave_slopes(np.array([-0.1, 0.0])))


def _fold_errors(q2, errors, n_folds=5):
    """Squared errors of folds of 4 rows each, with given Q^2 and spread.

    Args:
        q2: ``Q^2`` with ``a = 1, 2, ...`` components.
        errors: The standard error of each ``Q^2``.
        n_folds: The number of folds.

    Returns:
        A tuple (press, sizes) as ``_cross_validated_press`` gives it, of
        ``PRESS_0 = 20`` over 20 rows.
    """
    sizes = np.full(n_folds, 4.0)
    # Deviations of mean 0 and standard deviation 1 over the folds.
    unit = np.linspace(-1.0, 1.0, n_folds)
    unit = unit / unit.std(ddof=1)
    rows = [np.full(n_folds, 4.0)]
    for value, error in zip(q2, errors, strict=True):
        # A standard error of Q^2 of e: fold errors of spread e sqrt(K).
        rows.append(4.0 * (1.0 - value) + 4.0 * error * np.sqrt(n_folds) * unit)
    return np.array(rows), sizes


@pytest.mark.parametrize(
    ("q2", "errors", "kept"),
    [
        # The peak is 0.561; one standard error below it, 0.511, the first
        # component already lies.
        ([0.559, 0.524, 0.527, 0.534, 0.554, 0.561], [0.05] * 6, 1),
        # The second is more than one standard error below the fourth,
        # the third within one.
        ([0.2, 0.5, 0.68, 0.7], [0.05] * 4, 3),
        # Within one standard error of 0: nothing.
        ([0.04, 0.08, 0.06], [0.09] * 3, 0),
        # The first within one of the peak, but not one above 0.
        ([0.08, 0.15], [0.1, 0.1], 0),
    ],
)
def test_pls_keeps_the_fewest_components_within_one_standard_error(
    q2, errors, kept
):
    press, sizes = _fold_errors(q2, errors)
    chosen = tabularizer._chosen_q2(press, sizes)
    np.testing.assert_allclose(chosen, q2[:kept], rtol=1e-12)


@pytest.mark.parametrize(
    ("n_rows", "width", "tails"), [(50, 8, None), (30, 60, None), (40, 13, 2)]
)
def test_partial_least_squares_is_scikit_learns_on_the_standardized_rows(
    n_rows, width, tails
):
    rng = np.random.default_rng(5)
    draws = (
        rng.normal(size=(n_rows, width))
        if tails is None
        else rng.standard_t(tails, size=(n_rows, width))
    )
    X = draws @ rng.normal(size=(width, width))
    y = X @ rng.normal(size=width) + rng.normal(size=n_rows)
    rows = preprocessing.StandardScaler().fit_transform(X)
    eps = np.finfo(float).eps
    mean, rotations, gains = tabularizer._partial_least_squares(
        rows, y, 8, eps, np.random.default_rng(9)
    )
    assert gains.size and gains[0] > 0
    pls = cross_decomposition.PLSRegression(len(rotations), scale=False)
    pls.fit(rows, y)
    np.testing.assert_allclose(
        rotations, pls.x_rotations_.T, rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(
        (rows - mean) @ rotations.T, pls.transform(rows), rtol=0, atol=1e-10
    )
    # The squared errors out of fold, on the same folds, each fit on rows
    # standardized on their own, and the gains they give.
    target = tabularizer._unit_target(y)
    got, sizes = tabularizer._cross_validated_press(
        rows - rows.mean(axis=0), target, 8, eps, np.random.default_rng(9)
    )
    folds = tabularizer._folds(n_rows, np.random.default_rng(9))
    want = _press(rows, target, folds, len(got) - 1)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(sizes, [len(held) for held in folds])
    chosen = tabularizer._chosen_q2(got, sizes)
    np.testing.assert_array_equal(gains, tabularizer._concave_slopes(chosen))
    if tails is not None:
        # Heavy tails: the scale of all the rows is not each fold's.
        unscaled = _press(rows, target, folds, len(got) - 1, scale=False)
        assert np.abs(unscaled - want).max() > 1e-3


def test_pls_stops_at_rounding_and_not_before():
    rng = np.random.default_rng(0)
    # Sixteen factors and a little noise: every direction is above float32
    # rounding, though some covary little with the target.
    rows = rng.normal(size=(400, 16)) @ rng.normal(size=(16, 128))
    rows = rows + 0.1 * rng.normal(size=rows.shape)
    rows = preprocessing.StandardScaler().fit_transform(rows)
    y = rows[:, :5].sum(axis=1) + rng.normal(size=400)
    eps = np.finfo(np.float32).eps
    steps = tabularizer._nipals(rows, y - y.mean(), eps)
    assert len(list(itertools.islice(steps, 30))) == 30
    # Columns of rank 3 have three directions; the rest are rounding.
    rows = rng.normal(size=(60, 3)) @ rng.normal(size=(3, 10))
    rows = preprocessing.StandardScaler().fit_transform(rows)
    y = rows[:, 0] + rng.normal(size=60)
    steps = tabularizer._nipals(rows, y - y.mean(), np.finfo(float).eps)
    assert len(list(steps)) == 3


def test_partial_least_squares_of_a_constant_target_keeps_one_zero_weight():
    rows = np.random.default_rng(0).normal(size=(20, 4))
    _, rotations, gains = tabularizer._partial_least_squares(
        rows, np.full(20, 0.1), 3, np.finfo(float).eps, np.random.default_rng()
    )
    np.testing.assert_array_equal(rotations, np.zeros((1, 4)))
    np.testing.assert_array_equal(gains, [0.0])


def test_pls_keeps_a_low_variance_direction_that_predicts_and_pca_does_not():
    rng = np.random.default_rng(6)
    # Six columns of one strong factor, each with a noise of its own; the
    # target is the difference of the first two noises, a direction of
    # 1/100 of the factor's variance.
    factor, noise = rng.normal(size=(200, 1)), rng.normal(size=(200, 6))
    embedding = 10 * factor + noise
    y = noise[:, 0] - noise[:, 1] + 0.1 * rng.normal(size=200)
    standardized = preprocessing.StandardScaler().fit_transform(embedding)
    truth = standardized @ np.array([1.0, -1.0, 0, 0, 0, 0])
    frame = pd.DataFrame({"x": [row.reshape(1, 1, 6) for row in embedding]})
    explained = {}
    for reducer in ("pca", "pls"):
        tab = lazy.Tabularizer(
            {"x": lazy.image.Pixels(size=1, n_channels=6)},
            n_columns=2,
            reducer=reducer,
            table="reduce",
            statistics=False,
        )
        columns = tab.fit_transform(frame, y).to_numpy()
        fit = linear_model.LinearRegression().fit(columns, truth)
        explained[reducer] = fit.score(columns, truth)
    # The share of the direction's variance that the two columns span.
    assert explained["pls"] > 0.98
    assert explained["pca"] < 0.5


def _standardized(table, column, encoder):
    """A column's embedding, standardized, and its number that vary."""
    scaler = preprocessing.StandardScaler()
    rows = scaler.fit_transform(encoder.fit_transform(table[column]))
    return rows, int((scaler.var_ > 0).sum())


def _two_predictive_sources(n_rows=100):
    """Two sources whose directions of every variance predict the target.

    Each has latent columns of spreads from large to small, rotated; the
    target reads several of each, so PLS needs more than one component.

    Returns:
        A tuple (frame, y, columns, rows): both sources, as images of one
        pixel; the target; the Tabularizer's columns of them; and each
        source's standardized rows.
    """
    rng = np.random.default_rng(3)
    sources, latents = [], []
    for width, spreads in ((8, (4, 0.25)), (6, (3, 0.3))):
        rotation, _ = np.linalg.qr(rng.normal(size=(width, width)))
        latent = rng.normal(size=(n_rows, width)) * np.geomspace(
            *spreads, width
        )
        sources.append(latent @ rotation.T)
        latents.append(latent)
    y = latents[0][:, :4] @ [0.25, 0.5, 1, 2] + latents[1][:, :3] @ [
        0.3,
        0.6,
        1.5,
    ]
    y = y + 0.3 * rng.normal(size=n_rows)
    frame = pd.DataFrame(
        {
            name: [row.reshape(1, 1, -1) for row in values]
            for name, values in zip(("a", "b"), sources, strict=True)
        }
    )
    columns = {
        "a": lazy.image.Pixels(size=1, n_channels=8),
        "b": lazy.image.Pixels(size=1, n_channels=6),
    }
    rows = [preprocessing.StandardScaler().fit_transform(x) for x in sources]
    return frame, y, columns, rows


@pytest.mark.parametrize(
    ("weights", "totals"),
    [
        ("equal", (1.0, 1.0)),
        (None, (8.0, 6.0)),
        ([4.0, 0.25, 1.0], (4.0, 0.25)),
    ],
)
def test_pls_ranks_the_weighted_gains_of_each_source_out_of_fold(
    weights, totals
):
    frame, y, columns, sources = _two_predictive_sources()
    tab = lazy.Tabularizer(
        columns,
        n_columns=4,
        weights=weights,
        reducer="pls",
        table="reduce",
        statistics=False,
    ).fit(frame, y)
    out = tab.transform(frame)
    ranked, scores = [], {}
    target = tabularizer._unit_target(y)
    for place, (column, rows) in enumerate(zip(columns, sources, strict=True)):
        # A source's folds are drawn from random_state, None as 0, and its
        # place in columns.
        folds = tabularizer._folds(len(y), np.random.default_rng([0, place]))
        press = _press(rows, target, folds, 4)
        sizes = np.array([len(held) for held in folds], dtype=float)
        gains = tabularizer._concave_slopes(
            tabularizer._chosen_q2(press, sizes)
        )
        assert len(gains) >= 2
        pls = cross_decomposition.PLSRegression(len(gains), scale=False)
        scores[column] = pls.fit(rows, y).transform(rows)
        ranked += [
            (np.inf if j == 0 else totals[place] * value, column, j)
            for j, value in enumerate(gains)
        ]
    kept = sorted(ranked, key=lambda entry: -entry[0])[:4]
    expected = sorted((column, j) for _, column, j in kept)
    assert list(out.columns) == [f"{column}__pls{j}" for column, j in expected]
    for name, (column, j) in zip(out.columns, expected, strict=True):
        np.testing.assert_allclose(
            out[name], scores[column][:, j], rtol=0, atol=1e-10
        )


def test_pls_fits_each_embedding_on_the_targets_of_its_rows(table):
    gappy = table[["curve"]].copy()
    gappy.loc[[3, 8, 20], "curve"] = None
    present = gappy["curve"].notna().to_numpy()
    rows, _ = _standardized(gappy[present], "curve", lazy.time.Statistics())
    y = np.random.default_rng(8).normal(size=N_ROWS)
    y[present] += 2 * rows[:, 1]
    tab = lazy.Tabularizer(
        {"curve": "time_statistics"},
        n_columns=4,
        reducer="pls",
        remainder="drop",
    ).fit(gappy, y)
    out = tab.transform(gappy)
    assert out[~present].isna().all(axis=None)
    pls = cross_decomposition.PLSRegression(out.shape[1], scale=False)
    np.testing.assert_allclose(
        out[present],
        pls.fit(rows, y[present]).transform(rows),
        rtol=0,
        atol=1e-10,
    )


def _signal_and_noise(n_rows, n_noise):
    """A source of five columns that predict, and one of noise.

    Returns:
        A tuple (frame, y, columns): both sources, as images of one
        pixel; a target that two of the five columns predict with an R^2
        of about 0.8; and the Tabularizer's columns of them.
    """
    rng = np.random.default_rng(10)
    signal = rng.normal(size=(n_rows, 5))
    noise = rng.normal(size=(n_rows, n_noise))
    y = signal[:, 0] + signal[:, 1] + 0.7 * rng.normal(size=n_rows)
    frame = pd.DataFrame(
        {
            name: [row.reshape(1, 1, -1) for row in values]
            for name, values in (("signal", signal), ("noise", noise))
        }
    )
    columns = {
        "signal": lazy.image.Pixels(size=1, n_channels=5),
        "noise": lazy.image.Pixels(size=1, n_channels=n_noise),
    }
    return frame, y, columns


def test_pls_gives_a_noise_source_no_column_for_fitting_the_context():
    # 300 columns of noise fit 100 targets well in sample, and not at all
    # out of fold.
    frame, y, columns = _signal_and_noise(100, 300)
    tab = lazy.Tabularizer(
        columns, n_columns=6, reducer="pls", table="reduce", statistics=False
    )
    with pytest.warns(lazy.LazyWarning, match=r"no column of \['noise'\]"):
        tab.fit(frame, y)
    names = [name.split("__")[0] for name in tab.get_feature_names_out()]
    assert names.count("signal") >= 2 and names.count("noise") == 0


def test_pls_refuses_a_source_of_noise_in_most_draws():
    eps = np.finfo(float).eps
    n_kept = 0
    for seed in range(50):
        rng = np.random.default_rng(seed)
        rows = preprocessing.StandardScaler().fit_transform(
            rng.normal(size=(40, 13))
        )
        y = rng.normal(size=40)
        _, _, gains = tabularizer._partial_least_squares(rows, y, 5, eps, rng)
        n_kept += gains.max() > 0
    # These 50 draws keep none; 18 of the first 1000 keep a column.
    assert n_kept <= 5


def test_pls_keeps_nothing_of_a_source_with_too_few_rows_to_cross_validate():
    frame, y, columns, _ = _two_predictive_sources()
    # The first source is present in 19 rows: one fewer than four a fold.
    frame.loc[19:, "a"] = None
    with pytest.warns(
        lazy.LazyWarning,
        match=r"no column of \['a'\], which have fewer than 20 rows",
    ):
        tab = lazy.Tabularizer(
            columns,
            n_columns=4,
            reducer="pls",
            table="reduce",
            statistics=False,
        )
        names = tab.fit(frame, y).get_feature_names_out()
    assert names[0] == "b__pls0"
    assert all(name.startswith("b__") for name in names)


def test_pls_with_no_source_that_predicts_falls_back_to_pca_and_says_so():
    frame, _, columns = _signal_and_noise(100, 30)
    frame.loc[[3, 11], "signal"] = None
    y = np.random.default_rng(11).normal(size=100)
    tab = lazy.Tabularizer(
        columns, n_columns=4, reducer="pls", table="reduce", statistics=False
    )
    with pytest.warns(
        lazy.LazyWarning,
        match=r"reducer='pls' keeps no column of \['signal', 'noise'\].*as it"
        r" keeps no column of any source it reduces, they are reduced by"
        r" 'pca'",
    ):
        out = tab.fit_transform(frame, y)
    # Each source's principal components, as reducer="pca" gives them,
    # in place of a column of zeros, which a model reads as no feature.
    expected = lazy.Tabularizer(
        columns, n_columns=4, table="reduce", statistics=False
    ).fit_transform(frame)
    pd.testing.assert_frame_equal(out, expected)
    assert tab.methods_ == {
        ("items", "signal"): ("pca", 3),
        ("items", "noise"): ("pca", 1),
    }
    # A missing item is NaN in its own columns, as for PCA.
    assert out.loc[[3, 11], ["signal__pc0", "signal__pc1"]].isna().all(None)


def test_pls_with_no_source_that_predicts_beside_a_passing_one_takes_pca():
    frame, _, columns = _signal_and_noise(100, 30)
    y = np.random.default_rng(11).normal(size=100)
    # The noise passes unchanged; the signal, reduced, predicts nothing.
    budgets = {"signal": 2, "noise": None}

    def budgeted(reducer):
        return lazy.Tabularizer(
            {
                column: lazy.Source(encoder, columns=budgets[column])
                for column, encoder in columns.items()
            },
            n_columns=2,
            reducer=reducer,
            table="reduce",
            statistics=False,
        )

    tab = budgeted("pls")
    with pytest.warns(lazy.LazyWarning, match="reduced by 'pca' instead"):
        out = tab.fit_transform(frame, y)
    # The signal's 2 principal components, then the 30 columns of noise.
    assert out.shape == (100, 32)
    assert tab.components_.shape == (2, 35)
    assert tab.methods_["items", "signal"] == ("pca", 2)
    pd.testing.assert_frame_equal(out, budgeted("pca").fit_transform(frame))
    torch = pytest.importorskip("torch")
    leaves, through, _ = tab._leaves(frame, frame, False, "t")
    forward = tab._forward_leaves(
        [torch.as_tensor(leaf.queries) for leaf in leaves], through
    )
    np.testing.assert_allclose(
        forward.detach().numpy(), out.to_numpy(), rtol=1e-12, atol=1e-12
    )


def test_pls_with_no_source_that_predicts_beside_a_kept_table_takes_pca():
    frame, _, columns = _signal_and_noise(100, 30)
    frame["number"] = np.arange(100.0)
    y = np.random.default_rng(11).normal(size=100)
    tab = lazy.Tabularizer(
        columns, n_columns=4, reducer="pls", table="keep", statistics=False
    )
    with pytest.warns(lazy.LazyWarning, match="reduced by 'pca' instead"):
        out = tab.fit_transform(frame, y)
    expected = lazy.Tabularizer(
        columns, n_columns=4, table="keep", statistics=False
    ).fit_transform(frame)
    pd.testing.assert_frame_equal(out, expected)
    assert list(out.columns)[-1] == "remainder__number"


@pytest.mark.parametrize("table", ["reduce", "corr", "keep"])
def test_pls_that_keeps_nothing_takes_pca_whatever_is_beside_it(table):
    frame, _, columns = _signal_and_noise(100, 30)
    frame["number"] = np.arange(100.0)
    y = np.random.default_rng(11).normal(size=100)
    options = {"n_columns": 6, "table": table, "statistics": False}
    tab = lazy.Tabularizer(columns, reducer="pls", **options)
    with pytest.warns(lazy.LazyWarning, match="reduced by 'pca' instead"):
        out = tab.fit_transform(frame, y)
    # The embeddings take their principal components, as with "pca", and
    # never leave the table, selected or kept, the whole output.
    expected = lazy.Tabularizer(columns, **options).fit_transform(frame, y)
    pd.testing.assert_frame_equal(out, expected)
    assert {tab.methods_["items", c][0] for c in columns} == {"pca"}
    assert sum(tab.methods_["items", c][1] for c in columns) >= 2


def test_pls_predicts_as_well_beside_columns_constant_in_each_fold():
    # A column that predicts and thirty 0/1 columns with one 1 each, all
    # standardized on every row. A fold that holds out a 1 fits on equal
    # values, which must read as constant and not standardize the held-out
    # 1 to about 1e17.
    n_rows = 2000
    rng = np.random.default_rng(12)
    x = rng.normal(size=n_rows)
    rare = np.zeros((n_rows, 30))
    ones = rng.choice(n_rows, 30, replace=False)
    rare[ones, np.arange(30)] = 1
    y = x + 2 * rng.normal(size=n_rows)
    eps = np.finfo(float).eps
    values = np.column_stack([x, rare])
    mean, scale, _ = tabularizer._finite_moments(values, eps)
    rows = (values - mean) / scale
    assert all(
        np.isin(ones, held).any()
        for held in tabularizer._folds(n_rows, np.random.default_rng(1))
    )
    _, _, gains = tabularizer._partial_least_squares(
        rows, y, 4, eps, np.random.default_rng(1)
    )
    _, _, alone = tabularizer._partial_least_squares(
        rows[:, :1], y, 4, eps, np.random.default_rng(1)
    )
    # Q^2 is about 0.2 alone; over draws 12 to 21 the rare columns move
    # it by at most 0.0003.
    assert len(gains) == 1
    assert gains[0] > 0
    assert abs(gains.sum() - alone.sum()) < 0.01


@pytest.mark.parametrize("scale", [1e160, 1e-170])
def test_pls_of_a_target_at_an_extreme_scale_is_that_of_the_target(scale):
    frame, y, columns = _signal_and_noise(60, 3)
    tab = lazy.Tabularizer(columns, n_columns=3, reducer="pls")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        want = tab.fit_transform(frame, y)
        got = sklearn_base.clone(tab).fit_transform(frame, scale * y)
    pd.testing.assert_frame_equal(
        got, want, check_exact=False, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("y", [None, np.r_[np.nan, np.zeros(N_ROWS - 1)]])
def test_pls_refuses_missing_targets_where_it_reduces(table, y):
    columns = {"curve": "time_statistics"}
    numbers = table[["number", "curve"]]
    with pytest.raises(ValueError, match="reducer='pls' needs the targets"):
        lazy.Tabularizer(columns, n_columns=4, reducer="pls").fit(numbers, y)
    # Sources that pass unchanged need no target.
    lazy.Tabularizer(columns, n_columns=None, reducer="pls").fit(numbers, y)


@pytest.mark.parametrize(
    ("weights", "n_columns", "remainder", "counts"),
    [
        ("equal", 7, "drop", {"curve": 4, "cutout": 3}),
        ([3.0, 1.0, 1.0], 8, "drop", {"curve": 6, "cutout": 2}),
        # The table is narrower than its share, and keeps both columns.
        (
            [1.0, 1.0, 10.0],
            6,
            "passthrough",
            {"curve": 2, "cutout": 2, "table": 2},
        ),
    ],
)
def test_random_directions_share_the_columns_in_proportion_to_the_weights(
    table, weights, n_columns, remainder, counts
):
    tab = lazy.Tabularizer(
        {"curve": "time_statistics", "cutout": "image_pixels"},
        n_columns=n_columns,
        weights=weights,
        reducer="random",
        remainder=remainder,
        table="reduce",
        statistics=False,
    ).fit(
        table[["curve", "cutout"]].assign(
            a=np.arange(N_ROWS) % 5, b=table["number"]
        )
    )
    names = [name.split("__")[0] for name in tab.get_feature_names_out()]
    assert {name: names.count(name) for name in set(names)} == counts


def test_random_directions_are_orthonormal_and_seeded_by_random_state(table):
    def fitted(**params):
        tab = lazy.Tabularizer(
            {"notes": "text_hashing", "curve": "time_statistics"},
            n_columns=8,
            reducer="random",
            remainder="drop",
            **params,
        )
        return tab.fit(table)

    tab = fitted(random_state=3)
    for source in (0, 1):
        rows = tab.components_[tab.blocks_ == source]
        np.testing.assert_allclose(
            rows @ rows.T, np.eye(len(rows)), rtol=0, atol=1e-12
        )
    again = sklearn_base.clone(tab).fit(table)
    assert again.get_params()["random_state"] == 3
    np.testing.assert_array_equal(again.transform(table), tab.transform(table))
    np.testing.assert_array_equal(
        fitted().components_, fitted(random_state=0).components_
    )
    assert not np.allclose(fitted(random_state=4).components_, tab.components_)
    # A column's directions are drawn by its place in columns, so a refit
    # without the notes, as attributions make, keeps those of the curve.
    reading = _reading.reading(tab, {}).fit(table.drop(columns="notes"))
    curve = tab.components_[tab.blocks_ == 1][:, tab.mean_.size - 13 :]
    alone = reading.components_[:, :13]
    np.testing.assert_array_equal(alone[: len(curve)], curve)


def test_a_failed_svd_driver_falls_back_to_gesvd_and_reduces_the_same(
    monkeypatch,
):
    rows = np.random.default_rng(0).normal(size=(60, 8)) * np.arange(1, 9)
    expected = tabularizer._principal_components(rows, 5, np.finfo(float).eps)
    default_svd = linalg.svd
    drivers = []

    def gesdd_fails(*args, lapack_driver="gesdd", **kwargs):
        drivers.append(lapack_driver)
        if lapack_driver == "gesdd":
            raise np.linalg.LinAlgError("SVD did not converge")
        return default_svd(*args, lapack_driver=lapack_driver, **kwargs)

    monkeypatch.setattr(linalg, "svd", gesdd_fails)
    fallback = tabularizer._principal_components(rows, 5, np.finfo(float).eps)
    assert drivers == ["gesdd", "gesvd"]
    for got, want in zip(fallback, expected, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("name", ["flux__g", "remainder", "verbose"])
def test_any_column_name_works_and_names_its_output(table, name):
    renamed = table[["number", "curve"]].rename(columns={"curve": name})
    tab = lazy.Tabularizer({name: "time_statistics"}, n_columns=None)
    names = tab.fit(renamed).get_feature_names_out()
    assert names[0] == f"{name}__time_statistics_mean"
    assert names[-1] == "remainder__number"


def test_a_column_of_items_named_table_beside_a_table_is_refused(table):
    renamed = table[["number", "curve"]].rename(columns={"curve": "table"})
    tab = lazy.Tabularizer({"table": "time_statistics"}, n_columns=2)
    with pytest.raises(ValueError, match="'table'"):
        tab.fit(renamed)
    tab.set_params(remainder="drop").fit(renamed)


def test_two_output_columns_of_one_name_are_refused(table):
    # A column of items "remainder", reduced to remainder__pc0, beside the
    # table's "pc0", which passes as remainder__pc0.
    renamed = table[["curve", "number"]].rename(
        columns={"curve": "remainder", "number": "pc0"}
    )
    tab = lazy.Tabularizer(
        {"remainder": "time_statistics"}, n_columns=1, table="keep"
    )
    with pytest.raises(ValueError, match=r"several columns \['remainder__pc0"):
        tab.fit(renamed)
    with pytest.raises(exceptions.NotFittedError):
        tab.transform(renamed)


def test_an_integer_label_of_a_dataframe_is_a_label_not_a_position(table):
    labelled = table[["notes", "curve"]].set_axis([1, 0], axis=1)
    tab = lazy.Tabularizer(
        {0: "time_statistics"}, n_columns=None, remainder="drop"
    )
    np.testing.assert_array_equal(
        tab.fit_transform(labelled),
        lazy.time.Statistics().fit_transform(table["curve"]),
    )
    with pytest.raises(ValueError, match="names 2, which is not a column"):
        lazy.Tabularizer({2: "time_statistics"}).fit(labelled)


def test_a_failed_fit_leaves_the_tabularizer_unfitted(table):
    tab = lazy.Tabularizer({"curve": "time_statistics"})
    tab.fit(table[["number", "curve"]])
    with pytest.raises(ValueError, match="remainder"):
        tab.set_params(remainder="keep").fit(table)
    with pytest.raises(exceptions.NotFittedError):
        tab.transform(table)
    tab.set_params(remainder="passthrough").fit(table[["number", "curve"]])
    with pytest.raises(ValueError, match="at least one column"):
        tab.set_params(columns={}).fit(table)
    with pytest.raises(exceptions.NotFittedError):
        tab.transform(table)
    refit = tab.set_params(columns={1: "time_statistics"}, remainder="drop")
    refit.fit(table.to_numpy())
    assert not hasattr(refit, "feature_names_in_")


def test_each_modality_names_a_registered_encoder_of_its_own():
    assert set(encoders.DEFAULT_ENCODERS) == set(encoders.MODALITIES)
    for modality in encoders.MODALITIES:
        assert encoders.get_encoder(modality).modality == modality


def test_a_fitted_tabularizer_pickles(table):
    tab = lazy.Tabularizer({"curve": "time_statistics"}, n_columns=2)
    table = table[["number", "curve"]]
    tab.fit(table)
    again = pickle.loads(pickle.dumps(tab))
    pd.testing.assert_frame_equal(again.transform(table), tab.transform(table))


def test_a_transformer_of_the_remainder_is_cloned_fitted_and_named(table):
    scaler = preprocessing.StandardScaler()
    tab = lazy.Tabularizer(
        {"curve": "time_statistics", "notes": "text", "cutout": "image_pixels"},
        n_columns=None,
        remainder=scaler,
    )
    tab.set_params(columns={"curve": "time_statistics"})
    out = tab.fit_transform(table[["number", "curve"]])
    assert list(out.columns)[-1] == "remainder__number"
    assert out["remainder__number"].std(ddof=0) == pytest.approx(1.0)
    assert not hasattr(scaler, "mean_")


def test_a_table_with_other_columns_is_refused_at_transform(table):
    table = table[["number", "curve"]]
    tab = lazy.Tabularizer({"curve": "time_statistics"}).fit(table)
    with pytest.raises(ValueError, match="feature names"):
        tab.transform(table.rename(columns={"number": "count"}))


def test_a_remainder_transformer_without_names_keeps_the_columns_names():
    frame = pd.DataFrame(
        {"notes": ["a b", "c d", "e f", "g h"], "num": [1.0, 2.0, 3.0, 4.0]}
    )
    out = lazy.Tabularizer(
        {"notes": "text_hashing"},
        n_columns=None,
        remainder=preprocessing.FunctionTransformer(np.log1p),
    ).fit_transform(frame)
    assert list(out.columns)[-1] == "remainder__num"
    np.testing.assert_allclose(out["remainder__num"], np.log1p(frame["num"]))


def test_a_remainder_transformer_is_skipped_when_no_column_is_left():
    frame = pd.DataFrame({"notes": ["a b", "c d", "e f", "g h"]})
    tab = lazy.Tabularizer(
        {"notes": "text_hashing"},
        n_columns=2,
        remainder=preprocessing.StandardScaler(),
    )
    out = tab.fit_transform(frame)
    assert list(out.columns) == ["notes__pc0", "notes__pc1"]
    assert tab.transform(frame).shape == (4, 2)


def test_columns_that_pass_through_are_named_by_their_integer_labels():
    frame = pd.DataFrame({10: ["a b", "c d", "e f", "g h"], 20: [1.0, 2, 3, 4]})
    out = lazy.Tabularizer({10: "text_hashing"}, n_columns=None).fit_transform(
        frame
    )
    assert list(out.columns)[-1] == "remainder__20"


@pytest.mark.parametrize("seed", ["a", 1.5, -1])
def test_a_random_state_that_is_no_seed_is_refused(seed):
    frame = pd.DataFrame({"notes": ["a b", "c d", "e f"]})
    tab = lazy.Tabularizer({"notes": "text_hashing"}, random_state=seed)
    with pytest.raises((TypeError, ValueError), match="random_state"):
        tab.fit(frame)


def _curves():
    """Each of 120 rows a series of six values, as an image of one pixel."""
    rng = np.random.default_rng(0)
    curves = rng.normal(size=(120, 6))
    return pd.DataFrame(
        {
            "curve": [curve.reshape(1, 1, 6) for curve in curves],
            "number": rng.normal(size=120),
        }
    )


def _reducing(**reducer):
    """A Tabularizer of the curves, reduced to 3 columns."""
    return lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        n_columns=3,
        reducer=encoders.AdaptiveReducer(**reducer) if reducer else "pca",
    )


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"hidden": 0}, "hidden == 0, must be >= 1"),
        ({"n_steps": -1}, "n_steps == -1, must be >= 0"),
        ({"learning_rate": 0.0}, "learning_rate == 0.0, must be > 0"),
        ({"validation_fraction": 1.0}, "validation_fraction == 1.0, must"),
        (
            {"validation_fraction": 0.6, "query_fraction": 0.5},
            "must be below 1, to leave support rows",
        ),
        ({"random_state": -1}, "random_state == -1, must be >= 0"),
        ({"block_dropout": 1.0}, "block_dropout == 1.0, must be < 1"),
        ({"network": "cnn"}, "network must be 'mlp' or a torch.nn.Module"),
        ({"architecture": "deep"}, "architecture must be one of"),
        ({"weight_decay": -1.0}, "weight_decay == -1.0, must be >= 0"),
    ],
)
def test_a_bad_setting_of_the_adaptive_reducer_is_refused_by_name(
    params, message
):
    with pytest.raises(ValueError, match=message):
        _reducing(**params).fit(_curves())


def test_outside_a_pipeline_the_mlp_is_pca_and_standard_numbers_and_pickles():
    X = _curves()
    tab = _reducing(n_steps=3).fit(X)
    assert tab.trains_through_model and not hasattr(tab, "history_")
    out, pca = tab.transform(X), _reducing().fit(X).transform(X)
    assert out.shape == (len(X), 3)
    np.testing.assert_allclose(out, pca)
    again = pickle.loads(pickle.dumps(tab))
    pd.testing.assert_frame_equal(again.transform(X), tab.transform(X))


class _LeftPaddedStatistics(lazy.time.Statistics):
    """Series statistics whose forward reads series padded on the left."""

    pads_items = "left"

    def _array(self, item):
        """One series, ``NaN`` for a missing value."""
        return np.asarray(item, dtype=float)


def test_a_leaf_of_series_without_context_rows_has_their_mean_as_baseline():
    generator = np.random.default_rng(10)
    series = [generator.normal(size=n).cumsum() for n in (20, 30, 25, 40, 12)]
    series[1][4] = np.nan
    X = pd.DataFrame({"curve": series[:2]})
    context = pd.DataFrame({"curve": series[2:]})
    tab = lazy.Tabularizer(
        {"curve": _LeftPaddedStatistics()}, remainder="drop"
    ).fit(context)
    (stacked,), _, _ = tab._leaves(X, context, True, "t", True)
    (leaf,), _, _ = tab._leaves(X, context, True, "t", False)
    assert stacked.context.shape == (3, 40) and stacked.baselines is None
    assert leaf.context is None and leaf.queries.shape == (2, 30)
    # The mean that the stacked context gives, at the rows' 30 positions.
    mean = lazy.interp._observed_mean(stacked.context)[-30:]
    np.testing.assert_allclose(leaf.baselines, np.broadcast_to(mean, (2, 30)))


def test_a_constant_tabular_column_keeps_a_scale_of_one():
    # 0.1 is not exact in binary, so its mean rounds and leaves the
    # column a tiny scale, which would blow up any other value.
    tab = _reducing(n_steps=0).fit(_curves().assign(number=0.1))
    np.testing.assert_array_equal(tab.remainder_scale_, [1.0])
    out = tab.transform(_curves().assign(number=0.2))
    assert np.abs(out.to_numpy()).max() < 1e3


def test_a_constant_table_column_beside_a_category_has_no_budget_share():
    # A category makes the table's array C-ordered, whose column sums
    # round row by row: 0.1 over 4,000 rows had a scale of 5.6e-15.
    n_rows = 4000
    rng = np.random.default_rng(0)
    words = np.array(["alpha beta", "gamma delta", "eps zeta", "eta theta"])
    frame = pd.DataFrame(
        {
            "notes": words[rng.integers(0, 4, n_rows)],
            "number": np.full(n_rows, 0.1),
            "other": rng.normal(size=n_rows),
            "kind": pd.Categorical(rng.choice(list("abc"), n_rows)),
        }
    )
    tab = lazy.Tabularizer({"notes": "text_hashing"}, n_columns=3).fit(frame)
    assert tab.remainder_scale_[0] == 1.0
    out = tab.transform(frame.assign(number=0.2))
    assert np.abs(out.to_numpy(dtype=float)).max() < 1e3


def test_an_infinite_tabular_value_stays_in_its_own_column():
    X = _curves().assign(other=np.linspace(0.0, 1.0, 120))
    tab = _reducing(n_steps=0).fit(X)
    row = X.iloc[:1].assign(number=np.inf, other=-np.inf)
    out = tab.transform(row)
    curve = [name for name in out.columns if name.startswith("curve__")]
    assert np.isfinite(out[curve].to_numpy()).all()


def test_a_bool_tabular_column_is_read_as_numbers():
    flags = _curves().assign(flag=np.arange(120) % 2 == 0)
    out = _reducing(n_steps=0).fit(flags).transform(flags)
    assert any(name.startswith("table__") for name in out.columns)
    assert np.isfinite(out.to_numpy()).all()


def _typed(table):
    """The table's number and notes, a category and a constant column."""
    kinds = pd.Categorical(list("pqrst") * (N_ROWS // 5 + 1))[:N_ROWS]
    return table[["number", "notes"]].assign(kind=kinds, one=1.0)


def test_a_reduced_table_reads_by_its_fitted_columns(table):
    typed = _typed(table)
    tab = lazy.Tabularizer({"notes": "text_hashing"}, n_columns=3)
    tab.fit(typed)
    # A number that arrives as an object, and a missing category.
    odd = typed.iloc[:2].astype({"number": object})
    odd.iloc[0, 0] = None
    odd["kind"] = odd["kind"].astype(object)
    odd.iloc[1, 2] = None
    assert np.isfinite(tab.transform(odd).to_numpy()).all()
    # An absent category, as frozen attributions feed it: float NaN.
    absent = typed.assign(kind=np.nan)
    assert np.isfinite(tab.transform(absent).to_numpy()).all()


def test_a_category_counts_as_one_column_in_the_weights(table):
    tab = lazy.Tabularizer({"notes": "text_hashing"}, n_columns=3)
    tab.fit(_typed(table))
    # The number and the category vary, the constant does not: two.
    np.testing.assert_allclose(tab.weights_[-1], 1 / np.sqrt(2))


def test_a_table_with_nothing_that_varies_takes_no_column(table):
    constant = table[["number", "notes"]].assign(number=1.0)
    tab = lazy.Tabularizer({"notes": "text_hashing"}, n_columns=3)
    out = tab.fit(constant).transform(constant)
    assert not any(name.startswith("table__") for name in out.columns)
    assert out.shape[1] == 3


def test_a_sparse_categorical_encoder_is_read_dense(table):
    tab = lazy.Tabularizer(
        {"notes": "text_hashing"},
        n_columns=3,
        categorical_encoder=preprocessing.OneHotEncoder(
            handle_unknown="ignore"
        ),
    )
    out = tab.fit(_typed(table)).transform(_typed(table))
    assert np.isfinite(out.to_numpy()).all()


def test_a_table_that_is_not_reduced_is_not_encoded(table):
    mixed = table[["number", "notes"]].assign(odd=["a", 1] * (N_ROWS // 2))
    tab = lazy.Tabularizer({"notes": "text_hashing"}, n_columns=None)
    out = tab.fit(mixed).transform(mixed)
    assert out["remainder__odd"].tolist() == mixed["odd"].tolist()


def test_a_categorical_encoder_that_is_not_a_transformer_is_refused(table):
    tab = lazy.Tabularizer(
        {"notes": "text_hashing"}, categorical_encoder="onehot"
    )
    with pytest.raises(ValueError, match="categorical_encoder must be"):
        tab.fit(table[["number", "notes"]])


# The noise floor (#696).


def _spiked(n_rows, width, rank, seed):
    """Rows of ``rank`` strong directions plus unit noise.

    Args:
        n_rows: The rows.
        width: The columns.
        rank: The planted directions, each of variance about 4 * width
            spread over the columns, far above the noise edge; 0 for pure
            noise.
        seed: The seed of the draws.

    Returns:
        The rows, shape (n_rows, width).
    """
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=(n_rows, rank)) @ (
        2 * rng.normal(size=(rank, width))
    )
    return signal + rng.normal(size=(n_rows, width))


def _embedded(**sources):
    """Encoders and a table of vectors that pass as their own embeddings.

    Args:
        **sources: Each column's rows, shape (n_rows, width).

    Returns:
        A tuple (columns, X): the Tabularizer's ``columns`` and the table,
        one vector per row and column.
    """
    columns = {
        name: _reading._Embedding(
            names=tuple(f"x{j}" for j in range(rows.shape[1]))
        )
        for name, rows in sources.items()
    }
    return columns, pd.DataFrame({k: list(v) for k, v in sources.items()})


@pytest.mark.parametrize(
    ("n_varying", "n_rows", "edge"),
    [(199, 200, 4.0), (796, 200, 9.0), (25, 101, 2.25), (1, 2, 4.0)],
)
def test_the_noise_edge_is_one_plus_root_columns_over_dof_squared(
    n_varying, n_rows, edge
):
    # (1 + sqrt(m / (n - 1)))**2: r = 1, 4 and 1/4 give 4, 9 and 9/4.
    assert tabularizer._noise_edge(n_varying, n_rows) == edge


def test_the_eigenvalues_are_read_in_units_of_the_mean_column_variance():
    rows = _spiked(300, 40, 3, seed=0)
    z = (rows - rows.mean(axis=0)) / rows.std(axis=0)
    mean, _, variances = tabularizer._principal_components(
        z, 40, np.finfo(float).eps
    )
    total = float(np.square(z - mean).sum()) / 299
    got = tabularizer._above_noise(variances, total, 40, 300)
    assert got == (3, tabularizer._noise_edge(40, 300))
    # Scaling every column by 2 scales the unit too.
    assert tabularizer._above_noise(4 * variances, 4 * total, 40, 300) == got


def test_a_variance_just_above_or_below_the_edge_is_kept_or_cut():
    # 4 columns, 101 rows: the edge is (1 + sqrt(4 / 100))**2 = 1.44, in
    # units of the mean variance, 10 / 4 here.
    unit, edge = 2.5, 1.44
    assert tabularizer._noise_edge(4, 101) == pytest.approx(edge, abs=1e-15)
    for second, kept in ((edge * unit * (1 + 1e-9), 2), (edge * unit, 1)):
        variances = np.array([5.0, second, 0.1])
        got = tabularizer._above_noise(variances, 10.0, 4, 101)
        assert got[0] == kept


def test_too_few_rows_or_no_varying_column_keeps_every_component():
    variances = np.array([3.0, 1.0])
    assert tabularizer._above_noise(variances, 4.0, 3, 1) == (2, None)
    assert tabularizer._above_noise(variances, 4.0, 0, 50) == (2, None)
    assert tabularizer._above_noise(variances, 0.0, 3, 50) == (2, None)


def test_pure_noise_keeps_only_its_first_component_above_the_floor():
    # Over 300 seeds each, no second eigenvalue of noise passed the edge
    # at 400 x 60, 1,000 x 100 or 2,000 x 200 rows by columns.
    columns, X = _embedded(noise=_spiked(400, 60, 0, seed=1))
    tab = lazy.Tabularizer(
        columns, n_columns=10, remainder="drop", noise_floor=True
    )
    # The floor alone leaves the budget short: noise_floor_ says so, and
    # no warning does.
    with warnings.catch_warnings():
        warnings.simplefilter("error", lazy.LazyWarning)
        out = tab.fit_transform(X)
    assert out.shape == (400, 1)
    assert tab.methods_ == {("items", "noise"): ("pca", 1)}
    assert tab.noise_floor_ == {
        ("items", "noise"): (1, (1 + np.sqrt(60 / 399)) ** 2)
    }


def test_a_planted_rank_above_the_floor_keeps_exactly_that_rank():
    columns, X = _embedded(planted=_spiked(400, 60, 5, seed=2))
    tab = lazy.Tabularizer(
        columns, n_columns=20, remainder="drop", noise_floor=True
    )
    tab.fit(X)
    assert tab.methods_ == {("items", "planted"): ("pca", 5)}
    assert tab.noise_floor_[("items", "planted")][0] == 5
    # Without the floor, its noise fills the budget.
    off = lazy.Tabularizer(columns, n_columns=20, remainder="drop").fit(X)
    assert off.methods_ == {("items", "planted"): ("pca", 20)}
    assert off.noise_floor_ == {}


def test_the_floor_gives_a_tables_columns_back_from_an_embeddings_noise():
    # A wide embedding of 3 directions beside a narrow table of 2 factors,
    # as an image's beside photometry: without the floor, the embedding's
    # noise outranks the table's small components.
    rng = np.random.default_rng(3)
    factors = rng.normal(size=(200, 2))
    columns, X = _embedded(image=_spiked(200, 150, 3, seed=4))
    table = factors @ rng.normal(size=(2, 13)) + 0.05 * rng.normal(
        size=(200, 13)
    )
    X = X.join(pd.DataFrame(table, columns=[f"m{j}" for j in range(13)]))
    y = factors[:, 0] + 0.1 * rng.normal(size=200)
    off = lazy.Tabularizer(columns, n_columns=16).fit(X, y)
    assert off.methods_["table", None][0] == "corr"
    assert off.methods_["table", None][1] < 13
    on = lazy.Tabularizer(columns, n_columns=16, noise_floor=True).fit(X, y)
    assert on.methods_ == {
        ("items", "image"): ("pca", 3),
        ("table", None): ("pass", 13),
    }
    # The table, selected, is ranked as without the floor.
    assert list(on.noise_floor_) == [("items", "image")]


@pytest.mark.parametrize("method", ["random", "pls"])
def test_a_mixed_pool_floors_only_the_pca_embeddings(method):
    # Embeddings of "pca" beside an embedding of another method, a block
    # of statistics of images and a table reduced by PCA: every source is
    # ranked by its principal components' variance, and the embeddings of
    # "pca" alone are cut at the floor.
    rng = np.random.default_rng(9)
    n_rows = 200
    planted = _spiked(n_rows, 60, 2, seed=10)
    other = _spiked(n_rows, 40, 2, seed=11)
    columns, X = _embedded(planted=planted, other=other)
    columns["other"] = lazy.Source(columns["other"], method=method)
    columns["cutout"] = "image_pixels"
    X["cutout"] = [rng.uniform(size=(6, 6, 3)) for _ in range(n_rows)]
    X = X.join(pd.DataFrame(rng.normal(size=(n_rows, 8))).add_prefix("t"))
    y = planted[:, 0] + other[:, 0] + rng.normal(size=n_rows)
    params = {"n_columns": 60, "table": "reduce", "random_state": 0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        off = lazy.Tabularizer(columns, **params).fit(X, y)
        on = lazy.Tabularizer(columns, noise_floor=True, **params).fit(X, y)
    assert {method for method, _ in on.methods_.values()} >= {"pca", method}
    assert set(on.noise_floor_) == {("items", "planted"), ("items", "cutout")}
    assert on.methods_["items", "planted"] == ("pca", 2)
    assert off.methods_["items", "planted"][1] > 2
    # The sources left whole share the columns freed.
    for key in (("statistics", "cutout"), ("table", None)):
        assert on.methods_[key][1] >= off.methods_[key][1]


def test_a_source_with_a_budget_of_its_own_is_not_floored():
    columns, X = _embedded(
        noise=_spiked(200, 60, 0, seed=12), shared=_spiked(200, 40, 3, 13)
    )
    columns["noise"] = lazy.Source(columns["noise"], columns=8)
    tab = lazy.Tabularizer(
        columns, n_columns=20, remainder="drop", noise_floor=True
    ).fit(X)
    assert tab.methods_["items", "noise"] == ("pca", 8)
    assert list(tab.noise_floor_) == [("items", "shared")]


def test_a_rank_deficient_budget_warns_with_the_floor_on_too(table):
    tab = lazy.Tabularizer(
        {"curve": _ThreeDirections()},
        n_columns=6,
        remainder="drop",
        noise_floor=True,
    )
    with pytest.warns(lazy.LazyWarning, match="span only 3 directions"):
        out = tab.fit_transform(table)
    assert out.shape[1] <= 3


def test_without_the_floor_or_with_one_that_cuts_nothing_the_output_is_same(
    table,
):
    # The default is off, and a floor that cuts no component changes no
    # bit: the planted rank, 5, is above a budget of 3.
    columns = {"curve": "time_statistics", "notes": "text_hashing"}
    X = table[["number", "curve", "notes"]]
    default = lazy.Tabularizer(columns, n_columns=5).fit_transform(X)
    off = lazy.Tabularizer(columns, n_columns=5, noise_floor=False)
    pd.testing.assert_frame_equal(
        off.fit_transform(X), default, check_exact=True
    )
    planted, X = _embedded(planted=_spiked(100, 30, 5, seed=7))
    expected = lazy.Tabularizer(planted, n_columns=3).fit_transform(X)
    on = lazy.Tabularizer(planted, n_columns=3, noise_floor=True)
    pd.testing.assert_frame_equal(
        on.fit_transform(X), expected, check_exact=True
    )
    assert on.noise_floor_ == {}


def test_a_floor_that_is_not_a_bool_is_refused(table):
    tab = lazy.Tabularizer({"notes": "text_hashing"}, noise_floor="mp")
    with pytest.raises(ValueError, match="noise_floor must be True or False"):
        tab.fit(table[["number", "notes"]])


def test_a_pickle_from_before_the_floor_loads_without_it():
    columns, X = _embedded(planted=_spiked(100, 30, 2, seed=8))
    fitted = lazy.Tabularizer(columns, n_columns=4).fit(X)
    state = pickle.loads(pickle.dumps(fitted)).__getstate__()
    del state["noise_floor"], state["noise_floor_"]
    old = tabularizer.Tabularizer.__new__(tabularizer.Tabularizer)
    old.__setstate__(state)
    assert old.get_params()["noise_floor"] is False
    assert old.noise_floor_ == {}
    pd.testing.assert_frame_equal(
        old.transform(X), fitted.transform(X), check_exact=True
    )


@pytest.mark.parametrize("table_mode", ["corr", "reduce"])
def test_an_all_missing_categorical_column_warns_and_encodes_safely(
    table, table_mode
):
    typed = _typed(table)
    empty_cat = typed.assign(
        all_missing=pd.Series([None] * len(typed), dtype=object)
    )
    tab = lazy.Tabularizer(
        {"notes": "text_hashing"}, n_columns=6, table=table_mode
    )
    with pytest.warns(lazy.LazyWarning, match="'all_missing'.*0 encoded"):
        fit_out = tab.fit_transform(empty_cat, typed["number"])
    assert not any(
        pos == empty_cat.drop(columns=["notes"]).columns.get_loc("all_missing")
        for pos, _, _ in tab.table_encoders_
    )
    # Transform succeeds even when held-out rows contain non-null strings.
    test_df = empty_cat.copy()
    test_df.loc[test_df.index[0], "all_missing"] = "unseen"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        test_out = tab.transform(test_df)
    pd.testing.assert_frame_equal(test_out, fit_out, check_exact=True)


@pytest.mark.parametrize("architecture", ["separate", "joint"])
def test_an_all_missing_categorical_column_works_with_adaptive_reducer(
    monkeypatch, architecture
):
    pytest.importorskip("torch")
    backend_fakes.install("limix", monkeypatch)
    rng = np.random.default_rng(7)
    n_rows = 40
    words = np.array(["alpha beta", "gamma delta", "eps zeta", "eta theta"])
    frame = pd.DataFrame(
        {
            "notes": words[rng.integers(0, len(words), n_rows)],
            "all_missing": pd.Series([None] * n_rows, dtype=object),
        }
    )
    y = rng.normal(size=n_rows)
    tab = lazy.Tabularizer(
        {"notes": "text_hashing"},
        n_columns=4,
        table=lazy.Source(columns=1),
        reducer=encoders.AdaptiveReducer(
            n_steps=1, architecture=architecture, random_state=0
        ),
    )
    model = lazy.LazyModel(
        "limix", n_estimators=2, device="cpu", progress=False
    )
    pipe = lazy.make_pipeline(tab, model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        pipe.fit(frame, y)
        test_df = frame.copy()
        test_df.loc[test_df.index[0], "all_missing"] = "unseen"
        fit_out = pipe[0].transform(frame)
        test_out = pipe[0].transform(test_df)
    pd.testing.assert_frame_equal(test_out, fit_out, check_exact=True)
    assert ("table", None) not in pipe[0].methods_
