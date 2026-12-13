# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The Tabularizer: columns of items to encoded, reduced columns."""

import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import linalg
from sklearn import decomposition
from sklearn import exceptions
from sklearn import model_selection
from sklearn import preprocessing
import standins

import lazy
from lazy import encoders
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


def test_the_products_by_source_are_the_dense_projection(table):
    gappy = table.drop(columns="cutout").assign(kind=np.arange(N_ROWS) % 3 == 0)
    gappy.loc[[2, 7], "notes"] = None
    columns = {"notes": "text_hashing", "curve": "time_statistics"}
    tab = lazy.Tabularizer(columns, n_columns=6).fit(gappy)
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


def test_the_reduction_is_fitted_on_the_context_only(table):
    context, queries = table.iloc[:30], table.iloc[30:]
    tab = lazy.Tabularizer(
        {"curve": "time_statistics"}, n_columns=3, remainder="drop"
    ).fit(context)
    one_at_a_time = [tab.transform(queries.iloc[[i]]) for i in range(10)]
    np.testing.assert_allclose(np.vstack(one_at_a_time), tab.transform(queries))


def test_an_encoder_given_is_cloned_and_a_name_builds_one(table):
    given = lazy.time.Spectrum(n_octaves=3)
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
            "unknown encoder 'times'; known: .'image', 'text', 'time'",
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


def test_the_mlp_reads_the_tabular_columns_into_every_column():
    X = _curves()
    tab = _reducing().set_params(reducer="mlp").fit(X)
    rng = np.random.default_rng(1)
    tab.network_["output_weight"] = rng.normal(
        size=tab.network_["output_weight"].shape
    )
    moved = X.assign(number=X["number"] + 1.0)
    # A component of the curve changes with the number alone.
    assert not np.allclose(
        tab.transform(X)["curve__z0"], tab.transform(moved)["curve__z0"]
    )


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
