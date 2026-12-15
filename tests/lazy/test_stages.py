# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""lazy.interp.stages, and the removal methods at every stage."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import compose
from sklearn import decomposition
from sklearn import preprocessing
import standins

import lazy
from lazy import _stages
from lazy import interp
from lazy.encoders import _reading

N_CONTEXT, N_ROWS = 40, 9
CUTOUT = (
    "cutout__image_pixels_y0x0c0",
    "cutout__image_pixels_y0x1c0",
    "cutout__image_pixels_y1x0c0",
    "cutout__image_pixels_y1x1c0",
)
"""The columns of the embedding of a 4 by 4 image by Pixels(size=2)."""


@pytest.fixture(name="items")
def _items():
    """A number, an image, a text and a series per row.

    The image sets the target.
    """
    rng = np.random.default_rng(4)
    n = N_CONTEXT + N_ROWS
    cutouts = [rng.uniform(size=(4, 4, 1)) for _ in range(n)]
    words = np.array(["red", "green", "blue", "dark"])
    X = pd.DataFrame(
        {
            "number": rng.normal(size=n),
            "cutout": cutouts,
            "notes": [" ".join(rng.choice(words, 3)) for _ in range(n)],
            "curve": [rng.normal(size=8) for _ in range(n)],
        }
    )
    y = np.array([c.mean() for c in cutouts]) * 4 + 0.05 * rng.normal(size=n)
    return X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:]


def _tab(**options):
    """A Tabularizer of the image, the text and the series of ``items``."""
    columns = {
        "cutout": lazy.image.Pixels(size=2, n_channels=1),
        "notes": lazy.text.Hashing(n_features=4),
        "curve": lazy.time.Statistics(),
    } | options.pop("columns", {})
    return lazy.Tabularizer(columns, **{"n_columns": 4} | options)


def _standin():
    return standins.HistogramStandIn(n_estimators=2, progress=False)


def _pipeline(**options):
    """The user's own step, the Tabularizer, a scaling and the model."""
    return lazy.LazyPipeline(
        [
            ("mine", preprocessing.FunctionTransformer()),
            ("tab", _tab(**options)),
            ("scale", preprocessing.StandardScaler()),
            ("model", _standin()),
        ]
    )


def _grid(items):
    X_context, y_context, X, y = items
    return lazy.base.default_grid(
        min(y.min(), y_context.min()), max(y.max(), y_context.max())
    )


def _explain(model, items, method, **options):
    """``method`` on ``items``; permutation fits ``model`` first.

    The removal methods refit the whole, unfitted model.
    """
    X_context, y_context, X, y = items
    if method == "permutation":
        model = sklearn_base.clone(model).fit(X_context, y_context)
        return interp.explain(model, X, y, method=method, **options)
    if method in ("shapley", "loco"):
        options.setdefault("exact", True)
    if method == "shapley":
        options.setdefault("n_permutations", 2)
    return interp.explain(
        model, X, y, X_context, y_context, method=method, **options
    )


EMBEDDINGS = ("tab['cutout']", "tab['notes']", "tab['curve']", "tab[*]")


def test_stages_list_the_input_every_step_and_each_embedding():
    assert interp.stages(_standin()) == ("input",)
    assert interp.stages(_pipeline()) == (
        "input",
        "mine",
        *EMBEDDINGS,
        "tab",
        "scale",
    )
    nested = lazy.LazyPipeline([("tab", _tab()), ("inner", _pipeline()[2:])])
    assert interp.stages(nested)[-2:] == ("tab", "inner__scale")
    # An ensemble has the stages that all its members have, and up to
    # which they are alike: the same steps, with the same parameters but
    # their seeds.
    seeded = lazy.LazyPipeline(
        [
            ("mine", preprocessing.FunctionTransformer()),
            ("tab", _tab()),
            ("scale", preprocessing.StandardScaler()),
            ("model", standins.HistogramStandIn(random_state=7)),
        ]
    )
    pooled = lazy.LazyEnsembleModel([_pipeline(), seeded])
    assert interp.stages(pooled) == interp.stages(_pipeline())
    fewer = lazy.LazyEnsembleModel([_pipeline(), _pipeline(n_columns=2)])
    assert interp.stages(fewer) == ("input", "mine", *EMBEDDINGS)
    shorter = lazy.make_pipeline(_tab(), _standin())
    assert interp.stages(lazy.LazyEnsembleModel([_pipeline(), shorter])) == (
        "input",
    )


def test_an_unknown_stage_is_refused_with_the_models_stages(items):
    with pytest.raises(ValueError, match=r"stages\(model\), \['input'\]"):
        _explain(_standin(), items, "loco", at="scale")
    with pytest.raises(ValueError, match=r"\"tab\['cutout'\]\", \"tab\["):
        _explain(_pipeline(), items, "loco", at="tab['image']")


@pytest.mark.parametrize("method", ["shapley", "loco", "permutation"])
def test_every_removal_method_starts_at_every_stage_from_one_model(
    items, method
):
    # The whole model is the same at every stage, so its statistics are.
    model = _pipeline(table="reduce", statistics=False)
    explanations = {
        at: _explain(model, items, method, at=at, y_grid=_grid(items))
        for at in interp.stages(model)
    }
    # Each source column is one feature at every stage, the user's own
    # step's and the scaling's included; after the Tabularizer, the
    # table's reduced column, which mixes the tabular ones, is one too,
    # under the stage's name for it.
    items = dict.fromkeys(["cutout", "notes", "curve"], "column")
    tables = {"tab": {"table__pc0": "mixed"}, "scale": {"x3": "mixed"}}
    for at, explanation in explanations.items():
        table = tables.get(at, {"number": "column"})
        assert (
            dict(zip(explanation.feature_names, explanation.levels))
            == items | table
        )
    for at, explanation in explanations.items():
        assert explanation.stage == (None if at == "input" else at)
        np.testing.assert_allclose(
            explanation.full_values,
            explanations["input"].full_values,
            rtol=1e-9,
        )
        assert np.isfinite(explanation.values).all()
        if method == "shapley":
            np.testing.assert_allclose(explanation.sum_error, 0.0, atol=1e-9)


@pytest.mark.parametrize("method", ["shapley", "loco", "permutation"])
@pytest.mark.parametrize("remainder", ["passthrough", "drop"])
def test_a_columns_embedding_taken_as_one_feature_is_the_column(
    items, method, remainder
):
    # Removing or shuffling every column of an embedding removes or
    # shuffles the items, with the same draws.
    model = _pipeline(remainder=remainder)
    grid = _grid(items)
    raw = _explain(model, items, method, y_grid=grid, n_permutations=None)
    for at in ("tab['cutout']", "tab['curve']", "tab[*]"):
        embedded = _explain(
            model, items, method, at=at, y_grid=grid, n_permutations=None
        )
        assert embedded.feature_names == raw.feature_names
        np.testing.assert_allclose(embedded.values, raw.values, atol=1e-9)


# The cutout's embedding beside a block of its statistics.
BLOCKED = {
    "cutout": lazy.Source(
        lazy.image.Pixels(size=2, n_channels=1),
        statistics=lazy.image.Statistics(n_channels=1),
    )
}


@pytest.mark.parametrize("method", ["shapley", "loco", "permutation"])
@pytest.mark.parametrize("n_columns", [4, None])
def test_a_column_and_its_block_of_statistics_are_removed_together(
    items, method, n_columns
):
    # Removing every column of the cutout's encoding, its statistics too,
    # removes its items, with the same draws.
    model = _pipeline(columns=BLOCKED, n_columns=n_columns)
    grid = _grid(items)
    raw = _explain(model, items, method, y_grid=grid, n_permutations=None)
    for at in ("tab['cutout']", "tab[*]"):
        embedded = _explain(
            model, items, method, at=at, y_grid=grid, n_permutations=None
        )
        assert embedded.feature_names == raw.feature_names
        np.testing.assert_allclose(embedded.values, raw.values, atol=1e-9)
    output = _explain(model, items, method, at="tab", y_grid=grid)
    assert output.feature_names[0] == "cutout"


@pytest.mark.parametrize("at", ["tab[*]", "tab"])
def test_groups_of_a_columns_blocks_attribute_to_each_block(items, at):
    model = _pipeline(columns=BLOCKED, n_columns=6)
    tab = sklearn_base.clone(model).fit(*items[:2])["tab"]
    if at == "tab":
        # The reduced columns of the cutout, by the block each comes from.
        blocks = {
            name: of
            for name, (of, column) in zip(
                tab.get_feature_names_out(), tab.origins_, strict=True
            )
            if column == "cutout"
        }
        expand = "components"
    else:
        blocks = {
            name: "statistics" if "__statistics__" in name else "items"
            for name in tab.embedding_names_["cutout"]
        }
        expand = "embedding"
    names = list(blocks)
    groups = {
        "cutout's embedding": [
            name for name in names if blocks[name] == "items"
        ],
        "cutout's statistics": [
            name for name in names if blocks[name] == "statistics"
        ],
    }
    assert all(groups.values())
    explanation = _explain(
        model,
        items,
        "loco",
        at=at,
        y_grid=_grid(items),
        expand={"cutout": expand},
        groups=groups,
    )
    assert set(groups) <= set(explanation.feature_names)
    assert np.isfinite(explanation.values).all()


def test_an_embedding_with_no_items_left_reduces_the_table_or_is_noise():
    X = pd.DataFrame({"number": np.arange(5.0)})
    kept = _reading.reading(_tab(), {"cutout": CUTOUT}).fit_transform(X)
    pd.testing.assert_frame_equal(kept, X.add_prefix("remainder__"))
    # A table wider than n_columns is reduced as the Tabularizer reduces
    # it: its principal components, of the standardized columns.
    wide = pd.DataFrame(
        np.random.default_rng(0).normal(size=(20, 3)), columns=["a", "b", "c"]
    )
    reduced = _reading.reading(_tab(n_columns=2), {}).fit_transform(wide)
    assert list(reduced.columns) == ["table__pc0", "table__pc1"]
    expected = decomposition.PCA(2, svd_solver="full").fit_transform(
        preprocessing.StandardScaler().fit_transform(wide)
    )
    np.testing.assert_allclose(reduced, expected, atol=1e-12)
    dropped = _reading.reading(_tab(remainder="drop"), {"cutout": CUTOUT})
    noise = dropped.fit_transform(X)
    assert list(noise.columns) == ["noise"]
    # The rows to predict get draws of their own, not the context's.
    assert not np.allclose(dropped.transform(X), noise)
    # A transformer that leaves no column leaves noise too.
    empty = compose.ColumnTransformer([], remainder="drop")
    none = _reading.reading(_tab(remainder=empty), {"cutout": CUTOUT})
    assert list(none.fit_transform(X).columns) == ["noise"]
    assert list(none.transform(X).columns) == ["noise"]


def test_a_clone_of_a_reading_tabularizer_keeps_what_it_reads():
    reading = _reading.reading(_tab(n_columns=2), {"cutout": CUTOUT})
    clone = sklearn_base.clone(reading)
    assert type(clone) is _reading.Reading
    params = clone.get_params(deep=False)
    assert params.keys() == reading.get_params(deep=False).keys()
    assert params["embedded"] == {"cutout": CUTOUT}
    assert params["n_columns"] == 2


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
@pytest.mark.parametrize("method", ["loco", "permutation"])
def test_an_ensemble_explains_at_the_stages_up_to_which_its_members_agree(
    items, method
):
    members = [_pipeline(), _pipeline(n_columns=2)]
    model = lazy.LazyEnsembleModel(members, pooling="linear")
    grid = _grid(items)
    raw = _explain(model, items, method, y_grid=grid)
    for at in ("tab['cutout']", "tab[*]"):
        explanation = _explain(model, items, method, at=at, y_grid=grid)
        # A column of every member is one feature.
        assert explanation.feature_names == raw.feature_names
        np.testing.assert_allclose(
            explanation.full_values, raw.full_values, rtol=1e-9
        )
        opened = _explain(
            model,
            items,
            method,
            at=at,
            y_grid=grid,
            expand={"cutout": "embedding"},
        )
        assert opened.feature_names[1:5] == CUTOUT
        assert opened.n_members == opened.columns.n_members == 2
    with pytest.raises(ValueError, match="tab.n_columns is 4 and 2"):
        _explain(model, items, method, at="tab", y_grid=grid)


def _counted(monkeypatch):
    """Counts the images that Pixels encodes, over every call."""
    counted = []
    encode = lazy.image.Pixels._encode

    def counting(self, items):
        counted.append(len(items))
        return encode(self, items)

    monkeypatch.setattr(lazy.image.Pixels, "_encode", counting)
    return counted


def test_a_refit_at_an_embedding_encodes_each_item_once(items, monkeypatch):
    X_context, y_context, X, _ = items
    counted = _counted(monkeypatch)
    _stages.cut(_pipeline(), "tab['cutout']", X, X_context, y_context, True)
    assert sum(counted) == N_CONTEXT + N_ROWS
    # Members that no seed tells apart up to the stage share its tables.
    counted.clear()
    model = lazy.LazyEnsembleModel([_pipeline(), _pipeline(n_columns=2)])
    _stages.cut(model, "tab['cutout']", X, X_context, y_context, True)
    assert sum(counted) == N_CONTEXT + N_ROWS
    # Seeded augmentations differ by member, so each encodes its own.
    counted.clear()
    augmented = _pipeline(
        columns={
            "cutout": [
                lazy.augment.Dihedral(),
                lazy.image.Pixels(size=2, n_channels=1),
            ]
        }
    )
    model = lazy.LazyEnsembleModel([augmented, augmented])
    _stages.cut(model, "tab['cutout']", X, X_context, y_context, True)
    assert sum(counted) == 2 * (N_CONTEXT + N_ROWS)
    # So do unseeded ones, which draw afresh in each member.
    counted.clear()
    model = lazy.LazyEnsembleModel([augmented, augmented], random_state=None)
    _stages.cut(model, "tab['cutout']", X, X_context, y_context, True)
    assert sum(counted) == 2 * (N_CONTEXT + N_ROWS)
    # So do members whose augmentations' own seeds differ.
    counted.clear()
    model = lazy.LazyEnsembleModel(
        [
            _pipeline(
                columns={
                    "cutout": [
                        lazy.augment.Dihedral(random_state=seed),
                        lazy.image.Pixels(size=2, n_channels=1),
                    ]
                },
                random_state=7,
            )
            for seed in (1, 2)
        ]
    )
    _stages.cut(model, "tab['cutout']", X, X_context, y_context, True)
    assert sum(counted) == 2 * (N_CONTEXT + N_ROWS)
    # And members whose encoders differ, even in their batch size.
    counted.clear()
    model = lazy.LazyEnsembleModel(
        [
            _pipeline(
                columns={
                    "cutout": lazy.image.Pixels(
                        size=2, n_channels=1, batch_size=size
                    )
                }
            )
            for size in (8, 16)
        ]
    )
    _stages.cut(model, "tab['cutout']", X, X_context, y_context, True)
    assert sum(counted) == 2 * (N_CONTEXT + N_ROWS)


def test_a_refit_at_an_embedding_encodes_each_item_once_per_block(
    items, monkeypatch
):
    X_context, y_context, X, _ = items
    counted = _counted(monkeypatch)
    statistics = []
    encode = lazy.image.Statistics._encode

    def counting(self, items):
        statistics.append(len(items))
        return encode(self, items)

    monkeypatch.setattr(lazy.image.Statistics, "_encode", counting)
    model = _pipeline(columns=BLOCKED)
    for at in ("tab['cutout']", "tab[*]"):
        counted.clear()
        statistics.clear()
        _stages.cut(model, at, X, X_context, y_context, True)
        assert sum(counted) == sum(statistics) == N_CONTEXT + N_ROWS


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"n_columns": None},
        {"n_columns": None, "remainder": "drop"},
        {"reducer": "mlp"},
        {"n_columns": 2},
    ],
)
def test_a_tabularizer_records_what_each_output_column_reads(items, options):
    X_context = items[0]
    # The places of the sources assume no block of statistics.
    tab = _tab(**{"statistics": False} | options).fit(X_context)
    names = tab.get_feature_names_out()
    owner = {}
    for column, embedded in tab.embedding_names_.items():
        owner.update(dict.fromkeys(embedded, column))
    for name, (of, column) in zip(names, tab.sources_, strict=True):
        prefix, _ = name.split("__", 1)
        if prefix == "table":
            assert (of, column) == ("table", None)
        elif prefix == "remainder":
            assert (of, column) == ("table", name.removeprefix("remainder__"))
        else:
            assert (of, column) == ("items", prefix)
    assert set(owner.values()) == set(tab.columns)
    assert tab.modalities_ == {
        column: encoder.modality
        for column, encoder in _reading.new_encoders(tab).items()
    }
    assert tab.table_block_ == len(tab.columns)
