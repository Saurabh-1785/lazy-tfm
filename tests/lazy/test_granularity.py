# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The features of an attribution: source columns, and what expand opens."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import preprocessing
import standins

import lazy
from lazy import _granularity
from lazy import _steps
from lazy import interp
from lazy.encoders import tabularizer as tabularizer_lib

mpl.use("Agg")

N_CONTEXT, N_ROWS = 40, 9
POSTER = (
    "poster__image_pixels_y0x0c0",
    "poster__image_pixels_y0x1c0",
    "poster__image_pixels_y1x0c0",
    "poster__image_pixels_y1x1c0",
)
"""The columns of the embedding of a 4 by 4 image by Pixels(size=2)."""
PATCHES = (
    "poster[0:2, 0:2]",
    "poster[0:2, 2:4]",
    "poster[2:4, 0:2]",
    "poster[2:4, 2:4]",
)
"""The patches of 2 by 2 pixels of a 4 by 4 image."""
PATCH_GRID = ((4, 4, 1), (2, 2))
"""The element grid of ``PATCHES``: a 4 by 4 image's, in patches of 2."""
SOURCES = ("year", "runtime", "poster", "tagline", "views")


@pytest.fixture(name="films")
def _films():
    """A table shaped as MulTaBench's films.

    Each row has numbers, an image, a text and a series; the image and the
    year set the target.
    """
    rng = np.random.default_rng(0)
    n = N_CONTEXT + N_ROWS
    posters = [rng.uniform(size=(4, 4, 1)) for _ in range(n)]
    words = np.array(["red", "green", "blue", "dark"])
    X = pd.DataFrame(
        {
            "year": rng.normal(size=n),
            "runtime": rng.normal(size=n),
            "poster": posters,
            "tagline": [
                " ".join(rng.choice(words, rng.integers(2, 5)))
                for _ in range(n)
            ],
            "views": [rng.normal(size=8) for _ in range(n)],
        }
    )
    y = np.array([p.mean() for p in posters]) * 4 + 0.3 * X["year"].to_numpy()
    return X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:]


def _encoders(size=2):
    return {
        "poster": lazy.image.Pixels(size=size, n_channels=1),
        "tagline": lazy.text.Hashing(n_features=4),
        "views": lazy.time.Statistics(),
    }


def _pipeline(model=None, size=2, **options):
    """A Tabularizer of the films' items, and a model."""
    options = {"columns": _encoders(size), "n_columns": 4} | options
    tab = lazy.Tabularizer(**options)
    model = model or standins.HistogramStandIn(n_estimators=2, progress=False)
    return lazy.make_pipeline(tab, model)


def _features_at(at):
    """Each feature of the films at a stage of ``_pipeline``, its level.

    At the Tabularizer's output, the table's reduced column, which mixes
    the tabular columns, takes their place.
    """
    if at == "tabularizer":
        return dict.fromkeys(SOURCES[2:], "column") | {"table__pc0": "mixed"}
    return dict.fromkeys(SOURCES, "column")


def _context_of(model, films):
    """``films`` with the context rows that a trained reducer's model reads."""
    X_context, y_context, X, y = films
    rows = model[0].context_rows_
    return X_context.iloc[rows], np.asarray(y_context)[rows], X, y


def _explain(model, films, method, **options):
    """``method`` on ``films``; permutation fits ``model`` first.

    The removal methods refit the whole, unfitted model.
    """
    X_context, y_context, X, y = films
    grid = lazy.base.default_grid(
        min(y.min(), y_context.min()), max(y.max(), y_context.max())
    )
    options.setdefault("y_grid", grid)
    if method != "shapley":
        options.pop("n_permutations", None)
    if method == "permutation":
        model = sklearn_base.clone(model).fit(X_context, y_context)
        return interp.explain(model, X, y, method=method, **options)
    if method in ("shapley", "loco"):
        options.setdefault("exact", True)
    return interp.explain(
        model, X, y, X_context, y_context, method=method, **options
    )


@pytest.mark.parametrize("method", ["shapley", "loco", "permutation"])
def test_each_source_column_is_one_feature_at_every_stage(films, method):
    model = _pipeline(table="reduce", statistics=False)
    assert interp.stages(model) == (
        "input",
        "tabularizer['poster']",
        "tabularizer['tagline']",
        "tabularizer['views']",
        "tabularizer[*]",
        "tabularizer",
    )
    for at in interp.stages(model):
        explanation = _explain(model, films, method, at=at, n_permutations=2)
        assert dict(
            zip(explanation.feature_names, explanation.levels)
        ) == _features_at(at)


@pytest.mark.parametrize("method", ["shapley", "loco"])
def test_a_budget_per_source_holds_in_every_refit_at_every_stage(
    films, method, monkeypatch
):
    # The views' 13 statistics keep 2 components in every refit; the
    # tagline's 5 columns pass, outside the budget; the poster and the table
    # share the 2 left of 4.
    columns = _encoders()
    columns["views"] = lazy.Source(columns["views"], columns=2)
    columns["tagline"] = lazy.Source(columns["tagline"], columns=None)
    model = _pipeline(columns=columns, table="reduce", statistics=False)
    fit = tabularizer_lib.Tabularizer._fit_table
    widths = []

    def counted(self, X, y):
        """The fit, which records the views' width in its output."""
        out = fit(self, X, y)
        widths.append(sum(name.startswith("views__") for name in out))
        return out

    monkeypatch.setattr(tabularizer_lib.Tabularizer, "_fit_table", counted)
    for at in interp.stages(model):
        explanation = _explain(model, films, method, at=at, n_permutations=2)
        expected = (
            {"poster", "tagline", "views", "table__pc0"}
            if at == "tabularizer"
            else set(SOURCES)
        )
        assert set(explanation.feature_names) == expected
    assert set(widths) == {0, 2}


@pytest.mark.parametrize("method", ["shapley", "loco", "permutation"])
def test_expand_opens_a_column_at_a_stage_that_holds_it(films, method):
    model = _pipeline(table="reduce", statistics=False)
    for at, how, opened, level in [
        (None, ("elements", 2), PATCHES, "patch"),
        ("tabularizer['poster']", "embedding", POSTER, "embedding"),
        ("tabularizer[*]", "embedding", POSTER, "embedding"),
        ("tabularizer", "components", ("poster__pc0",), "component"),
    ]:
        explanation = _explain(
            model,
            films,
            method,
            at=at,
            expand={"poster": how},
            n_permutations=2,
        )
        names = list(explanation.feature_names)
        start = names.index(opened[0])
        assert tuple(names[start : start + len(opened)]) == opened
        assert set(names) - set(opened) == set(_features_at(at)) - {"poster"}
        levels = explanation.levels[start : start + len(opened)]
        assert levels == (level,) * len(opened)
        assert explanation.element_grids == (
            {"poster": PATCH_GRID} if level == "patch" else None
        )
        if method == "shapley":
            np.testing.assert_allclose(explanation.sum_error, 0.0, atol=1e-9)


def test_a_column_whose_patches_are_partly_grouped_plots_the_rest(films):
    explanation = _explain(
        _pipeline(),
        films,
        "permutation",
        expand={"poster": ("elements", 2)},
        groups={"top": list(PATCHES[:2])},
    )
    drawn = explanation.plot()
    plt.close(drawn.figure)
    # The bottom patches, the top ones being a group of their own.
    (image,) = drawn.rows["poster"][0].images
    expected = explanation.importance().loc[list(PATCHES[2:]), "cde_loss"]
    np.testing.assert_allclose(image.get_array(), [expected.to_numpy()])


def test_shuffling_every_patch_together_shuffles_the_image(films):
    # The same draws shuffle the patches of a row as one, which puts the
    # row's image back together elsewhere.
    model = _pipeline()
    raw = _explain(model, films, "permutation")
    patches = _explain(
        model,
        films,
        "permutation",
        expand={"poster": ("elements", 2)},
        groups={"image": list(PATCHES)},
    )
    assert patches.feature_names == ("year", "runtime", "image", *SOURCES[3:])
    assert patches.levels[2] == "group"
    np.testing.assert_allclose(patches.values, raw.values)


def test_a_left_out_element_takes_its_fill_and_its_place():
    names = [f"e{i}" for i in range(4)]
    step = _granularity.Assembled(
        "image", names, (2, 2), [9.0, 8.0, 7.0, 6.0], ["a"]
    ).fit()
    X = pd.DataFrame({"a": [1.0], "e1": [2.0], "e3": [3.0], "b": [4.0]})
    out = step.transform(X)
    assert list(out.columns) == ["a", "image", "b"]
    np.testing.assert_array_equal(out["image"][0], [[9.0, 2.0], [7.0, 3.0]])


def test_an_8_bit_item_stays_8_bit_with_its_fill_rounded():
    names = [f"e{i}" for i in range(4)]
    step = _granularity.Assembled(
        "image", names, (2, 2), [9.4, 8.6, 7.5, 6.0], (), np.uint8
    ).fit()
    out = step.transform(pd.DataFrame({"e1": [2.0], "e2": [255.0]}))
    assert out["image"][0].dtype == np.uint8
    np.testing.assert_array_equal(out["image"][0], [[9, 2], [255, 6]])


def test_patches_name_their_bounds_and_hold_each_element_once():
    names, patch_of, grid = _granularity.element_features("s", (5,), 2)
    assert names == ["s[0:2]", "s[2:4]", "s[4:5]"]
    assert _granularity.element_bounds(*grid).tolist() == [
        [[0, 2]],
        [[2, 4]],
        [[4, 5]],
    ]
    np.testing.assert_array_equal(patch_of, [0, 0, 1, 1, 2])
    names, patch_of, grid = _granularity.element_features("i", (2, 3, 2), (1,))
    assert names == ["i[0:1]", "i[1:2]"]
    assert grid == ((2, 3, 2), (1,))
    np.testing.assert_array_equal(patch_of, [0] * 6 + [1] * 6)
    names, _, grid = _granularity.element_features("i", (1, 2), None)
    assert names == ["i[0, 0]", "i[0, 1]"]
    assert _granularity.element_bounds(*grid).tolist() == [
        [[0, 1], [0, 1]],
        [[0, 1], [1, 2]],
    ]


def test_an_integer_patch_of_items_of_two_axes_asks_for_a_tuple():
    # A grayscale image and a series of channels both have two axes.
    with pytest.raises(ValueError, match=r"such as \(16, 16\)"):
        _granularity.element_features("i", (32, 32), 16)
    names, _, _ = _granularity.element_features("i", (32, 32), (16, 16))
    assert len(names) == 4


@pytest.mark.parametrize(
    ("at", "expand", "message"),
    [
        (None, {"tagline": "elements"}, "its items are texts"),
        (None, {"poster": "embedding"}, r"\"<tabularizer>\['poster'\]\""),
        (None, {"year": "components"}, "needs the output of the Tabular"),
        ("tabularizer", {"poster": "embedding"}, "a reduced column"),
        (
            "tabularizer['poster']",
            {"poster": "elements"},
            "a stage before its encoder",
        ),
        (None, {"cover": "embedding"}, r"no source columns at the input"),
        (None, {"poster": "pixels"}, "must be one of"),
        (None, {"poster": ("elements", 0)}, "positive integer"),
        (None, ["poster"], "a mapping of columns"),
    ],
)
def test_expand_refuses_what_the_stage_does_not_hold(
    films, at, expand, message
):
    with pytest.raises(ValueError, match=message):
        _explain(_pipeline(), films, "loco", at=at, expand=expand)


def test_series_of_different_lengths_have_no_fixed_elements(films):
    X_context, y_context, X, y = films
    X = X.assign(views=[np.ones(3 + i) for i in range(len(X))])
    with pytest.raises(ValueError, match="different shapes, .3,. and .4,."):
        interp.explain(
            _pipeline(),
            X,
            y,
            X_context,
            y_context,
            method="loco",
            expand={"views": "elements"},
            exact=True,
        )


def test_a_tabularizer_keeps_sources_unless_its_remainder_transforms():
    columns = {"poster": lazy.image.Pixels(size=2, n_channels=1)}
    assert _granularity.keeps_sources(lazy.Tabularizer(columns))
    mixing = lazy.Tabularizer(columns, remainder=preprocessing.Normalizer())
    assert not _granularity.keeps_sources(mixing)


def test_modalities_group_unnamed_columns_by_their_names_as_features():
    tab = lazy.Tabularizer({1: lazy.image.Pixels(size=2, n_channels=1)})
    model = lazy.make_pipeline(tab, standins.HistogramStandIn())
    X = pd.DataFrame({0: [1.0], 1: pd.Series([np.zeros((2, 2))])})
    assert interp.groups_by(model, X) == {
        "tabular": ["x0"],
        "image": ["x1"],
    }


def test_modalities_are_groups_of_source_columns_at_any_stage(films):
    model = _pipeline(table="reduce", statistics=False)
    groups = interp.groups_by(model, films[2])
    assert groups == {
        "tabular": ["year", "runtime"],
        "image": ["poster"],
        "text": ["tagline"],
        "time": ["views"],
    }
    ensembled = lazy.LazyEnsembleModel([model, model])
    assert interp.groups_by(ensembled, films[2]) == groups
    for at in ("input", "tabularizer[*]"):
        explanation = _explain(model, films, "loco", at=at, groups=groups)
        assert set(explanation.feature_names) == set(groups)
        assert explanation.levels == ("group",) * 4
    # At the output, the table's reduced column replaces the tabular ones.
    with pytest.raises(ValueError, match="names 'year', which is not a"):
        _explain(model, films, "loco", at="tabularizer", groups=groups)


def test_encoders_group_the_columns_they_read_alike(films):
    X = films[2].assign(
        still=films[2]["poster"],
        blurb=films[2]["tagline"],
        motto=films[2]["tagline"],
    )
    encoders = _encoders() | {
        "still": lazy.image.Pixels(size=2, n_channels=1, batch_size=7),
        "blurb": lazy.text.Hashing(n_features=8),
        # Equal to the tagline's encoder, though it prints otherwise.
        "motto": lazy.text.Hashing(n_features=np.int64(4)),
    }
    model = lazy.make_pipeline(
        lazy.Tabularizer(encoders, n_columns=4),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    )
    groups = interp.groups_by(model, X, by="encoder")
    # A batch size does not change what an encoder computes.
    assert groups == {
        "tabular": ["year", "runtime"],
        "image: Pixels(n_channels=1, size=2)": ["poster", "still"],
        "text: Hashing(n_features=4)": ["tagline", "motto"],
        "time: Statistics": ["views"],
        "text: Hashing(n_features=8)": ["blurb"],
    }
    ensembled = lazy.LazyEnsembleModel([model, sklearn_base.clone(model)])
    assert interp.groups_by(ensembled, X, by="encoder") == groups
    other = _pipeline(size=4)
    with pytest.raises(ValueError, match="column 'poster' with different"):
        interp.groups_by(
            lazy.LazyEnsembleModel([model, other]), X, by="encoder"
        )
    with pytest.raises(ValueError, match="by must be"):
        interp.groups_by(model, X, by="encoders")


def test_encoders_of_an_ensemble_of_pipelines_at_a_pipelines_end_are_read(
    films,
):
    model = lazy.make_pipeline(
        preprocessing.FunctionTransformer(),
        lazy.LazyEnsembleModel([_pipeline(), _pipeline()]),
    )
    assert interp.groups_by(model, films[2], by="encoder") == {
        "tabular": ["year", "runtime"],
        "image: Pixels(n_channels=1, size=2)": ["poster"],
        "text: Hashing(n_features=4)": ["tagline"],
        "time: Statistics": ["views"],
    }
    other = lazy.make_pipeline(
        preprocessing.FunctionTransformer(),
        lazy.LazyEnsembleModel([_pipeline(), _pipeline(size=4)]),
    )
    with pytest.raises(ValueError, match="column 'poster' with different"):
        interp.groups_by(other, films[2], by="encoder")


def test_the_plot_title_names_the_levels(films):
    explanation = _explain(
        _pipeline(), films, "loco", expand={"poster": ("elements", 2)}
    )
    frame = explanation.importance()
    assert frame.attrs["levels"] == explanation.levels
    drawn = explanation.plot()
    plt.close(drawn.figure)
    title = drawn.figure._suptitle.get_text()
    assert title.endswith("at the input, by column and patch: mean attribution")


def test_a_removal_methods_column_level_is_a_run_without_expand(films):
    model = _pipeline()
    whole = _explain(model, films, "permutation")
    assert whole.columns is None
    opened = _explain(
        model, films, "permutation", expand={"poster": ("elements", 2)}
    )
    assert opened.columns.feature_names == whole.feature_names
    assert opened.columns.sources == whole.feature_names
    np.testing.assert_array_equal(opened.columns.values, whole.values)
    assert opened.columns.columns is None


def test_sources_name_each_features_source_column_or_group(films):
    explanation = _explain(
        _pipeline(),
        films,
        "permutation",
        expand={"poster": ("elements", 2)},
        groups={"numbers": ["year", "runtime"]},
    )
    assert explanation.feature_names == ("numbers", *PATCHES, *SOURCES[3:])
    assert explanation.sources == (
        "numbers",
        *["poster"] * 4,
        *SOURCES[3:],
    )
    assert explanation.columns.feature_names == ("numbers", *SOURCES[2:])


def test_the_plot_adds_a_row_per_expanded_column_under_the_columns(films):
    explanation = _explain(
        _pipeline(),
        films,
        "loco",
        expand={"poster": ("elements", 2), "views": "elements"},
        metric=["cde_loss", "crps"],
    )
    drawn = explanation.plot()
    plt.close(drawn.figure)
    importance = explanation.columns.importance()
    pd.testing.assert_frame_equal(
        drawn.importance, importance.loc[drawn.importance.index]
    )
    assert set(drawn.importance.index) == set(SOURCES)
    for ax, name in zip(drawn.axes, ["cde_loss", "crps"], strict=True):
        bars = sorted(ax.patches, key=lambda bar: -bar.get_y())
        np.testing.assert_allclose(
            [bar.get_width() for bar in bars], drawn.importance[name]
        )
    first = importance["cde_loss"].abs().sort_values(ascending=False).index
    assert list(drawn.rows) == [s for s in first if s in ("poster", "views")]
    assert all(len(axes) == 2 for axes in drawn.rows.values())
    assert "Heat maps" in drawn.caption
    assert "Bars along a series" in drawn.caption
    # The heat map of each metric is its patches' importances, on their grid.
    patches = explanation.importance().loc[list(PATCHES)]
    for ax, name in zip(
        drawn.rows["poster"], ["cde_loss", "crps"], strict=True
    ):
        (image,) = ax.images
        np.testing.assert_allclose(
            image.get_array(), patches[name].to_numpy().reshape(2, 2)
        )


def test_an_example_row_draws_its_own_attributions_over_its_own_item(films):
    explanation = _explain(
        _pipeline(), films, "permutation", expand={"poster": ("elements", 2)}
    )
    posters = list(films[2]["poster"])
    mean = explanation.plot(items={"poster": posters})
    plt.close(mean.figure)
    assert len(mean.rows["poster"][0].images) == 1
    drawn = explanation.plot(items={"poster": posters}, example=1)
    plt.close(drawn.figure)
    grey, heat = drawn.rows["poster"][0].images
    np.testing.assert_allclose(grey.get_array(), posters[1][..., 0])
    columns = [explanation.feature_names.index(name) for name in PATCHES]
    own = explanation.values[0, 1, columns]
    expected = np.kron(own.reshape(2, 2), np.ones((2, 2)))
    np.testing.assert_allclose(heat.get_array(), expected)
    with pytest.raises(ValueError, match="must have .4, 4. pixels"):
        explanation.plot(items={"poster": [np.ones((3, 3, 1))]}, example=0)
    with pytest.raises(ValueError, match="example must be a row"):
        explanation.plot(items={"poster": posters}, example=len(posters))
    # Items are read by position, as the explained rows are numbered.
    shuffled = pd.Series(posters, index=range(100, 100 + len(posters)))
    by_position = explanation.plot(items={"poster": shuffled}, example=1)
    plt.close(by_position.figure)
    np.testing.assert_allclose(
        by_position.rows["poster"][0].images[0].get_array(),
        posters[1][..., 0],
    )
    with pytest.raises(ValueError, match="example must be a row"):
        explanation.plot(items={"poster": posters}, example=True)


def test_groups_that_split_a_column_leave_no_column_level(films):
    groups = {"left": list(PATCHES[::2]), "right": list(PATCHES[1::2])}
    explanation = _explain(
        _pipeline(),
        films,
        "loco",
        expand={"poster": ("elements", 2)},
        groups=groups,
    )
    assert {"left", "right"} <= set(explanation.feature_names)
    assert explanation.columns is None


def test_shapley_over_many_features_warns_of_its_fits():
    with pytest.warns(lazy.LazyWarning, match="up to 3170 times, for 100"):
        interp._warn_of_fits("shapley", 100, None)
    with pytest.warns(lazy.LazyWarning, match="up to 4097 times"):
        interp._warn_of_fits("loco", 4096, None)


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
def test_an_ensemble_opens_stages_only_up_to_which_its_members_agree(films):
    def model(size, seed):
        return _pipeline(
            standins.HistogramStandIn(n_estimators=2, random_state=seed),
            size=size,
        )

    alike = lazy.LazyEnsembleModel([model(2, 0), model(2, 1)])
    unlike = lazy.LazyEnsembleModel([model(2, 0), model(4, 1)])
    assert interp.stages(alike) == interp.stages(_pipeline())
    assert interp.stages(unlike) == (
        "input",
        "tabularizer['tagline']",
        "tabularizer['views']",
    )
    with pytest.raises(ValueError, match="tabularizer.poster.size is 2 and 4"):
        _explain(unlike, films, "loco", at="tabularizer[*]")
    # At the input, the members may differ, and a source column is one
    # feature over them, its patches too.
    for ensembled in (alike, unlike):
        explanation = _explain(
            ensembled, films, "loco", expand={"poster": ("elements", 2)}
        )
        assert explanation.feature_names == (
            "year",
            "runtime",
            *PATCHES,
            "tagline",
            "views",
        )
    staged = _explain(alike, films, "loco", at="tabularizer[*]")
    assert staged.feature_names == SOURCES


def test_structures_differ_where_a_parameter_differs():
    def structure(**options):
        return _granularity.structure(lazy.Tabularizer(_encoders(), **options))

    assert _granularity.difference(structure(), structure()) is None
    # Seeds, batch sizes and caches are left out.
    assert (
        _granularity.difference(structure(), structure(random_state=3)) is None
    )
    found = _granularity.difference(structure(), structure(n_columns=3))
    assert found == "n_columns is 120 and 3"
    found = _granularity.difference(
        structure(), structure(remainder=lazy.text.Hashing())
    )
    assert found == "remainder is 'passthrough' and" + found.split("and")[-1]


class TestGradients:
    """The gradient methods, which need torch."""

    @pytest.fixture(autouse=True)
    def _torch(self):
        pytest.importorskip("torch")

    @pytest.fixture(name="backend")
    def _backend(self, monkeypatch):
        """A maker of TabPFN's fake, with a differentiable pass."""
        import fakes  # noqa: PLC0415 - beside torch.

        monkeypatch.setattr(interp, "_QUERY_BUDGET", 16)
        cls = fakes.install("tabpfn", monkeypatch)

        def make(**params):
            return cls(
                n_estimators=2,
                device="cpu",
                progress=False,
                transforms=("none",),
                outlier_threshold=None,
                **params,
            )

        return make

    @pytest.mark.filterwarnings(
        "ignore:.*barrier to gradients:lazy.LazyWarning"
    )
    @pytest.mark.parametrize("method", ["gradient", "integrated_gradients"])
    def test_each_source_column_is_one_feature_at_every_stage(
        self, backend, films, method
    ):
        model = _pipeline(backend(), table="reduce", statistics=False).fit(
            *films[:2]
        )
        for at in interp.stages(model):
            explanation = _explain(model, films, method, at=at)
            assert dict(
                zip(explanation.feature_names, explanation.levels)
            ) == _features_at(at)

    @pytest.mark.filterwarnings(
        "ignore:.*barrier to gradients:lazy.LazyWarning"
    )
    @pytest.mark.parametrize("method", ["gradient", "shapley", "loco"])
    def test_a_separate_networks_columns_each_belong_to_their_source(
        self, backend, films, method, beaten
    ):
        reducer = lazy.encoders.AdaptiveReducer(n_steps=2)
        model = _pipeline(
            backend(), reducer=reducer, table="reduce", statistics=False
        ).fit(*films[:2])
        assert model[0].kept_ == "network" and not model[0].mixes_columns
        films = _context_of(model, films)
        options = {"n_permutations": 2} if method == "shapley" else {}
        for at in ("tabularizer", "tabularizer[*]"):
            explanation = _explain(model, films, method, at=at, **options)
            # As principal components: each item's columns are one feature.
            expected = _features_at(at)
            if "table__pc0" in expected:
                expected["table__z0"] = expected.pop("table__pc0")
            assert (
                dict(zip(explanation.feature_names, explanation.levels))
                == expected
            )

    @pytest.mark.filterwarnings(
        "ignore:.*barrier to gradients:lazy.LazyWarning"
    )
    def test_patches_are_sums_of_the_pixels_values(self, backend, films):
        model = _pipeline(backend()).fit(*films[:2])
        whole = _explain(model, films, "gradient")
        patches = _explain(
            model, films, "gradient", expand={"poster": ("elements", 2)}
        )
        assert patches.feature_names[:4] == PATCHES
        assert patches.levels[:4] == ("patch",) * 4
        assert patches.element_grids == {"poster": PATCH_GRID}
        summed = whole.patches(2)
        assert summed.element_grids == {"poster": PATCH_GRID}
        np.testing.assert_allclose(
            summed.table().loc[:, list(PATCHES)], patches.values[0, :, :4]
        )
        pixels = patches.item_values["poster"]
        np.testing.assert_allclose(
            patches.values[..., 0], pixels[:, :, :2, :2].sum(axis=(2, 3, 4))
        )
        np.testing.assert_allclose(
            patches.values[..., :4].sum(axis=-1),
            whole.values[..., whole.feature_names.index("poster")],
        )

    @pytest.mark.filterwarnings(
        "ignore:.*barrier to gradients:lazy.LazyWarning"
    )
    def test_the_column_level_sums_each_source_columns_features(
        self, backend, films
    ):
        model = _pipeline(backend()).fit(*films[:2])
        whole = _explain(model, films, "integrated_gradients", n_steps=2)
        opened = _explain(
            model,
            films,
            "integrated_gradients",
            n_steps=2,
            expand={"poster": ("elements", 2)},
        )
        assert whole.columns is None
        columns = opened.columns
        assert columns.feature_names == whole.feature_names
        sources = np.array(opened.sources)
        for k, source in enumerate(columns.feature_names):
            np.testing.assert_allclose(
                columns.values[..., k],
                opened.values[..., sources == source].sum(axis=-1),
            )
        np.testing.assert_allclose(columns.values, whole.values)
        np.testing.assert_array_equal(columns.base_values, opened.base_values)

    @pytest.mark.filterwarnings(
        "ignore:.*barrier to gradients:lazy.LazyWarning"
    )
    def test_a_text_opens_at_its_embedding_but_not_into_elements(
        self, backend, films
    ):
        model = _pipeline(backend()).fit(*films[:2])
        with pytest.raises(ValueError, match="reaches only its embedding"):
            _explain(model, films, "gradient", expand={"tagline": "elements"})
        opened = _explain(
            model,
            films,
            "gradient",
            at="tabularizer['tagline']",
            expand={"tagline": "embedding"},
        )
        assert opened.feature_names[1:5] == tuple(
            f"tagline__text_hashing_{i}" for i in range(4)
        )

    def test_series_of_different_lengths_have_no_fixed_elements(
        self, backend, films
    ):
        X_context, y_context, X, y = films
        model = lazy.make_pipeline(
            lazy.Tabularizer({"views": lazy.time.Statistics()}),
            backend(),
        )
        X_context, X = (part[["year", "views"]] for part in (X_context, X))
        X = X.assign(views=[np.ones(3 + i) for i in range(len(X))])
        model.fit(X_context, y_context)
        with (
            pytest.warns(lazy.LazyWarning, match="do not all have one shape"),
            pytest.raises(ValueError, match="reaches only its embedding"),
        ):
            interp.explain(
                model,
                X,
                y,
                X_context,
                y_context,
                method="gradient",
                expand={"views": "elements"},
            )

    @pytest.mark.parametrize("method", ["shapley", "gradient"])
    def test_an_adaptive_reducers_columns_mix_sources_so_each_is_a_feature(
        self, backend, films, method, beaten
    ):
        reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2)
        model = _pipeline(backend(), n_columns=4, reducer=reducer)
        model.fit(*films[:2])
        films = _context_of(model, films)
        options = {"n_permutations": 2} if method == "shapley" else {}
        explanation = _explain(
            model, films, method, at="tabularizer", **options
        )
        # The network reads every column, so each output column mixes.
        assert explanation.feature_names == tuple(
            f"embedding__z{i}" for i in range(4)
        )
        assert explanation.levels == ("mixed",) * 4
        # No column is the poster's.
        with pytest.raises(ValueError, match="mix every input column"):
            _explain(
                model,
                films,
                method,
                at="tabularizer",
                expand={"poster": "column"},
                **options,
            )
        groups = interp.groups_by(model, films[2])
        # The tabular group names columns that the table mixes.
        with pytest.raises(ValueError, match="'year', which is not a feat"):
            _explain(
                model,
                films,
                method,
                at="tabularizer",
                groups=groups,
                **options,
            )
        # Before the reducer, each source column is one feature.
        staged = _explain(model, films, method, at="tabularizer[*]", **options)
        assert set(staged.feature_names) == set(SOURCES)

    @pytest.mark.filterwarnings(
        "ignore:.*barrier to gradients:lazy.LazyWarning"
    )
    @pytest.mark.parametrize("method", ["gradient", "shapley"])
    def test_a_kept_tables_columns_are_features_of_their_own_at_every_stage(
        self, backend, films, method
    ):
        model = _pipeline(backend(), table="keep").fit(*films[:2])
        assert list(model[0].get_feature_names_out()[-2:]) == [
            "remainder__year",
            "remainder__runtime",
        ]
        options = {"n_permutations": 2} if method == "shapley" else {}
        for at in interp.stages(model):
            explanation = _explain(model, films, method, at=at, **options)
            assert dict(
                zip(explanation.feature_names, explanation.levels)
            ) == dict.fromkeys(SOURCES, "column")
        # The context's gradients reach the items and the table's columns.
        X_context, y_context, X, y = films
        context = interp.explain_context(
            model, X[:2], y[:2], X_context, y_context, through_encoders=True
        )
        assert np.isfinite(context.values).all()

    @pytest.mark.parametrize(
        "budget",
        [{"table": "keep"}, {"table": lazy.Source(columns=None)}],
        ids=["keep", "source-of-no-budget"],
    )
    @pytest.mark.parametrize("method", ["shapley", "gradient"])
    def test_an_adaptive_reducer_beside_a_kept_table_mixes_only_the_items(
        self, backend, films, method, budget, beaten
    ):
        reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2)
        model = _pipeline(backend(), reducer=reducer, **budget)
        model.fit(*films[:2])
        films = _context_of(model, films)
        options = {"n_permutations": 2} if method == "shapley" else {}
        explanation = _explain(
            model, films, method, at="tabularizer", **options
        )
        # The budget of 4 goes to the items alone, beside the table's 2.
        mixed = tuple(model[0].get_feature_names_out()[:-2])
        assert len(mixed) == 4
        assert explanation.feature_names == (*mixed, "year", "runtime")
        assert explanation.levels == ("mixed",) * 4 + ("column",) * 2
        # The network reads no column of the table, so a removal leaves out
        # its columns for the items alone, and the tabular group names
        # features of their own.
        described = _granularity.describe([model[0]], SOURCES)
        assert [one.reads for one in described] == [
            frozenset({"poster", "tagline", "views"})
        ] * 4 + [None] * 2
        groups = {"tabular": ["year", "runtime"]}
        grouped = _explain(
            model, films, method, at="tabularizer", groups=groups, **options
        )
        assert grouped.feature_names[-1] == "tabular"
        # A refit that leaves out every column of items trains nothing.
        staged = _explain(model, films, method, at="tabularizer[*]", **options)
        assert set(staged.feature_names) == set(SOURCES)

    @pytest.mark.parametrize("method", ["shapley", "loco"])
    def test_a_module_beside_a_kept_table_refits_without_its_items(
        self, backend, films, method
    ):
        import torch  # noqa: PLC0415 - beside the class's torch check.

        # The module reads the poster's 4 standardized pixels and its mask.
        # A refit without the poster has no item for it, and passes the
        # table, whatever the module's width.
        reducer = lazy.encoders.AdaptiveReducer(
            n_steps=1, network=torch.nn.Linear(5, 2).double()
        )
        model = lazy.make_pipeline(
            lazy.Tabularizer(
                {"poster": lazy.image.Pixels(size=2, n_channels=1)},
                n_columns=2,
                reducer=reducer,
                table="keep",
                statistics=False,
            ),
            backend(),
        )
        # The tables' year and poster, and the targets.
        data = tuple(
            part[["year", "poster"]] if k % 2 == 0 else part
            for k, part in enumerate(films)
        )
        options = {"n_permutations": 2} if method == "shapley" else {}
        for at in (None, "tabularizer[*]"):
            explanation = _explain(model, data, method, at=at, **options)
            assert explanation.feature_names == ("year", "poster")

    @pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
    @pytest.mark.filterwarnings(
        "ignore:.*barrier to gradients:lazy.LazyWarning"
    )
    def test_an_ensembles_members_that_differ_share_the_inputs_features(
        self, backend, films
    ):
        members = [
            _pipeline(backend()),
            _pipeline(backend(random_state=1), size=4),
        ]
        model = lazy.LazyEnsembleModel(members).fit(*films[:2])
        explanation = _explain(
            model, films, "gradient", expand={"poster": ("elements", 2)}
        )
        assert explanation.feature_names[:4] == PATCHES
        # Each member's encoder reads the pixels at their places, so the
        # members' attributions to a pixel add up into one map.
        pixels = explanation.item_values["poster"]
        assert pixels.shape[2:] == PATCH_GRID[0]
        np.testing.assert_allclose(
            pixels.sum(axis=(2, 3, 4)),
            explanation.values[..., :4].sum(axis=-1),
        )
        with pytest.raises(ValueError, match="poster.size is 2 and 4"):
            _explain(model, films, "gradient", at="tabularizer['poster']")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"padded": True}, "different lengths"),
        ({"element_ndim": 1}, "a token of a text"),
    ],
)
def test_items_padded_or_read_as_vectors_have_no_fixed_elements(
    options, message
):
    queries = np.ones((2, 3, 2))
    queries[0, 2] = np.nan
    leaf = _steps.Leaf(("notes",), queries, None, per_column=False, **options)
    expand = _granularity.check_expand({"notes": "elements"})
    with pytest.raises(ValueError, match=message):
        interp._layout(leaf, expand, None)


# 25 leaves a last block of 2 rows of the 6, whose 4 rows a block holds.
@pytest.mark.parametrize("block", [6, 13, 25, 1 << 20])
@pytest.mark.parametrize(
    "index", [[0, 1, 2, 3, 4, 5], [2, 0, 2, 1, 0, 2], [0, 0, 0, 0, 0, 0]]
)
def test_summing_into_bins_agrees_with_a_one_hot_product(
    index, block, monkeypatch
):
    monkeypatch.setattr(_granularity, "_SUM_BLOCK", block)
    rng = np.random.default_rng(0)
    values = rng.normal(size=(2, 3, 6))
    index = np.array(index)
    n = index.max() + 1
    np.testing.assert_allclose(
        _granularity.summed(values, index, n),
        values @ (index[:, None] == np.arange(n)),
        rtol=1e-15,
    )
