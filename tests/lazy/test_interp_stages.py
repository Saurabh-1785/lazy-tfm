# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Attributions through pipelines and ensembles, and at any stage."""

import warnings

import fakes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import compose
from sklearn import preprocessing
import standins

import lazy
from lazy import _steps
from lazy import interp

torch = pytest.importorskip("torch")

N_CONTEXT, N_ROWS = 40, 9
CUTOUT = (
    "cutout__image_pixels_y0x0c0",
    "cutout__image_pixels_y0x1c0",
    "cutout__image_pixels_y1x0c0",
    "cutout__image_pixels_y1x1c0",
)
"""The columns of the embedding of a 4 by 4 image by Pixels(size=2)."""


@pytest.fixture(name="backend")
def _backend(monkeypatch):
    """A maker of TabPFN's fake, with a differentiable pass."""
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


@pytest.fixture(name="numbers")
def _numbers():
    """Three skewed columns; the target follows the first."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame(
        rng.lognormal(size=(N_CONTEXT + N_ROWS, 3)), columns=["a", "b", "c"]
    )
    y = np.log(X["a"].to_numpy()) + 0.1 * rng.normal(size=len(X))
    return X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:]


@pytest.fixture(name="items")
def _items():
    """A number, an image and a text per row; the image sets the target."""
    rng = np.random.default_rng(4)
    n = N_CONTEXT + N_ROWS
    cutouts = [rng.uniform(size=(4, 4, 1)) for _ in range(n)]
    words = np.array(["red", "green", "blue", "dark"])
    X = pd.DataFrame(
        {
            "number": rng.normal(size=n),
            "cutout": cutouts,
            "notes": [" ".join(rng.choice(words, 3)) for _ in range(n)],
        }
    )
    y = np.array([c.mean() for c in cutouts]) * 4 + 0.05 * rng.normal(size=n)
    return X[:N_CONTEXT], y[:N_CONTEXT], X[N_CONTEXT:], y[N_CONTEXT:]


@pytest.fixture(name="images")
def _images(items):
    """The number and the image of each row of ``items``."""
    X_context, y_context, X, y = items
    return (
        X_context.drop(columns="notes"),
        y_context,
        X.drop(columns="notes"),
        y,
    )


def _explain(model, data, **options):
    X_context, y_context, X, y = data
    return interp.explain(model, X, y, X_context, y_context, **options)


def _integrated(model, data, **options):
    """Integrated gradients, checked to sum to what the features add.

    A right Riemann sum of 256 steps is within 2% of the largest gain.
    """
    explanation = _explain(
        model, data, method="integrated_gradients", n_steps=256, **options
    )
    gained = explanation.full_values - explanation.base_values
    np.testing.assert_allclose(
        explanation.values.sum(axis=-1),
        gained,
        atol=0.02 * np.abs(gained).max(),
    )
    return explanation


def test_integrated_gradients_pass_a_pipelines_steps_to_the_raw_columns(
    backend, numbers
):
    model = lazy.make_pipeline(
        preprocessing.FunctionTransformer(np.log1p),
        preprocessing.StandardScaler(),
        backend(),
    ).fit(*numbers[:2])
    explanation = _integrated(model, numbers)
    assert explanation.feature_names == ("a", "b", "c")
    assert explanation.stage is None and explanation.barriers == ()
    assert explanation.importance()["cde_loss"].idxmax() == "a"


def test_a_linear_steps_gradient_is_the_stages_gradient(backend, numbers):
    # Scaling is linear, so gradient times input is the same in the raw
    # columns and in the scaled ones, each of which keeps its source.
    model = lazy.make_pipeline(preprocessing.StandardScaler(), backend())
    model.fit(*numbers[:2])
    raw = _explain(model, numbers, method="gradient")
    staged = _explain(model, numbers, method="gradient", at="standardscaler")
    assert staged.stage == "standardscaler"
    assert staged.feature_names == ("a", "b", "c")
    np.testing.assert_allclose(raw.values, staged.values, atol=1e-9)
    np.testing.assert_allclose(raw.full_values, staged.full_values)


def test_a_barrier_ends_the_attribution_and_is_reported(backend, numbers):
    model = lazy.make_pipeline(
        preprocessing.MinMaxScaler(),
        preprocessing.FunctionTransformer(lambda X: X + 1.0),
        preprocessing.StandardScaler(),
        backend(),
    ).fit(*numbers[:2])
    with pytest.warns(lazy.LazyWarning, match="'functiontransformer', a barr"):
        explanation = _explain(model, numbers, method="gradient")
    assert explanation.stage == "functiontransformer"
    (barrier,) = explanation.barriers
    assert barrier.step == "functiontransformer"
    assert "np.log1p" in barrier.reason
    # A stage named after the barrier warns of nothing; one before it has
    # the barrier in its way.
    staged = _explain(model, numbers, method="gradient", at="standardscaler")
    assert staged.barriers == ()
    with pytest.raises(ValueError, match="does not cross the later step"):
        _explain(model, numbers, method="gradient", at="minmaxscaler")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (
            {"at": "scaler"},
            r"one of interp.stages\(model\), \['input', 'standardscaler'\]",
        ),
        ({"at": "standardscaler", "baseline": [0.0]}, "of shape .3,."),
    ],
)
def test_a_bad_stage_or_baseline_is_refused_by_name(
    backend, numbers, options, message
):
    model = lazy.make_pipeline(preprocessing.StandardScaler(), backend())
    model.fit(*numbers[:2])
    with pytest.raises(ValueError, match=message):
        _explain(model, numbers, method="gradient", **options)
    with pytest.raises(ValueError, match=r"stages\(model\), \['input'\]"):
        _explain(model[-1], numbers, method="gradient", at="standardscaler")


def _tabularized(backend, **options):
    columns = {"cutout": lazy.image.Pixels(size=2, n_channels=1)}
    columns |= options.pop("more", {})
    return lazy.make_pipeline(lazy.Tabularizer(columns, **options), backend())


@pytest.mark.parametrize("table", ["reduce", "keep"])
@pytest.mark.parametrize("reducer", ["pca", "pls", "random"])
def test_gradients_reach_the_pixels_through_the_tabularizer(
    backend, images, reducer, table
):
    model = _tabularized(backend, n_columns=3, reducer=reducer, table=table)
    model.fit(*images[:2])
    explanation = _integrated(model, images)
    assert explanation.feature_names == ("cutout", "number")
    pixels = explanation.item_values["cutout"]
    assert pixels.shape == (1, N_ROWS, 4, 4, 1)
    np.testing.assert_allclose(
        pixels.sum(axis=(2, 3, 4)), explanation.values[..., 0]
    )


@pytest.mark.parametrize("n_columns", [3, None])
@pytest.mark.parametrize("table", ["reduce", "corr"])
def test_gradients_reach_the_pixels_through_a_block_of_statistics(
    backend, images, n_columns, table
):
    model = _tabularized(
        backend,
        n_columns=n_columns,
        table=table,
        statistics=lazy.image.Statistics(n_channels=1),
    )
    model.fit(*images[:2])
    assert ("statistics", "cutout") in model[0].methods_
    reduced = n_columns is not None and table == "reduce"
    for at in interp.stages(model):
        explanation = _integrated(model, images, at=at)
        assert explanation.feature_names == (
            "cutout",
            "table__pc0" if at == "tabularizer" and reduced else "number",
        )
    explanation = _integrated(model, images)
    pixels = explanation.item_values["cutout"]
    np.testing.assert_allclose(
        pixels.sum(axis=(2, 3, 4)), explanation.values[..., 0]
    )


@pytest.mark.parametrize("n_columns", [3, None])
def test_a_missing_item_or_number_gets_zero_through_the_tabularizer(
    backend, images, n_columns
):
    # A missing image in a third of the rows, the context's and the
    # explained ones', and a missing number in some others.
    parts = [part.copy() for part in images]
    for X in parts[0::2]:
        X["cutout"] = X["cutout"].astype(object)
        X.loc[X.index[::3], "cutout"] = None
        X.loc[X.index[1::4], "number"] = np.nan
    # TabPFN v3, which does not rank: on v3.5 the filled values tie a
    # third of the context rows at the baseline, where smoothed ranks
    # depart from the exact ones whatever n_steps.
    model = lazy.make_pipeline(
        lazy.Tabularizer(
            {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
            n_columns=n_columns,
        ),
        backend(version="v3"),
    ).fit(*parts[:2])
    # A missing image makes the items of different shapes, a barrier.
    with pytest.warns(lazy.LazyWarning, match="barrier"):
        explanation = _integrated(model, parts)
    assert explanation.feature_names == ("cutout", "number")
    X = parts[2]
    gone = np.column_stack([X["cutout"].isna(), X["number"].isna()])
    assert np.isfinite(explanation.values).all()
    assert gone.any(axis=0).all() and (explanation.values[:, gone] == 0).all()
    context = interp.explain_context(model, X, parts[3], *parts[:2])
    assert np.isfinite(context.values).all()


def test_an_exact_refit_gives_a_pls_reducer_its_targets(backend, items):
    model = _tabularized(
        backend,
        n_columns=2,
        reducer="pls",
        more={"notes": lazy.text.Hashing(n_features=4)},
    )
    model.fit(*items[:2])
    explanation = _explain(model, items, method="loco", exact=True)
    assert explanation.exact is True
    assert np.isfinite(explanation.values).all()


@pytest.mark.filterwarnings(
    "ignore:reducer='pls' keeps no column:lazy.LazyWarning"
)
def test_opening_a_column_of_which_the_reducer_kept_none_says_so(backend):
    rng = np.random.default_rng(0)
    signal, noise = rng.normal(size=(60, 4)), rng.normal(size=(60, 30))
    y = signal[:, 0] + 0.3 * rng.normal(size=60)
    X = pd.DataFrame(
        {
            "signal": [row.reshape(1, 1, 4) for row in signal],
            "noise": [row.reshape(1, 1, 30) for row in noise],
        }
    )
    columns = {
        "signal": lazy.image.Pixels(size=1, n_channels=4),
        "noise": lazy.image.Pixels(size=1, n_channels=30),
    }
    tab = lazy.Tabularizer(columns, n_columns=3, reducer="pls")
    model = lazy.make_pipeline(tab, backend()).fit(X[:40], y[:40])
    assert not any(
        name.startswith("noise") for name in model[0].get_feature_names_out()
    )
    with pytest.raises(
        ValueError,
        match=r"expand names \['noise'\], of which the step 'tabularizer',"
        r" with reducer='pls', keeps no column",
    ):
        interp.explain(
            model,
            X[40:],
            y[40:],
            X[:40],
            y[:40],
            method="loco",
            at="tabularizer",
            expand={"noise": "components"},
        )


def test_gradients_reach_the_pixels_through_a_users_network(backend, images):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    cnn = torch.nn.Sequential(
        torch.nn.Conv2d(1, 2, 3, padding=1),
        torch.nn.Tanh(),
        torch.nn.Flatten(),
        torch.nn.Linear(32, 3),
    )
    columns = {"cutout": lazy.encoders.Network(cnn, device="cpu")}
    model = lazy.make_pipeline(lazy.Tabularizer(columns), backend())
    explanation = _integrated(model.fit(*images[:2]), images)
    pixels = explanation.item_values["cutout"]
    assert pixels.shape == (1, N_ROWS, 4, 4, 1)
    np.testing.assert_allclose(
        pixels.sum(axis=(2, 3, 4)), explanation.values[..., 0]
    )


@pytest.mark.parametrize("method", ["gradient", "integrated_gradients"])
def test_a_table_of_items_alone_is_attributed_to_its_pixels(
    backend, images, method
):
    X_context, y_context, X, y = images
    only = [frame[["cutout"]] for frame in (X_context, X)]
    model = _tabularized(backend, n_columns=3).fit(only[0], y_context)
    explanation = interp.explain(
        model, only[1], y, only[0], y_context, method=method
    )
    assert explanation.feature_names == ("cutout",)
    assert explanation.item_values["cutout"].shape == (1, N_ROWS, 4, 4, 1)


def test_an_encoder_that_is_a_barrier_gives_its_columns_as_features(
    backend, items
):
    model = _tabularized(
        backend,
        more={"notes": lazy.text.Hashing(n_features=4)},
        n_columns=None,
    ).fit(*items[:2])
    with pytest.warns(lazy.LazyWarning, match=r"tabularizer\['notes'\]"):
        explanation = _explain(model, items, method="gradient")
    # The text's embedding is one feature, the text, unless opened.
    assert explanation.feature_names == ("cutout", "notes", "number")
    assert [b.step for b in explanation.barriers] == ["tabularizer['notes']"]
    assert "characters" in explanation.barriers[0].reason
    with pytest.warns(lazy.LazyWarning, match=r"tabularizer\['notes'\]"):
        opened = _explain(
            model, items, method="gradient", expand={"notes": "embedding"}
        )
    assert opened.feature_names == (
        "cutout",
        *(f"notes__text_hashing_{i}" for i in range(4)),
        "notes__text_hashing_norm",
        "number",
    )
    np.testing.assert_allclose(
        opened.values[..., 1:6].sum(axis=-1), explanation.values[..., 1]
    )
    # At the Tabularizer's output, its columns keep their sources.
    staged = _explain(model, items, method="gradient", at="tabularizer")
    assert staged.feature_names == ("cutout", "notes", "number")
    assert staged.item_values is None


def test_images_of_several_sizes_are_attributed_at_their_embedding(
    backend, images
):
    X_context, y_context, X, y = images
    X = X.assign(cutout=[np.ones((3, 5, 1)) * i for i in range(len(X))])
    model = _tabularized(backend, n_columns=None).fit(X_context, y_context)
    with pytest.warns(lazy.LazyWarning, match="do not all have one shape"):
        explanation = interp.explain(
            model, X, y, X_context, y_context, method="gradient"
        )
    assert explanation.feature_names == ("cutout", "number")


@pytest.mark.parametrize("pooling", ["geometric", "linear"])
def test_an_ensembles_gradients_are_those_of_its_pooled_density(
    backend, numbers, pooling
):
    members = [
        lazy.make_pipeline(preprocessing.StandardScaler(), backend()),
        backend(random_state=5),
    ]
    model = lazy.LazyEnsembleModel(members, pooling=pooling)
    model.fit(*numbers[:2])
    explanation = _integrated(model, numbers)
    assert explanation.feature_names == ("a", "b", "c")
    # The pass pools as predict does: its metrics, unsmoothed, are
    # predict's.
    _, _, X, y = numbers
    expected = interp._metric_values(
        model, X, y, True, model.grid_, explanation.metrics, None
    )
    np.testing.assert_allclose(
        explanation.full_values - explanation.smoothing_gap,
        expected,
        rtol=1e-4,
    )


def test_an_ensemble_of_one_member_explains_as_the_member(backend, numbers):
    member = lazy.make_pipeline(preprocessing.StandardScaler(), backend())
    model = lazy.LazyEnsembleModel([member], pooling="linear")
    model.fit(*numbers[:2])
    X_context, y_context, X, y = numbers
    grid = model.native_grid_
    pooled = _explain(model, numbers, method="gradient", y_grid=grid)
    alone = _explain(
        model.estimators_[0], numbers, method="gradient", y_grid=grid
    )
    # The pool restricts the member to the pooling grid, which holds all
    # but a sliver of its mass.
    np.testing.assert_allclose(pooled.values, alone.values, atol=5e-3)


def test_an_ensemble_reports_each_members_barriers_and_refuses_quantiles(
    backend, numbers
):
    blocked = lazy.make_pipeline(
        preprocessing.KBinsDiscretizer(4, encode="ordinal"), backend()
    )
    model = lazy.LazyEnsembleModel([blocked, backend()])
    model.fit(*numbers[:2])
    with pytest.warns(lazy.LazyWarning, match="tabpfn__kbinsdiscretizer"):
        explanation = _explain(model, numbers, method="gradient")
    assert explanation.barriers[0].step == "tabpfn__kbinsdiscretizer"
    # The first member's stage columns, named after it and the column
    # that each bins, then the second's raw columns.
    assert explanation.feature_names == (
        "tabpfn__a",
        "tabpfn__b",
        "tabpfn__c",
        "a",
        "b",
        "c",
    )
    quantile = lazy.LazyEnsembleModel([backend()], pooling="quantile")
    quantile.fit(*numbers[:2])
    with pytest.raises(ValueError, match="pooling='geometric' or 'linear'"):
        _explain(quantile, numbers, method="gradient")


def test_a_removal_method_at_a_stage_is_that_method_on_the_rest(items):
    X_context, y_context, X, y = items
    tab = lazy.Tabularizer(
        {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=2,
        remainder="drop",
        table="reduce",
        statistics=False,
    )
    model = lazy.make_pipeline(
        tab, standins.HistogramStandIn(n_estimators=2, progress=False)
    ).fit(X_context, y_context)
    grid = lazy.base.default_grid(
        float(y_context.min()), float(y_context.max())
    )
    components = {"cutout": "components"}
    staged = interp.explain(
        model,
        X,
        y,
        method="permutation",
        at="tabularizer",
        y_grid=grid,
        expand=components,
    )
    assert staged.stage == "tabularizer"
    assert staged.feature_names == ("cutout__pc0", "cutout__pc1")
    assert staged.levels == ("component", "component")
    direct = interp.explain(
        model[-1], model[0].transform(X), y, method="permutation", y_grid=grid
    )
    np.testing.assert_allclose(staged.values, direct.values)
    refit = interp.explain(
        model,
        X,
        y,
        X_context,
        y_context,
        method="loco",
        at="tabularizer",
        expand=components,
    )
    direct = interp.explain(
        model[-1],
        model[0].transform(X),
        y,
        model[0].transform(X_context),
        y_context,
        method="loco",
    )
    np.testing.assert_allclose(refit.values, direct.values)
    assert refit.feature_names == staged.feature_names


def test_context_gradients_stop_at_the_embeddings_unless_asked(backend, images):
    # The pixel encoder is linear and nothing is reduced, so a context
    # row's gradient times input is the same in its pixels and in its
    # embedding.
    X_context, y_context, X, y = images
    model = _tabularized(
        backend, n_columns=None, table="reduce", statistics=False
    ).fit(X_context, y_context)
    args = (model, X[:3], y[:3], X_context, y_context)
    at_embeddings = interp.explain_context(*args)
    at_pixels = interp.explain_context(*args, through_encoders=True)
    assert at_embeddings.values.shape == (1, 3, N_CONTEXT)
    np.testing.assert_allclose(
        at_embeddings.values, at_pixels.values, atol=1e-9
    )
    staged = interp.explain_context(*args, at="tabularizer")
    np.testing.assert_allclose(staged.values, at_embeddings.values, atol=1e-9)
    with pytest.raises(ValueError, match="at does not apply to method='loo'"):
        interp.explain_context(*args, method="loo", at="tabularizer")


def test_a_context_explanation_keeps_the_modalities_of_the_columns(
    backend, images
):
    X_context, y_context, X, y = images
    model = _tabularized(backend, n_columns=None).fit(X_context, y_context)
    # Behind the fitted steps, the model refitted is the pipeline's end.
    context = interp.explain_context(
        model, X[:2], y[:2], X_context, y_context, method="loo", exact=False
    )
    assert context.modalities == {"cutout": "image"}


def test_an_index_map_carries_the_gradient_back_to_the_pixels(backend, images):
    # The quarter turn moves each pixel, so its attribution moves back
    # with it: the image's top-left pixel gets what the encoder's cell at
    # the turned position got.
    X_context, y_context, X, y = images
    columns = lazy.image.Pixels(size=4, n_channels=1)
    plain = lazy.make_pipeline(
        lazy.Tabularizer({"cutout": columns}, n_columns=None), backend()
    ).fit(X_context, y_context)
    turned = lazy.make_pipeline(
        lazy.Tabularizer(
            {"cutout": [lazy.augment.Dihedral("rotate_90"), columns]},
            n_columns=None,
        ),
        backend(),
    ).fit(X_context, y_context)
    explanations = [
        interp.explain(model, X, y, X_context, y_context, method="gradient")
        for model in (plain, turned)
    ]
    assert explanations[1].feature_names == ("cutout", "number")
    # The fake reads the mean of its columns, which a turn leaves as it
    # is, so both models attribute alike, pixel by pixel.
    np.testing.assert_allclose(
        explanations[1].item_values["cutout"],
        explanations[0].item_values["cutout"],
        atol=1e-6,
    )


def test_a_remainder_that_is_a_barrier_ends_the_attribution_there(
    backend, images
):
    X_context, y_context, X, y = images
    tab = lazy.Tabularizer(
        {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=None,
        remainder=preprocessing.KBinsDiscretizer(3, encode="ordinal"),
    )
    model = lazy.make_pipeline(tab, backend()).fit(X_context, y_context)
    with pytest.warns(lazy.LazyWarning, match=r"tabularizer\[remainder\]"):
        explanation = interp.explain(
            model, X, y, X_context, y_context, method="gradient"
        )
    assert explanation.feature_names == ("cutout", "remainder__number")
    assert explanation.barriers[0].step == "tabularizer[remainder]"


def test_linear_pooling_has_a_finite_gradient_where_no_member_has_mass():
    torch = pytest.importorskip("torch")
    from lazy import _paths  # noqa: PLC0415 - beside torch.
    from lazy.models import _differentiable  # noqa: PLC0415 - as above.

    levels = np.linspace(0.0, 1.0, 5)
    locs = torch.tensor([[3.0, 4.0, 4.5, 5.0, 6.0]], requires_grad=True)
    parts = [_differentiable.TorchQuantiles(levels, locs) for _ in range(2)]
    grid = lazy.Grid.from_edges(
        np.linspace(0.0, 10.0, 21), normalization="trapezoid"
    )
    pooled = _paths._pool(parts, np.array([0.5, 0.5]), "linear", grid)
    (gradient,) = torch.autograd.grad(pooled.mean().sum(), locs)
    assert torch.isfinite(gradient).all() and bool(gradient.abs().sum() > 0)


@pytest.mark.parametrize("pooling", ["geometric", "linear"])
def test_the_pass_pools_members_with_mass_off_the_grid_as_predict_does(
    pooling,
):
    from lazy import _paths  # noqa: PLC0415 - beside torch.
    from lazy.models import _differentiable  # noqa: PLC0415 - as above.
    from lazy.models import ensemble  # noqa: PLC0415 - as above.

    edges = np.linspace(-10.0, 20.0, 31)
    generator = np.random.default_rng(0)
    # The second member puts far more of its mass beyond the pooling
    # grid than the first, so renormalizing each member first would move
    # the pool.
    masses = [generator.random((3, 30)) for _ in range(2)]
    masses[1][:, 20:] *= 20.0
    grid = lazy.Grid.linear(0.0, 10.0, 20, normalization="histogram")
    weights = np.array([0.3, 0.7])
    pooled = _paths._pool(
        [
            _differentiable.TorchHistogram(edges, torch.log(torch.tensor(m)))
            for m in masses
        ],
        weights,
        pooling,
        grid,
    )
    expected = ensemble._pool(
        [lazy.distributions.HistogramDistribution(edges, m) for m in masses],
        weights,
        pooling,
        grid,
    )
    np.testing.assert_allclose(
        pooled._probabilities().numpy(), expected.probabilities, rtol=1e-12
    )


def test_an_ensemble_of_backends_takes_a_baseline_of_the_tables_columns(
    backend, numbers
):
    model = lazy.LazyEnsembleModel([backend(), backend(random_state=5)])
    model.fit(*numbers[:2])
    explanation = _explain(
        model, numbers, method="integrated_gradients", baseline=[1.0, 1.0, 1.0]
    )
    assert explanation.feature_names == ("a", "b", "c")
    assert np.isfinite(explanation.values).all()


def test_a_pipelines_gradient_reads_named_columns_as_predict_does(
    backend, numbers
):
    X_context, y_context, X, y = numbers
    # A ColumnTransformer picks its columns by name, as predict does.
    scaled = compose.ColumnTransformer(
        [("s", preprocessing.StandardScaler(), ["c", "a"])],
        remainder="passthrough",
    )
    model = lazy.make_pipeline(scaled, backend()).fit(X_context, y_context)
    straight = _explain(model, numbers, method="gradient")
    swapped = ["c", "a", "b"]
    moved = interp.explain(
        model, X[swapped], y, X_context[swapped], y_context, method="gradient"
    )
    assert moved.feature_names == ("c", "a", "b")
    np.testing.assert_allclose(
        moved.values, straight.values[..., [2, 0, 1]], rtol=1e-9, atol=1e-12
    )


def test_a_missing_value_before_an_imputer_gets_zero_at_the_raw_columns(
    backend, numbers
):
    from sklearn import impute  # noqa: PLC0415 - used here alone.

    X_context, y_context, X, y = numbers
    holed, X = X_context.copy(), X.copy()
    holed.iloc[0, 1] = np.nan
    X.iloc[2, 0] = np.nan
    model = lazy.make_pipeline(impute.SimpleImputer(), backend())
    model.fit(holed, y_context)
    # The imputer fills the row's missing value before the model, so at
    # the raw columns it has no gradient, and at the imputer's output the
    # filled value is a value like any other.
    raw = interp.explain(model, X, y, holed, y_context, method="gradient")
    staged = interp.explain(
        model, X, y, holed, y_context, method="gradient", at="simpleimputer"
    )
    assert np.isfinite(raw.values).all() and np.isfinite(staged.values).all()
    assert raw.values[0, 2, 0] == 0
    assert np.abs(raw.values[0, 2, 1:]).sum() > 0


def test_only_the_barrier_that_ends_the_attribution_is_reported(
    backend, images
):
    X_context, y_context, X, y = images
    model = lazy.LazyPipeline(
        [
            (
                "tab",
                lazy.Tabularizer(
                    {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
                    n_columns=2,
                ),
            ),
            ("bins", preprocessing.KBinsDiscretizer(3, encode="ordinal")),
            ("model", backend()),
        ]
    ).fit(X_context, y_context)
    with pytest.warns(lazy.LazyWarning) as caught:
        explanation = interp.explain(
            model, X, y, X_context, y_context, method="gradient"
        )
    assert [b.step for b in explanation.barriers] == ["bins"]
    assert not any("'tab'" in str(w.message) for w in caught)


def test_a_wrong_groups_is_refused_before_any_pass(
    backend, numbers, monkeypatch
):
    model = backend().fit(*numbers[:2])

    def no_pass(*args, **kwargs):
        raise AssertionError("a pass ran before groups was checked")

    monkeypatch.setattr(interp._paths.differentiable, "density", no_pass)
    with pytest.raises(ValueError, match="zz"):
        _explain(model, numbers, method="gradient", groups={"g": ["zz"]})


def _three_items(backend, **options):
    """The image, the text and a series of ``items``, and a fake model."""
    columns = {
        "cutout": lazy.image.Pixels(size=2, n_channels=1),
        "notes": lazy.text.Hashing(n_features=4),
        "curve": lazy.time.Statistics(),
    }
    return lazy.make_pipeline(lazy.Tabularizer(columns, **options), backend())


@pytest.fixture(name="series")
def _series(items):
    """``items`` with a series of eight values per row."""
    rng = np.random.default_rng(6)
    return tuple(
        part.assign(curve=[rng.normal(size=8) for _ in range(len(part))])
        if isinstance(part, pd.DataFrame)
        else part
        for part in items
    )


@pytest.mark.filterwarnings("ignore:.*a barrier to gradients:lazy.LazyWarning")
def test_a_series_of_nan_is_explained_as_a_missing_item(backend, series):
    X_context, y_context, X, y = series
    model = _three_items(backend).fit(X_context, y_context)
    explanations = []
    for gone in (None, np.full(8, np.nan)):
        curves = [gone, *X["curve"].iloc[1:]]
        explanations.append(
            interp.explain(
                model,
                X.assign(curve=curves),
                y,
                X_context,
                y_context,
                method="gradient",
            )
        )
    missing, nan = explanations
    # The series' values get no attribution: it stops at the embedding.
    assert "tabularizer['curve']" in [b.step for b in nan.barriers]
    assert nan.barriers == missing.barriers
    np.testing.assert_array_equal(nan.values, missing.values)


@pytest.mark.filterwarnings("ignore:.*a barrier to gradients:lazy.LazyWarning")
@pytest.mark.parametrize("n_columns", [None, 4])
def test_integrated_gradients_start_at_every_stage_and_sum_to_the_gain(
    backend, series, n_columns
):
    model = _three_items(
        backend, n_columns=n_columns, table="reduce", statistics=False
    ).fit(*series[:2])
    for at in interp.stages(model):
        explanation = _integrated(model, series, at=at)
        # Each source column is one feature at every stage, but the
        # number, which the table's reduced column mixes at the output.
        reduced = at == "tabularizer" and n_columns is not None
        assert explanation.feature_names == (
            "cutout",
            "notes",
            "curve",
            "table__pc0" if reduced else "number",
        )
        if at == "tabularizer['cutout']":
            # The image at its embedding, the series at its values, and
            # the text, a barrier, at its embedding.
            assert explanation.stage == at
            assert list(explanation.item_values) == ["curve"]
            assert explanation.barriers[0].step == "tabularizer['notes']"
        if at == "tabularizer['notes']":
            assert explanation.barriers == ()


def test_a_linear_encoders_embedding_gets_what_its_pixels_get(backend, images):
    # Pixels averages areas, a linear map, and the baselines are means, so
    # gradient times input is the same in the pixels and in the embedding.
    X_context, y_context, X, y = images
    model = _tabularized(
        backend, n_columns=3, table="reduce", statistics=False
    ).fit(X_context, y_context)
    args = (model, X, y, X_context, y_context)
    pixels = interp.explain(*args, method="gradient")
    for at in ("tabularizer['cutout']", "tabularizer[*]"):
        embedded = interp.explain(*args, method="gradient", at=at)
        np.testing.assert_allclose(embedded.values, pixels.values, atol=1e-9)
        opened = interp.explain(
            *args, method="gradient", at=at, expand={"cutout": "embedding"}
        )
        assert opened.feature_names == (*CUTOUT, "number")
        np.testing.assert_allclose(
            opened.values[..., :4].sum(axis=-1),
            pixels.values[..., 0],
            atol=1e-9,
        )
    context = interp.explain_context(
        *args, at="tabularizer['cutout']", through_encoders=True
    )
    np.testing.assert_allclose(
        context.values, interp.explain_context(*args).values, atol=1e-9
    )


@pytest.mark.filterwarnings("ignore::lazy.EnsembleSizeWarning")
def test_an_ensemble_attributes_at_its_members_embedding(backend, images):
    members = [
        _tabularized(backend, n_columns=3, table="reduce", statistics=False),
        _tabularized(backend, n_columns=None, table="reduce", statistics=False),
    ]
    model = lazy.LazyEnsembleModel(members).fit(*images[:2])
    # The members are alike up to the embedding, whose columns are then
    # the same in both, and each is one feature over the members.
    explanation = _explain(
        model,
        images,
        method="gradient",
        at="tabularizer['cutout']",
        expand={"cutout": "embedding"},
    )
    assert explanation.stage == "tabularizer['cutout']"
    assert explanation.feature_names == (*CUTOUT, "number")
    with pytest.raises(ValueError, match="tabularizer.n_columns is 3 and No"):
        _explain(model, images, method="gradient", at="tabularizer")


@pytest.mark.parametrize("method", ["loco", "permutation"])
def test_the_trained_reducers_embedding_taken_as_one_feature_is_the_column(
    backend, images, method
):
    X_context, y_context, X, y = images
    tab = lazy.Tabularizer(
        {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=2,
        reducer=lazy.encoders.AdaptiveReducer(n_steps=2),
    )
    model = lazy.make_pipeline(tab, backend()).fit(X_context, y_context)
    assert "tabularizer['cutout']" in interp.stages(model)
    grid = lazy.base.default_grid(
        min(y.min(), y_context.min()), max(y.max(), y_context.max())
    )
    options = {"method": method, "y_grid": grid}
    if method == "loco":
        # The whole model refits at the input, as at the embedding.
        options |= {"X_context": X_context, "y_context": y_context}
        options["exact"] = True
    raw = interp.explain(model, X, y, **options)
    embedded = interp.explain(
        model, X, y, at="tabularizer['cutout']", **options
    )
    np.testing.assert_allclose(embedded.values, raw.values, atol=1e-9)
    np.testing.assert_allclose(embedded.full_values, raw.full_values)


def test_an_ensemble_refuses_stages_after_each_members_own_trained_reducer(
    backend,
):
    tab = lazy.Tabularizer(
        {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=2,
        reducer=lazy.encoders.AdaptiveReducer(n_steps=2),
    )
    pipe = lazy.make_pipeline(tab, backend())
    model = lazy.LazyEnsembleModel([pipe, pipe])
    # Each member trains its own reducer, whose columns are then
    # unrelated; the embedding before it is shared.
    assert "tabularizer['cutout']" in interp.stages(model)
    assert "tabularizer" not in interp.stages(model)


@pytest.mark.parametrize("reducer", ["pca", "mlp"])
def test_a_frozen_shapley_run_never_fits_the_tabularizer(
    backend, images, monkeypatch, reducer
):
    X_context, y_context, X, y = images
    if reducer == "mlp":
        reducer = lazy.encoders.AdaptiveReducer(n_steps=2)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(X_context, y_context)
    network = model[0].network_
    fits = []
    for name in ("fit", "fit_transform", "_fit_through"):
        monkeypatch.setattr(
            lazy.Tabularizer, name, lambda *args, _name=name: fits.append(_name)
        )
    explanation = _explain(model, images, method="shapley")
    assert explanation.exact is False
    assert not fits
    assert model[0].network_ is network


def test_the_whole_context_behind_a_trained_network_is_refused_naming_its_rows(
    backend, images, beaten
):
    X_context, y_context, X, y = images
    reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(X_context, y_context)
    assert model[0].best_step_ > 0
    # The model was fitted on the rows of context_rows_, not on every row.
    with pytest.raises(ValueError, match="rows of its context_rows_"):
        _explain(model, images, method="loco", exact=False)


def test_a_network_kept_at_step_0_suggests_no_rows(backend, images, beaten):
    X_context, y_context, _, _ = images
    reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=0)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(X_context, y_context)
    # The network read no target, so the model read every row.
    assert model[0].kept_ == "network" and model[0].best_step_ == 0
    assert len(model[0].context_rows_) == len(y_context)
    assert interp._rows_remedy(model) == ""


@pytest.mark.parametrize("seeds", [(0, 0), (0, 1)])
def test_an_ensembles_members_of_other_rows_are_told_no_context_is_theirs(
    backend, images, beaten, seeds
):
    X_context, y_context, _, _ = images
    members = [
        _tabularized(
            backend,
            n_columns=2,
            reducer=lazy.encoders.AdaptiveReducer(
                architecture="joint", n_steps=2, random_state=seed
            ),
        )
        for seed in seeds
    ]
    model = lazy.LazyEnsembleModel(members).fit(X_context, y_context)
    rows = [member[0].context_rows_ for member in model.estimators_]
    assert any(len(one) < len(y_context) for one in rows)
    remedy = interp._rows_remedy(model)
    if seeds[0] == seeds[1]:
        # One split: the members' rows are one context.
        np.testing.assert_array_equal(*rows)
        assert "rows of its context_rows_" in remedy
    else:
        assert not np.array_equal(*rows)
        assert "no one X_context is every member's" in remedy
        assert "same random_state" in remedy


def test_a_mixing_reducers_absent_column_goes_in_as_missing(
    backend, images, beaten
):
    X_context, y_context, X, y = images
    reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(X_context, y_context)
    # The model reads every row but the network's training queries.
    rows = model[0].context_rows_
    X_context, y_context = X_context.iloc[rows], np.asarray(y_context)[rows]
    explanation = _explain(model, (X_context, y_context, X, y), method="loco")
    assert explanation.feature_names == ("number", "cutout")
    tab = model[0]

    def without(table, column):
        """The table with ``column`` missing: no items, or NaN."""
        missing = np.nan if column == "number" else [None] * len(table)
        return tab.transform(table.assign(**{column: missing}))

    for position, column in enumerate(explanation.feature_names):
        clone = sklearn_base.clone(model[-1]).fit(
            without(X_context, column), y_context
        )
        expected = interp._metric_values(
            clone,
            without(X, column),
            y,
            True,
            model[-1].grid_,
            explanation.metrics,
            None,
        )
        np.testing.assert_allclose(
            explanation.values[..., position],
            explanation.full_values - expected,
        )


def test_a_refit_after_a_trained_reducer_takes_the_whole_context(
    backend, images, beaten
):
    X_context, y_context, X, y = images
    reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(X_context, y_context)
    # The refit trains the reducer again on the whole context, and fits
    # the rest on the rows that its network leaves the model.
    explanation = _explain(
        model, images, method="loco", at="tabularizer", exact=True
    )
    assert explanation.exact is True
    assert np.isfinite(explanation.values).all()


def test_a_mixing_reducer_finds_its_sources_without_column_names(
    backend, images, beaten
):
    X_context, y_context, X, y = (
        frame.rename(columns={"number": 7, "cutout": 9})
        if isinstance(frame, pd.DataFrame)
        else frame
        for frame in images
    )
    tab = lazy.Tabularizer(
        {9: lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=2,
        reducer=lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2),
    )
    model = lazy.make_pipeline(tab, backend()).fit(X_context, y_context)
    rows = model[0].context_rows_
    explanation = interp.explain(
        model,
        X,
        y,
        X_context.iloc[rows],
        np.asarray(y_context)[rows],
        method="loco",
    )
    # Each column, named x0 and x1, is set missing when it is left out.
    assert explanation.exact is False
    assert (np.abs(explanation.values) > 0).any(axis=(0, 1)).all()


def test_a_frozen_fit_keeps_the_columns_of_a_source_still_present(
    backend, images, monkeypatch
):
    # Pixels(size=2) averages each 2 by 2 patch into a column. Without a
    # patch, its pixels take their mean, so its column is the same in
    # every row; but the image is still present, so the column stays.
    X_context, y_context, X, y = images
    model = _tabularized(
        backend, n_columns=None, table="reduce", statistics=False
    ).fit(X_context, y_context)
    widths = []
    fit = type(model[-1]).fit

    def counted(self, X, *args, **kwargs):
        """The fake's fit, counting the columns that it is given."""
        widths.append(np.shape(X)[1])
        return fit(self, X, *args, **kwargs)

    monkeypatch.setattr(type(model[-1]), "fit", counted)
    explanation = _explain(
        model, images, method="loco", expand={"cutout": ("elements", 2)}
    )
    assert explanation.exact is False
    assert len(explanation.feature_names) == 5
    # Of the run of the patches and the number, before the column level's:
    # every coalition but the one without the number has every column.
    assert sorted(widths[:6]) == [4, *[5] * 5]


def _builds_up_from_shapleys_ends(model, data, **options):
    """A row's build-up, checked against the ends of its Shapley values."""
    X_context, y_context, X, y = data
    arguments = (model, X, y, X_context, y_context)
    explanation = interp.explain(*arguments, method="shapley", **options)
    built = interp.buildup(
        *arguments, row=2, explanation=explanation, **options
    )
    assert built.feature_names == explanation.feature_names
    assert built.levels == explanation.levels
    np.testing.assert_allclose(
        built.scores[:, 0], explanation.base_values[:, 2]
    )
    np.testing.assert_allclose(
        built.scores[:, -1], explanation.full_values[:, 2]
    )
    return built


def test_a_buildup_by_modality_adds_each_group_whole(backend, series):
    model = _three_items(backend).fit(*series[:2])
    groups = interp.groups_by(model, series[2])
    built = _builds_up_from_shapleys_ends(model, series, groups=groups)
    assert set(built.feature_names) == {"tabular", "image", "text", "time"}
    assert len(built.steps) == 5
    drawn = built.plot()
    plt.close(drawn.figure)
    assert "by modality group" in drawn.caption


def test_a_buildup_at_an_embedding_adds_its_dimensions(backend, images):
    model = _tabularized(
        backend, n_columns=3, table="reduce", statistics=False
    ).fit(*images[:2])
    built = _builds_up_from_shapleys_ends(
        model, images, at="tabularizer[*]", expand={"cutout": "embedding"}
    )
    assert built.feature_names == ("number", *CUTOUT)
    assert built.exact is True
    drawn = built.plot()
    plt.close(drawn.figure)
    assert "by column and embedding dimension of cutout" in drawn.caption


@pytest.mark.parametrize(
    "table", [{"remainder": "drop"}, {"table": "keep"}], ids=["drop", "keep"]
)
@pytest.mark.parametrize(
    ("reducer", "label"),
    [("pca", "pc 0"), ("pls", "pls 0"), ("random", "rp 0")],
)
def test_an_opened_reduced_column_is_labelled_by_its_reducer(
    images, reducer, label, table
):
    X_context, y_context, X, y = images
    tab = lazy.Tabularizer(
        {"cutout": lazy.image.Pixels(size=2, n_channels=1)},
        n_columns=2,
        reducer=reducer,
        **table,
    )
    model = lazy.make_pipeline(
        tab, standins.HistogramStandIn(n_estimators=2, progress=False)
    ).fit(X_context, y_context)
    explanation = interp.explain(
        model,
        X,
        y,
        method="permutation",
        at="tabularizer",
        y_grid=lazy.base.default_grid(
            float(y_context.min()), float(y_context.max())
        ),
        expand={"cutout": "components"},
    )
    drawn = lazy.plotting.plot_importance(explanation)
    plt.close(drawn.figure)
    labels = [t.get_text() for t in drawn.figure.axes[-1].get_yticklabels()]
    assert label in labels


def test_a_buildup_after_a_trained_reducer_adds_its_mixed_columns(
    backend, images, beaten
):
    reducer = lazy.encoders.AdaptiveReducer(architecture="joint", n_steps=2)
    model = _tabularized(backend, n_columns=2, reducer=reducer)
    model.fit(*images[:2])
    built = _builds_up_from_shapleys_ends(model, images, at="tabularizer")
    assert set(built.levels) == {"mixed"}
    drawn = built.plot()
    plt.close(drawn.figure)
    labels = [t.get_text() for t in drawn.axes[0].get_yticklabels()]
    assert all(label.endswith("(mixed)") for label in labels[1:])
    assert "by mixed reduced column" in drawn.caption


def test_a_frozen_coalition_drops_the_columns_its_absences_make_constant(
    backend, series, monkeypatch
):
    model = _three_items(backend, n_columns=4).fit(*series[:2])
    end = type(model.steps[-1][1])
    fit = end.fit

    def strict(self, X, y):
        # TabPFN fails on a table whose every column is constant.
        table = np.asarray(X, dtype=float)
        if len(table) > 1 and np.ptp(table, axis=0).max() == 0:
            raise ValueError("every column is constant")
        return fit(self, X, y)

    monkeypatch.setattr(end, "fit", strict)
    groups = interp.groups_by(model, series[2])
    explanation = interp.explain(
        *(model, series[2], series[3], *series[:2]),
        method="shapley",
        groups=groups,
        exact=False,
    )
    assert np.isfinite(explanation.values).all()


def _needs_targets(network, items, y, random_state):
    """A trainer that trains nothing, and fails without the targets."""
    assert y is not None and len(y) == len(items)


def test_refitting_a_stage_passes_the_targets_to_a_network_that_trains(
    backend, images
):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    cnn = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(16, 3))
    columns = {
        "cutout": lazy.encoders.Network(cnn, device="cpu", train=_needs_targets)
    }
    model = lazy.make_pipeline(lazy.Tabularizer(columns), backend())
    # The embedding of a column refits that column's encoder on the context.
    at = "tabularizer['cutout']"
    explanation = _explain(model.fit(*images[:2]), images, method="loco", at=at)
    assert explanation.stage == at


def _selecting(images, method):
    """The images beside a wider table, behind a Tabularizer that selects.

    The image's embedding of four columns and the table of four keep
    two of each by ``method``.
    """
    rng = np.random.default_rng(5)
    parts = list(images)
    for k in (0, 2):
        parts[k] = parts[k].assign(
            **{name: rng.normal(size=len(parts[k])) for name in ("p", "q", "r")}
        )
    tab = lazy.Tabularizer(
        {
            "cutout": lazy.Source(
                lazy.image.Pixels(size=2, n_channels=1),
                method=method,
                columns=2,
            )
        },
        n_columns=4,
        table=method,
        statistics=False,
    )
    return tab, parts


@pytest.mark.parametrize("method", ["corr", "qr", "leverage"])
@pytest.mark.parametrize("at", [None, "tabularizer", "tabularizer[*]"])
@pytest.mark.parametrize(
    "options",
    [
        {"method": "loco", "exact": True},
        {"method": "shapley", "exact": True},
        {"method": "gradient"},
    ],
    ids=["loco", "shapley", "gradient"],
)
def test_attributions_run_through_selected_sources_at_every_stage(
    backend, images, method, at, options
):
    tab, parts = _selecting(images, method)
    model = lazy.make_pipeline(tab, backend()).fit(*parts[:2])
    assert model[0].methods_ == {
        ("items", "cutout"): (method, 2),
        ("table", None): (method, 2),
    }
    explanation = _explain(model, parts, at=at, **options)
    assert np.isfinite(explanation.values).all()
    if at is None:
        assert set(explanation.feature_names) == {"cutout", *"pqr", "number"}
    if at == "tabularizer":
        # The embedding's columns are the cutout's, and each column of the
        # table selected is its own.
        table = model[0].selected_["table", None]
        assert set(explanation.feature_names) == {
            "cutout",
            *(name.removeprefix("remainder__") for name in table),
        }


def test_micro_batched_encoder_vjp_matches_single_pass_reference(
    backend, images, monkeypatch
):
    X_context, y_context, X, y = images
    X_sub, y_sub = X.iloc[:3], y[:3]
    pipe = _tabularized(
        lambda: backend(random_state=0), n_columns=3, statistics=False
    ).fit(X_context, y_context)
    pipe_two = _tabularized(
        lambda: backend(random_state=1), n_columns=3, statistics=False
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.EnsembleSizeWarning)
        ens = lazy.LazyEnsembleModel([pipe, pipe_two], pooling="linear").fit(
            X_context, y_context
        )

    image_leaf = _steps.Leaf(
        ("cutout",), np.zeros((2, 4, 4, 1)), None, per_column=False
    )
    series_leaf = _steps.Leaf(
        ("curve",), np.zeros((2, 10)), None, per_column=False
    )
    table_leaf = _steps.Leaf(("x",), np.zeros((2, 3)), None, per_column=True)
    assert interp._item_sub_batch([image_leaf, table_leaf]) == 4
    assert interp._item_sub_batch([series_leaf, table_leaf]) == 8
    assert interp._item_sub_batch([table_leaf]) is None

    encoder = pipe[0].encoders_["cutout"]
    orig_forward = encoder.forward
    call_sizes = []

    def spy_forward(items):
        call_sizes.append(len(items))
        return orig_forward(items)

    data_sub = (X_context, y_context, X_sub, y_sub)
    options = {
        "method": "integrated_gradients",
        "n_steps": 4,
        "metric": ["nll", "mean"],
    }
    for index, model in enumerate((pipe, ens)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lazy.LazyWarning)
            monkeypatch.setattr(interp, "_item_sub_batch", lambda _: None)
            ref = _explain(model, data_sub, **options)
            call_sizes.clear()
            if index == 0:
                monkeypatch.setattr(encoder, "forward", spy_forward)
            monkeypatch.setattr(interp, "_item_sub_batch", lambda _: 2)
            batched = _explain(model, data_sub, **options)
            if index == 0:
                monkeypatch.setattr(encoder, "forward", orig_forward)
                # Initial entry checks context rows (size 3); subsequent loop
                # micro-batches path points (15 forward, 12 backward non-
                # baseline) in sizes <= 2.
                path_calls = call_sizes[1:]
                assert len(path_calls) >= 14
                assert max(path_calls) <= 2
        np.testing.assert_allclose(
            batched.values, ref.values, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            batched.item_values["cutout"],
            ref.item_values["cutout"],
            rtol=1e-5,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            batched.full_values, ref.full_values, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            batched.base_values, ref.base_values, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            batched.draws, ref.draws, rtol=1e-5, atol=1e-6
        )


def test_categorical_remainder_gradient_error_explains_discrete_barrier(
    backend, images
):
    X_context, y_context, X, y = images
    kinds = pd.Categorical(
        np.array(["a", "b", "c"])[np.arange(len(X_context) + len(X)) % 3]
    )
    X_cat_ctx = X_context.assign(kind=kinds[: len(X_context)])
    X_cat = X.assign(kind=kinds[len(X_context) :])
    passthrough = _tabularized(
        lambda: backend(random_state=0), table="reduce"
    ).fit(X_cat_ctx, y_context)
    with pytest.raises(
        ValueError,
        match=(
            r"(?s)pass through 'tabularizer' unchanged"
            r".*remainder=.*n_columns="
        ),
    ):
        interp.explain(
            passthrough, X_cat, y, X_cat_ctx, y_context, method="gradient"
        )
    reduced = _tabularized(
        lambda: backend(random_state=0), n_columns=3, table="reduce"
    ).fit(X_cat_ctx, y_context)
    with pytest.raises(
        ValueError,
        match=r"(?s)categorical_encoder.*at='tabularizer'.*remainder=",
    ):
        interp.explain(
            reduced, X_cat, y, X_cat_ctx, y_context, method="gradient"
        )
    after = interp.explain(
        reduced,
        X_cat,
        y,
        X_cat_ctx,
        y_context,
        method="gradient",
        at="tabularizer",
    )
    assert "cutout" in after.feature_names
