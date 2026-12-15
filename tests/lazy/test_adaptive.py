# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The Tabularizer's adaptive reducer, trained through a pipeline's model."""

import pickle

import fakes
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn import base as sklearn_base
from sklearn import compose
from sklearn import exceptions
from sklearn import preprocessing
import standins

import lazy
from lazy import _stages
from lazy import encoders
from lazy import interp
from lazy.encoders import _adaptive
from lazy.encoders import tabularizer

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
    )
    return lazy.make_pipeline(tab, sklearn_base.clone(model))


def _as_images(X):
    """Each series as an image of one pixel and six channels."""
    return X.assign(curve=[curve.reshape(1, 1, 6) for curve in X["curve"]])


def test_step_zero_is_pca_then_the_model(model, data):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    adaptive = _pipeline(model, n_steps=0).fit(X, y)
    fixed = _pipeline(model).fit(X, y)
    assert len(adaptive[0].history_) == 1 and adaptive[0].best_step_ == 0
    np.testing.assert_allclose(
        adaptive[0].transform(X_test), fixed[0].transform(X_test)
    )
    np.testing.assert_allclose(
        adaptive.predict_proba(X_test), fixed.predict_proba(X_test)
    )
    assert list(adaptive[0].get_feature_names_out()) == [
        "curve__z0",
        "curve__z1",
        "table__z0",
    ]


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
    # The model was fitted again on what the trained reducer gives.
    np.testing.assert_allclose(
        fitted.predict(X[:5], method="mode"),
        sklearn_base.clone(model)
        .fit(fitted[0].transform(X), y)
        .predict(fitted[0].transform(X[:5]), method="mode"),
    )


def test_a_training_that_only_worsens_keeps_the_start(model, data):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    worse = _pipeline(model, n_steps=1, learning_rate=10.0).fit(X, y)
    nll = worse[0].history_["validation_nll"]
    assert nll[1] > nll[0]
    assert worse[0].best_step_ == 0
    np.testing.assert_allclose(
        worse[0].transform(X_test),
        _pipeline(model, n_steps=0).fit(X, y)[0].transform(X_test),
    )


def test_the_same_seed_gives_the_same_fit_and_another_seed_another(model, data):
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
        ).fit(X)


def test_a_gradient_method_passes_the_trained_reducer(model, data):
    X, y, X_test, y_test = data
    X, X_test = _as_images(X), _as_images(X_test)
    fitted = _pipeline(model, n_steps=2).fit(X, y)
    explanation = interp.explain(
        fitted, X_test[:4], y_test[:4], X, y, method="gradient"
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
    # Once on the support rows for the training, once after it.
    assert calls == {"items": len(X), "fits": 2}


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
    # With them before the training, without them on the support rows and
    # after it.
    np.testing.assert_array_equal(seen[0], weights)
    assert seen[1:] == [None, None]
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
    )
    with pytest.raises(RuntimeError):
        tab.fit(X)
    with pytest.raises(exceptions.NotFittedError):
        tab.transform(X)


def test_a_refit_at_a_stage_trains_the_reducer_through_the_model(model, data):
    X, y, X_test = _as_images(data[0]), data[1], _as_images(data[2])
    pipe = _pipeline(model, n_steps=30, learning_rate=1e-2)
    fitted = sklearn_base.clone(pipe).fit(X, y)
    assert fitted[0].best_step_ > 0
    _, stage, context, _ = _stages.cut(pipe, "tabularizer", X_test, X, y, True)
    np.testing.assert_allclose(context, fitted[0].transform(X))
    np.testing.assert_allclose(stage, fitted[0].transform(X_test))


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


def test_the_network_reads_a_mask_and_a_missing_item_stays_nan(model, data):
    X, X_test = _two_items(data)
    X.loc[[4, 11], "right"] = None
    X_test.loc[0, "left"] = None
    pixels = lazy.image.Pixels(size=1, n_channels=3)
    reducer = encoders.AdaptiveReducer(
        n_steps=20, learning_rate=1e-2, block_dropout=0.3
    )
    tab = lazy.Tabularizer(
        {"left": pixels, "right": pixels}, n_columns=4, reducer=reducer
    )
    fitted = lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, data[1])
    # The hidden layer reads the six standardized columns and the two masks.
    assert fitted[0].network_["hidden_weight"].shape == (64, 8)
    # A step may be infinite, a query outside that step's buckets, and
    # then makes no update; the mask never makes the training NaN.
    assert not np.isnan(fitted[0].history_["train_nll"]).any()
    out = fitted[0].transform(X_test)
    left = [name for name in out.columns if name.startswith("left__")]
    right = [name for name in out.columns if name.startswith("right__")]
    assert out.loc[0, left].isna().all() and not out.loc[0, right].isna().any()
    # Each trained loading stays inside its own embedding's columns.
    owner = np.repeat([0, 1], 3)
    outside = owner != fitted[0].blocks_[:, None]
    assert not fitted[0].network_["components"][outside].any()
    # The other item's columns depend on the mask of the missing one.
    whole = X_test.copy()
    whole.loc[0, "left"] = X.loc[0, "left"]
    assert not np.allclose(
        out.loc[0, right], fitted[0].transform(whole).loc[0, right]
    )
    assert fitted.predict(X_test, method="mode").shape == (len(X_test),)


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
    reduce = tabularizer._Components.__call__

    def spy(self, joined, absent, fill=np.nan):
        # Training's calls, on torch: no row lacks every item.
        if not isinstance(absent, np.ndarray):
            seen.append(absent.all(dim=1))
        return reduce(self, joined, absent, fill)

    monkeypatch.setattr(tabularizer._Components, "__call__", spy)
    pixels = lazy.image.Pixels(size=1, n_channels=3)
    tab = lazy.Tabularizer(
        {"left": pixels, "right": pixels},
        n_columns=4,
        reducer=encoders.AdaptiveReducer(n_steps=5, block_dropout=0.5),
    )
    lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, data[1])
    assert seen and not any(bool(rows.any()) for rows in seen)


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
            module, n_steps=3, learning_rate=1e-2, validate_every=1
        ),
    )
    fitted = lazy.make_pipeline(tab, model).fit(X, y)
    # Recorded with every row mapped in each pass of training; mapping
    # only the rows a pass reads moves them by about 1e-2. Machines differ
    # by about 1e-8, through float rounding over the training steps.
    pinned = [
        [-0.14721366611853426, -0.4420775503241127, 0.5087053001240148],
        [-0.14495791363654875, 0.2591597473791045, -0.15681050782230327],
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
    # The defaults, 1024 and 256, on 120 rows: 24 validation queries, then
    # 24 training queries (query_fraction) and the other 72 as support.
    _pipeline(model, n_steps=3).fit(X, y)
    training = [p for p in passes if p[0]]
    assert all(len(c) == 72 and 0 < n <= 24 for _, c, n in training)
    # Every row that is not a validation query may be in each step, so a
    # step differs from another in which rows are queries.
    assert len({c for _, c, _ in training}) == 4


@pytest.mark.parametrize(
    ("setting", "error"),
    [
        ({"support_size": 0}, ValueError),
        ({"query_size": 2.5}, TypeError),
        ({"validate_first": -1}, ValueError),
        ({"validate_first": 2.5}, TypeError),
        ({"validate_every": 0}, ValueError),
        ({"patience": 0}, ValueError),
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


def test_an_episode_has_its_queries_when_too_few_rows_are_preferred():
    rng = np.random.default_rng(0)
    askable = np.zeros(50, dtype=bool)
    askable[[3, 7]] = True
    support, queries = encoders._adaptive._episode(
        np.arange(50), 30, 5, rng, askable
    )
    assert len(support) == 30 and len(queries) == 5
    assert not np.intersect1d(support, queries).size
    # The preferred rows that the support leaves are queries.
    assert set(np.setdiff1d([3, 7], support)) <= set(queries)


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
    # A step this large only worsens the validation NLL.
    worse = _pipeline(
        model,
        n_steps=30,
        learning_rate=10.0,
        validate_first=0,
        validate_every=1,
        patience=2,
    ).fit(X, y)
    assert worse[0].best_step_ == 0
    assert len(worse[0].history_) == 3


def _scripted_training(monkeypatch, losses, **settings):
    """Trains a reducer whose validation loss is ``losses``, in order.

    The model's pass is replaced: a training pass's loss is the weight's
    square, and the k-th validation pass's loss is ``losses[k]``.

    Returns:
        A tuple (history, kept step) of :func:`_adaptive.train`.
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
    _, history, step = encoders._adaptive.train(
        reducer,
        [weight],
        lambda drop, rows: weight * torch.ones(len(rows), 1),
        y,
        reducer.split(len(y), rng),
        None,
        lambda: None,
        rng,
        None,
        "nll",
        None,
        False,
    )
    return history, step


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
    # mapped by the reducer at step 0. The model's differentiable density is
    # the one compared: the fake TabICL's predict is another function.
    model = fakes.install(backend, monkeypatch)(
        n_estimators=2, device="cpu", progress=False, **DIFFERENTIABLE
    )
    X, y = _as_images(data[0]), data[1]
    reducer = {"n_steps": 0, "objective": objective, "random_state": 3}
    fitted = _pipeline(model, **reducer).fit(X, y)
    history = fitted[0].history_
    assert list(history.columns) == [
        f"train_{expected}",
        f"validation_{expected}",
    ]
    oracle = _validation_loss(
        model, fitted[0].transform(X), y, reducer, expected
    )
    np.testing.assert_allclose(history.iloc[0, 1], oracle, rtol=1e-10)


def _validation_loss(model, columns, y, reducer, objective):
    """The loss of the validation rows, the model fitted on the support.

    Args:
        model: The pipeline's model, unfitted: a backend or a LazyModel.
        columns: The features of every row, as the model reads them.
        y: The targets of the rows.
        reducer: The settings of the ``AdaptiveReducer``, which split the
            rows.
        objective: ``"crps"`` or ``"nll"``.

    Returns:
        The mean loss, of the model's differentiable density.
    """
    settings = encoders.AdaptiveReducer(**reducer)
    support, _, held = settings.split(
        len(y), np.random.default_rng(settings.random_state)
    )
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
    model, data, network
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
    if network == "mlp":
        # At step 0, the network is the principal components of the items.
        fixed = lazy.Tabularizer(
            {"curve": lazy.image.Pixels(size=1, n_channels=6)},
            n_columns=3,
            table="keep",
        ).fit_transform(X)
        np.testing.assert_allclose(out.iloc[:, :3], fixed.iloc[:, :3])


@pytest.mark.filterwarnings("ignore:the reducer's validation:lazy.LazyWarning")
@pytest.mark.parametrize("network", ["mlp", "module"])
def test_a_table_passed_within_the_total_trains_as_a_kept_table(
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
            **budget,
        )
        return lazy.make_pipeline(tab, sklearn_base.clone(model)).fit(X, y)

    # The table's 2 columns count against the total of 5.
    kept = fitted(n_columns=3, table="keep")
    within = fitted(n_columns={"table": None, "total": 5})
    pd.testing.assert_frame_equal(within[0].history_, kept[0].history_)
    pd.testing.assert_frame_equal(within[0].transform(X), kept[0].transform(X))
    if network == "module":
        # The module's 3 columns do not fit in what a total of 4 leaves.
        with pytest.raises(ValueError, match="the 2 that n_columns="):
            fitted(n_columns={"table": None, "total": 4})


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


def test_a_kept_table_of_an_adaptive_reducer_must_be_numeric(data):
    X = _as_images(data[0]).assign(kind=pd.Categorical(["a", "b"] * 60))
    tab = lazy.Tabularizer(
        {"curve": lazy.image.Pixels(size=1, n_channels=6)},
        table="keep",
        reducer="mlp",
    )
    with pytest.raises(ValueError, match=r"table='keep'.*these are not: \['k"):
        tab.fit(X)
    # A fixed reducer passes the category for the model to read.
    assert (
        tab.set_params(reducer="pca")
        .fit_transform(X)["remainder__kind"]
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
