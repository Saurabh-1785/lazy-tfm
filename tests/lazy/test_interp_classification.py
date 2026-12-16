# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Classification support in lazy.interp and attribution plots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn import preprocessing
import standins
import tiny_classifiers

import lazy
from lazy import interp
from lazy import metrics
from lazy import plotting
from lazy.models import registry


@pytest.fixture(name="class_data")
def _class_data():
    """Three classes driven by ``signal``, plus uninformative columns."""
    rng = np.random.default_rng(12)
    X = pd.DataFrame(
        {
            "signal": rng.normal(size=180),
            "noise": rng.normal(size=180),
            "zero": np.zeros(180),
        }
    )
    y = np.where(
        X["signal"] > 0.45,
        "hi",
        np.where(X["signal"] < -0.45, "lo", "mid"),
    )
    return X[:150], y[:150], X[150:], y[150:]


@pytest.fixture(name="model")
def _model():
    return standins.HistogramStandIn(n_estimators=2, progress=False)


def test_explain_shapley_and_loco_attribute_class_scores_and_probs(
    class_data, model
):
    X_context, y_context, X, y = class_data
    selected = ("cde_loss", "brier", "log_loss", "p_true", "p:hi")
    shap = interp.explain(
        model, X, y, X_context, y_context, metric=selected, method="shapley"
    )
    np.testing.assert_allclose(
        shap.values.sum(axis=-1),
        shap.full_values - shap.base_values,
        atol=1e-12,
    )
    imp = shap.importance()
    assert list(imp.columns) == list(selected)
    for score in ("cde_loss", "brier", "log_loss"):
        assert imp.loc["signal", score] > 0.05
        assert imp.loc["signal", score] == imp[score].max()
    assert imp.loc["signal", "p_true"] > 0.02
    assert shap.table("p:hi").shape == (len(X), 3)

    loco = interp.explain(
        model, X, y, X_context, y_context, metric=selected, method="loco"
    )
    kept = ["noise", "zero"]
    probs = model.fit(X_context[kept], y_context).predict_proba(X[kept])
    without = metrics.per_object_class_scores(
        y, probs, model.classes_, ordered=False
    )
    np.testing.assert_allclose(
        loco.table("brier")["signal"],
        loco.full_values[1] - (-without["brier"]),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        loco.table("p:hi")["signal"],
        loco.full_values[4] - probs[:, list(model.classes_).index("hi")],
        atol=1e-12,
    )


def test_explain_permutation_and_ordinal_rps(class_data, model):
    X_context, y_context, X, y = class_data
    cats = ["lo", "mid", "hi"]
    y_ctx_ord = pd.Categorical(y_context, categories=cats, ordered=True)
    y_ord = pd.Categorical(y, categories=cats, ordered=True)
    fitted = model.fit(X_context, y_ctx_ord)

    perm = interp.explain(
        fitted,
        X,
        y_ord,
        metric=(*interp.CLASS_METRICS, "p:mid"),
        method="permutation",
        random_state=4,
    )
    imp = perm.importance()
    scored_cols = ["cde_loss", "brier", "log_loss", "rps"]
    assert (imp[scored_cols].idxmax() == "signal").all()
    np.testing.assert_array_equal(perm.values[..., 2], 0.0)

    loco_ord = interp.explain(
        model, X, y_ord, X_context, y_ctx_ord, metric="rps", method="loco"
    )
    assert loco_ord.importance().loc["signal", "rps"] > 0.01


def test_explain_and_context_refuse_invalid_class_metrics(class_data, model):
    X_context, y_context, X, y = class_data
    fitted = model.fit(X_context, y_context)

    for bad_metric, match in (
        ("rps", "ordered classes"),
        ("crps", "rps"),
        ("nll", "log_loss"),
        ("mean", "p_true"),
        ("p:", "needs a label"),
        ("p:missing", "names no class"),
    ):
        with pytest.raises(ValueError, match=match):
            interp.explain(fitted, X, y, metric=bad_metric)

    with pytest.raises(ValueError, match="not on a grid"):
        interp.explain(
            fitted,
            X,
            y,
            metric="log_loss",
            y_grid=np.linspace(0, 1, 10),
        )

    reg_y = X_context["signal"].to_numpy()
    reg_test = X["signal"].to_numpy()
    for cls_metric in ("brier", "log_loss", "p_true", "p:hi"):
        with pytest.raises(ValueError, match="metric must be one of"):
            interp.explain(
                model,
                X,
                reg_test,
                X_context,
                reg_y,
                metric=cls_metric,
                method="loco",
            )


def test_explain_and_context_refuse_gradients_without_class_pass(
    class_data, model
):
    pytest.importorskip("torch")
    X_context, y_context, X, y = class_data
    fitted = model.fit(X_context, y_context)

    for method in ("gradient", "integrated_gradients"):
        with pytest.raises(
            ValueError, match="no differentiable classification pass"
        ):
            interp.explain(
                fitted,
                X,
                y,
                X_context,
                y_context,
                method=method,
                metric="log_loss",
            )

    with pytest.raises(
        ValueError, match="no differentiable classification pass"
    ):
        interp.explain_context(
            fitted, X, y, X_context, y_context, method="gradient"
        )


def test_explain_handles_integer_lazy_classifier_ensemble_and_pipeline(
    class_data, standin_backends, monkeypatch
):
    monkeypatch.setitem(
        registry.ESTIMATORS, "standin", standins.HistogramStandIn
    )
    X_context, y_context, X, y = class_data
    y_ctx_int = np.searchsorted(["hi", "lo", "mid"], y_context)
    y_int = np.searchsorted(["hi", "lo", "mid"], y)

    clf = lazy.LazyClassifier("standin", n_estimators=2, progress=False).fit(
        X_context, y_ctx_int
    )
    exp = interp.explain(
        clf,
        X,
        y_int,
        X_context,
        y_ctx_int,
        metric=("log_loss", "p:0"),
        method="loco",
    )
    assert exp.importance().loc["signal", "log_loss"] > 0.05

    pool = lazy.LazyEnsembleModel(["tabpfn", "tabicl"], pooling="linear").fit(
        X_context, y_context
    )
    pool_exp = interp.explain(
        pool, X, y, X_context, y_context, metric="brier", method="loco"
    )
    assert pool_exp.n_members == 2
    assert pool_exp.importance().loc["signal", "brier"] > 0.05

    piped = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X_context, y_context)
    frozen = interp.explain(
        piped, X, y, X_context, y_context, metric="log_loss", method="loco"
    )
    exact = interp.explain(
        piped,
        X,
        y,
        X_context,
        y_context,
        metric="log_loss",
        method="loco",
        exact=True,
    )
    assert frozen.exact is False and exact.exact is True
    assert frozen.importance().loc["signal", "log_loss"] > 0.05


def test_explain_context_loo_and_singleton_class_alignment(class_data, model):
    X_context, y_context, X, y = class_data
    # Force one singleton class so dropping that context row removes a class.
    y_singleton = y_context.copy()
    rare_mask = y_singleton == "lo"
    keep_rare = int(np.flatnonzero(rare_mask)[0])
    y_singleton[rare_mask] = "mid"
    y_singleton[keep_rare] = "lo"

    ctx_exp = interp.explain_context(
        model,
        X.iloc[:4],
        y[:4],
        X_context.iloc[:20],
        y_singleton[:20],
        metric=("log_loss", "brier", "p_true", "p:lo"),
        method="loo",
        rows=[int(np.flatnonzero(y_singleton[:20] == "lo")[0]), 0, 1],
    )
    assert ctx_exp.grid is None
    assert ctx_exp.values.shape == (4, 4, 3)
    assert np.isfinite(ctx_exp.values).all()
    as_exp = ctx_exp.as_explanation()
    first = as_exp.feature_names[0]
    assert "(y='lo')" in first or "(y=lo)" in first

    piped = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X_context.iloc[:20], y_context[:20])
    frozen = interp.explain_context(
        piped,
        X.iloc[:4],
        y[:4],
        X_context.iloc[:20],
        y_context[:20],
        metric="log_loss",
        method="loo",
        rows=[0, 1],
    )
    assert frozen.exact is False
    assert frozen.values.shape == (1, 4, 2)


def test_buildup_and_plotting_on_classifiers(class_data, model):
    X_context, y_context, X, y = class_data
    selected = ("cde_loss", "brier", "log_loss", "p_true", "p:hi")
    built = interp.buildup(
        model,
        X.iloc[:6],
        y[:6],
        X_context,
        y_context,
        row=2,
        order="row",
        metric=selected,
    )
    assert built.grid is None
    assert list(built.classes) == ["hi", "lo", "mid"]
    assert built.y == y[2]
    assert built.densities.shape == (len(built.steps), 3)
    np.testing.assert_allclose(built.densities.sum(axis=1), 1.0, atol=1e-12)

    shap = interp.explain(
        model,
        X.iloc[:6],
        y[:6],
        X_context,
        y_context,
        metric=selected,
        method="shapley",
    )
    np.testing.assert_allclose(
        built.scores[:, -1], shap.full_values[:, 2], atol=1e-12
    )
    np.testing.assert_allclose(
        built.scores[:, 0], shap.base_values[:, 2], atol=1e-12
    )

    drawn = shap.plot()
    plt.close(drawn.figure)
    assert len(drawn.axes) == len(selected)

    with pytest.raises(TypeError, match="continuous densities"):
        built.plot()

    ctx_exp = interp.explain_context(
        model.fit(X_context.iloc[:20], y_context[:20]),
        X.iloc[:4],
        y[:4],
        X_context.iloc[:20],
        y_context[:20],
        metric="log_loss",
        method="loo",
        rows=[0, 1],
    )
    drawn_ctx = ctx_exp.plot()
    plt.close(drawn_ctx.figure)
    with pytest.raises(TypeError, match="continuous densities"):
        plotting.plot_context_density(ctx_exp, 0, model=model, X=X.iloc[:4])

    # Classifier row cards and neighbor strips handle string labels.
    row_fig = plotting.plot_row(shap, 0, model=model, X=X.iloc[:6])
    assert "(true value" in row_fig.figure.get_suptitle()
    plt.close(row_fig.figure)

    nbr_fig = plotting.plot_neighbors(
        ctx_exp, 0, X=X.iloc[:4], X_context=X_context.iloc[:20]
    )
    plt.close(nbr_fig.figure)


def test_explain_method_auto_and_context_density_integer_targets(class_data):
    X_context, y_context, X, y = class_data
    y_ctx_int = np.searchsorted(["hi", "lo", "mid"], y_context)
    y_int = np.searchsorted(["hi", "lo", "mid"], y)
    fitted = standins.HistogramStandIn(n_estimators=2, progress=False).fit(
        X_context, pd.Categorical(y_ctx_int)
    )
    auto_exp = interp.explain(fitted, X.iloc[:6], y_int[:6])
    assert auto_exp.method == "permutation"
    assert [m.name for m in auto_exp.metrics] == ["cde_loss"]

    ctx_int = interp.explain_context(
        standins.HistogramStandIn(
            n_estimators=2, progress=False, task="classification"
        ),
        X.iloc[:4],
        y_int[:4],
        X_context.iloc[:20],
        y_ctx_int[:20],
        metric="log_loss",
        method="loo",
        rows=[0, 1],
    )
    with pytest.raises(TypeError, match="continuous densities"):
        plotting.plot_context_density(
            ctx_int,
            0,
            model=standins.HistogramStandIn(n_estimators=2, progress=False),
            X=X.iloc[:4],
        )


def test_explain_gradient_and_ig_on_classifier_metrics(class_data):
    pytest.importorskip("torch")
    X_context, y_context, X, y = class_data
    model = standins.SoftKNNStandIn(n_estimators=2, progress=False).fit(
        X_context, y_context
    )
    selected = ("cde_loss", "brier", "log_loss", "p_true", "p:hi")
    baseline = X_context.mean().to_numpy()
    grad_exp = interp.explain(
        model,
        X.iloc[:6],
        y[:6],
        X_context,
        y_context,
        metric=selected,
        method="gradient",
        baseline=baseline,
    )
    ig_exp = interp.explain(
        model,
        X.iloc[:6],
        y[:6],
        X_context,
        y_context,
        metric=selected,
        method="integrated_gradients",
        baseline=baseline,
        n_steps=200,
    )
    np.testing.assert_allclose(
        grad_exp.full_values, ig_exp.full_values, atol=1e-12
    )
    gain = ig_exp.full_values - ig_exp.base_values
    np.testing.assert_allclose(
        ig_exp.values.sum(axis=-1), gain, atol=0.02 * np.abs(gain).max()
    )
    np.testing.assert_array_equal(grad_exp.values[..., 2], 0.0)
    imp = ig_exp.importance()
    assert (imp[["cde_loss", "brier", "log_loss"]].idxmax() == "signal").all()

    # Finite-difference check on log_loss for row 0 along signal.
    eps = 1e-6
    x_plus = X.iloc[:1].copy()
    x_minus = X.iloc[:1].copy()
    x_plus.loc[x_plus.index[0], "signal"] += eps
    x_minus.loc[x_minus.index[0], "signal"] -= eps
    p_plus = model.predict_proba(x_plus)
    p_minus = model.predict_proba(x_minus)
    l_plus = -metrics.per_object_class_scores(
        y[:1], p_plus, model.classes_, ordered=False
    )["log_loss"][0]
    l_minus = -metrics.per_object_class_scores(
        y[:1], p_minus, model.classes_, ordered=False
    )["log_loss"][0]
    expected_signal = (
        (X.iloc[0]["signal"] - baseline[0]) * (l_plus - l_minus) / (2.0 * eps)
    )
    np.testing.assert_allclose(
        grad_exp.values[2, 0, 0], expected_signal, rtol=1e-5, atol=1e-7
    )

    # Ordinal RPS through integrated_gradients.
    cats = ["lo", "mid", "hi"]
    y_ctx_ord = pd.Categorical(y_context, categories=cats, ordered=True)
    y_ord = pd.Categorical(y, categories=cats, ordered=True)
    ord_exp = interp.explain(
        standins.SoftKNNStandIn(n_estimators=2, progress=False).fit(
            X_context, y_ctx_ord
        ),
        X.iloc[:6],
        y_ord[:6],
        X_context,
        y_ctx_ord,
        metric="rps",
        method="integrated_gradients",
        baseline=baseline,
        n_steps=200,
    )
    ord_gain = ord_exp.full_values - ord_exp.base_values
    np.testing.assert_allclose(
        ord_exp.values.sum(axis=-1),
        ord_gain,
        atol=0.02 * np.abs(ord_gain).max(),
    )

    # Wrong context labels trigger _check_class_context refusal.
    with pytest.raises(ValueError, match="context the model was fitted on"):
        interp.explain(
            model,
            X.iloc[:4],
            y[:4],
            X_context,
            y_context[::-1],
            metric="log_loss",
            method="gradient",
        )


def test_explain_gradient_integer_lazy_classifier_and_prior(
    class_data, monkeypatch
):
    pytest.importorskip("torch")
    X_context, y_context, X, y = class_data
    y_ctx_int = np.searchsorted(["hi", "lo", "mid"], y_context)
    y_int = np.searchsorted(["hi", "lo", "mid"], y)
    monkeypatch.setitem(registry.ESTIMATORS, "tabpfn", standins.SoftKNNStandIn)
    clf = lazy.LazyClassifier(
        "tabpfn",
        n_estimators=2,
        class_prior=[0.6, 0.25, 0.15],
        progress=False,
    ).fit(X_context, y_ctx_int)
    ig = interp.explain(
        clf,
        X.iloc[:6],
        y_int[:6],
        X_context,
        y_ctx_int,
        metric=("log_loss", "p:0", "p_true"),
        method="integrated_gradients",
        n_steps=200,
    )
    expected_full = -metrics.per_object_class_scores(
        y_int[:6], clf.predict_proba(X.iloc[:6]), clf.classes_, ordered=False
    )["log_loss"]
    np.testing.assert_allclose(ig.full_values[0], expected_full, atol=1e-12)
    gain = ig.full_values - ig.base_values
    np.testing.assert_allclose(
        ig.values.sum(axis=-1), gain, atol=0.02 * np.abs(gain).max()
    )


@pytest.mark.parametrize("pooling", ["linear", "geometric"])
def test_explain_gradient_ensemble_and_pipeline(class_data, pooling):
    pytest.importorskip("torch")
    X_context, y_context, X, y = class_data
    pool = lazy.LazyEnsembleModel(
        [
            standins.SoftKNNStandIn(
                n_estimators=2, random_state=0, progress=False
            ),
            standins.SoftKNNStandIn(
                n_estimators=2, random_state=1, progress=False
            ),
        ],
        pooling=pooling,
        weights=[0.7, 0.3],
        class_prior={"hi": 0.5, "lo": 0.25, "mid": 0.25},
    ).fit(X_context, y_context)
    ig = interp.explain(
        pool,
        X.iloc[:6],
        y[:6],
        X_context,
        y_context,
        metric=("brier", "log_loss", "p:hi"),
        method="integrated_gradients",
        n_steps=200,
    )
    assert ig.n_members == 2
    expected_brier = -metrics.per_object_class_scores(
        y[:6], pool.predict_proba(X.iloc[:6]), pool.classes_, ordered=False
    )["brier"]
    np.testing.assert_allclose(ig.full_values[0], expected_brier, atol=1e-12)
    gain = ig.full_values - ig.base_values
    np.testing.assert_allclose(
        ig.values.sum(axis=-1), gain, atol=0.02 * np.abs(gain).max()
    )

    piped = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.SoftKNNStandIn(n_estimators=2, progress=False),
    ).fit(X_context, y_context)
    pipe_ig = interp.explain(
        piped,
        X.iloc[:6],
        y[:6],
        X_context,
        y_context,
        metric="log_loss",
        method="integrated_gradients",
        n_steps=200,
    )
    pipe_gain = pipe_ig.full_values - pipe_ig.base_values
    np.testing.assert_allclose(
        pipe_ig.values.sum(axis=-1),
        pipe_gain,
        atol=0.02 * np.abs(pipe_gain).max(),
    )


def test_explain_context_gradient_on_classifiers(class_data):
    pytest.importorskip("torch")
    X_context, y_context, X, y = class_data
    X_ctx = X_context.iloc[:20].copy()
    y_ctx = y_context[:20].copy()
    X_q = X.iloc[:4].copy()
    y_q = y[:4].copy()
    model = standins.SoftKNNStandIn(n_estimators=2, progress=False).fit(
        X_ctx, y_ctx
    )
    baseline = X_ctx.mean().to_numpy()
    ctx_exp = interp.explain_context(
        model,
        X_q,
        y_q,
        X_ctx,
        y_ctx,
        metric=("log_loss", "brier", "p_true", "p:hi"),
        method="gradient",
        baseline=baseline,
    )
    assert ctx_exp.grid is None
    assert ctx_exp.values.shape == (4, 4, 20)
    assert np.isfinite(ctx_exp.values).all()

    # Finite-difference check for context row 0 along (x_0 - b).
    eps = 1e-6
    delta = X_ctx.iloc[0].to_numpy() - baseline
    X_plus = X_ctx.copy()
    X_minus = X_ctx.copy()
    X_plus.iloc[0] = X_ctx.iloc[0] + eps * delta
    X_minus.iloc[0] = X_ctx.iloc[0] - eps * delta
    p_plus = (
        standins.SoftKNNStandIn(n_estimators=2, progress=False)
        .fit(X_plus, y_ctx)
        .predict_proba(X_q[:1])
    )
    p_minus = (
        standins.SoftKNNStandIn(n_estimators=2, progress=False)
        .fit(X_minus, y_ctx)
        .predict_proba(X_q[:1])
    )
    l_plus = -metrics.per_object_class_scores(
        y_q[:1], p_plus, model.classes_, ordered=False
    )["log_loss"][0]
    l_minus = -metrics.per_object_class_scores(
        y_q[:1], p_minus, model.classes_, ordered=False
    )["log_loss"][0]
    np.testing.assert_allclose(
        ctx_exp.values[0, 0, 0],
        (l_plus - l_minus) / (2.0 * eps),
        rtol=1e-4,
        atol=1e-7,
    )

    piped = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.SoftKNNStandIn(n_estimators=2, progress=False),
    ).fit(X_ctx, y_ctx)
    pipe_ctx = interp.explain_context(
        piped,
        X_q,
        y_q,
        X_ctx,
        y_ctx,
        metric="log_loss",
        method="gradient",
    )
    assert pipe_ctx.values.shape == (1, 4, 20)
    assert np.isfinite(pipe_ctx.values).all()


def test_explain_gradient_on_tiny_tabicl_classifier(
    class_data, monkeypatch, tmp_path
):
    pytest.importorskip("torch")
    tiny_classifiers.install_tabicl(monkeypatch, tmp_path)
    X_context, y_context, X, y = class_data
    y_ctx_int = np.searchsorted(["hi", "lo", "mid"], y_context[:30])
    y_int = np.searchsorted(["hi", "lo", "mid"], y[:4])
    piped = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        lazy.LazyClassifier(
            "tabicl", n_estimators=2, device="cpu", progress=False
        ),
    ).fit(X_context.iloc[:30], y_ctx_int)
    ig = interp.explain(
        piped,
        X.iloc[:4],
        y_int,
        X_context.iloc[:30],
        y_ctx_int,
        metric="log_loss",
        method="integrated_gradients",
        n_steps=4,
    )
    assert np.isfinite(ig.values).all()
    ctx = interp.explain_context(
        piped,
        X.iloc[:3],
        y_int[:3],
        X_context.iloc[:30],
        y_ctx_int,
        metric="log_loss",
        method="gradient",
    )
    assert np.isfinite(ctx.values).all()
