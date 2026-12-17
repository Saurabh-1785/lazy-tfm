# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Differentiable classification pass: parity, grads and backend coverage."""

import math

import limix_skip
import numpy as np
import pandas as pd
import pytest
import standins
import tiny_classifiers

import lazy
from lazy import _calibration
from lazy import _inputs
from lazy import metrics
from lazy.models import _differentiable

torch = pytest.importorskip("torch")


def _class_data(n_rows=48, n_features=3, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, n_features))
    signal = X[:, 0] + 0.5 * X[:, 1]
    edges = np.quantile(signal, np.linspace(0, 1, n_classes + 1)[1:-1])
    labels = np.array([f"k{code:02d}" for code in np.digitize(signal, edges)])
    split = n_rows - 12
    return X[:split], labels[:split], X[split:], labels[split:]


# -- core TorchCategorical & input helpers -------------------------------------


def test_label_codes_maps_known_classes_and_refuses_unknown():
    classes = np.array(["a", "b", "c"])
    got = _inputs.label_codes(pd.Series(["c", "a", "b"]), classes, n_rows=3)
    np.testing.assert_array_equal(got, [2, 0, 1])

    cat = pd.Categorical(["b", "a"], categories=["c", "b", "a"], ordered=True)
    np.testing.assert_array_equal(_inputs.label_codes(cat, classes), [1, 0])

    with pytest.raises(ValueError, match="not among the classes"):
        _inputs.label_codes(["a", "missing"], classes)
    with pytest.raises(ValueError, match="rows"):
        _inputs.label_codes(["a"], classes, n_rows=2)


def test_torch_categorical_mixture_rps_and_reweighted():
    logits0 = torch.tensor(
        [[1.0, 2.0]], dtype=torch.float64, requires_grad=True
    )
    full0 = torch.full((1, 3), -math.inf, dtype=torch.float64)
    full0[:, [0, 2]] = logits0
    p0 = _differentiable.TorchCategorical(full0, ordered=True)

    logits1 = torch.tensor(
        [[0.4, -0.2, 1.1]], dtype=torch.float64, requires_grad=True
    )
    p1 = _differentiable.TorchCategorical(logits1, ordered=True)

    mix = _differentiable.TorchCategorical.mixture(
        [p0, p1], np.array([0.25, 0.75]), ordered=True
    )
    expected_probs = (
        0.25 * p0.probabilities().detach().numpy()
        + 0.75 * p1.probabilities().detach().numpy()
    )
    np.testing.assert_allclose(
        mix.probabilities().detach().numpy(), expected_probs, atol=1e-15
    )

    rps = mix.rps(np.array([2]))
    expected_rps = metrics.ranked_probability_score(
        np.array([2]), expected_probs
    )
    np.testing.assert_allclose(
        float(rps.detach().mean()), expected_rps, atol=1e-15
    )
    rps.sum().backward()
    assert torch.isfinite(logits0.grad).all() and logits0.grad.abs().sum() > 0
    assert torch.isfinite(logits1.grad).all() and logits1.grad.abs().sum() > 0

    nominal = _differentiable.TorchCategorical(logits1.detach(), ordered=False)
    with pytest.raises(TypeError, match="ordered"):
        nominal.rps(np.array([1]))


def test_torch_categorical_reweighted_matches_numpy_and_zero_fallback():
    logits = torch.tensor(
        [[1.0, 0.0, -math.inf], [-math.inf, -math.inf, 2.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    dist = _differentiable.TorchCategorical(logits)
    weights = np.array([2.0, 0.5, 0.0])
    reweighted = dist.reweighted(weights)
    probs = reweighted.probabilities().detach().numpy()
    expected = _calibration.reweight_prior(
        dist.probabilities().detach().numpy(), weights
    )
    np.testing.assert_allclose(probs, expected, atol=1e-14)
    reweighted.log_prob(np.array([0, 0])).sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0] != 0

    for bad, match in (
        ([1.0, 2.0], "shape"),
        ([-1.0, 1.0, 1.0], "non-negative"),
        ([0.0, 0.0, 0.0], "positive sum"),
    ):
        with pytest.raises(ValueError, match=match):
            dist.reweighted(bad)


def test_ensemble_differentiable_classification_guards(monkeypatch, tmp_path):
    pytest.importorskip("tabfm")
    tiny_classifiers.install_tabfm(monkeypatch, tmp_path)
    X, y, X_test, _ = _class_data(n_rows=48, n_classes=3)

    # Single class refuses.
    single = lazy.TabFMHistogram(
        n_estimators=1, transforms=("none",), outlier_threshold=None
    ).fit(X, ["only"] * len(X))
    with pytest.raises(ValueError, match="more than one class") as single_err:
        single._differentiable_density(
            torch.tensor(X_test), torch.tensor(X), ["only"] * len(X)
        )
    assert "transforms=" not in str(single_err.value)

    # Opt-in LAZY ECOC (when n_classes > max_classes) refuses citing #695.
    X_ecoc, y_ecoc, X_ecoc_test, _ = _class_data(n_rows=51, n_classes=17)
    ecoc_model = lazy.TabFMHistogram(
        n_estimators=1,
        transforms=("none",),
        outlier_threshold=None,
        class_extension="ecoc",
    ).fit(X_ecoc, y_ecoc)
    with pytest.raises(NotImplementedError, match="#695"):
        ecoc_model._differentiable_density(
            torch.tensor(X_ecoc_test), torch.tensor(X_ecoc), y_ecoc
        )

    # Backend without _forward_class_group refuses cleanly.
    plain_standin = standins.HistogramStandIn(n_estimators=2).fit(X, y)
    with pytest.raises(NotImplementedError, match="no differentiable"):
        plain_standin._differentiable_density(
            torch.tensor(X_test), torch.tensor(X), y
        )

    # Bad label shapes / unseen labels / infinities refuse cleanly.
    model = lazy.TabFMHistogram(
        n_estimators=2,
        transforms=("none",),
        outlier_threshold=None,
        kv_cache=False,
    ).fit(X, y)
    with pytest.raises(ValueError, match="not among the classes"):
        model._differentiable_density(
            torch.tensor(X_test),
            torch.tensor(X),
            np.array(["unknown"] + list(y[1:])),
        )
    with pytest.raises(ValueError, match="inf"):
        bad_q = X_test.copy()
        bad_q[0, 0] = np.inf
        model._differentiable_density(torch.tensor(bad_q), torch.tensor(X), y)


# -- Tiny-network parity & gradients across all 6 backends ---------------------


def _install_backend(name, monkeypatch, tmp_path):
    installers = {
        "tabfm": lambda: tiny_classifiers.install_tabfm(monkeypatch, tmp_path),
        "limix": lambda: tiny_classifiers.install_limix(monkeypatch, tmp_path),
        "tabpfn": lambda: tiny_classifiers.install_tabpfn(
            monkeypatch, tmp_path
        ),
        "tabicl": lambda: tiny_classifiers.install_tabicl(
            monkeypatch, tmp_path
        ),
        "kumo": lambda: tiny_classifiers.install_kumo(monkeypatch, tmp_path),
        "causilo-1.0": lambda: tiny_classifiers.install_causilo(
            monkeypatch, tmp_path, version="v1.0"
        ),
        "causilo-1.5": lambda: tiny_classifiers.install_causilo(
            monkeypatch, tmp_path, version="v1.5"
        ),
    }
    return installers[name]()


def _build_backend(name, **extra):
    mapping = {
        "tabfm": (lazy.TabFMHistogram, {}),
        "limix": (lazy.LimiXBarDistribution, {}),
        "tabpfn": (lazy.TabPFNBarDistribution, {"version": "v3.5"}),
        "tabicl": (lazy.TabICLQuantile, {"version": "v2"}),
        "kumo": (lazy.KumoQuantile, {"version": "v1-small"}),
        "causilo-1.0": (lazy.CausiloQuantile, {"version": "v1.0"}),
        "causilo-1.5": (lazy.CausiloQuantile, {"version": "v1.5"}),
    }
    cls, base_kw = mapping[name]
    params = {
        "n_estimators": 2,
        "device": "cpu",
        "progress": False,
        "random_state": 0,
        **base_kw,
        **extra,
    }
    return cls(**params)


def _skip_if_missing(backend_name):
    pkg = {
        "tabfm": "tabfm",
        "limix": None,
        "tabpfn": "tabpfn",
        "tabicl": "tabicl",
        "kumo": "sdm",
        "causilo-1.0": "causilo",
        "causilo-1.5": "causilo",
    }[backend_name]
    if pkg is not None:
        pytest.importorskip(pkg)
    elif not limix_skip.source_present():
        pytest.skip("needs LimiX's source")


BACKENDS = [
    "tabfm",
    "limix",
    "tabpfn",
    "tabicl",
    "kumo",
    "causilo-1.0",
    "causilo-1.5",
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kv_cache", [False, True], ids=["uncached", "cached"])
def test_backend_differentiable_class_parity_and_gradients(
    backend, kv_cache, monkeypatch, tmp_path
):
    _skip_if_missing(backend)
    _install_backend(backend, monkeypatch, tmp_path)
    X, y, X_test, y_test = _class_data()
    model = _build_backend(backend, kv_cache=kv_cache).fit(X, y)
    before = model.predict_proba(X_test)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    dist = model._differentiable_density(query, context, y)
    assert isinstance(dist, _differentiable.TorchCategorical)
    np.testing.assert_allclose(
        dist.probabilities().detach().numpy(), before, rtol=0, atol=1e-4
    )
    codes = np.searchsorted(model.classes_, y_test)
    log_p = dist.log_prob(codes)
    assert bool(log_p.isfinite().all())
    log_p.sum().backward()
    for label, grad in (("query", query.grad), ("context", context.grad)):
        assert grad is not None, f"{backend} missing {label} grad"
        assert bool(grad.isfinite().all()), f"{backend} non-finite {label} grad"
        assert float(grad.abs().sum()) > 0, f"{backend} zero {label} grad"
    np.testing.assert_array_equal(model.predict_proba(X_test), before)

    # constant_context() exercises cached path even when X has no grad.
    with _differentiable.constant_context():
        q_const = torch.tensor(X_test, requires_grad=True)
        d_const = model._differentiable_density(q_const, torch.tensor(X), y)
        np.testing.assert_allclose(
            d_const.probabilities().detach().numpy(), before, rtol=0, atol=1e-4
        )
        d_const.brier(codes).sum().backward()
        assert float(q_const.grad.abs().sum()) > 0


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_class_moves_members_and_prior(backend, monkeypatch, tmp_path):
    _skip_if_missing(backend)
    _install_backend(backend, monkeypatch, tmp_path)
    X, y, X_test, _ = _class_data()
    model = _build_backend(
        backend,
        kv_cache=False,
        class_shuffle=False,
        class_prior="uniform",
    ).fit(X, y)
    # 1. Context moves parity vs refitted estimator (including prior!).
    moved = np.column_stack(
        [np.exp(0.5 * X[:, 0]), X[:, 1] ** 3 + X[:, 0], 2.0 * X[:, 2]]
    )
    refitted = _build_backend(
        backend,
        kv_cache=False,
        class_shuffle=False,
        class_prior="uniform",
    ).fit(moved, y)
    dist_moved = model._differentiable_density(
        torch.tensor(X_test), torch.tensor(moved), y, context_moves=True
    )
    np.testing.assert_allclose(
        dist_moved.probabilities().detach().numpy(),
        refitted.predict_proba(X_test),
        rtol=0,
        atol=1e-4,
    )

    # 2. Member subsetting produces distinct single-member predictions.
    group = model.member_groups_[0]
    if group.n_members >= 2:
        p0 = (
            model._differentiable_density(
                torch.tensor(X_test), torch.tensor(X), y, members=[0]
            )
            .probabilities()
            .detach()
            .numpy()
        )
        p1 = (
            model._differentiable_density(
                torch.tensor(X_test), torch.tensor(X), y, members=[1]
            )
            .probabilities()
            .detach()
            .numpy()
        )
        assert not np.allclose(p0, p1, atol=1e-7)


def test_finite_difference_gradient_matches_autograd(monkeypatch, tmp_path):
    pytest.importorskip("tabicl")
    tiny_classifiers.install_tabicl(monkeypatch, tmp_path)
    X, y, X_test, y_test = _class_data(n_rows=36, seed=1)
    model = _build_backend(
        "tabicl", n_estimators=1, transforms=("none",), kv_cache=False
    ).fit(X, y)
    codes = np.searchsorted(model.classes_, y_test[:2])
    q_np = X_test[:2].copy()
    q_t = torch.tensor(q_np, requires_grad=True)
    ctx_t = torch.tensor(X)
    loss = -model._differentiable_density(q_t, ctx_t, y).log_prob(codes).sum()
    loss.backward()
    row_i, col_j = np.unravel_index(
        int(q_t.grad.abs().argmax().item()), q_t.grad.shape
    )
    analytical = q_t.grad[row_i, col_j].item()

    # TabICL's forward pass is float32 (u ~ 1.2e-7), so the central-difference
    # optimum ~u^(1/3) is ~5e-3; smaller steps amplify float32 cancellation.
    eps = 5e-3
    q_plus, q_minus = q_np.copy(), q_np.copy()
    q_plus[row_i, col_j] += eps
    q_minus[row_i, col_j] -= eps
    with torch.no_grad():
        f_plus = float(
            -model._differentiable_density(torch.tensor(q_plus), ctx_t, y)
            .log_prob(codes)
            .sum()
        )
        f_minus = float(
            -model._differentiable_density(torch.tensor(q_minus), ctx_t, y)
            .log_prob(codes)
            .sum()
        )
    numerical = (f_plus - f_minus) / (2 * eps)
    assert abs(analytical) > 1e-3
    np.testing.assert_allclose(analytical, numerical, rtol=2e-2, atol=1e-5)


def test_bagging_with_absent_class_keeps_finite_gradients(
    monkeypatch, tmp_path
):
    pytest.importorskip("tabicl")
    tiny_classifiers.install_tabicl(monkeypatch, tmp_path)
    X, y, X_test, y_test = _class_data(n_rows=48, seed=2)
    # 2 rows per bag forces omitted classes across bags (even missing from all).
    model = lazy.TabICLQuantile(
        n_estimators=2,
        bag_size=2,
        device="cpu",
        progress=False,
        kv_cache=False,
        random_state=0,
    ).fit(X, y)
    assert any(np.unique(y[g.rows]).size < 3 for g in model.member_groups_)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    dist = model._differentiable_density(query, context, y)
    np.testing.assert_allclose(
        dist.probabilities().detach().numpy(),
        model.predict_proba(X_test),
        rtol=0,
        atol=1e-4,
    )
    codes = np.searchsorted(model.classes_, y_test)
    dist.log_prob(codes).sum().backward()
    assert bool(query.grad.isfinite().all())
    assert bool(context.grad.isfinite().all())
    # Also test partial omission (some bags lack class 2, others keep it).
    model_partial = lazy.TabICLQuantile(
        n_estimators=4,
        bag_size=4,
        device="cpu",
        progress=False,
        kv_cache=False,
        random_state=1,
    ).fit(X, y)
    q_part = torch.tensor(X_test, requires_grad=True)
    c_part = torch.tensor(X, requires_grad=True)
    d_part = model_partial._differentiable_density(q_part, c_part, y)
    d_part.log_prob(codes).sum().backward()
    assert (
        bool(q_part.grad.isfinite().all())
        and float(q_part.grad.abs().sum()) > 0
    )
    assert (
        bool(c_part.grad.isfinite().all())
        and float(c_part.grad.abs().sum()) > 0
    )


def test_upstream_many_class_differentiable_contracts(monkeypatch, tmp_path):
    # TabICL hierarchical (>10 classes) refuses cleanly citing #695.
    pytest.importorskip("tabicl")
    (tmp_path / "tabicl").mkdir()
    tiny_classifiers.install_tabicl(monkeypatch, tmp_path / "tabicl")
    X, y, X_test, _ = _class_data(n_rows=72, n_classes=12, seed=3)
    m_tabicl = lazy.TabICLQuantile(
        n_estimators=2, device="cpu", progress=False
    ).fit(X, y)
    with pytest.raises(NotImplementedError, match="#695"):
        m_tabicl._differentiable_density(
            torch.tensor(X_test), torch.tensor(X), y
        )

    # Causilo upstream ECOC (>10 classes) refuses cleanly citing #695.
    pytest.importorskip("causilo")
    (tmp_path / "causilo").mkdir()
    tiny_classifiers.install_causilo(
        monkeypatch, tmp_path / "causilo", version="v1.0"
    )
    m_causilo = lazy.CausiloQuantile(
        version="v1.0", n_estimators=2, device="cpu", progress=False
    ).fit(X, y)
    with pytest.raises(NotImplementedError, match="#695"):
        m_causilo._differentiable_density(
            torch.tensor(X_test), torch.tensor(X), y
        )

    # Kumo upstream ECOC (>10 classes) IS differentiable with parity & grads,
    # including uncached/moving-context member subsets (members=[0], [1]).
    pytest.importorskip("sdm")
    (tmp_path / "kumo").mkdir()
    tiny_classifiers.install_kumo(monkeypatch, tmp_path / "kumo")
    cached_member_one = None
    for cache in (False, True):
        m_kumo = lazy.KumoQuantile(
            version="v1-small",
            n_estimators=2,
            kv_cache=cache,
            device="cpu",
            progress=False,
        ).fit(X, y)
        before = m_kumo.predict_proba(X_test)
        query = torch.tensor(X_test, requires_grad=True)
        dist = m_kumo._differentiable_density(query, torch.tensor(X), y)
        np.testing.assert_allclose(
            dist.probabilities().detach().numpy(), before, rtol=0, atol=1e-4
        )
        codes = np.searchsorted(m_kumo.classes_, y[: len(X_test)])
        dist.log_prob(codes).sum().backward()
        assert (
            bool(query.grad.isfinite().all())
            and float(query.grad.abs().sum()) > 0
        )
        member_logs = []
        for member in (0, 1):
            q_m = torch.tensor(X_test, requires_grad=True)
            c_m = torch.tensor(X, requires_grad=True)
            dist_m = m_kumo._differentiable_density(
                q_m,
                c_m,
                y,
                context_moves=not cache,
                members=[member],
            )
            dist_m.log_prob(codes).sum().backward()
            assert (
                bool(q_m.grad.isfinite().all())
                and float(q_m.grad.abs().sum()) > 0
            )
            assert (
                bool(c_m.grad.isfinite().all())
                and float(c_m.grad.abs().sum()) > 0
            )
            member_logs.append(dist_m.log_probabilities.detach())
        log_pooled = torch.softmax(0.5 * (member_logs[0] + member_logs[1]), -1)
        np.testing.assert_allclose(
            log_pooled.numpy(), before, rtol=0, atol=1e-4
        )
        p_member_one = torch.softmax(member_logs[1], -1).numpy()
        if cached_member_one is None:
            cached_member_one = p_member_one
        else:
            np.testing.assert_allclose(
                cached_member_one, p_member_one, rtol=0, atol=1e-4
            )


def test_tabicl_repr_cache_differentiable_parity(monkeypatch, tmp_path):
    pytest.importorskip("tabicl")
    tiny_classifiers.install_tabicl(monkeypatch, tmp_path)
    X, y, X_test, y_test = _class_data()
    model = lazy.TabICLQuantile(
        n_estimators=2, kv_cache="repr", device="cpu", progress=False
    ).fit(X, y)
    before = model.predict_proba(X_test)
    with _differentiable.constant_context():
        query = torch.tensor(X_test, requires_grad=True)
        dist = model._differentiable_density(query, torch.tensor(X), y)
        np.testing.assert_allclose(
            dist.probabilities().detach().numpy(), before, rtol=0, atol=1e-4
        )
        dist.log_prob(np.searchsorted(model.classes_, y_test)).sum().backward()
        assert (
            bool(query.grad.isfinite().all())
            and float(query.grad.abs().sum()) > 0
        )


# -- Real-weight CPU parity tests ---------------------------------------------


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    "backend",
    ["tabpfn", "tabicl", "tabfm", "causilo-1.5", "kumo", "limix"],
)
def test_checkpoint_differentiable_class_parity_and_gradients(backend):
    _skip_if_missing(backend)
    X, y, X_test, y_test = _class_data(n_rows=42, seed=4)
    for cache in (False, True):
        model = _build_backend(backend, kv_cache=cache).fit(X, y)
        before = model.predict_proba(X_test)
        query = torch.tensor(X_test, requires_grad=True)
        context = torch.tensor(X, requires_grad=True)
        dist = model._differentiable_density(query, context, y)
        np.testing.assert_allclose(
            dist.probabilities().detach().numpy(), before, rtol=0, atol=1e-4
        )
        dist.log_prob(np.searchsorted(model.classes_, y_test)).sum().backward()
        assert (
            bool(query.grad.isfinite().all())
            and float(query.grad.abs().sum()) > 0
        )
        assert (
            bool(context.grad.isfinite().all())
            and float(context.grad.abs().sum()) > 0
        )


@pytest.mark.checkpoint
@pytest.mark.parametrize("version", ["v2", "v2.5", "v2.6", "v3"])
def test_tabpfn_pre_v35_checkpoint_differentiable_class_parity(version):
    pytest.importorskip("tabpfn")
    X, y, X_test, y_test = _class_data(n_rows=42, seed=4)
    for cache in (False, True):
        model = lazy.TabPFNBarDistribution(
            version=version,
            n_estimators=2,
            transforms=("none",),
            kv_cache=cache,
            device="cpu",
            progress=False,
            random_state=0,
        ).fit(X, y)
        before = model.predict_proba(X_test)
        query = torch.tensor(X_test, requires_grad=True)
        context = torch.tensor(X, requires_grad=True)
        dist = model._differentiable_density(query, context, y)
        np.testing.assert_allclose(
            dist.probabilities().detach().numpy(), before, rtol=0, atol=1e-4
        )
        dist.log_prob(np.searchsorted(model.classes_, y_test)).sum().backward()
        assert (
            bool(query.grad.isfinite().all())
            and float(query.grad.abs().sum()) > 0
        )
        assert (
            bool(context.grad.isfinite().all())
            and float(context.grad.abs().sum()) > 0
        )
