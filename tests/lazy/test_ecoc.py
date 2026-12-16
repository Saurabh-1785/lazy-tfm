# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for shared opt-in ECOC (``class_extension='ecoc'``)."""

import copy
import math
import pickle
import warnings

import numpy as np
import pytest
from sklearn import exceptions as sklearn_exceptions
from sklearn.utils import validation as sklearn_validation
import standins
import tiny_classifiers

import lazy
from lazy import testing
from lazy.models import _ecoc
from lazy.models import causilo
from lazy.models import kumo
from lazy.models import limix
from lazy.models import tabfm
from lazy.models import tabicl
from lazy.models import tabpfn


def _many_class_data(n_classes, n_rows=180, seed=0):
    """Separable synthetic tabular data with ``n_classes`` string classes."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, 4))
    score = X[:, 0] + 0.5 * X[:, 1]
    edges = np.quantile(score, np.linspace(0.0, 1.0, n_classes + 1)[1:-1])
    y = np.array([f"c{code:02d}" for code in np.digitize(score, edges)])
    return X[:-30], y[:-30], X[-30:], y[-30:]


def test_ecoc_codebook_geometry_and_exact_log_decoding():
    with pytest.raises(ValueError, match="max_classes >= 2"):
        _ecoc.n_tasks(5, 1)
    with pytest.raises(ValueError, match="max_classes=10"):
        _ecoc.draw_codebook(10, 10, seed=0)

    n_classes, max_classes = 15, 6
    codebook = _ecoc.draw_codebook(n_classes, max_classes, seed=7)
    expected_tasks = max(
        math.ceil(n_classes / (max_classes - 1)),
        4 * math.ceil(math.log(n_classes, max_classes)),
    )
    assert codebook.shape == (expected_tasks, n_classes)
    assert np.array_equal(
        codebook, _ecoc.draw_codebook(n_classes, max_classes, seed=7)
    )
    assert ((codebook >= 0) & (codebook < max_classes)).all()
    rest_idx = max_classes - 1
    assert (codebook != rest_idx).sum(axis=0).min() >= 1
    assert (codebook != rest_idx).sum(axis=1).tolist() == [
        rest_idx
    ] * expected_tasks

    # Every pair of classes must differ on at least one row.
    for left in range(n_classes):
        for right in range(left + 1, n_classes):
            assert not np.array_equal(codebook[:, left], codebook[:, right])

    # Decoding from exact oracle marginal task log-probabilities recovers
    # relative log-odds up to a uniform shift, ignoring absent-class -inf cols.
    rng = np.random.default_rng(1)
    true_probs = rng.dirichlet(np.ones(n_classes), size=4)
    task_log_probs = []
    for t in range(expected_tasks):
        pooled = np.zeros((4, max_classes), dtype=np.float64)
        for cls_idx in range(n_classes):
            pooled[:, codebook[t, cls_idx]] += true_probs[:, cls_idx]
        with np.errstate(divide="ignore"):
            task_log_probs.append(np.log(pooled))
    decoded = _ecoc.decode(codebook, max_classes, task_log_probs)
    assert decoded.shape == (4, n_classes)
    assert np.isfinite(decoded).all()
    with np.errstate(divide="ignore"):
        task_log_probs[0][:, 0] = -np.inf
    decoded_missing = _ecoc.decode(codebook, max_classes, task_log_probs)
    absent = codebook[0] == 0
    assert (decoded_missing[:, absent] == -np.inf).all()
    assert np.isfinite(decoded_missing[:, ~absent]).all()


def test_class_extension_ecoc_within_max_classes_matches_auto(
    standin_backends,
):
    X_train, y_train, X_test, _ = _many_class_data(6, n_rows=90, seed=2)
    auto_model = standins.HistogramStandIn(n_estimators=4, random_state=3).fit(
        X_train, y_train
    )
    ecoc_model = standins.HistogramStandIn(
        n_estimators=4, random_state=3, class_extension="ecoc"
    ).fit(X_train, y_train)
    assert getattr(ecoc_model, "_ecoc_codebook_", None) is None
    np.testing.assert_array_equal(
        ecoc_model.predict_proba(X_test), auto_model.predict_proba(X_test)
    )


def test_class_extension_validation_and_limit_hint(standin_backends):
    X_train, y_train, _, _ = _many_class_data(15, n_rows=180, seed=4)
    with pytest.raises(ValueError, match="class_extension must be one of"):
        standins.HistogramStandIn(class_extension="other").fit(X_train, y_train)
    with pytest.raises(ValueError, match="class_extension='ecoc'"):
        standins.HistogramStandIn().fit(X_train, y_train)


def test_standin_ecoc_extends_past_max_classes_with_bags_prior_and_pickle(
    standin_backends,
):
    X_train, y_train, X_test, y_test = _many_class_data(15, n_rows=180, seed=5)
    model = standins.HistogramStandIn(
        n_estimators=4, random_state=0, class_extension="ecoc"
    ).fit(X_train, y_train)
    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 15)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert np.isfinite(model.score(X_test, y_test))
    assert len(model.evaluate(X_test, y_test)) == 1
    assert model.provenance_["class_extension"] == "ecoc"
    assert model.provenance_["lazy_ecoc"] == {
        "max_classes": 12,
        "n_tasks": _ecoc.n_tasks(15, 12),
    }

    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(restored.predict_proba(X_test), probs)

    # Small bags exercise singleton-task slots ("constant") and class_prior.
    bagged = standins.HistogramStandIn(
        n_estimators=4,
        bag_size=3,
        random_state=1,
        class_extension="ecoc",
        class_prior="uniform",
    ).fit(X_train, y_train)
    bagged_probs = bagged.predict_proba(X_test)
    np.testing.assert_allclose(bagged_probs.sum(axis=1), 1.0, atol=1e-12)
    restored_bagged = pickle.loads(pickle.dumps(bagged))
    np.testing.assert_array_equal(
        restored_bagged.predict_proba(X_test), bagged_probs
    )

    via_wrapper = lazy.LazyClassifier(
        "tabpfn", n_estimators=4, random_state=0, class_extension="ecoc"
    ).fit(X_train, y_train)
    assert via_wrapper.provenance_["class_extension"] == "ecoc"
    assert via_wrapper.predict_proba(X_test).shape == (len(X_test), 15)


def test_ecoc_self_consistency_recovers_separable_classes(
    standin_backends, monkeypatch
):
    rng = np.random.default_rng(6)
    X = rng.normal(size=(240, 2))
    score = X[:, 0] + 0.5 * X[:, 1]
    edges = np.quantile(score, np.linspace(0.0, 1.0, 9)[1:-1])
    y = np.array([f"c{code:02d}" for code in np.digitize(score, edges)])
    X_train, y_train, X_test, y_test = X[:200], y[:200], X[200:], y[200:]
    native = standins.HistogramStandIn(
        n_estimators=4, random_state=0, n_neighbors=5
    ).fit(X_train, y_train)
    monkeypatch.setitem(standins.HistogramStandIn.max_classes, "v0", 4)
    ecoc = standins.HistogramStandIn(
        n_estimators=4, random_state=0, n_neighbors=5, class_extension="ecoc"
    ).fit(X_train, y_train)
    assert native.evaluate(X_test, y_test)["accuracy"].iloc[0] >= 0.75
    assert ecoc.evaluate(X_test, y_test)["accuracy"].iloc[0] >= 0.7
    assert ecoc.evaluate(X_test, y_test)["log_loss"].iloc[0] < math.log(8) * 0.7


def test_tabfm_ecoc_past_limit_on_tiny_network(monkeypatch, tmp_path):
    tiny_classifiers.install_tabfm(monkeypatch, tmp_path)
    X_train, y_train, X_test, _ = _many_class_data(11, n_rows=80, seed=8)
    with pytest.raises(ValueError, match="class_extension='ecoc'"):
        tabfm.TabFMHistogram(n_estimators=2, device="cpu", progress=False).fit(
            X_train, y_train
        )
    model = tabfm.TabFMHistogram(
        n_estimators=2,
        device="cpu",
        progress=False,
        class_extension="ecoc",
    ).fit(X_train, y_train)
    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 11)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert model.provenance_["lazy_ecoc"]["max_classes"] == 10


def test_limix_ecoc_past_limit_on_tiny_network(monkeypatch, tmp_path):
    tiny_classifiers.install_limix(monkeypatch, tmp_path)
    X_train, y_train, X_test, _ = _many_class_data(11, n_rows=80, seed=9)
    # Match tiny network's 2-feature config.
    X_train_2 = X_train[:, :2]
    X_test_2 = X_test[:, :2]
    with pytest.raises(ValueError, match="class_extension='ecoc'"):
        limix.LimiXBarDistribution(
            n_estimators=2, device="cpu", progress=False
        ).fit(X_train_2, y_train)
    model = limix.LimiXBarDistribution(
        n_estimators=2,
        device="cpu",
        progress=False,
        class_extension="ecoc",
    ).fit(X_train_2, y_train)
    probs = model.predict_proba(X_test_2)
    assert probs.shape == (len(X_test_2), 11)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert len(model.provenance_["limix_pipelines"]) == 2
    assert model.provenance_["lazy_ecoc"]["max_classes"] == 10


def test_tabicl_ecoc_overrides_upstream_hierarchy(monkeypatch, tmp_path):
    tiny_classifiers.install_tabicl(monkeypatch, tmp_path)
    X_train, y_train, X_test, _ = _many_class_data(12, n_rows=80, seed=10)
    model = tabicl.TabICLQuantile(
        n_estimators=2,
        device="cpu",
        progress=False,
        class_extension="ecoc",
    ).fit(X_train, y_train)
    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 12)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert model.provenance_["tabicl"]["hierarchical"] is False
    assert model.provenance_["lazy_ecoc"]["max_classes"] == 10


def test_tabpfn_ecoc_with_reduced_limit_on_tiny_network(monkeypatch, tmp_path):
    tiny_classifiers.install_tabpfn(monkeypatch, tmp_path)
    monkeypatch.setitem(tabpfn.TabPFNBarDistribution.max_classes, "v3.5", 10)
    X_train, y_train, X_test, _ = _many_class_data(11, n_rows=80, seed=11)
    model = tabpfn.TabPFNBarDistribution(
        n_estimators=2,
        device="cpu",
        progress=False,
        class_extension="ecoc",
    ).fit(X_train, y_train)
    probs = model.predict_proba(X_test)
    assert probs.shape == (len(X_test), 11)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    assert model.provenance_["lazy_ecoc"]["max_classes"] == 10


def test_kumo_and_causilo_ecoc_override_upstream_ecoc(monkeypatch, tmp_path):
    tiny_classifiers.install_kumo(monkeypatch, tmp_path / "kumo")
    tiny_classifiers.install_causilo(
        monkeypatch, tmp_path / "causilo", version="v1.5"
    )
    X_train, y_train, X_test, _ = _many_class_data(12, n_rows=80, seed=12)

    km_model = kumo.KumoQuantile(
        version="v1-small",
        n_estimators=2,
        device="cpu",
        progress=False,
        class_extension="ecoc",
    ).fit(X_train, y_train)
    assert km_model.provenance_["kumo"]["ecoc"] is False
    assert km_model.provenance_["lazy_ecoc"]["max_classes"] == 10
    np.testing.assert_allclose(
        km_model.predict_proba(X_test).sum(axis=1), 1.0, atol=1e-12
    )

    cs_model = causilo.CausiloQuantile(
        version="v1.5",
        n_estimators=2,
        device="cpu",
        progress=False,
        class_extension="ecoc",
    ).fit(X_train, y_train)
    assert cs_model.provenance_["causilo"]["ecoc"] is False
    assert cs_model.provenance_["lazy_ecoc"]["max_classes"] == 10
    np.testing.assert_allclose(
        cs_model.predict_proba(X_test).sum(axis=1), 1.0, atol=1e-12
    )


def test_testing_checks_pass_on_ecoc_mode(standin_backends):
    testing.backend_checks("tabpfn", n_estimators=2)["class_api"]()


def test_deepcopy_unfitted_estimator_keeps_ecoc_state_absent():
    model = standins.HistogramStandIn()
    copied = copy.deepcopy(model)
    assert "_ecoc_codebook_" not in vars(copied)
    assert "_ecoc_slots_" not in vars(copied)
    with pytest.raises(sklearn_exceptions.NotFittedError):
        sklearn_validation.check_is_fitted(copied)


def _disjoint_inf_predictor(bad_handles):
    """Returns finite per-task logits that yield all -inf after ECOC decode."""

    def _predict(self, handle, features):
        del self
        out = np.zeros((len(features), 3), dtype=np.float64)
        if handle in bad_handles:
            out[0] = [-np.inf, -np.inf, 0.0]
        return out

    return _predict


def test_ecoc_all_neg_inf_decoded_row_warns_nothing_and_guards(monkeypatch):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(24, 3))
    y = np.array(["a", "b", "c", "d"] * 6)
    X_test = rng.normal(size=(2, 3))
    codebook = np.array([[0, 1, 2, 2], [2, 2, 0, 1]])
    version = standins.HistogramStandIn().version
    monkeypatch.setattr(standins.HistogramStandIn, "max_classes", {version: 3})
    monkeypatch.setattr(
        standins.HistogramStandIn, "supports_native_bagging", False
    )

    single = standins.HistogramStandIn(
        n_estimators=1,
        class_extension="ecoc",
        random_state=0,
        progress=False,
    ).fit(X, y)
    single._ecoc_codebook_ = codebook
    single._ecoc_slots_ = [[("handle", 0), ("handle", 1)]]
    single.handles_ = [0, 1]
    monkeypatch.setattr(
        standins.HistogramStandIn,
        "_predict_class_group",
        _disjoint_inf_predictor({0, 1}),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(RuntimeError, match="0 in every class"):
            single.predict_proba(X_test)
    assert not caught

    bagged = standins.HistogramStandIn(
        n_estimators=2,
        bag_size=12,
        class_extension="ecoc",
        random_state=0,
        progress=False,
    ).fit(X, y)
    assert len(bagged.member_groups_) == 2
    bagged._ecoc_codebook_ = codebook
    bagged._ecoc_slots_ = [
        [("handle", 0), ("handle", 1)],
        [("handle", 2), ("handle", 3)],
    ]
    bagged.handles_ = [0, 1, 2, 3]
    with warnings.catch_warnings(record=True) as caught_bag:
        warnings.simplefilter("error", RuntimeWarning)
        probs = bagged.predict_proba(X_test)
    assert not caught_bag
    assert np.isfinite(probs).all()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(probs[0], [0.25, 0.25, 0.25, 0.25], atol=1e-12)
