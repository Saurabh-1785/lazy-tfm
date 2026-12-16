# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Tests for lazy.calibration and uniform class_prior support."""

from __future__ import annotations

import math
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn import base as sklearn_base
from sklearn import linear_model
from sklearn import naive_bayes
from sklearn import preprocessing
import standins

import lazy
from lazy import calibration
from lazy import interp
from lazy import metrics


def _make_gaussian_classes(
    seed: int,
    n_rows: int,
    priors: np.ndarray,
    *,
    ordered: bool = False,
) -> tuple[pd.DataFrame, pd.Series | np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.array(["lo", "mid", "hi"])
    means = np.array([-2.0, 0.0, 2.0])
    codes = rng.choice(len(labels), size=n_rows, p=priors)
    signal = means[codes] + 0.75 * rng.normal(size=n_rows)
    noise = rng.normal(size=n_rows)
    X = pd.DataFrame({"signal": signal, "noise": noise})
    y = labels[codes]
    if ordered:
        return X, pd.Series(pd.Categorical(y, categories=labels, ordered=True))
    return X, y


def _exact_gaussian_posteriors(
    X: pd.DataFrame, priors: np.ndarray
) -> np.ndarray:
    means = np.array([-2.0, 0.0, 2.0])
    x_sig = X["signal"].to_numpy()[:, np.newaxis]
    log_lik = -0.5 * ((x_sig - means[np.newaxis, :]) / 0.75) ** 2
    log_post = log_lik + np.log(priors)[np.newaxis, :]
    log_post -= np.max(log_post, axis=1, keepdims=True)
    probs = np.exp(log_post)
    return probs / probs.sum(axis=1, keepdims=True)


def test_prior_weights_and_reweight_match_bayes_oracle():
    context_prior = np.array([0.6, 0.3, 0.1])
    classes = np.array(["a", "b", "c"])
    probs = np.array(
        [
            [0.5, 0.3, 0.2],
            [0.1, 0.7, 0.2],
            [1.0, 0.0, 0.0],
        ]
    )

    np.testing.assert_allclose(
        calibration.prior_weights(context_prior, "context"),
        np.ones(3),
        atol=1e-12,
    )

    uniform_weights = calibration.prior_weights(context_prior, "uniform")
    expected_w = (1.0 / 3.0) / context_prior
    np.testing.assert_allclose(uniform_weights, expected_w, atol=1e-12)

    mapped_weights = calibration.prior_weights(
        context_prior, {"c": 4.0, "a": 2.0, "b": 0.0}, classes=classes
    )
    target = np.array([2.0, 0.0, 4.0]) / 6.0
    np.testing.assert_allclose(
        mapped_weights, target / context_prior, atol=1e-12
    )

    reweighted = calibration.reweight_prior(probs, mapped_weights)
    for row in range(len(probs)):
        raw = probs[row] * mapped_weights
        expected_row = raw / raw.sum()
        np.testing.assert_allclose(reweighted[row], expected_row, atol=1e-12)

    only_zero_class = calibration.reweight_prior(
        np.array([[0.0, 1.0, 0.0]]), mapped_weights
    )
    np.testing.assert_allclose(
        only_zero_class[0], mapped_weights / mapped_weights.sum(), atol=1e-12
    )

    for bad_target in (
        "other",
        {},
        {"a": 1.0},
        [-0.1, 1.1],
        [0.0, 0.0],
        [True, False],
    ):
        with pytest.raises(ValueError):
            calibration.prior_weights(
                [0.5, 0.5], bad_target, classes=["a", "b"]
            )


def test_estimate_label_shift_recovers_prior_and_is_monotone():
    source_prior = np.array([0.7, 0.2, 0.1])
    target_prior = np.array([0.15, 0.35, 0.50])
    X_target, _ = _make_gaussian_classes(11, 2_000, target_prior)
    source_probs = _exact_gaussian_posteriors(X_target, source_prior)

    result = calibration.estimate_label_shift(source_probs, source_prior)
    assert result.converged
    np.testing.assert_allclose(result.target_prior, target_prior, atol=0.03)
    np.testing.assert_allclose(
        result.weights, result.target_prior / result.source_prior, atol=1e-12
    )
    expected_ess = 1.0 / float(np.sum(result.source_prior * result.weights**2))
    assert result.effective_sample_size == pytest.approx(
        expected_ess, rel=1e-12
    )
    assert result.max_weight == pytest.approx(
        float(np.max(result.weights)), rel=1e-12
    )

    # Fixed-point identity holds at convergence.
    weighted = source_probs * result.weights[np.newaxis, :]
    q = weighted / weighted.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(q.mean(axis=0), result.target_prior, atol=1e-7)

    # Marginal likelihood never decreases across EM steps.
    log_liks = []
    for n_steps in (1, 2, 5, 20):
        step_res = calibration.estimate_label_shift(
            source_probs, source_prior, max_iter=n_steps, tol=1e-15
        )
        ll = float(np.mean(np.log(source_probs @ step_res.weights)))
        log_liks.append(ll)
    assert all(
        b >= a - 1e-12 for a, b in zip(log_liks[:-1], log_liks[1:], strict=True)
    )

    # Dirichlet pseudo-count shrinks estimate toward source_prior.
    shrunk = calibration.estimate_label_shift(
        source_probs, source_prior, dirichlet_alpha=500.0
    )
    dist_unreg = float(np.linalg.norm(result.target_prior - source_prior))
    dist_shrunk = float(np.linalg.norm(shrunk.target_prior - source_prior))
    assert dist_shrunk < dist_unreg

    # Single-class and no-shift diagnostics.
    single = calibration.estimate_label_shift(np.ones((5, 1)), [1.0])
    assert single.converged and single.effective_sample_size == 1.0
    unshifted = calibration.estimate_label_shift(
        np.tile(source_prior, (50, 1)), source_prior
    )
    assert unshifted.effective_sample_size == pytest.approx(1.0, abs=1e-7)


def test_temperature_bcts_and_vector_scaling_recover_known_transforms():
    rng = np.random.default_rng(7)
    n_rows, n_classes = 2_500, 3
    logits = rng.normal(scale=1.5, size=(n_rows, n_classes))
    logits -= logits.mean(axis=1, keepdims=True)
    raw_probs = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    raw_probs /= raw_probs.sum(axis=1, keepdims=True)

    # Known temperature T = 2.5 -> beta = 0.4.
    scaled_logits = logits / 2.5
    true_probs_t = np.exp(
        scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
    )
    true_probs_t /= true_probs_t.sum(axis=1, keepdims=True)
    y_t = np.array([rng.choice(n_classes, p=row) for row in true_probs_t])

    fit_t = calibration.temperature_scale(raw_probs, y_t, bias=False)
    assert fit_t.converged
    assert fit_t.nll_after < fit_t.nll_before
    assert abs(fit_t.temperature - 2.5) < 0.2

    # Finite-difference optimality check on BCTS gradients with small L2.
    true_b = np.array([0.8, -0.3, -0.5])
    bcts_logits = logits / 1.8 + true_b[np.newaxis, :]
    bcts_probs = np.exp(
        bcts_logits - np.max(bcts_logits, axis=1, keepdims=True)
    )
    bcts_probs /= bcts_probs.sum(axis=1, keepdims=True)
    y_b = np.array([rng.choice(n_classes, p=row) for row in bcts_probs])

    fit_bcts = calibration.temperature_scale(raw_probs, y_b, bias=True, l2=1e-3)
    assert fit_bcts.converged
    assert fit_bcts.nll_after < fit_bcts.nll_before
    np.testing.assert_allclose(fit_bcts.bias.sum(), 0.0, atol=1e-12)

    raw_log = np.log(np.maximum(raw_probs, fit_bcts.floor))

    def bcts_obj(theta: np.ndarray) -> float:
        beta, b = theta[0], theta[1:]
        z = beta * raw_log + b[np.newaxis, :]
        z_shift = z - np.max(z, axis=1, keepdims=True)
        nll = float(
            np.mean(
                np.log(np.sum(np.exp(z_shift), axis=1))
                - z_shift[np.arange(n_rows), y_b]
            )
        )
        return nll + 0.5 * 1e-3 * ((beta - 1.0) ** 2 + float(np.sum(b**2)))

    theta_opt = np.concatenate(([1.0 / fit_bcts.temperature], fit_bcts.bias))
    eps = 1e-6
    grad_fd = np.zeros_like(theta_opt)
    for j in range(theta_opt.size):
        step = np.zeros_like(theta_opt)
        step[j] = eps
        grad_fd[j] = (
            bcts_obj(theta_opt + step) - bcts_obj(theta_opt - step)
        ) / (2 * eps)
    # Mean bias gradient cancels at zero-mean optimum; remaining norm is tiny.
    np.testing.assert_allclose(grad_fd, 0.0, atol=1e-4)

    # Vector scaling improves miscalibrated classwise logits.
    true_a = np.array([1.6, 0.7, 1.2])
    vec_logits = logits * true_a[np.newaxis, :] + true_b[np.newaxis, :]
    vec_probs = np.exp(vec_logits - np.max(vec_logits, axis=1, keepdims=True))
    vec_probs /= vec_probs.sum(axis=1, keepdims=True)
    y_v = np.array([rng.choice(n_classes, p=row) for row in vec_probs])
    classes = np.array(["c0", "c1", "c2"])
    fit_v = calibration.vector_scale(
        raw_probs, classes[y_v], classes=classes, l2=1e-4
    )
    assert fit_v.converged
    assert fit_v.nll_after < fit_v.nll_before
    cal_probs = fit_v.transform(raw_probs)
    np.testing.assert_allclose(cal_probs.sum(axis=1), 1.0, atol=1e-12)

    # Single-class edge case.
    single = calibration.temperature_scale(
        np.ones((5, 1)), ["a"] * 5, classes=["a"]
    )
    assert (
        single.temperature == 1.0
        and single.nll_before == single.nll_after == 0.0
    )


def test_conformal_scores_thresholds_and_exact_coverage():
    probs = np.array(
        [
            [0.6, 0.3, 0.1],
            [0.4, 0.4, 0.2],
            [0.9, 0.1, 0.0],
        ]
    )
    y = np.array([1, 0, 2])
    lac = calibration.conformal_scores(probs, y, method="lac")
    np.testing.assert_allclose(lac, [0.7, 0.6, 1.0], atol=1e-12)

    # Quantile formula & k > n boundary -> inf includes every class.
    scores19 = np.linspace(0.05, 0.95, 19)
    assert calibration.conformal_threshold(scores19, 0.95) == pytest.approx(
        0.95
    )
    assert math.isinf(calibration.conformal_threshold(scores19, 0.96))
    full_mask = calibration.conformal_set(probs, float("inf"))
    assert full_mask.all()

    # Exact if-and-only-if equivalence for randomized APS (including ties).
    for k in range(3):
        y_k = np.full(len(probs), k)
        s_rand = calibration.conformal_scores(
            probs, y_k, method="aps", randomized=True, random_state=42
        )
        for cutoff in (0.15, 0.45, 0.75, 0.99):
            mask = calibration.conformal_set(
                probs,
                cutoff,
                method="aps",
                randomized=True,
                random_state=42,
            )
            np.testing.assert_array_equal(s_rand <= cutoff, mask[:, k])

    # Non-randomized APS guarantees inclusion when s_cal <= threshold.
    for k in range(3):
        y_k = np.full(len(probs), k)
        s_det = calibration.conformal_scores(
            probs, y_k, method="aps", randomized=False
        )
        for cutoff in (0.3, 0.6, 0.9, 1.0):
            mask_det = calibration.conformal_set(
                probs, cutoff, method="aps", randomized=False
            )
            included = s_det <= cutoff
            assert (mask_det[included, k]).all()

    # allow_empty=False keeps top class when threshold < all scores.
    nonempty = calibration.conformal_set(
        probs, -0.1, method="lac", allow_empty=False
    )
    assert (nonempty.sum(axis=1) == 1).all()
    assert nonempty[0, 0] and nonempty[2, 0]

    # Exchangeable empirical coverage check.
    covered_aps = []
    covered_lac = []
    for trial in range(100):
        trial_rng = np.random.default_rng(1000 + trial)
        p_all = trial_rng.dirichlet([1.5, 1.0, 0.8], size=200)
        y_all = np.array([trial_rng.choice(3, p=r) for r in p_all])
        p_cal, y_cal = p_all[:100], y_all[:100]
        p_te, y_te = p_all[100:], y_all[100:]
        for method, bucket in (("aps", covered_aps), ("lac", covered_lac)):
            sc = calibration.conformal_scores(
                p_cal, y_cal, method=method, random_state=trial
            )
            q = calibration.conformal_threshold(sc, coverage=0.90)
            sets = calibration.conformal_set(
                p_te, q, method=method, random_state=trial + 500
            )
            bucket.append(float(np.mean(sets[np.arange(100), y_te])))
    assert np.mean(covered_aps) >= 0.88
    assert np.mean(covered_lac) >= 0.88


def test_calibrated_classifier_workflow_chunk_invariance_and_ordinal():
    source_prior = np.array([0.65, 0.25, 0.10])
    target_prior = np.array([0.15, 0.35, 0.50])
    X_tr, y_tr = _make_gaussian_classes(1, 240, source_prior)
    X_cal, y_cal = _make_gaussian_classes(2, 180, source_prior)
    X_tgt, y_tgt = _make_gaussian_classes(3, 300, target_prior)
    X_te, y_te = _make_gaussian_classes(4, 90, target_prior)

    base_clf = standins.HistogramStandIn(n_estimators=2, progress=False)
    cal = lazy.CalibratedClassifier(
        base_clf, method="bcts", conformal="aps", random_state=5
    ).fit(X_tr, y_tr)
    assert sklearn_base.is_classifier(cal)
    assert cal.score(X_cal, y_cal) == pytest.approx(
        -metrics.class_cde_loss(y_cal, cal.predict_proba(X_cal), cal.classes_),
        abs=1e-12,
    )

    # Pre-calibrate predict_set falls back cleanly to model credible sets.
    np.testing.assert_array_equal(
        cal.predict_set(X_te, 0.85),
        cal.predict_distribution(X_te).credible_set(0.85),
    )

    cal.calibrate(X_cal, y_cal)
    assert cal.calibrator_ is not None
    assert cal.conformal_scores_ is not None
    assert cal.calibrator_.nll_after <= cal.calibrator_.nll_before + 1e-12

    before_shift = metrics.log_loss(y_te, cal.predict_proba(X_te), cal.classes_)
    cal.adapt(X_tgt)
    assert cal.label_shift_ is not None
    batch_probs = cal.predict_proba(X_te)
    after_shift = metrics.log_loss(y_te, batch_probs, cal.classes_)
    assert after_shift < before_shift

    # Strict chunk invariance: row-by-row matches batch.
    row_by_row = np.vstack(
        [cal.predict_proba(X_te.iloc[i : i + 1]) for i in range(len(X_te))]
    )
    np.testing.assert_allclose(row_by_row, batch_probs, atol=1e-12)

    # Clone & pickle round-trip.
    fresh = sklearn_base.clone(cal)
    assert not hasattr(fresh, "calibrator_")
    restored = pickle.loads(pickle.dumps(cal))
    np.testing.assert_array_equal(restored.predict_proba(X_te), batch_probs)
    np.testing.assert_array_equal(
        restored.predict_set(X_te, 0.9), cal.predict_set(X_te, 0.9)
    )

    # Separate conformal split + from_fitted on LazyPipeline.
    fitted_pipe = lazy.make_pipeline(
        preprocessing.StandardScaler(),
        standins.HistogramStandIn(n_estimators=2, progress=False),
    ).fit(X_tr, y_tr)
    wrapped_pipe = calibration.CalibratedClassifier.from_fitted(
        fitted_pipe, method="vector", conformal="lac", class_prior="uniform"
    ).calibrate(
        X_cal.iloc[:90],
        y_cal[:90],
        X_conformal=X_cal.iloc[90:],
        y_conformal=y_cal[90:],
    )
    assert len(wrapped_pipe.conformal_scores_) == 90
    probs_wp = wrapped_pipe.predict_proba(X_te.iloc[:10])
    np.testing.assert_allclose(probs_wp.sum(axis=1), 1.0, atol=1e-12)

    # Non-alphabetical ordered categorical wrapping scikit-learn classifier
    # aligns columns and enables ordinal methods.
    X_ord, y_ord_tr = _make_gaussian_classes(
        8, 180, np.array([0.4, 0.3, 0.3]), ordered=True
    )
    _, y_ord_te = _make_gaussian_classes(
        9, 40, np.array([0.4, 0.3, 0.3]), ordered=True
    )
    sk_cal = lazy.CalibratedClassifier(
        linear_model.LogisticRegression(), method="temperature", conformal="aps"
    ).fit(X_ord, y_ord_tr)
    assert list(sk_cal.classes_) == ["lo", "mid", "hi"]
    assert sk_cal.ordered_ is True
    sk_cal.calibrate(X_ord, y_ord_tr)
    probs_ord = sk_cal.predict_proba(X_ord.iloc[:12])
    expected_aligned = sk_cal.calibrator_.transform(
        sk_cal.estimator_.predict_proba(X_ord.iloc[:12])[
            :,
            [
                list(sk_cal.estimator_.classes_).index(c)
                for c in sk_cal.classes_
            ],
        ]
    )
    np.testing.assert_allclose(probs_ord, expected_aligned, atol=1e-12)
    med = sk_cal.predict(X_ord.iloc[:12], method="median")
    assert set(med).issubset({"lo", "mid", "hi"})
    assert sk_cal.predict_quantiles(X_ord.iloc[:12], [0.25, 0.75]).shape == (
        12,
        2,
    )
    assert sk_cal.predict_cdf(X_ord.iloc[:12]).shape == (12, 3)
    pit = sk_cal.predict_pit(
        X_ord.iloc[:12], y_ord_te.iloc[:12], random_state=0
    )
    assert np.all((pit >= 0.0) & (pit <= 1.0))

    # Validation refusals.
    with pytest.raises(ValueError, match="task='regression'"):
        lazy.CalibratedClassifier(
            standins.HistogramStandIn(task="regression")
        ).fit(X_tr, y_tr)
    with pytest.raises(ValueError, match="class_prior='context'"):
        lazy.CalibratedClassifier(
            standins.HistogramStandIn(class_prior="uniform")
        ).fit(X_tr, y_tr)
    fitted_reweighted = standins.HistogramStandIn(
        n_estimators=2, progress=False, class_prior="uniform"
    ).fit(X_tr, y_tr)
    with pytest.raises(ValueError, match="non-'context' class_prior"):
        calibration.CalibratedClassifier.from_fitted(fitted_reweighted)


def test_class_prior_across_backends_wrapper_ensemble_and_pipeline(
    standin_backends,
):
    X_tr, y_tr = _make_gaussian_classes(21, 150, np.array([0.6, 0.25, 0.15]))
    X_te, _ = _make_gaussian_classes(22, 20, np.array([0.4, 0.3, 0.3]))

    # Standin matches hand Bayes reweight at <= 1e-12 and records provenance.
    ctx_model = standins.HistogramStandIn(
        n_estimators=2, progress=False, class_prior="context"
    ).fit(X_tr, y_tr)
    uni_model = standins.HistogramStandIn(
        n_estimators=2, progress=False, class_prior="uniform"
    ).fit(X_tr, y_tr)
    w_uni = calibration.prior_weights(ctx_model.context_prior_, "uniform")
    expected_uni = calibration.reweight_prior(
        ctx_model.predict_proba(X_te), w_uni
    )
    np.testing.assert_allclose(
        uni_model.predict_proba(X_te), expected_uni, atol=1e-12
    )
    assert uni_model.provenance_["class_prior"] == "uniform"

    # LazyClassifier & LazyModel: single-application mapping prior.
    target_map = {"mid": 2.0, "hi": 3.0, "lo": 1.0}
    lc_ctx = lazy.LazyClassifier("tabpfn", n_estimators=2).fit(X_tr, y_tr)
    lc_map = lazy.LazyClassifier(
        "tabpfn", n_estimators=2, class_prior=target_map
    ).fit(X_tr, y_tr)
    w_map = calibration.prior_weights(
        lc_ctx.context_prior_, target_map, classes=lc_ctx.classes_
    )
    np.testing.assert_allclose(
        lc_map.predict_proba(X_te),
        calibration.reweight_prior(lc_ctx.predict_proba(X_te), w_map),
        atol=1e-12,
    )
    assert lc_map.provenance_["class_prior"] == target_map
    lc_unpickled = pickle.loads(pickle.dumps(lc_map))
    assert lc_unpickled.provenance_["class_prior"] == target_map
    np.testing.assert_allclose(
        lc_unpickled.predict_proba(X_te), lc_map.predict_proba(X_te), atol=1e-12
    )

    # LazyEnsembleModel applies class_prior once post-pooling.
    pool_ctx = lazy.LazyEnsembleModel(
        ["tabpfn", "tabicl"], pooling="linear", class_prior="context"
    ).fit(X_tr, y_tr)
    pool_uni = lazy.LazyEnsembleModel(
        ["tabpfn", "tabicl"], pooling="linear", class_prior="uniform"
    ).fit(X_tr, y_tr)
    np.testing.assert_allclose(
        pool_uni.predict_proba(X_te),
        calibration.reweight_prior(
            pool_ctx.predict_proba(X_te),
            calibration.prior_weights(pool_ctx.context_prior_, "uniform"),
        ),
        atol=1e-12,
    )
    assert pool_uni.provenance_["class_prior"] == "uniform"

    with pytest.raises(ValueError, match="conflicts"):
        lazy.LazyEnsembleModel(
            [lazy.LazyClassifier("tabpfn", class_prior="uniform"), "tabicl"],
            class_prior="uniform",
        ).fit(X_tr, y_tr)

    # Pipeline with Tabularizer + interp runs on classifier with class_prior.
    X_mm = X_tr.assign(
        notes=[
            "alpha beta" if label == "hi" else "gamma delta" for label in y_tr
        ]
    )
    X_mm_te = X_te.assign(notes=["alpha beta"] * len(X_te))
    pipe = lazy.make_pipeline(
        lazy.Tabularizer({"notes": "text_hashing"}, table="corr", n_columns=2),
        lazy.LazyClassifier("tabpfn", class_prior="uniform"),
    ).fit(X_mm, y_tr)
    assert pipe.predict_proba(X_mm_te).shape == (len(X_te), 3)
    exp = interp.explain(
        pipe,
        X_mm_te.iloc[:4],
        y_tr[:4],
        X_mm,
        y_tr,
        method="loco",
        metric="log_loss",
    )
    assert np.isfinite(exp.values).all()

    # Invalid class_prior fails before weights load.
    with pytest.raises(ValueError, match="class_prior"):
        standins.HistogramStandIn(class_prior="invalid").fit(X_tr, y_tr)
    with pytest.raises(ValueError, match="class_prior"):
        standins.HistogramStandIn(class_prior="invalid").fit(
            X_tr, X_tr["signal"].to_numpy()
        )


def test_calibration_edge_cases_and_weighted_conformal_under_label_shift(
    standin_backends,
):
    # 0-row inputs raise ValueError in logit calibrators and conformal_scores.
    empty_probs = np.empty((0, 3), dtype=np.float64)
    empty_y = np.empty(0, dtype=int)
    with pytest.raises(ValueError, match="non-empty"):
        calibration.temperature_scale(empty_probs, empty_y)
    with pytest.raises(ValueError, match="non-empty"):
        calibration.vector_scale(empty_probs, empty_y)
    with pytest.raises(ValueError, match="non-empty"):
        calibration.conformal_scores(empty_probs, empty_y)

    # Naive Bayes classifiers (class_prior=None default) wrap cleanly.
    X_tr, y_tr = _make_gaussian_classes(31, 150, np.array([0.6, 0.25, 0.15]))
    X_cal, y_cal = _make_gaussian_classes(32, 180, np.array([0.6, 0.25, 0.15]))
    X_te, y_te = _make_gaussian_classes(33, 60, np.array([0.6, 0.25, 0.15]))
    nb_cal = (
        lazy.CalibratedClassifier(naive_bayes.GaussianNB())
        .fit(X_tr, y_tr)
        .calibrate(X_cal, y_cal)
    )
    assert nb_cal.predict_proba(X_te).shape == (len(X_te), 3)

    # from_fitted(sklearn_clf).set_params(class_prior=...).calibrate(...) works
    # without context_prior_, and BCTS calibration uses cal_source_prior_.
    sk_fitted = naive_bayes.GaussianNB().fit(X_tr, y_tr)
    wrapped_nb = calibration.CalibratedClassifier.from_fitted(
        sk_fitted, method="bcts"
    )
    wrapped_nb.set_params(class_prior="uniform").calibrate(X_cal, y_cal)
    assert wrapped_nb.predict_proba(X_te).shape == (len(X_te), 3)

    # Shifted calibration holdout uses cal_source_prior_ for class_prior.
    X_shifted_cal, y_shifted_cal = _make_gaussian_classes(
        34, 180, np.array([0.2, 0.5, 0.3])
    )
    cal_sh = (
        lazy.CalibratedClassifier(
            standins.HistogramStandIn(n_estimators=2, progress=False),
            method="bcts",
            class_prior="uniform",
        )
        .fit(X_tr, y_tr)
        .calibrate(X_shifted_cal, y_shifted_cal)
    )
    floored = np.maximum(cal_sh.cal_source_prior_, metrics.NLL_DENSITY_FLOOR)
    floored /= floored.sum()
    expected_w = calibration.prior_weights(floored, "uniform")
    np.testing.assert_allclose(
        cal_sh.class_prior_weights_, expected_w, atol=1e-12
    )

    # pd.Series class_prior works cleanly everywhere (no ambiguous truth error).
    series_prior = pd.Series([0.5, 0.3, 0.2])
    m_series = standins.HistogramStandIn(
        n_estimators=2, progress=False, class_prior=series_prior
    ).fit(X_tr, y_tr)
    np.testing.assert_allclose(
        m_series.predict_proba(X_te).sum(axis=1), 1.0, atol=1e-12
    )

    # Post-fit LazyModel.set_params(class_prior=...) preserves fit provenance.
    lm = lazy.LazyClassifier(
        "tabpfn", n_estimators=2, class_prior="context"
    ).fit(X_tr, y_tr)
    lm.set_params(class_prior="uniform")
    assert lm.provenance_["class_prior"] == "context"

    # from_fitted on feature-changing LazyPipeline keeps aligned lengths.
    X_mm = X_tr.assign(
        notes=[
            "alpha beta" if label == "hi" else "gamma delta" for label in y_tr
        ]
    )
    mm_pipe = lazy.make_pipeline(
        lazy.Tabularizer({"notes": "text_hashing"}, table="corr", n_columns=2),
        lazy.LazyClassifier("tabpfn", n_estimators=2),
    ).fit(X_mm, y_tr)
    mm_cal = calibration.CalibratedClassifier.from_fitted(mm_pipe)
    assert mm_cal.n_features_in_ == X_mm.shape[1]
    assert len(mm_cal.is_categorical_) == X_mm.shape[1]
    assert len(mm_cal.categories_) == X_mm.shape[1]

    # Weighted split-conformal coverage under severe label shift after adapt().
    src_prior = np.array([0.70, 0.20, 0.10])
    tgt_prior = np.array([0.10, 0.25, 0.65])
    X_cal_ls, y_cal_ls = _make_gaussian_classes(41, 400, src_prior)
    X_tgt_ls, _ = _make_gaussian_classes(42, 600, tgt_prior)
    X_te_ls, y_te_ls = _make_gaussian_classes(43, 400, tgt_prior)
    ls_clf = lazy.CalibratedClassifier(
        naive_bayes.GaussianNB(),
        method="bcts",
        conformal="aps",
        random_state=17,
    ).fit(X_tr, y_tr)
    ls_clf.calibrate(X_cal_ls, y_cal_ls)
    old_scores = ls_clf.conformal_scores_.copy()
    ls_clf.adapt(X_tgt_ls)
    assert ls_clf.conformal_weights_ is not None
    assert not np.allclose(ls_clf.conformal_scores_, old_scores)
    shifted_sets = ls_clf.predict_set(X_te_ls, coverage=0.90)
    te_codes = np.array([list(ls_clf.classes_).index(v) for v in y_te_ls])
    empirical = float(np.mean(shifted_sets[np.arange(len(y_te_ls)), te_codes]))
    assert empirical >= 0.85
