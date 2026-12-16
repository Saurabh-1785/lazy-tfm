# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Post-fit probability calibration, label-shift adaptation and conformal sets.

Every classifier in :mod:`lazy` returns raw in-context posteriors under the
context's label distribution by default. This module adds a shared post-fit
layer that works identically across all backends, pipelines and ensembles:

* **Prior reweighting** (:func:`prior_weights`, :func:`reweight_prior`):
  applies Bayes' rule ``p_target(y | x) proportional to p(y | x) * w_y``
  row by row with no refitting.
* **Label-shift adaptation** (:func:`estimate_label_shift`, issue #300):
  maximum-likelihood label shift (MLLS) via expectation-maximization
  (Saerens, Latinne & Decaestecker 2002), optionally smoothed with a
  Dirichlet prior anchored at ``source_prior``.
* **Logit recalibration** (:func:`temperature_scale` including BCTS when
  ``bias=True``, and :func:`vector_scale`): jointly convex cross-entropy
  fits with ``L-BFGS-B`` and exact analytic gradients.
* **Split-conformal prediction sets** (:func:`conformal_scores`,
  :func:`conformal_threshold`, :func:`conformal_set`): finite-sample
  coverage guarantees via LAC (``1 - p_y``) and APS (randomized or
  deterministic cumulative probability sets).
* :class:`CalibratedClassifier`: wraps a classifier, calibrates on labeled
  holdout rows (:meth:`~CalibratedClassifier.calibrate`), optionally adapts
  the target prior on unlabeled deployment queries
  (:meth:`~CalibratedClassifier.adapt`) with strict row-by-row invariance,
  and overrides :meth:`~CalibratedClassifier.predict_set` with split
  conformal sets.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import math
import numbers
from typing import Any, ClassVar, Literal, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import optimize
from scipy import special
from sklearn import base as sklearn_base
from sklearn.utils import validation

from lazy import _calibration
from lazy import _inputs
from lazy import _typing
from lazy import base
from lazy import grid as grid_lib
from lazy import metrics

__all__ = [
    "CALIBRATION_METHODS",
    "CONFORMAL_METHODS",
    "CalibratedClassifier",
    "CalibrationMethod",
    "ConformalMethod",
    "LabelShiftResult",
    "TemperatureScaling",
    "VectorScaling",
    "conformal_scores",
    "conformal_set",
    "conformal_threshold",
    "estimate_label_shift",
    "prior_weights",
    "reweight_prior",
    "temperature_scale",
    "vector_scale",
]

CALIBRATION_METHODS: tuple[str, ...] = ("temperature", "bcts", "vector")
"""The logit-space recalibrators supported by :class:`CalibratedClassifier`."""

CONFORMAL_METHODS: tuple[str, ...] = ("lac", "aps")
"""The split-conformal nonconformity score definitions."""

CalibrationMethod: TypeAlias = Literal["temperature", "bcts", "vector"]
ConformalMethod: TypeAlias = Literal["lac", "aps"]

_DEFAULT_FLOOR: float = metrics.NLL_DENSITY_FLOOR
_SCALE_BOUNDS: tuple[float, float] = (1e-4, 100.0)
_BIAS_BOUNDS: tuple[float, float] = (-50.0, 50.0)


def prior_weights(
    context_prior: npt.ArrayLike,
    target_prior: Any,
    classes: npt.ArrayLike | None = None,
) -> _typing.FloatArray:
    """Computes Bayes' rule prior weights ``p_target / p_context``.

    Args:
        context_prior: Positive class frequencies in the training context,
            shape ``(K,)``. Normalized automatically if unnormalized.
        target_prior: ``"context"`` (ones), ``"uniform"``, a mapping
            ``{label: weight}`` matching ``classes``, or a 1-D sequence of
            length ``K``.
        classes: Class labels in column order, shape ``(K,)``; required when
            ``target_prior`` is a mapping.

    Returns:
        Multiplicative per-class weights ``target / context``, shape
        ``(K,)``, dtype ``float64``.

    Raises:
        ValueError: If any prior is malformed, negative, zero-sum, or
            mismatched against ``context_prior`` or ``classes``.
    """
    return _calibration.prior_weights(
        context_prior, target_prior, classes=classes
    )


def reweight_prior(
    probabilities: npt.ArrayLike, weights: npt.ArrayLike
) -> _typing.FloatArray:
    """Reweights class probabilities by Bayes' rule and row-normalizes.

    Multiplies each column ``k`` by ``weights[k]`` and normalizes every row
    to sum to 1. Rows whose positive-probability support carries zero total
    weight fall back to ``weights / sum(weights)``.

    Args:
        probabilities: Class probabilities, shape ``(n, K)``.
        weights: Non-negative per-class weights with positive sum, shape
            ``(K,)``.

    Returns:
        Row-normalized reweighted probabilities, shape ``(n, K)``, dtype
        ``float64``.

    Raises:
        ValueError: If shapes disagree or inputs contain negative, zero-sum,
            or non-finite entries.
    """
    return _calibration.reweight_prior(probabilities, weights)


@dataclasses.dataclass(frozen=True)
class LabelShiftResult:
    """Output of MLLS expectation-maximization label-shift estimation.

    Attributes:
        target_prior: Estimated target class prior, shape ``(K,)``.
        source_prior: Floored, normalized source prior, shape ``(K,)``.
        weights: Importance weights ``target_prior / source_prior``, shape
            ``(K,)``.
        n_iter: Number of EM iterations executed.
        converged: Whether the maximum coordinate change reached ``tol``.
        effective_sample_size: Relative Kish effective sample size
            ``1 / sum_k source_prior[k] * weights[k]**2`` in ``(0, 1]``.
        max_weight: Maximum importance weight ``max(weights)``.
    """

    target_prior: _typing.FloatArray
    source_prior: _typing.FloatArray
    weights: _typing.FloatArray
    n_iter: int
    converged: bool
    effective_sample_size: float
    max_weight: float


def estimate_label_shift(
    probabilities: npt.ArrayLike,
    source_prior: npt.ArrayLike,
    *,
    dirichlet_alpha: float = 0.0,
    max_iter: int = 500,
    tol: float = 1e-8,
    floor: float = _DEFAULT_FLOOR,
) -> LabelShiftResult:
    """Estimates target class prior via Saerens-Latinne-Decaestecker MLLS EM.

    Maximizes the marginal likelihood of unlabeled query probabilities
    under pure label shift (``p(x | y)`` invariant), optionally smoothed by
    a Dirichlet prior ``dirichlet_alpha * source_prior`` anchored at the
    source prior.

    Args:
        probabilities: Calibrated source-domain posteriors on unlabeled
            target queries, shape ``(n, K)``.
        source_prior: Class prior of the source/calibration domain, shape
            ``(K,)``.
        dirichlet_alpha: Non-negative pseudo-count shrinking the estimated
            prior toward ``source_prior``. ``0.0`` runs unregularized MLLS.
        max_iter: Maximum EM iterations (>= 1).
        tol: Convergence tolerance on the L-infinity step size.
        floor: Minimum probability floor applied to ``source_prior``, in
            ``(0, 1)``.

    Returns:
        :class:`LabelShiftResult` with the estimated target prior, fixed
        Bayes weights, and diagnostics.

    Raises:
        ValueError: If array shapes disagree or numeric options are out of
            range.
    """
    probs = _calibration.check_probabilities(probabilities)
    n_rows, n_classes = probs.shape
    p_s = _calibration.check_prior_vector(source_prior, name="source_prior")
    if p_s.size != n_classes:
        raise ValueError(
            f"source_prior has {p_s.size} classes, expected {n_classes}"
        )
    alpha = _calibration.check_nonnegative_real(
        dirichlet_alpha, name="dirichlet_alpha"
    )
    if (
        isinstance(max_iter, bool)
        or not isinstance(max_iter, numbers.Integral)
        or int(max_iter) < 1
    ):
        raise ValueError(f"max_iter must be an integer >= 1: {max_iter=}")
    max_steps = int(max_iter)
    if not _calibration.is_real_number(tol) or float(tol) <= 0.0:
        raise ValueError(f"tol must be a finite positive number: {tol=}")
    tol_val = float(tol)
    metrics._check_floor(floor)  # noqa: SLF001 - shared floor validator.

    if n_classes == 1:
        ones = np.ones(1, dtype=np.float64)
        return LabelShiftResult(ones, ones, ones, 0, True, 1.0, 1.0)

    p_s = np.maximum(p_s, float(floor))
    p_s = np.asarray(p_s / p_s.sum(), dtype=np.float64)
    pi = p_s.copy()
    converged = False
    n_iter = 0

    for step in range(1, max_steps + 1):
        n_iter = step
        weights = pi / p_s
        q = probs * weights[np.newaxis, :]
        q_sum = q.sum(axis=1, keepdims=True)
        nonzero = q_sum[:, 0] > 0.0
        if nonzero.all():
            q = q / q_sum
        else:
            normalized_q = np.empty_like(q)
            if nonzero.any():
                normalized_q[nonzero] = q[nonzero] / q_sum[nonzero]
            normalized_q[~nonzero] = pi
            q = normalized_q
        counts = q.sum(axis=0)
        pi_new = (counts + alpha * p_s) / (float(n_rows) + alpha)
        pi_new = np.asarray(pi_new / pi_new.sum(), dtype=np.float64)
        diff = float(np.max(np.abs(pi_new - pi)))
        pi = pi_new
        if diff <= tol_val:
            converged = True
            break

    weights = np.asarray(pi / p_s, dtype=np.float64)
    ess = 1.0 / float(np.sum(p_s * (weights**2)))
    return LabelShiftResult(
        target_prior=pi,
        source_prior=p_s,
        weights=weights,
        n_iter=n_iter,
        converged=converged,
        effective_sample_size=ess,
        max_weight=float(np.max(weights)),
    )


def _check_logits_inputs(
    probabilities: npt.ArrayLike,
    y: npt.ArrayLike,  # noqa: GS030 - y matches scikit-learn naming.
    classes: npt.ArrayLike | None,
    *,
    l2: float,
    floor: float,
) -> tuple[_typing.FloatArray, _typing.IntArray, _typing.FloatArray, float]:
    """Validates inputs for logit-space temperature and vector recalibrators."""
    _calibration.check_probabilities(probabilities)
    l2_val = _calibration.check_nonnegative_real(l2, name="l2")
    codes, probs = metrics._class_rows(  # noqa: SLF001 - package-internal validator.
        y, probabilities, classes, unseen="raise", floor=floor
    )
    logits = np.log(np.maximum(probs, float(floor)))
    return logits, codes, probs, l2_val


def _softmax_logits(logits: _typing.FloatArray) -> _typing.FloatArray:
    """Row-wise softmax over ``(n, K)`` float64 logits."""
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return np.asarray(
        exp / np.sum(exp, axis=1, keepdims=True), dtype=np.float64
    )


def _mean_log_loss(
    probs: _typing.FloatArray, codes: _typing.IntArray, floor: float
) -> float:
    """Mean log loss with ``floor`` matching :func:`lazy.metrics.log_loss`."""
    p_true = probs[np.arange(len(codes)), codes]
    return float(-np.mean(np.log(np.maximum(p_true, float(floor)))))


@dataclasses.dataclass(frozen=True)
class TemperatureScaling:
    """Fitted temperature scaling or BCTS probability transform.

    Attributes:
        temperature: Positive temperature divisor ``T = 1 / beta``.
        bias: Per-class additive logit bias, zero-centered, shape ``(K,)``.
        floor: Probability floor used before taking logarithms.
        nll_before: Mean log loss (nats) before recalibration.
        nll_after: Mean log loss (nats) after recalibration.
        converged: Whether ``L-BFGS-B`` converged.
    """

    temperature: float
    bias: _typing.FloatArray
    floor: float
    nll_before: float
    nll_after: float
    converged: bool

    def transform(self, probabilities: npt.ArrayLike) -> _typing.FloatArray:
        """Applies calibrated scaling to probabilities of shape ``(n, K)``.

        Args:
            probabilities: Non-negative class probabilities, shape ``(n, K)``.

        Returns:
            Recalibrated row-normalized probabilities, shape ``(n, K)``,
            dtype ``float64``.

        Raises:
            ValueError: If class count mismatches or entries are invalid.
        """
        probs = _calibration.check_probabilities(probabilities)
        n_classes = probs.shape[1]
        if n_classes != self.bias.size:
            raise ValueError(
                f"expected {self.bias.size} classes, got {n_classes}"
            )
        if n_classes == 1:
            return np.ones((probs.shape[0], 1), dtype=np.float64)
        logits = (
            np.log(np.maximum(probs, float(self.floor))) / self.temperature
            + self.bias[np.newaxis, :]
        )
        return _softmax_logits(logits)


def temperature_scale(
    probabilities: npt.ArrayLike,
    y: npt.ArrayLike,  # noqa: GS030 - y matches scikit-learn naming.
    classes: npt.ArrayLike | None = None,
    *,
    bias: bool = False,
    l2: float = 0.0,
    floor: float = _DEFAULT_FLOOR,
) -> TemperatureScaling:
    """Fits temperature scaling (or BCTS with ``bias=True``) by convex NLL.

    Minimizes the cross-entropy of ``softmax(beta * log(max(p, floor)) + b)``
    w.r.t. inverse temperature ``beta > 0`` and optional class bias ``b``,
    using exact analytic gradients under ``L-BFGS-B``.

    Args:
        probabilities: Predicted probabilities, shape ``(n, K)``.
        y: True labels (or integer class codes if ``classes`` is ``None``),
            shape ``(n,)``.
        classes: Labels of the ``K`` columns, or ``None`` for integer codes
            in ``[0, K)``.
        bias: Whether to fit per-class bias terms (BCTS).
        l2: Non-negative L2 penalty weight around ``beta = 1`` and ``b = 0``.
        floor: Probability floor before taking logarithms, in ``(0, 1)``.

    Returns:
        Fitted :class:`TemperatureScaling` transform.

    Raises:
        ValueError: If ``bias`` is not a bool or inputs are invalid.
    """
    if not isinstance(bias, bool):
        raise ValueError(f"bias must be a bool: {bias=}")
    logits, codes, probs, l2_val = _check_logits_inputs(
        probabilities, y, classes, l2=l2, floor=floor
    )
    n_rows, n_classes = logits.shape
    nll_before = _mean_log_loss(probs, codes, floor)
    if n_classes == 1:
        return TemperatureScaling(
            temperature=1.0,
            bias=np.zeros(1, dtype=np.float64),
            floor=float(floor),
            nll_before=nll_before,
            nll_after=nll_before,
            converged=True,
        )

    onehot = np.zeros_like(logits)
    onehot[np.arange(n_rows), codes] = 1.0
    inv_n = 1.0 / float(n_rows)

    if not bias:

        def loss_and_grad(
            theta: _typing.FloatArray,
        ) -> tuple[float, _typing.FloatArray]:
            beta = float(theta[0])
            scaled = beta * logits
            pred = _softmax_logits(scaled)
            lse = special.logsumexp(scaled, axis=1)
            nll = float(np.mean(lse - scaled[np.arange(n_rows), codes]))
            reg = 0.5 * l2_val * (beta - 1.0) ** 2
            grad_beta = float(
                inv_n * np.sum((pred - onehot) * logits) + l2_val * (beta - 1.0)
            )
            return nll + reg, np.array([grad_beta], dtype=np.float64)

        result = optimize.minimize(
            loss_and_grad,
            np.array([1.0], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            bounds=[_SCALE_BOUNDS],
        )
        beta_hat = float(result.x[0])
        bias_hat = np.zeros(n_classes, dtype=np.float64)
    else:

        def loss_and_grad_bcts(
            theta: _typing.FloatArray,
        ) -> tuple[float, _typing.FloatArray]:
            beta = float(theta[0])
            b = theta[1:]
            scaled = beta * logits + b[np.newaxis, :]
            pred = _softmax_logits(scaled)
            lse = special.logsumexp(scaled, axis=1)
            nll = float(np.mean(lse - scaled[np.arange(n_rows), codes]))
            reg = 0.5 * l2_val * ((beta - 1.0) ** 2 + float(np.sum(b**2)))
            diff = pred - onehot
            grad_beta = float(
                inv_n * np.sum(diff * logits) + l2_val * (beta - 1.0)
            )
            grad_b = inv_n * np.sum(diff, axis=0) + l2_val * b
            return nll + reg, np.concatenate(([grad_beta], grad_b))

        init = np.zeros(n_classes + 1, dtype=np.float64)
        init[0] = 1.0
        bounds = [_SCALE_BOUNDS, *([_BIAS_BOUNDS] * n_classes)]
        result = optimize.minimize(
            loss_and_grad_bcts,
            init,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
        )
        beta_hat = float(result.x[0])
        raw_bias = np.asarray(result.x[1:], dtype=np.float64)
        bias_hat = np.asarray(raw_bias - np.mean(raw_bias), dtype=np.float64)

    cal = TemperatureScaling(
        temperature=1.0 / beta_hat,
        bias=bias_hat,
        floor=float(floor),
        nll_before=nll_before,
        nll_after=0.0,
        converged=bool(result.success),
    )
    nll_after = _mean_log_loss(cal.transform(probs), codes, floor)
    return dataclasses.replace(cal, nll_after=nll_after)


@dataclasses.dataclass(frozen=True)
class VectorScaling:
    """Fitted diagonal vector scaling probability transform.

    Attributes:
        scale: Positive per-class logit multipliers, shape ``(K,)``.
        bias: Per-class additive logit bias, zero-centered, shape ``(K,)``.
        floor: Probability floor used before taking logarithms.
        nll_before: Mean log loss (nats) before recalibration.
        nll_after: Mean log loss (nats) after recalibration.
        converged: Whether ``L-BFGS-B`` converged.
    """

    scale: _typing.FloatArray
    bias: _typing.FloatArray
    floor: float
    nll_before: float
    nll_after: float
    converged: bool

    def transform(self, probabilities: npt.ArrayLike) -> _typing.FloatArray:
        """Applies diagonal vector scaling to probabilities of shape ``(n, K)``.

        Args:
            probabilities: Non-negative class probabilities, shape ``(n, K)``.

        Returns:
            Recalibrated row-normalized probabilities, shape ``(n, K)``,
            dtype ``float64``.

        Raises:
            ValueError: If class count mismatches or entries are invalid.
        """
        probs = _calibration.check_probabilities(probabilities)
        n_classes = probs.shape[1]
        if n_classes != self.scale.size:
            raise ValueError(
                f"expected {self.scale.size} classes, got {n_classes}"
            )
        if n_classes == 1:
            return np.ones((probs.shape[0], 1), dtype=np.float64)
        logits = (
            np.log(np.maximum(probs, float(self.floor)))
            * self.scale[np.newaxis, :]
            + self.bias[np.newaxis, :]
        )
        return _softmax_logits(logits)


def vector_scale(
    probabilities: npt.ArrayLike,
    y: npt.ArrayLike,  # noqa: GS030 - y matches scikit-learn naming.
    classes: npt.ArrayLike | None = None,
    *,
    l2: float = 0.0,
    floor: float = _DEFAULT_FLOOR,
) -> VectorScaling:
    """Fits per-class scale and bias parameters by convex cross-entropy.

    Minimizes the cross-entropy of ``softmax(a * log(max(p, floor)) + b)``
    with per-class scales ``a > 0`` and biases ``b``, using exact analytic
    gradients under ``L-BFGS-B``.

    Args:
        probabilities: Predicted probabilities, shape ``(n, K)``.
        y: True labels (or integer class codes if ``classes`` is ``None``),
            shape ``(n,)``.
        classes: Labels of the ``K`` columns, or ``None`` for integer codes
            in ``[0, K)``.
        l2: Non-negative L2 penalty weight around ``a = 1`` and ``b = 0``.
        floor: Probability floor before taking logarithms, in ``(0, 1)``.

    Returns:
        Fitted :class:`VectorScaling` transform.

    Raises:
        ValueError: If ``l2`` or inputs are invalid.
    """
    logits, codes, probs, l2_val = _check_logits_inputs(
        probabilities, y, classes, l2=l2, floor=floor
    )
    n_rows, n_classes = logits.shape
    nll_before = _mean_log_loss(probs, codes, floor)
    if n_classes == 1:
        return VectorScaling(
            scale=np.ones(1, dtype=np.float64),
            bias=np.zeros(1, dtype=np.float64),
            floor=float(floor),
            nll_before=nll_before,
            nll_after=nll_before,
            converged=True,
        )

    onehot = np.zeros_like(logits)
    onehot[np.arange(n_rows), codes] = 1.0
    inv_n = 1.0 / float(n_rows)

    def loss_and_grad(
        theta: _typing.FloatArray,
    ) -> tuple[float, _typing.FloatArray]:
        scale = theta[:n_classes]
        b = theta[n_classes:]
        scaled = logits * scale[np.newaxis, :] + b[np.newaxis, :]
        pred = _softmax_logits(scaled)
        lse = special.logsumexp(scaled, axis=1)
        nll = float(np.mean(lse - scaled[np.arange(n_rows), codes]))
        reg = 0.5 * l2_val * float(np.sum((scale - 1.0) ** 2) + np.sum(b**2))
        diff = pred - onehot
        grad_scale = inv_n * np.sum(diff * logits, axis=0) + l2_val * (
            scale - 1.0
        )
        grad_b = inv_n * np.sum(diff, axis=0) + l2_val * b
        return nll + reg, np.concatenate((grad_scale, grad_b))

    init = np.zeros(2 * n_classes, dtype=np.float64)
    init[:n_classes] = 1.0
    bounds = [*([_SCALE_BOUNDS] * n_classes), *([_BIAS_BOUNDS] * n_classes)]
    result = optimize.minimize(
        loss_and_grad,
        init,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
    )
    scale_hat = np.asarray(result.x[:n_classes], dtype=np.float64)
    raw_bias = np.asarray(result.x[n_classes:], dtype=np.float64)
    bias_hat = np.asarray(raw_bias - np.mean(raw_bias), dtype=np.float64)
    cal = VectorScaling(
        scale=scale_hat,
        bias=bias_hat,
        floor=float(floor),
        nll_before=nll_before,
        nll_after=0.0,
        converged=bool(result.success),
    )
    nll_after = _mean_log_loss(cal.transform(probs), codes, floor)
    return dataclasses.replace(cal, nll_after=nll_after)


def _check_conformal_args(method: str, randomized: bool) -> None:
    """Validates shared conformal score and set options."""
    if not isinstance(method, str) or method not in CONFORMAL_METHODS:
        raise ValueError(
            f"conformal method must be one of {CONFORMAL_METHODS}: {method=}"
        )
    if not isinstance(randomized, bool):
        raise ValueError(f"randomized must be a bool: {randomized=}")


def _resolve_rng(
    random_state: int | np.random.Generator | None,
) -> np.random.Generator:
    """Resolves a seed or Generator without reading global RNG state."""
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(_calibration.check_random_state(random_state))


def conformal_scores(
    probabilities: npt.ArrayLike,
    y: npt.ArrayLike,  # noqa: GS030 - y matches scikit-learn naming.
    classes: npt.ArrayLike | None = None,
    *,
    method: str = "aps",
    randomized: bool = True,
    random_state: int | np.random.Generator | None = None,
) -> _typing.FloatArray:
    """Computes split-conformal nonconformity scores on calibration rows.

    With ``method="lac"``, the score is ``1 - p(y | x)``. With
    ``method="aps"``, classes are ordered stably by decreasing probability:
    ``randomized=True`` yields ``before(y) + U * p(y)`` with
    ``U ~ Uniform(0, 1)``, and ``randomized=False`` yields
    ``before(y) + p(y)``.

    Args:
        probabilities: Predicted class probabilities, shape ``(n, K)``.
        y: True labels (or integer class codes if ``classes`` is ``None``),
            shape ``(n,)``.
        classes: Labels of the ``K`` columns, or ``None`` for codes.
        method: One of :data:`CONFORMAL_METHODS` (``"lac"`` or ``"aps"``).
        randomized: Whether APS randomizes boundary inclusion.
        random_state: Integer seed, ``Generator``, or ``None``.

    Returns:
        Nonconformity scores, shape ``(n,)``, dtype ``float64``.

    Raises:
        ValueError: If options, labels, or probabilities are invalid.
    """
    _check_conformal_args(method, randomized)
    _calibration.check_probabilities(probabilities)
    codes, probs = metrics._class_rows(  # noqa: SLF001 - package-internal validator.
        y, probabilities, classes, unseen="raise", floor=_DEFAULT_FLOOR
    )
    n_rows = probs.shape[0]
    rows = np.arange(n_rows)
    if method == "lac":
        return np.asarray(1.0 - probs[rows, codes], dtype=np.float64)

    order = np.argsort(-probs, axis=1, kind="stable")
    ordered_probs = np.take_along_axis(probs, order, axis=1)
    cumsum = np.cumsum(ordered_probs, axis=1)
    before = cumsum - ordered_probs
    true_pos = np.argmax(order == codes[:, np.newaxis], axis=1)
    true_before = before[rows, true_pos]
    true_p = probs[rows, codes]
    if not randomized:
        return np.asarray(true_before + true_p, dtype=np.float64)
    draws = _resolve_rng(random_state).uniform(0.0, 1.0, size=n_rows)
    return np.asarray(true_before + draws * true_p, dtype=np.float64)


def conformal_threshold(
    scores: npt.ArrayLike, coverage: float = base.DEFAULT_COVERAGE
) -> float:
    """Computes the finite-sample split-conformal quantile threshold.

    Takes the ``ceil((n + 1) * coverage)``-th smallest calibration score
    when ``<= n``, guaranteeing marginal coverage ``>= coverage`` on
    exchangeable data; returns ``inf`` when ``ceil((n + 1) * coverage) > n``.

    Args:
        scores: 1-D calibration nonconformity scores, shape ``(n,)``.
        coverage: Target marginal coverage in ``(0, 1)``.

    Returns:
        Conformal cutoff ``q_hat``.

    Raises:
        ValueError: If ``scores`` is empty, not 1-D or non-finite, or if
            ``coverage`` is outside ``(0, 1)``.
    """
    level = _inputs.check_coverage(coverage, name="coverage")
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"scores must be a non-empty 1-D array, got shape {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("scores must hold finite values")
    n_cal = arr.size
    rank = math.ceil((n_cal + 1) * level)
    if rank > n_cal:
        return float("inf")
    return float(np.sort(arr)[rank - 1])


def _weighted_conformal_thresholds(
    scores: _typing.FloatArray,
    sample_weights: _typing.FloatArray,
    candidate_weights: _typing.FloatArray,
    coverage: float,
) -> _typing.FloatArray:
    """Per-class weighted split-conformal quantile cutoffs under label shift."""
    level = _inputs.check_coverage(coverage, name="coverage")
    arr = np.asarray(scores, dtype=np.float64)
    w_cal = np.asarray(sample_weights, dtype=np.float64)
    w_cand = np.asarray(candidate_weights, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or w_cal.shape != arr.shape:
        raise ValueError(
            "scores and sample_weights must be matching 1-D arrays"
        )
    order = np.argsort(arr, kind="mergesort")
    sorted_scores = arr[order]
    cum_w = np.cumsum(w_cal[order])
    total_w = float(cum_w[-1])
    if total_w <= 0.0:
        return np.where(w_cand > 0.0, float("inf"), float("-inf"))
    cutoffs = np.empty(w_cand.size, dtype=np.float64)
    for k, w_k in enumerate(w_cand):
        need = level * (total_w + float(w_k))
        if need > total_w:
            cutoffs[k] = float("inf")
        else:
            pos = int(np.searchsorted(cum_w, need, side="left"))
            pos = min(pos, sorted_scores.size - 1)
            cutoffs[k] = float(sorted_scores[pos])
    return cutoffs


def conformal_set(
    probabilities: npt.ArrayLike,
    threshold: float | npt.ArrayLike,
    *,
    method: str = "aps",
    randomized: bool = True,
    random_state: int | np.random.Generator | None = None,
    allow_empty: bool = True,
) -> _typing.BoolArray:
    """Forms split-conformal prediction sets below ``threshold``.

    With ``method="aps"`` and ``randomized=True``, class ``k`` enters if
    ``before(k) + U * p(k) <= threshold``, preserving exact equivalence
    with :func:`conformal_scores`. With ``randomized=False``, class ``k``
    enters if ``before(k) < threshold`` or
    ``before(k) + p(k) <= threshold``, guaranteeing inclusion whenever the
    corresponding calibration score does not exceed ``threshold``.

    Args:
        probabilities: Predicted class probabilities, shape ``(n, K)``.
        threshold: Conformal cutoff from :func:`conformal_threshold`, either
            a scalar float or a per-class array of shape ``(K,)``.
        method: One of :data:`CONFORMAL_METHODS` (``"lac"`` or ``"aps"``).
        randomized: Whether APS randomizes boundary inclusion.
        random_state: Integer seed, ``Generator``, or ``None``.
        allow_empty: Whether to allow empty sets when ``threshold`` excludes
            every class; if ``False``, adds each empty row's top class.

    Returns:
        Boolean membership mask, shape ``(n, K)``.

    Raises:
        ValueError: If options, ``threshold``, or ``probabilities`` are
            invalid.
    """
    _check_conformal_args(method, randomized)
    if not isinstance(allow_empty, bool):
        raise ValueError(f"allow_empty must be a bool: {allow_empty=}")
    probs = _calibration.check_probabilities(probabilities)
    n_rows, n_classes = probs.shape
    raw_threshold = np.asarray(threshold)
    cutoff: float | _typing.FloatArray
    if raw_threshold.ndim == 0:
        scalar = (
            threshold.item() if isinstance(threshold, np.ndarray) else threshold
        )
        if (
            isinstance(scalar, bool | np.bool_)
            or raw_threshold.dtype == bool
            or not isinstance(scalar, numbers.Real)
            or np.isnan(float(raw_threshold))
        ):
            raise ValueError(
                f"threshold must be a non-NaN real number: {threshold=}"
            )
        cutoff = float(raw_threshold)
        if math.isinf(cutoff) and cutoff > 0.0:
            return np.ones((n_rows, n_classes), dtype=bool)
    elif raw_threshold.ndim == 1 and raw_threshold.size == n_classes:
        if raw_threshold.dtype == bool:
            raise ValueError("threshold must contain numbers, not booleans")
        arr = np.asarray(raw_threshold, dtype=np.float64)
        if np.isnan(arr).any():
            raise ValueError("threshold array must not contain NaN")
        if np.isposinf(arr).all():
            return np.ones((n_rows, n_classes), dtype=bool)
        cutoff = arr[np.newaxis, :]
    else:
        raise ValueError(
            "threshold must be a scalar or 1-D array matching "
            f"{n_classes} classes, got shape {raw_threshold.shape}"
        )

    if method == "lac":
        mask = (1.0 - probs) <= cutoff
    else:
        order = np.argsort(-probs, axis=1, kind="stable")
        ordered_probs = np.take_along_axis(probs, order, axis=1)
        before = np.cumsum(ordered_probs, axis=1) - ordered_probs
        original_before = np.empty_like(before)
        np.put_along_axis(original_before, order, before, axis=1)
        if randomized:
            draws = _resolve_rng(random_state).uniform(
                0.0, 1.0, size=(n_rows, 1)
            )
            mask = (original_before + draws * probs) <= cutoff
        else:
            mask = (original_before < cutoff) | (
                (original_before + probs) <= cutoff
            )

    if not allow_empty:
        empty = ~mask.any(axis=1)
        if empty.any():
            mask[empty, np.argmax(probs[empty], axis=1)] = True
    return np.asarray(mask, dtype=bool)


def _final_step(model: Any) -> Any:
    """Returns the inner estimator at the end of any pipeline."""
    end = model
    while hasattr(end, "steps"):
        end = end.steps[-1][1]
    return end


class CalibratedClassifier(
    sklearn_base.ClassifierMixin, base.BaseDensityRegressor
):
    """Post-fit calibration, label-shift adaptation and split-conformal sets.

    Wraps any classifier (a :class:`~lazy.models.lazy_model.LazyClassifier`,
    backend estimator, :class:`~lazy.models.ensemble.LazyEnsembleModel`,
    :class:`~lazy.pipeline.LazyPipeline`, or scikit-learn classifier),
    calibrates its probabilities on labeled holdout rows without refitting
    (:meth:`calibrate`), optionally estimates target class priors on
    unlabeled deployment features (:meth:`adapt`), and overrides
    :meth:`predict_set` with finite-sample split-conformal sets.

    Typical usage example::

        model = CalibratedClassifier(classifier).fit(X_train, y_train)
        model.calibrate(X_cal, y_cal).adapt(X_target)
        sets = model.predict_set(X_test, coverage=0.95)

    Args:
        estimator: Unfitted (or cloned) classifier with ``predict_proba``.
        method: Recalibration transform fit by :meth:`calibrate`:
            ``"temperature"``, ``"bcts"`` (default), ``"vector"``, or
            ``None`` (keep probabilities as predicted).
        conformal: Nonconformity score used to build conformal prediction
            sets: ``"lac"``, ``"aps"`` (default), or ``None`` (fall back to
            model credible sets).
        randomized: Whether ``conformal="aps"`` uses randomized boundary
            draws for exact marginal coverage.
        allow_empty: Whether :meth:`predict_set` may return empty sets; if
            ``False``, empty rows receive their most probable class.
        class_prior: Optional fixed target prior applied before
            :meth:`adapt` is called (``"context"``, ``"uniform"``, mapping,
            or weight vector). Any wrapped estimator must keep
            ``class_prior="context"`` so recalibration precedes prior
            reweighting.
        l2: Non-negative L2 penalty for ``temperature``/``bcts``/``vector``
            fitting.
        dirichlet_alpha: Default non-negative Dirichlet pseudo-count used
            by :meth:`adapt` to shrink estimates toward ``source_prior``.
        random_state: Seed controlling reproducible randomized APS draws
            in :meth:`calibrate` and :meth:`predict_set`, or ``None``.

    Attributes:
        estimator_: The fitted wrapped classifier.
        calibrator_: The fitted :class:`TemperatureScaling` or
            :class:`VectorScaling` transform, or ``None``.
        cal_source_prior_: Mean calibrated probability on the calibration
            set, shape ``(n_classes_,)``, or ``None``.
        conformal_scores_: Calibration nonconformity scores, shape
            ``(n_cal,)``, or ``None``.
        label_shift_: Result of the most recent :meth:`adapt` call, or
            ``None``.
    """

    _numeric_features: ClassVar[bool] = False
    y_grid: grid_lib.GridLike = None

    def __init__(  # noqa: D107 - parameters documented on the class.
        self,
        estimator: Any = None,
        *,
        method: CalibrationMethod | None = "bcts",
        conformal: ConformalMethod | None = "aps",
        randomized: bool = True,
        allow_empty: bool = True,
        class_prior: Any = "context",
        l2: float = 0.0,
        dirichlet_alpha: float = 0.0,
        random_state: int | None = None,
    ):
        self.estimator = estimator
        self.method = method
        self.conformal = conformal
        self.randomized = randomized
        self.allow_empty = allow_empty
        self.class_prior = class_prior
        self.l2 = l2
        self.dirichlet_alpha = dirichlet_alpha
        self.random_state = random_state

    def __sklearn_tags__(self) -> sklearn_base.Tags:
        """scikit-learn's tags: a classifier accepting NaN features."""
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        tags.classifier_tags = sklearn_base.ClassifierTags()
        tags.regressor_tags = None
        return tags

    def _requested_task(self) -> str:
        """Always classifies."""
        return "classification"

    def _takes_task(self) -> bool:
        """Fixed to classification."""
        return False

    def _has_class_head(self) -> bool:
        """Always classifies."""
        return True

    def score(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: Any,
        y: Any,
        y_grid: grid_lib.GridLike = None,
        *,
        unseen: metrics.Unseen = "raise",
    ) -> float:
        """Minus the class CDE loss, matching :class:`~lazy.LazyClassifier`.

        Args:
            X: Features, shape ``(n_samples, n_features)``.
            y: True labels, shape ``(n_samples,)``.
            y_grid: Must be ``None``.
            unseen: Handling of unseen labels, one of
                :data:`lazy.metrics.UNSEEN`.

        Returns:
            Minus :func:`lazy.metrics.class_cde_loss`; higher is better.
        """
        return base.BaseDensityRegressor.score(
            self, X, y, y_grid, unseen=unseen
        )

    def _fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        del X, y
        raise TypeError("CalibratedClassifier only fits classification tasks")

    def _predict_pdf(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        del X, grid
        raise TypeError("CalibratedClassifier does not predict continuous PDFs")

    def _validate_params(self) -> None:
        """Validates constructor options."""
        if self.method is not None and (
            not isinstance(self.method, str)
            or self.method not in CALIBRATION_METHODS
        ):
            raise ValueError(
                f"method must be None or one of {CALIBRATION_METHODS}: "
                f"{self.method=}"
            )
        if self.conformal is not None and (
            not isinstance(self.conformal, str)
            or self.conformal not in CONFORMAL_METHODS
        ):
            raise ValueError(
                f"conformal must be None or one of {CONFORMAL_METHODS}: "
                f"{self.conformal=}"
            )
        if not isinstance(self.randomized, bool):
            raise ValueError(f"randomized must be a bool: {self.randomized=}")
        if not isinstance(self.allow_empty, bool):
            raise ValueError(f"allow_empty must be a bool: {self.allow_empty=}")
        _calibration.check_class_prior_spec(self.class_prior)
        _calibration.check_nonnegative_real(self.l2, name="l2")
        _calibration.check_nonnegative_real(
            self.dirichlet_alpha, name="dirichlet_alpha"
        )
        _calibration.check_random_state(self.random_state)

    def _fit_classes(self, X: pd.DataFrame, y: _typing.IntArray) -> None:
        """Clones, checks, and fits ``self.estimator`` on encoded classes."""
        self._validate_params()
        if self.estimator is None:
            raise ValueError("estimator must be provided before fitting")
        inner = sklearn_base.clone(self.estimator)
        if not hasattr(inner, "predict_proba"):
            raise TypeError(
                f"{type(inner).__name__} has no predict_proba method"
            )
        end = _final_step(inner)
        if hasattr(end, "get_params"):
            end_params = end.get_params(deep=False)
            if "task" in end_params:
                if end_params["task"] == "regression":
                    raise ValueError(
                        "estimator has task='regression', which cannot be "
                        "calibrated as a classifier"
                    )
                if end_params["task"] == "auto":
                    end.set_params(task="classification")
            if (
                isinstance(end, base.BaseDensityRegressor)
                and "class_prior" in end_params
                and not _calibration.is_context_prior(end_params["class_prior"])
            ):
                raise ValueError(
                    "wrapped estimator must keep class_prior='context' so "
                    "calibration precedes prior reweighting; set class_prior "
                    "on CalibratedClassifier instead"
                )
        features: Any = X if "feature_names_in_" in vars(self) else X.to_numpy()
        y_cat = pd.Categorical.from_codes(
            y,
            categories=pd.Index(self.classes_),
            ordered=self.ordered_,
        )
        inner.fit(features, y_cat)
        self.estimator_ = inner
        self.calibrator_: TemperatureScaling | VectorScaling | None = None
        self.conformal_scores_: _typing.FloatArray | None = None
        self.conformal_proba_: _typing.FloatArray | None = None
        self.conformal_codes_: _typing.IntArray | None = None
        self.conformal_weights_: _typing.FloatArray | None = None
        self.cal_source_prior_: _typing.FloatArray | None = None
        self.label_shift_: LabelShiftResult | None = None
        self._refresh_provenance()

    @classmethod
    def from_fitted(
        cls,
        estimator: Any,
        *,
        method: CalibrationMethod | None = "bcts",
        conformal: ConformalMethod | None = "aps",
        randomized: bool = True,
        allow_empty: bool = True,
        class_prior: Any = "context",
        l2: float = 0.0,
        dirichlet_alpha: float = 0.0,
        random_state: int | None = None,
    ) -> CalibratedClassifier:
        """Wraps an already-fitted classifier without refitting its context.

        Args:
            estimator: A fitted classifier exposing ``classes_`` and
                ``predict_proba``. Must not already apply a non-``"context"``
                ``class_prior``.
            method: Recalibration transform for :meth:`calibrate`.
            conformal: Nonconformity score for :meth:`predict_set`.
            randomized: Whether APS randomizes boundary inclusion.
            allow_empty: Whether :meth:`predict_set` may emit empty sets.
            class_prior: Target prior (requires ``estimator`` to record
                ``context_prior_`` unless ``"context"``).
            l2: Non-negative L2 penalty weight.
            dirichlet_alpha: Default Dirichlet pseudo-count for :meth:`adapt`.
            random_state: Seed for reproducible APS boundary draws.

        Returns:
            Fitted :class:`CalibratedClassifier` ready for :meth:`calibrate`,
            :meth:`adapt`, and prediction.

        Raises:
            sklearn.exceptions.NotFittedError: If ``estimator`` is unfitted.
            TypeError: If ``estimator`` is not a classifier.
            ValueError: If options are invalid, ``estimator`` already sets
                a custom ``class_prior``, or ``class_prior`` lacks a recorded
                ``context_prior_``.
        """
        validation.check_is_fitted(estimator)
        end = _final_step(estimator)
        if hasattr(end, "_classifies"):
            if not end._classifies():  # noqa: SLF001 - package-internal check.
                raise TypeError("estimator must be a fitted classifier")
        elif hasattr(estimator, "_classifies"):
            if not estimator._classifies():  # noqa: SLF001 - package-internal check.
                raise TypeError("estimator must be a fitted classifier")
        elif not sklearn_base.is_classifier(end):
            raise TypeError("estimator must be a fitted classifier")
        classes = getattr(estimator, "classes_", getattr(end, "classes_", None))
        if classes is None or not hasattr(estimator, "predict_proba"):
            raise TypeError(
                f"{type(estimator).__name__} must expose classes_ and "
                "predict_proba"
            )
        if (
            (
                isinstance(end, base.BaseDensityRegressor)
                and not _calibration.is_context_prior(
                    getattr(end, "class_prior", "context")
                )
            )
            or getattr(estimator, "class_prior_weights_", None) is not None
            or getattr(end, "class_prior_weights_", None) is not None
        ):
            raise ValueError(
                "wrapped estimator already has a non-'context' class_prior; "
                "fit it with class_prior='context' before wrapping"
            )
        wrapper = cls(
            estimator,
            method=method,
            conformal=conformal,
            randomized=randomized,
            allow_empty=allow_empty,
            class_prior=class_prior,
            l2=l2,
            dirichlet_alpha=dirichlet_alpha,
            random_state=random_state,
        )
        wrapper._validate_params()
        wrapper.task_ = "classification"
        wrapper.classes_ = np.asarray(classes)
        wrapper.n_classes_ = int(wrapper.classes_.size)
        wrapper.ordered_ = bool(
            getattr(estimator, "ordered_", getattr(end, "ordered_", False))
        )
        if not hasattr(estimator, "n_features_in_"):
            raise ValueError(
                f"{type(estimator).__name__} must expose n_features_in_"
            )
        n_features = int(estimator.n_features_in_)
        wrapper.n_features_in_ = n_features
        if hasattr(estimator, "feature_names_in_"):
            wrapper.feature_names_in_ = np.asarray(
                estimator.feature_names_in_, dtype=object
            )
        raw_cat_mask = getattr(estimator, "is_categorical_", None)
        raw_categories = getattr(estimator, "categories_", None)
        if (
            raw_cat_mask is not None
            and raw_categories is not None
            and len(raw_cat_mask) == n_features
            and len(raw_categories) == n_features
        ):
            wrapper.is_categorical_ = np.asarray(raw_cat_mask, dtype=bool)
            wrapper.categories_ = list(raw_categories)
        else:
            wrapper.is_categorical_ = np.zeros(n_features, dtype=bool)
            wrapper.categories_ = [None] * n_features
        recorded_prior = getattr(
            estimator, "context_prior_", getattr(end, "context_prior_", None)
        )
        if recorded_prior is not None:
            ctx_prior = np.asarray(recorded_prior, dtype=np.float64)
            wrapper.context_prior_ = ctx_prior
            wrapper.class_prior_weights_ = (
                None
                if _calibration.is_context_prior(class_prior)
                else _calibration.prior_weights(
                    ctx_prior, class_prior, wrapper.classes_
                )
            )
        else:
            if not _calibration.is_context_prior(class_prior):
                raise ValueError(
                    f"{type(estimator).__name__} has no recorded "
                    "context_prior_; use class_prior='context' with "
                    "from_fitted or fit via CalibratedClassifier"
                )
            wrapper.class_prior_weights_ = None
        wrapper.estimator_ = estimator
        wrapper.calibrator_ = None
        wrapper.conformal_scores_ = None
        wrapper.conformal_proba_ = None
        wrapper.conformal_codes_ = None
        wrapper.conformal_weights_ = None
        wrapper.cal_source_prior_ = None
        wrapper.label_shift_ = None
        wrapper.is_fitted_ = True
        wrapper._refresh_provenance()
        return wrapper

    def _rng_for(
        self, tag: int, random_state: Any = None
    ) -> np.random.Generator:
        """Creates an independent RNG stream from explicit or fit-time seed."""
        if random_state is not None:
            return _resolve_rng(random_state)
        if self.random_state is None:
            return np.random.default_rng()
        seq = np.random.SeedSequence([int(self.random_state), tag])
        return np.random.default_rng(seq)

    def _raw_proba(self, frame: pd.DataFrame) -> _typing.FloatArray:
        """Evaluates the underlying estimator's uncalibrated probabilities."""
        if self.n_classes_ == 1:
            return np.ones((len(frame), 1), dtype=np.float64)
        features: Any = (
            frame if "feature_names_in_" in vars(self) else frame.to_numpy()
        )
        raw = np.asarray(
            self.estimator_.predict_proba(features), dtype=np.float64
        )
        expected = (len(frame), self.n_classes_)
        if raw.shape != expected:
            raise RuntimeError(
                f"{type(self.estimator_).__name__} returned shape "
                f"{raw.shape}, expected {expected}"
            )
        inner_classes = getattr(self.estimator_, "classes_", None)
        if inner_classes is not None and not np.array_equal(
            inner_classes, self.classes_
        ):
            index = pd.Index(inner_classes, dtype=object).get_indexer(
                pd.Index(self.classes_, dtype=object)
            )
            if (index < 0).any():
                missing = list(self.classes_[index < 0])
                raise RuntimeError(
                    f"{type(self.estimator_).__name__} omitted classes "
                    f"{missing} from classes_={list(inner_classes)}"
                )
            raw = raw[:, index]
        return _calibration.check_probabilities(raw)

    def _calibrated_proba(self, frame: pd.DataFrame) -> _typing.FloatArray:
        """Applies recalibrator (without ``class_prior_weights_``) to rows."""
        raw = self._raw_proba(frame)
        calibrator = getattr(self, "calibrator_", None)
        if calibrator is None or self.n_classes_ == 1:
            return raw
        return calibrator.transform(raw)

    def _predict_class_proba(self, X: pd.DataFrame) -> _typing.FloatArray:
        """Returns calibrated probabilities before Bayes prior reweighting."""
        return self._calibrated_proba(X)

    def calibrate(
        self,
        X: Any,  # noqa: GS030 - scikit-learn naming.
        y: Any,  # noqa: GS030 - scikit-learn naming.
        *,
        X_conformal: Any = None,
        y_conformal: Any = None,
    ) -> CalibratedClassifier:
        """Fits probability recalibration and conformal scores on heldout rows.

        Args:
            X: Labeled holdout features, shape ``(n_cal, n_features)``.
            y: True holdout labels, shape ``(n_cal,)``.
            X_conformal: Optional separate features for conformal quantiles.
            y_conformal: Optional separate labels for conformal quantiles.

        Returns:
            ``self`` after recording ``calibrator_``, ``cal_source_prior_``,
            and ``conformal_scores_``.

        Raises:
            sklearn.exceptions.NotFittedError: If ``self`` is not fitted.
            ValueError: If only one of ``X_conformal``/``y_conformal`` is
                passed, or inputs/options are invalid.
        """
        validation.check_is_fitted(self)
        self._validate_params()
        if (X_conformal is None) != (y_conformal is None):
            raise ValueError(
                "pass both X_conformal and y_conformal, or neither"
            )
        frame = self._check_features(X)
        raw = self._raw_proba(frame)
        metrics._class_rows(y, raw, self.classes_, unseen="raise")  # noqa: SLF001 - package-internal validator.

        calibrator: TemperatureScaling | VectorScaling | None
        if self.method is None:
            calibrator = None
        elif self.method == "temperature":
            calibrator = temperature_scale(
                raw, y, self.classes_, bias=False, l2=self.l2
            )
        elif self.method == "bcts":
            calibrator = temperature_scale(
                raw, y, self.classes_, bias=True, l2=self.l2
            )
        else:
            calibrator = vector_scale(raw, y, self.classes_, l2=self.l2)
        self.calibrator_ = calibrator

        cal_proba = (
            raw
            if calibrator is None or self.n_classes_ == 1
            else calibrator.transform(raw)
        )
        cal_source = np.mean(cal_proba, axis=0)
        cal_source = np.asarray(cal_source / cal_source.sum(), dtype=np.float64)
        self.cal_source_prior_ = cal_source
        self.label_shift_ = None
        self.conformal_weights_ = None
        if _calibration.is_context_prior(self.class_prior):
            self.class_prior_weights_ = None
        else:
            if calibrator is None and hasattr(self, "context_prior_"):
                denom_prior = self.context_prior_
            else:
                floored = np.maximum(cal_source, _DEFAULT_FLOOR)
                denom_prior = np.asarray(
                    floored / floored.sum(), dtype=np.float64
                )
            self.class_prior_weights_ = _calibration.prior_weights(
                denom_prior, self.class_prior, self.classes_
            )

        if self.conformal is None:
            self.conformal_scores_ = None
            self.conformal_proba_ = None
            self.conformal_codes_ = None
        else:
            if X_conformal is not None:
                conf_frame = self._check_features(X_conformal)
                conf_cal_proba = self._calibrated_proba(conf_frame)
                conf_y = y_conformal
            else:
                conf_cal_proba = cal_proba
                conf_y = y
            conf_codes, _ = metrics._class_rows(  # noqa: SLF001 - package-internal validator.
                conf_y, conf_cal_proba, self.classes_, unseen="raise"
            )
            self.conformal_proba_ = conf_cal_proba
            self.conformal_codes_ = conf_codes
            weights = getattr(self, "class_prior_weights_", None)
            conf_probs = (
                conf_cal_proba
                if (weights is None or self.n_classes_ <= 1)
                else _calibration.reweight_prior(conf_cal_proba, weights)
            )
            self.conformal_scores_ = conformal_scores(
                conf_probs,
                conf_codes,
                method=self.conformal,
                randomized=self.randomized,
                random_state=self._rng_for(0),
            )
        self._refresh_provenance()
        return self

    def adapt(
        self,
        X: Any,  # noqa: GS030 - scikit-learn naming.
        *,
        source_prior: Any = None,
        dirichlet_alpha: float | None = None,
        max_iter: int = 500,
        tol: float = 1e-8,
    ) -> CalibratedClassifier:
        """Estimates target class prior on unlabeled ``X`` via MLLS EM.

        Stores fixed per-class Bayes weights in ``class_prior_weights_``
        and the estimation summary in ``label_shift_`` so all subsequent
        predictions are applied row by row and stay invariant to chunking.

        Args:
            X: Unlabeled target query features, shape
                ``(n_target, n_features)``.
            source_prior: Optional explicit source prior (1-D sequence or
                mapping over ``classes_``). Defaults to ``cal_source_prior_``
                if :meth:`calibrate` ran, else ``context_prior_``.
            dirichlet_alpha: Optional pseudo-count overriding
                ``self.dirichlet_alpha``.
            max_iter: Maximum EM iterations (>= 1).
            tol: Convergence tolerance on the L-infinity step size.

        Returns:
            ``self`` after storing ``label_shift_`` and updating
            ``class_prior_weights_``.

        Raises:
            sklearn.exceptions.NotFittedError: If ``self`` is not fitted.
            ValueError: If no source prior is available or inputs are invalid.
        """
        validation.check_is_fitted(self)
        self._validate_params()
        frame = self._check_features(X)
        cal_source = getattr(self, "cal_source_prior_", None)
        resolved_source: _typing.FloatArray
        if source_prior is not None:
            resolved_source = (
                _calibration.mapping_prior(source_prior, self.classes_)
                if isinstance(source_prior, Mapping)
                else _calibration.check_prior_vector(
                    source_prior, name="source_prior"
                )
            )
        elif cal_source is not None:
            resolved_source = cal_source
        elif hasattr(self, "context_prior_"):
            resolved_source = self.context_prior_
        else:
            raise ValueError(
                "pass source_prior or call calibrate() before adapt()"
            )
        alpha = (
            self.dirichlet_alpha if dirichlet_alpha is None else dirichlet_alpha
        )
        cal_proba = self._calibrated_proba(frame)
        result = estimate_label_shift(
            cal_proba,
            resolved_source,
            dirichlet_alpha=alpha,
            max_iter=max_iter,
            tol=tol,
        )
        self.label_shift_ = result
        self.class_prior_weights_ = result.weights
        conf_proba = getattr(self, "conformal_proba_", None)
        conf_codes = getattr(self, "conformal_codes_", None)
        if (
            self.conformal is not None
            and conf_proba is not None
            and conf_codes is not None
        ):
            self.conformal_weights_ = result.weights
            adapted_conf = (
                conf_proba
                if self.n_classes_ <= 1
                else _calibration.reweight_prior(conf_proba, result.weights)
            )
            self.conformal_scores_ = conformal_scores(
                adapted_conf,
                conf_codes,
                method=self.conformal,
                randomized=self.randomized,
                random_state=self._rng_for(0),
            )
        self._refresh_provenance()
        return self

    def predict_set(  # noqa: GS030 - scikit-learn naming.
        self,
        X: Any,
        coverage: float = base.DEFAULT_COVERAGE,
        *,
        random_state: int | np.random.Generator | None = None,
    ) -> _typing.BoolArray:
        """Predicts class sets, using split conformal quantiles when calibrated.

        When ``conformal`` is configured and :meth:`calibrate` has
        computed ``conformal_scores_``, computes the finite-sample threshold
        via :func:`conformal_threshold` and forms prediction sets via
        :func:`conformal_set`. Otherwise falls back to model credible sets.

        Args:
            X: Features, shape ``(n_samples, n_features)``.
            coverage: Target coverage in ``(0, 1)``.
            random_state: Optional RNG seed or ``Generator`` overriding
                ``self.random_state`` for randomized APS boundary draws.

        Returns:
            Boolean membership mask in column order ``classes_``, shape
            ``(n_samples, n_classes_)``.
        """
        validation.check_is_fitted(self)
        scores = getattr(self, "conformal_scores_", None)
        if self.conformal is None or scores is None:
            return super().predict_set(X, coverage=coverage)
        frame = self._check_features(X)
        probs = self._checked_class_proba(frame)
        conf_weights = getattr(self, "conformal_weights_", None)
        conf_codes = getattr(self, "conformal_codes_", None)
        cutoff: float | _typing.FloatArray
        if conf_weights is not None and conf_codes is not None:
            cutoff = _weighted_conformal_thresholds(
                scores, conf_weights[conf_codes], conf_weights, coverage
            )
        else:
            cutoff = conformal_threshold(scores, coverage=coverage)
        return conformal_set(
            probs,
            cutoff,
            method=self.conformal,
            randomized=self.randomized,
            random_state=self._rng_for(1, random_state),
            allow_empty=self.allow_empty,
        )

    def _refresh_provenance(self) -> None:
        """Records calibration, conformal and adaptation provenance."""
        self.provenance_ = {
            "estimator": getattr(self.estimator_, "provenance_", None),
            "calibration": {
                "method": self.method,
                "fitted": self.calibrator_ is not None,
                "conformal": self.conformal,
                "randomized": self.randomized,
                "allow_empty": self.allow_empty,
                "class_prior": self.class_prior,
                "adapted": self.label_shift_ is not None,
            },
        }
