# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Shared validation and Bayes-rule prior helpers for classification.

Kept free of :mod:`lazy.base` imports so :mod:`lazy.base`,
:mod:`lazy.models._ensemble`, and :mod:`lazy.calibration` share one prior
contract without circular imports.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import numbers
from typing import Any

import numpy as np
import numpy.typing as npt

from lazy import _typing

__all__ = [
    "check_class_prior_spec",
    "check_nonnegative_real",
    "check_prior_vector",
    "check_probabilities",
    "check_random_state",
    "is_context_prior",
    "is_real_number",
    "mapping_prior",
    "prior_weights",
    "reweight_prior",
]


def is_context_prior(prior: Any) -> bool:
    """Whether ``prior`` selects the unmodified training context prior."""
    return isinstance(prior, str) and prior == "context"


def is_real_number(value: Any) -> bool:
    """Whether ``value`` is a finite real scalar and not a boolean."""
    return (
        not isinstance(value, bool | np.bool_)
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
    )


def check_nonnegative_real(value: Any, *, name: str) -> float:
    """Validates a finite non-negative scalar float (excluding booleans).

    Args:
        value: Candidate scalar.
        name: Parameter name for error messages.

    Returns:
        Value as ``float``.

    Raises:
        ValueError: If ``value`` is boolean, non-numeric, non-finite, or
            negative.
    """
    if not is_real_number(value) or float(value) < 0.0:
        raise ValueError(
            f"{name} must be a finite non-negative number: {value=}"
        )
    return float(value)


def check_random_state(random_state: Any) -> int | None:
    """Validates an optional integer seed.

    Args:
        random_state: ``None`` or an integer seed.

    Returns:
        ``None`` or a plain Python ``int``.

    Raises:
        ValueError: If ``random_state`` is not ``None`` or an integer.
    """
    if random_state is None:
        return None
    if isinstance(random_state, bool) or not isinstance(
        random_state, numbers.Integral
    ):
        raise ValueError(
            f"random_state must be an int or None: {random_state=}"
        )
    return int(random_state)


def check_prior_vector(
    prior: Any, *, name: str, strictly_positive: bool = False
) -> _typing.FloatArray:
    """Validates and normalizes a 1-D probability or prior vector.

    Args:
        prior: 1-D sequence or array of weights, shape ``(K,)``.
        name: Parameter name for error messages.
        strictly_positive: If ``True``, reject zero entries.

    Returns:
        Normalized ``float64`` vector summing to 1, shape ``(K,)``.

    Raises:
        ValueError: If malformed, empty, non-1D, negative, non-finite, or
            zero-sum.
    """
    if isinstance(prior, str | bytes | bytearray | Mapping):
        raise ValueError(
            f"{name} must be a 1-D sequence of numbers, got {type(prior)}"
        )
    try:
        arr = np.asarray(prior, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name} must be a 1-D numeric sequence: {prior!r}"
        ) from None
    raw = np.asarray(prior)
    if raw.dtype == bool:
        raise ValueError(f"{name} must hold numbers, not booleans")
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"{name} must be non-empty and 1-D: got shape {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must hold finite values")
    if strictly_positive:
        if (arr <= 0.0).any():
            raise ValueError(f"{name} must be strictly positive")
    elif (arr < 0.0).any():
        raise ValueError(f"{name} must be non-negative")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError(f"{name} must have a positive sum")
    return np.asarray(arr / total, dtype=np.float64)


def check_class_prior_spec(class_prior: Any) -> None:
    """Validates ``class_prior`` syntax before a model knows ``classes_``.

    Accepted forms are ``"context"``, ``"uniform"``, a non-empty mapping
    from class labels to non-negative weights (not all zero), or a
    non-empty 1-D sequence of non-negative weights (not all zero).

    Args:
        class_prior: Target prior specification.

    Raises:
        ValueError: If ``class_prior`` is invalid.
    """
    if isinstance(class_prior, str):
        if class_prior not in ("context", "uniform"):
            raise ValueError(
                "class_prior string must be 'context' or 'uniform': "
                f"{class_prior=}"
            )
        return
    if isinstance(class_prior, Mapping):
        if not class_prior:
            raise ValueError("class_prior mapping must not be empty")
        weights = [
            check_nonnegative_real(weight, name="class_prior weight")
            for weight in class_prior.values()
        ]
        if sum(weights) <= 0.0:
            raise ValueError("class_prior weights must have a positive sum")
        return
    check_prior_vector(class_prior, name="class_prior")


def check_probabilities(probabilities: npt.ArrayLike) -> _typing.FloatArray:
    """Validates a ``(n, K)`` probability table and row-normalizes it.

    Args:
        probabilities: Probability table, shape ``(n, K)``.

    Returns:
        Row-normalized probabilities, shape ``(n, K)``, dtype ``float64``.

    Raises:
        ValueError: If shape is invalid, entries are negative or non-finite,
            or any row sums to zero.
    """
    probs = np.array(probabilities, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] == 0:
        raise ValueError(
            "probabilities must be a non-empty 2-D array of shape (n, K), "
            f"got {probs.shape}"
        )
    if not np.isfinite(probs).all() or (probs < 0.0).any():
        raise ValueError("probabilities must be finite and non-negative")
    totals = probs.sum(axis=1, keepdims=True)
    if (totals <= 0.0).any():
        raise ValueError("every row of probabilities must have positive sum")
    return np.asarray(probs / totals, dtype=np.float64)


def mapping_prior(
    mapping: Mapping[Any, Any], classes: npt.ArrayLike | None
) -> _typing.FloatArray:
    """Extracts and normalizes a prior vector in the order of ``classes``.

    Args:
        mapping: Label-to-weight mapping covering ``classes``.
        classes: Class labels in column order, shape ``(K,)``.

    Returns:
        Normalized target prior vector, shape ``(K,)``, dtype ``float64``.

    Raises:
        ValueError: If ``classes`` is ``None`` or mapping keys disagree.
    """
    if classes is None:
        raise ValueError(
            "classes must be provided when target_prior is a mapping"
        )
    labels = [
        item.item() if isinstance(item, np.generic) else item
        for item in np.asarray(classes, dtype=object)
    ]
    missing = [label for label in labels if label not in mapping]
    if missing:
        raise ValueError(
            f"class_prior mapping is missing classes {missing}; "
            f"expected keys matching {labels}"
        )
    extra = [key for key in mapping if key not in labels]
    if extra:
        raise ValueError(
            f"class_prior mapping has unknown classes {extra}; "
            f"expected keys matching {labels}"
        )
    ordered = [
        check_nonnegative_real(mapping[label], name=f"class_prior[{label!r}]")
        for label in labels
    ]
    return check_prior_vector(ordered, name="class_prior")


def prior_weights(
    context_prior: npt.ArrayLike,
    target_prior: Any,
    classes: npt.ArrayLike | None = None,
) -> _typing.FloatArray:
    """Computes Bayes' rule prior weights ``p_target / p_context``.

    Args:
        context_prior: Positive class frequencies in the training context,
            shape ``(K,)``.
        target_prior: ``"context"`` (ones), ``"uniform"``, a mapping
            ``{label: weight}``, or a 1-D sequence of length ``K``.
        classes: Class labels in column order, shape ``(K,)``.

    Returns:
        Multiplicative per-class weights, shape ``(K,)``, dtype ``float64``.

    Raises:
        ValueError: If any prior is invalid or mismatched.
    """
    p_context = check_prior_vector(
        context_prior, name="context_prior", strictly_positive=True
    )
    n_classes = p_context.size
    if isinstance(target_prior, str):
        if target_prior == "context":
            return np.ones(n_classes, dtype=np.float64)
        if target_prior == "uniform":
            p_target = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
            return np.asarray(p_target / p_context, dtype=np.float64)
        raise ValueError(
            "target_prior string must be 'context' or 'uniform': "
            f"{target_prior=}"
        )
    if isinstance(target_prior, Mapping):
        p_target = mapping_prior(target_prior, classes)
    else:
        p_target = check_prior_vector(target_prior, name="target_prior")
    if p_target.size != n_classes:
        raise ValueError(
            f"target_prior has {p_target.size} classes, expected {n_classes}"
        )
    return np.asarray(p_target / p_context, dtype=np.float64)


def reweight_prior(
    probabilities: npt.ArrayLike, weights: npt.ArrayLike
) -> _typing.FloatArray:
    """Reweights class probabilities by ``weights`` and row-normalizes.

    Rows whose positive-probability classes carry zero weight fall back to
    ``weights / sum(weights)``.

    Args:
        probabilities: Class probabilities, shape ``(n, K)``.
        weights: Non-negative per-class weights with positive sum, shape
            ``(K,)``.

    Returns:
        Reweighted row-normalized probabilities, shape ``(n, K)``, dtype
        ``float64``.

    Raises:
        ValueError: If shapes or entries are invalid.
    """
    probs = check_probabilities(probabilities)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size != probs.shape[1]:
        raise ValueError(
            f"weights must have shape ({probs.shape[1]},), got {w.shape}"
        )
    if not np.isfinite(w).all() or (w < 0.0).any():
        raise ValueError("weights must be finite and non-negative")
    w_sum = float(w.sum())
    if w_sum <= 0.0:
        raise ValueError("weights must have a positive sum")
    weighted = probs * w[np.newaxis, :]
    totals = weighted.sum(axis=1, keepdims=True)
    positive = totals[:, 0] > 0.0
    out = np.empty_like(weighted)
    if positive.any():
        out[positive] = weighted[positive] / totals[positive]
    if (~positive).any():
        out[~positive] = w / w_sum
    return out
