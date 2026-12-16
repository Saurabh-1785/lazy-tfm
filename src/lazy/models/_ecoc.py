# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Error-correcting output codes (ECOC) for extending classifiers.

When a backend's native classifier head supports at most ``M`` classes and
the target has ``K > M`` classes, :class:`ContextEnsembleEstimator` with
``class_extension="ecoc"`` partitions the ``K`` classes into ``T`` surrogate
tasks of at most ``M`` labels each: every task keeps ``M - 1`` active classes
with distinct codes in ``0 .. M - 2`` and merges all remaining classes into code
``M - 1``. Query probabilities over the original ``K`` classes are decoded by
averaging normalized task log-probabilities over the tasks where each class is
active, following TabPFN Extensions and Kumo Tabular's codebook algorithm.

Typical usage example:

  codebook = _ecoc.draw_codebook(n_classes=15, max_classes=10, seed=0)
  y_task = _ecoc.encode(codebook, codes, task_index=0)
  scores = _ecoc.decode(codebook, max_classes=10, task_log_probs=logs)
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import numpy as np

from lazy import _typing

__all__ = [
    "decode",
    "draw_codebook",
    "encode",
    "n_tasks",
    "task_seed",
]

# Number of candidate codebooks evaluated to maximize class separation when
# K is small enough for pairwise distance scoring to stay cheap.
_MAX_CANDIDATE_CLASSES = 200
_N_CANDIDATES = 50


def _ceil_log(n_classes: int, base: int) -> int:
    """Smallest integer ``e >= 1`` such that ``base**e >= n_classes``."""
    power = base
    exponent = 1
    while power < n_classes:
        power *= base
        exponent += 1
    return exponent


def _check_ecoc_sizes(n_classes: int, max_classes: int) -> None:
    """Validates ``n_classes > max_classes >= 2`` for ECOC codebooks."""
    if max_classes < 2:
        raise ValueError(
            f"ECOC needs max_classes >= 2 classes per task: {max_classes=}"
        )
    if n_classes <= max_classes:
        raise ValueError(
            f"ECOC extends targets above max_classes={max_classes}: "
            f"got {n_classes=}"
        )


def n_tasks(n_classes: int, max_classes: int) -> int:
    """Number of ECOC surrogate tasks for ``n_classes`` classes.

    Ensures every class can appear as an active (non-merged) class at least
    once while giving ``4 * ceil(log_{max_classes}(n_classes))`` codes for
    pairwise separation.

    Args:
        n_classes: Total classes ``K > max_classes``.
        max_classes: Per-task class capacity ``M >= 2``.

    Returns:
        Number of surrogate tasks ``T >= 1``.

    Raises:
        ValueError: If ``max_classes < 2`` or ``n_classes <= max_classes``.
    """
    _check_ecoc_sizes(n_classes, max_classes)
    active = max_classes - 1
    return max(
        math.ceil(n_classes / active),
        4 * _ceil_log(n_classes, max_classes),
    )


def _draw_one(
    n_codes: int,
    n_classes: int,
    max_classes: int,
    rng: np.random.Generator,
) -> _typing.IntArray:
    """Draws one ``(n_codes, n_classes)`` codebook tracking class coverage."""
    active = max_classes - 1
    codebook = np.full((n_codes, n_classes), active, dtype=np.intp)
    coverage = np.zeros(n_classes, dtype=np.float64)
    for row in range(n_codes):
        priority = coverage + 0.1 * rng.random(n_classes)
        chosen = np.argsort(priority, kind="stable")[:active]
        codebook[row, chosen] = rng.permutation(active)
        coverage[chosen] += 1.0
    return codebook


def _pairwise_score(
    codebook: _typing.IntArray,
    rows: _typing.IntArray,
    cols: _typing.IntArray,
) -> tuple[int, int]:
    """Minimum and sum of pairwise Hamming distances between class columns."""
    distances = (codebook[:, rows] != codebook[:, cols]).sum(axis=0)
    return int(distances.min()), int(distances.sum())


def draw_codebook(
    n_classes: int, max_classes: int, seed: int
) -> _typing.IntArray:
    """Deterministic ECOC codebook of shape ``(T, n_classes)``.

    Each row assigns ``max_classes - 1`` active classes distinct symbols in
    ``[0, max_classes - 1)`` and maps the remaining classes to ``max_classes -
    1``. For ``n_classes <= 200``, evaluates 50 random candidates and picks
    the codebook with maximum minimum (then total) pairwise Hamming distance.

    Args:
        n_classes: Total classes ``K > max_classes``.
        max_classes: Per-task class capacity ``M >= 2``.
        seed: Base random seed driving codebook generation.

    Returns:
        Integer array of shape ``(n_tasks, n_classes)`` with entries in
        ``[0, max_classes)``.

    Raises:
        ValueError: If ``max_classes < 2`` or ``n_classes <= max_classes``.
    """
    n_codes = n_tasks(n_classes, max_classes)
    rng = np.random.default_rng(
        np.random.SeedSequence([seed % 2**32, n_classes, max_classes])
    )
    n_draws = _N_CANDIDATES if n_classes <= _MAX_CANDIDATE_CLASSES else 1
    if n_draws == 1:
        return _draw_one(n_codes, n_classes, max_classes, rng)
    rows, cols = np.triu_indices(n_classes, k=1)
    best_codebook = _draw_one(n_codes, n_classes, max_classes, rng)
    best_score = _pairwise_score(best_codebook, rows, cols)
    for _ in range(n_draws - 1):
        candidate = _draw_one(n_codes, n_classes, max_classes, rng)
        score = _pairwise_score(candidate, rows, cols)
        if score > best_score:
            best_score = score
            best_codebook = candidate
    return best_codebook


def task_seed(group_seed: int, task_index: int) -> int:
    """Deterministic 31-bit non-negative seed for one ECOC task."""
    sequence = np.random.SeedSequence([group_seed % 2**32, task_index])
    return int(sequence.generate_state(1)[0] % 2**31)


def encode(
    codebook: _typing.IntArray,
    codes: _typing.IntArray,
    task_index: int,
) -> _typing.IntArray:
    """Maps context class codes in ``[0, K)`` to task labels in ``[0, M)``.

    Args:
        codebook: Codebook of shape ``(n_tasks, n_classes)``.
        codes: Context class codes in ``[0, n_classes)``, shape ``(n_rows,)``.
        task_index: Row index in ``codebook``.

    Returns:
        Surrogate task labels of shape ``(n_rows,)`` in ``[0, M)``.
    """
    return np.asarray(codebook[task_index, codes], dtype=np.intp)


def decode(
    codebook: _typing.IntArray,
    max_classes: int,
    task_log_probs: Sequence[_typing.FloatArray],
) -> _typing.FloatArray:
    """Decodes task log-probabilities into unnormalized class log-scores.

    For each original class ``k``, averages ``log_probs[t][:, codebook[t, k]]``
    across the tasks ``t`` where class ``k`` was active (not mapped to the
    merged catch-all code ``max_classes - 1``). Skips inactive positions before
    indexing so absent classes contribute neither ``-inf`` nor ``0 * (-inf)``.

    Args:
        codebook: Codebook of shape ``(n_tasks, n_classes)``.
        max_classes: Per-task class capacity ``M``.
        task_log_probs: Normalized log-probabilities (shape ``(n_queries, M)``)
            for each task row in ``codebook``.

    Returns:
        Decoded log-scores of shape ``(n_queries, n_classes)``, ready for
        row-wise softmax normalization.

    Raises:
        ValueError: If ``task_log_probs`` length does not match ``codebook``,
            or task matrices disagree on width or row count.
    """
    n_codes, n_classes = codebook.shape
    if len(task_log_probs) != n_codes:
        raise ValueError(
            f"expected {n_codes} task log-probability arrays, "
            f"got {len(task_log_probs)}"
        )
    if n_codes == 0:
        raise ValueError("ECOC codebook must have at least one task")
    n_queries = task_log_probs[0].shape[0]
    rest_idx = max_classes - 1
    total = np.zeros((n_queries, n_classes), dtype=np.float64)
    counts = np.zeros(n_classes, dtype=np.intp)
    for row_codes, log_probs in zip(codebook, task_log_probs, strict=True):
        if log_probs.shape != (n_queries, max_classes):
            raise ValueError(
                f"expected task log-probabilities of shape "
                f"{(n_queries, max_classes)}, got {log_probs.shape}"
            )
        active = row_codes != rest_idx
        if not active.any():
            continue
        cols = np.flatnonzero(active)
        total[:, cols] += log_probs[:, row_codes[cols]]
        counts[cols] += 1
    decoded = np.full((n_queries, n_classes), -np.inf, dtype=np.float64)
    seen = counts > 0
    decoded[:, seen] = total[:, seen] / counts[seen]
    return decoded
