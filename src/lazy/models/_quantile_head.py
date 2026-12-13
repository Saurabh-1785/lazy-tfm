# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""What every backend with a quantile regression head shares.

A model whose regressor answers with quantiles of the predictive CDF
(TabICL, Kumo Tabular, Causilo and Seldon) needs the same pieces around it:
the levels the quantiles sit at (:func:`quantile_levels`), its targets
standardized in float64 before the model sees them in float32
(:func:`target_scaling`), and the native grid and density tabulation that
:class:`QuantileHead` holds. :mod:`lazy.models` exports all three, for a
backend in another package; the class says what such a backend implements.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from lazy import _typing
from lazy import _warnings
from lazy import distributions
from lazy import grid as grid_lib

__all__ = [
    "GridCoverageWarning",
    "NATIVE_PAD",
    "NATIVE_QUANTILE_BINS",
    "OUTSIDE_TOLERANCE",
    "QuantileHead",
    "quantile_levels",
    "target_scaling",
]

NATIVE_QUANTILE_BINS = 1000
"""Bins of the native grid across the context targets' range. As fine as 999
quantiles resolve. The padding adds bins of the same width.
"""

NATIVE_PAD = 0.25
"""How far the native grid extends beyond the context targets on each side, as
a fraction of their range: the quantiles extrapolate.
"""

OUTSIDE_TOLERANCE = 0.01
"""The probability a row may put outside the native grid before tabulating it
there warns.
"""


class GridCoverageWarning(_warnings.LazyWarning):
    """Densities are renormalized because the grid misses part of their mass."""


def quantile_levels(n_quantiles: int) -> _typing.FloatArray:
    """Returns the cumulative probabilities a quantile head's outputs sit at.

    The levels are interior points of ``[0, 1]``: the model never claims to
    know where the 0th or 100th percentile is.

    Args:
        n_quantiles: How many quantiles the model returns per row.

    Returns:
        The evenly spaced levels, shape ``(n_quantiles,)``.

    Examples:
        >>> quantile_levels(3).tolist()
        [0.25, 0.5, 0.75]
    """
    return np.linspace(0.0, 1.0, int(n_quantiles) + 2)[1:-1]


def target_scaling(targets: _typing.FloatArray) -> tuple[float, float]:
    """The (offset, scale) that standardize the targets: mean and std.

    A target whose values are all equal is constant, with the constant as
    its offset and a scale of 1, as in LimiX and upstream TabICL. Its std
    would decide otherwise by float rounding: ``np.std(np.full(100, 0.1))``
    is 2.8e-17, which would shrink the answer to a point, while that of
    ``np.full(100, 0.3)`` is exactly 0.

    Args:
        targets: The context targets, shape ``(n,)``.

    Returns:
        A tuple ``(offset, scale)``.
    """
    low, high = float(np.min(targets)), float(np.max(targets))
    if low == high:
        return low, 1.0
    scale = float(np.std(targets))
    return float(np.mean(targets)), scale if scale > 0 else 1.0


class QuantileHead:
    """The native grid and density tabulation of a quantile-head backend.

    Mixed in before :class:`~lazy.models.ContextEnsembleEstimator`, whose
    ``native_grid_`` it uses and whose ``_before_fit``, ``_native_grid`` and
    ``_tabulate`` it overrides. The native grid has equal-width bins across
    the range of every context target (bagged or not), padded on each side
    for the quantiles to extrapolate into. Tabulating a row that puts
    noticeable probability outside it warns with a
    :class:`~lazy.models.GridCoverageWarning`.

    The backend mixes it in before the base class and declares
    ``native_output = "quantiles"``. Its ``_predict_group`` returns a
    :class:`~lazy.distributions.QuantileDistribution` at the levels of
    :func:`quantile_levels`. A backend that overrides ``_before_fit`` calls
    this one too. The progress bar shows the backend's ``n_quantiles_``, if
    it sets one.

    Typical usage example::

        class MyQuantiles(
            lazy.models.QuantileHead, lazy.models.ContextEnsembleEstimator
        ):
            native_output = "quantiles"
            ...
    """

    # The whole context's target range, recorded at fit for the grid.
    _support: tuple[float, float]

    # Provided by ContextEnsembleEstimator; declared for the type checker.
    native_grid_: grid_lib.Grid

    def _before_fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        super()._before_fit(X, y)  # type: ignore[misc]  # The next class's.
        # The native grid spans every context target, not only those some
        # bag happened to draw.
        self._support = (float(np.min(y)), float(np.max(y)))

    def _native_grid(self) -> grid_lib.Grid:
        # The base class fits a constant target itself, so high > low.
        low, high = self._support
        pad = NATIVE_PAD * (high - low)
        n_bins = round(NATIVE_QUANTILE_BINS * (1.0 + 2.0 * NATIVE_PAD))
        return grid_lib.Grid.linear(
            low - pad, high + pad, n_bins, normalization="histogram"
        )

    def _tabulate(
        self,
        chunks: Iterable[distributions.Distribution],
        grid: grid_lib.Grid,
    ) -> _typing.FloatArray:
        """Un-normalized densities of consecutive chunks on ``grid``.

        On the native grid, warns of rows that put more than
        :data:`OUTSIDE_TOLERANCE` of their probability outside it.

        Args:
            chunks: The distributions of consecutive chunks of rows.
            grid: The grid to answer on.

        Returns:
            Densities, shape (rows, grid.n_bins), which the caller
            normalizes once.
        """
        blocks = []
        outside = 0
        for dist in chunks:
            if grid == self.native_grid_ and isinstance(
                dist, distributions.QuantileDistribution
            ):
                density, mass = dist._bin_densities_and_outside(grid)  # noqa: SLF001 - one interpolation; the caller normalizes once.
                outside += int(np.count_nonzero(mass > OUTSIDE_TOLERANCE))
            else:
                density = dist._bin_densities(grid)  # noqa: SLF001 - the caller normalizes once.
            blocks.append(density)
        pdfs = blocks[0] if len(blocks) == 1 else np.concatenate(blocks)
        if outside:
            _warnings.warn(
                "Densities are renormalised on the native grid where rows "
                f"put more than {OUTSIDE_TOLERANCE:.0%} of their probability "
                f"outside it: {outside} of {len(pdfs)} rows, grid "
                f"[{grid.y_min:g}, {grid.y_max:g}]. Pass a wider y_grid, or "
                "use predict_distribution, which has full support.",
                GridCoverageWarning,
            )
        return pdfs

    def _progress_postfix(
        self, dist: distributions.Distribution
    ) -> dict[str, Any]:
        del dist  # Unused: the count is recorded when predicting.
        n_quantiles = getattr(self, "n_quantiles_", None)
        return {} if n_quantiles is None else {"quantiles": n_quantiles}
