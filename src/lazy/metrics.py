# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Metrics for conditional density estimates of a continuous target.

The definitions are those of the LSST DESC PZ Data Challenge (DC1, Schmidt et
al. 2020), read off ``LSSTDESC/PZDC1paper/metric_scripts/individual_metrics.py``
rather than paraphrased, so on DC1's data the numbers match its Tables 2, 3
and B1. Nothing else about them is specific to redshifts.

The PDF metrics -- the CDE loss, the PIT and its goodness-of-fit statistics --
apply to any continuous target. The point metrics take ``scale``: ``"none"``
(the default) measures the plain residual ``y_pred - y_true``, in the target's
units, and so the outlier thresholds (the 0.06 floor, the fixed 0.15) are in
those units too; ``"1+y"`` divides it by ``1 + y_true``, the photometric-
redshift convention, which DC1's published numbers need. The tables say which
in their ``scale`` column.

Point estimates (DC1 Appendix B1), with ``e`` the residual::

    e         = y_pred - y_true                (scale="none")
              = (y_pred - y_true) / (1 + y_true)   (scale="1+y")
    bias      = median(e)
    sigma_IQR = (Q75 - Q25) / 1.349
    sigma_MAD = 1.4826 * median(|e - median(e)|)
    outlier   = fraction(|e| > max(0.06, 3 * sigma_IQR))

PDF metrics on a grid of bin centers (:class:`lazy.grid.Grid`)::

    CDE loss  = mean_i [ trapz(p_i^2, y) - 2 p_i(y nearest to y_true_i) ]
    PIT_i     = integral of the gridded (linearly interpolated) p_i up to
                y_true_i
    KS, CvM   = one-sample goodness-of-fit statistics of the PIT sample
                against U(0, 1) (DC1 used skgof; scipy.stats gives the
                identical statistics)
    AD        = DC1 discards PIT values outside (vmin, vmax) -- the
                statistic diverges at 0 and 1 -- and runs a one-sample
                Anderson-Darling test of the survivors against
                U(vmin, vmax). DC1 reports two cuts; AD_CUTS holds them.

Proper scoring rules (Gneiting & Raftery 2007), on the same grids::

    CRPS      = mean_i integral (F_i(y) - 1{y >= y_true_i})^2 dy, with F_i
                the CDF of the gridded p_i (piecewise linear between grid
                points, or between bin edges on a histogram grid)
    NLL       = mean_i -log max(p_i(y_true_i), NLL_DENSITY_FLOOR), with
                p_i(y_true_i) the density the CDE loss reads

Quantile predictions (Koenker & Bassett 1978)::

    pinball   = mean_{i,k} rho_{tau_k}(y_true_i - q_ik), with
                rho_tau(u) = max(tau * u, (tau - 1) * u)

The nearest-grid-point likelihood (rather than linear interpolation) is also
what the Cal-PIT reference implementation uses, and is exact for the
piecewise-constant densities this package produces.

Every function that takes ``y_grid`` accepts either the bin centers, shape
(g,), or the :class:`lazy.grid.Grid` itself. Pass the grid: its normalization
convention then comes with it, so densities from a model's
histogram-normalized native grid are scored exactly rather than by the
trapezoid rule over their centers. With bare centers, the densities are
trapezoid-normalized. To score densities that are constant across each bin on
edges ``e``, pass ``lazy.Grid.from_edges(e, normalization="histogram")``.

Typical usage example::

  pdfs = model.predict_proba(X_test)
  table = metrics.summarize(
      y_true, model.grid_, pdfs, point="mode", label="tabfm")
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import functools
import operator
from typing import Any, Literal, TypeAlias

import array_api_compat
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from lazy import _arrays
from lazy import _inputs
from lazy import _typing
from lazy import _warnings
from lazy import grid as grid_lib

Scale: TypeAlias = Literal["1+y", "none"]
"""How the point metrics scale a residual. ``"none"`` leaves ``y_pred - y_true``
as it is; ``"1+y"`` divides it by ``1 + y_true`` (the photometric-redshift
convention, needed for DC1's numbers).
"""
SCALES: tuple[str, ...] = ("1+y", "none")
"""The accepted values of ``scale``."""

OUTLIER_FLOOR = 0.06
"""The smallest outlier threshold of :func:`point_metrics`. A residual is an
outlier when its size exceeds ``max(OUTLIER_FLOOR, 3 * sigma_IQR)``.
"""
DC1_OUTLIER_THRESHOLD = 0.15
"""The fixed outlier threshold of DC1's ``outlier_rate_015``."""
PIT_EXTREME = 1e-4
"""How close to 0 or 1 a PIT value is to count in ``pit_outlier_rate``."""
NLL_DENSITY_FLOOR = 1e-12
"""The density below which :func:`nll` clips, in the target's inverse units. A
zero density at the truth (a truth off the grid, an empty bin) then scores
``-log(1e-12) ~ 27.6`` rather than infinity.
"""
AD_CUTS = ((0.05, 0.95), (0.01, 0.99))
"""The two Anderson-Darling cut ranges that DC1 tabulates (AD1, AD2). DC1's
script also computed (0.1, 0.9), which the paper does not quote.
"""


@dataclasses.dataclass(frozen=True)
class PointMetrics:
    """The DC1 Appendix B1 point-estimate statistics for one sample.

    All statistics are of the residual ``e``: by default the plain
    ``y_pred - y_true``, in the target's units (the thresholds too), or
    ``(y_pred - y_true) / (1 + y_true)`` when :attr:`scale` is ``"1+y"``.

    Attributes:
        n: Number of objects.
        bias: Median of ``e``.
        sigma_mad: ``1.4826 * median(|e - median(e)|)``.
        sigma_iqr: Interquartile range of ``e`` divided by 1.349.
        outlier_rate: Fraction of objects with
            ``|e| > outlier_threshold``.
        outlier_threshold: ``max(0.06, 3 * sigma_iqr)``.
        outlier_rate_015: Fraction of objects with ``|e| > 0.15``.
        median_abs_error: Median of ``|e|``.
        scale: The residual's scaling, ``"1+y"`` or ``"none"``.
    """

    n: int
    bias: float
    sigma_mad: float
    sigma_iqr: float
    outlier_rate: float
    outlier_threshold: float
    outlier_rate_015: float
    median_abs_error: float
    scale: str = "none"

    def as_dict(self) -> dict[str, float | int | str]:
        """Returns the metrics as a plain dict, for building a table row."""
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class PDFMetrics:
    """The DC1 conditional-density and PIT statistics for one sample.

    Attributes:
        n: Number of objects.
        cde_loss: Conditional-density-estimate loss (see :func:`cde_loss`).
        pit_ks: Kolmogorov-Smirnov statistic of the PIT against U(0, 1).
        pit_ks_pvalue: Its p-value.
        pit_cvm: Cramer-von Mises statistic of the PIT against U(0, 1).
        pit_ad1: DC1 Anderson-Darling statistic for the first cut of
            :data:`AD_CUTS`.
        pit_ad2: The same for the second cut.
        pit_rmse: RMS difference between the sorted PIT values and the
            uniform quantiles.
        pit_kl: KL divergence of the binned PIT histogram from uniform.
        pit_outlier_rate: Fraction of PIT values within :data:`PIT_EXTREME`
            of 0 or 1.
        crps: Continuous ranked probability score (see :func:`crps`), in
            the target's units; NaN when not computed.
        nll: Negative log predictive density at the truth (see
            :func:`nll`); NaN when not computed.
    """

    n: int
    cde_loss: float
    pit_ks: float
    pit_ks_pvalue: float
    pit_cvm: float
    pit_ad1: float
    pit_ad2: float
    pit_rmse: float
    pit_kl: float
    pit_outlier_rate: float
    crps: float
    nll: float

    def as_dict(self) -> dict[str, float | int]:
        """Returns the metrics as a plain dict, for building a table row."""
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------
# Point estimates
# --------------------------------------------------------------------------


def scaled_residual(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike
) -> _typing.FloatArray:
    """The scaled residual ``(y_pred - y_true) / (1 + y_true)``.

    The residual of the point metrics under ``scale="1+y"``. It suits a
    target whose errors grow in proportion to ``1 + y``: photometric
    redshifts, whose errors scale with the observed wavelength shift, so
    that a 0.05 error at y = 0.2 and at y = 1.5 become comparable.

    Args:
        y_true: True values, finite, shape (n,).
        y_pred: Point estimates, finite, shape (n,).

    Returns:
        The scaled residuals ``e``, shape (n,).
    """
    truth, pred = _check_pair(y_true, y_pred)
    return (pred - truth) / (1.0 + truth)


def point_metrics(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    *,
    scale: Scale = "none",
) -> PointMetrics:
    """Bias, scatter and outlier rate of a set of point estimates.

    ``sigma_iqr`` and ``sigma_mad`` are both robust widths; they differ when
    the residual distribution has heavy tails, and reporting both is what DC1
    does. The outlier threshold is ``max(0.06, 3 * sigma_IQR)``, so a model
    with tiny scatter is not credited for having few "outliers" merely
    because its own threshold shrank.

    Args:
        y_true: True values, finite, shape (n,).
        y_pred: Point estimates, finite, shape (n,).
        scale: ``"none"`` (the default) for the plain residual
            ``y_pred - y_true``, every statistic and both outlier thresholds
            then in the target's units; ``"1+y"`` for residuals scaled by
            ``1 + y_true``, the photometric-redshift convention and DC1's.

    Returns:
        The statistics.
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}: {scale=}")
    if scale == "1+y":
        e = scaled_residual(y_true, y_pred)
    else:
        truth, pred = _check_pair(y_true, y_pred)
        e = pred - truth
    median = float(np.median(e))
    q25, q75 = np.percentile(e, [25.0, 75.0])
    sigma_iqr = float((q75 - q25) / 1.349)
    threshold = max(OUTLIER_FLOOR, 3.0 * sigma_iqr)
    return PointMetrics(
        n=int(e.size),
        bias=median,
        sigma_mad=float(1.4826 * np.median(np.abs(e - median))),
        sigma_iqr=sigma_iqr,
        outlier_rate=float(np.mean(np.abs(e) > threshold)),
        outlier_threshold=float(threshold),
        outlier_rate_015=float(np.mean(np.abs(e) > DC1_OUTLIER_THRESHOLD)),
        median_abs_error=float(np.median(np.abs(e))),
        scale=scale,
    )


def _check_pair(
    y_true: npt.ArrayLike, y_pred: npt.ArrayLike
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """True values and point estimates as equal-length finite 1-D arrays."""
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if truth.shape != pred.shape or truth.ndim != 1:
        raise ValueError("y_true and y_pred must be equal-length 1D arrays")
    if not (np.isfinite(truth).all() and np.isfinite(pred).all()):
        raise ValueError("non-finite values supplied")
    return truth, pred


# --------------------------------------------------------------------------
# Grid PDFs
# --------------------------------------------------------------------------


def normalize_grid_pdfs(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Clip to non-negative, then renormalize each row to unit trapezoid mass.

    Trapezoid is the DC1/``qp`` convention
    (``Ensemble.evaluate(..., norm=True)``) and the one :func:`cde_loss`
    integrates with, so normalizing any other way would leave
    ``trapz(p) != 1`` inside the loss. Non-finite values are treated as zero,
    and a row with no mass left becomes a uniform density.

    Args:
        y_grid: Strictly increasing bin centers, shape (g,) with g >= 2, or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g).

    Returns:
        A tuple (grid, density) -- the centers as a float array, shape (g,),
        and the normalized densities, shape (n, g).
    """
    y_grid, bin_edges = _split_grid(y_grid)
    grid = np.asarray(y_grid, dtype=float)
    density = np.array(pdfs, dtype=float)
    if grid.ndim != 1 or density.ndim != 2 or density.shape[1] != grid.size:
        raise ValueError("expected y_grid shape (g,) and pdfs shape (n, g)")
    if grid.size < 2 or not np.all(np.diff(grid) > 0):
        raise ValueError(
            "y_grid must be strictly increasing with at least two points"
        )
    return grid, _normalized(grid, bin_edges, density)


def _normalized(
    grid: _typing.FloatArray, bin_edges: npt.ArrayLike | None, density: Any
) -> Any:
    """:func:`normalize_grid_pdfs`'s densities, for numpy's or torch's.

    Args:
        grid: Strictly increasing bin centers, shape (g,).
        bin_edges: The edges of a histogram grid, shape (g + 1,), or None
            for a trapezoid grid.
        density: Densities at the centers, shape (n, g): a numpy array,
            which is normalized in place, or a torch tensor.

    Returns:
        The normalized densities, of ``density``'s kind and shape.
    """
    xp = array_api_compat.array_namespace(density)
    finite = xp.isfinite(density)
    if not bool(xp.all(finite)):
        density = _arrays.put(density, ~finite, 0.0)
    density = _arrays.clip(density, 0.0)
    mass = _mass(grid, bin_edges, density)
    bad = ~(mass > 0)
    if bool(xp.any(bad)):
        density = _arrays.put(density, bad[:, None], 1.0)
        mass = _mass(grid, bin_edges, density)
    return _arrays.update(density, operator.truediv, mass[:, None])


def _mass(
    grid: _typing.FloatArray, bin_edges: npt.ArrayLike | None, density: Any
) -> Any:
    """Each row's mass by the grid's convention, shape (n,).

    On a histogram grid, ``sum(density * widths)``, one dot product per
    row, so a row's mass does not depend on how many rows come with it;
    ``density @ widths`` is one BLAS matrix-vector product, which rounds a
    row differently with the row count and would make chunked predictions
    differ from unchunked ones in the last bit.
    """
    if bin_edges is None:
        return _trapezoid(density, grid)
    xp = array_api_compat.array_namespace(density)
    widths = xp.asarray(_bin_widths(bin_edges, grid.size))
    return (density[:, None, :] @ widths[:, None])[:, 0, 0]


def _trapezoid(y: Any, x: _typing.FloatArray) -> Any:
    """``np.trapezoid(y, x, axis=1)`` by its own formula, for any array.

    Args:
        y: Values at ``x``, shape (n, g), a numpy array or a torch tensor.
        x: Strictly increasing points, shape (g,).

    Returns:
        The integral of each row, of ``y``'s kind and shape (n,).
    """
    xp = array_api_compat.array_namespace(y)
    return xp.sum(xp.asarray(np.diff(x)) * (y[:, 1:] + y[:, :-1]) / 2.0, axis=1)


def normalization_error(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> _typing.FloatArray:
    """``|trapz(p, y) - 1|`` per row: the check callers assert on.

    Args:
        y_grid: Bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g).

    Returns:
        The absolute normalization error of each row, shape (n,).
    """
    y_grid, bin_edges = _split_grid(y_grid)
    grid = np.asarray(y_grid, dtype=float)
    if bin_edges is not None:
        widths = _bin_widths(bin_edges, grid.size)
        return np.abs(np.asarray(pdfs, dtype=float) @ widths - 1.0)
    return np.abs(
        np.trapezoid(np.asarray(pdfs, dtype=float), grid, axis=1) - 1.0
    )


def grid_cdf(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    density: _typing.FloatArray,
) -> _typing.FloatArray:
    """Cumulative mass at each grid point, by the trapezoid rule of the norm.

    Args:
        y_grid: Bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        density: Densities at those centers, shape (n, g).

    Returns:
        The cumulative mass below each center, shape (n, g). By trapezoid
        column 0 is zero; for a histogram grid each entry is the mass below
        the bin's left edge plus half its own.
    """
    y_grid, bin_edges = _split_grid(y_grid)
    grid = np.asarray(y_grid, dtype=float)
    return _grid_cdf(grid, bin_edges, np.asarray(density, dtype=float))


def _grid_cdf(
    grid: _typing.FloatArray, bin_edges: npt.ArrayLike | None, density: Any
) -> Any:
    """:func:`grid_cdf` of numpy's or torch's densities, of their kind."""
    xp = array_api_compat.array_namespace(density)
    if bin_edges is not None:
        mass = density * xp.asarray(_bin_widths(bin_edges, grid.size))
        return xp.cumulative_sum(mass, axis=1) - 0.5 * mass
    increments = (
        0.5 * (density[:, 1:] + density[:, :-1]) * xp.asarray(np.diff(grid))
    )
    return xp.cumulative_sum(increments, axis=1, include_initial=True)


def mode(
    y_grid: grid_lib.Grid | npt.ArrayLike, density: npt.ArrayLike
) -> _typing.FloatArray:
    """DC1 ``z_PEAK``: the mode of the PDF.

    Args:
        y_grid: Bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        density: Densities at those centers, shape (n, g).

    Returns:
        The center of each row's highest bin, shape (n,).
    """
    y_grid, _ = _split_grid(y_grid)
    grid = np.asarray(y_grid, dtype=float)
    return grid[np.argmax(np.asarray(density, dtype=float), axis=1)]


def peak_mean(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    density: npt.ArrayLike,
    frac: float = 0.05,
) -> _typing.FloatArray:
    """The mean over the main peak: DC1's ``z_WEIGHT`` (Dahlen et al. 2013).

    The main peak is the contiguous run of grid points containing the mode
    over which ``p(y) >= frac * p(mode)``; the result is the
    probability-weighted mean of ``y`` over that run.

    Args:
        y_grid: Bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        density: Densities at those centers, shape (n, g).
        frac: Fraction of the peak density that bounds the main peak.

    Returns:
        The main-peak weighted mean of each row, shape (n,). A peak one grid
        point wide falls back to the mode.
    """
    y_grid, bin_edges = _split_grid(y_grid)
    grid = np.asarray(y_grid, dtype=float)
    dens = np.asarray(density, dtype=float)
    n, g = dens.shape
    idx = np.arange(g)
    rows = np.arange(n)
    peak = np.argmax(dens, axis=1)
    below = dens < (frac * dens[rows, peak])[:, None]
    left = (
        np.maximum.accumulate(np.where(below, idx, -1), axis=1)[rows, peak] + 1
    )
    right = (
        np.minimum.accumulate(np.where(below, idx, g)[:, ::-1], axis=1)[
            :, ::-1
        ][rows, peak]
        - 1
    )
    inside = (idx[None, :] >= left[:, None]) & (idx[None, :] <= right[:, None])
    weights = dens * inside
    if bin_edges is not None:
        weights = weights * _bin_widths(bin_edges, g)
        mass = weights.sum(axis=1)
        weighted = weights @ grid
    else:
        mass = np.trapezoid(weights, grid, axis=1)
        weighted = np.trapezoid(weights * grid[None, :], grid, axis=1)
    # A peak one grid point wide integrates to zero mass; fall back to the mode.
    out = grid[peak].astype(float)
    np.divide(weighted, mass, out=out, where=mass > 0)
    return out


POINT_ESTIMATORS = ("mode", "peak_mean", "mean", "median")
"""The point estimates of a density, in the order :func:`grid_point_estimates`
returns them."""


def grid_point_estimates(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> dict[str, _typing.FloatArray]:
    """Every point estimate of each row: mode, peak mean, mean and median.

    The densities are normalized first (see :func:`normalize_grid_pdfs`).
    For one estimate, :func:`grid_point_estimate` is cheaper.

    Args:
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g).

    Returns:
        A dict with keys ``"mode"``, ``"peak_mean"``, ``"mean"`` and
        ``"median"``, each an array of shape (n,).
    """
    _, bin_edges = _split_grid(y_grid)
    grid, density = normalize_grid_pdfs(y_grid, pdfs)
    return {
        method: _point_estimate(grid, density, method, bin_edges)
        for method in POINT_ESTIMATORS
    }


def grid_point_estimate(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    method: str,
) -> _typing.FloatArray:
    """One point estimate of each row, as :func:`grid_point_estimates` gives it.

    Args:
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g).
        method: One of :data:`POINT_ESTIMATORS`.

    Returns:
        The estimate of each row, shape (n,).
    """
    # A set, so that an unhashable method raises TypeError.
    if method not in frozenset(POINT_ESTIMATORS):
        raise ValueError(
            f"method must be one of {POINT_ESTIMATORS}, got {method!r}"
        )
    _, bin_edges = _split_grid(y_grid)
    grid, density = normalize_grid_pdfs(y_grid, pdfs)
    return _point_estimate(grid, density, method, bin_edges)


def _checked_point_estimate(
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    point: str,
) -> _typing.FloatArray:
    """:func:`grid_point_estimate` for ``point``, checked after the densities.

    The grid and densities are validated first, and an unhashable ``point``
    raises TypeError, as ``evaluate_grid_pdfs`` and ``summarize`` always have.
    """
    _, bin_edges = _split_grid(y_grid)
    grid, density = normalize_grid_pdfs(y_grid, pdfs)
    if point not in frozenset(POINT_ESTIMATORS):
        raise ValueError(f"point must be one of {sorted(POINT_ESTIMATORS)}")
    return _point_estimate(grid, density, point, bin_edges)


def _point_estimate(
    grid: _typing.FloatArray,
    density: _typing.FloatArray,
    method: str,
    bin_edges: npt.ArrayLike | None,
) -> _typing.FloatArray:
    """One point estimate of normalized densities.

    On a histogram grid (``bin_edges`` given), ``mode`` is the center of the
    densest bin, ``mean`` the exact mean of the piecewise-constant density,
    ``median`` the exact inverse of its CDF at one half, and ``peak_mean``
    the main-peak mean with bin masses as weights.
    """
    if method == "mode":
        return mode(grid, density)
    if method == "peak_mean":
        return peak_mean(_with_edges(grid, bin_edges), density)
    if bin_edges is None:
        if method == "mean":
            return np.asarray(
                np.trapezoid(density * grid[None, :], grid, axis=1),
                dtype=np.float64,
            )
        return _trapezoid_median(grid, density)
    edges = np.asarray(bin_edges, dtype=float)
    widths = _bin_widths(edges, grid.size)
    mass = density * widths
    if method == "mean":
        return mass @ grid
    return _histogram_median(edges, widths, mass)


def _trapezoid_median(
    grid: _typing.FloatArray, density: _typing.FloatArray
) -> _typing.FloatArray:
    """Each row's median, interpolating its trapezoid CDF linearly."""
    rows = np.arange(len(density))
    cdf = grid_cdf(grid, density)
    right = np.clip(np.argmax(cdf >= 0.5, axis=1), 1, grid.size - 1)
    left = right - 1
    span = cdf[rows, right] - cdf[rows, left]
    frac = np.divide(
        0.5 - cdf[rows, left],
        span,
        out=np.zeros(len(density)),
        where=span > 0,
    )
    return grid[left] + frac * (grid[right] - grid[left])


def _histogram_median(
    edges: _typing.FloatArray,
    widths: _typing.FloatArray,
    mass: _typing.FloatArray,
) -> _typing.FloatArray:
    """Each row's median: the exact inverse of its piecewise-linear CDF."""
    rows = np.arange(len(mass))
    cumulative = np.cumsum(mass, axis=1)
    index = np.clip(np.argmax(cumulative >= 0.5, axis=1), 0, widths.size - 1)
    below = cumulative[rows, index] - mass[rows, index]
    fraction = np.divide(
        0.5 - below,
        mass[rows, index],
        out=np.zeros(len(mass)),
        where=mass[rows, index] > 0,
    )
    return edges[index] + np.clip(fraction, 0.0, 1.0) * widths[index]


def evaluate_grid_at_truth(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> tuple[
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
]:
    """Returns ``(grid, density, pdf_at_truth, pit)``.

    ``pdf_at_truth`` is the density at the grid point *nearest* the truth
    (the DC1 and Cal-PIT convention, exact for a piecewise-constant density);
    ``pit`` is the integral of the linearly interpolated density from the
    grid's left edge to the truth, which is what ``qp``'s gridded
    ``integrate`` computes.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g).

    Returns:
        A tuple (grid, density, pdf_at_truth, pit) -- the centers, shape (g,);
        the normalized densities, shape (n, g); the density at the truth,
        shape (n,), zero for a truth more than half a bin outside the grid;
        and the PIT values, shape (n,), in [0, 1].
    """
    _, bin_edges = _split_grid(y_grid)
    truth = np.asarray(y_true, dtype=float)
    grid, density = normalize_grid_pdfs(y_grid, pdfs)
    if truth.ndim != 1 or truth.size != len(density):
        raise ValueError("y_true must have one value per PDF")
    if not np.isfinite(truth).all():
        raise ValueError("y_true contains non-finite values")
    return grid, density, *_at_truth(truth, grid, bin_edges, density)


def _at_truth(
    truth: _typing.FloatArray,
    grid: _typing.FloatArray,
    bin_edges: npt.ArrayLike | None,
    density: Any,
) -> tuple[Any, Any]:
    """Returns a tuple (pdf_at_truth, pit) of normalized densities.

    As :func:`evaluate_grid_at_truth` gives them, for numpy's or torch's
    densities.

    Args:
        truth: Finite true values, shape (n,).
        grid: Strictly increasing bin centers, shape (g,).
        bin_edges: The edges of a histogram grid, shape (g + 1,), or None
            for a trapezoid grid.
        density: Normalized densities at the centers, shape (n, g).

    Returns:
        The density at each truth and its PIT value, each of ``density``'s
        kind and shape (n,).
    """
    if bin_edges is not None:
        return _histogram_at_truth(truth, bin_edges, density)
    xp = array_api_compat.array_namespace(density)
    rows = np.arange(truth.size)
    cdf = _grid_cdf(grid, None, density)
    right = np.clip(
        np.searchsorted(grid, truth, side="right"), 1, grid.size - 1
    )
    left = right - 1
    frac = np.clip((truth - grid[left]) / (grid[right] - grid[left]), 0.0, 1.0)
    nearest = np.clip(
        np.searchsorted(0.5 * (grid[1:] + grid[:-1]), truth, side="right"),
        0,
        grid.size - 1,
    )
    off = (truth < grid[0] - 0.5 * (grid[1] - grid[0])) | (
        truth > grid[-1] + 0.5 * (grid[-1] - grid[-2])
    )
    pdf_at_truth = xp.where(xp.asarray(off), 0.0, density[rows, nearest])
    pit = cdf[rows, left] + xp.asarray(frac) * (
        cdf[rows, right] - cdf[rows, left]
    )
    return pdf_at_truth, _pit(pit, truth <= grid[0], truth >= grid[-1])


def _pit(
    pit: Any, below: npt.NDArray[np.bool_], above: npt.NDArray[np.bool_]
) -> Any:
    """PIT values: 0 below the grid, 1 above it, within [0, 1] in between.

    Args:
        pit: The PIT values interpolated inside the grid, shape (n,), a
            numpy array the caller made or a torch tensor.
        below: Where the truth is below the grid, shape (n,).
        above: Where the truth is above the grid, shape (n,).

    Returns:
        The PIT values, of ``pit``'s kind and shape (n,).
    """
    pit = _arrays.put(pit, above, 1.0)
    pit = _arrays.put(pit, below, 0.0)
    # A cumulative sum of unit mass can round to just above one.
    return _arrays.clip(pit, 0.0, 1.0)


def cde_loss(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> float:
    """The conditional-density-estimate loss; lower is better.

    ``E[integral p^2] - 2 E[p(y_true)]`` is the L2 distance between the
    estimated and true conditional densities, up to a constant that does not
    depend on the estimator -- so it ranks methods without knowing the
    truth's density. It is the single number this project optimizes.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.

    Returns:
        The loss, averaged over objects.
    """
    terms, _ = per_object_scores(y_true, y_grid, pdfs)
    return float(np.mean(terms))


def per_object_scores(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Each object's contribution to the CDE loss, and its PIT.

    :func:`cde_loss` is the mean of the first. For the CRPS and NLL as
    well, from one normalization, use :func:`per_object_metrics`.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.

    Returns:
        A tuple (cde_terms, pit) -- ``integral p_i^2 - 2 p_i(z_true_i)`` per
        object, shape (n,), and the PIT values, shape (n,).
    """
    rows = _checked_rows(y_true, y_grid, pdfs)
    return _cde_terms(rows), rows.pit


def crps(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> float:
    """The continuous ranked probability score; lower is better.

    ``CRPS = integral (F(y) - 1{y >= y_true})^2 dy`` is a strictly proper
    scoring rule (Gneiting & Raftery 2007): the squared distance between
    the predicted CDF and the step function at the truth. It is in the
    target's units, and for a point mass it reduces to the absolute error.
    The integral is exact for the CDF each convention implies (see
    :func:`per_object_crps`).

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.

    Returns:
        The score, averaged over objects, in the target's units.
    """
    return float(np.mean(per_object_crps(y_true, y_grid, pdfs)))


def per_object_crps(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> _typing.FloatArray:
    """Each object's continuous ranked probability score.

    The densities are normalized on the grid first (see
    :func:`normalize_grid_pdfs`), so no mass lies outside it: the CDF is 0
    below the first node and 1 above the last. Between nodes it is linear:
    on a trapezoid grid the nodes are the centers and the CDF takes the
    values of :func:`grid_cdf` there (the CDF the PIT interpolates); on a
    histogram grid the nodes are the bin edges, where the CDF of the
    piecewise-constant density is exactly linear. The squared difference
    from the step at the truth is then integrated exactly, piece by piece.
    A truth outside the grid adds its distance to the nearest end, over
    which the integrand is 1.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.

    Returns:
        The score of each object, shape (n,), in the target's units.
    """
    return _crps_terms(_checked_rows(y_true, y_grid, pdfs))


def nll(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    *,
    floor: float = NLL_DENSITY_FLOOR,
) -> float:
    """The mean negative log predictive density at the truth; lower is better.

    The logarithmic score, ``-log p(y_true)``, is strictly proper and local
    (Gneiting & Raftery 2007). Unlike the CDE loss and the CRPS it is
    unbounded, so one object with no density at its truth dominates the
    mean; the density is therefore clipped below at ``floor`` (see
    :func:`per_object_nll`). Its value depends on the target's units: a
    rescaling of ``y`` by ``a`` shifts it by ``log a``.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.
        floor: Positive density, in the target's inverse units, below which
            the density at the truth is clipped.

    Returns:
        The score, averaged over objects.
    """
    return float(np.mean(per_object_nll(y_true, y_grid, pdfs, floor=floor)))


def per_object_nll(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    *,
    floor: float = NLL_DENSITY_FLOOR,
) -> _typing.FloatArray:
    """Each object's negative log predictive density at its truth.

    The density at the truth is the one the CDE loss reads (see
    :func:`evaluate_grid_at_truth`): the nearest grid point's on a
    trapezoid grid, the bin's on a histogram grid, and zero off the grid.
    It is clipped below at ``floor``, so a zero density scores
    ``-log(floor)`` (about 27.6 for :data:`NLL_DENSITY_FLOOR`), a large
    but finite value.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.
        floor: Positive density, in the target's inverse units, below which
            the density at the truth is clipped.

    Returns:
        ``-log max(p_i(y_true_i), floor)`` for each object, shape (n,).
    """
    _check_floor(floor)
    return _nll_terms(_checked_rows(y_true, y_grid, pdfs, floor))


def per_object_metrics(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    *,
    floor: float = NLL_DENSITY_FLOOR,
) -> tuple[
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
]:
    """Every per-object score of each row, from one normalization.

    Each array equals what its own function returns:
    :func:`per_object_scores` (the CDE terms and PIT values),
    :func:`per_object_crps` and :func:`per_object_nll`. One normalization
    makes this cheaper than calling the three. :func:`summarize_scores`
    turns the arrays of blocks of rows, joined, into the :func:`summarize`
    table.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.
        floor: The NLL's density floor, as in :func:`per_object_nll`.

    Returns:
        A tuple (cde_terms, pit, crps_terms, nll_terms), each of shape (n,).
    """
    _check_floor(floor)
    rows = _checked_rows(y_true, y_grid, pdfs, floor)
    return _cde_terms(rows), rows.pit, _crps_terms(rows), _nll_terms(rows)


def _check_floor(floor: float) -> None:
    """Refuses an NLL floor that is not a positive finite number."""
    if not (np.isfinite(floor) and floor > 0):
        raise ValueError(f"floor must be positive and finite: {floor=}")


@dataclasses.dataclass(frozen=True)
class _Rows:
    """Normalized densities on a grid, and what the metrics read of them.

    The arrays are numpy's or torch's, of the densities' kind.

    Attributes:
        truth: Finite true values, shape (n,).
        centers: Strictly increasing bin centers, shape (g,).
        density: Normalized densities at the centers, shape (n, g).
        pdf_at_truth: The density at each truth, shape (n,), as
            :func:`evaluate_grid_at_truth` reads it.
        pit: The PIT value of each truth, shape (n,).
        edges: The edges of a histogram grid, shape (g + 1,), or None for
            a trapezoid grid.
        floor: The NLL's density floor, in the target's inverse units.
    """

    truth: _typing.FloatArray
    centers: _typing.FloatArray
    density: Any
    pdf_at_truth: Any
    pit: Any
    edges: npt.ArrayLike | None
    floor: float


def _checked_rows(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    floor: float = NLL_DENSITY_FLOOR,
) -> _Rows:
    """The rows of a public metric's arguments, once they are checked.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Bin centers, shape (g,), or a :class:`~lazy.grid.Grid`.
        pdfs: Densities at the centers, shape (n, g); a copy is normalized.
        floor: The NLL's density floor, already checked.

    Returns:
        The rows, as numpy arrays.
    """
    _, bin_edges = _split_grid(y_grid)
    truth = np.asarray(y_true, dtype=float)
    grid, density, pdf_at_truth, pit = evaluate_grid_at_truth(
        truth, y_grid, pdfs
    )
    return _Rows(truth, grid, density, pdf_at_truth, pit, bin_edges, floor)


def _cde_terms(rows: _Rows) -> Any:
    """``integral p_i^2 - 2 p_i(y_true_i)`` of each row, shape (n,)."""
    return (
        _integral_of_square(rows.centers, rows.density, rows.edges)
        - 2.0 * rows.pdf_at_truth
    )


def _nll_terms(rows: _Rows) -> Any:
    """``-log max(p_i(y_true_i), floor)`` of each row, shape (n,)."""
    xp = array_api_compat.array_namespace(rows.pdf_at_truth)
    p = rows.pdf_at_truth
    return -xp.log(xp.where(p < rows.floor, rows.floor, p))


def _crps_terms(rows: _Rows) -> Any:
    """The CRPS of each row, by its grid's convention, shape (n,)."""
    truth, centers, density = rows.truth, rows.centers, rows.density
    if rows.edges is None:
        return _crps_piecewise_linear(
            truth, centers, _grid_cdf(centers, None, density)
        )
    xp = array_api_compat.array_namespace(density)
    edges = np.asarray(rows.edges, dtype=float)
    mass = density * xp.asarray(_bin_widths(edges, centers.size))
    cdf = xp.cumulative_sum(mass, axis=1, include_initial=True)
    return _crps_piecewise_linear(truth, edges, cdf)


def _crps_piecewise_linear(
    truth: _typing.FloatArray,
    nodes: _typing.FloatArray,
    cdf: _typing.FloatArray,
) -> _typing.FloatArray:
    """Exact CRPS of a CDF linear between nodes, 0 before and 1 after them.

    On a piece of width ``w`` where ``F - c`` runs linearly from ``u`` to
    ``v``, ``integral (F - c)^2 = w (u^2 + u v + v^2) / 3``; ``c`` is 0
    below the truth and 1 above it, and the piece holding the truth is split
    there.

    Args:
        truth: True values, shape (n,).
        nodes: Strictly increasing nodes, shape (m,), m >= 2.
        cdf: The CDF at the nodes, shape (n, m), a numpy array or a torch
            tensor.

    Returns:
        The CRPS of each row, of ``cdf``'s kind and shape (n,).
    """
    xp = array_api_compat.array_namespace(cdf)
    widths = np.diff(nodes)
    lower, upper = cdf[:, :-1], cdf[:, 1:]
    below = xp.asarray(widths) * (lower**2 + lower * upper + upper**2) / 3.0
    lower, upper = lower - 1.0, upper - 1.0
    above = xp.asarray(widths) * (lower**2 + lower * upper + upper**2) / 3.0
    below_before = xp.cumulative_sum(below, axis=1, include_initial=True)
    above_before = xp.cumulative_sum(above, axis=1, include_initial=True)
    rows = np.arange(truth.size)
    index = np.clip(
        np.searchsorted(nodes, truth, side="right") - 1, 0, widths.size - 1
    )
    start, stop = nodes[index], nodes[index + 1]
    split = np.clip(truth, start, stop)
    cdf_start, cdf_stop = cdf[rows, index], cdf[rows, index + 1]
    cdf_split = cdf_start + (cdf_stop - cdf_start) * xp.asarray(
        split - start
    ) / xp.asarray(stop - start)
    left = (
        xp.asarray(split - start)
        * (cdf_start**2 + cdf_start * cdf_split + cdf_split**2)
        / 3.0
    )
    right = (
        xp.asarray(stop - split)
        * (
            (cdf_split - 1.0) ** 2
            + (cdf_split - 1.0) * (cdf_stop - 1.0)
            + (cdf_stop - 1.0) ** 2
        )
        / 3.0
    )
    after = above_before[:, -1] - above_before[rows, index + 1]
    outside = np.maximum(nodes[0] - truth, 0.0) + np.maximum(
        truth - nodes[-1], 0.0
    )
    return (
        below_before[rows, index] + left + right + after + xp.asarray(outside)
    )


@dataclasses.dataclass(frozen=True)
class _Metric:
    """A score of densities on a grid, lower is better.

    Attributes:
        terms: The function of each row's term, whose mean is the score.
        label: The score's name in prose, such as ``"CRPS"``.
        units: The units of a term, such as ``"target units"``.
    """

    terms: Callable[[_Rows], Any]
    label: str
    units: str


_METRICS: dict[str, _Metric] = {
    "cde_loss": _Metric(_cde_terms, "CDE loss", "inverse target units"),
    "crps": _Metric(_crps_terms, "CRPS", "target units"),
    "nll": _Metric(_nll_terms, "NLL", "nats"),
}
"""Each score of densities on a grid, by name. :func:`_row_terms` computes
the terms from here, and :func:`lazy.interp.explain` names and orients its
attributions from here; :func:`summarize_scores` names its columns itself."""

DENSITY_SCORES: tuple[str, ...] = tuple(_METRICS)
"""The scores :func:`density_scorer` accepts, each lower-is-better."""


def _row_terms(
    truth: _typing.FloatArray,
    grid: grid_lib.Grid,
    density: Any,
    names: Sequence[str],
) -> tuple[Any, dict[str, Any]]:
    """The PIT values and the named scores' terms of densities on a grid.

    Args:
        truth: Finite true values, shape (n,).
        grid: The grid the densities are on.
        density: Densities at its centers, shape (n, grid.n_bins): a numpy
            array, of which a float64 copy is normalized, or a torch tensor,
            whose autograd graph the terms keep.
        names: Keys of :data:`_METRICS`.

    Returns:
        A tuple (pit, terms): the PIT values, and each named score's terms
        by name, with the default NLL floor, each of ``density``'s kind and
        shape (n,).
    """
    if not array_api_compat.is_torch_array(density):
        density = np.array(density, dtype=np.float64)
    centers, edges = grid.centers, grid.histogram_edges
    density = _normalized(centers, edges, density)
    pdf_at_truth, pit = _at_truth(truth, centers, edges, density)
    rows = _Rows(
        truth, centers, density, pdf_at_truth, pit, edges, NLL_DENSITY_FLOOR
    )
    return pit, {name: _METRICS[name].terms(rows) for name in names}


def _negated_mean(terms: _typing.FloatArray) -> float:
    """Minus the mean of a score's terms, so that higher is better.

    Args:
        terms: Each row's term of a lower-is-better score, shape (n,).

    Returns:
        Minus their mean.
    """
    return -float(np.mean(terms))


# --------------------------------------------------------------------------
# scikit-learn scorers
# --------------------------------------------------------------------------


def density_scorer(
    score: str = "crps", y_grid: grid_lib.GridLike = None
) -> Callable[[Any, Any, npt.ArrayLike], float]:
    """A scikit-learn scorer for one score of the predicted densities.

    scikit-learn's own scorers score ``predict``, a point estimate. This
    one scores the whole distribution, for ``GridSearchCV(scoring=...)``,
    ``cross_val_score`` or ``permutation_importance``::

        inspection.permutation_importance(
            model, X, y, scoring=metrics.density_scorer("crps")
        )

    Each call of the scorer predicts ``X`` once, and computes only its own
    score. The estimator must be a model or a
    :class:`~lazy.pipeline.LazyPipeline`, not a scikit-learn ``Pipeline``
    or a search object around one.

    Args:
        score: One of :data:`DENSITY_SCORES`: ``"cde_loss"``
            (:func:`cde_loss`), ``"crps"`` (:func:`crps`) or ``"nll"``
            (:func:`nll`).
        y_grid: The grid to score on; ``None`` for the estimator's default.
            Pass one grid to compare estimators whose default grids differ.

    Returns:
        A picklable ``scorer(estimator, X, y)`` that returns minus the
        score, so that higher is better, as scikit-learn expects.

    Raises:
        ValueError: If ``score`` is not one of :data:`DENSITY_SCORES`, or
            ``y_grid`` is not a grid.
    """
    if score not in DENSITY_SCORES:
        raise ValueError(f"score must be one of {DENSITY_SCORES}: {score=}")
    if y_grid is not None and not (
        isinstance(y_grid, str) and y_grid == grid_lib.NATIVE
    ):
        y_grid = grid_lib.as_grid(y_grid)
    return functools.partial(_negative_score, score=score, y_grid=y_grid)


def _negative_score(
    estimator: Any,
    X: Any,  # noqa: GS030 - scikit-learn's X, y.
    y: npt.ArrayLike,
    *,
    score: str,
    y_grid: grid_lib.GridLike,
) -> float:
    """Minus ``estimator``'s ``score`` of ``X`` and ``y``."""
    if not hasattr(estimator, "_row_scores"):
        raise TypeError(
            "density_scorer needs a lazy model or a LazyPipeline: got"
            f" {estimator!r}"
        )
    rows = estimator._row_scores(X, y, y_grid, (score,))  # noqa: SLF001 - lazy's own estimators.
    return _negated_mean(rows.terms[score])


# --------------------------------------------------------------------------
# Class probabilities
# --------------------------------------------------------------------------

Unseen: TypeAlias = Literal["raise", "floor"]
"""What the class scores do with a true label outside the classes."""

UNSEEN: tuple[str, ...] = ("raise", "floor")
"""The accepted values of ``unseen``: ``"raise"`` refuses such a label, and
``"floor"`` scores it as a class of probability 0, with a warning (the log
loss at :data:`NLL_DENSITY_FLOOR`; the RPS, which needs the label's rank
among the classes, is NaN). A missing label (None or NaN) is refused
either way."""

CLASS_SCORES: tuple[str, ...] = ("cde_loss", "brier", "log_loss", "rps")
"""The proper scores of class probabilities, each lower-is-better.

``cde_loss`` is :func:`class_cde_loss`, ``brier`` :func:`brier_score`,
``log_loss`` :func:`log_loss`, and ``rps`` :func:`ranked_probability_score`,
for ordinal classes only.
"""

CLASS_COUNTERPARTS: dict[str, str] = {
    "cde_loss": "cde_loss",
    "nll": "log_loss",
    "crps": "rps",
}
"""The class score that stands for each of :data:`DENSITY_SCORES`.

Each is the density score under the counting measure on the classes: the
CDE loss is ``sum_k p_k^2 - 2 p_y``, the NLL is the log loss, and the CRPS
of the class CDF over ordered classes one unit apart is the RPS. A
classifier's ``score`` and :func:`density_scorer` score by these.
"""

ECE_BINS = 15
"""The equal-count bins :func:`expected_calibration_error` uses by default."""


def class_cde_loss(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    unseen: Unseen = "raise",
) -> float:
    """The CDE loss of class probabilities; lower is better.

    The CDE loss of :func:`cde_loss` under the counting measure:
    ``mean_i [sum_k p_ik^2 - 2 p_i(y_i)]``, which is exactly the Brier
    score minus 1 (:func:`brier_score`). A classifier's ``score`` is minus
    this, as a regressor's is minus :func:`cde_loss`.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,), as a model's
            ``classes_``; None for the codes 0 to K - 1.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The loss, averaged over objects, in [-1, 1].

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    return _mean_class_score(
        "cde_loss", y_true, probabilities, classes, unseen=unseen
    )


def brier_score(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    unseen: Unseen = "raise",
) -> float:
    """The Brier score of class probabilities; lower is better.

    ``mean_i sum_k (p_ik - 1{y_i = k})^2``, over all K classes (Brier
    1950), in [0, 2]. It is scikit-learn's
    ``brier_score_loss(..., scale_by_half=False)``; on two classes,
    scikit-learn's default halves it.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The score, averaged over objects.

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    return _mean_class_score(
        "brier", y_true, probabilities, classes, unseen=unseen
    )


def log_loss(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    floor: float = NLL_DENSITY_FLOOR,
    unseen: Unseen = "raise",
) -> float:
    """The mean negative log-probability of the true class; lower is better.

    The class counterpart of :func:`nll`: ``-log max(p_i(y_i), floor)``,
    averaged over objects. It is scikit-learn's ``log_loss`` wherever no
    true class has a probability below ``floor``.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        floor: Positive probability below which that of the true class is
            clipped.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The score, averaged over objects, in nats.

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    return _mean_class_score(
        "log_loss", y_true, probabilities, classes, floor=floor, unseen=unseen
    )


def ranked_probability_score(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
) -> float:
    """The ranked probability score of ordered classes; lower is better.

    ``mean_i sum_{k < K} (F_ik - 1{y_i <= k})^2``, with ``F_ik`` the
    probability of class ``k`` or a lower one (Epstein 1969), unnormalized:
    the CRPS (:func:`crps`) of the class CDF over classes one unit apart.
    The columns are taken to be in the classes' order.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K),
            the classes in increasing order; each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.

    Returns:
        The score, averaged over objects.

    Raises:
        ValueError: If a label is outside ``classes``, or the shapes
            disagree.
    """
    return _mean_class_score("rps", y_true, probabilities, classes)


def per_object_class_scores(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    ordered: bool = False,
    floor: float = NLL_DENSITY_FLOOR,
    unseen: Unseen = "raise",
) -> dict[str, _typing.FloatArray]:
    """Each object's term of every proper class score.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        ordered: Whether the classes are ordinal, in the order given,
            which adds the RPS.
        floor: The log loss's probability floor, as in :func:`log_loss`.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`. The RPS refuses one either way.

    Returns:
        The terms of each name in :data:`CLASS_SCORES` (``rps`` only when
        ``ordered``), each of shape (n,).

    Raises:
        ValueError: If a label is outside ``classes`` and may not be, or
            the shapes disagree.
    """
    names = CLASS_SCORES if ordered else CLASS_SCORES[:-1]
    codes, probabilities = _class_rows(
        y_true, probabilities, classes, unseen, floor
    )
    return _class_terms(probabilities, codes, names, floor=floor)


def accuracy(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    unseen: Unseen = "raise",
) -> float:
    """The share of objects whose most probable class is the true one.

    The first class of a tie is the one predicted, as a model's
    ``predict`` takes it.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K).
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The accuracy, in [0, 1]; higher is better.

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    codes, checked = _class_rows(y_true, probabilities, classes, unseen)
    return float(np.mean(_correct(checked, codes)))


def balanced_accuracy(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    unseen: Unseen = "raise",
) -> float:
    """The mean over the true classes of the share predicted correctly.

    The recall of each label in ``y_true``, averaged with equal weight, as
    scikit-learn's ``balanced_accuracy_score`` takes it, so that a rare
    class counts as much as a common one. A label outside ``classes`` is
    never predicted, so its recall is 0.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K).
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The balanced accuracy, in [0, 1]; higher is better.

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    codes, checked = _class_rows(y_true, probabilities, classes, unseen)
    return _balanced_accuracy(_correct(checked, codes), y_true)


def expected_calibration_error(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    n_bins: int = ECE_BINS,
    unseen: Unseen = "raise",
) -> float:
    """How far the top class's probability is from its accuracy; lower wins.

    The objects are sorted by the probability of their most probable class
    and split into at most ``n_bins`` bins of about equal count: each edge
    of :func:`numpy.array_split`'s equal split moves down to the first
    object of its probability, so that objects of equal probability share
    a bin, and the error does not depend on the order of the rows. In
    each bin the mean of that probability is compared with the share of
    its objects whose most probable class is the true one:
    ``sum_b (n_b / n) |accuracy_b - confidence_b|``.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        n_bins: The number of bins, a positive int; fewer objects give
            one bin each.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`.

    Returns:
        The calibration error, in [0, 1].

    Raises:
        ValueError: If ``n_bins`` is not a positive int, a label is
            outside ``classes`` under ``unseen="raise"``, or the shapes
            disagree.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive int: {n_bins=}")
    codes, checked = _class_rows(y_true, probabilities, classes, unseen)
    return _calibration_error(checked, codes, n_bins)


def summarize_classes(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None = None,
    *,
    ordered: bool = False,
    label: str | None = None,
    unseen: Unseen = "raise",
) -> pd.DataFrame:
    """Every class score of class probabilities, as a one-row table.

    The columns are ``n``, ``n_classes``, the means of each of
    :data:`CLASS_SCORES` (``rps`` NaN unless ``ordered``), ``accuracy``,
    ``balanced_accuracy`` and ``ece`` (:func:`expected_calibration_error`).
    A classifier's ``evaluate`` gives this table.

    Args:
        y_true: The true labels, shape (n,): labels of ``classes``.
        probabilities: Each row's probability of each class, shape (n, K);
            each row is normalized here.
        classes: The label of each column, shape (K,); None for the codes
            0 to K - 1.
        ordered: Whether the classes are ordinal, in the order given.
        label: Model name for a leading ``model`` column; no such column
            when ``None``.
        unseen: What to do with a label outside ``classes``; see
            :data:`UNSEEN`. One warning covers the table.

    Returns:
        The one-row table.

    Raises:
        ValueError: If a label is outside ``classes`` under
            ``unseen="raise"``, or the shapes disagree.
    """
    codes, checked = _class_rows(y_true, probabilities, classes, unseen)
    names = CLASS_SCORES if ordered else CLASS_SCORES[:-1]
    terms = _class_terms(checked, codes, names)
    correct = _correct(checked, codes)
    row: dict[str, object] = {}
    if label is not None:
        row["model"] = label
    row["n"] = len(codes)
    row["n_classes"] = checked.shape[1]
    for name in CLASS_SCORES:
        row[name] = float(np.mean(terms[name])) if name in terms else np.nan
    row["accuracy"] = float(np.mean(correct))
    row["balanced_accuracy"] = _balanced_accuracy(correct, y_true)
    row["ece"] = _calibration_error(checked, codes, ECE_BINS)
    return pd.DataFrame([row])


def _correct(
    probabilities: _typing.FloatArray, codes: _typing.IntArray
) -> npt.NDArray[np.bool_]:
    """Whether each row's most probable class, the first of ties, is true."""
    return np.argmax(probabilities, axis=1) == codes


def _balanced_accuracy(
    correct: npt.NDArray[np.bool_], y_true: npt.ArrayLike
) -> float:
    """The mean over the labels of ``y_true`` of the share ``correct``."""
    groups, _ = pd.factorize(np.asarray(_inputs.class_values(y_true)))
    recall = np.bincount(groups, weights=correct) / np.bincount(groups)
    return float(np.mean(recall))


def _calibration_error(
    probabilities: _typing.FloatArray, codes: _typing.IntArray, n_bins: int
) -> float:
    """:func:`expected_calibration_error` of checked rows."""
    top = np.argmax(probabilities, axis=1)
    confidence = probabilities[np.arange(len(top)), top]
    correct = (top == codes).astype(np.float64)
    order = np.argsort(confidence, kind="stable")
    ranked = confidence[order]
    n_rows = len(order)
    # array_split's edges, each moved to the start of its run of ties.
    size, extra = divmod(n_rows, min(n_bins, n_rows))
    edges = np.arange(1, min(n_bins, n_rows)) * size + np.minimum(
        np.arange(1, min(n_bins, n_rows)), extra
    )
    edges = np.unique(np.searchsorted(ranked, ranked[edges], side="left"))
    error = 0.0
    for rows in np.split(order, edges[edges > 0]):
        error += len(rows) * abs(correct[rows].mean() - confidence[rows].mean())
    return error / n_rows


def _class_terms(
    probabilities: Any,
    codes: _typing.IntArray,
    names: Sequence[str],
    *,
    floor: float = NLL_DENSITY_FLOOR,
) -> dict[str, Any]:
    """The named class scores' terms, for numpy's arrays or torch's.

    Args:
        probabilities: Normalized probabilities, shape (n, K): a numpy
            array, or a torch tensor whose autograd graph the terms keep.
        codes: Each row's true class, in [0, K), or -1 for one outside
            the classes, shape (n,).
        names: Names of :data:`CLASS_SCORES`; ``rps`` is NaN for a code
            of -1.
        floor: The log loss's probability floor.

    Returns:
        Each named score's terms by name, of ``probabilities``' kind and
        shape (n,).
    """
    xp = array_api_compat.array_namespace(probabilities)
    seen = codes >= 0
    onehot = np.zeros(tuple(probabilities.shape))
    onehot[np.flatnonzero(seen), codes[seen]] = 1.0
    truth = _arrays.constant(onehot, probabilities)
    p_true = xp.sum(probabilities * truth, axis=1)
    terms: dict[str, Any] = {}
    for name in names:
        if name == "cde_loss":
            terms[name] = xp.sum(probabilities**2, axis=1) - 2.0 * p_true
        elif name == "brier":
            # An unseen label's own column, absent here, adds (0 - 1)^2.
            unseen = _arrays.constant((~seen).astype(np.float64), p_true)
            terms[name] = xp.sum((probabilities - truth) ** 2, axis=1) + unseen
        elif name == "log_loss":
            terms[name] = -xp.log(_arrays.clip(p_true, floor))
        elif name == "rps":
            below = xp.cumulative_sum(probabilities - truth, axis=1)
            # An unseen label has no rank among the classes: NaN.
            rankless = _arrays.constant(np.where(seen, 0.0, np.nan), p_true)
            terms[name] = xp.sum(below[:, :-1] ** 2, axis=1) + rankless
        else:
            raise ValueError(f"unknown class score {name!r}")
    return terms


def _mean_class_score(
    name: str,
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None,
    *,
    floor: float = NLL_DENSITY_FLOOR,
    unseen: Unseen = "raise",
) -> float:
    """The mean of one class score's terms."""
    codes, checked = _class_rows(y_true, probabilities, classes, unseen, floor)
    terms = _class_terms(checked, codes, [name], floor=floor)
    return float(np.mean(terms[name]))


def _class_rows(
    y_true: npt.ArrayLike,
    probabilities: npt.ArrayLike,
    classes: npt.ArrayLike | None,
    unseen: str,
    floor: float = NLL_DENSITY_FLOOR,
) -> tuple[_typing.IntArray, _typing.FloatArray]:
    """The class of each row, and the probabilities checked and normalized.

    Args:
        y_true: The true labels, shape (n,).
        probabilities: The probabilities, shape (n, K).
        classes: The labels of the columns, shape (K,), or None for codes.
        unseen: One of :data:`UNSEEN`.
        floor: The log loss's probability floor, checked here.

    Returns:
        A tuple (codes, probabilities): each row's column, -1 for a label
        outside ``classes`` (under ``"floor"``, with a warning), shape (n,),
        and the probabilities as float64 rows that sum to one, (n, K).

    Raises:
        ValueError: If ``unseen`` or ``floor`` is not valid, the shapes
            disagree, a probability is negative or not finite, a row sums
            to 0, or a label is outside ``classes`` under ``"raise"``.
    """
    if unseen not in UNSEEN:
        raise ValueError(f"unseen must be one of {UNSEEN}: {unseen=}")
    _check_floor(floor)
    p = np.array(probabilities, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probabilities must have shape (n, K): {p.shape=}")
    if not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("probabilities must be finite and non-negative")
    totals = p.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("every row of probabilities needs a positive sum")
    p /= totals
    labels = np.arange(p.shape[1]) if classes is None else np.asarray(classes)
    if labels.shape != (p.shape[1],):
        raise ValueError(
            f"classes must label the {p.shape[1]} columns: {labels.shape=}"
        )
    values = np.asarray(_inputs.class_values(y_true, len(p)))
    if pd.isna(values).any():
        raise ValueError(
            "y contains missing labels (None or NaN); a label must be one "
            "of the classes"
        )
    codes = pd.Index(labels, dtype=object).get_indexer(
        pd.Index(values, dtype=object)
    )
    outside = codes < 0
    if outside.any():
        found = list(dict.fromkeys(values[outside].tolist()))
        if unseen == "raise":
            raise ValueError(
                f"y has labels {found} outside the classes {labels.tolist()};"
                " pass unseen='floor' to score them as classes of probability"
                " 0"
            )
        _warnings.warn(
            f"{int(outside.sum())} rows have labels {found} outside the "
            f"classes {labels.tolist()}; they are scored as classes of "
            "probability 0",
            _warnings.LazyWarning,
        )
    return codes.astype(np.intp), p


# --------------------------------------------------------------------------
# Quantile predictions
# --------------------------------------------------------------------------


def pinball_loss(
    y_true: npt.ArrayLike,
    quantiles: npt.ArrayLike,
    levels: npt.ArrayLike,
) -> float:
    """The mean pinball (quantile) loss of predicted quantiles; lower is better.

    ``rho_tau(u) = max(tau * u, (tau - 1) * u)`` with ``u = y_true - q``
    is the loss whose expectation the ``tau`` quantile minimises (Koenker &
    Bassett 1978); it is averaged over objects and levels. At
    ``tau = 0.5`` it is half the absolute error, and twice its average over
    all levels in (0, 1) is the CRPS. Takes the output of
    ``model.predict_quantiles(X, levels)`` as it is.

    Args:
        y_true: Finite true values, shape (n,).
        quantiles: Finite predicted quantiles, shape (n, k), column ``j``
            at ``levels[j]``; or shape (n,) for a single level.
        levels: Cumulative probabilities within [0, 1], shape (k,); a
            scalar (or shape (1,)) with one-dimensional ``quantiles``.

    Returns:
        The loss, averaged over objects and levels, in the target's units.
    """
    truth = np.asarray(y_true, dtype=float)
    predicted = np.asarray(quantiles, dtype=float)
    tau = _inputs.check_levels(levels, name="levels")
    if truth.ndim != 1:
        raise ValueError(f"y_true must be 1D: {truth.shape=}")
    if predicted.ndim == 1:
        predicted = predicted[:, None]
    if predicted.ndim != 2:
        raise ValueError(
            "expected quantiles shape (n, k) or (n,) and levels shape (k,): "
            f"{predicted.shape=}, {tau.shape=}"
        )
    if predicted.shape != (truth.size, tau.size):
        raise ValueError(
            "quantiles must have one row per truth and one column per "
            f"level: {predicted.shape=}, {truth.shape=}, {tau.shape=}"
        )
    if not (np.isfinite(truth).all() and np.isfinite(predicted).all()):
        raise ValueError("non-finite values supplied")
    residual = truth[:, None] - predicted
    return float(np.mean(np.maximum(tau * residual, (tau - 1.0) * residual)))


# --------------------------------------------------------------------------
# PIT statistics
# --------------------------------------------------------------------------


def anderson_darling_dc1(
    pit: npt.ArrayLike, vmin: float = 0.05, vmax: float = 0.95
) -> float:
    """DC1's Anderson-Darling statistic of the PIT sample.

    The statistic diverges at 0 and 1, so DC1 discards PIT values outside
    ``(vmin, vmax)`` and tests the survivors against ``U(vmin, vmax)``
    (``individual_metrics.EvaluateMetric.AD``, which calls
    ``skgof.ad_test``).

    Args:
        pit: PIT values, shape (n,).
        vmin: Lower cut; values at or below it are discarded.
        vmax: Upper cut; values at or above it are discarded.

    Returns:
        The statistic, or NaN when no value survives the cuts.
    """
    values = np.asarray(pit, dtype=float)
    kept = np.sort(values[(values > vmin) & (values < vmax)])
    n = kept.size
    if n == 0:
        return float("nan")
    u = np.clip((kept - vmin) / (vmax - vmin), 1e-15, 1.0 - 1e-15)
    i = np.arange(1, n + 1)
    return float(-n - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1]))))


def pit_statistics(pit: npt.ArrayLike, n_bins: int = 20) -> dict[str, float]:
    """Goodness-of-fit of the PIT sample against U(0, 1), several ways.

    A well-calibrated set of PDFs has uniform PIT values. Each statistic is
    sensitive to a different departure, which is why DC1 quotes all of them:
    KS to the largest CDF gap, CvM and AD to the whole shape (AD weighted
    towards the tails), KL to the binned histogram, and ``pit_outlier_rate``
    to the spikes at 0 and 1 that mark catastrophic failures.

    Args:
        pit: PIT values, non-empty, shape (n,).
        n_bins: Number of histogram bins on [0, 1] for the KL divergence.

    Returns:
        A dict with the :class:`PDFMetrics` PIT fields (``pit_ks``,
        ``pit_ks_pvalue``, ``pit_cvm``, ``pit_ad1``, ``pit_ad2``,
        ``pit_rmse``, ``pit_kl``, ``pit_outlier_rate``).
    """
    values = np.asarray(pit, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("pit must be a non-empty 1D array")
    ks = stats.kstest(values, "uniform")
    cvm = stats.cramervonmises(values, "uniform")
    ordered = np.sort(values)
    ideal = (np.arange(1, values.size + 1) - 0.5) / values.size
    counts, _ = np.histogram(values, bins=n_bins, range=(0.0, 1.0))
    probabilities = counts / counts.sum()
    nonzero = probabilities > 0
    return {
        "pit_ks": float(ks.statistic),
        "pit_ks_pvalue": float(ks.pvalue),
        "pit_cvm": float(cvm.statistic),
        "pit_ad1": anderson_darling_dc1(values, *AD_CUTS[0]),
        "pit_ad2": anderson_darling_dc1(values, *AD_CUTS[1]),
        "pit_rmse": float(np.sqrt(np.mean((ordered - ideal) ** 2))),
        "pit_kl": float(
            np.sum(
                probabilities[nonzero] * np.log(probabilities[nonzero] * n_bins)
            )
        ),
        "pit_outlier_rate": float(
            np.mean((values < PIT_EXTREME) | (values > 1.0 - PIT_EXTREME))
        ),
    }


def pdf_metrics(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
) -> tuple[PDFMetrics, _typing.FloatArray]:
    """Scores grid PDFs with the CDE loss, the PIT statistics, CRPS and NLL.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.

    Returns:
        A tuple (metrics, pit) -- the metric bundle and the per-object PIT
        values, shape (n,).
    """
    terms, pit, crps_terms, nll_terms = per_object_metrics(y_true, y_grid, pdfs)
    return _pdf_metrics_from(terms, pit, crps_terms, nll_terms), pit


def _pdf_metrics_from(
    cde_terms: _typing.FloatArray,
    pit: _typing.FloatArray,
    crps_terms: _typing.FloatArray | None,
    nll_terms: _typing.FloatArray | None,
) -> PDFMetrics:
    """The PDF metric bundle from the per-object scores; NaN for a None."""
    return PDFMetrics(
        n=int(pit.size),
        cde_loss=float(np.mean(cde_terms)),
        **pit_statistics(pit),
        crps=_mean_or_nan(crps_terms, pit.size, "crps_terms"),
        nll=_mean_or_nan(nll_terms, pit.size, "nll_terms"),
    )


def _mean_or_nan(terms: npt.ArrayLike | None, n: int, name: str) -> float:
    """The mean of ``n`` per-object terms, or NaN when there are none."""
    if terms is None:
        return float("nan")
    values = np.asarray(terms, dtype=float)
    if values.shape != (n,):
        raise ValueError(
            f"{name} must have one value per object: {values.shape=}, {n=}"
        )
    return float(np.mean(values))


def evaluate_grid_pdfs(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    point: str = _warnings.POINT_DEFAULT,
    *,
    scale: Scale = "none",
) -> tuple[PointMetrics, PDFMetrics, _typing.FloatArray]:
    """Convenience: point metrics from a PDF reduction plus the PDF metrics.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.
        point: The reduction to score as the point estimate: a key of
            :func:`grid_point_estimates` (``"mode"``, ``"peak_mean"``,
            ``"mean"`` or ``"median"``). The default is ``"mode"`` until
            lazy 0.8.0, which changes it to ``"median"``; leaving it out
            warns.
        scale: How the point metrics scale residuals: ``"none"`` (the
            default) or ``"1+y"`` (DC1's); see :func:`point_metrics`.

    Returns:
        A tuple (point_metrics, pdf_metrics, pit) -- the point statistics of
        the chosen reduction, the PDF metric bundle and the per-object PIT
        values, shape (n,).
    """
    point = _warnings.resolve_default(point, "point", "median")
    estimate = _checked_point_estimate(y_grid, pdfs, point)
    distribution, pit = pdf_metrics(y_true, y_grid, pdfs)
    return (
        point_metrics(y_true, estimate, scale=scale),
        distribution,
        pit,
    )


def summarize(
    y_true: npt.ArrayLike,
    y_grid: grid_lib.Grid | npt.ArrayLike,
    pdfs: npt.ArrayLike,
    point: str = _warnings.POINT_DEFAULT,
    label: str | None = None,
    *,
    scale: Scale = "none",
) -> pd.DataFrame:
    """Every point and PDF metric as a one-row table.

    Built for stacking: ``pd.concat([summarize(..., label=name) for ...])``
    gives the comparison table that the tutorials and the paper both report.

    Args:
        y_true: Finite true values, one per PDF, shape (n,).
        y_grid: Strictly increasing bin centers, shape (g,), or the
            :class:`~lazy.grid.Grid` itself (see the module docstring).
        pdfs: Densities at those centers, shape (n, g); normalized here.
        point: The point-estimate reduction, as in
            :func:`evaluate_grid_pdfs`, with the same default and warning.
        label: Model name for a leading ``model`` column; no such column
            when ``None``.
        scale: How the point metrics scale residuals: ``"none"`` (the
            default) for plain residuals, or ``"1+y"`` for DC1's
            photometric-redshift convention; see :func:`point_metrics`.

    Returns:
        A one-row table -- ``model`` (if labeled), ``point_estimate``,
        ``scale``, the other :class:`PointMetrics` fields and the
        :class:`PDFMetrics` fields other than ``n`` (``crps`` and ``nll``
        last).

    Examples:
        >>> y = np.array([0.5, 1.0])
        >>> grid = np.linspace(0.005, 1.995, 200)
        >>> pdfs = np.ones((2, 200))
        >>> table = summarize(y, grid, pdfs, point="mode", label="uniform")
        >>> table["model"].tolist()
        ['uniform']
    """
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}: {scale=}")
    point = _warnings.resolve_default(point, "point", "median")
    estimate = _checked_point_estimate(y_grid, pdfs, point)
    cde_terms, pit, crps_terms, nll_terms = per_object_metrics(
        y_true, y_grid, pdfs
    )
    return summarize_scores(
        y_true,
        estimate,
        cde_terms,
        pit,
        point=point,
        label=label,
        scale=scale,
        crps_terms=crps_terms,
        nll_terms=nll_terms,
    )


def summarize_scores(
    y_true: npt.ArrayLike,
    y_pred: npt.ArrayLike,
    cde_terms: npt.ArrayLike,
    pit: npt.ArrayLike,
    point: str = "mode",
    label: str | None = None,
    *,
    scale: Scale = "none",
    crps_terms: npt.ArrayLike | None = None,
    nll_terms: npt.ArrayLike | None = None,
) -> pd.DataFrame:
    """The :func:`summarize` table from per-object pieces.

    For data too large to hold as one ``(n, g)`` array: compute the point
    estimates and :func:`per_object_metrics` a block of rows at a time, join
    them, and pass them here. The table is the one :func:`summarize` gives
    on the whole array; a score left out gives a NaN column.

    Args:
        y_true: Finite true values, shape (n,).
        y_pred: The point estimates, shape (n,).
        cde_terms: Each object's CDE-loss term, shape (n,).
        pit: Each object's PIT value, shape (n,).
        point: The name of the point estimate, for the table.
        label: Model name for a leading ``model`` column; no such column
            when ``None``.
        scale: How the point metrics scale residuals; see
            :func:`point_metrics`.
        crps_terms: Each object's CRPS, shape (n,); ``None`` for a NaN
            ``crps`` column.
        nll_terms: Each object's negative log density at the truth, shape
            (n,); ``None`` for a NaN ``nll`` column.

    Returns:
        The one-row table :func:`summarize` describes.
    """
    point_metrics_ = point_metrics(y_true, y_pred, scale=scale)
    pdf_metrics_ = _pdf_metrics_from(
        np.asarray(cde_terms, dtype=float),
        np.asarray(pit, dtype=float),
        None if crps_terms is None else np.asarray(crps_terms, dtype=float),
        None if nll_terms is None else np.asarray(nll_terms, dtype=float),
    )
    row: dict[str, object] = {}
    if label is not None:
        row["model"] = label
    row["point_estimate"] = point
    point_row = point_metrics_.as_dict()
    row["scale"] = point_row.pop("scale")
    row.update(point_row)
    row.update({k: v for k, v in pdf_metrics_.as_dict().items() if k != "n"})
    return pd.DataFrame([row])


# --------------------------------------------------------------------------
# Histogram grids: densities constant across each bin
# --------------------------------------------------------------------------


class _Centers(np.ndarray):
    """Bin centers that carry the edges of their histogram densities.

    The metrics pass them to one another, and the plots to the metrics, in
    place of a grid: a :class:`~lazy.grid.Grid` cannot hold centers that are
    not the midpoints of its edges, which the plots allow.
    """

    edges: _typing.FloatArray | None


def _with_edges(
    centers: npt.ArrayLike, edges: npt.ArrayLike | None
) -> _Centers:
    """Marks ``centers`` with ``edges``, or with None for a trapezoid grid."""
    marked = np.asarray(centers, dtype=float).view(_Centers)
    marked.edges = None if edges is None else np.asarray(edges, dtype=float)
    return marked


def _split_grid(
    y_grid: grid_lib.Grid | npt.ArrayLike,
) -> tuple[npt.ArrayLike, npt.ArrayLike | None]:
    """Returns the centers and histogram edges of a Grid or bare centers.

    A :class:`~lazy.grid.Grid` gives its centers and, when it is
    histogram-normalized, its edges, so its own convention scores it. Bare
    centers have no edges, unless :func:`_with_edges` marked them.
    """
    if isinstance(y_grid, _Centers):
        return np.asarray(y_grid), y_grid.edges
    if isinstance(y_grid, grid_lib.Grid):
        return y_grid.centers, y_grid.histogram_edges
    return y_grid, None


def _bin_widths(bin_edges: npt.ArrayLike, n_bins: int) -> _typing.FloatArray:
    """The widths of ``n_bins`` bins from their strictly increasing edges."""
    edges = np.asarray(bin_edges, dtype=float)
    if edges.ndim != 1 or edges.size != n_bins + 1:
        raise ValueError(
            f"histogram edges must have one more entry than the grid: "
            f"{edges.shape=}, {n_bins=}"
        )
    widths = np.diff(edges)
    if not np.all(widths > 0):
        raise ValueError("histogram edges must be strictly increasing")
    return widths


def _integral_of_square(
    grid: _typing.FloatArray, density: Any, bin_edges: npt.ArrayLike | None
) -> Any:
    """The integral of p(y)^2 per row, by each grid convention.

    For numpy's or torch's densities, of their kind.
    """
    if bin_edges is None:
        return _trapezoid(density**2, grid)
    xp = array_api_compat.array_namespace(density)
    return (density**2) @ xp.asarray(_bin_widths(bin_edges, grid.size))


def _histogram_at_truth(
    truth: _typing.FloatArray,
    bin_edges: npt.ArrayLike,
    density: _typing.FloatArray,
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Returns a tuple (density at the truth, PIT) for a histogram grid.

    The density is that of the bin holding the truth, zero outside the
    edges (the last edge belongs to the last bin, as in ``np.histogram``);
    the PIT is the mass below the truth, linear within its bin. This
    is the exact scoring of a bar distribution. For numpy's or torch's
    densities, of their kind.
    """
    xp = array_api_compat.array_namespace(density)
    edges = np.asarray(bin_edges, dtype=float)
    widths = _bin_widths(edges, density.shape[1])
    mass = density * xp.asarray(widths)
    below = xp.cumulative_sum(mass, axis=1) - mass
    rows = np.arange(truth.size)
    index = np.clip(
        np.searchsorted(edges, truth, side="right") - 1, 0, widths.size - 1
    )
    inside = (truth >= edges[0]) & (truth <= edges[-1])
    pdf_at_truth = xp.where(xp.asarray(inside), density[rows, index], 0.0)
    fraction = np.clip((truth - edges[index]) / widths[index], 0.0, 1.0)
    pit = below[rows, index] + mass[rows, index] * xp.asarray(fraction)
    return pdf_at_truth, _pit(pit, truth < edges[0], truth >= edges[-1])
