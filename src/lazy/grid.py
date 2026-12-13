# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Grids: the output format every :mod:`lazy` estimator writes onto.

A conditional density estimate here is always a table: one row per object,
one column per bin of the target, holding a *density* (not a probability) at the
bin center. :class:`Grid` owns the bin edges, so the same object gives
you the centers the metrics integrate over, the edges that mass-conserving
rebinning needs, and the normalization convention.

The grid is an input, not a constant. Nothing in the library requires a
uniform grid or a particular number of bins -- in particular the "at most ten
classes" limit of TabFM's classifier constrains the *hierarchy* it builds
internally, never the grid you ask for output on (:mod:`lazy.models.tabfm`).
The LSST DESC Data Challenge's own grid, which its published numbers need,
is :data:`lazy.datasets.DC1_GRID`.

Normalization is trapezoidal over the bin centers by default, until lazy
0.8.0 changes the default to ``"histogram"``: a :class:`Grid` built without
``normalization`` warns. Trapezoidal is the ``qp`` and DC1 convention, and
it is what :func:`lazy.metrics.cde_loss` integrates with. Native grids,
whose bins are far from uniform, are ``"histogram"``-normalized instead
(constant density across each bin); pass the :class:`Grid` itself to the
:mod:`lazy.metrics` functions and they score its densities by its own
convention.

Typical usage example:

  grid = Grid.linear(0.0, 3.0, 300, normalization="trapezoid")
  densities = grid.normalize(raw_densities)
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal, TypeAlias

import numpy as np
import numpy.typing as npt

from lazy import _typing
from lazy import _warnings
from lazy import metrics

__all__ = [
    "NATIVE",
    "NORMALIZATIONS",
    "GridLike",
    "Grid",
    "as_grid",
]

Normalization: TypeAlias = Literal["trapezoid", "histogram"]
"""How a density on a grid integrates to one; see Grid."""
NORMALIZATIONS: tuple[str, ...] = ("trapezoid", "histogram")
"""The accepted values of Grid.normalization."""


def _edges_agree(a: _typing.FloatArray, b: _typing.FloatArray) -> bool:
    """Whether two edge arrays agree to rounding; see :class:`Grid`."""
    if a.shape != b.shape:
        return False
    scale = max(np.abs(a).max(), np.abs(b).max())
    width = min(np.diff(a).min(), np.diff(b).min())
    tolerance = min(1e-12 * scale, 1e-6 * width)
    return bool(np.allclose(a, b, rtol=0, atol=tolerance))


@dataclasses.dataclass(frozen=True)
class Grid:
    """A binned axis of the target, defined by its ``n_bins + 1`` edges.

    Attributes:
        edges: The bin edges, strictly increasing and finite, shape
            (n_bins + 1,). Stored read-only.
        normalization: How a density on the grid integrates to one.
            ``"trapezoid"`` (the default until lazy 0.8.0, which changes it
            to ``"histogram"``; leaving it out warns): the DC1 and qp
            convention, the trapezoid rule over the bin centers.
            ``"histogram"``: each bin's density is constant across the bin,
            so ``sum(p * widths) == 1`` -- exact for the strongly non-uniform
            native grids of the bar-distribution models, where the
            trapezoid rule is not.

    Two grids are equal when their normalizations match and their edges
    agree to 1e-12 of the largest edge's magnitude, and to 1e-6 of the
    narrowest bin's width.

    Examples:
        >>> grid = Grid.linear(0.0, 2.0, 200, normalization="trapezoid")
        >>> grid.n_bins, float(grid.centers[0]), float(grid.centers[-1])
        (200, 0.005, 1.995)
    """

    edges: _typing.FloatArray
    normalization: Normalization = _warnings.NORMALIZATION_DEFAULT

    def __post_init__(self) -> None:
        edges = np.array(self.edges, dtype=float)
        if edges.ndim != 1 or edges.size < 3:
            raise ValueError(
                "edges must be a 1D array of at least three values"
            )
        if not np.all(np.diff(edges) > 0):
            raise ValueError("edges must be strictly increasing")
        if not np.isfinite(edges).all():
            raise ValueError("edges must all be finite")
        normalization = _warnings.resolve_default(
            self.normalization, "normalization", "histogram"
        )
        if normalization not in NORMALIZATIONS:
            raise ValueError(
                f"normalization must be one of {NORMALIZATIONS}: "
                f"{normalization=}"
            )
        edges.setflags(write=False)
        object.__setattr__(self, "edges", edges)
        object.__setattr__(self, "normalization", normalization)

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores the fields and keeps the edges read-only."""
        self.__dict__.update(state)
        self.edges.setflags(write=False)

    # -- constructors ------------------------------------------------------

    @classmethod
    def linear(
        cls,
        y_min: float,
        y_max: float,
        n_bins: int,
        *,
        normalization: Normalization = _warnings.NORMALIZATION_DEFAULT,
    ) -> Grid:
        """``n_bins`` equal-width bins spanning ``[y_min, y_max]``.

        Args:
            y_min: Left edge of the first bin.
            y_max: Right edge of the last bin, above ``y_min``.
            n_bins: Number of bins, at least 2.
            normalization: ``"trapezoid"`` or ``"histogram"``; see the class.
                Leaving it out warns that the default changes in 0.8.0.

        Returns:
            The grid.
        """
        edges = np.linspace(float(y_min), float(y_max), int(n_bins) + 1)
        return cls(edges, normalization)

    @classmethod
    def from_edges(
        cls,
        edges: npt.ArrayLike,
        *,
        normalization: Normalization = _warnings.NORMALIZATION_DEFAULT,
    ) -> Grid:
        """A grid from explicit bin edges (any spacing).

        Args:
            edges: Strictly increasing, finite bin edges, shape (n_bins + 1,)
                with n_bins >= 2.
            normalization: ``"trapezoid"`` or ``"histogram"``; see the class.
                Leaving it out warns that the default changes in 0.8.0.

        Returns:
            The grid.
        """
        return cls(np.asarray(edges, dtype=float), normalization)

    @classmethod
    def from_centers(cls, centers: npt.ArrayLike) -> Grid:
        """A grid from bin centers.

        The inner edges split the gaps between centers and the outer edges
        extrapolate the ends. That places each center midway between its
        edges only on a uniform grid, so the centers must be evenly spaced:
        ``from_centers(g.centers) == g`` for a uniform ``g``. Build a
        non-uniform grid with :meth:`from_edges`.

        Args:
            centers: Strictly increasing, evenly spaced bin centers, shape
                (n_bins,) with n_bins >= 2.

        Returns:
            The grid.

        Examples:
            >>> grid = Grid.linear(0.0, 2.0, 200, normalization="trapezoid")
            >>> Grid.from_centers(grid.centers) == grid
            True
        """
        centers = np.asarray(centers, dtype=float)
        if centers.ndim != 1 or centers.size < 2:
            raise ValueError(
                "centers must be a 1D array of at least two values"
            )
        if not np.isfinite(centers).all():
            raise ValueError("centers must all be finite")
        if not np.all(np.diff(centers) > 0):
            raise ValueError("centers must be strictly increasing")
        inner = 0.5 * (centers[1:] + centers[:-1])
        grid = cls(
            np.concatenate(
                [
                    [centers[0] - (inner[0] - centers[0])],
                    inner,
                    [centers[-1] + (centers[-1] - inner[-1])],
                ]
            ),
            "trapezoid",
        )
        # Midpoint edges move the centers of a non-uniform grid; refuse
        # rather than hand back a grid whose centers are not the input.
        shift = np.abs(grid.centers - centers)
        if np.any(shift > 1e-9 * grid.widths):
            raise ValueError(
                "centers are not evenly spaced, so no grid built from their "
                "midpoints has them as its centres (the largest shift would "
                f"be {shift.max():.3g}); pass the bin edges to "
                "Grid.from_edges instead"
            )
        return grid

    # -- geometry ----------------------------------------------------------

    @property
    def centers(self) -> _typing.FloatArray:
        """The bin centers a density row is tabulated at, shape (n_bins,)."""
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    @property
    def widths(self) -> _typing.FloatArray:
        """The bin widths, shape (n_bins,)."""
        return np.diff(self.edges)

    @property
    def n_bins(self) -> int:
        """The number of bins."""
        return int(self.edges.size - 1)

    @property
    def y_min(self) -> float:
        """The left edge of the first bin."""
        return float(self.edges[0])

    @property
    def y_max(self) -> float:
        """The right edge of the last bin."""
        return float(self.edges[-1])

    def __len__(self) -> int:
        return self.n_bins

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Grid):
            return NotImplemented
        return self.normalization == other.normalization and _edges_agree(
            self.edges, other.edges
        )

    def __hash__(self) -> int:
        # Only what __eq__ compares exactly: edges within its tolerance of
        # each other must hash alike, so no edge value can enter the hash.
        return hash((self.n_bins, self.normalization))

    def __repr__(self) -> str:
        return (
            f"Grid(n_bins={self.n_bins}, y_min={self.y_min:g},"
            f" y_max={self.y_max:g}, normalization={self.normalization!r})"
        )

    @property
    def histogram_edges(self) -> _typing.FloatArray | None:
        """The edges when the grid is ``"histogram"``-normalized, else None.

        The :mod:`lazy.metrics` functions read it from the grid to score
        densities by the grid's own convention.
        """
        return self.edges if self.normalization == "histogram" else None

    # -- densities ---------------------------------------------------------

    def normalize(self, pdfs: npt.ArrayLike) -> _typing.FloatArray:
        """Clip to non-negative and rescale each row to unit mass.

        Unit mass by this grid's :attr:`normalization`: the trapezoid rule
        over the centers, or ``sum(p * widths)`` for a histogram grid.

        Rows that carry no mass at all (all-zero, or all non-finite) become a
        uniform density rather than NaN, so a single degenerate row cannot
        poison an array-wide metric.

        Args:
            pdfs: Densities at the bin centers, shape (n_rows, n_bins).

        Returns:
            The normalized densities, shape (n_rows, n_bins).
        """
        return metrics.normalize_grid_pdfs(self, pdfs)[1]

    def cdf(self, density: npt.ArrayLike) -> _typing.FloatArray:
        """Cumulative distribution at the bin centers.

        By the trapezoid rule, or for a histogram grid exactly: the mass
        below a bin's left edge plus half the bin's own.

        Args:
            density: Densities at the bin centers, shape (n_rows, n_bins).

        Returns:
            An array of the same shape as ``density``; column ``j`` is the
            mass below ``centers[j]``. By the trapezoid rule column 0 is
            exactly zero, since the rule starts at the first center; on a
            histogram grid it is half the first bin's mass, since the mass
            starts at the first edge.
        """
        return metrics.grid_cdf(self, np.asarray(density, dtype=float))

    def bin_index(self, values: npt.ArrayLike) -> _typing.IntArray:
        """Index of the bin each value falls in, clipped to the grid.

        Args:
            values: Target values, any shape.

        Returns:
            Bin indices in ``[0, n_bins)``, the same shape as ``values``.
        """
        values = np.asarray(values, dtype=float)
        return np.clip(
            np.searchsorted(self.edges, values, side="right") - 1,
            0,
            self.n_bins - 1,
        )


GridLike: TypeAlias = Grid | npt.ArrayLike | Literal["native"] | None
"""What every ``y_grid`` argument accepts -- a grid, an array of bin centers,
``"native"`` for the model's own grid, or ``None`` for the model's default.
"""

NATIVE = "native"
"""The ``y_grid`` value that asks an estimator for its native grid."""


def as_grid(grid: GridLike) -> Grid:
    """Coerce a user-supplied ``y_grid`` argument to a :class:`Grid`.

    This is what every estimator calls on its ``y_grid`` parameter, so
    ``y_grid=np.linspace(0, 3, 300)`` works anywhere.

    Args:
        grid: A :class:`Grid`, or an array of evenly spaced bin centers
            (see :meth:`Grid.from_centers`). ``None`` and ``"native"`` are
            not accepted: only an estimator can resolve them.

    Returns:
        The grid.

    Examples:
        >>> as_grid(np.linspace(0.005, 2.995, 300)).n_bins
        300
    """
    if grid is None:
        raise ValueError(
            "y_grid=None means a model's default grid, which only the model "
            "knows; pass a Grid or bin centres to as_grid"
        )
    if isinstance(grid, Grid):
        return grid
    if isinstance(grid, str):
        raise ValueError(
            f"y_grid={grid!r} is not a grid; only a fitted estimator knows its "
            "native grid, so pass it to the estimator, not to as_grid"
        )
    return Grid.from_centers(grid)
