# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Figures of the attributions of :func:`lazy.interp.explain`.

Each figure draws numbers that :class:`lazy.interp.Explanation` computes, and
returns them with the matplotlib objects, so that the table, the figure and
the user see the same values. A figure draws one panel per metric, with one
order of the features shared across the panels, and its titles and caption
state the method, the stage, the level of the features, the metric, the sign
and the source of any error bars. Each metric keeps one colour in every
figure, and the axes recede behind the bars::

    from lazy import plotting

    plotting.use_style()
    drawn = plotting.plot_importance(
        explanation, ["cde_loss", "nll"], uncertainty="bootstrap"
    )
    drawn.figure.savefig("importance.pdf")
    print(drawn.caption)

:func:`plot_buildup` draws the density build-up of one row, from
:func:`lazy.interp.buildup`, as a ridgeline beside a panel per metric of
each step's change in the score. :func:`plot_context_density` draws one
row's density over the targets of the context rows of
:func:`lazy.interp.explain_context` that help and hurt it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import itertools
import math
import numbers
import typing

import matplotlib as mpl
from matplotlib import artist as mpl_artist
from matplotlib import axes as mpl_axes
from matplotlib import cm
from matplotlib import collections as mpl_collections
from matplotlib import colors
from matplotlib import figure as mpl_figure
from matplotlib import ticker
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from lazy import _inputs
from lazy import base as lazy_base
from lazy import interp
from lazy.plotting import _figures
from lazy.plotting import _interp_style
from lazy.plotting import style

__all__ = [
    "BuildupPlot",
    "ContextDensityPlot",
    "ImportancePlot",
    "plot_buildup",
    "plot_context_density",
    "plot_importance",
]


_SCALES = ("auto", "linear", "symlog")
_KINDS = ("bar", "violin", "beeswarm")
# The half-height of a violin, and of a beeswarm's band, as a fraction of a
# row.
_HALF = 0.4
# The diameter of a beeswarm's dot, in points.
_DOT = 3.2
# The area of the highlighted row's diamond, and of a violin's mean dot, in
# square points.
_DIAMOND = 30.0
_MEAN_DOT = 18.0
# The half-height of the tick that counts a beeswarm's rows of exactly zero,
# as a fraction of a row.
_ZERO_TICK = 0.2
# The points at which a violin's density is drawn.
_DENSITY_POINTS = 128
# The height of a row of the top panels, and of an expanded column's
# ranked features, per feature, in inches, by kind.
_FEATURE_HEIGHT = {"bar": 0.2, "violin": 0.3, "beeswarm": 0.3}
# The noun of each kind's marks, for a caption.
_MARKS = {"bar": "Bars", "violin": "Violins", "beeswarm": "Dots"}
# The height of a row of an expanded column's features, in inches.
_ROW_HEIGHT = 1.7
# The bounds, in inches, of the height of a row of image heat maps, which
# otherwise follows the image's aspect ratio.
_IMAGE_HEIGHT = (1.7, 3.6)
# The words for a level that is not its own name.
_LEVEL_WORDS = {"mixed": "mixed reduced column"}
# The levels of features drawn in their native form, and what a row of each
# is "by".
_UNITS = {
    "element": "element",
    "patch": "patch",
    "embedding": "embedding dimension",
    "component": "component",
}


@dataclasses.dataclass
class ImportancePlot:
    """A figure of importances, with the numbers it draws.

    Attributes:
        figure: The figure, or the subfigure, of the axes.
        axes: The top row's axes, one per metric, in the order of the
            metrics.
        importance: The numbers the top row draws: the table of
            :meth:`lazy.interp.Explanation.importance` at the column level,
            with the features drawn as rows, from the top bar to the
            bottom one.
        caption: What the bars and the error bars are, in a sentence or
            two, for the figure's caption.
        rows: The axes of the rows below, one per expanded source column,
            from the top: its name -> one axes per metric.
    """

    figure: mpl_figure.Figure | mpl_figure.SubFigure
    axes: tuple[mpl_axes.Axes, ...]
    importance: pd.DataFrame
    caption: str
    rows: Mapping[str, tuple[mpl_axes.Axes, ...]] = dataclasses.field(
        default_factory=dict
    )


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_importance(
    explanation: interp.Explanation,
    metric: str | Sequence[str] | None = None,
    *,
    kind: str = "bar",
    signed: bool = True,
    uncertainty: str | None = None,
    n_resamples: int = 2000,
    seed: int = 0,
    interval: tuple[float, float] = (0.16, 0.84),
    order: Sequence[str] | None = None,
    max_features: int | None = 15,
    max_expanded: int | Mapping[str, int | None] | None = None,
    hide_zeros: bool = True,
    scale: str = "auto",
    items: Mapping[str, Sequence[npt.ArrayLike]] | None = None,
    example: int | None = None,
    highlight: int | None = None,
    color_by: str | None = None,
    X: pd.DataFrame | npt.ArrayLike | None = None,
    patch: int | tuple[int, int] | None = None,
    ax: mpl_axes.Axes | Sequence[mpl_axes.Axes] | None = None,
    fig: mpl_figure.Figure | None = None,
) -> ImportancePlot:
    """Draws each feature's attributions, a row a feature, a panel a metric.

    The numbers are those of :meth:`lazy.interp.Explanation.importance`,
    with the same ``metric``, ``signed`` and ``uncertainty``. Error bars
    show its interval when ``uncertainty`` is set. A new figure has a title
    that names the method, the stage, the features' levels and the sign,
    such as "Shapley values at the input, by column: mean attribution", its
    panels in one row, and the features labelled on the left of the row.
    Features at the level ``"context row"``, as
    :meth:`lazy.interp.ContextExplanation.as_explanation` gives them, are
    named by their influence, as "mean influence".
    Each panel's title names the metric, and its axis the units.

    ``kind`` sets how each feature's attributions are drawn, in the top row
    and in the rows of an embedding's dimensions or a reduction's
    components:

    * ``"bar"``: a bar of the importance, the mean over the explained rows;
    * ``"violin"``: the density of the explained rows' attributions,
      absolute ones when not ``signed``, with a thick bar from their 25th
      to their 75th percentile and the mean as a white dot. The density is
      a Gaussian kernel density estimate, of Scott's bandwidth, in the
      axis's coordinates, so that on a symlog axis its shape is true to
      the axis; it is drawn over the range of the rows, each feature's
      scaled to the same height at its peak. A feature whose rows all
      agree is a line;
    * ``"beeswarm"``: a dot per explained row, spread across its feature's
      row so that no two dots overlap, or squeezed together when they
      would spill out of it. The rows whose attribution is exactly zero
      are no dots but a short tick at zero, labelled with their count.
      The dots are spread each time the figure is drawn, at the axes'
      final size. It costs about ``n_rows`` times the dots that overlap
      one dot, per feature and panel.

    Every kind ranks and leaves out the features by their importance, as
    the bars do. Rows of image heat maps draw the mean in every kind.

    The top row draws the column level, each source column one bar: the
    explanation's ``columns`` when ``expand`` opened a column. In a new
    figure, each opened column then gets a row below, in the order of the
    top row, its panels under the top row's, which draws its features as
    they are, with the same ``signed``:

    * elements, or patches, of items with two or more axes, such as
      images: a heat map on the grid of the patches, or of the pixels
      summed over the channels, diverging around zero when ``signed``, as
      tall as the image's aspect ratio makes it; with ``example``, that
      explained row's own attributions over its own image;
    * elements of series: bars along the series;
    * reduced columns and an embedding's columns: horizontal bars of the
      components, or dimensions, of largest importance, ranked as the top
      row's bars are, at most ``max_expanded``.

    For a gradient method, ``patch`` sums the attributions to each pixel
    of an image column, its ``item_values``, into patches as it draws:
    each image column then gets a row of heat maps on the grid of the
    patches, opened by ``expand`` or not. A removal method has no such
    sums, since removing a patch is not removing its pixels one by one.

    Error bars, ``order``, ``max_features``, ``hide_zeros`` and the colours
    of ``color_by`` apply to the top row only. With ``ax``, only the top
    row is drawn. The text takes the fonts of the attribution figures,
    matplotlib's sans-serif, whether or not :func:`lazy.plotting.use_style`
    set the paper fonts.

    Args:
        explanation: The attributions to draw.
        metric: The name of one of the explanation's metrics, or a list of
            them, one panel each; ``None`` for every metric.
        kind: How to draw each feature's attributions: ``"bar"``,
            ``"violin"`` or ``"beeswarm"``.
        signed: Whether to draw the mean attribution (``True``) or the mean
            absolute attribution (``False``), for every metric.
        uncertainty: ``None`` for no error bars, ``"bootstrap"`` or
            ``"method"``, as :meth:`~lazy.interp.Explanation.importance`
            takes it; ``kind="bar"`` only.
        n_resamples: The bootstrap's resamples.
        seed: The seed of the bootstrap's resamples.
        interval: The quantiles of the interval.
        order: The features to draw, from the top bar down, each once; by
            default every feature, by the absolute importance of the first
            metric, the largest on top.
        max_features: The most features to draw, the first of ``order``;
            ``None`` for all. The caption counts those left out.
        max_expanded: The most features of an expanded column's row to
            draw: the dimensions of an embedding, or the components of a
            reduction, of largest importance. An integer for every
            row, or a column's name -> its own, the others taking
            ``max_features``; ``None`` for ``max_features`` in every row.
            Image rows draw every patch.
        hide_zeros: Whether to leave out the features whose importance,
            and interval, is exactly zero in every metric drawn, such as a
            constant column; the caption counts them.
        scale: The scale of each panel's values: ``"linear"``,
            ``"symlog"``, or ``"auto"``, which is ``"symlog"`` in a panel
            whose largest feature reaches over ten times as far from zero
            as a typical one, and ``"linear"`` otherwise. For bars, a
            feature reaches its mean and the typical one is the next
            largest; for a violin or a swarm, it reaches its largest
            absolute attribution over the rows and the typical one is the
            median of the others that reach past zero. A symlog axis is
            linear up to the typical reach and logarithmic beyond. The
            axis label and the caption state a log scale. It applies to
            the top row.
        items: For a column whose elements are drawn as a heat map, the
            explained rows' items, in order, such as their images: the
            column's name -> arrays of the items' shape. Only ``example``
            uses them. ``None`` for none.
        example: The position of an explained row, whose own attributions
            the heat maps then draw over its own item from ``items``,
            instead of the mean over the rows; ``None`` for the mean.
            ``kind="bar"`` only.
        highlight: The position of an explained row to draw over the
            others, in every panel and row but those of heat maps: its own
            attributions as hollow bars, or as dark diamonds over the
            violins or the dots; ``None`` for none.
        color_by: ``None`` to draw every mark in its metric's colour, or,
            with ``kind="beeswarm"``, ``"value"`` to colour each dot of a
            top-row feature by its row's value of the feature, ranked
            within the explained rows, ties sharing a rank, from low to
            high on :data:`lazy.plotting._interp_style.RANK`, under a
            colour bar. A feature with no single number per row (a column
            of items, a group, a mixed reduced column, or one missing from
            ``X``), and each row below the top row, is grey.
        X: For ``color_by="value"``, the explained rows, in the order
            explained: a table whose columns include the top row's
            features, or an array of shape (n_rows, n_features) with one
            column per top-row feature, in their order.
        patch: For a gradient method, the patch of an image's pixels, in
            rows and columns, that its heat maps draw, as
            :meth:`~lazy.interp.Explanation.patches` sums them: an integer
            for a square, or a pair; ``None`` for the features of
            ``expand``.
        ax: The axes to draw into: one axes for one metric, or one per
            metric; new axes if ``None``. Only the top row is drawn.
        fig: The figure to lay the panels out in, if ``ax`` is ``None``; a
            new figure if ``None``.

    Returns:
        The figure, its axes, the numbers drawn and a caption.

    Raises:
        ValueError: If ``metric`` names no metric of the explanation, if
            ``kind`` or ``scale`` is not one of theirs, if ``example`` or
            ``highlight`` is not an explained row, or ``example`` not a row
            of ``items``, or its item does not fit its column's pixels, if
            ``X`` does not hold the explained rows, with
            ``uncertainty="method"`` for a method that keeps no error of
            its own, with ``uncertainty`` or ``example`` for a kind other
            than ``"bar"``, with ``color_by="value"`` for a kind other than
            ``"beeswarm"`` or without ``X``, or with ``patch`` for a method
            other than a gradient method, an explanation with no image in
            its ``item_values``, or ``ax``.
    """
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}: {kind=}")
    if scale not in _SCALES:
        raise ValueError(f"scale must be one of {_SCALES}: {scale=}")
    _check_colour(kind, color_by, X)
    if patch is not None:
        if ax is not None:
            raise ValueError("patch draws rows that ax leaves out: pass no ax")
        explanation = explanation.patches(patch)
    if kind != "bar" and uncertainty is not None:
        raise ValueError(
            f"uncertainty draws error bars, which kind={kind!r} does not"
            " draw: pass no uncertainty, or kind='bar'"
        )
    if highlight is not None:
        if example is not None:
            raise ValueError("pass example or highlight, not both")
        _inputs.check_row("highlight", highlight, explanation.values.shape[1])
    if example is not None:
        if kind != "bar":
            raise ValueError(
                f"example draws one row, and kind={kind!r} draws them all:"
                f" pass highlight={example} to mark that row among them"
            )
        if uncertainty is not None:
            raise ValueError("example draws one row: pass no uncertainty")
        _inputs.check_row("example", example, explanation.values.shape[1])
        explanation = explanation.row(example)
    if ax is not None and fig is not None:
        raise ValueError("pass ax or fig, not both")
    _figures.check_most("max_features", max_features)
    if isinstance(max_expanded, Mapping):
        for name, most in max_expanded.items():
            _figures.check_most(f"max_expanded[{name!r}]", most)
    else:
        _figures.check_most("max_expanded", max_expanded)
    top = explanation if explanation.columns is None else explanation.columns
    _check_order(order, top.feature_names)
    shades = None if X is None else _shades(X, top)
    frame = top.importance(
        metric,
        signed=signed,
        uncertainty=uncertainty,
        n_resamples=n_resamples,
        seed=seed,
        interval=interval,
    )
    chosen = frame.attrs["metrics"]
    # The features of ContextExplanation.as_explanation are context rows.
    context = "context row" in frame.attrs["levels"]
    noun = "influence" if context else "attribution"
    what = noun if signed else f"absolute {noun}"
    axes = _axes(len(chosen), ax)
    if order is None:
        first = frame[chosen[0].name].abs()
        order = first.sort_values(ascending=False, kind="stable").index
    order = list(order)
    drawn = frame.select_dtypes("number").to_numpy()
    zero = set(frame.index[(drawn == 0).all(axis=1)]) if hide_zeros else set()
    kept = [name for name in order if name not in zero]
    shown = kept[:max_features]
    hidden = (len(order) - len(kept), len(kept) - len(shown))
    frame = frame.loc[shown]
    created = not axes
    opened = _opened(explanation, top, order) if created else []
    caps = {
        source: (
            max_expanded.get(source, max_features)
            if isinstance(max_expanded, Mapping)
            else max_features
            if max_expanded is None
            else max_expanded
        )
        for source in (opening.source for opening in opened)
    }
    rows: dict[str, tuple[mpl_axes.Axes, ...]] = {}
    if created:
        figure = (
            fig if fig is not None else _figure(len(chosen), len(frame), kind)
        )
        # A subfigure has no size of its own, only its box.
        width = figure.bbox.width / figure.dpi
        top_height = figure.bbox.height / figure.dpi
        panel = width / len(chosen)
        heights = [
            _row_height(opening, panel, caps[opening.source], kind)
            for opening in opened
        ]
        if fig is None:
            figure.set_figheight(top_height + sum(heights))
        grid = figure.add_gridspec(
            1 + len(opened), len(chosen), height_ratios=[top_height, *heights]
        )
        axes = [figure.add_subplot(grid[0, 0])]
        axes += [
            figure.add_subplot(grid[0, k], sharey=axes[0])
            for k in range(1, len(chosen))
        ]
        rows = {
            source: tuple(
                figure.add_subplot(grid[1 + r, k]) for k in range(len(chosen))
            )
            for r, source in enumerate(opening.source for opening in opened)
        }
        stage = frame.attrs["stage"] or "the input"
        label = _figures.METHOD_LABELS.get(
            frame.attrs["method"], frame.attrs["method"]
        )
        levels = [*frame.attrs["levels"], *(one.level for one in opened)]
        _figures.suptitle(
            figure,
            f"{label} at {stage}{_level(levels)}",
            explanation.n_members,
            f"{what}, row {example}"
            if example is not None
            else f"mean {what}"
            if kind == "bar"
            else f"{what} on each explained row"
            if context
            else f"{what} of each row",
        )
    level_of = dict(zip(top.feature_names, top.levels, strict=False))
    labels = [
        f"{name} (mixed)" if level_of.get(name) == "mixed" else name
        for name in frame.index
    ]
    index = [top.feature_names.index(name) for name in frame.index]
    logs = [
        _bars(
            axis,
            frame,
            one,
            _per_row(top, one, index, signed),
            kind=kind,
            scale=scale,
            labels=labels,
            highlight=highlight,
            shades=None
            if shades is None
            else [shades[name] for name in frame.index],
        )
        for one, axis in zip(chosen, axes, strict=True)
    ]
    if created:
        for axis in axes[1:]:
            axis.tick_params(axis="y", labelleft=False)
    # None with no color_by; else whether a top-row feature is coloured.
    coloured = (
        None
        if shades is None
        else any(shades[name] is not None for name in frame.index)
    )
    # A colour bar would take space from axes that the caller laid out.
    if coloured and created:
        _rank_bar(axes)
    shapes, images = _draw_rows(
        explanation,
        opened,
        rows,
        chosen,
        signed=signed,
        items=items or {},
        example=example,
        most=caps,
        kind=kind,
        highlight=highlight,
        grey=shades is not None,
    )
    panels = [*axes, *itertools.chain.from_iterable(rows.values())]
    ticked = any(
        drawn.get_gid() == "zeros"
        for drawn in itertools.chain.from_iterable(
            axis.collections for axis in panels
        )
    )
    caption = _caption(
        frame.attrs, what, hidden, any(logs), kind, coloured, ticked
    )
    caption += _rows_caption(
        shapes,
        signed,
        uncertainty is not None,
        example,
        _figures.crop_caption(explanation.crops, images),
        kind,
    )
    if highlight is not None:
        caption += _highlight_caption(highlight, kind, what, shapes)
    return ImportancePlot(axes[0].figure, tuple(axes), frame, caption, rows)


# What each method that keeps its draws draws, for the caption.
_DRAWS = {
    "permutation": "shuffles",
    "shapley": "antithetic pairs of permutations",
    "integrated_gradients": (
        "interleaved half-step Riemann sums of the path integral"
    ),
}


@dataclasses.dataclass(frozen=True)
class _Opened:
    """A source column that ``expand`` opened, as its row draws it.

    Attributes:
        source: The source column.
        level: Its features' level.
        positions: Their positions among the explanation's features.
        bounds: Their bounds, as :func:`_figures.bounds` gives them;
            ``None`` for features that are no elements or patches.
        shape: What its row draws: ``"image"`` for elements, or patches,
            of items of two or more axes; ``"series"`` for those of one
            axis; ``"embedding"`` or ``"component"`` otherwise, by
            ``level``.
    """

    source: str
    level: str
    positions: list[int]
    bounds: npt.NDArray[np.intp] | None
    shape: str


def _opened(
    explanation: interp.Explanation,
    top: interp.Explanation,
    order: Sequence[str],
) -> list[_Opened]:
    """The source columns that ``expand`` opened, with their features.

    Args:
        explanation: The attributions, at the granularity of ``expand``.
        top: Their column level, which the top row draws.
        order: The top row's features, from the top bar down.

    Returns:
        Each opened source column, in the order of ``order``, those
        outside it last.

    Raises:
        ValueError: If the features of an opened column are elements or
            patches and the explanation has no ``element_grids`` of it.
    """
    if top is explanation or not explanation.sources:
        return []
    levels = _figures.levels(explanation)
    positions: dict[str, list[int]] = {}
    for k, source in enumerate(_figures.sources(explanation)):
        positions.setdefault(source, []).append(k)
    found = []
    for source, mine in positions.items():
        opened = [
            k
            for k in mine
            if explanation.feature_names[k] not in top.feature_names
        ]
        if not opened:
            continue
        level = levels[opened[0]]
        bounds = _figures.bounds(explanation, mine)
        shape = (
            ("image" if bounds.shape[1] >= 2 else "series")
            if bounds is not None
            else "embedding"
            if level == "embedding"
            else "component"
        )
        found.append(_Opened(source, level, mine, bounds, shape))
    rank = {name: k for k, name in enumerate(order)}
    return sorted(found, key=lambda one: rank.get(one.source, len(rank)))


def _draw_rows(
    explanation: interp.Explanation,
    opened: Sequence[_Opened],
    rows: Mapping[str, Sequence[mpl_axes.Axes]],
    chosen: Sequence[interp.Metric],
    *,
    signed: bool,
    items: Mapping[str, Sequence[npt.ArrayLike]],
    example: int | None,
    most: Mapping[str, int | None],
    kind: str,
    highlight: int | None,
    grey: bool,
) -> tuple[list[str], list[str]]:
    """Draws each opened column's features, a row a column.

    Args:
        explanation: The attributions, at the granularity of ``expand``.
        opened: Each opened column, from the top.
        rows: The axes of each opened column's row, one per metric.
        chosen: The metrics, one per panel.
        signed: ``signed`` of :func:`plot_importance`.
        items: ``items`` of :func:`plot_importance`.
        example: ``example`` of :func:`plot_importance`.
        most: The most features to draw of each opened column; ``None``
            for all.
        kind: ``kind`` of :func:`plot_importance`.
        highlight: ``highlight`` of :func:`plot_importance`.
        grey: Whether a beeswarm's dots are grey, as ``color_by`` makes
            the dots of features with no single value.

    Returns:
        A tuple (shapes, images): what each row draws, ``"image"``,
        ``"series"``, ``"embedding"`` or ``"component"``, from the top;
        and the source column of each row drawn as heat maps.

    Raises:
        ValueError: If ``example`` is not a row of ``items``, or its item
            does not fit the pixels.
    """
    if not opened:
        return [], []
    frame = explanation.importance([one.name for one in chosen], signed=signed)
    shapes = []
    images = []
    for opening in opened:
        source, level, shape = opening.source, opening.level, opening.shape
        index = opening.positions
        mine = frame.iloc[index]
        bounds = typing.cast(npt.NDArray[np.intp], opening.bounds)
        shapes.append(shape)
        if shape == "image":
            images.append(source)
        unit = "pixel" if shape == "image" and level == "element" else None
        # One order of an embedding's dimensions, or a reduction's
        # components, for every panel, by the first metric, as the top row
        # orders its features.
        ranked = np.argsort(
            -np.abs(mine[chosen[0].name].to_numpy()), kind="stable"
        )
        for k, (one, axis) in enumerate(zip(chosen, rows[source], strict=True)):
            values = mine[one.name].to_numpy()
            if shape == "image":
                item = None
                if example is not None and source in items:
                    if not 0 <= example < len(items[source]):
                        raise ValueError(
                            f"example must be a row of items[{source!r}],"
                            f" of {len(items[source])}: {example=}"
                        )
                    # By position, as the explained rows are numbered.
                    item = np.asarray(list(items[source])[example])
                _figures.heat(axis, bounds, values, source, signed, item)
            elif shape == "series":
                own = None
                if highlight is not None:
                    own = _per_row(explanation, one, index, signed)[highlight]
                _series(axis, bounds, values, one, own)
            else:
                prefix = (
                    "dim"
                    if shape == "embedding"
                    else _component_prefix(
                        [explanation.feature_names[k] for k in index]
                    )
                )
                _ranked(
                    axis,
                    values,
                    _per_row(explanation, one, index, signed),
                    ranked[: most[source]],
                    one,
                    prefix=prefix,
                    labelled=k == 0,
                    kind=kind,
                    highlight=highlight,
                    grey=grey,
                )
            # The row's label stands on the left of its first panel, as the
            # top row's feature names do.
            label = ""
            if k == 0:
                row = (
                    ""
                    if example is None or shape != "image"
                    else (f", row {example}")
                )
                by = unit or _UNITS.get(level, level)
                label = f"{source}{row}\nby {by}"
            axis.set_ylabel(label, color=_interp_style.INK, fontsize="small")
    return shapes, images


def _component_prefix(names: Sequence[str]) -> str:
    """What labels a reduction's components, by the reducer that made them.

    A Tabularizer names a reduced column ``<column>__<kind><n>``: ``pc``
    for ``"pca"``, ``pls`` for ``"pls"``, ``rp`` for ``"random"`` and
    ``z`` for an adaptive reducer, and a later step may add a prefix of its
    own before ``__``.

    Args:
        names: The components' feature names, as the explanation has them.

    Returns:
        The ``<kind>`` that every name ends with, letters before the
        digits of its last part; ``"component"`` if the names have no
        such kind, or several.
    """
    kinds = set()
    for name in names:
        _, named, last = str(name).rpartition("__")
        kind = last.rstrip("0123456789")
        valid = named and kind.isalpha() and kind != last
        kinds.add(kind if valid else "")
    if len(kinds) == 1 and "" not in kinds:
        return kinds.pop()
    return "component"


def _series(
    ax: mpl_axes.Axes,
    bounds: npt.NDArray[np.intp],
    values: npt.NDArray[np.float64],
    metric: interp.Metric,
    own: npt.NDArray[np.float64] | None,
) -> None:
    """Draws the importances of a series' elements, or patches, as bars.

    Args:
        ax: The axes to draw into.
        bounds: The features' bounds, as :func:`_figures.bounds` gives
            them.
        values: Their importances, shape (n_features,).
        metric: The metric of this panel.
        own: The highlighted row's attributions, shape (n_features,),
            drawn as hollow bars; ``None`` for none.
    """
    starts, stops = bounds[:, 0].T
    ax.bar(
        starts,
        values,
        width=stops - starts,
        align="edge",
        color=_interp_style.metric_color(metric.name),
        linewidth=0,
    )
    if own is not None:
        ax.bar(
            starts,
            own,
            width=stops - starts,
            align="edge",
            fill=False,
            edgecolor=_interp_style.INK,
            linewidth=1.2,
            gid="highlight",
        )
    _figures.quiet_columns(ax, "position in the series")


def _ranked(
    ax: mpl_axes.Axes,
    values: npt.NDArray[np.float64],
    samples: npt.NDArray[np.float64],
    top: npt.NDArray[np.intp],
    metric: interp.Metric,
    *,
    prefix: str,
    labelled: bool,
    kind: str,
    highlight: int | None,
    grey: bool,
) -> None:
    """Draws an expanded column's features of largest importance.

    Like the top row: the marks of ``kind`` for the features of ``top``,
    such as an embedding's dimensions or a reduction's components, the
    first on top, each labelled by its index among them. The axis label
    gives the share of the total absolute importance that they carry.

    Args:
        ax: The axes to draw into.
        values: The importances of the column's features, in their order,
            shape (n_features,).
        samples: Each explained row's attributions to them, as the
            importances average them, shape (n_rows, n_features).
        top: The features to draw, in order, shape (k,).
        metric: The metric of this panel.
        prefix: What a label puts before a feature's index: ``"dim"``
            for an embedding's dimensions, and for a reduction's
            components what :func:`_component_prefix` gives.
        labelled: Whether to label the features, on the first panel.
        kind: ``kind`` of :func:`plot_importance`.
        highlight: ``highlight`` of :func:`plot_importance`.
        grey: Whether a beeswarm's dots are grey rather than the metric's
            colour.
    """
    positions = np.arange(len(top))[::-1]
    _marks(
        ax,
        values[top],
        samples[:, top],
        _interp_style.metric_color(metric.name),
        kind=kind,
        highlight=highlight,
        shades=[None] * len(top) if grey else None,
    )
    ax.axvline(0.0, color=_interp_style.BASELINE, lw=0.8, zorder=2.5)
    ax.set_yticks(positions, [f"{prefix} {k}" for k in top] if labelled else [])
    _figures.quiet_axes(ax)
    ax.tick_params(axis="y", labelsize="small")
    ax.tick_params(axis="x", labelsize="small")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=4))
    total = np.abs(values).sum()
    share = np.abs(values[top]).sum() / total if total > 0 else 0.0
    ax.set_xlabel(
        f"{metric.units}; top {len(top)} of {len(values)}:"
        f" {share:.0%} of total",
        color=_interp_style.INK_SECONDARY,
        fontsize="small",
    )


def _level(levels: Sequence[str]) -> str:
    """The granularity of an explanation's features, for a title.

    Args:
        levels: Each feature's level, as ``Explanation.levels`` gives it.

    Returns:
        ``", by column"``; for several levels, in the order they first
        appear, ``", by column and patch"`` or ``", by column, element and
        patch"``. Empty with no levels.
    """
    parts = [_LEVEL_WORDS.get(one, one) for one in dict.fromkeys(levels)]
    if not parts:
        return ""
    if len(parts) == 1:
        return f", by {parts[0]}"
    return f", by {', '.join(parts[:-1])} and {parts[-1]}"


def _level_detail(
    levels: Sequence[str], sources: Sequence[str], names: Sequence[str]
) -> str:
    """The granularity of an explanation's features, for a caption.

    Args:
        levels: Each feature's level, as ``Explanation.levels`` gives it.
        sources: Each feature's source column.
        names: Each feature's name.

    Returns:
        As :func:`_level`, but a group of modalities is a ``"modality
        group"`` and a native level names its columns, the parts joined by
        "and", as in ``", by embedding dimension of poster and column"``.
    """
    groups = {
        name
        for name, level in zip(names, levels, strict=True)
        if level == "group"
    }
    words = dict(_LEVEL_WORDS)
    if groups <= set(_interp_style.MODALITY_COLORS):
        words["group"] = "modality group"
    parts = []
    for level in dict.fromkeys(levels):
        if level not in _UNITS:
            parts.append(words.get(level, level))
            continue
        opened = dict.fromkeys(
            source
            for source, one in zip(sources, levels, strict=True)
            if one == level
        )
        parts.append(f"{_UNITS[level]} of {', '.join(opened)}")
    # The parts can hold commas of their own.
    return f", by {' and '.join(parts)}" if parts else ""


def _check_order(order: Sequence[str] | None, features: Sequence[str]) -> None:
    """Checks ``order`` of :func:`plot_importance`.

    Args:
        order: The features to draw, or ``None``.
        features: The explanation's features.

    Raises:
        ValueError: If ``order`` is a string, is empty, repeats a feature or
            names one that is not among ``features``.
    """
    if order is None:
        return
    if isinstance(order, str) or not len(order):
        raise ValueError(f"order must be a list of features: {order=}")
    order = list(order)
    unknown = [name for name in order if name not in features]
    if unknown or len(set(order)) < len(order):
        raise ValueError(
            f"order must name distinct features of {list(features)}: "
            f"{unknown=}, {order=}"
        )


def _axes(
    n_panels: int, ax: mpl_axes.Axes | Sequence[mpl_axes.Axes] | None
) -> list[mpl_axes.Axes]:
    """The axes given for the panels, checked.

    Args:
        n_panels: The number of panels, one per metric.
        ax: An axes, a sequence of axes, or ``None``.

    Returns:
        One axes per panel, or none if ``ax`` is ``None``.

    Raises:
        ValueError: If ``ax`` does not hold one axes per panel.
    """
    if ax is None:
        return []
    axes = [ax] if isinstance(ax, mpl_axes.Axes) else list(ax)
    if len(axes) != n_panels:
        raise ValueError(
            f"ax must hold one axes per metric, {n_panels}: {len(axes)=}; "
            f"or pass fig=, or neither"
        )
    return axes


def _figure(n_panels: int, n_features: int, kind: str) -> mpl_figure.Figure:
    """A new figure sized for the top row of panels.

    One panel spans a column, and more span the text, in a row tall enough
    for one bar, violin or swarm a feature.

    Args:
        n_panels: The number of panels a row.
        n_features: The number of features in each top panel.
        kind: ``kind`` of :func:`plot_importance`.

    Returns:
        The figure, with a constrained layout.
    """
    width, _ = style.figsize("column" if n_panels == 1 else "text")
    height = max(
        style.GOLDEN * width / max(n_panels, 2),
        0.9 + _FEATURE_HEIGHT[kind] * n_features,
    )
    return plt.figure(figsize=(width, height), layout="constrained")


def _row_height(
    opening: _Opened, panel: float, most: int | None, kind: str
) -> float:
    """The height of an opened column's row, in inches.

    A row of image heat maps is as tall as the image's aspect ratio makes a
    panel, within :data:`_IMAGE_HEIGHT`; a row of an embedding's dimensions
    or a reduction's components, as tall per feature as the top row; any
    other row is :data:`_ROW_HEIGHT`.

    Args:
        opening: The opened column.
        panel: The width of a panel, in inches.
        most: The most of its features to draw; ``None`` for all.
        kind: ``kind`` of :func:`plot_importance`.

    Returns:
        The height.
    """
    if opening.shape in ("embedding", "component"):
        n_features = len(opening.positions)
        n_drawn = min(n_features, most or n_features)
        return 0.7 + _FEATURE_HEIGHT[kind] * n_drawn
    if opening.shape != "image":
        return _ROW_HEIGHT
    bounds = typing.cast(npt.NDArray[np.intp], opening.bounds)
    rows, columns = (int(stop) for stop in bounds[:, :2, 1].max(axis=0))
    low, high = _IMAGE_HEIGHT
    return float(np.clip(0.8 * panel * rows / columns, low, high))


def _bars(
    ax: mpl_axes.Axes,
    frame: pd.DataFrame,
    metric: interp.Metric,
    samples: npt.NDArray[np.float64],
    *,
    kind: str,
    scale: str,
    labels: Sequence[str],
    highlight: int | None,
    shades: Sequence[npt.NDArray[np.float64] | None] | None,
) -> bool:
    """Draws one metric's attributions, the first feature on top.

    Args:
        ax: The axes to draw into.
        frame: The importances drawn, as :func:`plot_importance` holds them.
        metric: The metric of this panel.
        samples: Each explained row's attribution to each feature of the
            frame, as the importances average them, shape
            (n_rows, n_features).
        kind: ``kind`` of :func:`plot_importance`.
        scale: ``scale`` of :func:`plot_importance`.
        labels: The label of each feature, in the frame's order.
        highlight: ``highlight`` of :func:`plot_importance`.
        shades: Each feature's dots' shades, as :func:`_marks` takes them.

    Returns:
        Whether the panel is on a symmetric log scale.
    """
    values = frame[metric.name].to_numpy()
    error = None
    if frame.attrs["uncertainty"] is not None:
        bounds = frame[[f"{metric.name}_lower", f"{metric.name}_upper"]]
        # A bootstrap interval need not hold its point, though a method's
        # always does; draw it from the point outwards then, rather than
        # fail on a negative length.
        error = np.abs(bounds.to_numpy().T - values)
    ax.set_title(
        metric.label, color=_interp_style.INK, loc="left", fontsize="medium"
    )
    if not len(values):
        # Every feature's importance is zero, and hide_zeros hid them all.
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            "every importance is zero",
            transform=ax.transAxes,
            ha="center",
            color=_interp_style.INK_SECONDARY,
        )
        return False
    # How far each feature's marks reach from zero: its bar, or its rows.
    reach = np.abs(values) if kind == "bar" else np.abs(samples).max(axis=0)
    log, linthresh = _figures.log_scale(reach, kind, scale)
    if log:
        # Before the marks, which a violin or a swarm places on the axis's
        # scale.
        ax.set_xscale("symlog", linthresh=linthresh, linscale=1.0)
    _marks(
        ax,
        values,
        samples,
        _interp_style.metric_color(metric.name),
        kind=kind,
        highlight=highlight,
        error=error,
        shades=shades,
    )
    if kind == "bar":
        drawn = [values]
        if error is not None:
            drawn = [values - error[0], values + error[1]]
        if highlight is not None:
            drawn.append(samples[highlight])
        low, high = (
            min(one.min() for one in drawn),
            max(one.max() for one in drawn),
        )
        # Bars of one sign grow from the edge of the panel, with no margin
        # before zero.
        if low >= 0:
            ax.set_xlim(left=0.0)
        elif high <= 0:
            ax.set_xlim(right=0.0)
    ax.axvline(0.0, color=_interp_style.BASELINE, lw=0.8, zorder=2.5)
    ax.set_yticks(np.arange(len(frame))[::-1], labels)
    _figures.quiet_axes(ax)
    if log:
        _figures.decade_ticks(ax, linthresh)
    ax.set_xlabel(
        metric.units + ("\n(symlog)" if log else ""),
        color=_interp_style.INK_SECONDARY,
    )
    return log


def _marks(
    ax: mpl_axes.Axes,
    means: npt.NDArray[np.float64],
    samples: npt.NDArray[np.float64],
    color: str,
    *,
    kind: str,
    highlight: int | None,
    error: npt.NDArray[np.float64] | None = None,
    shades: Sequence[npt.NDArray[np.float64] | None] | None = None,
) -> None:
    """Draws each feature's attributions on its own row, the first on top.

    Bars of the means; violins of the rows, with their middle half and
    their mean; or a dot per row, but for the rows of exactly zero, which a
    tick at zero counts. A violin and a swarm are placed in the axis's
    coordinates, so set its scale first. The highlighted row is a hollow
    bar, or a dark diamond over a violin or a swarm.

    Args:
        ax: The axes to draw into.
        means: Each feature's importance, shape (n_features,).
        samples: Each explained row's attribution to each feature, as the
            importances average them, shape (n_rows, n_features).
        color: The metric's colour.
        kind: ``kind`` of :func:`plot_importance`.
        highlight: ``highlight`` of :func:`plot_importance`.
        error: For bars, the lengths of the error bars below and above
            the means, shape (2, n_features); ``None`` for none.
        shades: For a swarm, each feature's rows' places on
            :data:`~lazy.plotting._interp_style.RANK`, in [0, 1] (NaN for
            a row with no value), shape (n_rows,), or ``None`` for a
            feature drawn in :data:`~lazy.plotting._interp_style.NEUTRAL`;
            ``None`` to draw every dot in ``color``.
    """
    n_features = len(means)
    positions = np.arange(n_features)[::-1].astype(float)
    if kind == "bar":
        ax.barh(
            positions,
            means,
            height=_figures.BAR_HEIGHT,
            color=color,
            linewidth=0,
            xerr=error,
            error_kw={
                "ecolor": _interp_style.ERROR,
                "elinewidth": 0.9,
                "capsize": 0,
            },
        )
        if highlight is not None:
            ax.barh(
                positions,
                samples[highlight],
                height=_figures.BAR_HEIGHT,
                fill=False,
                edgecolor=_interp_style.INK,
                linewidth=1.2,
                gid="highlight",
            )
        return
    ax.set_ylim(-0.6, n_features - 0.4)
    forward, inverse = _figures.scale_maps(ax)
    if kind == "violin":
        for y, values in zip(positions, samples.T, strict=True):
            _violin(ax, values, y, color, forward, inverse)
        lower, upper = np.percentile(samples, [25, 75], axis=0)
        ax.hlines(positions, lower, upper, color=color, linewidth=3.0)
        ax.scatter(
            means,
            positions,
            s=_MEAN_DOT,
            facecolor="white",
            edgecolor=_interp_style.INK,
            linewidth=0.8,
            zorder=4,
        )
        if highlight is not None:
            _diamond(ax, samples[highlight], positions)
        return
    placed = forward(samples)
    # Zero stays in view, as the bars and violins keep it.
    low, high = min(placed.min(), 0.0), max(placed.max(), 0.0)
    pad = 0.04 * (high - low) or 0.5
    ax.set_xlim(*inverse(np.array([low - pad, high + pad])))
    # Rows of exactly zero are counted by a tick, not piled into dots.
    nonzero = samples != 0
    rows = np.broadcast_to(positions, samples.shape)
    swarm = ax.scatter(
        samples[nonzero],
        rows[nonzero],
        s=_DOT**2,
        c=_faces(color, samples.shape, shades)[nonzero],
        linewidths=0,
        zorder=3,
        gid="swarm",
    )
    diamond = None
    if highlight is not None:
        diamond = _diamond(ax, samples[highlight], positions)
    ax.add_artist(_Spread(ax, swarm, diamond, samples, positions, highlight))
    _zero_ticks(
        ax,
        np.count_nonzero(~nonzero, axis=0),
        positions,
        color if shades is None else _interp_style.NEUTRAL,
    )


def _zero_ticks(
    ax: mpl_axes.Axes,
    zeros: npt.NDArray[np.intp],
    positions: npt.NDArray[np.float64],
    color: str,
) -> None:
    """Draws a tick at zero, labelled with its count, for a swarm's zeros.

    Args:
        ax: The axes of the swarm.
        zeros: Each feature's rows whose attribution is exactly zero, a
            count, shape (n_features,); a feature with none gets no tick.
        positions: Each feature's row, shape (n_features,).
        color: The ticks' colour.
    """
    ticked = zeros > 0
    if not ticked.any():
        return
    ax.vlines(
        np.zeros(np.count_nonzero(ticked)),
        positions[ticked] - _ZERO_TICK,
        positions[ticked] + _ZERO_TICK,
        color=color,
        linewidth=1.2,
        zorder=3,
        gid="zeros",
    )
    # The counts stand in a column at the panel's right edge, where no
    # mark of a band can cover them.
    for y, count in zip(positions[ticked], zeros[ticked], strict=True):
        ax.annotate(
            f"0\N{MULTIPLICATION SIGN}{count}",
            (1.0, y),
            xycoords=("axes fraction", "data"),
            xytext=(3.0, 0.0),
            textcoords="offset points",
            ha="left",
            va="center",
            annotation_clip=False,
            fontsize="x-small",
            color=_interp_style.INK_SECONDARY,
            gid="zero_count",
        )


def _diamond(
    ax: mpl_axes.Axes,
    values: npt.NDArray[np.float64],
    positions: npt.NDArray[np.float64],
) -> mpl_collections.PathCollection:
    """Draws the highlighted row's attributions as dark diamonds, on top.

    Args:
        ax: The axes to draw into.
        values: The row's attribution to each feature, shape (n_features,).
        positions: Each feature's row, shape (n_features,).

    Returns:
        The diamonds.
    """
    return ax.scatter(
        values,
        positions,
        s=_DIAMOND,
        marker="D",
        facecolor=_interp_style.INK,
        edgecolor="white",
        linewidth=0.8,
        zorder=5,
        gid="highlight",
    )


class _Spread(mpl_artist.Artist):
    """Spreads a swarm's dots across their rows each time the axes draw.

    It draws nothing itself, and draws before the dots, once a constrained
    layout has set the axes' final size, so that the dots' spacing in
    points holds in the figure as drawn, at any size or resolution.
    """

    def __init__(
        self,
        ax: mpl_axes.Axes,
        swarm: mpl_collections.PathCollection,
        diamond: mpl_collections.PathCollection | None,
        samples: npt.NDArray[np.float64],
        positions: npt.NDArray[np.float64],
        highlight: int | None,
    ) -> None:
        """Keeps what the spreading needs.

        Args:
            ax: The axes of the swarm, its scale and limits set.
            swarm: The dots of the rows whose attribution is not exactly
                zero, in the order of ``samples[samples != 0]``.
            diamond: The highlighted row's diamonds, or ``None``.
            samples: Every row's attribution to each feature, shape
                (n_rows, n_features).
            positions: Each feature's row, shape (n_features,).
            highlight: ``highlight`` of :func:`plot_importance`.
        """
        super().__init__()
        self.set_zorder(0)
        self.set_in_layout(False)
        self._ax = ax
        self._swarm = swarm
        self._diamond = diamond
        self._samples = samples
        self._positions = positions
        self._highlight = highlight

    def draw(self, renderer: typing.Any) -> None:
        """Moves the dots, and the diamonds onto theirs, to their offsets.

        Args:
            renderer: The renderer, unused: nothing is drawn.
        """
        del renderer
        ax = self._ax
        forward, _ = _figures.scale_maps(ax)
        low, high = forward(np.array(ax.get_xlim()))
        bottom, top = ax.get_ylim()
        # Points of the axes per unit of the scale and per row.
        points = 72.0 / ax.figure.dpi
        across = ax.bbox.width * points / abs(high - low)
        down = ax.bbox.height * points / abs(top - bottom)
        samples = self._samples
        kept = samples != 0
        placed = forward(samples) * across
        heights = np.broadcast_to(self._positions, samples.shape).copy()
        for k in range(samples.shape[1]):
            spread = _swarm(placed[kept[:, k], k], 1.1 * _DOT, _HALF * down)
            heights[kept[:, k], k] += spread / down
        self._swarm.set_offsets(np.column_stack([samples[kept], heights[kept]]))
        if self._diamond is not None:
            row = self._highlight
            self._diamond.set_offsets(
                np.column_stack([samples[row], heights[row]])
            )


def _faces(
    color: str,
    shape: tuple[int, ...],
    shades: Sequence[npt.NDArray[np.float64] | None] | None,
) -> npt.NDArray[np.float64]:
    """The colour of each dot of a swarm.

    Args:
        color: The metric's colour.
        shape: The dots' shape, (n_rows, n_features).
        shades: ``shades`` of :func:`_marks`.

    Returns:
        RGBA colours, shape (n_rows, n_features, 4).
    """
    faces = np.broadcast_to(colors.to_rgba(color), (*shape, 4)).copy()
    if shades is not None:
        for k, shade in enumerate(shades):
            faces[:, k] = colors.to_rgba(_interp_style.NEUTRAL)
            if shade is not None:
                known = ~np.isnan(shade)
                faces[known, k] = _interp_style.RANK(shade[known])
    return faces


def _violin(
    ax: mpl_axes.Axes,
    values: npt.NDArray[np.float64],
    y: float,
    color: str,
    forward: Callable[[npt.ArrayLike], npt.NDArray[np.float64]],
    inverse: Callable[[npt.ArrayLike], npt.NDArray[np.float64]],
) -> None:
    """Draws the density of one feature's attributions about its row.

    The density is a Gaussian kernel density estimate, of Scott's
    bandwidth, of the values in the axis's coordinates, drawn over their
    range and scaled to the half-height :data:`_HALF` at its peak.

    Args:
        ax: The axes to draw into.
        values: The explained rows' attributions, shape (n_rows,).
        y: The feature's row.
        color: The metric's colour.
        forward: The map of values to the axis's coordinates.
        inverse: Its inverse.
    """
    placed = forward(values)
    if not np.ptp(placed) > 0:
        ax.vlines(
            values[0],
            y - _HALF,
            y + _HALF,
            color=color,
            linewidth=1.2,
            gid="violin",
        )
        return
    grid = np.linspace(placed.min(), placed.max(), _DENSITY_POINTS)
    density = stats.gaussian_kde(placed)(grid)
    width = _HALF * density / density.max()
    ax.fill_between(
        inverse(grid),
        y - width,
        y + width,
        facecolor=color,
        alpha=0.35,
        linewidth=0,
        gid="violin",
    )


def _swarm(
    x: npt.NDArray[np.float64], diameter: float, band: float
) -> npt.NDArray[np.float64]:
    """The offsets across a row that keep a row of dots from overlapping.

    From the smallest ``x`` up, each dot takes the offset nearest zero at
    which it overlaps no dot placed before it. If the offsets would leave
    the band, they are scaled into it, and the dots then overlap.

    Args:
        x: The dots' places along the row, in points, shape (n,).
        diameter: A dot's diameter, in points.
        band: The largest offset, in points.

    Returns:
        Each dot's offset, in points, shape (n,).
    """
    order = np.argsort(x, kind="stable")
    along = x[order]
    placed = np.zeros(len(along))
    start = 0
    for k in range(len(along)):
        while along[start] <= along[k] - diameter:
            start += 1
        if start == k:
            continue
        # Each nearer dot rules out the offsets within a diameter of it.
        reach = np.sqrt(diameter**2 - (along[start:k] - along[k]) ** 2)
        placed[k] = _nearest_free(
            placed[start:k] - reach, placed[start:k] + reach
        )
    widest = np.abs(placed).max(initial=0.0)
    if widest > band:
        placed *= band / widest
    offsets = np.empty_like(placed)
    offsets[order] = placed
    return offsets


def _nearest_free(
    low: npt.NDArray[np.float64], high: npt.NDArray[np.float64]
) -> float:
    """The number nearest zero inside none of the open intervals given.

    Args:
        low: The intervals' lower ends, shape (n,).
        high: Their upper ends, shape (n,).

    Returns:
        The number, an end of an interval or zero.
    """
    order = np.argsort(low, kind="stable")
    low = low[order]
    covered = np.maximum.accumulate(high[order])
    # The gaps between the merged intervals, open at both far ends.
    starts = np.concatenate([[-np.inf], covered])
    stops = np.concatenate([low, [np.inf]])
    gaps = starts <= stops
    nearest = np.clip(0.0, starts[gaps], stops[gaps])
    return float(nearest[np.argmin(np.abs(nearest))])


def _caption(
    attrs: Mapping[typing.Any, typing.Any],
    what: str,
    hidden: tuple[int, int],
    log: bool,
    kind: str,
    coloured: bool | None,
    ticked: bool,
) -> str:
    """What the marks and their error bars are, and what is not drawn.

    Args:
        attrs: The ``attrs`` of the table of importances.
        what: What a value is, as :func:`plot_importance` names it, such
            as ``"absolute attribution"``; ``"influence"`` or ``"absolute
            influence"`` for context rows.
        hidden: The features left out: with no effect, and beyond
            ``max_features``.
        log: Whether a panel is on a symmetric log scale.
        kind: ``kind`` of :func:`plot_importance`.
        coloured: Whether the dots are coloured by the rank of a value;
            ``None`` without ``color_by``.
        ticked: Whether a tick at zero counts a swarm's rows of zero.

    Returns:
        A caption of a few sentences.
    """
    rows = f"the {attrs['n_rows']:,} explained rows"
    # Each fit of a context row's influence leaves one row out.
    if what.endswith("influence"):
        noun, fit = "context row", "fit without a row"
        influence = _figures.INFLUENCE[attrs["method"]].format(
            "the explained rows'"
        )
        meaning = f" A context row's influence: {influence}."
    else:
        noun, fit, meaning = "feature", "coalition", ""
    if kind == "violin":
        caption = (
            f"Violins: the density of each {noun}'s {what} over {rows};"
            " bars, the middle half; white dots, the mean."
        )
    elif kind == "beeswarm":
        caption = f"Dots: each explained row's {what}, over {rows}."
    elif attrs["n_rows"] > 1:
        caption = f"Bars: each {noun}'s mean {what} over {rows}."
    else:
        caption = f"Bars: each {noun}'s {what} for one explained row."
    caption += meaning
    if coloured:
        caption += (
            " Colour: each row's value of the feature, ranked within the"
            " explained rows, from low (violet) to high (ochre); grey for a"
            " feature with no single value."
        )
    elif coloured is False:
        caption += (
            " Colour: grey, as no feature drawn has a numeric value in X"
            " under its name."
        )
    elif kind != "bar":
        caption += " Colour: the metric."
    if ticked:
        caption += " A tick at zero counts the rows with no effect."
    if attrs["uncertainty"] == "bootstrap":
        lower, upper = (f"{100 * one:g}" for one in attrs["interval"])
        caption += (
            f" Error bars: the {lower}–{upper}% bootstrap interval over "
            f"{rows}, {attrs['n_resamples']:,} resamples."
        )
    elif attrs["uncertainty"] == "method":
        lower, upper = (f"{100 * one:g}" for one in attrs["interval"])
        draws = _DRAWS[attrs["method"]]
        caption += (
            f" Error bars: the {lower}–{upper}% normal interval of the"
            f" method's own error, the rows fixed, from the"
            f" jackknife standard error over its {attrs['n_draws']:,}"
            f" {draws}."
        )
    exact = attrs.get("exact")
    if exact is not None:
        caption += (
            f" Each {fit} refit the whole model, any steps included."
            if exact
            else f" Each {fit} refit the final model alone; the"
            " pipeline's steps, any reducer included, stayed as fitted."
        )
    zero, beyond = hidden
    if zero or beyond:
        parts = [f"{zero:,} with no effect"] if zero else []
        parts += [f"{beyond:,} smaller ones"] if beyond else []
        caption += f" Not shown: {' and '.join(parts)}."
    if log:
        word = "influence" if noun == "context row" else "attribution"
        caption += _figures.symlog_caption(kind, noun, word)
    return caption


def _rows_caption(
    shapes: Sequence[str],
    signed: bool,
    uncertain: bool,
    example: int | None,
    cropped: str,
    kind: str,
) -> str:
    """What the rows below the top row draw, a sentence a kind of row.

    Args:
        shapes: What each row draws, as :func:`_draw_rows` returns it.
        signed: Whether the importances are signed.
        uncertain: Whether the top row has error bars.
        example: ``example`` of :func:`plot_importance`.
        cropped: The sentences on the heat maps' crops, as
            :func:`_figures.crop_caption` gives them.
        kind: ``kind`` of :func:`plot_importance`.

    Returns:
        The sentences, each after a space; empty with no rows.
    """
    if not shapes:
        return ""
    what = "mean attribution" if signed else "mean absolute attribution"
    sentences = {
        "image": (
            (
                f" Heat maps: an expanded image column's {what} over its"
                " pixels or patches"
                if example is None
                else " Heat maps: explained row"
                f" {example}'s own attribution"
                + ("" if signed else " in size")
                + " over its image's pixels or patches, drawn over it"
            )
            + ", summed over channels"
            + (", centred at zero." if signed else ".")
        ),
        "series": (
            f" Bars along a series: an expanded series column's {what} over"
            " its elements or patches."
        ),
        "component": (
            f" {_MARKS[kind]} by component: a reduction's components of"
            f" largest {what} in size by the first metric, in one order,"
            " labelled by their rank in explained variance; each axis gives the"
            " share of the total they carry."
        ),
        "embedding": (
            f" {_MARKS[kind]} by dimension: an embedding's dimensions of"
            f" largest {what} in size by the first metric, in one order;"
            " each axis gives the share of the total they carry."
        ),
    }
    caption = " Lower rows: one expanded column each, over the same rows."
    caption += "".join(sentences[one] for one in dict.fromkeys(shapes))
    caption += cropped
    if uncertain:
        caption += " Error bars apply to the top row only."
    return caption


def _highlight_caption(
    highlight: int, kind: str, what: str, shapes: Sequence[str]
) -> str:
    """What marks the highlighted row, in a sentence.

    Args:
        highlight: ``highlight`` of :func:`plot_importance`.
        kind: ``kind`` of :func:`plot_importance`.
        what: What a value is, such as ``"absolute attribution"`` or
            ``"influence"``.
        shapes: What each lower row draws, as :func:`_draw_rows` returns
            it.

    Returns:
        The sentence, after a space.
    """
    marks = {"bar": "Outlined", "violin": "Diamond", "beeswarm": "Diamond"}
    series = kind != "bar" and "series" in shapes
    return (
        f" {marks[kind]}{', and outlined along a series' if series else ''}:"
        f" explained row {highlight}'s own {what}."
    )


def _check_colour(kind: str, color_by: str | None, X: typing.Any) -> None:
    """Checks ``color_by`` and ``X`` of :func:`plot_importance`.

    Args:
        kind: ``kind`` of :func:`plot_importance`.
        color_by: ``None`` or ``"value"``.
        X: The explained rows, or ``None``.

    Raises:
        ValueError: If ``color_by`` is neither, or is ``"value"`` with a
            kind other than ``"beeswarm"`` or without ``X``, or if ``X``
            is given without it.
    """
    if color_by not in (None, "value"):
        raise ValueError(f"color_by must be None or 'value': {color_by=}")
    if color_by is None:
        if X is not None:
            raise ValueError("X only colours the dots: pass color_by='value'")
        return
    if kind != "beeswarm":
        raise ValueError(
            "color_by='value' colours the dots of kind='beeswarm', one a"
            f" row: {kind=}"
        )
    if X is None:
        raise ValueError("color_by='value' needs X, the explained rows")


def _shades(
    X: pd.DataFrame | npt.ArrayLike,
    top: interp.Explanation,
) -> dict[str, npt.NDArray[np.float64] | None]:
    """Each top-row feature's rows' places on the colour map of ranks.

    A row's place is the dense rank of its value among the explained rows'
    distinct values, scaled to [0, 1], so that a binary or a skewed column
    spans the map and ties share a place; a single distinct value is 0.5,
    and a missing one NaN.

    Args:
        X: The explained rows, as :func:`plot_importance` takes them.
        top: The attributions of the top row.

    Returns:
        Each feature's name -> its places, shape (n_rows,), or ``None``
        for a feature with no single number per row.

    Raises:
        ValueError: If ``X`` does not hold one row per explained row, or an
            array does not hold one column per feature.
    """
    names = list(top.feature_names)
    n_rows = top.values.shape[1]
    if isinstance(X, pd.DataFrame):
        table = X
    else:
        array = np.asarray(X)
        if array.ndim != 2 or array.shape[1] != len(names):
            raise ValueError(
                f"an array X must have one column per feature, {len(names)}"
                f" ({names}): {array.shape=}"
            )
        table = pd.DataFrame(array, columns=names).infer_objects()
    if len(table) != n_rows:
        raise ValueError(
            f"X must hold the {n_rows} explained rows, in order: {len(table)=}"
        )
    levels = top.levels or ("column",) * len(names)
    shades: dict[str, npt.NDArray[np.float64] | None] = {}
    for name, level in zip(names, levels, strict=True):
        column = table[name] if name in table.columns else None
        if (
            level != "column"
            or column is None
            or not pd.api.types.is_numeric_dtype(column)
        ):
            shades[name] = None
            continue
        values = column.to_numpy(dtype=float, na_value=np.nan)
        known = ~np.isnan(values)
        place = np.full(n_rows, np.nan)
        distinct, rank = np.unique(values[known], return_inverse=True)
        place[known] = rank / (len(distinct) - 1) if len(distinct) > 1 else 0.5
        shades[name] = place
    return shades


def _per_row(
    explanation: interp.Explanation,
    metric: interp.Metric,
    index: Sequence[int] | npt.NDArray[np.intp],
    signed: bool,
) -> npt.NDArray[np.float64]:
    """Each explained row's attributions to some features, for one metric.

    Args:
        explanation: The attributions.
        metric: One of its metrics.
        index: The positions of the features, shape (k,).
        signed: Whether to keep the sign, as the importances average them.

    Returns:
        The attributions, shape (n_rows, k).
    """
    names = [one.name for one in explanation.metrics]
    values = explanation.values[names.index(metric.name)][:, index]
    return values if signed else np.abs(values)


def _rank_bar(axes: Sequence[mpl_axes.Axes]) -> None:
    """Adds the colour bar of the ranks of values beside the top row.

    Args:
        axes: The top row's axes.
    """
    mappable = cm.ScalarMappable(colors.Normalize(0.0, 1.0), _interp_style.RANK)
    bar = axes[0].figure.colorbar(
        mappable, ax=list(axes), location="right", shrink=0.6, aspect=25
    )
    bar.set_ticks([0.0, 1.0], labels=["low", "high"])
    _figures.quiet_colorbar(bar, "small")
    bar.set_label(
        "rank within the explained rows",
        color=_interp_style.INK_SECONDARY,
        fontsize="small",
    )


# The width of a sidebar's bar, as a fraction of a ridge's row.
_STEP_BAR = 0.45
# The fraction of the tallest density below which the ridges' x axis is
# trimmed away at either end.
_TRIM = 1e-3
# The margin of a sidebar's values' axis beyond its bars, as a fraction of
# their span, which holds the value written beside each bar.
_SIDEBAR_MARGIN = 0.4
# The sentence of a build-up's caption on its order, by ``order_by``.
_ORDER_CAPTIONS = {
    "population": "Features in the order of the absolute value of their"
    " mean attribution over the explained rows, as the bar plot ranks them.",
    "row": "Features in the order of this row's own attributions.",
    None: "Features in a given order.",
}


@dataclasses.dataclass
class BuildupPlot:
    """A ridgeline of a density build-up, with the numbers it draws.

    Attributes:
        figure: The figure, or the subfigure, of the axes.
        axes: The ridges' axes, then one sidebar's axes per metric, in the
            order of the metrics.
        steps: The numbers drawn: one row per step, from the top ridge to
            the bottom one, labelled as drawn, with two columns per metric:
            its name (the score after the step) and ``<name>_change`` (its
            change from the step above; ``NaN`` for the first).
        caption: What the ridges, the line and the bars are, in a few
            sentences, for the figure's caption.
    """

    figure: mpl_figure.Figure | mpl_figure.SubFigure
    axes: tuple[mpl_axes.Axes, ...]
    steps: pd.DataFrame
    caption: str


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_buildup(
    buildup: interp.Buildup,
    metric: str | Sequence[str] | None = None,
    *,
    overlap: float = 1.5,
    scale: str = "auto",
    ax: Sequence[mpl_axes.Axes] | None = None,
    fig: mpl_figure.Figure | mpl_figure.SubFigure | None = None,
) -> BuildupPlot:
    """Draws how one row's predicted density builds up, as a ridgeline.

    Each step of :func:`lazy.interp.buildup` is a ridge, the first (no
    features) at the top and the full prediction at the bottom, drawn
    thicker. Every ridge shares one vertical scale, so heights compare
    across steps, and each lower ridge hides the one above where they
    overlap. A dashed line marks the true target. The x axis is trimmed to
    where any density exceeds a thousandth of the tallest, the true target
    kept in view.

    To the right of the ridges, a sidebar panel per metric draws each
    step's change in the metric as a bar in the metric's colour, with its
    value, on the ridges' rows. Its title names the metric, and its axis
    the units; the score with no features stands beside its first row
    ("base") and the full score beside its last ("full"). A new figure
    has a title that names the stage, the features' levels and the row,
    such as "Density build-up at the input, by column: explained row 12".
    The text takes the fonts of the attribution figures, as
    :func:`plot_importance` does. The plot changes no global state.

    Args:
        buildup: The build-up of :func:`lazy.interp.buildup`.
        metric: The name of one of ``buildup.metrics``, or a list of them,
            one sidebar panel each; ``None`` for every metric.
        overlap: How far a ridge's tallest peak may rise into the row above,
            as a fraction of a row; 0 for none.
        scale: The scale of each sidebar panel's changes: ``"linear"``,
            ``"symlog"``, or ``"auto"``, which is ``"symlog"`` in a panel
            whose largest absolute change is over ten times the next, and
            ``"linear"`` otherwise, as :func:`plot_importance` scales its
            bars. The axis label and the caption state a log scale.
        ax: The ridges' axes, then one axes per metric for its sidebar,
            which should share the ridges' y axis; ``None`` for new ones.
        fig: A figure or subfigure to draw the axes into; ``None`` for a
            new one. Ignored with ``ax``.

    Returns:
        The figure, its axes, the numbers drawn and a caption.

    Raises:
        ValueError: If ``metric`` names no metric of ``buildup.metrics`` or
            repeats one, ``overlap`` is negative or not finite, ``scale``
            is not one of its values, or ``ax`` does not hold one axes
            more than the metrics.
    """
    if buildup.grid is None:
        raise TypeError(
            "plot_buildup draws continuous densities on a grid, which "
            "classifiers do not have; class probabilities per step are in "
            "buildup.densities and buildup.classes"
        )
    # The metrics are chosen as Explanation.importance chooses them.
    positions = interp._metric_positions(  # noqa: SLF001 - see above.
        buildup.metrics, metric
    )
    if not (isinstance(overlap, numbers.Real) and 0 <= overlap < math.inf):
        raise ValueError(f"overlap must be a finite number >= 0: {overlap=}")
    if scale not in _SCALES:
        raise ValueError(f"scale must be one of {_SCALES}: {scale=}")
    chosen = [buildup.metrics[position] for position in positions]
    n_steps = len(buildup.steps)
    if ax is not None:
        axes = list(ax)
        if len(axes) != 1 + len(chosen):
            raise ValueError(
                "ax must hold the ridges' axes and one axes per metric,"
                f" {1 + len(chosen)}: {len(axes)=}"
            )
        ridges, *sidebars = axes
    else:
        width, _ = style.figsize("text")
        figure = fig or plt.figure(
            figsize=(width, 1.0 + 0.32 * n_steps), layout="constrained"
        )
        grid = figure.add_gridspec(
            1, 1 + len(chosen), width_ratios=[1.5, *[1.0] * len(chosen)]
        )
        ridges = figure.add_subplot(grid[0, 0])
        sidebars = [
            figure.add_subplot(grid[0, 1 + k], sharey=ridges)
            for k in range(len(chosen))
        ]
    level_of = dict(zip(buildup.feature_names, buildup.levels, strict=False))
    labels = [
        f"{label} (mixed)"
        if len(added) == 1 and level_of.get(added[0]) == "mixed"
        else label
        for label, added in zip(
            buildup.steps, buildup.features_added, strict=True
        )
    ]
    bases = np.arange(n_steps)[::-1].astype(float)
    _ridges(ridges, buildup, bases, labels, overlap)
    columns: dict[str, npt.NDArray[np.float64]] = {}
    logs = []
    for one, position, axis in zip(chosen, positions, sidebars, strict=True):
        scores = buildup.scores[position]
        changes, log = _sidebar(axis, one, scores, bases, scale)
        columns[one.name] = scores
        columns[f"{one.name}_change"] = np.concatenate([[np.nan], changes])
        logs.append(log)
    # A title would replace one that the caller set.
    if ax is None:
        _figures.suptitle(
            ridges.figure,
            f"Density build-up at {buildup.stage or 'the input'}"
            f"{_level(buildup.levels)}",
            buildup.n_members,
            f"explained row {buildup.row}",
        )
    return BuildupPlot(
        ridges.figure,
        (ridges, *sidebars),
        pd.DataFrame(columns, index=labels),
        _buildup_caption(buildup, any(logs)),
    )


def _ridges(
    ax: mpl_axes.Axes,
    buildup: interp.Buildup,
    bases: npt.NDArray[np.float64],
    labels: Sequence[str],
    overlap: float,
) -> None:
    """Draws the densities of a build-up as ridges, the first on top.

    Each ridge is filled with white under its line, and a later ridge is
    drawn above an earlier one, so that it hides the earlier one where
    they overlap. The ridges are ink, since the metrics' colours belong to
    the sidebar and the densities do not depend on a metric.

    Args:
        ax: The axes to draw into.
        buildup: The build-up.
        bases: The baseline of each step's ridge, shape (n_steps,).
        labels: The label of each step.
        overlap: ``overlap`` of :func:`plot_buildup`.
    """
    if buildup.grid is None:
        raise TypeError("plot_buildup needs a continuous grid")
    x = buildup.grid.centers
    densities = buildup.densities
    peak = float(densities.max()) or 1.0
    heights = densities / peak * (1.0 + overlap)
    n_steps = len(bases)
    color = _interp_style.INK
    for step in range(n_steps):
        last = step == n_steps - 1
        base, top = bases[step], bases[step] + heights[step]
        z = 3 + 3 * step
        ax.fill_between(x, base, top, color="white", lw=0, zorder=z)
        ax.fill_between(
            x,
            base,
            top,
            color=color,
            alpha=0.3 if last else 0.08,
            lw=0,
            zorder=z + 1,
        )
        ax.plot(x, top, color=color, lw=1.6 if last else 0.9, zorder=z + 2)
    _truth_in_view([ax], x, densities, buildup.y, zorder=3 + 3 * n_steps)
    ax.set_yticks(bases, labels)
    ax.set_ylim(-0.25, n_steps + overlap)
    _figures.quiet_axes(ax)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("target", color=_interp_style.INK_SECONDARY)


def _truth_in_view(
    axes: Sequence[mpl_axes.Axes],
    x: npt.NDArray[np.float64],
    densities: npt.NDArray[np.float64],
    truth: float,
    *kept: float,
    zorder: float = 2.0,
) -> None:
    """Draws the true target as a dashed line, and trims the x axis.

    The x axis keeps where any density exceeds ``_TRIM`` of their
    peak, the true target and ``kept``, with a margin of 3% of the span;
    with no density above zero, it is left as matplotlib scales it.

    Args:
        axes: The axes to draw the line into, which share their x axis.
        x: The grid's centres, shape (n_bins,).
        densities: The densities on them, shape (n_bins,) or
            (n_densities, n_bins).
        truth: The true target.
        *kept: Other targets to keep in view.
        zorder: The line's z-order.
    """
    for ax in axes:
        ax.axvline(
            truth,
            color=_interp_style.INK,
            ls="--",
            lw=0.8,
            zorder=zorder,
            gid="truth",
        )
    peak = float(densities.max()) or 1.0
    shown = np.flatnonzero(np.atleast_2d(densities).max(axis=0) > _TRIM * peak)
    if not shown.size:
        return
    ends = [truth, *kept, x[shown[0]], x[shown[-1]]]
    low, high = min(ends), max(ends)
    pad = 0.03 * (high - low or 1.0)
    axes[0].set_xlim(low - pad, high + pad)


def _sidebar(
    ax: mpl_axes.Axes,
    metric: interp.Metric,
    scores: npt.NDArray[np.float64],
    bases: npt.NDArray[np.float64],
    scale: str,
) -> tuple[npt.NDArray[np.float64], bool]:
    """Draws each step's change in one metric as a bar, with its value.

    Args:
        ax: The axes to draw into.
        metric: The metric of this panel.
        scores: The score after each step, shape (n_steps,), in the
            metric's units.
        bases: The row of each step, shape (n_steps,).
        scale: ``scale`` of :func:`plot_buildup`.

    Returns:
        The changes, shape (n_steps - 1,), and whether the panel is on a
        symmetric log scale, as a tuple (changes, log).
    """
    changes = np.diff(scores)
    log, linthresh = _figures.log_scale(np.abs(changes), "bar", scale)
    if log:
        ax.set_xscale("symlog", linthresh=linthresh, linscale=1.0)
    ax.barh(
        bases[1:],
        changes,
        height=_STEP_BAR,
        color=_interp_style.metric_color(metric.name),
        zorder=3,
    )
    ax.axvline(0.0, color=_interp_style.BASELINE, lw=0.8, zorder=2.5)
    # The margin, in the axis's own scale, holds each bar's value; a bar's
    # base at zero stays at the panel's edge when every bar has one sign.
    ax.margins(x=_SIDEBAR_MARGIN)
    for step, change in enumerate(changes, start=1):
        ax.text(
            change,
            bases[step],
            f" {change:+.2g} ",
            ha="left" if change >= 0 else "right",
            va="center",
            color=_interp_style.INK,
            fontsize="small",
        )
    # The base and full scores stand in a column at the panel's right
    # edge, where no bar can cover them.
    for word, score, base in (
        ("base", scores[0], bases[0]),
        ("full", scores[-1], bases[-1]),
    ):
        ax.annotate(
            f"{word} {score:.3g}",
            (1.0, base),
            xycoords=("axes fraction", "data"),
            xytext=(3.0, 0.0),
            textcoords="offset points",
            ha="left",
            va="center",
            annotation_clip=False,
            fontsize="x-small",
            color=_interp_style.INK_SECONDARY,
            gid=word,
        )
    _figures.quiet_axes(ax)
    ax.tick_params(axis="y", labelleft=False)
    if log:
        _figures.decade_ticks(ax, linthresh)
    else:
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=2, min_n_ticks=2))
    # The units go on a line of their own, since a sidebar is narrow.
    ax.set_xlabel(
        f"change\n({metric.units})" + ("\n(symlog)" if log else ""),
        color=_interp_style.INK_SECONDARY,
    )
    ax.set_title(
        metric.label, color=_interp_style.INK, loc="left", fontsize="medium"
    )
    return changes, log


def _buildup_caption(buildup: interp.Buildup, log: bool) -> str:
    """What a build-up's ridges, line and bars are.

    Args:
        buildup: The build-up drawn.
        log: Whether a sidebar panel is on a symmetric log scale.

    Returns:
        A caption of a few sentences.
    """
    stage = buildup.stage or "the input"
    level = _level_detail(
        buildup.levels, buildup.sources, buildup.feature_names
    )
    parts = [
        f"Ridges: the predicted density of explained row {buildup.row} after"
        f" adding the features at {stage}{level} in order,"
        " from none at the top (the model's estimate of the target's"
        " marginal distribution) to all at the bottom.",
        "Dashed line: the true value.",
        "Bars: each step's change in the score, the feature's marginal"
        " contribution given the features above it in this order, not its"
        " attribution.",
        _ORDER_CAPTIONS[buildup.order_by],
    ]
    n_folded = len(buildup.features_added[-1])
    if n_folded > 1:
        which = "remaining" if buildup.order_by is None else "smaller"
        parts.append(
            f"The last step adds the {n_folded} {which} features together."
        )
    parts.append(
        "Each step refit the whole model, its steps included."
        if buildup.exact
        else "Each step refit the final model alone; the pipeline's steps"
        " stayed as fitted."
    )
    return " ".join(parts) + (_figures.symlog_caption("bar") if log else "")


# The lanes of the context rows' ticks, as (bottom, top) on their axes:
# the rows that help, or raise a prediction, above those that hurt.
_LANES = {"up": (0.55, 0.95), "down": (0.05, 0.45)}
# The width of a context row's tick, in points, at no influence and at the
# largest drawn.
_TICK_WIDTHS = (0.6, 3.0)


@dataclasses.dataclass
class ContextDensityPlot:
    """A row's density over its context rows' targets, with the numbers.

    Attributes:
        figure: The figure of the axes.
        axes: The density's axes, then the lanes' axes below it.
        context: The context rows drawn, one row each, indexed by their
            position in ``X_context``, from the most positive influence to
            the most negative: ``y_context``, the row's target, and
            ``influence``, its attribution for the explained row, in the
            metric's units, and ``lane``, ``"up"`` or ``"down"``.
        caption: What the line, the ticks, their lanes, colours and widths
            are, in a few sentences, for the figure's caption.
    """

    figure: mpl_figure.Figure
    axes: tuple[mpl_axes.Axes, mpl_axes.Axes]
    context: pd.DataFrame
    caption: str


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_context_density(  # noqa: GS030 - scikit-learn's X.
    explanation: interp.ContextExplanation,
    row: int,
    *,
    model: typing.Any,
    X: typing.Any,
    metric: str | None = None,
    max_context: int | None = interp._MAX_CONTEXT,  # noqa: SLF001 - one default.
) -> ContextDensityPlot:
    """Draws one explained row's density over the context rows' targets.

    The top panel draws the row's predicted density, from
    ``model.predict_distribution``, on the grid on which the explanation
    scored it (its ``grid``), or, for an explanation that keeps none, on
    the model's grid, with its true
    target as a dashed line. Its x axis is trimmed to where the density
    exceeds a thousandth of its peak, the true target and the context
    targets drawn kept in view. Below, each context row is a tick at its
    target, in one of two lanes: the upper the rows whose influence on
    the row's metric is positive (they help a score, or raise the mean),
    the lower those whose influence is negative. A tick's colour is its
    influence on :data:`lazy.plotting._interp_style.DIVERGING`, centred at
    zero, blue for a positive one, and its width grows with the influence's
    size. A context row of no influence is not drawn. The text takes the
    fonts of the attribution figures, and the plot changes no global
    state.

    Args:
        explanation: The attributions of
            :func:`lazy.interp.explain_context`, which keep ``y_context``
            and ``y``.
        row: The position of an explained row.
        model: The fitted model that was explained.
        X: The explained rows, as given to :func:`lazy.interp.explain_context`,
            shape (n_rows, n_columns).
        metric: The name of one of the explanation's metrics; ``None`` for
            the first.
        max_context: The most context rows to draw, those of largest
            absolute influence; ``None`` for every row of nonzero
            influence. The caption counts those left out.

    Returns:
        The figure, its axes, the numbers drawn and a caption.

    Raises:
        ValueError: If the explanation keeps no ``y_context`` or ``y``,
            ``row`` is not an explained row, ``X`` does not hold the
            explained rows, ``metric`` names no metric of the explanation
            or ``max_context`` is not a positive integer or ``None``.
        sklearn.exceptions.NotFittedError: If ``model`` is not fitted.
    """
    if explanation.y_context is None or explanation.y is None:
        raise ValueError(
            "plot_context_density needs the targets of the context and of"
            " the explained rows, which explain_context keeps: this"
            " ContextExplanation was made by hand or pickled before"
        )
    n_rows = explanation.values.shape[1]
    _inputs.check_row("row", row, n_rows)
    if len(X) != n_rows:
        raise ValueError(
            f"X must hold the {n_rows} explained rows: got {len(X)} rows"
        )
    _figures.check_most("max_context", max_context)
    position = interp._metric_index(  # noqa: SLF001 - the metric lookup explain uses.
        explanation.metrics, metric
    )
    chosen = explanation.metrics[position]
    query = (
        X.iloc[row : row + 1]
        if isinstance(X, pd.DataFrame)
        else np.asarray(X)[row : row + 1]
    )
    final = explanation.y is not None and _inputs.are_classes(explanation.y)
    class_metric = any(
        one.name in ("brier", "log_loss", "rps", "p_true")
        or one.name.startswith("p:")
        for one in explanation.metrics
    )
    end = model
    while hasattr(end, "steps"):
        end = end.steps[-1][1]
    requested = (
        end._requested_task() == "classification"  # noqa: SLF001 - package-internal task check.
        if isinstance(end, lazy_base.BaseDensityRegressor)
        else False
    )
    if explanation.grid is None and (
        final
        or class_metric
        or requested
        or getattr(end, "task_", None) == "classification"
    ):
        raise TypeError(
            "plot_context_density draws continuous densities on a grid, which "
            "classifiers do not have; use explanation.as_explanation().plot()"
        )
    truth = float(explanation.y[row])
    grid = explanation.grid
    if grid is None:
        grid = interp._grid(  # noqa: SLF001 - the model's own grid.
            None, model, explanation.y_context, explanation.y
        )
    density = model.predict_distribution(query).on_grid(grid)[0]
    influence = explanation.values[position, row]
    drawn = np.flatnonzero(influence != 0)
    n_zero = len(influence) - len(drawn)
    order = np.argsort(-np.abs(influence[drawn]), kind="stable")
    drawn = drawn[order[:max_context]]
    n_beyond = len(order) - len(drawn)
    drawn = drawn[np.argsort(-influence[drawn], kind="stable")]
    targets = explanation.y_context[explanation.context_rows[drawn]]
    table = pd.DataFrame(
        {
            "y_context": targets,
            "influence": influence[drawn],
            "lane": np.where(influence[drawn] > 0, "up", "down"),
        },
        index=pd.Index(explanation.context_rows[drawn], name="context_row"),
    )

    width, _ = style.figsize("text")
    figure = plt.figure(figsize=(width, 0.5 * width), layout="constrained")
    top, lanes = figure.subplots(
        2, 1, sharex=True, gridspec_kw={"height_ratios": [3.0, 1.0]}
    )
    x = grid.centers
    ink = _interp_style.INK
    top.fill_between(x, 0.0, density, color=ink, alpha=0.08, lw=0)
    top.plot(x, density, color=ink, lw=1.2)
    _truth_in_view([top, lanes], x, density, truth, *targets)
    top.set_ylim(0.0, 1.05 * (float(density.max()) or 1.0))
    _figures.quiet_axes(top)
    top.tick_params(axis="x", labelbottom=False)
    top.tick_params(axis="y", labelcolor=_interp_style.INK_SECONDARY)
    top.set_ylabel(
        "density\n(inverse target units)", color=_interp_style.INK_SECONDARY
    )

    norm, cmap = _figures.colour_norm(table["influence"].to_numpy(), True)
    words = _figures.MOVES[chosen.directed]
    verbs = [word[:-1] for word in words]
    for lane, word in zip(_LANES, words, strict=True):
        part = table[table["lane"] == lane]
        bottom, ceiling = _LANES[lane]
        segments = [
            [(target, bottom), (target, ceiling)]
            for target in part["y_context"]
        ]
        size = np.abs(part["influence"].to_numpy()) / norm.vmax
        lanes.add_collection(
            mpl_collections.LineCollection(
                segments,
                colors=cmap(norm(part["influence"])),
                linewidths=_TICK_WIDTHS[0]
                + (_TICK_WIDTHS[1] - _TICK_WIDTHS[0]) * size,
                gid=lane,
            )
        )
    lanes.set_ylim(0.0, 1.0)
    lanes.set_yticks(
        [sum(_LANES["up"]) / 2, sum(_LANES["down"]) / 2], labels=list(words)
    )
    _figures.quiet_axes(lanes)
    lanes.grid(axis="x", visible=False)
    lanes.set_xlabel("target", color=_interp_style.INK_SECONDARY)
    bar = figure.colorbar(
        cm.ScalarMappable(norm, cmap),
        ax=[top, lanes],
        location="right",
        shrink=0.6,
        aspect=25,
    )
    _figures.quiet_colorbar(bar, "small")
    bar.set_label(
        f"influence ({chosen.units})",
        color=_interp_style.INK_SECONDARY,
        fontsize="small",
    )
    _figures.suptitle(
        figure,
        f"Explained row {row}",
        explanation.n_members,
        # Two lines, so that the title fits the text's width.
        f"predicted density and the context rows' targets,\nby influence"
        f" on {chosen.label}",
    )
    caption = (
        f"Line: explained row {row}'s predicted density; dashed line: its"
        f" true target. Ticks: one per context row, at its target; the upper"
        f" lane holds the rows that {verbs[0]} the row's {chosen.label}"
        f" (positive influence), the lower those that {verbs[1]} it."
        " Colour: the influence, blue for positive and warm for negative,"
        " centred at zero; width grows with its size. A context row's"
        " influence: "
        + _figures.INFLUENCE[explanation.method].format("the row's")
        + "."
    )
    parts = [f"{n_zero:,} with no influence"] if n_zero else []
    parts += [f"{n_beyond:,} of smaller influence"] if n_beyond else []
    if parts:
        caption += f" Not shown: {' and '.join(parts)}."
    return ContextDensityPlot(figure, (top, lanes), table, caption)
