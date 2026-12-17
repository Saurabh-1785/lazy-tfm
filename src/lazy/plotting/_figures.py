# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The helpers that the attribution figures share.

:mod:`lazy.plotting.attribution`, :mod:`lazy.plotting.row` and
:mod:`lazy.plotting.rows` draw with these: the checks of their arguments,
the readings of features' names and of items, the words of their titles
and captions, the look of their axes, the symmetric log scale of their
bars and the heat maps of images. Their colours and fonts are those of
:mod:`lazy.plotting._interp_style`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import math
import numbers
import os
import pathlib
import typing

import matplotlib as mpl
from matplotlib import axes as mpl_axes
from matplotlib import colors
from matplotlib import figure as mpl_figure
from matplotlib import font_manager
from matplotlib import ticker
from matplotlib.backends import backend_agg
import numpy as np
import numpy.typing as npt
import pandas as pd
from PIL import Image

from lazy import _granularity
from lazy import _typing
from lazy import image as image_lib
from lazy import interp
from lazy.plotting import _interp_style

# The modalities whose columns hold items that a panel draws, in the
# order of their panels.
ITEMS = ("image", "spectrum", "time", "text")
SERIES = ("spectrum", "time")


def series_label(kind: str) -> str:
    """Axis label for 1D series or spectral element panels."""
    return (
        "position in the spectrum"
        if kind == "spectrum"
        else "position in the series"
    )


METHOD_LABELS = {
    "shapley": "Shapley values",
    "loco": "Leave one covariate out",
    "permutation": "Permutation importance",
    "gradient": "Gradient times input",
    "integrated_gradients": "Integrated gradients",
    "loo": "Leave one out",
}

# What a context row's influence on explained rows is, by method, with
# whose score it is to fill in.
INFLUENCE = {
    "loo": "{} metric with the whole context minus that without the row",
    "gradient": (
        "the gradient of {} metric in the context row's features times"
        " their offsets from the baseline"
    ),
}

# The words for a positive and a negative attribution, by whether the
# metric has a direction: a score that a row helps or hurts, else a value
# that it raises or lowers.
MOVES = {True: ("helps", "hurts"), False: ("raises", "lowers")}

# The thickness of a bar, as a fraction of a row: the rest is air between
# the bars.
BAR_HEIGHT = 0.62

# The hatch of a negative bar.
_HATCH = "////"

# The ratio of the largest feature's reach to the next above which "auto"
# draws a panel on a symmetric log scale: of the largest bar to the next, or
# of the largest absolute attribution over the rows to the next.
_DOMINANCE = 10.0

# The least space between the ticks of a symlog axis, in inches, so that
# labels such as "-10^-2" and "0" do not overlap.
_TICK_GAP = 0.55

# The longest text a bar's label shows of a value.
_LONGEST_VALUE = 16

# The suffixes of the image files that a column of paths holds.
_IMAGE_SUFFIXES = frozenset(
    suffix.lower() for suffix in Image.registered_extensions()
)


def check_most(name: str, most: typing.Any) -> None:
    """Checks a most number of features to draw.

    Args:
        name: The argument, for the error.
        most: Its value.

    Raises:
        ValueError: If ``most`` is neither ``None`` nor a positive integer.
    """
    if most is not None and (
        not isinstance(most, numbers.Integral)
        or isinstance(most, bool)
        or most < 1
    ):
        raise ValueError(f"{name} must be a positive integer: {most=}")


def sources(explanation: interp.Explanation) -> tuple[str, ...]:
    """Each feature's source column.

    Args:
        explanation: The attributions.

    Returns:
        Its ``sources``, or, for an explanation made by hand without them,
        each feature as its own source; :func:`~lazy.plotting.plot_importance`
        then opens none.
    """
    return explanation.sources or explanation.feature_names


def levels(explanation: interp.Explanation) -> tuple[str, ...]:
    """Each feature's level.

    Args:
        explanation: The attributions.

    Returns:
        Its ``levels``, or ``"embedding"`` for each feature of an
        explanation made by hand without them.
    """
    return explanation.levels or ("embedding",) * len(explanation.feature_names)


def bounds(
    explanation: interp.Explanation, positions: Sequence[int]
) -> npt.NDArray[np.intp] | None:
    """The bounds of an opened source column's elements, or patches.

    Args:
        explanation: The attributions.
        positions: The positions of features of one source column, all of
            its elements or patches or those that no group holds.

    Returns:
        Each feature's (start, stop) index along each axis that it spans,
        from the explanation's ``element_grids``, shape (n_features,
        n_axes, 2); ``None`` if the features are not at the level
        ``"element"`` or ``"patch"``.

    Raises:
        ValueError: If the features are elements or patches and the
            explanation's ``element_grids`` do not give them.
    """
    if levels(explanation)[positions[0]] not in ("element", "patch"):
        return None
    source = sources(explanation)[positions[0]]
    grid = (explanation.element_grids or {}).get(source)
    names = (
        [] if grid is None else _granularity.element_features(source, *grid)[0]
    )
    index = {name: k for k, name in enumerate(names)}
    wanted = [explanation.feature_names[k] for k in positions]
    if grid is None or not all(name in index for name in wanted):
        raise ValueError(
            f"the features of {source!r} are elements or patches, and the"
            f" explanation's element_grids must give their items' shape"
            f" and patch, as {{{source!r}: (shape, patch)}}: {grid=}"
        )
    found = _granularity.element_bounds(*grid)
    return found[[index[name] for name in wanted]]


def item_kinds(X: pd.DataFrame | None) -> dict[str, str]:
    """The modality of each column of items of a table, from its first row.

    Args:
        X: The table, or ``None``.

    Returns:
        ``{column: modality}`` for each column whose first value is an
        item: ``"image"`` for a numeric array of two or more axes, a
        Pillow image, a path or a string that names an image file;
        ``"text"`` for any other string of two or more words, so that a
        single word, such as a category, is a tabular value; ``"time"``
        for any other numeric array or list.
    """
    found = {}
    for name, first in ({} if X is None else X.iloc[0]).items():
        if isinstance(first, Image.Image | os.PathLike) or (
            isinstance(first, str)
            and pathlib.PurePath(first).suffix.lower() in _IMAGE_SUFFIXES
        ):
            found[str(name)] = "image"
        elif isinstance(first, str) and len(first.split()) > 1:
            found[str(name)] = "text"
        elif (
            isinstance(first, np.ndarray | list)
            and np.asarray(first).dtype.kind in "biuf"
        ):
            found[str(name)] = "image" if np.ndim(first) >= 2 else "time"
    return found


def read_pixels(item: typing.Any) -> npt.NDArray[typing.Any]:
    """An image item's pixels, in their own type.

    Args:
        item: An array, a Pillow image, or the path of an image file.

    Returns:
        Its pixels, shape (height, width, ...), a file or a Pillow image
        read as 8-bit RGB unless it is one band of more than 8 bits.
    """
    return np.asarray(image_lib._read(item, image_lib._rgb))  # noqa: SLF001 - one reading of an image.


def shown(value: typing.Any) -> str | None:
    """A tabular value as text.

    Args:
        value: The value.

    Returns:
        An integer as it is, a real number as an integer if it is one
        below a million, else to 3 significant figures, a string cut to
        :data:`_LONGEST_VALUE` characters with an ellipsis; ``None`` for
        any other value, such as an item.
    """
    if isinstance(value, numbers.Integral | np.bool_):
        return f"{value}"
    if isinstance(value, numbers.Real):
        number = float(value)
        if number.is_integer() and abs(number) < 1e6:
            return f"{int(number)}"
        return f"{number:.3g}"
    if isinstance(value, str):
        return cut(value, _LONGEST_VALUE)
    return None


def cut(text: str, most: int) -> str:
    """A text cut to its first characters, with an ellipsis.

    Args:
        text: The text.
        most: The most characters it keeps, the ellipsis included.

    Returns:
        The text if it is short enough, else its first ``most - 1``
        characters, without trailing spaces, and an ellipsis.
    """
    if len(text) <= most:
        return text
    return text[: most - 1].rstrip() + "\N{HORIZONTAL ELLIPSIS}"


def measure(text: str, font: font_manager.FontProperties) -> float:
    """The width of a line of text as the figures draw it, in points.

    The text is measured by Agg at the figures' dpi, with its hinting,
    which can widen a line by a few percent over its outlines.

    Args:
        text: The text.
        font: Its font.

    Returns:
        The width.
    """
    dpi = float(mpl.rcParams["figure.dpi"])
    width, _, _ = backend_agg.RendererAgg(
        1, 1, dpi
    ).get_text_width_height_descent(text, font, ismath=False)
    return float(width) * 72.0 / dpi


def suptitle(
    figure: mpl_figure.Figure | mpl_figure.SubFigure,
    head: str,
    n_members: int | None,
    tail: str,
) -> None:
    """Titles an attribution figure: what, where, the ensemble, and how.

    Args:
        figure: The figure.
        head: The method, the stage and the level.
        n_members: The ensemble's number of members; ``None`` for none.
        tail: What the figure shows.
    """
    pooled = "" if n_members is None else f" (ensemble of {n_members})"
    figure.suptitle(
        f"{head}{pooled}: {tail}",
        color=_interp_style.INK,
        x=0.0,
        ha="left",
        fontweight="bold",
    )


def symlog_caption(
    kind: str, noun: str = "feature", word: str = "attribution"
) -> str:
    """The sentence of a caption that explains a symlog axis.

    Args:
        kind: ``kind`` of :func:`~lazy.plotting.plot_importance`.
        noun: What the panel's rows are, such as ``"context row"``.
        word: What their values are, such as ``"influence"``.

    Returns:
        The sentence, after a space.
    """
    reach = (
        "second-largest bar"
        if kind == "bar"
        else f"median {noun}'s largest absolute {word} over the rows"
    )
    return (
        f" A symlog axis is linear up to the panel's {reach} and"
        " logarithmic beyond."
    )


def quiet_axes(ax: mpl_axes.Axes) -> None:
    """Makes the axes recede behind the bars.

    A hairline grid marks the values, the features' axis has no line and no
    ticks, and the values' axis keeps a thin line and short ticks.

    Args:
        ax: The axes of a panel.
    """
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set(color=_interp_style.BASELINE, linewidth=0.6)
    ax.grid(axis="x", color=_interp_style.GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(
        axis="x",
        which="both",
        top=False,
        direction="out",
        length=3,
        width=0.6,
        color=_interp_style.BASELINE,
        labelcolor=_interp_style.INK_SECONDARY,
    )
    ax.tick_params(
        axis="y",
        which="both",
        left=False,
        right=False,
        pad=3,
        labelcolor=_interp_style.INK,
    )


def quiet_columns(ax: mpl_axes.Axes, label: str) -> None:
    """Makes a panel of vertical bars recede behind them, with a zero line.

    Args:
        ax: The axes of the panel.
        label: The label of its horizontal axis.
    """
    ax.axhline(0.0, color=_interp_style.BASELINE, lw=0.8, zorder=2.5)
    ax.grid(axis="y", color=_interp_style.GRID, linewidth=0.6)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    quiet_frame(ax, label)


def quiet_frame(ax: mpl_axes.Axes, label: str) -> None:
    """Thins a panel's left and bottom axes, hides the others, greys ticks.

    Args:
        ax: The axes of the panel.
        label: The label of its horizontal axis.
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set(color=_interp_style.BASELINE, linewidth=0.6)
    ax.tick_params(
        which="both",
        top=False,
        right=False,
        length=2,
        width=0.6,
        color=_interp_style.BASELINE,
        labelcolor=_interp_style.INK_SECONDARY,
        labelsize="x-small",
    )
    ax.set_xlabel(label, color=_interp_style.INK_SECONDARY, fontsize="x-small")


def scale_bar(bar: typing.Any, signed: bool) -> None:
    """Ticks a panel's colour bar at its ends and zero, greyed and small.

    Args:
        bar: The colour bar, of a norm from :func:`colour_norm`.
        signed: Whether its values are signed.
    """
    top = float(typing.cast(float, bar.mappable.norm.vmax))
    bar.set_ticks([-top, 0.0, top] if signed else [0.0, top])
    bar.ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2g"))
    quiet_colorbar(bar, "x-small")


def quiet_colorbar(bar: typing.Any, size: str) -> None:
    """Hides a colour bar's frame and greys its small ticks."""
    bar.outline.set_visible(False)
    bar.ax.tick_params(
        labelsize=size, length=2, labelcolor=_interp_style.INK_SECONDARY
    )


def compact_linear_ticks(ax: mpl_axes.Axes, *, nbins: int = 2) -> None:
    """Limits linear x-ticks on narrow bar panels and uses scientific offsets.

    Args:
        ax: The axes of the panel.
        nbins: Maximum number of intervals between ticks.
    """
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=nbins, min_n_ticks=2))
    formatter = ticker.ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((-2, 3))
    ax.xaxis.set_major_formatter(formatter)


def split_bars(
    ax: mpl_axes.Axes,
    positions: npt.NDArray[np.float64],
    positive: npt.NDArray[np.float64],
    negative: npt.NDArray[np.float64] | None,
    colour: str,
) -> None:
    """Draws solid bars to the right of zero and hatched ones to the left.

    Args:
        ax: The axes to draw into.
        positions: Each bar's row, shape (n,).
        positive: The solid bars, shape (n,).
        negative: The hatched bars, shape (n,); ``None`` for none.
        colour: The metric's colour.
    """
    height = BAR_HEIGHT
    ax.barh(positions, positive, height=height, color=colour, lw=0)
    if negative is not None:
        ax.barh(
            positions,
            negative,
            height=height,
            facecolor="white",
            edgecolor=colour,
            hatch=_HATCH,
            linewidth=0.8,
            gid="negative",
        )


def log_scale(
    reach: npt.NDArray[np.float64], kind: str, scale: str
) -> tuple[bool, float]:
    """Whether a panel is on a symmetric log scale, and its linear range.

    Args:
        reach: How far each feature's marks reach from zero, shape
            (n_features,).
        kind: ``kind`` of :func:`~lazy.plotting.plot_importance`.
        scale: ``scale`` of :func:`~lazy.plotting.plot_importance`.

    Returns:
        Whether the panel is on a symmetric log scale, and the half-width
        of the linear range that such a scale would have, as a tuple
        (log, linthresh).
    """
    sizes = np.sort(reach)[::-1]
    # A bar panel compares its largest bar with the next. A distribution
    # compares its widest feature with a typical one, the median of the
    # features that reach past zero: several wide features can each be
    # far wider than the rest without one being ten times the next.
    # The widest is left out of the median, which it would pull up: with
    # two features, the median is the other one.
    reaching = sizes[1:][sizes[1:] > 0]
    typical = (
        (sizes[1] if len(sizes) > 1 else 0.0)
        if kind == "bar"
        else (float(np.median(reaching)) if len(reaching) else 0.0)
    )
    log = scale == "symlog" or (
        scale == "auto"
        and len(sizes) > 1
        and typical > 0
        and sizes[0] > _DOMINANCE * typical
    )
    second = typical if typical > 0 else (sizes[0] if sizes.size else 0.0)
    return bool(log), float(second or 1.0)


def scale_maps(
    ax: mpl_axes.Axes,
) -> tuple[
    Callable[[npt.ArrayLike], npt.NDArray[np.float64]],
    Callable[[npt.ArrayLike], npt.NDArray[np.float64]],
]:
    """The maps of a panel's values to its axis's coordinates and back.

    Args:
        ax: The axes of a panel, on a linear or a symmetric log scale.

    Returns:
        The forward map and its inverse, each of an array of any shape.
    """
    if ax.get_xscale() == "linear":
        return np.asarray, np.asarray
    transform = ax.xaxis.get_transform()
    inverted = transform.inverted()

    def forward(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The values in the axis's coordinates."""
        shape = np.shape(values)
        return transform.transform(np.ravel(values)).reshape(shape)

    def inverse(values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """The axis's coordinates as values."""
        shape = np.shape(values)
        return inverted.transform(np.ravel(values)).reshape(shape)

    return forward, inverse


def decade_ticks(ax: mpl_axes.Axes, linthresh: float) -> None:
    """Ticks a symlog axis at zero and at the decades past its linear range.

    Matplotlib's default ticks of a symlog axis crowd its linear range,
    where their labels overlap; :class:`_DecadeLocator` places them as
    the axis is drawn.

    Args:
        ax: The axes of a panel on a symmetric log scale.
        linthresh: The half-width of its linear range.
    """
    ax.xaxis.set_major_locator(_DecadeLocator(ax, linthresh))
    ax.xaxis.set_minor_locator(ticker.NullLocator())


class _DecadeLocator(ticker.Locator):
    """Zero, and the decades past a linear range, spaced to be read.

    The ticks are chosen when the axis is drawn, at the panel's final
    width. Outwards from zero, on each side, the outermost decade is kept
    first, so that the far end is labelled, then each decade inwards that
    is :data:`_TICK_GAP` from every tick kept.
    """

    def __init__(self, ax: mpl_axes.Axes, linthresh: float) -> None:
        """Stores the axes and the half-width of its linear range."""
        self.ax = ax
        self.linthresh = linthresh

    def __call__(self) -> list[float]:
        """The ticks of the axis as it is now."""
        ax = self.ax
        low, high = ax.get_xlim()
        top = max(abs(low), abs(high))
        first = math.ceil(math.log10(self.linthresh))
        decades = 10.0 ** np.arange(first, math.floor(math.log10(top)) + 1)
        if not decades.size:
            decades = np.array([10.0**first])
        forward, _ = scale_maps(ax)
        span = np.ptp(forward(np.array([low, high])))
        gap = _TICK_GAP * span * ax.figure.dpi / max(ax.bbox.width, 1.0)
        kept = [0.0]
        places = [float(forward(np.array([0.0]))[0])]
        for sign in (1.0, -1.0):
            for decade in sign * decades[::-1]:
                place = float(forward(np.array([decade]))[0])
                if low <= decade <= high and all(
                    abs(place - one) >= gap for one in places
                ):
                    kept.append(float(decade))
                    places.append(place)
        return sorted(kept)


def colour_norm(
    values: npt.NDArray[np.float64], signed: bool
) -> tuple[colors.Normalize, colors.Colormap]:
    """The norm and colour map of a panel's own colour scale.

    Args:
        values: The values the panel shades, of any shape.
        signed: Whether they are signed.

    Returns:
        A norm centred at zero with a diverging map for signed values,
        else one from zero with a sequential map, each to the largest
        absolute value, 1 for none or all zero.
    """
    top = (float(np.abs(values).max()) if np.size(values) else 0.0) or 1.0
    if signed:
        return colors.CenteredNorm(0.0, top), _interp_style.DIVERGING
    return colors.Normalize(0.0, top), _interp_style.SEQUENTIAL


def bare(ax: mpl_axes.Axes) -> None:
    """Hides an axes' ticks and frame, as for an image or a cell's bar.

    Args:
        ax: The axes.
    """
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _grey_image(ax: mpl_axes.Axes, item: npt.NDArray[typing.Any]) -> None:
    """Draws an image in grey, its channels averaged, with no ticks or frame.

    Args:
        ax: The axes to draw into.
        item: The image, shape (height, width, ...).
    """
    ax.imshow(
        item.mean(axis=tuple(range(2, item.ndim))),
        cmap="gray",
        interpolation="nearest",
    )
    bare(ax)


def show_image(
    ax: mpl_axes.Axes, pixels: npt.NDArray[typing.Any], grey: bool
) -> None:
    """Draws an image's pixels, with no ticks or spines.

    Args:
        ax: The axes to draw into.
        pixels: The pixels, shape (height, width, ...), in their own type.
        grey: Whether to draw the mean over the axes after the first two
            in grey, on the range of its values (``True``), or an image of
            3 or 4 channels in colour, on the range of its type: [0, 255]
            or [0, 65535] for 8- or 16-bit integers, [0, 255] for wider
            ones, as numpy makes them of Python's, and [0, 1] for any
            other, clipped.
    """
    array = np.asarray(pixels)
    if grey or array.ndim != 3 or array.shape[2] not in (3, 4):
        _grey_image(ax, array.astype(float))
        return
    scale = 1.0
    if array.dtype.kind in "iu":
        scale = np.iinfo(array.dtype).max if array.dtype.itemsize <= 2 else 255
    shown = np.clip(array.astype(float) / scale, 0.0, 1.0)
    ax.imshow(shown, interpolation="nearest")
    bare(ax)


def heat(
    ax: mpl_axes.Axes,
    bounds: npt.NDArray[np.intp],
    values: npt.NDArray[np.float64],
    source: str,
    signed: bool,
    item: npt.NDArray[typing.Any] | None,
) -> None:
    """Draws the importances of an image's elements, or patches, as a map.

    The axes after the first two are summed, such as an image's channels.
    Over an item, drawn in grey, the map is on its pixels, translucent.

    Args:
        ax: The axes to draw into.
        bounds: Each feature's (start, stop) along each axis, as
            :func:`bounds` gives them, shape (n_features, n_axes, 2).
        values: Their importances, shape (n_features,).
        source: Their source column.
        signed: Whether the importances are signed.
        item: The item to draw under the map, or ``None``.

    Raises:
        ValueError: If ``item`` does not fit the pixels.
    """
    listed = bounds.tolist()
    starts = [sorted({one[axis][0] for one in listed}) for axis in (0, 1)]
    grid = np.zeros([len(one) for one in starts])
    pixels = np.zeros([max(one[axis][1] for one in listed) for axis in (0, 1)])
    for one, value in zip(listed, values, strict=True):
        (r0, r1), (c0, c1) = one[:2]
        grid[starts[0].index(r0), starts[1].index(c0)] += value
        pixels[r0:r1, c0:c1] += value
    heat_map(ax, grid, pixels, source, signed, item)


def heat_map(
    ax: mpl_axes.Axes,
    grid: npt.NDArray[np.float64],
    pixels: npt.NDArray[np.float64],
    source: str,
    signed: bool,
    item: npt.NDArray[typing.Any] | None,
) -> None:
    """Draws a map of an image's patches, with its colour bar under it.

    Args:
        ax: The axes to draw into.
        grid: Each patch's value, on the grid of the patches, shape
            (n_patch_rows, n_patch_columns).
        pixels: Each pixel's patch's value, shape (height, width).
        source: The source column, for an error.
        signed: Whether the values are signed.
        item: The item to draw in grey under ``pixels``, or ``None`` to
            draw ``grid`` alone.

    Raises:
        ValueError: If ``item`` does not fit the pixels.
    """
    norm, cmap = colour_norm(grid, signed)
    shown = grid
    if item is not None:
        if item.shape[:2] != pixels.shape:
            raise ValueError(
                f"the item of {source!r} must have {pixels.shape} pixels"
                f" along its first two axes: {item.shape=}"
            )
        _grey_image(ax, item)
        shown = pixels
    image = ax.imshow(
        shown,
        cmap=cmap,
        norm=norm,
        alpha=0.55 if item is not None else 1.0,
        interpolation="nearest",
        aspect="equal",
    )
    bare(ax)
    # In axes coordinates, which an equal aspect fits to the image, so the
    # bar is exactly as wide as the map.
    bar = ax.figure.colorbar(
        image,
        cax=ax.inset_axes((0.0, -0.08, 1.0, 0.035)),
        orientation="horizontal",
    )
    if bar.solids is not None:
        bar.solids.set_alpha(1.0)
    scale_bar(bar, signed)


def crop_caption(
    crops: Mapping[str, _typing.Crop] | None,
    sources: Iterable[str],
) -> str:
    """The sentences that name the pixels each drawn image's encoder reads.

    Args:
        crops: :attr:`lazy.interp.Explanation.crops`.
        sources: The columns of images drawn as heat maps.

    Returns:
        A sentence, after a space, for each of ``sources`` that ``crops``
        holds, in order; empty for none.
    """
    sentences = []
    for source in dict.fromkeys(sources):
        crop = (crops or {}).get(source)
        if crop is not None:
            (top, bottom), (left, right) = crop
            sentences.append(
                f" The encoder of {source} reads its rows {top} to"
                f" {bottom - 1} and columns {left} to {right - 1}, counted"
                " from 0: the pixels outside get no attribution."
            )
    return "".join(sentences)
