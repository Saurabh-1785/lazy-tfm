# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A preview of a table's rows, and of an explained row's context rows.

:func:`plot_rows` draws rows of a table as strips, one cell per column in
a compact form: an image as a thumbnail, a series as a sparkline, a text
wrapped or cut to its cell and a tabular value as text, with an optional
target and a signed value per row. :func:`plot_neighbors` draws, through
it, an explained row and the context rows that most help and hurt its
score, from :func:`lazy.interp.explain_context`::

    from lazy import plotting

    drawn = plotting.plot_neighbors(
        context, 12, X=X_test, X_context=X_train, explanation=explanation
    )
    drawn.figure.savefig("neighbors_12.pdf")
    print(drawn.caption)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import math
import numbers
import os
import typing

import matplotlib as mpl
from matplotlib import axes as mpl_axes
from matplotlib import figure as mpl_figure
from matplotlib import font_manager
from matplotlib import gridspec
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from PIL import Image

from lazy import _inputs
from lazy import interp
from lazy.encoders import _base as encoders_base
from lazy.plotting import _figures
from lazy.plotting import _interp_style

__all__ = ["RowsPlot", "plot_neighbors", "plot_rows"]

# The heights of a strip with an image or a series, of one with neither,
# of the header and of a group's rule, and the room of plot_neighbors'
# title of two lines, in inches.
_ITEM_HEIGHT = 0.9
_TABULAR_HEIGHT = 0.3
_HEADER_HEIGHT = 0.3
_RULE_HEIGHT = 0.26
_TITLE_HEIGHT = 0.7
# The height a header gains with a second line, in inches.
_HEADER_LINE = 0.15
# The room after each cell's content, in inches.
_PAD = 0.15
# The gap between two strips, as a fraction of the mean strip's height.
_GAP = 0.1
# The widths of a cell of values and of a series, and the widest of a
# text and of an image, in inches.
_VALUE_WIDTH = 1.3
_SERIES_WIDTH = 1.5
_TEXT_WIDTH = 2.6
_IMAGE_WIDTH = 1.8
# The share of a strip's height that a thumbnail fills.
_THUMBNAIL = 0.92
# The most pixels a thumbnail is drawn from on a side: about twice its
# height at 150 dots per inch.
_THUMBNAIL_PIXELS = 256
# A cell of values' limits, as multiples of the largest absolute value,
# which leave room beside each bar for its value; and the gap between a
# bar and its value, as a multiple of the largest.
_VALUE_REACH = 2.1
_VALUE_GAP = 0.08
# The height of a line of a text, in inches, at the size its cell draws.
_TEXT_LINE = 1.25 * 6.94 / 72.0
# The tabular columns that plot_neighbors draws by default.
_N_TABULAR = 4
# The largest distance from the reference row's number at which a number
# is near it, as a fraction of its column's interquartile range over the
# rows drawn.
_NEAR = 0.05

# A measure of a word's width and a space's width, in inches.
_Ruler = tuple[Callable[[str], float], float]
# Whether an item is missing, as the encoders read it.
_is_missing = encoders_base._is_missing  # noqa: SLF001 - one test of a missing item.


@dataclasses.dataclass
class RowsPlot:
    """A preview of rows of a table, with what each cell shows.

    Attributes:
        figure: The figure, or the subfigure, of the axes.
        axes: The axes of each cell that draws data (a thumbnail, a
            sparkline or a value's bar), shape (1 + n_rows, n_cells): the
            header, then a strip per row in the order drawn; the cells are
            the label, the target and the value when given, then a cell
            per column. ``None`` for a cell that writes text or draws
            nothing, the header's included: the texts are written on one
            axes laid over the cells, without a frame.
        rules: The axes of each group's rule, by group, in the order
            drawn; empty without ``groups``.
        table: What each strip shows, a row per strip in the order drawn,
            indexed by its label: ``row``, its position in ``X``;
            ``group`` with groups, missing for a strip in none;
            ``target`` and the value under its label when given; and a
            column per column of ``X`` drawn, with the text a text or a
            tabular value shows, or the modality of an image or a series.
        caption: What the cells are, in a few sentences, for the figure's
            caption.
    """

    figure: mpl_figure.Figure | mpl_figure.SubFigure
    axes: npt.NDArray[np.object_]
    rules: Mapping[str, mpl_axes.Axes]
    table: pd.DataFrame
    caption: str


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_rows(  # noqa: GS030 - scikit-learn's X.
    X: pd.DataFrame,
    rows: Sequence[int],
    *,
    columns: Sequence[str] | None = None,
    values: npt.ArrayLike | None = None,
    labels: Sequence[str] | None = None,
    targets: npt.ArrayLike | None = None,
    emphasize: int | None = None,
    groups: Mapping[str, Sequence[int]] | None = None,
    max_text: int | None = None,
    modalities: Mapping[str, str] | None = None,
    value_label: str = "value",
    color: str | None = None,
    fig: mpl_figure.Figure | mpl_figure.SubFigure | None = None,
) -> RowsPlot:
    """Draws rows of a table as strips, one compact cell per column.

    Each strip holds a label, the row's target and a signed value when
    given, then a cell per column: an image as a thumbnail in colour, a
    series as a sparkline, a text wrapped to its cell, and any other value
    as text, as :func:`~lazy.plotting.plot_row` labels a bar. A value is a
    small bar, solid to the right of zero and hatched to the left, with
    the value printed beside it; every bar is on one scale, symmetric
    about zero. A strip with an image or a series is taller than one
    without, so that the thumbnails are legible, and a long text makes its
    strip taller. A thumbnail is drawn from at most 256 pixels on a side.
    A header names the cells; a name wider than its column's cells is
    broken onto two lines at the underscore nearest its middle. The text
    takes the fonts of the attribution figures, and the plot changes no
    global state.

    Args:
        X: The table, shape (n, n_columns); its columns are named by
            their ``str``, in ``columns``, ``modalities`` and ``table``
            too.
        rows: The positions in ``X`` of the rows to draw, in order.
        columns: The columns of ``X`` to draw, in order; ``None`` for
            every column, the columns of items first (images, series, then
            texts), then the others in the order of ``X``.
        values: A signed value per row, shape (len(rows),), such as an
            attribution; NaN leaves a cell empty. ``None`` for no cell.
        labels: Each row's label, shape (len(rows),); ``None`` for
            ``"row <position>"``.
        targets: Each row's target, shape (len(rows),), in the target's
            units, printed to 3 significant figures; NaN leaves a cell
            empty. ``None`` for no cell.
        emphasize: The position in ``rows`` of a reference row: its label
            and each tabular value equal to its own are drawn bold in ink,
            a number within 5% of its column's interquartile range over
            the rows drawn of its own in regular ink, and any other value
            in the secondary ink; each other row's target is followed by
            its difference from the reference's, to 2 significant figures,
            as "2.85 (−0.27)". ``None`` draws every value in ink.
        groups: ``{group: positions in rows}``, each strip in at most one
            group: the strips in no group come first, then each group's
            strips, in the order given, after a thin rule labelled with
            the group. ``None`` for the order of ``rows``.
        max_text: The most characters a text shows, cut with an ellipsis
            beyond; ``None`` for every character. Either way the text is
            wrapped to its cell.
        modalities: ``{column: "image", "spectrum", "time" or "text"}`` for the
            columns of items; ``None`` to infer them from the first row: a
            numeric array of two or more axes, a Pillow image, a path or a
            string that names an image file is an image, any other string of two
            or more words a text, and any other numeric array or list a
            series; a single word, such as a category, is tabular.
        value_label: The header of the values' cell.
        color: The colour of the bars; ``None`` for the colour of the
            CDE loss.
        fig: The figure, or subfigure, to lay the strips out in; ``None``
            for a new figure, sized to the cells.

    Returns:
        The figure, the axes of the cells that draw data and of the rules,
        what each strip shows and a caption.

    Raises:
        ValueError: If ``X`` is not a table, ``rows`` is empty or holds a
            position outside ``X``, ``columns`` names no column of ``X``,
            ``values``, ``labels`` or ``targets`` has not one entry per
            row, ``emphasize`` is not a position in ``rows``, ``groups``
            holds a position outside ``rows`` or one twice, ``max_text``
            is not a positive integer or ``None``, or ``modalities`` names
            a modality other than an image, a series or a text, or a
            column drawn is named ``row``, or ``group``, ``target`` or
            ``value_label`` when given.
    """
    if not isinstance(X, pd.DataFrame):
        raise ValueError(f"X must be a table: {type(X).__name__}")
    X = X.rename(columns=str)
    positions = list(rows)
    if not positions:
        raise ValueError("rows must hold at least one position: []")
    for position in positions:
        _inputs.check_row("rows", position, len(X))
    _figures.check_most("max_text", max_text)
    found = (
        _figures.item_kinds(X)
        if modalities is None
        else {str(name): kind for name, kind in modalities.items()}
    )
    unknown = set(found.values()) - set(_figures.ITEMS)
    if unknown:
        allowed = (
            f"{', '.join(map(repr, _figures.ITEMS[:-1]))}"
            f" or {_figures.ITEMS[-1]!r}"
        )
        raise ValueError(f"modalities must be {allowed}: {sorted(unknown)}")
    asked = None if columns is None else [str(name) for name in columns]
    shown = _columns(X, asked, found)
    own = {"row"}
    own |= {"group"} if groups is not None else set()
    own |= {"target"} if targets is not None else set()
    own |= {value_label} if values is not None else set()
    clashes = sorted(own.intersection(shown))
    if clashes:
        raise ValueError(
            f"the columns drawn must not share a name with the table's"
            f" own columns, {sorted(own)}: {clashes}"
        )
    n = len(positions)
    if emphasize is not None:
        _inputs.check_row("emphasize", emphasize, n)
    value = _per_row("values", values, n)
    target, shown_targets, differenced = _target_display(targets, n, emphasize)
    names = [f"row {k}" for k in positions] if labels is None else labels
    if len(names) != n:
        raise ValueError(
            f"labels must have one entry per row, {n}: {len(names)}"
        )
    order, group_of = _order(groups, n)
    frame = X.iloc[positions, X.columns.get_indexer(pd.Index(shown))]
    kinds = {name: found.get(name, "tabular") for name in shown}
    cells = {
        name: _cell_texts(frame[name], kinds[name], max_text) for name in shown
    }
    pixels = {
        name: [
            None if _is_missing(one) else _thumbnail(one) for one in frame[name]
        ]
        for name in shown
        if kinds[name] == "image"
    }

    small, tiny = _ruler("small", "bold"), _ruler("x-small")
    heads = ["row"]
    widths = [_text_cell(["row", *names], small)]
    if target is not None:
        heads.append("target")
        widths.append(_text_cell(["target", *shown_targets], small))
    if value is not None:
        heads.append(value_label)
        widths.append(max(_VALUE_WIDTH, _text_cell([value_label], small)))
    lines: dict[str, list[list[str]]] = {}
    for name in shown:
        if kinds[name] == "image":
            width = _image_width(pixels[name])
        elif kinds[name] in _figures.SERIES:
            width = _SERIES_WIDTH + _PAD
        elif kinds[name] == "text":
            width = _text_cell(cells[name], tiny, _TEXT_WIDTH)
        else:
            width = _text_cell(cells[name], small)
        heads.append(_head(name, width, small))
        widths.append(max(width, _text_cell(heads[-1].split("\n"), small)))
        if kinds[name] == "text":
            lines[name] = [
                _wrapped(text, widths[-1] - _PAD, tiny) for text in cells[name]
            ]
    base = (
        _ITEM_HEIGHT
        if {"image", *_figures.SERIES} & set(kinds.values())
        else _TABULAR_HEIGHT
    )
    heights = [
        max([base] + [len(one[k]) * _TEXT_LINE + 0.1 for one in lines.values()])
        for k in range(n)
    ]
    header = _HEADER_HEIGHT + _HEADER_LINE * max(
        head.count("\n") for head in heads
    )
    layout, sizes = _layout(order, group_of, heights, header)
    height = sum(sizes) * (1.0 + _GAP * (len(sizes) - 1) / len(sizes))
    figure = fig or plt.figure(figsize=(sum(widths), height))
    grid = figure.add_gridspec(
        len(layout),
        len(widths),
        width_ratios=widths,
        height_ratios=sizes,
        left=0.0,
        right=1.0,
        bottom=0.0,
        top=1.0,
        wspace=0.0,
        hspace=_GAP,
    )
    colour = color or _interp_style.METRIC_COLORS["cde_loss"]
    if emphasize is not None:
        near = _near(frame, shown, kinds, emphasize)
    finite = np.array([]) if value is None else value[np.isfinite(value)]
    reach = float(np.abs(finite).max(initial=0.0)) or 1.0
    # Only a cell that draws data has axes: the texts are written on one
    # axes over the whole grid, each at its cell's left and middle. The
    # grid fills the figure, so its positions are the axes' coordinates.
    texts = figure.add_subplot(grid[:, :])
    texts.set_axis_off()
    # matplotlib's stub asks for a figure; a subfigure has what it reads.
    bottoms, tops, lefts, _ = grid.get_grid_positions(
        typing.cast(mpl_figure.Figure, figure)
    )
    middles = bottoms + 0.5 * (tops - bottoms)
    axes = np.empty((1 + n, len(widths)), dtype=object)
    rules: dict[str, mpl_axes.Axes] = {}
    # The cells of a strip: the label, the target, the value, the columns.
    value_cell = 1 + (target is not None)
    first = value_cell + (value is not None)

    def cell(strip: int, line: int, c: int) -> mpl_axes.Axes:
        """Makes the axes of a strip's cell that draws data."""
        axes[strip, c] = figure.add_subplot(grid[line, c])
        return axes[strip, c]

    strip = 0
    for line, (kind, key) in enumerate(layout):
        if kind == "rule":
            rules[key] = _rule(figure.add_subplot(grid[line, :]), key)
            continue
        places = [(left, middles[line]) for left in lefts]
        if kind == "header":
            for place, head in zip(places, heads, strict=True):
                _write(
                    texts,
                    place,
                    head,
                    ink=_interp_style.INK_SECONDARY,
                    bold=True,
                )
            continue
        strip += 1
        _write(texts, places[0], names[key], bold=key == emphasize)
        if target is not None:
            _write(texts, places[1], shown_targets[key])
        if value is not None:
            number = float(value[key])
            if math.isinf(number):
                _write(texts, places[value_cell], _signed(number), "x-small")
            elif not math.isnan(number):
                _value(cell(strip, line, value_cell), number, reach, colour)
        for c, name in enumerate(shown, start=first):
            item = frame[name].iloc[key]
            if kinds[name] == "image" and pixels[name][key] is not None:
                one = cell(strip, line, c)
                _figures.show_image(one, pixels[name][key], grey=False)
                one.set_anchor("W")
            elif kinds[name] in _figures.SERIES and not _is_missing(item):
                one = cell(strip, line, c)
                one.set_axis_off()
                _sparkline(one, item)
            elif kinds[name] == "text":
                text = "\n".join(lines[name][key])
                _write(texts, places[c], text, "x-small")
            elif kinds[name] == "tabular":
                ink, bold = _interp_style.INK, False
                if emphasize is not None:
                    # By column: a row of mixed columns upcasts integers.
                    if _same(item, frame[name].iloc[emphasize]):
                        bold = True
                    elif not near[name][key]:
                        ink = _interp_style.INK_SECONDARY
                _write(texts, places[c], cells[name][key], ink=ink, bold=bold)

    table = pd.DataFrame(
        {"row": [positions[k] for k in order]},
        index=pd.Index([names[k] for k in order], name="label"),
    )
    if groups is not None:
        table["group"] = [group_of.get(k) for k in order]
    if target is not None:
        table["target"] = target[order]
    if value is not None:
        table[value_label] = value[order]
    for name in shown:
        table[name] = [cells[name][k] for k in order]
    caption = _caption(
        None if value is None else value_label,
        emphasize is not None,
        differenced,
        max_text,
    )
    return RowsPlot(figure, axes, rules, table, caption)


def _layout(
    order: Sequence[int],
    group_of: Mapping[int, str],
    heights: Sequence[float],
    header: float,
) -> tuple[list[tuple[str, typing.Any]], list[float]]:
    """The lines of :func:`plot_rows`'s grid, from the top, and their heights.

    Args:
        order: The strips' positions in ``rows``, in the order drawn.
        group_of: The group of each strip in a group.
        heights: Each strip's height, in inches, by its position.
        header: The header's height, in inches.

    Returns:
        ``("header", None)``, then ``("rule", group)`` before each group's
        first strip and ``("strip", position)`` for each strip; and each
        line's height, in inches.
    """
    layout: list[tuple[str, typing.Any]] = [("header", None)]
    sizes = [header]
    for k in order:
        group = group_of.get(k)
        if group is not None and ("rule", group) not in layout:
            layout.append(("rule", group))
            sizes.append(_RULE_HEIGHT)
        layout.append(("strip", k))
        sizes.append(heights[k])
    return layout, sizes


def _columns(
    X: pd.DataFrame,
    columns: Sequence[str] | None,
    modalities: Mapping[str, str],
) -> list[str]:
    """The columns that :func:`plot_rows` draws, in order.

    Args:
        X: The table.
        columns: ``columns`` of :func:`plot_rows`.
        modalities: The modality of each column of items.

    Returns:
        The columns.

    Raises:
        ValueError: If ``columns`` names no column of ``X``.
    """
    if columns is None:
        others = [name for name in X.columns if name not in modalities]
        return _items(X, modalities) + others
    names = list(columns)
    missing = [name for name in names if name not in X.columns]
    if missing:
        raise ValueError(
            f"columns must name columns of X, {list(X.columns)}: {missing}"
        )
    return names


def _items(X: pd.DataFrame, modalities: Mapping[str, str]) -> list[str]:  # noqa: GS030 - scikit-learn's X.
    """The columns of items of a table: images, series, then texts.

    Args:
        X: The table.
        modalities: The modality of each column of items.

    Returns:
        The columns, in the order of ``X`` within a modality.
    """
    items = [name for name in X.columns if name in modalities]
    items.sort(key=lambda name: _figures.ITEMS.index(modalities[name]))
    return items


def _target_display(
    targets: typing.Any, n: int, emphasize: int | None
) -> tuple[npt.NDArray[typing.Any] | None, list[str], bool]:
    """Prepares row target arrays and display strings."""
    if targets is None:
        return None, [], False
    raw = np.asarray(targets, dtype=object)
    if raw.shape != (n,):
        raise ValueError(
            f"targets must have one entry per row, {n}: {raw.shape=}"
        )
    if _inputs.are_classes(targets) or any(
        isinstance(one, bool | np.bool_) for one in raw
    ):
        return raw, [interp._format_target(one) for one in raw], False  # noqa: SLF001 - package-internal formatter.
    try:
        numbers_ = np.asarray(targets, dtype=float)
    except (TypeError, ValueError):
        return raw, [interp._format_target(one) for one in raw], False  # noqa: SLF001 - package-internal formatter.
    differenced = emphasize is not None and math.isfinite(numbers_[emphasize])
    texts = [
        f"{_number(one)} ({_signed(one - numbers_[emphasize])})"
        if differenced and k != emphasize and math.isfinite(one)
        else _number(one)
        for k, one in enumerate(numbers_)
    ]
    return numbers_, texts, differenced


def _per_row(
    name: str, given: npt.ArrayLike | None, n: int
) -> npt.NDArray[np.float64] | None:
    """A number per row, checked.

    Args:
        name: The argument, for the error.
        given: Its value.
        n: The number of rows.

    Returns:
        The numbers, shape (n,); ``None`` for ``None``.

    Raises:
        ValueError: If ``given`` has not one number per row.
    """
    if given is None:
        return None
    numbers_ = np.asarray(given, dtype=float)
    if numbers_.shape != (n,):
        raise ValueError(
            f"{name} must have one number per row, {n}: {numbers_.shape=}"
        )
    return numbers_


def _order(
    groups: Mapping[str, Sequence[int]] | None, n: int
) -> tuple[list[int], dict[int, str]]:
    """The order of the strips and the group of each in a group.

    Args:
        groups: ``groups`` of :func:`plot_rows`.
        n: The number of strips.

    Returns:
        The strips' positions in ``rows``, in the order drawn, and
        ``{position: group}``.

    Raises:
        ValueError: If ``groups`` holds a position outside ``rows`` or one
            twice.
    """
    group_of: dict[int, str] = {}
    for group, members in (groups or {}).items():
        for k in members:
            if (
                not (isinstance(k, numbers.Integral) and 0 <= k < n)
                or k in group_of
            ):
                raise ValueError(
                    f"groups[{group!r}] must hold positions in rows, below"
                    f" {n}, each in one group: {k!r}"
                )
            group_of[int(k)] = str(group)
    order = [k for k in range(n) if k not in group_of]
    for members in (groups or {}).values():
        order += [int(k) for k in members]
    return order, group_of


def _same(value: typing.Any, reference: typing.Any) -> bool:
    """Whether a tabular value equals a reference's, NaN equal to NaN.

    Args:
        value: The value.
        reference: The reference's.

    Returns:
        Whether they are equal.
    """
    if _is_missing(value) and _is_missing(reference):
        return True
    try:
        return bool(value == reference)
    except (TypeError, ValueError):
        return False


def _near(
    frame: pd.DataFrame,
    shown: Sequence[str],
    kinds: Mapping[str, str],
    emphasize: int,
) -> dict[str, npt.NDArray[np.bool_]]:
    """Which numbers are near the reference row's, by tabular column.

    Args:
        frame: The rows drawn, with the columns drawn.
        shown: The columns drawn.
        kinds: The modality of each column drawn, or ``"tabular"``.
        emphasize: The reference row's position in ``frame``.

    Returns:
        ``{column: whether each row's number is within _NEAR (5%) of the
        column's interquartile range, over the finite numbers of the rows
        drawn, of the reference row's}``, shape (len(frame),) each, for
        each tabular column drawn; all ``False`` for a column that is not
        numeric, or is boolean, and where either number is missing or
        infinite.
    """
    near: dict[str, npt.NDArray[np.bool_]] = {}
    for name in shown:
        if kinds[name] != "tabular":
            continue
        column = frame[name]
        if pd.api.types.is_numeric_dtype(
            column
        ) and not pd.api.types.is_bool_dtype(column):
            numbers = column.to_numpy(dtype=float, na_value=np.nan)
            finite = numbers[np.isfinite(numbers)]
            low, high = (
                np.quantile(finite, [0.25, 0.75]) if finite.size else (0, 0)
            )
            near[name] = np.abs(numbers - numbers[emphasize]) <= _NEAR * (
                high - low
            )
        else:
            near[name] = np.zeros(len(column), dtype=bool)
    return near


def _signed(value: float) -> str:
    """A signed number as text: 2 significant figures, a sign, a true minus.

    Args:
        value: The number.

    Returns:
        The text, such as ``"+0.27"`` or ``"\N{MINUS SIGN}0.27"``.
    """
    return f"{value:+.2g}".replace("-", "\N{MINUS SIGN}")


def _head(name: str, width: float, ruler: _Ruler) -> str:
    """A column's header, broken onto two lines where it is too wide.

    Args:
        name: The column's name.
        width: The width of the column's cells, in inches, with their
            room after them.
        ruler: The header's font's measures, from :func:`_ruler`.

    Returns:
        ``name``; or, when it is wider than ``width`` and holds an
        underscore between two characters, ``name`` broken after the
        underscore nearest its middle.
    """
    cuts = [k for k in range(1, len(name) - 1) if name[k] == "_"]
    if not cuts or _text_cell([name], ruler) <= width:
        return name
    cut = min(cuts, key=lambda k: abs(2 * k + 1 - len(name)))
    return f"{name[: cut + 1]}\n{name[cut + 1 :]}"


def _number(value: float) -> str:
    """A target as text: 3 significant figures, empty for NaN.

    Args:
        value: The target.

    Returns:
        The text.
    """
    return "" if math.isnan(value) else f"{value:.3g}"


def _cell_texts(items: pd.Series, kind: str, max_text: int | None) -> list[str]:
    """The text each cell of a column shows, before wrapping.

    Args:
        items: The column's values in the rows drawn.
        kind: The column's modality, or ``"tabular"``.
        max_text: ``max_text`` of :func:`plot_rows`.

    Returns:
        A text's text, cut at ``max_text`` characters with an ellipsis;
        a tabular value as :func:`~lazy.plotting.plot_row` labels one, or
        its ``str``; the modality for an image or a series. Empty for a
        missing text.
    """
    if kind in _figures.ITEMS and kind != "text":
        return [kind] * len(items)
    if kind == "tabular":
        shown = map(_figures.shown, items)
        return [
            str(item) if text is None else text
            for item, text in zip(items, shown, strict=True)
        ]
    texts = ["" if _is_missing(item) else str(item) for item in items]
    if max_text is None:
        return texts
    return [_figures.cut(text, max_text) for text in texts]


def _ruler(size: str, weight: str = "normal") -> _Ruler:
    """Measures of text at a font size, each word measured once.

    Args:
        size: The font size.
        weight: The font weight.

    Returns:
        A measure of a word's width, which keeps each word's, and a
        space's width, in inches.
    """
    font = font_manager.FontProperties(size=size, weight=weight)
    word = functools.cache(lambda text: _figures.measure(text, font) / 72.0)
    return word, word(" ")


def _text_cell(
    texts: Sequence[str], ruler: _Ruler, widest: float = math.inf
) -> float:
    """The width of a cell that holds its widest text on one line.

    A text's width is the sum of its words' and of a space between each
    two.

    Args:
        texts: The texts.
        ruler: Their font's measures, from :func:`_ruler`.
        widest: The widest cell, in inches; measuring stops there.

    Returns:
        The width, with the cell's room after it, at most ``widest``, in
        inches.
    """
    word, space = ruler
    found = 0.0
    for text in texts:
        line = -space
        for one in text.split():
            line += space + word(one)
            if line + _PAD >= widest:
                return widest
        found = max(found, line)
    return found + _PAD


def _image_width(pixels: Sequence[npt.NDArray[typing.Any] | None]) -> float:
    """The width of a cell of thumbnails.

    Args:
        pixels: Each row's image, or ``None``.

    Returns:
        The width of the widest thumbnail at a strip's height, within
        bounds, with the cell's room after it, in inches.
    """
    aspects = [one.shape[1] / one.shape[0] for one in pixels if one is not None]
    widest = _THUMBNAIL * _ITEM_HEIGHT * max(aspects, default=1.0)
    return float(np.clip(widest, 0.3, _IMAGE_WIDTH)) + _PAD


def _thumbnail(item: typing.Any) -> npt.NDArray[typing.Any]:
    """An image item's pixels, at most :data:`_THUMBNAIL_PIXELS` a side.

    Args:
        item: An array, a Pillow image, or the path of an image file.

    Returns:
        Its pixels, shape (height, width, ...), in their own type, as
        :func:`~lazy.plotting.plot_row` reads them: a file or a Pillow
        image shrunk by Pillow, keeping its aspect, and an array taken
        every few pixels.
    """
    if isinstance(item, str | os.PathLike | Image.Image):
        opened = (
            item.copy() if isinstance(item, Image.Image) else Image.open(item)
        )
        with opened as image:
            image.thumbnail((_THUMBNAIL_PIXELS, _THUMBNAIL_PIXELS))
            return _figures.read_pixels(image)
    array = np.asarray(item)
    step = -(-max(array.shape[:2]) // _THUMBNAIL_PIXELS)
    return array[::step, ::step]


def _wrapped(text: str, width: float, ruler: _Ruler) -> list[str]:
    """Breaks a text at its spaces into lines no wider than a cell.

    A word wider than the cell has a line of its own.

    Args:
        text: The text.
        width: The cell's width, in inches.
        ruler: The text's font's measures, from :func:`_ruler`.

    Returns:
        The lines.
    """
    word, space = ruler
    lines: list[str] = []
    length = 0.0
    for one in text.split():
        size = word(one)
        # The tolerance lets the text that set the cell's width fit it,
        # through the rounding of the sums.
        if lines and length + space + size <= width + 1e-9:
            lines[-1] += f" {one}"
            length += space + size
        else:
            lines.append(one)
            length = size
    return lines or [""]


def _write(
    ax: mpl_axes.Axes,
    place: tuple[float, float],
    text: str,
    size: str = "small",
    ink: str = _interp_style.INK,
    bold: bool = False,
) -> None:
    """Writes a cell's text from a place, centred vertically.

    Args:
        ax: The axes of the texts.
        place: The cell's left and middle, in the axes' coordinates.
        text: The text.
        size: Its font size.
        ink: Its colour.
        bold: Whether it is bold.
    """
    ax.text(
        *place,
        text,
        va="center",
        ha="left",
        fontsize=size,
        color=ink,
        fontweight="bold" if bold else "normal",
        linespacing=1.25,
        parse_math=False,
        transform=ax.transAxes,
    )


def _value(ax: mpl_axes.Axes, value: float, reach: float, colour: str) -> None:
    """Draws a signed value as a small bar, with the value beside it.

    Args:
        ax: The cell's axes.
        value: The value, finite.
        reach: The largest absolute finite value of the cells.
        colour: The bars' colour.
    """
    _figures.split_bars(
        ax,
        np.zeros(1),
        np.array([max(value, 0.0)]),
        np.array([min(value, 0.0)]),
        colour,
    )
    ax.axvline(0.0, color=_interp_style.BASELINE, lw=0.6)
    ax.set_xlim(-_VALUE_REACH * reach, _VALUE_REACH * reach)
    ax.set_ylim(-0.9, 0.9)
    _figures.bare(ax)
    gap = _VALUE_GAP * reach
    ax.text(
        value + (gap if value >= 0 else -gap),
        0.0,
        _signed(value),
        ha="left" if value >= 0 else "right",
        va="center",
        fontsize="x-small",
        color=_interp_style.INK,
        gid="value",
    )


def _sparkline(ax: mpl_axes.Axes, item: typing.Any) -> None:
    """Draws a series as a line with no axes, leaving the cell's room.

    Args:
        ax: The cell's axes.
        item: The series.
    """
    series = np.asarray(item, dtype=float).ravel()
    ax.plot(series, color=_interp_style.INK, lw=0.8)
    ax.margins(y=0.08)
    end = max(len(series) - 1, 1) * (1.0 + _PAD / _SERIES_WIDTH)
    ax.set_xlim(0.0, end)


def _rule(ax: mpl_axes.Axes, group: str) -> mpl_axes.Axes:
    """Draws a group's rule across the strips, with its label above it.

    Args:
        ax: The axes across the strips.
        group: The group's label.

    Returns:
        ``ax``.
    """
    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axhline(0.2, color=_interp_style.BASELINE, lw=0.6, gid="rule")
    ax.text(
        0.0,
        0.3,
        group,
        va="bottom",
        fontsize="x-small",
        color=_interp_style.INK_SECONDARY,
        fontweight="bold",
    )
    return ax


def _caption(
    value_label: str | None,
    emphasized: bool,
    differenced: bool,
    max_text: int | None,
) -> str:
    """What the cells of :func:`plot_rows` are.

    Args:
        value_label: The header of the values' cell; ``None`` for no cell.
        emphasized: Whether ``emphasize`` was given.
        differenced: Whether each other row's target is followed by its
            difference from the reference row's.
        max_text: ``max_text`` of :func:`plot_rows`.

    Returns:
        A caption of a few sentences.
    """
    text = (
        "wrapped to its cell"
        if max_text is None
        else f"cut at {max_text} characters"
    )
    caption = (
        "One strip per row: an image as a thumbnail, a series as a line,"
        f" a text {text} and any other value as text."
    )
    if value_label is not None:
        caption += (
            f" Bars: each row's {value_label}, solid where positive and"
            " hatched where negative, on one scale symmetric about zero."
        )
    if emphasized:
        caption += (
            " Bold: the reference row's label, and each tabular value equal"
            f" to the reference row's; in dark ink, a number within"
            f" {_NEAR:.0%} of its column's interquartile range over the rows"
            " drawn of the reference row's; in grey, any other value."
        )
    if differenced:
        caption += (
            " Target: each other row's, with its difference from the"
            " reference row's in parentheses."
        )
    return caption


@mpl.rc_context(_interp_style.RC_PARAMS)
def plot_neighbors(  # noqa: GS030 - scikit-learn's X.
    context_explanation: interp.ContextExplanation,
    row: int,
    *,
    X: typing.Any,
    X_context: typing.Any,
    metric: str | None = None,
    max_neighbors: int = 4,
    columns: Sequence[str] | None = None,
    explanation: interp.Explanation | None = None,
    max_text: int | None = None,
) -> RowsPlot:
    """Draws an explained row and the context rows that most move its score.

    A table of :func:`plot_rows`: the explained row first, then the
    ``max_neighbors`` context rows of largest positive influence on its
    metric (they help a score, or raise the mean), then the
    ``max_neighbors`` of most negative, each group from the largest
    absolute influence, after a rule labelled with the group. Each strip
    holds the row's target, its influence and its columns; the explained
    row is the reference, so a context row's target is followed by its
    difference from the explained row's, a tabular value equal to its own
    is bold, and a number near its own in dark ink, any other in grey, as
    :func:`plot_rows` draws them. A context row of no influence is in
    neither group.

    Args:
        context_explanation: The attributions of
            :func:`lazy.interp.explain_context`.
        row: The position of an explained row.
        X: The explained rows, as given to
            :func:`lazy.interp.explain_context`, shape (n_rows,
            n_features); columns without names are named ``x0`` onwards.
        X_context: The context that was explained, named as ``X``, with
            the columns drawn.
        metric: The name of one of the explanation's metrics; ``None`` for
            the first.
        max_neighbors: The most context rows of each group.
        columns: The columns to draw, in order; ``None`` for the columns
            of items, then the explained row's 4 tabular columns of
            largest absolute attribution in ``explanation``, or, without
            it, the first 4. The columns of items are those of
            ``context_explanation.modalities``, or, for an explanation
            made by hand, those that :func:`plot_rows` infers from ``X``.
        explanation: The attributions of :func:`lazy.interp.explain` of
            the same rows, for the default columns; its metric of the same
            name is read, else its first. ``None`` for none.
        max_text: The most characters a text shows, as
            :func:`plot_rows` takes it.

    Returns:
        The figure, the axes of the cells that draw data and of the rules,
        what each strip shows, with the influence under ``influence``, and
        a caption.

    Raises:
        ValueError: If ``row`` is not an explained row, ``metric`` names no
            metric of the explanation, ``X`` does not hold the explained
            rows, ``X_context`` does not hold the explained
            context rows and the columns drawn, ``max_neighbors`` is not
            a positive integer, or ``explanation`` is not one of the
            explained rows.
    """
    context = context_explanation
    n_rows = context.values.shape[1]
    _inputs.check_row("row", row, n_rows)
    position = interp._metric_index(context.metrics, metric)  # noqa: SLF001 - the metric lookup explain uses.
    chosen = context.metrics[position]
    if max_neighbors is None:
        raise ValueError("max_neighbors must be a positive integer: None")
    _figures.check_most("max_neighbors", max_neighbors)
    if X is None:
        raise ValueError("X must hold the explained rows: None")
    X, _ = interp._frame(X)  # noqa: SLF001 - the names explain_context gives.
    if len(X) != n_rows:
        raise ValueError(
            f"X must hold the {n_rows} explained rows, in order: {len(X)}"
        )
    X_context = context._context_table(X_context)  # noqa: SLF001 - one check of the context.
    if explanation is not None and explanation.values.shape[1] != n_rows:
        raise ValueError(
            f"explanation must explain the {n_rows} rows of X:"
            f" {explanation.values.shape[1]} rows"
        )
    modalities = (
        _figures.item_kinds(X)
        if context.modalities is None
        else dict(context.modalities)
    )
    shown = _neighbor_columns(
        X, columns, modalities, explanation, chosen.name, row
    )
    missing = [name for name in shown if name not in X_context.columns]
    if missing:
        raise ValueError(f"X_context must hold the columns drawn: {missing}")

    influence = context.values[position, row]
    picked = []
    for sign in ("positive", "negative"):
        order, kept = interp._ranked(influence[np.newaxis], max_neighbors, sign)  # noqa: SLF001 - one ranking of context rows.
        picked.append(order[kept])
    neighbors = np.concatenate(picked)
    chosen_rows = context.context_rows[neighbors]
    frame = pd.concat(
        [
            X.iloc[[row], X.columns.get_indexer(pd.Index(shown))],
            X_context.iloc[
                chosen_rows, X_context.columns.get_indexer(pd.Index(shown))
            ],
        ],
        ignore_index=True,
    )
    targets = None
    if context.y_context is not None and context.y is not None:
        targets = [context.y[row], *context.y_context[chosen_rows]]
    words = _figures.MOVES[chosen.directed]
    cut = 1 + len(picked[0])
    drawn = plot_rows(
        frame,
        range(len(frame)),
        columns=shown,
        values=[np.nan, *influence[neighbors]],
        labels=[f"explained {row}", *(f"context {r}" for r in chosen_rows)],
        targets=targets,
        emphasize=0,
        groups={words[0]: range(1, cut), words[1]: range(cut, len(frame))},
        max_text=max_text,
        modalities=modalities,
        value_label="influence",
        color=_interp_style.metric_color(chosen.name),
    )
    # plot_rows draws into a new figure when given none.
    figure = typing.cast(mpl_figure.Figure, drawn.figure)
    height = figure.get_figheight()
    figure.set_figheight(height + _TITLE_HEIGHT)
    # Every axes of plot_rows is on its one grid.
    grid = typing.cast(gridspec.GridSpec, figure.axes[0].get_gridspec())
    grid.update(top=height / (height + _TITLE_HEIGHT))
    method = _figures.METHOD_LABELS[context.method]
    verbs = [word[:-1] for word in words]
    _figures.suptitle(
        figure,
        f"Explained row {row}",
        context.n_members,
        f"the context rows that most {verbs[0]} and {verbs[1]} its"
        f" {chosen.label}\n({method.lower()})",
    )
    influence_is = _figures.INFLUENCE[context.method].format(
        "the explained row's"
    )
    caption = (
        "The explained row, the reference, then the context rows of"
        f" largest positive influence on its {chosen.label} ({words[0]})"
        f" and of most negative ({words[1]}), up to {max_neighbors} each."
        f" A context row's influence: {influence_is}."
    )
    if columns is None:
        tabular = [name for name in shown if name not in modalities]
        how = f"the first {len(tabular)} tabular columns"
        if explanation is not None:
            label = _figures.METHOD_LABELS.get(
                explanation.method, explanation.method
            )
            how = (
                f"the {len(tabular)} tabular columns of largest absolute"
                f" attribution for the explained row ({label.lower()})"
            )
        caption += f" Columns: the columns of items, then {how}."
    drawn.caption = f"{caption} {drawn.caption}"
    return drawn


def _neighbor_columns(
    X: pd.DataFrame,
    columns: Sequence[str] | None,
    modalities: Mapping[str, str],
    explanation: interp.Explanation | None,
    metric: str,
    row: int,
) -> list[str]:
    """The columns that :func:`plot_neighbors` draws, in order.

    Args:
        X: The explained rows.
        columns: ``columns`` of :func:`plot_neighbors`.
        modalities: The modality of each column of items.
        explanation: ``explanation`` of :func:`plot_neighbors`.
        metric: The name of the metric drawn.
        row: The explained row.

    Returns:
        The columns.

    Raises:
        ValueError: If ``columns`` names no column of ``X``.
    """
    if columns is not None:
        return _columns(X, columns, modalities)
    items = _items(X, modalities)
    tabular = [name for name in X.columns if name not in modalities]
    if explanation is None:
        return items + tabular[:_N_TABULAR]
    top = explanation if explanation.columns is None else explanation.columns
    names = [one.name for one in top.metrics]
    position = interp._metric_index(  # noqa: SLF001 - the metric lookup explain uses.
        top.metrics, metric if metric in names else None
    )
    values = top.values[position, row]
    found = set(tabular)
    ranked = [
        top.feature_names[k]
        for k in np.argsort(-np.abs(values), kind="stable")
        if top.feature_names[k] in found
    ]
    return items + list(dict.fromkeys(ranked))[:_N_TABULAR]
