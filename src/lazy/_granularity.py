# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The features of an attribution: which columns of a stage form each one.

:func:`lazy.interp.explain` attributes to *features*. By default each
*source column*, a column of the model's raw input, is one feature at every
stage: a tabular column, or a column of items such as images, whatever
the stage holds of it (its items, its embedding's columns, or the reduced
columns that come from it). ``expand`` opens chosen source columns:

* ``"elements"``: the elements of its items, where they are numeric arrays
  of one shape at the stage, such as the pixels of images of one size,
  optionally summed into patches;
* ``"embedding"``: its embedding's columns, at a stage that holds them;
* ``"components"``: the columns that a ``Tabularizer`` reduces it to, at
  the Tabularizer's output;
* ``"column"``: the source column as one feature, the default, which a
  stage whose reduced columns mix sources cannot give.

Each column of a stage is described by a :class:`Described`: its name as a
feature when it is opened, its source column, and its kind. This module
describes the columns that a pipeline's fitted steps give, forms the
features from the descriptions, and opens items into elements.

Typical usage example:

  how = _granularity.check_expand(expand)
  described = _granularity.describe(steps, columns, stage_columns)
  names, levels, feature_of, sources = _granularity.features(
      described, how, groups, stage
  )
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
import dataclasses
import itertools
import numbers
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sklearn_base
from sklearn import preprocessing
from sklearn.utils import validation

from lazy import _typing
from lazy.encoders import _reading
from lazy.encoders import tabularizer as tabularizer_lib

__all__ = [
    "EXPANSIONS",
    "Assembled",
    "Described",
    "ElementGrid",
    "as_columns",
    "check_patch",
    "column_features",
    "check_expand",
    "describe",
    "difference",
    "described_as",
    "element_bounds",
    "element_features",
    "features",
    "inside_tabularizer",
    "item_shape",
    "structure",
    "summed",
]

EXPANSIONS: tuple[str, ...] = ("column", "elements", "embedding", "components")
"""The accepted values of ``expand``'s entries."""

ElementGrid: TypeAlias = tuple[tuple[int, ...], tuple[int, ...] | None]
"""How items open into features: a tuple (shape, patch), the items' shape
and the size of a patch along each leading axis, the axes after them whole,
or ``None`` for a feature per element."""

# The kinds of a stage's columns. "mixed" is a reduced column that mixes
# sources, as an adaptive reducer's and the table's components do.
_REDUCED = ("components", "mixed")

# How the errors name the input stage.
_AT_INPUT = "at the input"

# The most indices that summed() builds at once: 8 MiB of them.
_SUM_BLOCK = 1 << 20

# Parameters that change how an estimator runs, not what it computes, or
# that seed copies of one pipeline apart; structure() leaves them out.
_UNSTRUCTURED = frozenset(
    {"random_state", "batch_size", "cache", "device", "progress", "n_jobs"}
)


@dataclasses.dataclass(frozen=True)
class Described:
    """A column of a stage, as the features see it.

    Attributes:
        name: Its name as a feature of its own, when its source is opened.
        source: The source column it comes from.
        kind: ``"column"`` (a tabular column), ``"items"`` (a column of
            items), ``"embedding"`` (a column of an embedding),
            ``"components"`` (a reduced column of one source),
            ``"mixed"`` (a reduced column that mixes sources) or
            ``"elements"`` (an element, or a patch, of items).
        grid: For an element or a patch, how its source's items open into
            features (:data:`ElementGrid`), one tuple shared by them all;
            ``None`` for any other kind.
        reads: For a ``"mixed"`` column, the source columns it reads;
            ``None`` for any other kind, which reads ``source`` alone.
    """

    name: str
    source: str
    kind: str
    grid: ElementGrid | None = None
    reads: frozenset[str] | None = None


@dataclasses.dataclass(frozen=True)
class _Expansion:
    """One entry of ``expand``: how to open a source, and its patch."""

    how: str
    patch: tuple[int, ...] | int | None = None


def check_patch(patch: Any, name: str) -> tuple[int, ...]:
    """A patch's sizes, checked: a positive integer or a tuple of them.

    Args:
        patch: The patch as given.
        name: Where it was given, to start the error.

    Returns:
        Its sizes, one for an integer.

    Raises:
        ValueError: If ``patch`` is neither.
    """
    sizes = patch if isinstance(patch, tuple) else (patch,)
    if not sizes or not all(
        isinstance(size, numbers.Integral)
        and not isinstance(size, bool)
        and int(size) >= 1
        for size in sizes
    ):
        raise ValueError(
            f"{name}: a patch must be a positive integer or a tuple of"
            f" them: {patch=}"
        )
    return tuple(int(size) for size in sizes)


def check_expand(
    expand: Mapping[str, Any] | None,
) -> dict[str, _Expansion]:
    """``expand`` as given to :func:`lazy.interp.explain`, checked.

    Args:
        expand: ``None``, or ``{source column: how}``, where ``how`` is one
            of :data:`EXPANSIONS`, or ``("elements", patch)`` with
            ``patch`` a positive integer or a tuple of them.

    Returns:
        The entries, by source column.

    Raises:
        ValueError: If ``expand`` is not as described.
    """
    if expand is None:
        return {}
    if not isinstance(expand, Mapping):
        raise ValueError(
            f"expand must be None or a mapping of columns: {expand=}"
        )
    checked = {}
    for column, how in expand.items():
        patch = None
        if isinstance(how, tuple) and len(how) == 2 and how[0] == "elements":
            how, patch = how
            check_patch(patch, f"expand[{column!r}]")
        if how not in EXPANSIONS:
            raise ValueError(
                f"expand[{column!r}] must be one of {EXPANSIONS}, or"
                f" ('elements', patch): {how!r}"
            )
        checked[str(column)] = _Expansion(how, patch)
    return checked


def describe(
    steps: Sequence[Any], columns: Sequence[str]
) -> list[Described] | None:
    """The columns after some fitted steps of a pipeline, described.

    A column of the input is its own source. A ``Tabularizer`` maps each
    of its output columns to the column of items it comes from, as it
    records it (:func:`_through_tabularizer`), a reduced column of its table to
    no single source, and a column of the table that passes unchanged to
    the input column it keeps. A step of scikit-learn's ``OneToOneFeatureMixin``
    keeps each column's description; any other step's output columns are
    their own sources.

    Args:
        steps: The fitted steps, in order.
        columns: The names of the input's columns.

    Returns:
        One description per output column, or ``None`` if a step's output
        columns cannot be named.
    """
    described: list[Described] | None = [
        Described(name, name, "column") for name in columns
    ]
    for step in steps:
        described = _through(step, described)
    return described


# scikit-learn transformers each of whose output columns reads the input
# column of its name, in transform as in fit_transform. Those that rename
# their columns, such as OneHotEncoder, or may add some, as SimpleImputer's
# indicators do, are left out: describe() cannot trace those to a source.
_PER_COLUMN = (
    preprocessing.Binarizer,
    preprocessing.MaxAbsScaler,
    preprocessing.MinMaxScaler,
    preprocessing.OrdinalEncoder,
    preprocessing.PowerTransformer,
    preprocessing.QuantileTransformer,
    preprocessing.RobustScaler,
    preprocessing.StandardScaler,
)


def keeps_sources(step: Any) -> bool:
    """Whether each output column of a fitted step reads one source column.

    A step says so with a ``keeps_sources`` attribute, as the
    ``Tabularizer`` does; else it is one of a list of scikit-learn
    transformers that keep their columns' names. Such a step also
    transforms its training table as its ``fit_transform`` did, so that a
    model behind it can be refitted on its output.

    Args:
        step: A fitted step.

    Returns:
        Whether it does; ``False`` for a step that is not known to.
    """
    declared = getattr(step, "keeps_sources", None)
    if isinstance(declared, bool):
        return declared
    return isinstance(step, _PER_COLUMN)


def described_as(
    described: list[Described] | None, stage: Sequence[Hashable]
) -> list[Described]:
    """Descriptions of a stage's columns, named as the stage names them.

    Args:
        described: The columns as :func:`describe` gives them, or
            ``None``.
        stage: The names of the stage's columns.

    Returns:
        One description per column of the stage; each column is its own
        source if ``described`` is ``None`` or of another length.
    """
    if described is None or len(described) != len(stage):
        return [Described(str(name), str(name), "column") for name in stage]
    return [
        dataclasses.replace(one, name=str(name))
        for one, name in zip(described, stage, strict=True)
    ]


def _through(step: Any, described: list[Described] | None) -> Any:
    """The descriptions of a fitted step's output columns; see describe."""
    if isinstance(step, tabularizer_lib.Tabularizer):
        names = [str(name) for name in step.get_feature_names_out()]
        return _through_tabularizer(step, described, names)
    if described is not None and isinstance(
        step, sklearn_base.OneToOneFeatureMixin
    ):
        return described
    try:
        names = [str(name) for name in step.get_feature_names_out()]
    except (AttributeError, ValueError, TypeError):
        return None
    return [Described(name, name, "column") for name in names]


def _sources(
    described: list[Described] | None,
) -> dict[str, Described]:
    """Descriptions by name; empty when unknown."""
    return {} if described is None else {one.name: one for one in described}


def _through_tabularizer(
    tab: tabularizer_lib.Tabularizer,
    described: list[Described] | None,
    names: Sequence[str],
) -> list[Described]:
    """The descriptions of a fitted Tabularizer's output columns.

    Each reads what the Tabularizer records (``sources_``). A column of
    one column of items is a reduced column of it, ``"components"``, or,
    from an adaptive reducer, whose network reads every input column,
    ``"mixed"``. A reduced column of the table mixes its columns,
    ``"mixed"`` under the source ``"table"``. A module's columns mix every
    column, under the source ``"embedding"``. A mixed column records the
    sources it reads: the table's, or every input column's; when the
    table passes unchanged, a network reads the columns of items alone. A column
    of the table that passes unchanged is its input column, or a column of
    its own.

    Args:
        tab: The fitted Tabularizer.
        described: Its input's columns, or ``None`` if unknown.
        names: Its output's column names.

    Returns:
        One description per output column.
    """
    by_name = _sources(described)
    own = [
        str(name)
        for name in getattr(tab, "feature_names_in_", range(tab.n_features_in_))
    ]
    # The input columns by position, as the descriptions name them where
    # the steps before are known: by position, since an input without
    # column names leaves the Tabularizer only placeholders.
    inputs = (
        described
        if described is not None and len(described) == len(own)
        else [Described(name, name, "column") for name in own]
    )
    items = _reading.item_positions(tab)
    table = (
        []
        if isinstance(tab.remainder_, str) and tab.remainder_ == "drop"
        else [k for k in range(len(own)) if k not in items]
    )

    def read(positions: list[int]) -> frozenset[str]:
        """The sources that the input columns at some positions read."""
        found: set[str] = set()
        for k in positions:
            found |= inputs[k].reads or {inputs[k].source}
        return frozenset(found)

    # A network reads the table too, unless the table passes beside it.
    passes = any(
        of == "table" and column is not None for of, column in tab.sources_
    )
    every = read(items if passes else items + table)
    tabular = read(table)
    kind = "mixed" if tab.mixes_columns else "components"
    found = []
    for name, (of, column) in zip(names, tab.sources_, strict=True):
        if column is None:
            source = "embedding" if of is None else "table"
            reads = every if of is None or tab.mixes_columns else tabular
            found.append(Described(name, source, "mixed", reads=reads))
            continue
        known = by_name.get(str(column))
        mixed = of == "items" and tab.mixes_columns
        found.append(
            Described(
                name,
                known.source if known else str(column),
                kind if of == "items" else "column",
                reads=every if mixed else None,
            )
        )
    return found


def inside_tabularizer(
    tab: tabularizer_lib.Tabularizer,
    described: list[Described] | None,
    names: Sequence[str],
    items: bool,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The sources and kinds of columns inside a Tabularizer, before it.

    Args:
        tab: The fitted Tabularizer.
        described: Its input's columns, or ``None`` if unknown.
        names: Columns of a leaf of its own: a column of items, its
            embedding's columns (``embedding_names_``), or input columns.
        items: Whether the leaf is a column of items.

    Returns:
        A tuple (sources, kinds), one per name.
    """
    by_name = _sources(described)
    owner = {}
    for column, embedded in tab.embedding_names_.items():
        owner.update(dict.fromkeys(embedded, str(column)))
    sources, kinds = [], []
    for name in names:
        column = owner.get(name)
        if items or column is None:
            known = by_name.get(name)
            sources.append(known.source if known else name)
            kinds.append("items" if items else "column")
            continue
        known = by_name.get(column)
        sources.append(known.source if known else column)
        kinds.append("embedding")
    return tuple(sources), tuple(kinds)


def features(
    described: Sequence[Described],
    expand: Mapping[str, _Expansion],
    groups: Mapping[str, Sequence[str]] | None,
    stage: str | None,
) -> tuple[tuple[str, ...], tuple[str, ...], _typing.IntArray, tuple[str, ...]]:
    """The features of a stage's columns, and the feature of each column.

    Args:
        described: The stage's columns.
        expand: The checked ``expand``.
        groups: ``{feature name: feature names}`` that are one feature each,
            or ``None``.
        stage: The stage, for the errors; ``None`` for the input.

    Returns:
        A tuple (names, levels, feature_of, sources): each feature's name,
        in the order its first column appears; its level (``"column"``,
        ``"element"``, ``"patch"``, ``"embedding"``, ``"component"``,
        ``"mixed"`` or ``"group"``); the index of each column's feature, shape
        (n_columns,); and each feature's source column, a group's own
        name for a group, and empty for a reduced column that mixes
        sources.

    Raises:
        ValueError: If ``expand`` names no source of the stage, or asks for
            what the stage does not hold, or ``groups`` names an unknown
            feature, such as a source column whose columns mix sources at
            the stage, two groups share a feature, or a group has the name
            of a feature outside it.
    """
    where = _AT_INPUT if stage is None else f"at={stage!r}"
    sources = {one.source for one in described}
    unknown = [column for column in expand if column not in sources]
    # The columns of a network that mixes every source, which reads each
    # input column; what they read, where it is known.
    mixing = [
        one
        for one in described
        if one.kind == "mixed" and one.source == "embedding"
    ]
    for column in unknown:
        if any(one.reads and column in one.reads for one in mixing):
            raise ValueError(
                f"expand[{column!r}]={expand[column].how!r} cannot be given"
                f" {where}: its reduced columns, such as {mixing[0].name!r},"
                " mix every input column, as an adaptive reducer's do, so no"
                " column is the source column's alone; attribute to them"
                " (the default here), or at an earlier stage"
            )
    if unknown:
        hint = (
            "; an input column has no feature of its own here, as the"
            " adaptive reducer's columns mix every input column: attribute"
            " to them (the default here), or at an earlier stage"
            if any(one.reads is None for one in mixing)
            else ""
        )
        raise ValueError(
            f"expand names {unknown}, which are no source columns {where}:"
            f" {sorted(sources)}{hint}"
        )
    base: list[str] = []
    level_of: dict[str, str] = {}
    for one in described:
        name, level = _feature(one, expand.get(one.source), where)
        base.append(name)
        level_of.setdefault(name, level)
    owner: dict[str, str] = {}
    mixed = {one.source for one in described if one.kind == "mixed"}
    for group, members in (groups or {}).items():
        if group in level_of and group not in members:
            raise ValueError(
                f"groups[{group!r}] has the name of a feature that is not in it"
            )
        for member in members:
            if member not in level_of and member in mixed:
                raise ValueError(
                    f"groups[{group!r}] names the source column {member!r},"
                    f" but {where} its columns mix sources, as an adaptive"
                    " reducer's do, so no column belongs to one"
                    " source or modality; group source columns at the"
                    " input or at the encodings ('<tabularizer>[*]'), or"
                    f" group this stage's own features: {list(level_of)}"
                )
            if member not in level_of:
                raise ValueError(
                    f"groups[{group!r}] names {member!r}, which is not a"
                    f" feature {where}: {list(level_of)}"
                )
            if owner.setdefault(member, group) != group:
                raise ValueError(
                    f"Feature {member!r} is in two groups: {owner[member]!r}"
                    f" and {group!r}"
                )
    index: dict[str, int] = {}
    levels: list[str] = []
    origins: list[str] = []
    feature_of = []
    for name, one in zip(base, described, strict=True):
        grouped = owner.get(name)
        feature = name if grouped is None else grouped
        if feature not in index:
            index[feature] = len(index)
            levels.append(level_of[name] if grouped is None else "group")
            # A reduced column that mixes sources has no source of its own.
            origins.append(
                grouped
                if grouped is not None
                else ""
                if one.kind == "mixed"
                else one.source
            )
        feature_of.append(index[feature])
    return (
        tuple(index),
        tuple(levels),
        np.array(feature_of, dtype=np.intp),
        tuple(origins),
    )


def column_features(
    described: Sequence[Described],
    groups: Mapping[str, Sequence[str]] | None,
    stage: str | None,
) -> (
    tuple[tuple[str, ...], tuple[str, ...], _typing.IntArray, tuple[str, ...]]
    | None
):
    """The features of the column level, as :func:`features` gives them.

    Args:
        described: The stage's columns, its items opened into elements.
        groups: ``{group: feature names}`` at the granularity that
            ``expand`` gives, or ``None``.
        stage: The stage, for the errors; ``None`` for the input.

    Returns:
        The column level's features, or ``None`` when ``groups`` splits a
        source column's parts across groups, which leaves the column level
        no features.
    """
    columns, column_groups = as_columns(described, groups)
    if column_groups is not None:
        listed = list(itertools.chain.from_iterable(column_groups.values()))
        if len(set(listed)) < len(listed):
            return None
    return features(columns, {}, column_groups, stage)


def as_columns(
    described: Sequence[Described],
    groups: Mapping[str, Sequence[str]] | None,
) -> tuple[list[Described], dict[str, list[str]] | None]:
    """The columns of a stage and ``groups``, a source column a feature.

    With no ``expand``, :func:`features` of the result gives the features
    of the column level: each source column one feature, whatever
    ``expand`` opened it into, except the reduced columns that mix
    sources, which stay features of their own.

    Args:
        described: The stage's columns, its items opened into elements.
        groups: ``{group: feature names}`` at the granularity that
            ``expand`` gives, or ``None``.

    Returns:
        A tuple (described, groups): the columns, each element of items
        as its column of items; and each group as the column-level
        features of its features, or ``None``.
    """
    columns = [
        dataclasses.replace(one, kind="items")
        if one.kind == "elements"
        else one
        for one in described
    ]
    if groups is None:
        return columns, None
    return columns, {
        group: list(
            dict.fromkeys(
                one.name if one.kind == "mixed" else one.source
                for one in described
                if one.name in members or one.source in members
            )
        )
        for group, members in groups.items()
    }


def _feature(
    one: Described, expansion: _Expansion | None, where: str
) -> tuple[str, str]:
    """The feature of one column, and its level; see :func:`features`.

    Raises:
        ValueError: If ``expansion`` asks for what the column is not.
    """
    how = None if expansion is None else expansion.how
    if one.kind == "elements":
        level = "element" if expansion and expansion.patch is None else "patch"
        return one.name, level
    if how is None and one.kind == "mixed":
        return one.name, "mixed"
    if how in (None, "column"):
        if one.kind == "mixed":
            raise ValueError(
                f"expand[{one.source!r}]='column' cannot be given {where}:"
                f" its reduced columns, such as {one.name!r}, mix every"
                " input column, as an adaptive reducer's do, so no"
                " column is the source column's alone; attribute to them"
                " (the default here), or at an earlier stage"
            )
        return one.source, "column"
    if how == "embedding":
        if one.kind != "embedding":
            raise ValueError(
                f"expand[{one.source!r}]='embedding' needs a stage that holds"
                f' its embedding, such as "<tabularizer>[{one.source!r}]"'
                f' or "<tabularizer>[*]"; {where} it is {_what(one.kind)}'
            )
        return one.name, "embedding"
    if how == "components":
        if one.kind not in _REDUCED:
            raise ValueError(
                f"expand[{one.source!r}]='components' needs the output of"
                f" the Tabularizer that reduces it; {where} it is"
                f" {_what(one.kind)}"
            )
        return one.name, "mixed" if one.kind == "mixed" else "component"
    # "elements" of a tabular column: it is its own one element.
    if one.kind == "embedding" and where == _AT_INPUT:
        raise ValueError(
            f"expand[{one.source!r}]='elements' needs its items {where}, but"
            " the gradient reaches only its embedding: its encoder has no"
            " forward, or its items do not have one shape, as the warning"
            " of the barrier says"
        )
    if one.kind == "embedding":
        raise ValueError(
            f"expand[{one.source!r}]='elements' needs its items, but {where}"
            " the stage holds its embedding; give a stage before its"
            " encoder"
        )
    if one.kind != "column":
        raise ValueError(
            f"expand[{one.source!r}]='elements' needs its items {where};"
            f" here it is {_what(one.kind)}"
        )
    return one.source, "column"


def _what(kind: str) -> str:
    """What a kind of column is, in words, for the errors."""
    return {
        "column": "a column of the table",
        "items": "a column of items",
        "embedding": "a column of its embedding",
        "components": "a reduced column",
        "mixed": "a reduced column that mixes sources",
    }[kind]


def item_shape(
    items: Sequence[pd.Series], column: str, where: str
) -> tuple[int, ...]:
    """The one shape of a column's items, which have fixed elements.

    Args:
        items: The column in each table that holds it, such as the rows to
            explain and the context.
        column: The source column, for the errors.
        where: The stage, in words, for the errors.

    Returns:
        The items' shape.

    Raises:
        ValueError: If an item is missing or is not an array of numbers,
            or the items do not all have one shape.
    """
    shape = None
    for item in itertools.chain.from_iterable(items):
        if isinstance(item, str):
            reason = "its items are texts, of no fixed elements"
        elif item is None:
            reason = "some of its items are missing"
        else:
            array = np.asarray(item)
            if array.dtype.kind not in "biuf" or array.ndim == 0:
                reason = "its items are not arrays of numbers"
            elif shape is not None and array.shape != shape:
                reason = (
                    f"its items have different shapes, {shape} and"
                    f" {array.shape}, so no fixed elements"
                )
            else:
                shape = array.shape
                continue
        raise ValueError(
            f"expand[{column!r}]='elements' cannot be given {where}: {reason};"
            f" expand it to 'embedding' at its embedding's stage instead"
        )
    if shape is None:
        raise ValueError(f"expand[{column!r}]='elements': it has no items")
    return shape


def element_bounds(
    shape: tuple[int, ...], patch: tuple[int, ...] | None
) -> _typing.IntArray:
    """The bounds of the features of :func:`element_features`, in order.

    Args:
        shape: The items' shape.
        patch: The size of a patch along each leading axis, the axes after
            them whole; ``None`` for a feature per element.

    Returns:
        Each feature's (start, stop) index along each axis that it spans,
        every axis for an element and the patched axes for a patch, shape
        (n_features, n_axes, 2).
    """
    if patch is None:
        starts = np.indices(shape).reshape(len(shape), -1).T
        return np.stack([starts, starts + 1], axis=-1)
    sizes = np.array(patch)
    lengths = np.array(shape[: len(sizes)])
    counts = -(-lengths // sizes)
    starts = np.indices(counts).reshape(len(counts), -1).T * sizes
    return np.stack([starts, np.minimum(starts + sizes, lengths)], axis=-1)


def element_features(
    source: str, shape: tuple[int, ...], patch: tuple[int, ...] | int | None
) -> tuple[list[str], _typing.IntArray, ElementGrid]:
    """The features of the elements of items of one shape.

    Args:
        source: The source column.
        shape: The items' shape.
        patch: ``None`` for a feature per element; else the size of a
            patch along each leading axis, the axes after them whole. An
            integer is that size along every axis but the last, the
            channels of an image, or along the one axis of a series; items
            of two axes need a tuple, as the last may or may not be
            channels.

    Returns:
        A tuple (names, feature_of, grid): each feature's name,
        ``<source>[i, j, k]`` for an element and ``<source>[0:16, 16:32]``
        for a patch, from its :func:`element_bounds`; the feature of each
        element, in C order, shape (prod(shape),); and the
        :data:`ElementGrid` (shape, patch), ``patch`` as a size per
        patched axis.

    Raises:
        ValueError: If ``patch`` is an integer and the items have two axes.
    """
    if patch is None:
        grid: ElementGrid = (tuple(shape), None)
        names = [
            f"{source}[{', '.join(map(str, starts))}]"
            for starts in element_bounds(*grid)[..., 0].tolist()
        ]
        return names, np.arange(len(names), dtype=np.intp), grid
    if not isinstance(patch, tuple) and len(shape) == 2:
        raise ValueError(
            f"expand[{source!r}] has an integer patch, but its items have"
            f" shape {shape}, whose last axis may be channels or not: give"
            " a tuple of patch sizes, one per leading axis, such as"
            f" ({patch}, {patch}) for a grayscale image"
        )
    sizes = (
        patch if isinstance(patch, tuple) else (patch,) * max(len(shape) - 1, 1)
    )[: len(shape)]
    grid = (tuple(shape), tuple(int(size) for size in sizes))
    counts = [-(-length // size) for length, size in zip(shape, sizes)]
    grids = np.meshgrid(
        *(np.arange(length) // size for length, size in zip(shape, sizes)),
        indexing="ij",
    )
    patch_of = np.zeros(shape[: len(sizes)], dtype=np.intp)
    for axis, count in zip(grids, counts, strict=True):
        patch_of = patch_of * count + axis
    patch_of = np.broadcast_to(
        patch_of.reshape(*patch_of.shape, *[1] * (len(shape) - len(sizes))),
        shape,
    ).ravel()
    names = [
        f"{source}[{', '.join(f'{start}:{stop}' for start, stop in one)}]"
        for one in element_bounds(*grid).tolist()
    ]
    return names, patch_of, grid


def summed(
    values: _typing.FloatArray, index: _typing.IntArray, n: int
) -> _typing.FloatArray:
    """Sums the last axis of an array into bins, such as elements into patches.

    Each row's sums run over its positions in order, and a block of rows at
    a time bounds the extra memory to that of about ``_SUM_BLOCK`` indices.

    Args:
        values: The array, shape (..., m).
        index: The bin of each position of the last axis, shape (m,), each
            in ``range(n)``.
        n: The number of bins.

    Returns:
        The sums, shape (..., n): ``values`` itself, not a copy, when each
        bin holds one position, its own; callers only read it.
    """
    m = len(index)
    if m == n and (index == np.arange(n)).all():
        return values
    if not m:
        return np.zeros((*values.shape[:-1], n))
    flat = values.reshape(-1, m)
    sums = np.empty((len(flat), n))
    block = max(1, _SUM_BLOCK // m)
    offsets = np.arange(block)[:, None] * n
    for start in range(0, len(flat), block):
        rows = flat[start : start + block]
        bins = (offsets[: len(rows)] + index).ravel()
        sums[start : start + len(rows)] = np.bincount(
            bins, weights=rows.ravel(), minlength=len(rows) * n
        ).reshape(len(rows), n)
    return sums.reshape(*values.shape[:-1], n)


class Assembled(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    """Puts a column of items back together from its elements' columns.

    The elements' columns, ``names`` in the C order of ``shape``, give way
    to one column of items, ``column``, placed after the columns
    ``before`` that the table has. An element whose column the table
    lacks, as a coalition that leaves it out lacks it, takes its value in
    ``fill``. Each item has the type ``dtype``, so that an 8-bit image
    stays 8-bit: an integer type rounds ``fill`` to the nearest integer.
    The elements' columns hold values of that type.

    Attributes:
        column: The column of items.
        names: Its elements' columns, in order.
        shape: The items' shape.
        fill: The value of each element that is left out, shape
            (len(names),).
        before: The columns that come before the items' column.
        dtype: The type of the items' values.
        fill_: ``fill`` in that type, shape (len(names),).
    """

    def __init__(
        self,
        column: Hashable = None,
        names: Sequence[str] = (),
        shape: tuple[int, ...] = (),
        fill: npt.ArrayLike = (),
        before: Sequence[Hashable] = (),
        dtype: npt.DTypeLike = np.float64,
    ) -> None:
        self.column = column
        self.names = names
        self.shape = shape
        self.fill = fill
        self.before = before
        self.dtype = dtype

    def fit(self, X: Any = None, y: Any = None) -> Assembled:  # noqa: GS030 - scikit-learn's X, y.
        """Learns nothing.

        Args:
            X: Ignored.
            y: Ignored; scikit-learn passes it.

        Returns:
            The step itself.
        """
        del X, y  # Unused: everything is given.
        self.n_elements_ = len(self.names)
        fill = np.asarray(self.fill, dtype=np.float64)
        if np.dtype(self.dtype).kind in "biu":
            fill = np.rint(fill)
        self.fill_ = fill.astype(self.dtype)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X.
        """The table with its elements' columns as one column of items.

        Args:
            X: A table with some of the elements' columns.

        Returns:
            The table, the items where the elements were.
        """
        validation.check_is_fitted(self, "n_elements_")
        kept = pd.Index(self.names).isin(X.columns)
        present = [n for n, k in zip(self.names, kept, strict=True) if k]
        values = np.tile(self.fill_, (len(X), 1))
        if present:
            values[:, kept] = X[present].to_numpy(dtype=self.dtype)
        frame = X.drop(columns=present)
        frame.insert(
            sum(name in frame.columns for name in self.before),
            self.column,
            pd.Series(
                list(values.reshape(len(X), *self.shape)),
                index=X.index,
                dtype=object,
            ),
        )
        return frame


def structure(obj: Any) -> Any:
    """What an estimator computes, as plain values that compare by ``==``.

    An estimator is its class and its parameters, each likewise, without
    those that only run it or seed it (``random_state``, ``batch_size``,
    ``cache``, ``device``, ``progress`` and ``n_jobs``, and an encoder's
    ``_UNKEYED`` parameters).

    Args:
        obj: An estimator, or a parameter's value.

    Returns:
        Nested tuples and dicts of classes and values.
    """
    if hasattr(obj, "get_params") and not isinstance(obj, type):
        params = obj.get_params(deep=False)
        skipped = _UNSTRUCTURED.union(getattr(obj, "_UNKEYED", ()))
        return (
            type(obj),
            {
                key: structure(value)
                for key, value in sorted(params.items())
                if key not in skipped
            },
        )
    if isinstance(obj, Mapping):
        return {key: structure(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return tuple(structure(value) for value in obj)
    if isinstance(obj, np.ndarray):
        return ("array", obj.shape, obj.tobytes())
    return obj


def difference(first: Any, second: Any, where: str = "") -> str | None:
    """Where two structures (:func:`structure`) first differ, in words.

    Args:
        first: One structure.
        second: The other.
        where: The path to them, for the description.

    Returns:
        ``None`` if they are equal, else the path and the two values.
    """
    if (
        isinstance(first, tuple)
        and isinstance(second, tuple)
        and len(first) == 2
        and isinstance(first[0], type)
        and isinstance(second[0], type)
    ):
        if first[0] is not second[0]:
            return (
                f"{where.lstrip('.') or 'it'} is a {first[0].__name__} and a"
                f" {second[0].__name__}"
            )
        return difference(first[1], second[1], where)
    if isinstance(first, dict) and isinstance(second, dict):
        for key in dict.fromkeys([*first, *second]):
            found = difference(
                first.get(key), second.get(key), f"{where}.{key}"
            )
            if found is not None:
                return found
        return None
    if (
        isinstance(first, tuple)
        and isinstance(second, tuple)
        and len(first) == len(second)
    ):
        for index, (one, other) in enumerate(zip(first, second, strict=True)):
            found = difference(one, other, f"{where}[{index}]")
            if found is not None:
                return found
        return None
    try:
        equal = bool(first == second)
    except (TypeError, ValueError):
        equal = first is second
    return None if equal else f"{where.lstrip('.')} is {first!r} and {second!r}"
