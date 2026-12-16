# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The differentiable path from a model's inputs to its densities.

A gradient method of :mod:`lazy.interp` differentiates a statistic of each
predicted density in some inputs. :func:`build` finds those inputs, the
*leaves* (:class:`lazy._steps.Leaf`), and the function from them to the
densities, for each kind of model:

* a backend, or a ``LazyModel``: the columns of the table, through the
  backend's differentiable forward pass;
* a :class:`~lazy.pipeline.LazyPipeline`: the output of one of its steps,
  or the embedding of one column of items of a ``Tabularizer``, the
  *stage* (:func:`stages`), through the forward of each later step
  (:mod:`lazy._steps`) and then the model's pass. With no stage named, the
  path starts as far back as a gradient reaches: after the last step that
  is a barrier, or at the raw input. A ``Tabularizer`` at the start is
  entered column by column, down to the items of each encoder that has a
  forward;
* a :class:`~lazy.models.ensemble.LazyEnsembleModel`: every member's
  leaves, through each member's path to the pooled density, so that one
  backward pass gives every member its share.

Typical usage example:

  path = _paths.build(model, X, X_context, y_context, label="gradient")
  density = path.density(path.table(queries), path.table(contexts))
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
import dataclasses
import functools
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.utils import validation

from lazy import _arrays
from lazy import _granularity
from lazy import _inputs
from lazy import _steps
from lazy import _typing
from lazy import grid as grid_lib
from lazy import pipeline
from lazy.encoders import _reading
from lazy.models import _differentiable as differentiable
from lazy.models import ensemble

__all__ = ["INPUT", "Path", "build", "check_stage", "stages", "tensor"]

INPUT = "input"
"""The name of the stage that is the raw input of every model."""

EVERY = "*"
"""What ``<step>[*]`` holds in place of a column: every column of items."""

# From one tensor per leaf to the table a model reads, on the graph.
_Table = Callable[[Sequence[Any]], Any]


@dataclasses.dataclass(frozen=True)
class Path:
    """How a gradient reaches a fitted model's densities.

    Attributes:
        leaves: The inputs to differentiate, in order.
        stage: The stage (:func:`stages`) that the leaves are, or ``None``
            for the model's raw input, or for an ensemble whose members
            start at different stages.
        barriers: The steps on the way from the raw input that a gradient
            cannot cross, with the reason.
        table: What the model reads of some rows, on the autograd graph:
            a function of one float torch tensor per leaf, of the leaf's
            trailing shape, with one row per row.
        density: The densities of query rows given the rows of the whole
            context, in the order of the fit, on the graph: a function of
            the two as ``table`` returns them. It raises ``ValueError`` if
            the model refuses the pass.
        ranked: Of some rows' tables, as ``table`` returns them, those
            that a backend reads whose network ranks each query cell among
            the context's values (its ``ranking_versions``), a step
            function of the query that it smooths under
            :func:`lazy.models._differentiable.smoothed_ranks`: a list of
            tensors, empty if no backend on the path ranks.
        context: What the model reads of the context rows, as ``table``
            returns it, without gradients, when the path does not
            differentiate them; ``None`` when it does.
    """

    leaves: tuple[_steps.Leaf, ...]
    stage: str | None
    barriers: tuple[_steps.Barrier, ...]
    table: _Table
    density: Callable[[Any, Any], differentiable.TorchDistribution]
    ranked: Callable[[Any], list[Any]]
    context: Any = None


def build(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    X: Any,
    X_context: Any,
    y_context: Any,
    *,
    label: str,
    at: str | None = None,
    items: bool = True,
    context_rows: bool = True,
) -> Path:
    """The path of a gradient through a fitted model.

    Args:
        model: A fitted backend, ``LazyModel``, ``LazyPipeline`` or
            ``LazyEnsembleModel``.
        X: The rows to explain, as the model's ``predict`` takes them.
        X_context: The context the model was fitted on, in the same form.
        y_context: Its targets, shape (n_context,).
        label: What takes the gradient, for the errors, such as
            ``"method='gradient'"``.
        at: The stage (:func:`stages`) to differentiate in; ``None`` or
            :data:`INPUT` for as far back as a gradient reaches.
        items: Whether a path that reaches a ``Tabularizer`` goes through
            its encoders to the items; if not, it starts at the embeddings.
        context_rows: Whether the context rows are differentiated too. If
            not, the path's ``context`` holds what the model reads of
            them, which the encoders of a ``Tabularizer`` give with
            ``transform``, and a leaf of items holds no context.

    Returns:
        The path.

    Raises:
        sklearn.exceptions.NotFittedError: If the model is not fitted.
        ValueError: If the model has no differentiable forward pass, ``at``
            is not one of its stages, a barrier stands between the stage
            and the model, or a leaf is not numeric and finite.
    """
    validation.check_is_fitted(model)
    at = check_stage(model, at)
    if isinstance(model, ensemble.LazyEnsembleModel):
        return _pooled(
            model, X, X_context, y_context, label, at, items, context_rows
        )
    if isinstance(model, pipeline.LazyPipeline):
        return _piped(
            model, X, X_context, y_context, label, at, items, context_rows
        )
    backend = differentiable.backend(model, label)
    (queries, named), (context, _) = (
        _inputs.to_frame(part) for part in (X, X_context)
    )
    # Where each of the fit's columns is in X, by predict's rule for names.
    positions = pd.DataFrame(
        [np.arange(queries.shape[1])], columns=queries.columns
    )
    aligned = backend._align_to_fit(positions, named)  # noqa: SLF001 - predict's rule.
    order = aligned.to_numpy()[0].copy()
    leaf = _leaf(queries, context, named, label)
    return Path(
        (leaf,),
        None,
        (),
        lambda tensors: tensors[0][:, order],
        _pass(model, label, y_context),
        _ranked(backend),
        None if context_rows else tensor(leaf.context)[:, order],
    )


def stages(model: Any) -> tuple[str, ...]:
    """The stages at which an attribution of ``model`` can start.

    Args:
        model: A backend, ``LazyModel``, ``LazyPipeline`` or
            ``LazyEnsembleModel``, fitted or not.

    Returns:
        :data:`INPUT`, then for a pipeline each step before its model in
        order, as :func:`_flattened` names them; a ``Tabularizer``'s step
        ``<step>`` is preceded by ``<step>[<column>]``, the embedding of
        each of its columns of items, as ``tabularizer['poster']``, and
        then by ``<step>[*]``, the embeddings of all of them. An ensemble
        has the stages up to which its members are alike
        (:func:`_unlike`), in the order of its first member's.
    """
    if isinstance(model, ensemble.LazyEnsembleModel):
        return tuple(
            stage
            for stage in _shared(model)
            if stage == INPUT or _unlike(model, stage) is None
        )
    named = [INPUT]
    if isinstance(model, pipeline.LazyPipeline):
        for name, step in _flattened(model)[0]:
            named.extend(_embeddings(name, step))
            named.append(name)
    return tuple(named)


def check_stage(model: Any, at: str | None) -> str | None:
    """``at`` as the paths take it: ``None`` for the input.

    Args:
        model: The model, as :func:`stages` takes it.
        at: A stage, or ``None`` for the input.

    Returns:
        ``at``, or ``None`` for :data:`INPUT`.

    Raises:
        ValueError: If ``at`` is not one of the model's stages.
    """
    if at is None or at == INPUT:
        return None
    named = stages(model)
    if (
        at not in named
        and isinstance(model, ensemble.LazyEnsembleModel)
        and at in _shared(model)
    ):
        raise ValueError(
            f"{at=} is a stage of every member of the ensemble, but the"
            " members differ up to it, so its columns mean different"
            f" things in each: {_unlike(model, at)}. Attribute at one of"
            f" {list(named)}, or explain each member on its own"
        )
    if at not in named:
        raise ValueError(
            f"at must be one of interp.stages(model), {list(named)}: {at=}"
        )
    return at


def _shared(model: ensemble.LazyEnsembleModel) -> tuple[str, ...]:
    """The stages that every member of an ensemble names, in order."""
    found = [stages(member) for _, member in _members(model)]
    return tuple(
        stage
        for stage in (found[0] if found else (INPUT,))
        if all(stage in other for other in found[1:])
    )


def _members(model: ensemble.LazyEnsembleModel) -> list[tuple[str, Any]]:
    """An ensemble's members, named, as its fit makes them."""
    return [
        (name, ensemble._as_estimator(item))  # noqa: SLF001 - the members as fit makes them.
        for name, item in ensemble._named_items(model.models)  # noqa: SLF001 - as above.
    ]


def _unlike(model: ensemble.LazyEnsembleModel, at: str) -> str | None:
    """How an ensemble's members differ up to a stage that they all have.

    Members are alike up to a stage if each step before it has the class
    and the parameters (:func:`lazy._granularity.structure`) of the first
    member's, and so does the stage's own step, or, at an embedding, the
    encoder and the augmentations of each column of items that it holds.
    Seeds, batch sizes, caches and devices are not compared, so seeded
    copies of one pipeline are alike, except at or after a step that
    trains through the model, such as an adaptive reducer: each member
    trains its own, so no two members are alike there.

    Args:
        model: The ensemble.
        at: A stage that every member has, but the input.

    Returns:
        ``None`` if the members are alike up to it, else which members
        differ, and where.
    """
    members = _members(model)
    first_name, first = members[0]
    if len(members) > 1:
        trained = _trained(first, at)
        if trained is not None:
            return (
                f"each member trains its own step {trained!r} through its"
                " model, so their columns there are unrelated"
            )
    reference = _upto(first, at)
    for name, member in members[1:]:
        found = _granularity.difference(reference, _upto(member, at))
        if found is not None:
            return f"members {first_name!r} and {name!r} differ: {found}"
    return None


def _trained(member: Any, at: str) -> str | None:
    """The first step up to a stage that trains through the model, if any.

    At an embedding, the stage's own step counts only up to its encoders,
    which train nothing.
    """
    steps = _flattened(member)[0]
    index, columns = locate(steps, at)
    upto = steps[: index if columns is not None else index + 1]
    return next(
        (
            name
            for name, step in upto
            if getattr(step, "trains_through_model", False)
        ),
        None,
    )


def _upto(member: Any, at: str) -> dict[str, Any]:
    """A member's structure up to a stage, by step; see :func:`_unlike`."""
    steps = _flattened(member)[0]
    index, columns = locate(steps, at)
    shown = {name: _granularity.structure(step) for name, step in steps[:index]}
    name, step = steps[index]
    shown[name] = (
        _granularity.structure(step)
        if columns is None
        else {
            str(column): _granularity.structure(step.columns[column])
            for column in columns
        }
    )
    return shown


def locate(
    steps: Sequence[tuple[str, Any]], at: str
) -> tuple[int, tuple[Hashable, ...] | None]:
    """Where a stage of a pipeline is, among its steps.

    Args:
        steps: The pipeline's named steps before its model, flattened.
        at: One of the pipeline's stages, but the input.

    Returns:
        A tuple (index, columns): the position of the step whose output
        the stage is, or inside which it is; and the columns of items
        whose embeddings it holds, or ``None`` for the step's output.
    """
    for index, (name, step) in enumerate(steps):
        if at == name:
            return index, None
        inside = _embeddings(name, step)
        if at in inside:
            return index, inside[at]
    raise AssertionError(f"check_stage lets no such stage through: {at=}")


def _embeddings(name: str, step: Any) -> dict[str, tuple[Hashable, ...]]:
    """The stages inside a step, by name: a ``Tabularizer``'s embeddings.

    Args:
        name: The step's name.
        step: The step, fitted or not.

    Returns:
        ``{"<name>[<column>]": (column,)}`` for each column of items of a
        step that a path can open (:func:`_opens`), in the order of its
        ``columns``, then ``{"<name>[*]": every column}``; empty for any
        other step.
    """
    if not _opens(step):
        return {}
    found: dict[str, tuple[Hashable, ...]] = {
        f"{name}[{column!r}]": (column,) for column in step.columns
    }
    found[f"{name}[{EVERY}]"] = tuple(step.columns)
    return found


def _pass(
    model: Any, label: str, y_context: Any
) -> Callable[[Any, Any], differentiable.TorchDistribution]:
    """A model's differentiable pass, as a function of two tables."""
    return functools.partial(
        differentiable.density, model, label, y_context=y_context
    )


def _ranked(backend: Any) -> Callable[[Any], list[Any]]:
    """A path's ``ranked`` for a table that ``backend`` reads."""
    ranks = backend._ranks_queries()  # noqa: SLF001 - lazy's own backends.
    return lambda table: [table] if ranks else []


def _leaf(
    queries: pd.DataFrame,
    context: pd.DataFrame,
    named: bool,
    label: str,
) -> _steps.Leaf:
    """A table of numbers as one leaf, each column a feature.

    Args:
        queries: The rows to explain, shape (n_rows, n_columns).
        context: The context rows, shape (n_context, n_columns).
        named: Whether the table names its columns; if not, they are named
            ``x0`` onwards.
        label: What takes the gradient, for the errors.

    Returns:
        The leaf, ``NaN`` where a value is missing.

    Raises:
        ValueError: If a column is not numeric, or a value is infinite.
    """
    names = (
        tuple(str(column) for column in queries.columns)
        if named
        else tuple(f"x{i}" for i in range(queries.shape[1]))
    )
    return _steps.Leaf(
        names,
        _floats(queries, "X", label),
        _floats(context, "X_context", label),
    )


def _floats(frame: pd.DataFrame, name: str, label: str) -> _typing.FloatArray:
    """A table's values, which gradients need numeric and not infinite.

    Args:
        frame: Features, shape (n, p).
        name: The argument's name, for the errors.
        label: What takes the gradient, for the errors.

    Returns:
        The values, float64, shape (n, p), ``NaN`` where a value is missing.

    Raises:
        ValueError: If a column is not numeric, or a value is infinite.
    """
    other = frame.select_dtypes(exclude="number").columns
    if len(other):
        raise ValueError(
            f"{label} needs numeric columns; {name} has others: {list(other)}"
        )
    return _without_inf(frame.to_numpy(dtype=np.float64), name, label)


def tensor(values: Any) -> Any:
    """Values as a float64 torch tensor, sharing their memory if they can.

    Args:
        values: A float array, or a table of numbers.

    Returns:
        The tensor, on the CPU; read-only values, which torch cannot
        share, are copied.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    array = np.asarray(values, dtype=np.float64)
    return torch.from_numpy(array if array.flags.writeable else array.copy())


def _without_gradient(function: Callable[[Any], Any], value: Any) -> Any:
    """``function(value)``, computed without an autograd graph."""
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    with torch.no_grad():
        return function(value)


def _without_inf(
    values: _typing.FloatArray, name: str, label: str
) -> _typing.FloatArray:
    """``values``, checked to hold no infinite value.

    A missing value, ``NaN``, passes: the model reads it as ``predict``
    does, or refuses it if its differentiable pass cannot.
    """
    if np.isinf(values).any():
        raise ValueError(f"{label} needs {name} without infinite values")
    return values


def _flattened(
    pipe: pipeline.LazyPipeline,
) -> tuple[list[tuple[str, Any]], Any]:
    """A pipeline's steps before its model, and the model.

    A pipeline at the end of a pipeline is opened, its steps named
    ``<pipeline>__<step>``, and a step that a pipeline skips is left out.

    Args:
        pipe: The fitted pipeline.

    Returns:
        A tuple (steps, model): the named steps in order, and the last
        estimator.
    """
    steps = list(pipe.steps[:-1])
    name, model = pipe.steps[-1]
    while isinstance(model, pipeline.LazyPipeline):
        steps.extend(
            (f"{name}__{inner}", step) for inner, step in model.steps[:-1]
        )
        name, model = f"{name}__{model.steps[-1][0]}", model.steps[-1][1]
    kept = [
        (name, step)
        for name, step in steps
        if not (step is None or isinstance(step, str))
    ]
    return kept, model


def _start(
    steps: list[tuple[str, Any]], at: str | None, label: str
) -> tuple[int, tuple[Hashable, ...] | None]:
    """The number of steps that run before the leaves, and the columns.

    Args:
        steps: A pipeline's named steps before its model.
        at: The stage, or ``None``.
        label: What takes the gradient, for the errors.

    Returns:
        A tuple (start, columns): the position of the first step that the
        gradient passes; and, for a stage inside a ``Tabularizer``, the
        columns of items whose embeddings it holds, else ``None``.

    Raises:
        ValueError: If a later step is a barrier.
    """
    if at is None:
        for index in reversed(range(len(steps))):
            step = steps[index][1]
            # Such a step is entered leaf by leaf, from its table.
            if _opens(step):
                return index, None
            if _steps.gradient_kind(step) == "barrier":
                return index + 1, None
        return 0, None
    index, column = locate(steps, at)
    start = index if column is not None else index + 1
    for offset, (name, step) in enumerate(steps[start:]):
        entered = offset == 0 and _opens(step)
        found = None if entered else _steps.barrier(name, step)
        if found is not None:
            raise ValueError(
                f"{label} cannot start at {at=}: the gradient does not cross"
                f" the later step {found.step!r} ({found.reason})"
            )
    return start, column


def _columns(table: Any) -> list[str]:
    """A table's column names as the leaves name them, ``x0`` onwards."""
    frame, named = _inputs.to_frame(table)
    if not named:
        return _inputs._default_names(frame.shape[1])  # noqa: SLF001 - the shared placeholder names.
    return [str(column) for column in frame.columns]


def _described(
    leaf: _steps.Leaf, sources: tuple[str, ...], kinds: tuple[str, ...]
) -> _steps.Leaf:
    """A leaf with the source and the kind of each of its names."""
    return dataclasses.replace(leaf, sources=sources, kinds=kinds)


def _order(
    columns: pd.Index, named: bool, reader: Any
) -> npt.NDArray[np.intp] | None:
    """Where each column that a fitted step reads is in a table.

    ``predict`` matches a named table's columns to the fit's by name, so
    the forward of the first step must read them in the fit's order.

    Args:
        columns: The table's column names.
        named: Whether the caller named them.
        reader: The fitted step, or model, that reads the table.

    Returns:
        The positions in the table of the reader's columns, in its order,
        or ``None`` if the table is unnamed, the reader recorded no names,
        or the names differ, which ``predict`` refuses.
    """
    fitted = getattr(reader, "feature_names_in_", None)
    if not named or fitted is None:
        return None
    if sorted(map(str, fitted)) != sorted(map(str, columns)):
        return None
    return columns.get_indexer(fitted)


def _opens(step: Any) -> bool:
    """Whether a path can start inside a step, at leaves of its own.

    Such a step, a barrier to a tensor of a table, gives its leaves with
    ``_leaves`` and its output from them with ``_forward_leaves``.
    """
    return hasattr(step, "_leaves") and hasattr(step, "_forward_leaves")


def _piped(  # noqa: GS030 - scikit-learn's X, y.
    pipe: pipeline.LazyPipeline,
    X: Any,
    X_context: Any,
    y_context: Any,
    label: str,
    at: str | None,
    items: bool,
    context_rows: bool,
) -> Path:
    """The path through a fitted pipeline; see :func:`build`."""
    steps, model = _flattened(pipe)
    start, embedded = _start(steps, at, label)
    barriers = []
    if at is None and start:
        # Where attribution ends; an earlier barrier is never reached.
        found = _steps.barrier(*steps[start - 1])
        if found is not None:
            barriers.append(found)
    queries, context = X, X_context
    for _, step in steps[:start]:
        queries, context = step.transform(queries), step.transform(context)
    head = [step for _, step in steps[:start]]
    tail = [step for _, step in steps[start:]]
    if tail and _opens(tail[0]):
        first = tail.pop(0)
        if embedded:
            # The stage's table, which a copy of the step reads.
            queries, context = (
                _reading.embed(first, embedded, part)
                for part in (queries, context)
            )
            first = _reading.fitted_reading(first, embedded)
        leaves, through, closed = first._leaves(  # noqa: SLF001 - the step's hook, as _fit_through is.
            queries, context, items, steps[start][0], context_rows
        )
        described = _granularity.describe(head, _columns(X))
        leaves = [
            _described(
                leaf,
                *_granularity.inside_tabularizer(
                    first, described, leaf.names, not leaf.per_column
                ),
            )
            for leaf in leaves
        ]
        barriers.extend(closed)
        for leaf in leaves:
            if not leaf.padded:
                _without_inf(leaf.queries, "X", label)
                if leaf.context is not None:
                    _without_inf(leaf.context, "X_context", label)
        # The encoders' own transform, cached and batched, for a context
        # that takes no gradient.
        entered = None if context_rows else tensor(first.transform(context))

        def enter(tensors: Sequence[Any]) -> Any:
            """The Tabularizer's columns, from its leaves."""
            return first._forward_leaves(tensors, through)  # noqa: SLF001 - as above.
    else:
        (queries, named), (context, _) = (
            _inputs.to_frame(part) for part in (queries, context)
        )
        leaves = [_leaf(queries, context, named, label)]
        described = _granularity.described_as(
            _granularity.describe(head, _columns(X)), leaves[0].names
        )
        leaves = [
            _described(
                leaves[0],
                tuple(one.source for one in described),
                tuple(one.kind for one in described),
            )
        ]
        order = _order(queries.columns, named, tail[0] if tail else model)

        def enter(tensors: Sequence[Any]) -> Any:
            """The one leaf, a table, its columns in the order of the fit."""
            return tensors[0] if order is None else tensors[0][:, order]

        entered = None if context_rows else enter([tensor(leaves[0].context)])

    def after(columns: Any) -> Any:
        """The model's columns, through every step after the entry."""
        for step in tail:
            columns = _steps.forward(step, columns)
        return columns

    def table(tensors: Sequence[Any]) -> Any:
        """The model's columns, through every step after the leaves."""
        return after(enter(tensors))

    backend = differentiable.backend(model, label)
    if at is None:
        at = steps[start - 1][0] if start else None
    return Path(
        tuple(leaves),
        at,
        tuple(barriers),
        table,
        _pass(model, label, y_context),
        _ranked(backend),
        None if context_rows else _without_gradient(after, entered),
    )


def _pooled(  # noqa: GS030 - scikit-learn's X, y.
    model: ensemble.LazyEnsembleModel,
    X: Any,
    X_context: Any,
    y_context: Any,
    label: str,
    at: str | None,
    items: bool,
    context_rows: bool,
) -> Path:
    """The path through a fitted ensemble; see :func:`build`.

    Every member gets leaves of its own, even of the same columns, so a
    feature's attribution is the sum over the leaves that carry its name.

    Raises:
        ValueError: If the ensemble pools quantile functions, or as
            :func:`build` raises for a member.
    """
    if model.pooling_ == "quantile":
        raise ValueError(
            f"{label} needs an ensemble that pools densities, with"
            " pooling='geometric' or 'linear'; pooling='quantile' has no"
            " differentiable pass"
        )
    members = model.estimators_
    tables = [
        model._member_features(model._check_features(part), members)  # noqa: SLF001 - predict's own reading.
        for part in (X, X_context)
    ]
    paths = [
        build(
            member,
            queries,
            context,
            y_context,
            label=label,
            at=at,
            items=items,
            context_rows=context_rows,
        )
        for member, queries, context in zip(members, *tables, strict=True)
    ]
    # A member that stops at a barrier of its own has features of its
    # own, which share only their placeholder names with another member's.
    # At a stage named, the members are alike up to it, and a column of
    # one is the same column of every other.
    paths = [
        path
        if path.stage is None or at is not None
        else dataclasses.replace(
            path,
            leaves=tuple(
                dataclasses.replace(
                    leaf,
                    names=tuple(f"{name}__{feature}" for feature in leaf.names),
                    sources=tuple(
                        f"{name}__{source}"
                        for source in (leaf.sources or leaf.names)
                    ),
                )
                for leaf in path.leaves
            ),
        )
        for name, path in zip(model.named_estimators_, paths, strict=True)
    ]
    paths = _apart(list(model.named_estimators_), paths)
    counts = np.cumsum([0, *(len(path.leaves) for path in paths)])

    def table(tensors: Sequence[Any]) -> list[Any]:
        """Each member's table, from its own leaves."""
        return [
            path.table(tensors[counts[i] : counts[i + 1]])
            for i, path in enumerate(paths)
        ]

    classifies = getattr(model, "task_", None) == "classification"
    grid = None if classifies else model.native_grid_
    ordered = bool(getattr(model, "ordered_", False))
    prior_weights = (
        getattr(model, "class_prior_weights_", None) if classifies else None
    )

    def density(query: list[Any], context: list[Any]) -> Any:
        """The members' densities, pooled as the ensemble pools them."""
        parts = [
            path.density(q, c)
            for path, q, c in zip(paths, query, context, strict=True)
        ]
        if classifies:
            pooled = _pool_classes(
                parts, model.weights_, model.pooling_, ordered=ordered
            )
            if prior_weights is not None:
                return pooled.reweighted(prior_weights)
            return pooled
        assert grid is not None
        return _pool(parts, model.weights_, model.pooling_, grid)

    def ranked(tables: list[Any]) -> list[Any]:
        """The members' tables that a ranking backend reads."""
        found = []
        for path, member_table in zip(paths, tables, strict=True):
            found.extend(path.ranked(member_table))
        return found

    stages = {path.stage for path in paths}
    leaves: list[_steps.Leaf] = []
    for path in paths:
        leaves.extend(path.leaves)
    return Path(
        tuple(leaves),
        stages.pop() if len(stages) == 1 else None,
        tuple(_named_barriers(model, paths)),
        table,
        density,
        ranked,
        None if context_rows else [path.context for path in paths],
    )


def _apart(names: list[str], paths: list[Path]) -> list[Path]:
    """Members' paths, a column of items named per member where it must be.

    The leaves of a column of items add up element by element where their
    elements are the same: where they have one shape and either their
    encoders read the items alike, as seeded copies of one pipeline do, or
    each element is a number of the item itself, at its place in the item,
    as the pixels of an image are to every encoder of images
    (:func:`_on_the_item`). Elsewhere, such as for the tokens of two
    networks of text, each member's leaf of the column is named
    ``<member>__<column>``, a column of its own.

    Args:
        names: The members' names.
        paths: Their paths, in the same order.

    Returns:
        The paths.
    """
    seen: dict[str, Any] = {}
    apart = set()
    for path in paths:
        for leaf in path.leaves:
            if not leaf.per_column:
                key = (
                    leaf.queries.shape[1:],
                    "item" if _on_the_item(leaf) else leaf.source,
                )
                if seen.setdefault(leaf.names[0], key) != key:
                    apart.add(leaf.names[0])
    return [
        dataclasses.replace(
            path,
            leaves=tuple(
                dataclasses.replace(leaf, names=(f"{name}__{leaf.names[0]}",))
                if not leaf.per_column and leaf.names[0] in apart
                else leaf
                for leaf in path.leaves
            ),
        )
        for name, path in zip(names, paths, strict=True)
    ]


def _on_the_item(leaf: _steps.Leaf) -> bool:
    """Whether each element of a leaf of items is a number of the item.

    It is, at its own place in the item, where the encoder reads each
    number as an element (``element_ndim`` 0) and stacks items of one
    shape without padding, whose side the leaf does not record: an image's
    pixels, or a series of one length. A token's vector is not. The
    encoders' contract (``docs/adding_an_encoder.md``) asks this of every
    such ``_array``.
    """
    return not (leaf.element_ndim or leaf.padded)


def _named_barriers(
    model: ensemble.LazyEnsembleModel, paths: list[Path]
) -> list[_steps.Barrier]:
    """Each member's barriers, their steps named ``<member>__<step>``."""
    found: list[_steps.Barrier] = []
    for name, path in zip(model.named_estimators_, paths, strict=True):
        found.extend(
            dataclasses.replace(barrier, step=f"{name}__{barrier.step}")
            for barrier in path.barriers
        )
    return found


def _pool_classes(
    parts: Sequence[Any],
    weights: npt.NDArray[np.float64],
    pooling: str,
    *,
    ordered: bool = False,
) -> differentiable.TorchCategorical:
    """The members' categorical distributions, pooled on the graph."""
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    categoricals: list[differentiable.TorchCategorical] = []
    for part in parts:
        if not isinstance(part, differentiable.TorchCategorical):
            raise RuntimeError(
                "a classifying pool expected TorchCategorical from every member"
            )
        categoricals.append(part)
    if pooling == "linear":
        return differentiable.TorchCategorical.mixture(
            categoricals, weights, ordered=ordered
        )
    n_classes = categoricals[0].log_probabilities.shape[1]
    floor = ensemble.LOG_FLOOR / n_classes
    log_terms = [
        torch.log(torch.clamp(part.probabilities(), min=floor))
        for part in categoricals
    ]
    log_pool = _arrays.weighted_total(weights, log_terms)
    return differentiable.TorchCategorical(log_pool, ordered=ordered)


def _pool(
    parts: Sequence[differentiable.TorchDistribution],
    weights: npt.NDArray[np.float64],
    pooling: str,
    grid: grid_lib.Grid,
) -> differentiable.TorchHistogram:
    """The members' densities pooled on the pooling grid, on the graph.

    As :func:`lazy.models.ensemble._pool` pools their numpy twins: each
    member's masses in the grid's bins, not renormalized, then their
    weighted mean (``"linear"``) or the weighted mean of the logarithms of
    their floored densities (``"geometric"``); the histogram renormalizes
    the pooled row.

    Args:
        parts: One density per member, all with the same rows.
        weights: The members' weights, shape (n_members,), summing to one.
        pooling: ``"geometric"`` or ``"linear"``.
        grid: The pooling grid.

    Returns:
        The pooled histogram on the grid's bins.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    widths = torch.as_tensor(grid.widths)
    floor = ensemble.LOG_FLOOR / (grid.y_max - grid.y_min)
    densities = []
    for part in parts:
        if isinstance(part, differentiable.TorchCategorical):
            raise RuntimeError(
                "a continuous pool expected TorchDensity from every member"
            )
        densities.append(part._bin_densities(grid))  # noqa: SLF001 - one implementation.
    if pooling == "linear":
        total = _arrays.weighted_total(
            weights, [density * widths for density in densities]
        )
        # A bin that no member fills: log(0) there would make the
        # gradient of the whole row NaN.
        filled = total > 0
        log_total = torch.where(
            filled,
            torch.log(torch.where(filled, total, torch.ones_like(total))),
            torch.full_like(total, -torch.inf),
        )
        return differentiable.TorchHistogram(grid.edges, log_total)
    total = _arrays.weighted_total(
        weights, [torch.log(density + floor) for density in densities]
    )
    total = total - total.max(dim=1, keepdim=True).values
    return differentiable.TorchHistogram(grid.edges, total + torch.log(widths))
