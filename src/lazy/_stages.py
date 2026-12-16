# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A model cut at a stage, for the removal methods of :mod:`lazy.interp`.

A removal method (Shapley values, leave one covariate out, permutation) at a
stage (:func:`lazy._paths.stages`) runs the model to the stage, removes or
permutes the stage's columns, and runs the rest. :func:`cut` splits a model
so:

* at the input, the rest is the model itself;
* at the output of a step of a pipeline, the steps up to it give the
  stage's table, and the rest is the later steps and the model;
* at the embeddings of some columns of items of a ``Tabularizer``, one
  (``<step>[<column>]``) or all (``<step>[*]``), the stage's table is the
  Tabularizer's input with the columns of each embedding,
  ``<column>__<name>``, in place of the items, and the rest starts with
  the Tabularizer reading the embeddings (``lazy.encoders._reading``);
* at a stage of a :class:`~lazy.models.ensemble.LazyEnsembleModel`, whose
  members are alike up to it, the stage's table holds each member's, its
  columns named ``<member>__<column>``, and the rest is the ensemble of
  the members' rests, each of which reads its own columns.

:func:`cut` also describes each column of the stage's table
(:class:`lazy._granularity.Described`): its source column of the input,
its kind, and its name as a feature of its own, the same in every member.

For a method that refits, each ``Tabularizer`` of the rest reads only the
columns it is given (``_reading.reading``), so that a coalition can
leave out a column of items.

A step that trains through the model, such as a ``Tabularizer`` whose
network is kept, leaves the model some rows of the context alone
(``context_rows_``); a refit at a later stage fits the rest on those rows,
and :func:`cut` says which.

Typical usage example:

  rest, X_stage, X_context_stage, described, rows = _stages.cut(
      model, at, X, X_context, y_context, refit=True
  )
"""

from __future__ import annotations

from collections.abc import Hashable
import copy
import functools
import numbers
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base as sklearn_base
from sklearn import utils as sklearn_utils
from sklearn.utils import validation

from lazy import _granularity
from lazy import _inputs
from lazy import _paths
from lazy import _typing
from lazy import _warnings
from lazy import pipeline
from lazy.encoders import _reading
from lazy.encoders import tabularizer as tabularizer_lib
from lazy.models import ensemble

__all__ = ["cut"]


def cut(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    at: str | None,
    X: Any,
    X_context: Any,
    y_context: Any,
    refit: bool,
) -> tuple[
    Any, Any, Any, list[_granularity.Described], _typing.IntArray | None
]:
    """A model cut at a stage, for a removal method.

    Args:
        model: A backend, ``LazyModel``, ``LazyPipeline`` or
            ``LazyEnsembleModel``.
        at: One of the model's stages, checked, or ``None`` for the input.
        X: The rows to explain, as the model takes them.
        X_context: The context, in the same form, or ``None``.
        y_context: Its targets, or ``None``.
        refit: Whether the method refits: the steps up to the stage are
            then cloned and fitted on the context, and the rest is cloned.

    Returns:
        A tuple (rest, X, X_context, described, rows): what predicts from
        the stage, fitted unless ``refit``; the rows and the context at the
        stage, the context ``None`` at a stage other than the input unless
        ``refit``; each column of the stage's table, described; and the
        positions of the context's rows that the stage's context holds,
        sorted, or ``None`` for every row. A refit leaves out the rows that
        a step up to the stage leaves its model none of, as a trained
        reducer whose network is kept leaves out its training queries.

    Raises:
        sklearn.exceptions.NotFittedError: If the model must be fitted and
            is not.
    """
    if isinstance(model, ensemble.LazyEnsembleModel):
        return _cut_members(model, at, X, X_context, y_context, refit)
    queries, context, described, embedded, rows = _stage(
        model, at, X, X_context, y_context, refit
    )
    rest = _rest(model, at, embedded, refit)
    return rest, queries, context, described, rows


def _stage(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    at: str | None,
    X: Any,
    X_context: Any,
    y_context: Any,
    refit: bool,
) -> tuple[
    Any,
    Any,
    list[_granularity.Described],
    dict[Hashable, Any],
    _typing.IntArray | None,
]:
    """The tables of a model that is no ensemble at a stage; see :func:`cut`.

    Returns:
        A tuple (X, X_context, described, embedded, rows): the rows and
        the context at the stage, each column of its table described; at
        an embedding, the columns of each column of items' embedding in
        the table (``embedding_names_``), else an empty dict; and the
        context's rows that the stage's context holds, as :func:`cut`
        gives them.
    """
    raw = _paths._columns(X)  # noqa: SLF001 - one naming of the columns.
    if at is None:
        described = [_granularity.Described(c, c, "column") for c in raw]
        return X, X_context, described, {}, None
    if not refit:
        validation.check_is_fitted(model)
    steps, _ = _paths._flattened(model)  # noqa: SLF001 - one reading of a pipeline's steps.
    index, columns = _paths.locate(steps, at)
    if columns is None:
        queries, context, head, rows = _head(
            model, steps, index + 1, X, X_context, y_context, refit
        )
        described = _granularity.described_as(
            _granularity.describe(head, raw),
            _paths._columns(queries),  # noqa: SLF001 - as above.
        )
        return queries, context, described, {}, rows
    queries, context, head, rows = _head(
        model, steps, index, X, X_context, y_context, refit
    )
    tab = steps[index][1]
    if refit:
        # The columns' own augmentations and encoders, fitted on the
        # context, which they encode once.
        tab = sklearn_base.clone(tab)
        context = _reading.fit_embed(
            tab, columns, context, _rows(y_context, rows)
        )
    queries = _reading.embed(tab, columns, queries)
    sources, kinds = _granularity.inside_tabularizer(
        tab, _granularity.describe(head, raw), list(queries.columns), False
    )
    described = [
        _granularity.Described(str(name), source, kind)
        for name, source, kind in zip(
            queries.columns, sources, kinds, strict=True
        )
    ]
    embedded = {column: tab.embedding_names_[column] for column in columns}
    return queries, context, described, embedded, rows


def _rest(
    model: Any, at: str | None, embedded: dict[Hashable, Any], refit: bool
) -> Any:
    """What predicts from a stage of a model that is no ensemble.

    Args:
        model: The model, as :func:`cut` takes it.
        at: The stage, or ``None`` for the input.
        embedded: At an embedding, the columns of each column of items'
            embedding in the stage's table, as :func:`_stage` gives them.
        refit: As :func:`cut` takes it.

    Returns:
        The rest, as :func:`cut` gives it.
    """
    if not isinstance(model, pipeline.LazyPipeline):
        return model
    steps, end = _paths._flattened(model)  # noqa: SLF001 - one reading of a pipeline's steps.
    last = (model.steps[-1][0], end)
    if at is None:
        opens = any(_paths._opens(step) for _, step in steps)  # noqa: SLF001 - one test of a step of items.
        if not (refit and opens):
            return model
        return _piped([*steps, last], refit)
    index, columns = _paths.locate(steps, at)
    if columns is None:
        return _piped([*steps[index + 1 :], last], refit)
    name, tab = steps[index]
    first = (
        _reading.reading(tab, embedded)
        if refit
        else _reading.fitted_reading(tab, columns)
    )
    return _piped([(name, first), *steps[index + 1 :], last], refit)


class _Selected(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    """A member's own columns of a joined stage, without its prefix.

    The columns named ``<prefix><column>`` become ``<column>``. A table
    with none of them gives a column of standard normal noise.

    Attributes:
        prefix: The member's prefix, ``<member>__``.
    """

    def __init__(self, prefix: str = "") -> None:
        self.prefix = prefix

    def fit(self, X: Any = None, y: Any = None) -> _Selected:  # noqa: GS030 - scikit-learn's X, y.
        """Starts the noise; learns nothing.

        Args:
            X: Ignored.
            y: Ignored; scikit-learn passes it.

        Returns:
            The step itself.
        """
        del X, y  # Unused: the prefix is given.
        self.rng_ = np.random.default_rng(0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """The member's columns, or a column of noise.

        Args:
            X: The joined stage, or some of its columns.

        Returns:
            The member's columns under their own names.
        """
        validation.check_is_fitted(self, "rng_")
        own = [name for name in X.columns if str(name).startswith(self.prefix)]
        if not own:
            return _inputs.noise(self.rng_, X.index)
        return X[own].set_axis(
            [str(name)[len(self.prefix) :] for name in own], axis=1
        )


def _cut_members(  # noqa: GS030 - scikit-learn's X, y.
    model: ensemble.LazyEnsembleModel,
    at: str | None,
    X: Any,
    X_context: Any,
    y_context: Any,
    refit: bool,
) -> tuple[
    Any, Any, Any, list[_granularity.Described], _typing.IntArray | None
]:
    """An ensemble cut at a stage that its members share; see :func:`cut`.

    Each column of the stage's table is described as its member describes
    it, so that the same column of every member is one feature. For a
    refit, the members' tables are made once if no seed reaches them
    (:func:`_seeds`), since they are then the same, and the joined context
    holds the rows that every member leaves, with a warning if that is
    fewer than any member leaves.
    """
    if refit:
        members = [
            # As the ensemble's fit makes them, seeded.
            (
                name,
                ensemble._configure(  # noqa: SLF001 - one making of the members.
                    item, model.random_state, model.device, index
                ),
            )
            for index, (name, item) in enumerate(
                ensemble._named_items(model.models)  # noqa: SLF001 - as above.
            )
        ]
    else:
        validation.check_is_fitted(model)
        members = list(model.named_estimators_.items())
    stages: list[
        tuple[Any, Any, Any, dict[Hashable, Any], _typing.IntArray | None]
    ] = []
    first = _seeds(members[0][1], at) if refit and at is not None else None
    for _, member in members:
        shared = (
            at is not None
            and first is not None
            and bool(stages)
            and _alike(_seeds(member, at), first)
        )
        stages.append(
            stages[0]
            if shared
            else _stage(member, at, X, X_context, y_context, refit)
        )
    parts = [
        (_rest(member, at, stage[3], refit), *stage[:3])
        for (_, member), stage in zip(members, stages, strict=True)
    ]
    if at is None:
        described = parts[0][3]
        if all(
            part[0] is member
            for (_, member), part in zip(members, parts, strict=True)
        ):
            return model, X, X_context, described, None
        rests = [part[0] for part in parts]
        rest = sklearn_base.clone(model).set_params(models=rests)
        return rest, X, X_context, described, None
    names = [name for name, _ in members]
    queries = _joined(names, [part[1] for part in parts])
    described = []
    for part in parts:
        described.extend(part[3])
    selected = []
    for name, part in zip(names, parts, strict=True):
        select = _Selected(f"{name}__")
        selected.append(
            _piped(
                [("stage", select if refit else select.fit()), *part[0].steps],
                refit,
            )
        )
    if refit:
        context = _joined(names, [part[2] for part in parts])
        rows = None
        if any(stage[4] is not None for stage in stages):
            every = np.arange(len(y_context))
            held = [every if stage[4] is None else stage[4] for stage in stages]
            rows = functools.reduce(np.intersect1d, held)
            if len(rows) < min(len(own) for own in held):
                _warnings.warn(
                    "the members' trained reducers leave their models"
                    " different rows of the context, so the refit fits the"
                    " rest on the rows that every member leaves,"
                    f" {len(rows) / len(y_context):.0%} of them. Give every"
                    " member's reducer the same random_state, as the"
                    " default does, for them to leave the same rows",
                    _warnings.LazyWarning,
                )
            # Each member's context, of the rows that every member leaves.
            context = _joined(
                names,
                [
                    _rows(part[2], np.searchsorted(own, rows))
                    for part, own in zip(parts, held, strict=True)
                ],
            )
        rest = sklearn_base.clone(model).set_params(models=selected)
        return rest, queries, context, described, rows
    rest = _pooled(model, names, selected, queries.columns)
    return rest, queries, None, described, None


def _pooled(
    model: ensemble.LazyEnsembleModel,
    names: list[str],
    members: list[Any],
    columns: pd.Index,
) -> ensemble.LazyEnsembleModel:
    """A copy of a fitted ensemble whose fitted members are replaced.

    Args:
        model: The fitted ensemble.
        names: Its members' names.
        members: The fitted members that take their place, in order.
        columns: The names of the columns that the members read.

    Returns:
        The copy, fitted on those columns.
    """
    pooled = copy.copy(model)
    pooled.models = members
    pooled.estimators_ = members
    pooled.named_estimators_ = sklearn_utils.Bunch(
        **dict(zip(names, members, strict=True))
    )
    pooled.feature_names_in_ = np.asarray(columns, dtype=object)
    pooled.n_features_in_ = len(columns)
    return pooled


def _head(  # noqa: GS030 - scikit-learn's X, y.
    model: pipeline.LazyPipeline,
    steps: list[tuple[str, Any]],
    stop: int,
    X: Any,
    X_context: Any,
    y_context: Any,
    refit: bool,
) -> tuple[Any, Any, list[Any], _typing.IntArray | None]:
    """The rows and the context after a pipeline's first steps.

    Args:
        model: The pipeline.
        steps: Its steps before its model, flattened.
        stop: How many of them run.
        X: The rows to explain.
        X_context: The context, or ``None``.
        y_context: Its targets, or ``None``.
        refit: Whether to fit clones of the steps on the context; if not,
            the fitted steps run and the context is ``None``.

    Returns:
        A tuple (X, X_context, head, rows): the rows and the context after
        the steps, the fitted steps, and the context's rows that the
        context after them holds, as :func:`cut` gives them.
    """
    head = [step for _, step in steps[:stop]]
    if not refit:
        return _through(head, X), None, head, None
    if any(getattr(step, "trains_through_model", False) for step in head):
        # Such a step is fitted through the model, by the whole pipeline,
        # and leaves the rest the rows that the pipeline's model reads.
        fitted = sklearn_base.clone(model).fit(X_context, y_context)
        head = [step for _, step in _paths._flattened(fitted)[0][:stop]]  # noqa: SLF001 - as cut reads them.
        rows = pipeline._context_rows(head, np.arange(len(y_context)))  # noqa: SLF001 - the pipeline's own choice of rows.
        context = _through(head, _rows(X_context, rows))
        return _through(head, X), context, head, rows
    context = X_context
    head = [sklearn_base.clone(step) for step in head]
    for step in head:
        context = step.fit_transform(context, y_context)
    return _through(head, X), context, head, None


def _rows(table: Any, rows: _typing.IntArray | None) -> Any:
    """Some rows of a table, a frame, an array or targets; all for ``None``."""
    if rows is None:
        return table
    return sklearn_utils._safe_indexing(table, rows)  # noqa: SLF001 - scikit-learn's indexing of a table's rows.


def _through(steps: list[Any], table: Any) -> Any:
    """A table after fitted steps, in order."""
    for step in steps:
        table = step.transform(table)
    return table


def _piped(steps: list[tuple[str, Any]], refit: bool) -> pipeline.LazyPipeline:
    """Steps as a pipeline; unfitted if ``refit``, with each step cloned.

    A step of a pipeline inside a pipeline, named ``<pipeline>__<step>``,
    is renamed ``<pipeline>-<step>``, as a pipeline's names must be. For a
    refit, a ``Tabularizer`` reads only the columns it is given
    (``_reading.reading``), unless it reads some as embeddings already.
    """
    piped = pipeline.LazyPipeline(
        [
            (
                name.replace("__", "-"),
                _reading.reading(step, {})
                if refit
                and _paths._opens(step)  # noqa: SLF001 - as above.
                and not isinstance(step, _reading.Reading)
                else step,
            )
            for name, step in steps
        ]
    )
    return sklearn_base.clone(piped) if refit else piped


def _seeds(member: Any, at: str) -> list[tuple[str, Any]] | None:
    """What makes a member's table at a stage, if a refit makes it alike.

    They are the ``random_state`` of each step up to the stage's, and of
    the estimators in its parameters, and the parameters of each encoder
    of a ``Tabularizer``; the ``Tabularizer``'s own seeds only its
    augmentations, which it then has none of.

    Args:
        member: A pipeline.
        at: One of its stages, but the input.

    Returns:
        Each seed and encoder parameter, named by its step and parameter,
        in order; ``None`` if a ``Tabularizer`` up to the stage has
        augmentations, whose own seeds its parameters do not show, or a
        seed is not an integer, such as ``None``, which draws afresh in
        each member.
    """
    steps = _paths._flattened(member)[0]  # noqa: SLF001 - as cut reads them.
    index, _ = _paths.locate(steps, at)
    found: list[tuple[str, Any]] = []
    for name, step in steps[: index + 1]:
        params = step.get_params(deep=True)
        if isinstance(step, tabularizer_lib.Tabularizer):
            if any(
                isinstance(spec, (list, tuple))
                for spec in step.columns.values()
            ):
                return None
            params.pop("random_state")
            for column, encoder in _reading.new_encoders(step).items():
                found.extend(
                    (f"{name}[{column!r}]__{key}", value)
                    for key, value in encoder.get_params(deep=True).items()
                )
        found.extend(
            (f"{name}__{key}", value)
            for key, value in params.items()
            if key.split("__")[-1] == "random_state"
        )
    seeds = [value for key, value in found if key.endswith("random_state")]
    if not all(isinstance(seed, numbers.Integral) for seed in seeds):
        return None
    return found


def _alike(first: Any, second: Any) -> bool:
    """Whether two values of :func:`_seeds` are surely the same.

    Strings, numbers and ``None`` compare by value, and tuples and lists
    of them item by item; any other value only as the same object, so that
    a value without an exact equality, such as an array, counts as
    different.
    """
    if first is second:
        return True
    if isinstance(first, (list, tuple)) and type(first) is type(second):
        return len(first) == len(second) and all(
            _alike(one, other) for one, other in zip(first, second, strict=True)
        )
    plain = (str, bytes, numbers.Number)
    return (
        isinstance(first, plain)
        and type(first) is type(second)
        and first == second
    )


def _joined(names: list[str], tables: list[Any]) -> pd.DataFrame:
    """Members' tables side by side, as ``<member>__<column>``.

    A table without names has its columns named ``x0`` onwards first.
    """
    frames = []
    for name, table in zip(names, tables, strict=True):
        frame, named = _inputs.to_frame(table)
        if not named:
            frame.columns = _inputs._default_names(frame.shape[1])  # noqa: SLF001 - the shared placeholder names.
        frames.append(frame.add_prefix(f"{name}__"))
    return pd.concat(frames, axis=1)
