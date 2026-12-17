# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Which features and context rows a model's predicted distributions rely on.

:func:`explain` attributes metrics of each explained row's predicted
distribution to the features: by default minus its CDE loss at the true
target, the model's own score, and on request others of :data:`METRICS`:
another score, or the distribution's mean. Its removal methods need only
``fit`` and ``predict_distribution``, so they work on every model::

    explanation = interp.explain(
        model, X_test, y_test, X_train, y_train, metric=["cde_loss", "nll"]
    )
    explanation.importance()  # One row per feature, one column per metric.
    explanation.table("nll")  # One row per explained row.

The methods are Shapley values and leave-one-out, which remove a feature by
refitting the model without its column; permutation, which keeps the fitted
model; and gradient times input and integrated gradients, which take
gradients of the metrics through a fitted model's differentiable forward
pass. The "Interpretability" page of the documentation
(``docs/guide/interpretability.md``) defines each one. By default
(``method="auto"``), leave-one-out runs given a context, and permutation
without one.

By default each source column, a column of the raw input, is one feature
at every stage, a column of items such as images included; ``expand``
opens chosen columns into their elements, such as patches of pixels, their
embedding's columns or their reduced columns::

    interp.explain(
        model, X_test, y_test, X_train, y_train,
        expand={"poster": ("elements", 16)},
    )

:func:`explain_context` attributes the same metrics to the rows of the
context, by gradient times input in each context row's features or by
leaving each context row out::

    explanation = interp.explain_context(
        model, X_test, y_test, X_train, y_train
    )
    explanation.top(5)  # Each row's 5 most influential context rows.

:func:`buildup` shows how one row's predicted distribution changes as its
features are added one at a time, from none to all.

The values of a score are of minus the score, so that a positive value
means the feature, or the context row, improves the prediction. Explain rows
that are not in the context: a model recognizes its context rows and
predicts their targets whatever the features.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import dataclasses
import inspect
import itertools
import math
import numbers
import typing
from typing import Any
import warnings

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import special
from sklearn import base as sklearn_base
from sklearn import exceptions
from sklearn import utils as sklearn_utils
from sklearn.utils import validation

from lazy import _granularity
from lazy import _inputs
from lazy import _paths
from lazy import _stages
from lazy import _steps
from lazy import _typing
from lazy import _warnings
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy import pipeline
from lazy.encoders import _reading
from lazy.encoders import tabularizer as tabularizer_lib
from lazy.models import _differentiable as differentiable
from lazy.models import _ensemble
from lazy.models import ensemble

if typing.TYPE_CHECKING:
    from lazy import plotting

__all__ = [
    "CLASS_METRICS",
    "CLASS_PREDICTIONS",
    "CONTEXT_METHODS",
    "DEFAULT_PERMUTATIONS",
    "DEFAULT_REPEATS",
    "DEFAULT_STEPS",
    "EXACT_MAX_FEATURES",
    "METHODS",
    "METRICS",
    "PREDICTIONS",
    "Barrier",
    "Buildup",
    "ContextExplanation",
    "Explanation",
    "Metric",
    "buildup",
    "explain",
    "explain_context",
    "groups_by",
    "stages",
]

PREDICTIONS: tuple[str, ...] = ("mean",)
"""The quantities of each row's predicted distribution, other than its
scores, that ``metric`` accepts. They have no direction."""

METRICS: tuple[str, ...] = (*metrics.DENSITY_SCORES, *PREDICTIONS)
"""The accepted values of ``metric``: the scores of
:data:`lazy.metrics.DENSITY_SCORES`, each attributed as minus the score at
each row's true target, then :data:`PREDICTIONS`."""

CLASS_PREDICTIONS: tuple[str, ...] = ("p_true",)
"""Named class probability quantities accepted by ``metric`` for
classifiers, alongside ``"p:<label>"`` for a single class."""

CLASS_METRICS: tuple[str, ...] = (*metrics.CLASS_SCORES, *CLASS_PREDICTIONS)
"""The accepted named values of ``metric`` for classifiers: the scores of
:data:`lazy.metrics.CLASS_SCORES`, each attributed as minus the score, then
:data:`CLASS_PREDICTIONS` (and ``"p:<label>"`` for a single class)."""

METHODS: tuple[str, ...] = (
    "shapley",
    "loco",
    "permutation",
    "gradient",
    "integrated_gradients",
)
"""The accepted values of ``method``, besides ``"auto"``."""

CONTEXT_METHODS: tuple[str, ...] = ("gradient", "loo")
"""The accepted values of :func:`explain_context`'s ``method``."""

EXACT_MAX_FEATURES = 10
"""The most features for which ``"shapley"`` is exact by default: 1,024 fits."""

DEFAULT_PERMUTATIONS = 32
"""The permutations ``"shapley"`` samples by default above that."""

DEFAULT_REPEATS = 5
"""The shuffles of each feature that ``"permutation"`` averages by default."""

DEFAULT_STEPS = 128
"""The steps of ``"integrated_gradients"``'s Riemann sum by default. With
128, the median error of the sum of TabICL's attributions of the mean was
under 2% of the gain on two datasets, against 6% to 19% with 32."""

MANY_FITS = 2048
"""The fits of ``"shapley"`` or ``"loco"`` above which :func:`explain`
warns, as features opened into elements can need: twice the fits of exact
values of :data:`EXACT_MAX_FEATURES` features."""

_GRADIENT_METHODS = ("gradient", "integrated_gradients")

# What each fit of a refitting method leaves out, by method.
_REMOVES = {"shapley": "columns", "loco": "columns", "loo": "rows"}

# The accepted values of Explanation.importance's uncertainty, besides None.
_UNCERTAINTIES = ("bootstrap", "method")

# The accepted values of ContextExplanation.top's sign.
_SIGNS = ("absolute", "positive", "negative")

Barrier = _steps.Barrier
"""A step that a gradient cannot cross, with the reason; see
:attr:`Explanation.barriers`."""

# The query points on one autograd graph at a time, about.
_QUERY_BUDGET = 64

# The share of a column's context rows on one value above which explain
# warns that smoothed ranks are least accurate. Measured on TabPFN v3.5 at
# 200 context rows: with at most 6% on one value (California housing),
# the smoothed model's integrated gradients are within 1.6% of the gain of
# the exact attribution; with 36% to 55% (concrete), within 28%.
_TIED_SHARE = 0.1

# The most context rows that a plot of one row's density draws by default,
# for ContextExplanation.plot_density and plotting.plot_context_density.
_MAX_CONTEXT = 60

# From coalitions, shape (m, p) of bool, to every metric of every explained
# row, shape (m, n_metrics, n_rows).
_ValueFunction = Callable[[npt.NDArray[np.bool_]], _typing.FloatArray]

# From one coalition, shape (p,) of bool, to the predicted distribution of
# each explained row.
_DistributionFunction = Callable[[npt.NDArray[np.bool_]], Any]

# A method's attributions: the values, shape (n_metrics, n_rows,
# n_features); the scores with every feature and with none, each shape
# (n_metrics, n_rows), the latter None where there is none; and any draws
# whose mean is the values, shape (n_metrics, n_rows, n_features, n_draws).
_Attributions = tuple[
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray | None,
    _typing.FloatArray | None,
]


@dataclasses.dataclass(frozen=True)
class Metric:
    """A metric that :func:`explain` attributes.

    Attributes:
        name: Its name, one of :data:`METRICS` or :data:`CLASS_METRICS`.
        label: What the attributions are of, such as ``"minus CRPS"`` or
            ``"minus log loss"``.
        units: The units of the attributions, such as ``"target units"`` or
            ``"probability units"``.
        directed: Whether a positive attribution means that the feature
            improved the metric: ``True`` for a score, whose attributions
            are of minus the score, and ``False`` for a prediction of
            :data:`PREDICTIONS` or :data:`CLASS_PREDICTIONS`, which has no
            direction.
    """

    name: str
    label: str
    units: str
    directed: bool


_CLASS_METRIC_INFO: dict[str, tuple[str, str]] = {
    "cde_loss": ("minus class CDE loss", "probability units"),
    "brier": ("minus Brier score", "probability units"),
    "log_loss": ("minus log loss", "nats"),
    "rps": ("minus RPS", "rank units"),
}

_CONTINUOUS_COUNTERPARTS: dict[str, str] = {
    "crps": "use 'rps' for ordered classes or 'brier'/'log_loss'",
    "nll": "use 'log_loss'",
    "mean": "use 'p_true' or 'p:<label>'",
}


def _check_metric(metric: str | Sequence[str]) -> tuple[Metric, ...]:
    """The regression metrics that ``metric`` names, checked.

    Args:
        metric: A name of :data:`METRICS`, or a sequence of distinct names.

    Returns:
        Each metric, in the order given.

    Raises:
        ValueError: If a name is not one of :data:`METRICS`, a name
            repeats, or there is none.
    """
    if not isinstance(metric, (str, Sequence)):
        raise ValueError(
            f"metric must be one of {METRICS}, or a list of them: {metric=}"
        )
    names = (metric,) if isinstance(metric, str) else tuple(metric)
    unknown = [name for name in names if name not in METRICS]
    if unknown or not names:
        raise ValueError(
            f"metric must be one of {METRICS}, or a list of them: {metric=}"
        )
    if len(set(names)) < len(names):
        raise ValueError(f"metric names a metric twice: {metric=}")
    return tuple(
        Metric(name, "mean", "target units", directed=False)
        if name in PREDICTIONS
        else Metric(
            name,
            f"minus {metrics._METRICS[name].label}",  # noqa: SLF001 - the metric registry.
            metrics._METRICS[name].units,  # noqa: SLF001 - the metric registry.
            directed=True,
        )
        for name in names
    )


def _check_class_metric_syntax(
    metric: str | Sequence[str],
) -> tuple[str, ...]:
    """Validates classifier metric names before target classes are known."""
    if not isinstance(metric, (str, Sequence)):
        raise ValueError(
            f"metric must be one of {CLASS_METRICS} or 'p:<label>', or a "
            f"list of them: {metric=}"
        )
    names = (metric,) if isinstance(metric, str) else tuple(metric)
    if not names:
        raise ValueError(
            f"metric must be one of {CLASS_METRICS} or 'p:<label>', or a "
            f"list of them: {metric=}"
        )
    if len(set(names)) < len(names):
        raise ValueError(f"metric names a metric twice: {metric=}")
    for name in names:
        if not isinstance(name, str):
            raise ValueError(
                f"metric must be one of {CLASS_METRICS} or 'p:<label>', "
                f"got {name!r}"
            )
        if name in _CONTINUOUS_COUNTERPARTS:
            raise ValueError(
                f"regression metric {name!r} does not apply to classifiers; "
                f"{_CONTINUOUS_COUNTERPARTS[name]}"
            )
        if name == "p:":
            raise ValueError(
                "class probability metric 'p:<label>' needs a label after 'p:'"
            )
        if name not in CLASS_METRICS and not name.startswith("p:"):
            raise ValueError(
                f"metric must be one of {CLASS_METRICS} or 'p:<label>', "
                f"got {name!r}"
            )
    return names


def _resolve_class_label(label: str, classes: npt.NDArray[Any]) -> int:
    """Finds the column index of ``<label>`` in ``classes``."""
    exact = [
        index
        for index, value in enumerate(classes)
        if isinstance(value, str) and value == label
    ]
    if len(exact) == 1:
        return exact[0]
    matches = [
        index for index, value in enumerate(classes) if str(value) == label
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"metric 'p:{label}' matches multiple classes in {list(classes)}"
        )
    raise ValueError(f"metric 'p:{label}' names no class in {list(classes)}")


def _resolve_class_metrics(
    names: tuple[str, ...],
    classes: npt.NDArray[Any],
    ordered: bool,
) -> tuple[Metric, ...]:
    """Builds checked :class:`Metric` objects for a classification run."""
    resolved = []
    for name in names:
        if name in _CLASS_METRIC_INFO:
            if name == "rps" and not ordered:
                raise ValueError(
                    "metric 'rps' needs ordered classes; these are nominal"
                )
            label, units = _CLASS_METRIC_INFO[name]
            resolved.append(Metric(name, label, units, directed=True))
        elif name == "p_true":
            resolved.append(
                Metric(
                    "p_true",
                    "true-class probability",
                    "probability",
                    directed=False,
                )
            )
        else:
            suffix = name[2:]
            _resolve_class_label(suffix, classes)
            resolved.append(
                Metric(name, f"P({suffix})", "probability", directed=False)
            )
    return tuple(resolved)


def _metric_index(chosen: tuple[Metric, ...], metric: str | None) -> int:
    """The position of ``metric`` among an explanation's metrics.

    Args:
        chosen: The metrics of an explanation.
        metric: The name of the one asked for; ``None`` for the first.

    Returns:
        Its position.

    Raises:
        ValueError: If it is not the name of one of ``chosen``.
    """
    if metric is None:
        return 0
    names = [one.name for one in chosen]
    if metric not in names:
        raise ValueError(f"metric must be one of {names}: {metric=}")
    return names.index(metric)


def _metric_positions(
    chosen: tuple[Metric, ...], metric: str | Sequence[str] | None
) -> list[int]:
    """The positions among ``chosen`` of the metrics ``metric`` names.

    Args:
        chosen: The metrics of an explanation or a build-up.
        metric: A name, a sequence of distinct names, or ``None`` for
            every metric.

    Returns:
        Their positions, in the order given.

    Raises:
        ValueError: If a name is not one of ``chosen``, a name repeats, or
            there is none.
    """
    if metric is None:
        return list(range(len(chosen)))
    if not isinstance(metric, (str, Sequence)):
        raise ValueError(f"metric must name metrics: {metric=}")
    names = [metric] if isinstance(metric, str) else list(metric)
    if not names or len(set(names)) < len(names):
        raise ValueError(
            f"metric must name distinct metrics, at least one: {metric=}"
        )
    return [_metric_index(chosen, name) for name in names]


@dataclasses.dataclass(frozen=True)
class Explanation:
    """The attributions of :func:`explain`.

    Attributes:
        method: The method that ran, one of :data:`METHODS`.
        metrics: The metrics attributed, in the order of the first axis of
            ``values``, each with its units and whether it has a
            direction.
        feature_names: The features, in the order of the last axis of
            ``values``: source columns, or what ``expand`` opens them into,
            or group names.
        values: Each feature's attribution, shape
            (n_metrics, n_rows, n_features), in each metric's units.
        full_values: Each metric with every feature present, shape
            (n_metrics, n_rows).
        base_values: Each metric with no feature, shape
            (n_metrics, n_rows), for ``"shapley"``, and at the baseline
            for ``"integrated_gradients"``; the values of either sum to
            ``full_values - base_values`` over the features, for the
            latter to the error of its Riemann sum. ``None`` for the other
            methods.
        stage: The step of a pipeline whose output columns are the
            features; ``None`` when they are the model's raw input.
        barriers: For a gradient method without ``at``, the steps that the
            gradient could not cross, each with the reason: the features
            are the outputs of the last of them, and of each encoder among
            them.
        item_values: For a gradient method, each attribution to a column
            of items spread over the items' elements, such as the pixels
            of an image: the column's name -> an array of shape
            (n_metrics, n_rows, ...) that sums to the column's
            ``values`` over its trailing axes. Items of other lengths are
            padded, as their encoder's ``pads_items`` says, to the longest
            of the explained rows, and a padded or missing element
            gets 0: for series padded on the left, the attributions of a
            series of length ``k`` are the last ``k`` along the axis. An
            element whose encoder reads it as a vector, as
            :class:`lazy.text.Pretrained` reads a token, gets one value,
            the sum over the vector: for texts, an array of shape
            (n_metrics, n_rows, longest), padded on the right, of each
            token that the network reads, in the order of its
            ``token_spans``. ``None`` if no feature is a column of items.
        smoothing_gap: For a gradient method on a model whose network
            ranks each query value among the context's values of its
            column (TabPFN v3.5), each metric of the smoothed model
            that the values attribute minus the model's own, at each row,
            shape (n_metrics, n_rows), in the metric's units.
            ``full_values`` and ``base_values`` are the smoothed model's,
            and ``full_values - smoothing_gap`` are the model's own
            metrics, those of ``predict_distribution``. The gap also
            holds the float32 rounding by which the forward pass differs
            from ``predict_distribution``: on TabPFN v3.5-fast, up to
            2e-6 of the target's units for the CRPS and the mean and 1e-5
            nats for the NLL. ``None`` when nothing is smoothed.
        levels: The granularity of each feature, in the order of
            ``feature_names``: ``"column"`` (a source column), ``"element"``,
            ``"patch"``, ``"embedding"`` (a column of an embedding),
            ``"component"`` (a reduced column), ``"mixed"`` (a reduced
            column that mixes sources, as an adaptive reducer's do) or
            ``"group"``; empty for
            an explanation made by hand.
        exact: For ``"shapley"`` and ``"loco"``, whether each coalition
            refitted the whole model (``True``) or only the model at the
            end of a pipeline, behind its fitted steps (``False``);
            ``None`` for the other methods.
        sources: The source column of each feature, in the order of
            ``feature_names``, a group's own name for a group, or ``""``
            for a mixed feature, which reads every source; empty for an
            explanation made by hand.
        columns: When ``expand`` opens a source column, the attributions
            at the column level, each source column one feature, by the
            same method, metrics, stage and options: for a gradient
            method, the sums of the values over each source column's
            features, exact by completeness; for the removal methods, a
            run of their own without ``expand``, since removing a column
            whole is not removing its parts one by one. ``None`` when
            ``expand`` opens nothing, and the features are then the
            column level.
        draws: For ``"permutation"``, each shuffle's attributions; for
            sampled ``"shapley"``, each antithetic pair's mean; and for
            ``"integrated_gradients"`` with an even ``n_steps``, the two
            interleaved half-step Riemann sums of its path integral, of
            the odd and of the even steps, at no extra pass. Shape
            (n_metrics, n_rows, n_features, n_draws), whose mean over the
            last axis is ``values``, up to float rounding: ``n_repeats``,
            ``n_permutations / 2`` or 2 times the memory of ``values``.
            The two half-sums are not independent samples: their spread
            estimates the Riemann sum's error (Richardson), not a
            sampling error. ``None`` for exact Shapley values, ``"loco"``,
            ``"gradient"`` and integrated gradients of an odd ``n_steps``.
        n_members: For a :class:`~lazy.models.ensemble.LazyEnsembleModel`,
            its number of members; ``None`` for any other model.
        modalities: The modality of each column of items that an encoder
            of a :class:`~lazy.encoders.Tabularizer` of the model reads,
            such as ``"image"``, ``"text"`` or ``"time"``, by the column's
            name, as :func:`groups_by` reads it; a source column not in
            it is tabular. ``None`` for an explanation made by hand or
            pickled before it was kept.
        y: The explained rows' true targets, shape (n_rows,), in the
            target's units; ``None`` for an explanation made by hand or
            pickled before they were kept.
        element_grids: How each source column that ``expand`` opens into
            elements or patches opens, by the column's name: a tuple
            (shape, patch) of its items' shape and the size of a patch
            along each leading axis, or ``None`` for elements, such as
            ``((32, 32, 3), (16, 16))``. Its features, in order, are named
            ``<column>[i, j, k]`` for an element and
            ``<column>[0:16, 16:32]`` for a patch, and the plots place each
            on the items by its grid. ``None`` when no column is opened so;
            an explanation made by hand needs it to plot elements or
            patches.
        crops: For each column of images whose pixels are attributed, in
            ``item_values`` or as elements or patches, and whose encoder
            reads only a window of them, such as a pretrained network's
            central square: the (start, stop) of the rows and of the
            columns of pixels that it reads, by the column's name, the
            union over an ensemble's members. The pixels outside get no
            attribution, which the plots say. A column behind an
            augmentation that moves its pixels, such as a crop or a turn,
            has none, nor has an entry of ``item_values`` kept per member,
            ``<member>__<column>``. ``None`` when no column is cropped, and
            for an explanation made by hand.
        index: The explained rows' labels, the index of the ``X`` that
            :func:`explain` got, length n_rows; :meth:`table` gives its
            rows these labels. ``None`` for an ``X`` without an index, such
            as an array, and for an explanation made by hand or pickled
            before it was kept: the rows are then numbered from 0.
    """

    method: str
    metrics: tuple[Metric, ...]
    feature_names: tuple[str, ...]
    values: _typing.FloatArray
    full_values: _typing.FloatArray
    base_values: _typing.FloatArray | None
    stage: str | None = None
    barriers: tuple[Barrier, ...] = ()
    item_values: Mapping[str, _typing.FloatArray] | None = None
    smoothing_gap: _typing.FloatArray | None = None
    levels: tuple[str, ...] = ()
    exact: bool | None = None
    sources: tuple[str, ...] = ()
    columns: Explanation | None = None
    draws: _typing.FloatArray | None = None
    n_members: int | None = None
    modalities: Mapping[str, str] | None = None
    y: Any = None
    element_grids: Mapping[str, _granularity.ElementGrid] | None = None
    crops: Mapping[str, _typing.Crop] | None = None
    index: pd.Index | None = None

    @property
    def sum_error(self) -> _typing.FloatArray | None:
        """How far each row's values are from summing to what they should.

        The values of ``"shapley"`` and of ``"integrated_gradients"`` sum
        over the features to ``full_values - base_values``: exactly for
        Shapley values, and to the error of the Riemann sum for integrated
        gradients, which more ``n_steps`` lower. For a smoothed model,
        both are the smoothed model's; :attr:`smoothing_gap` is how far it
        is from the model's own. :doc:`/guide/interpretability` lists
        the models and metrics for which it stays large.

        Returns:
            ``values.sum(axis=-1) - (full_values - base_values)``, shape
            (n_metrics, n_rows), or ``None`` for a method without
            ``base_values``.
        """
        if self.base_values is None:
            return None
        gained = self.full_values - self.base_values
        return np.asarray(self.values.sum(axis=-1) - gained)

    def row(self, row: int) -> Explanation:
        """The attributions of one explained row, its column level included.

        Args:
            row: The position of an explained row.

        Returns:
            An explanation of that row alone, as its one explained row,
            every array of the rows cut to it. Its ``draws`` are ``None``,
            since one row has no spread to draw.

        Raises:
            ValueError: If ``row`` is not the position of an explained row.
        """
        _inputs.check_row("row", row, self.values.shape[1])
        keep = slice(int(row), int(row) + 1)

        def cut(array: _typing.FloatArray | None) -> _typing.FloatArray | None:
            """The row of an array whose second axis is the rows."""
            return None if array is None else array[:, keep]

        return dataclasses.replace(
            self,
            values=self.values[:, keep],
            full_values=self.full_values[:, keep],
            base_values=cut(self.base_values),
            smoothing_gap=cut(self.smoothing_gap),
            draws=None,
            item_values=None
            if self.item_values is None
            else {name: one[:, keep] for name, one in self.item_values.items()},
            columns=None if self.columns is None else self.columns.row(row),
            y=None if self.y is None else self.y[keep],
            index=None if self.index is None else self.index[keep],
        )

    def patches(self, patch: int | tuple[int, int]) -> Explanation:
        """The attributions with each image's pixels summed into patches.

        For a gradient method, each column of ``item_values`` whose items
        have two axes or more and whose modality, in ``modalities``, is
        ``"image"`` (or unknown) gives way to its patches:
        a row's attribution to a patch is the sum of its ``item_values``
        over the patch's pixels and their channels. The patches replace
        the features of their source column, at its place, as
        ``explain(expand={column: ("elements", patch)})`` names them, at
        the level ``"patch"``; they sum to the column's attribution, so
        :attr:`sum_error` is kept. A removal method has no such sums,
        since removing a patch is not removing its pixels one by one.

        Args:
            patch: The size of a patch, in rows and columns of the
                images: an integer for a square, or a pair.

        Returns:
            The explanation with the patches as features, its ``columns``
            the column level, and ``draws`` ``None``, since the pixels'
            attributions have no draws: its :meth:`importance` takes
            ``uncertainty="bootstrap"``, not ``"method"``.

        Raises:
            ValueError: If the explanation is not of a gradient method, or
                no image of its ``item_values`` is the source of a
                feature.
        """
        sizes = _granularity.check_patch(patch, "patch")
        if len(sizes) == 1:
            sizes *= 2
        if len(sizes) != 2:
            raise ValueError(
                f"patch must be a positive integer or a pair of them: {patch=}"
            )
        if self.method not in _GRADIENT_METHODS:
            raise ValueError(
                f"patches sum a gradient method's attributions to pixels; for"
                f" {self.method!r}, the patch defines the features, which"
                " are removed whole, so give it to explain(expand={column:"
                " ('elements', patch)})"
            )
        sources = self.sources or self.feature_names
        modalities = self.modalities or {}
        images = {
            source: held
            for source, held in (self.item_values or {}).items()
            if held.ndim >= 4
            and source in sources
            and modalities.get(source, "image") == "image"
        }
        if not images:
            raise ValueError(
                "patches need the attributions to an image's pixels, of a"
                " source column of the features, and this explanation's"
                " item_values hold none"
            )
        grids = dict(self.element_grids or {})
        blocks = {}
        for source, held in images.items():
            patch_names, patch_of, grids[source] = (
                _granularity.element_features(source, held.shape[2:], sizes)
            )
            sums = _granularity.summed(
                held.reshape(*held.shape[:2], -1), patch_of, len(patch_names)
            )
            blocks[source] = (patch_names, sums)
        levels = self.levels or ("column",) * len(sources)
        names, kept_levels, kept_sources, parts = [], [], [], []
        kept: list[int] = []
        for k, (name, source) in enumerate(
            zip(self.feature_names, sources, strict=True)
        ):
            if source not in images:
                names.append(name)
                kept_levels.append(levels[k])
                kept_sources.append(source)
                kept.append(k)
                continue
            # A source's patches take the place of its first feature.
            block = blocks.pop(source, None)
            if block is None:
                continue
            patch_names, sums = block
            parts += [self.values[..., kept], sums]
            kept = []
            names += patch_names
            kept_levels += ["patch"] * len(patch_names)
            kept_sources += [source] * len(patch_names)
        parts.append(self.values[..., kept])
        return dataclasses.replace(
            self,
            feature_names=tuple(names),
            values=np.concatenate(parts, axis=-1),
            levels=tuple(kept_levels),
            sources=tuple(kept_sources),
            columns=self if self.columns is None else self.columns,
            draws=None,
            element_grids=grids,
        )

    def table(self, metric: str | None = None) -> pd.DataFrame:
        """One metric's attributions, per explained row.

        Args:
            metric: The name of one of ``metrics``; ``None`` for the first.

        Returns:
            A table of shape (n_rows, n_features), with the features as
            columns and ``index`` as its index.

        Raises:
            ValueError: If ``metric`` is not the name of one of
                ``metrics``.
        """
        return pd.DataFrame(
            self.values[_metric_index(self.metrics, metric)],
            index=self.index,
            columns=list(self.feature_names),
        )

    def importance(
        self,
        metric: str | Sequence[str] | None = None,
        *,
        signed: bool = True,
        uncertainty: str | None = None,
        n_resamples: int = 2000,
        seed: int = 0,
        interval: tuple[float, float] = (0.16, 0.84),
    ) -> pd.DataFrame:
        """Each feature's importance over the explained rows.

        A signed importance is the mean attribution over the rows. For a
        score, it is how much the feature lowers the average score (for
        ``"shapley"``, the SAGE value of Covert et al. 2020). An absolute
        importance is the mean absolute attribution, which suits a
        prediction such as the mean, whose contributions cancel over rows.
        ``signed`` applies to every metric.

        ``uncertainty="bootstrap"`` resamples the explained rows with
        replacement, the same resamples for every metric, and gives the
        quantiles ``interval`` of the importances of the resamples.
        ``uncertainty="method"`` gives the error of the method itself, the
        explained rows fixed, from its ``draws``: the shuffles of
        ``"permutation"``, the antithetic pairs of sampled ``"shapley"``,
        or the two half-step Riemann sums of ``"integrated_gradients"``.
        The importance is a function of the mean of the draws, so the
        interval is normal, at the quantiles ``interval``, around the
        importance, with the jackknife standard error over the draws: for
        a signed importance, the standard deviation of the draws' row
        means over the square root of their number. For the shuffles and
        pairs, which are independent, this is their sampling error; for
        the two half-sums, half their gap, the Riemann sum's error by
        Richardson's extrapolation. A percentile interval of the draws
        would be the spread of one draw, not of their mean. It needs two
        draws or more, and holds as much memory as ``draws`` per metric.
        The bootstrap costs about ``n_resamples * n_rows * n_features``
        operations per metric.

        Args:
            metric: The name of one of ``metrics``, or a list of them;
                ``None`` for every metric.
            signed: Whether to average the attributions (``True``) or their
                absolute values (``False``).
            uncertainty: ``None``, ``"bootstrap"`` or ``"method"``.
            n_resamples: The bootstrap's resamples, a positive integer.
            seed: The seed of the bootstrap's resamples.
            interval: The lower and upper quantiles of the interval, with
                ``0 <= lower < upper <= 1``.

        Returns:
            A table with the features as rows and, per metric, a column of
            its importances, named as the metric, in its units. With
            ``uncertainty``, the columns ``<name>_lower`` and
            ``<name>_upper`` follow each metric's. Its ``attrs`` record
            ``"metrics"`` (the :class:`Metric` of each), ``"signed"``,
            ``"uncertainty"``, ``"interval"``, ``"n_resamples"``,
            ``"n_draws"`` (the method's draws, or ``None``), ``"n_rows"``,
            ``"method"``, ``"stage"``, ``"levels"`` and ``"exact"``, the
            explanation's own.

        Raises:
            ValueError: If ``metric`` names no metric of ``metrics``, or
                with ``uncertainty="method"``, for fewer than two draws.
        """
        chosen = _metric_positions(self.metrics, metric)
        _check_importance(signed, uncertainty, n_resamples, seed, interval)
        n_draws = None if self.draws is None else self.draws.shape[-1]
        if uncertainty == "method" and (n_draws or 0) < 2:
            raise ValueError(
                f"uncertainty='method' needs two draws or more of the "
                f"method's own, and an Explanation of {self.method!r} keeps "
                f"{n_draws or 'none'}: use uncertainty='bootstrap'"
            )
        values = self.values[chosen]
        if not signed:
            values = np.abs(values)
        n_rows = values.shape[1]
        importances = values.mean(axis=1)
        if uncertainty == "bootstrap":
            rng = np.random.default_rng(seed)
            counts = rng.multinomial(
                n_rows, np.full(n_rows, 1 / n_rows), size=n_resamples
            )
            resampled = np.einsum("bn,knp->kbp", counts, values) / n_rows
            lower, upper = np.quantile(resampled, interval, axis=1)
        elif uncertainty == "method":
            draws = typing.cast(_typing.FloatArray, self.draws)
            error = _jackknife_error(draws[chosen], signed)
            lower, upper = (
                importances + special.ndtri(one) * error for one in interval
            )
        columns = {}
        for k, index in enumerate(chosen):
            name = self.metrics[index].name
            columns[name] = importances[k]
            if uncertainty is not None:
                columns[f"{name}_lower"] = lower[k]
                columns[f"{name}_upper"] = upper[k]
        frame = pd.DataFrame(columns, index=list(self.feature_names))
        frame.attrs = {
            "metrics": tuple(self.metrics[index] for index in chosen),
            "signed": signed,
            "uncertainty": uncertainty,
            "interval": tuple(interval),
            "n_resamples": n_resamples,
            "n_draws": n_draws,
            "n_rows": n_rows,
            "method": self.method,
            "stage": self.stage,
            "levels": self.levels,
            "exact": self.exact,
        }
        return frame

    def plot(
        self,
        metric: str | Sequence[str] | None = None,
        *,
        kind: str = "bar",
        **options: Any,
    ) -> plotting.ImportancePlot:
        """Draws the importances of :meth:`importance`, or the rows themselves.

        The plot changes no global state, and draws its text in the
        attribution figures' own fonts.

        Args:
            metric: The name of one of ``metrics``, or a list of them, one
                panel each; ``None`` for every metric.
            kind: How each feature's attributions are drawn: ``"bar"``,
                ``"violin"`` or ``"beeswarm"``, as
                :func:`lazy.plotting.plot_importance` takes it.
            **options: The other arguments of that function.

        Returns:
            The figure, its axes, the numbers drawn and a caption.
        """
        # Matplotlib is slow to import, and ``import lazy`` leaves it out.
        from lazy import plotting  # noqa: PLC0415 - see above.

        return plotting.plot_importance(self, metric, kind=kind, **options)

    def plot_row(
        self, row: int, metric: str | None = None, **options: Any
    ) -> plotting.RowPlot:
        """Draws one explained row's attributions as a card, by group.

        The plot changes no global state, and draws its text in the
        attribution figures' own fonts.

        Args:
            row: The position of an explained row.
            metric: The name of one of ``metrics``; ``None`` for the first.
            **options: The other arguments of
                :func:`lazy.plotting.plot_row`.

        Returns:
            The figure, its axes, the numbers drawn and a caption.
        """
        # Matplotlib is slow to import, and ``import lazy`` leaves it out.
        from lazy import plotting  # noqa: PLC0415 - see above.

        return plotting.plot_row(self, row, metric, **options)


def _jackknife_error(
    draws: _typing.FloatArray, signed: bool
) -> _typing.FloatArray:
    """The jackknife standard error of importances over a method's draws.

    Each draw left out in turn gives the importance of the mean of the
    others; for a signed importance, the error is then exactly the
    standard error of the mean of the draws' row means.

    Args:
        draws: The draws of the metrics asked for, shape
            (n_metrics, n_rows, n_features, n_draws), two draws or more.
        signed: Whether the importance averages the attributions or their
            absolute values.

    Returns:
        The standard error of each importance, shape
        (n_metrics, n_features).
    """
    n_draws = draws.shape[-1]
    left_out = (draws.sum(axis=-1, keepdims=True) - draws) / (n_draws - 1)
    if not signed:
        left_out = np.abs(left_out)
    estimates = left_out.mean(axis=1)
    return np.asarray(estimates.std(axis=-1) * math.sqrt(n_draws - 1))


def _check_importance(
    signed: bool,
    uncertainty: str | None,
    n_resamples: int,
    seed: int,
    interval: tuple[float, float],
) -> None:
    """Checks the arguments of :meth:`Explanation.importance`.

    Args:
        signed: Whether to average the attributions or their magnitudes.
        uncertainty: ``None``, ``"bootstrap"`` or ``"method"``.
        n_resamples: The bootstrap's resamples.
        seed: The seed of the bootstrap.
        interval: The quantiles of the interval.

    Raises:
        ValueError: If an argument is not as
            :meth:`Explanation.importance` states.
    """
    if not isinstance(signed, bool):
        raise ValueError(f"signed must be True or False: {signed=}")
    if uncertainty not in (None, *_UNCERTAINTIES):
        raise ValueError(
            f"uncertainty must be None or one of {_UNCERTAINTIES}: "
            f"{uncertainty=}"
        )
    if (
        not isinstance(n_resamples, numbers.Integral)
        or isinstance(n_resamples, bool)
        or n_resamples < 1
    ):
        raise ValueError(
            f"n_resamples must be a positive integer: {n_resamples=}"
        )
    if not isinstance(seed, numbers.Integral) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer: {seed=}")
    lower, upper = (
        np.asarray(interval, dtype=float)
        if np.shape(interval) == (2,)
        else (np.nan, np.nan)
    )
    if not 0 <= lower < upper <= 1:
        raise ValueError(
            f"interval must be two quantiles, 0 <= lower < upper <= 1: "
            f"{interval=}"
        )
    # The normal interval of a method's draws is infinite at 0 and 1, and
    # holds its point only around the median.
    if uncertainty == "method" and not 0 < lower < 0.5 < upper < 1:
        raise ValueError(
            "interval must be two quantiles, 0 < lower < 0.5 < upper < 1,"
            f" for uncertainty='method': {interval=}"
        )


@dataclasses.dataclass(frozen=True)
class ContextExplanation:
    """The attributions of :func:`explain_context`.

    Attributes:
        method: The method that ran, one of :data:`CONTEXT_METHODS`.
        metrics: The metrics attributed, in the order of the first axis of
            ``values``, each with its units and whether it has a
            direction.
        values: Each explained context row's attribution, shape
            (n_metrics, n_rows, n_context_rows_explained), in each
            metric's units.
        context_rows: The positions in ``X_context`` of the explained
            context rows, in the order of the last axis of ``values``, shape
            (n_context_rows_explained,).
        full_values: Each metric with the whole context, shape
            (n_metrics, n_rows).
        exact: For ``"loo"``, whether each fit refitted the whole model
            (``True``, always for a model with no steps) or only the model
            at the end of a pipeline, behind its fitted steps
            (``False``); ``None`` for ``"gradient"``.
        y_context: The context's targets, shape (n_context,), in the
            target's units; ``None`` for an explanation made by hand or
            pickled before they were kept.
        y: The explained rows' true targets, shape (n_rows,), in the
            target's units; ``None`` as for ``y_context``.
        modalities: The modality of each column of items that an encoder
            of the model reads, such as ``"image"``, as
            :attr:`Explanation.modalities` holds it; ``None`` for an
            explanation made by hand.
        n_members: For a model that ends in a
            :class:`~lazy.models.ensemble.LazyEnsembleModel`, its number of
            members; ``None`` for any other model, or for an explanation
            made by hand or pickled before it was kept.
        grid: The grid on which the scores were computed, ``y_grid`` or
            its default, on which :meth:`plot_density` draws the density;
            ``None`` for an explanation made by hand or pickled before it
            was kept.
    """

    method: str
    metrics: tuple[Metric, ...]
    values: _typing.FloatArray
    context_rows: _typing.IntArray
    full_values: _typing.FloatArray
    exact: bool | None = None
    y_context: Any = None
    y: Any = None
    modalities: Mapping[str, str] | None = None
    n_members: int | None = None
    grid: grid_lib.Grid | None = None

    def as_explanation(self) -> Explanation:
        """The attributions as an :class:`Explanation` of context rows.

        Its features are the explained context rows, named
        ``"context <r>"``, followed by ``" (y=<target>)"`` when
        ``y_context`` is kept, at the level ``"context row"`` and the
        stage ``"the context"``, so that :meth:`Explanation.importance`
        and the column plots read them.

        Returns:
            The explanation, which shares this one's arrays.
        """
        names = tuple(
            f"context {r}"
            if self.y_context is None
            else f"context {r} (y={_format_target(self.y_context[r])})"
            for r in self.context_rows
        )
        return Explanation(
            self.method,
            self.metrics,
            names,
            self.values,
            self.full_values,
            None,
            "the context",
            levels=("context row",) * len(names),
            exact=self.exact,
            sources=names,
            n_members=self.n_members,
            y=self.y,
        )

    def importance(
        self, metric: str | Sequence[str] | None = None, **options: Any
    ) -> pd.DataFrame:
        """Each context row's influence over the explained rows.

        The arguments and the table are those of
        :meth:`Explanation.importance`, with the context rows as features:
        a signed importance is a context row's mean attribution over the
        explained rows. ``uncertainty="bootstrap"`` resamples the
        explained rows; ``uncertainty="method"`` is refused, since both
        context methods are deterministic.

        Args:
            metric: The name of one of ``metrics``, or a list of them;
                ``None`` for every metric.
            **options: The other arguments of
                :meth:`Explanation.importance`.

        Returns:
            A table with the context rows as rows, named as
            :meth:`as_explanation` names them, and a column per metric.

        Raises:
            ValueError: As :meth:`Explanation.importance` raises.
        """
        return self.as_explanation().importance(metric, **options)

    def plot(
        self,
        metric: str | Sequence[str] | None = None,
        *,
        kind: str = "bar",
        **options: Any,
    ) -> plotting.ImportancePlot:
        """Draws the context rows' influence, as :meth:`Explanation.plot`.

        Args:
            metric: The name of one of ``metrics``, or a list of them, one
                panel each; ``None`` for every metric.
            kind: ``"bar"``, ``"violin"`` or ``"beeswarm"``, as
                :func:`lazy.plotting.plot_importance` takes it.
            **options: The other arguments of that function.

        Returns:
            The figure, its axes, the numbers drawn and a caption.

        Raises:
            ValueError: As :func:`lazy.plotting.plot_importance` raises.
        """
        # Matplotlib is slow to import, and ``import lazy`` leaves it out.
        from lazy import plotting  # noqa: PLC0415 - see above.

        return plotting.plot_importance(
            self.as_explanation(), metric, kind=kind, **options
        )

    def plot_density(  # noqa: GS030 - scikit-learn's X.
        self,
        row: int,
        *,
        model: Any,
        X: Any,
        metric: str | None = None,
        max_context: int | None = _MAX_CONTEXT,
    ) -> plotting.ContextDensityPlot:
        """Draws one row's density over the context rows' targets.

        Args:
            row: The position of an explained row.
            model: The fitted model that was explained.
            X: The explained rows, as given to :func:`explain_context`.
            metric: The name of one of ``metrics``; ``None`` for the first.
            max_context: The most context rows to draw, those of largest
                absolute influence; ``None`` for every row of nonzero
                influence.

        Returns:
            The figure, its axes, the numbers drawn and a caption, as
            :func:`lazy.plotting.plot_context_density` returns them.

        Raises:
            ValueError: As :func:`lazy.plotting.plot_context_density`
                raises: if ``y_context`` or ``y`` is not kept, ``row``,
                ``X``, ``metric`` or ``max_context`` is not valid.
            sklearn.exceptions.NotFittedError: If ``model`` is not fitted.
        """
        # Matplotlib is slow to import, and ``import lazy`` leaves it out.
        from lazy import plotting  # noqa: PLC0415 - see above.

        return plotting.plot_context_density(
            self, row, model=model, X=X, metric=metric, max_context=max_context
        )

    def plot_neighbors(  # noqa: GS030 - scikit-learn's X.
        self,
        row: int,
        *,
        X: Any,
        X_context: Any,
        metric: str | None = None,
        **options: Any,
    ) -> plotting.RowsPlot:
        """Draws an explained row and the context rows that most move it.

        Args:
            row: The position of an explained row.
            X: The explained rows, as given to :func:`explain_context`.
            X_context: The context that was explained.
            metric: The name of one of ``metrics``; ``None`` for the first.
            **options: The other arguments of
                :func:`lazy.plotting.plot_neighbors`.

        Returns:
            The figure, its axes, what each strip shows and a caption, as
            :func:`lazy.plotting.plot_neighbors` returns them.

        Raises:
            ValueError: If ``row`` is not an explained row, ``metric``
                names no metric, or ``X``, ``X_context`` or an option is
                not what :func:`lazy.plotting.plot_neighbors` takes.
        """
        # Matplotlib is slow to import, and ``import lazy`` leaves it out.
        from lazy import plotting  # noqa: PLC0415 - see above.

        return plotting.plot_neighbors(
            self, row, X=X, X_context=X_context, metric=metric, **options
        )

    def top(  # noqa: GS030 - scikit-learn's X.
        self,
        k: int,
        metric: str | None = None,
        X_context: Any = None,
        sign: str = "absolute",
    ) -> pd.DataFrame:
        """Each explained row's most influential context rows.

        Args:
            k: How many context rows to give per explained row; all of them
                if there are fewer.
            metric: The name of one of ``metrics``; ``None`` for the first.
            X_context: The context that was explained, to show each context
                row's features beside its attribution; ``None`` for none.
            sign: ``"absolute"`` ranks by absolute attribution;
                ``"positive"`` ranks the positive attributions from the
                largest, and ``"negative"`` the negative ones from the
                most negative, leaving out the others. An infinite
                attribution ranks first and NaN last; NaN is of neither
                sign.

        Returns:
            A table with one row per explained row and rank, at most
            n_rows * k rows, sorted by both. Its columns are ``row``, the
            explained row's position in ``X``; ``rank``, from 1 for the most
            influential; ``context_row``, its position in ``X_context``; and
            ``value``, its attribution. With ``X_context``, the columns of
            that context row follow, under the context's column names, or
            ``x0`` onwards for a table without names.

        Raises:
            ValueError: If ``metric`` is not the name of one of
                ``metrics``, ``k`` is below 1, ``sign`` is not one of
                ``"absolute"``, ``"positive"`` and ``"negative"``, or
                ``X_context`` has fewer rows than the context rows
                explained need.
            TypeError: If ``k`` is not an integer.
        """
        values = self.values[_metric_index(self.metrics, metric)]
        validation.check_scalar(k, "k", numbers.Integral, min_val=1)
        order, kept = _ranked(values, int(k), sign)
        rows, ranks = np.nonzero(kept)
        table = pd.DataFrame(
            {
                "row": rows,
                "rank": ranks + 1,
                "context_row": self.context_rows[order[kept]],
                "value": values[rows, order[kept]],
            }
        )
        if X_context is None:
            return table
        context = self._context_table(X_context)
        features = context.iloc[table["context_row"]].reset_index(drop=True)
        return pd.concat([table, features], axis=1)

    def _context_table(self, X_context: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X.
        """The context that was explained, as a table, checked.

        Args:
            X_context: The context, shape (n_context, n_features).

        Returns:
            It as a table, its columns named ``x0`` onwards if unnamed.

        Raises:
            ValueError: If it has fewer rows than the context rows
                explained need.
        """
        context, _ = _frame(X_context)
        if len(context) <= self.context_rows.max():
            raise ValueError(
                f"X_context has {len(context)} rows, but context row"
                f" {self.context_rows.max()} was explained: give the context"
                " that explain_context was given"
            )
        return context


def _ranked(
    values: _typing.FloatArray, k: int, sign: str
) -> tuple[_typing.IntArray, npt.NDArray[np.bool_]]:
    """Each row's ``k`` context rows of largest attribution, by ``sign``.

    Args:
        values: The attributions, shape (n_rows, n_context_rows).
        k: How many to rank per row; all of them if there are fewer.
        sign: ``sign`` of :meth:`ContextExplanation.top`.

    Returns:
        The positions on the last axis of ``values`` in rank order, shape
        (n_rows, min(k, n_context_rows)), and whether each is of the sign
        asked for, of the same shape; the rows of the wrong sign rank
        last. An infinite value ranks first; NaN ranks last and is kept
        for ``"absolute"``, and is of neither sign.

    Raises:
        ValueError: If ``sign`` is not one of :data:`_SIGNS`.
    """
    if sign not in _SIGNS:
        raise ValueError(f"sign must be one of {_SIGNS}: {sign=}")
    wanted = np.ones(values.shape, dtype=bool)
    if sign != "absolute":
        wanted = values > 0 if sign == "positive" else values < 0
    keys = np.where(wanted, -np.abs(values), np.inf)
    order = np.argsort(keys, axis=1, kind="stable")[:, :k]
    return order, np.take_along_axis(wanted, order, axis=1)


def explain(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    X: Any,
    y: npt.ArrayLike,
    X_context: Any = None,
    y_context: npt.ArrayLike | None = None,
    *,
    metric: str | Sequence[str] = "cde_loss",
    method: str = "auto",
    groups: Mapping[str, Sequence[str]] | None = None,
    expand: Mapping[str, Any] | None = None,
    y_grid: grid_lib.Grid | npt.ArrayLike | None = None,
    n_permutations: int | None = None,
    n_repeats: int | None = None,
    n_steps: int | None = None,
    baseline: npt.ArrayLike | None = None,
    at: str | None = None,
    exact: bool | None = None,
    random_state: int = 0,
) -> Explanation:
    """Attributes each row's predicted distribution to the features.

    The features are the *source columns*, the columns of ``X``, at the
    raw input or at another *stage* (:func:`stages`) that ``at`` names,
    such as a pipeline step's output or an encoder's embedding. Each
    source column is one feature at every stage: all the columns that the
    stage holds of it, such as its embedding's columns or the reduced
    columns that come from it, are removed, shuffled or summed together.
    ``expand`` opens a source column into finer features, where the stage
    holds them:

    * ``"elements"``: the elements of its items, where they are arrays of
      numbers of one shape, such as the pixels of images of one size, at
      the input or at an embedding of another column;
      ``("elements", patch)`` sums them into patches of ``patch``
      elements along each leading axis (an integer: along every axis but
      the last, the channels of an image, or along a series). A removal
      method sets a left-out element to its mean over the context's
      items, or over the rows for ``"permutation"``, and refits.
    * ``"embedding"``: its embedding's columns, at a stage that holds
      them, ``"<tabularizer>['<column>']"`` or ``"<tabularizer>[*]"``.
    * ``"components"``: the columns that a ``Tabularizer`` reduces it to,
      at its output.
    * ``"column"``: the source column as one feature, the default.

    The reduced columns of a module, and of a ``reducer="mlp"`` network of
    the designs ``"shared"``, ``"joint"`` or ``"linear"``, mix every input
    column, so at that Tabularizer's output each is a feature of its own
    by default, and ``"column"`` raises an error. A fixed reduction
    (``"pca"``, ``"pls"`` or ``"random"``) keeps each reduced column within
    one column's embedding, or within the table, whose reduced columns
    each mix every tabular column and are likewise features of their own;
    so do the default design of ``"mlp"``, ``"separate"``, and a
    Tabularizer that kept its default reduction.
    ``Explanation.levels`` records each feature's granularity, and
    ``Explanation.sources`` its source column. When
    ``expand`` opens a column, ``Explanation.columns`` holds the column
    level too, each source column one feature: for a gradient method, the
    sums of the values over each source column's features; for a removal
    method, a second run without ``expand``, at the cost of the first.

    ``"shapley"`` and ``"loco"`` remove a feature and refit. On a
    :class:`~lazy.pipeline.LazyPipeline` at the input, by default
    (``exact=False``), the fitted steps stay as they are, and only the
    model at the end is fitted, on the steps' output: an absent feature's
    columns there are dropped, or, for a column that a reduction which
    mixes columns reads (the table of a Tabularizer, and every column
    under a module or an ``"mlp"`` network that mixes the sources), it
    goes in as missing, in the context and the rows: a column of items as
    missing items, a tabular column as ``NaN``, which the table reads as
    its mean; a reduced column is dropped only when every source column
    it reads is absent. No
    reducer trains, and the model is the one the caller fitted, so
    ``model`` must be fitted on ``X_context``: behind a ``Tabularizer``
    that kept a trained network, on the rows of its ``context_rows_``.
    ``exact=True`` fits a clone
    of the whole pipeline on the columns present, so a step that selects
    columns by name or position cannot refit, and an error says so. With no
    feature present, the model fits on a column of standard normal noise,
    drawn for each row from ``random_state`` and the row's position alone.

    ``"shapley"`` fits the model once per coalition, ``2**p`` times when it
    is exact and at most ``n_permutations * (p - 1) + 2`` times when it is
    sampled; ``"loco"`` fits it ``p + 1`` times; ``"permutation"`` predicts
    ``1 + p * n_repeats`` times. Every fit serves all the explained rows.
    With ``exact=False`` a fit is the model's at the end of the pipeline
    alone, which for an in-context model only stores the context; the
    steps run once per set of columns of items fed as missing, and never
    train a reducer.
    The distributions of all the explained rows are held at once, and so
    are every coalition's metrics, ``8 * n_rows`` bytes per metric: about
    20 kB per explained row and metric at the peak for exact values of 10
    features.

    ``"gradient"`` runs the model's differentiable forward pass once, and
    a backward pass through it per metric, for each batch of 64 rows;
    ``"integrated_gradients"`` takes ``n_steps + 1`` points on the path to
    each row, the baseline included, so it runs about ``n_steps + 1``
    times as many batches; with an even ``n_steps``, it also keeps the two
    half-step sums as ``Explanation.draws``, from the same points, at no
    extra pass. Both also predict
    the rows once, all together and before the first batch, to check that
    ``X_context`` is the model's context and that every step's forward
    gives what its ``transform`` gives, so that a wrong one fails after
    the first batch.
    Neither refits, and each pass's autograd graph holds one batch of
    about 64 points, or of one row's points if there are more.

    The gradient methods take the gradient as far back as it reaches
    (:mod:`lazy._steps`). Through a :class:`~lazy.pipeline.LazyPipeline`
    it passes each step that has a forward, down to the raw input; a
    ``Tabularizer`` is entered column by column, down to the items of each
    encoder that has a forward, such as the pixels of an image. A step
    that the gradient cannot cross is a barrier: attribution ends at its
    output, whose columns become the features, with a warning that names
    the step and the reason, and ``Explanation.barriers`` lists them.
    Through a :class:`~lazy.models.ensemble.LazyEnsembleModel` that pools
    densities, one backward pass from the pooled density gives each
    member's path its share, and a feature's attribution is the sum over
    the members. A member that stops at a barrier of its own, without
    ``at``, gives that stage's columns as features of its own,
    ``<member>__<column>``. A column of items has one entry of
    ``item_values``, the members' attributions to each element summed,
    where the members' elements are the same: those of seeded copies of
    one pipeline, or the numbers of the items themselves, such as the
    pixels of images of one size, which every image encoder reads at
    their places. Where they differ, such as the tokens of two networks
    of text, the column keeps an entry per member, ``<member>__<column>``.

    The context takes no gradient: its columns come from each step's
    ``transform``, and those of a ``Tabularizer`` from its encoders', with
    their cache. A column of items holds the explained rows' items, which
    a network of text holds as the input embeddings of its tokens, in
    float32: ``4 * hidden`` bytes a token of the longest row, 1.5 kB for
    a hidden width of 384. Each batch also holds its points' items in
    float64, and their gradients.

    A network that ranks each query value among the context's values of
    its column, as TabPFN v3.5 does, is a step function of the query: its
    gradient is zero between the context's values. The gradient methods
    then attribute a smoothed model, whose rank replaces the step at each
    context value by a normal CDF of width ``h = max(min(1/2, d / (2
    n_steps)) g, s / 2)``: ``g`` is the median gap between the column's
    ``d`` distinct context values, ``s`` the largest step that the row's
    own path takes in the values the network ranks, and ``n_steps`` is 1
    for ``"gradient"``, whose ``s`` is 0. The interpretability guide gives
    the reason for this width. The ranks of the context rows stay exact.
    ``Explanation.smoothing_gap`` reports how far the smoothed model's
    metrics are from the model's own, at the cost of one more pass per
    batch of 64 rows. A warning names the ties where the smoothed model
    departs most: a column of the model's input in which one value fills
    at least a tenth of the context rows.

    Args:
        model: An estimator with ``fit`` and ``predict_distribution``.
            ``"permutation"``, the gradient methods and ``exact=False`` on
            a pipeline need it fitted; the other methods fit clones of it
            and leave it as it is. A clone fitted on some of the
            columns gets, as its ``categorical_features``, those columns'
            mask; inside a pipeline, whose steps change the columns, the
            model should mark its categorical columns by their pandas type
            (``"from_dtype"``).
        X: The rows to explain, shape (n_rows, n_columns), in any form the
            models take. They should not be rows of the context.
        y: Their true targets (finite numbers for regression; class labels
            for classification), shape (n_rows,).
        X_context: The context, shape (n_context, n_columns), with the
            columns of ``X``: the one to refit on for ``"shapley"`` and
            ``"loco"``, and the one ``model``'s last step was fitted on for
            the gradient methods and for ``exact=False`` on a pipeline.
            Behind a ``Tabularizer`` that kept a trained network, that is
            the rows of its ``context_rows_``; a refit takes the whole
            context, and fits the rest on the rows that its own training
            leaves.
        y_context: Its true targets, shape (n_context,).
        metric: What to attribute, one name of :data:`METRICS` (or
            :data:`CLASS_METRICS` and :data:`CLASS_PREDICTIONS` for
            classifiers) or a list of them: a score of
            :data:`lazy.metrics.DENSITY_SCORES` /
            :data:`lazy.metrics.CLASS_SCORES`, as minus the score at each
            row's true target, or a prediction of :data:`PREDICTIONS` /
            ``"p_true"`` / ``"p:<label>"``, which has no direction.
            ``"cde_loss"``, the default, is the score that ``score``
            reports.
        method: One of :data:`METHODS`, or ``"auto"``: ``"loco"`` when a
            context is given, the fastest that refits, with ``p + 1``
            fits; and ``"permutation"`` otherwise. Unlike Shapley values, LOCO's
            values need not sum to the full value less the value with no
            feature; pass ``"shapley"`` for that.
            ``"permutation"`` does not use a context. ``"gradient"``
            (gradient times input) and ``"integrated_gradients"`` need
            ``model`` fitted with a differentiable forward pass: a
            backend, a pipeline that ends in one or an ensemble of them,
            on numeric columns, with no transform or clip of the
            backend's own package that its pass does not run
            (``transforms=("none",)`` and ``outlier_threshold=None``
            always qualify, and so do TabPFN's own soft clip and v3.5's
            default recipe, and TabICL's own recipe and clip).
        groups: Features to treat as one feature each, as
            ``{feature name: feature names}``, at the granularity that
            ``expand`` gives: all the tabular columns, say, or the source
            columns of one modality (:func:`groups_by`). A feature
            in no group stays a feature of its own. ``None`` for no groups.
        expand: ``None``, for a feature per source column, or
            ``{source column: how}``, with ``how`` ``"elements"``,
            ``("elements", patch)``, ``"embedding"``, ``"components"`` or
            ``"column"``, as described above.
        y_grid: The grid on which continuous density scores are computed, the
            same for every coalition. ``None`` means the fitted model's grid,
            ``grid_`` of the model or of a pipeline's last step, and,
            for a model that is not fitted,
            :func:`lazy.base.default_grid` over the targets of the rows and
            of the context. Refused on classifiers, which answer on their
            classes instead of a grid.
        n_permutations: For ``method="shapley"``, which ``"auto"`` never
            is, the even number of permutations
            to sample, in antithetic pairs; ``None`` for exact values up to
            :data:`EXACT_MAX_FEATURES` features and
            :data:`DEFAULT_PERMUTATIONS` permutations above.
        n_repeats: For ``"permutation"``, the shuffles of each feature;
            ``None`` for :data:`DEFAULT_REPEATS`.
        n_steps: For ``"integrated_gradients"``, the steps of the Riemann
            sum along the path from the baseline to each row; ``None`` for
            :data:`DEFAULT_STEPS`.
        baseline: For the gradient methods, the finite row that stands in
            for no feature at all, shape (n_columns,); ``None`` for the mean
            of ``X_context``, or of the context's stage or items, or for
            the item of no content that an encoder gives, such as a text of
            padding tokens. A row can be given only when the features are
            the columns of one table.
        at: One of the model's stages (:func:`stages`), whose columns the
            features are made of. At a step of a pipeline, they are the
            step's output columns, named as the table it returns names
            them, or ``x0`` onwards for a step that returns an array. At
            ``<step>[<column>]``, the embedding of a column of items of a
            ``Tabularizer``, they are the Tabularizer's input columns,
            the embedding's columns, ``<column>__<name>``, in place of the
            items; at ``<step>[*]``, every column of items is at its
            embedding. At a stage of an ensemble, whose members are alike
            up to it, a column of every member is one column. A removal method
            runs the model to the stage, removes or permutes the stage's
            columns, then runs the rest, which ``"shapley"`` and
            ``"loco"`` refit; a gradient method takes the gradient in
            them, and every later step needs a forward. ``None`` or
            ``"input"`` for the raw input, or, for a gradient method, as
            far back as the gradient reaches.
        exact: For ``"shapley"`` and ``"loco"``: ``True`` to refit the
            whole model per coalition, ``False`` to refit only the model at
            the end of a pipeline behind its fitted steps, as described
            above. ``None`` is ``False`` on a fitted pipeline whose every
            step keeps each output column on one source column (a
            ``Tabularizer`` whose ``remainder`` is not a transformer, and
            scikit-learn's scalers and ``OrdinalEncoder``), and ``True``
            elsewhere: at a stage other
            than the input, on a model with no steps, behind an ensemble of
            pipelines with steps, behind any other step, and on a pipeline
            that is not fitted.
        random_state: The seed of the permutations, the shuffles and the
            column of noise that stands in for no feature at all.

    Returns:
        The attributions.

    Raises:
        ValueError: If an argument is not as described above, an option
            is given to a method that does not use it, ``exact=False`` is
            given where only the whole model refits, or a step's output
            columns cannot be traced to source columns for it, or the
            fitted model's context is not ``X_context``, a gradient
            method's model has no differentiable forward pass, ``at`` is
            not one of the model's stages, the members of an ensemble
            differ up to it, ``at`` leaves a barrier between the stage
            and a gradient method's model, or ``expand`` asks for what the
            stage does not hold, such as the elements of texts.
        TypeError: If ``n_permutations``, ``n_repeats`` or ``n_steps`` is
            not an integer.
        sklearn.exceptions.NotFittedError: If ``method`` is
            ``"permutation"`` or a gradient method, or ``exact`` is
            ``False`` on a pipeline, and ``model`` is not fitted.
    """
    resolved_method = (
        ("permutation" if X_context is None and y_context is None else "loco")
        if method == "auto"
        else method
    )
    classifies = _is_classification_run(
        model,
        y,
        y_context,
        uses_fitted=resolved_method in ("permutation", *_GRADIENT_METHODS),
    )
    metric_spec: tuple[str, ...] | tuple[Metric, ...] = (
        _check_class_metric_syntax(metric)
        if classifies
        else _check_metric(metric)
    )
    method = _check_method(method, X_context, y_context)
    _check_options(
        method,
        n_permutations=n_permutations,
        n_repeats=n_repeats,
        n_steps=n_steps,
        baseline=baseline,
        exact=exact,
    )
    if classifies:
        if y_grid is not None:
            raise ValueError(
                f"a classifier answers on its classes, not on a grid: {y_grid=}"
            )
        y_context = _class_categorical_if_numeric(y_context)
    prepared = _prepare(
        model, X, X_context, y_context, method, expand, at, exact
    )
    if prepared.X.empty:
        raise ValueError("X has no rows to explain")
    run = _checked_run(
        prepared,
        model,
        method,
        metric_spec,
        y,
        prepared.y_context,
        y_grid,
        classifies=classifies,
        n_permutations=n_permutations,
        n_repeats=n_repeats,
        n_steps=n_steps,
        baseline=baseline,
    )
    explanation = _explain(
        run,
        groups,
        rng=np.random.default_rng(random_state),
        random_state=random_state,
    )
    recorded: dict[str, Any] = {
        "modalities": _modalities_of(model),
        "y": run.y,
        "index": prepared.labels.rows,
        "crops": _crops_of(model, explanation),
    }
    n_members = _n_members(model)
    if n_members is not None:
        recorded["n_members"] = n_members
    level = explanation.columns
    return dataclasses.replace(
        explanation,
        **recorded,
        columns=None
        if level is None
        else dataclasses.replace(level, **recorded),
    )


class _Labels(typing.NamedTuple):
    """The caller's row labels of the context and of the explained rows.

    Inside :func:`explain` and :func:`explain_context`, a table's index
    holds its rows' positions
    (:func:`_noise` reads them); a frame takes these labels in their place
    where it reaches the model (:func:`_table`).

    Attributes:
        context: The index of ``X_context`` as given, length n_context;
            ``None`` for a context without an index.
        rows: The index of ``X`` as given, length n; ``None`` for rows
            without an index.
    """

    context: pd.Index | None
    rows: pd.Index | None


@dataclasses.dataclass(frozen=True)
class _Prepared:
    """The checked arguments of :func:`explain` or :func:`buildup`.

    Attributes:
        model: What predicts from the stage, as :func:`lazy._stages.cut`
            gives it; for a gradient method, the model as given.
        X: The rows at the stage, as a frame, shape (n, n_columns).
        named: Whether the caller named the columns; see :func:`_table`.
        X_context: The context at the stage, as the cut gives it, or as
            given for a gradient method; :func:`_context` checks it.
        y_context: Its targets, those of the rows that the cut keeps, or
            as given.
        described: The stage's columns, described; empty for a gradient
            method.
        expansions: The checked ``expand``.
        at: The checked stage, ``None`` for the input.
        exact: ``exact`` as :func:`_check_exact` resolves it: ``False``
            when a pipeline's fitted steps stay as they are.
        labels: The caller's row labels of the context and of ``X``.
    """

    model: Any
    X: pd.DataFrame
    named: bool
    X_context: Any
    y_context: npt.ArrayLike | None
    described: list[_granularity.Described]
    expansions: Mapping[str, Any]
    at: str | None
    exact: bool | None
    labels: _Labels


def _prepare(
    model: Any,
    X: Any,
    X_context: Any,
    y_context: npt.ArrayLike | None,
    method: str,
    expand: Mapping[str, Any] | None,
    at: str | None,
    exact: bool | None,
) -> _Prepared:
    """Checks ``expand``, ``at`` and ``exact``, and cuts the model there.

    Args:
        model: The model as given.
        X: The rows as given.
        X_context: The context as given.
        y_context: Its targets as given.
        method: The checked method; a gradient method takes no cut.
        expand: ``expand`` as given.
        at: ``at`` as given.
        exact: ``exact`` as given.

    Returns:
        The checked arguments, and the model and tables at the stage.

    Raises:
        ValueError: As :func:`explain` raises for these arguments.
    """
    labels = _Labels(_index(X_context), _index(X))
    expansions = _granularity.check_expand(expand)
    at = _paths.check_stage(model, at)
    _check_kept(model, at, expansions)
    exact = _check_exact(exact, method, model, at)
    described: list[_granularity.Described] = []
    if method not in _GRADIENT_METHODS:
        model, X, X_context, described, rows = _stages.cut(
            model,
            at,
            X,
            X_context,
            y_context,
            refit=method != "permutation" and exact is not False,
        )
        if rows is not None:
            # The rest is fitted on the rows that a trained reducer leaves
            # the model, as the pipeline's fit fits it.
            y_context = sklearn_utils._safe_indexing(y_context, rows)  # noqa: SLF001 - preserves Categorical order/dtype.
            if labels.context is not None:
                labels = labels._replace(context=labels.context.take(rows))
    X, named = _frame(X)
    return _Prepared(
        model,
        X,
        named,
        X_context,
        y_context,
        described,
        expansions,
        at,
        exact,
        labels,
    )


def _check_kept(
    model: Any, at: str | None, expansions: Mapping[str, Any]
) -> None:
    """Refuses to open a column of which a reduction up to ``at`` kept none.

    Args:
        model: The model as given.
        at: The checked stage, ``None`` for the input.
        expansions: The checked ``expand``.

    Raises:
        ValueError: If ``expand`` names a column of items of which a
            fitted ``Tabularizer`` before the stage, or whose output the
            stage is, keeps no column, as ``reducer="pls"`` keeps none of
            a column that predicts nothing.
    """
    if at is None or not expansions:
        return
    if not isinstance(model, pipeline.LazyPipeline):
        return
    steps, _ = _paths._flattened(model)  # noqa: SLF001 - one reading of a pipeline's steps.
    index, inside = _paths.locate(steps, at)
    for name, step in steps[: index + (inside is None)]:
        if (
            not isinstance(step, tabularizer_lib.Tabularizer)
            or not hasattr(step, "sources_")
            or step.mixes_columns
        ):
            continue
        kept = {str(column) for of, column in step.sources_ if of == "items"}
        empty = [
            str(column)
            for column in step.encoders_
            if str(column) in expansions and str(column) not in kept
        ]
        if empty:
            raise ValueError(
                f"expand names {empty}, of which the step {name!r}, with"
                f" reducer={step.reducer!r}, keeps no column, so nothing"
                f" at={at!r} comes from them"
            )


@dataclasses.dataclass(frozen=True)
class _Run:
    """The checked arguments of one run of :func:`explain` or :func:`buildup`.

    Attributes:
        prepared: The checked arguments, at the stage.
        method: The checked method.
        attributed: The metrics.
        y: The rows' true targets, shape (n,).
        context: The checked context at the stage, shape (n_context,
            n_columns), and its targets, shape (n_context,); ``None`` for
            ``"permutation"``, which keeps the fitted model's context.
        grid: The grid on which the scores are computed.
        n_permutations: ``n_permutations`` as given.
        n_repeats: ``n_repeats`` as given.
        n_steps: ``n_steps`` as given.
        baseline: The checked ``baseline`` of a gradient method.
    """

    prepared: _Prepared
    method: str
    attributed: tuple[Metric, ...]
    y: Any
    context: tuple[pd.DataFrame, Any] | None
    grid: grid_lib.Grid | None
    n_permutations: int | None
    n_repeats: int | None
    n_steps: int | None
    baseline: _typing.FloatArray | None
    classes: npt.NDArray[Any] | None = None


def _checked_run(
    prepared: _Prepared,
    model: Any,
    method: str,
    metric_spec: tuple[str, ...] | tuple[Metric, ...],
    y: Any,
    y_context: Any,
    y_grid: grid_lib.Grid | npt.ArrayLike | None,
    *,
    classifies: bool = False,
    n_permutations: int | None = None,
    n_repeats: int | None = None,
    n_steps: int | None = None,
    baseline: npt.ArrayLike | None = None,
) -> _Run:
    """Checks the baseline, targets and context, and resolves metrics and grid.

    Args:
        prepared: The checked arguments, at the stage.
        model: The model as given, whose fitted grid is the default.
        method: The checked method.
        metric_spec: Checked metric names (classification) or
            :class:`Metric` objects (regression).
        y: The rows' targets as given.
        y_context: The context's targets as given.
        y_grid: ``y_grid`` as given.
        classifies: Whether this run explains a classifier.
        n_permutations: ``n_permutations`` as given.
        n_repeats: ``n_repeats`` as given.
        n_steps: ``n_steps`` as given.
        baseline: ``baseline`` as given, ``None`` but for a gradient
            method.

    Returns:
        The checked arguments of the run.

    Raises:
        ValueError: As :func:`explain` raises for these arguments.
        sklearn.exceptions.NotFittedError: If ``method`` is
            ``"permutation"`` and the model is not fitted.
    """
    checked = _check_baseline(baseline)
    classes: npt.NDArray[Any] | None = None
    if classifies:
        names = typing.cast(tuple[str, ...], metric_spec)
        if method == "permutation":
            validation.check_is_fitted(prepared.model)
            context = None
            classes, ordered = _fitted_class_info(model)
        else:
            context = _context(
                prepared.X_context, y_context, prepared.X, classifies=True
            )
            cat = context[1]
            classes = np.asarray(cat.categories)
            ordered = bool(cat.ordered)
        checked_y = _check_class_targets(y, len(prepared.X), classes)
        attributed = _resolve_class_metrics(names, classes, ordered)
        grid = None
    else:
        attributed = typing.cast(tuple[Metric, ...], metric_spec)
        checked_y = _inputs.check_target(y, len(prepared.X))
        if method == "permutation":
            validation.check_is_fitted(prepared.model)
            context = None
            grid = _grid(y_grid, model)
        else:
            context = _context(prepared.X_context, y_context, prepared.X)
            grid = _grid(y_grid, model, checked_y, context[1])
    return _Run(
        prepared,
        method,
        attributed,
        checked_y,
        context,
        grid,
        n_permutations,
        n_repeats,
        n_steps,
        checked,
        classes,
    )


def _explain(
    run: _Run,
    groups: Mapping[str, Sequence[str]] | None,
    rng: np.random.Generator,
    random_state: int,
    *,
    top: bool = True,
) -> Explanation:
    """The attributions of :func:`explain`, with their column level.

    Removing a whole source column is another game than removing its
    parts, so a removal method's column level, when it has other features
    than ``expand`` gives, is a run of its own.

    Args:
        run: The checked arguments.
        groups: ``groups`` of the run.
        rng: The source of the run's permutations and shuffles.
        random_state: The seed of a fresh source for the column level's
            run.
        top: Whether this is the requested level, which may need a
            column-level run; the column level itself needs none.

    Returns:
        The attributions, with their column level.

    Raises:
        ValueError: As :func:`explain` raises.
        TypeError: As :func:`explain` raises.
        sklearn.exceptions.NotFittedError: As :func:`explain` raises.
    """
    prepared, method, y, grid = run.prepared, run.method, run.y, run.grid
    at, expansions = prepared.at, prepared.expansions
    if run.context is None:
        n_repeats = _count(run.n_repeats, "n_repeats", DEFAULT_REPEATS)
        model, X, _, described = _open_elements(
            prepared.model, prepared.X, None, prepared.described, expansions, at
        )
        names, levels, feature_of, origins = _granularity.features(
            described, expansions, groups, at
        )

        def attributions() -> _Attributions:
            """Each feature's loss when shuffled, and its draws."""
            values, full, draws = _permutation(
                model,
                X,
                y,
                prepared.named,
                prepared.labels.rows,
                feature_of,
                grid,
                run.attributed,
                n_repeats,
                rng,
                classes=run.classes,
            )
            return values, full, None, draws

    elif method in _GRADIENT_METHODS:
        n_steps = (
            _count(run.n_steps, "n_steps", DEFAULT_STEPS)
            if method == "integrated_gradients"
            else 1
        )
        return _gradient_explanation(
            prepared.model,
            method,
            *run.context,
            prepared.X,
            y,
            prepared.named,
            prepared.labels,
            grid,
            run.baseline,
            n_steps,
            at,
            groups,
            expansions,
            run.attributed,
            classes=run.classes,
        )
    else:
        described, names, levels, origins, distribution_of = _removal(
            prepared,
            *run.context,
            groups,
            random_state,
            f"method={method!r}",
        )

        def attributions() -> _Attributions:
            """The values of the coalitions' scores, and any draws."""
            n_features = len(names)
            _warn_of_fits(method, n_features, run.n_permutations)
            value_function = _value_function(
                distribution_of, y, grid, run.attributed, classes=run.classes
            )
            if method == "loco":
                return *_loco(value_function, n_features), None, None
            if run.n_permutations is None and n_features <= EXACT_MAX_FEATURES:
                return *_exact_shapley(value_function, n_features), None
            n_permutations = _count(
                run.n_permutations,
                "n_permutations",
                DEFAULT_PERMUTATIONS,
                even=True,
            )
            return _sampled_shapley(
                value_function, n_features, n_permutations, rng
            )

    rerun, column_groups = _column_run(described, groups, names, at)
    values, full, empty, draws = attributions()
    explanation = Explanation(
        method,
        run.attributed,
        names,
        values,
        full,
        empty,
        at,
        levels=levels,
        exact=prepared.exact,
        sources=origins,
        draws=draws,
        element_grids=_grids(described),
    )
    if not (top and rerun):
        return explanation
    columns = _explain(
        dataclasses.replace(
            run, prepared=dataclasses.replace(prepared, expansions={})
        ),
        column_groups,
        np.random.default_rng(random_state),
        random_state,
        top=False,
    )
    return dataclasses.replace(explanation, columns=columns)


def _grids(
    described: Iterable[_granularity.Described],
) -> dict[str, _granularity.ElementGrid] | None:
    """How each source column opened into elements or patches opens.

    Args:
        described: A stage's columns, described.

    Returns:
        ``{source: grid}`` of each source column with elements or patches
        among ``described``; ``None`` for none.
    """
    found = {one.source: one.grid for one in described if one.grid is not None}
    return found or None


def _column_run(
    described: Sequence[_granularity.Described],
    groups: Mapping[str, Sequence[str]] | None,
    names: tuple[str, ...],
    at: str | None,
) -> tuple[bool, dict[str, list[str]] | None]:
    """Whether a removal method's column level needs a run of its own.

    Args:
        described: The stage's columns, its items opened into elements.
        groups: ``groups`` as given to :func:`explain`.
        names: The features that ``expand`` gives.
        at: The stage, for the errors.

    Returns:
        A tuple (rerun, groups): whether the column level's features differ
        from ``names``, and the ``groups`` of its run; no run when
        ``groups`` splits a source column's parts, which leaves the column
        level no features.
    """
    found = _granularity.column_features(described, groups, at)
    if found is None:
        return False, None
    _, column_groups = _granularity.as_columns(described, groups)
    return found[0] != names, column_groups


def explain_context(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    X: Any,
    y: npt.ArrayLike,
    X_context: Any,
    y_context: npt.ArrayLike,
    *,
    metric: str | Sequence[str] = "cde_loss",
    method: str = "gradient",
    y_grid: grid_lib.Grid | npt.ArrayLike | None = None,
    baseline: npt.ArrayLike | None = None,
    rows: int | npt.ArrayLike | None = None,
    random_state: int | None = None,
    at: str | None = None,
    through_encoders: bool | None = None,
    exact: bool | None = None,
) -> ContextExplanation:
    """Attributes each row's predicted distribution to the context rows.

    ``"gradient"`` gives context row ``r`` gradient times input in its
    features, summed over them: the derivative of an explained row's
    metric in each feature of ``r``, times that feature's offset from
    the baseline. It runs the model's differentiable forward pass once for
    each batch of 64 rows, and one backward pass through it for each
    metric of each row, ``n_metrics * n_rows`` in all, each about as costly
    as the forward pass; it also predicts the rows once, all together,
    to check that ``X_context`` is the model's context. The autograd graph
    holds the context and one batch of rows, and ``values`` holds
    ``8 * n_metrics * n_rows * n_context`` bytes.
    On a model that ranks each value among the context's values, as
    TabPFN v3.5 does, the gradient goes through the exact ranks, whose
    gradient is zero, and misses what they carry; it warns so.

    ``"loo"`` (leave one out) gives context row ``r`` the metric of a
    model fitted on the whole context minus that of one fitted without
    ``r``: ``n_context_rows_explained + 1`` fits, each of which serves all
    the explained rows. On a :class:`~lazy.pipeline.LazyPipeline`, by
    default (``exact=False``), the fitted steps stay as they are: the
    context and the rows go through them once, and each fit is a clone of
    the model at the end alone, on the steps' output without ``r``, which
    for an in-context model only stores the context. ``model`` must then
    be fitted on ``X_context``, the rows of ``context_rows_`` behind a
    kept trained network, and the values leave out how the steps
    depend on ``r``. ``exact=True`` fits a clone of the whole pipeline,
    its steps included, each time.
    A model that bags its context rows (``bag_size``) draws other bags
    without ``r``, so its values hold that redraw as well as ``r``'s own
    effect; fit it without bagging to measure ``r`` alone.

    Args:
        model: An estimator with ``fit`` and ``predict_distribution``.
            ``"gradient"`` needs it fitted on ``X_context`` and
            ``y_context`` with a differentiable forward pass, as
            :func:`explain`'s gradient methods do. A transform or a clip
            that lazy fitted on the context is held fixed, so the values
            leave out how it depends on each context row. ``"loo"`` fits
            clones of it and leaves it as it is.
        X: The rows to explain, shape (n_rows, n_columns), in any form the
            models take. They should not be rows of the context.
        y: Their true targets (finite numbers for regression; class labels
            for classifiers), shape (n_rows,).
        X_context: The context, shape (n_context, n_columns), with the
            columns of ``X``.
        y_context: Its true targets, shape (n_context,).
        metric: What to attribute, as :func:`explain` takes it.
        method: One of :data:`CONTEXT_METHODS`.
        y_grid: The grid on which continuous density scores are computed;
            ``None`` for :func:`lazy.base.default_grid` over the targets of
            the rows and of the context. Must be ``None`` for classifiers.
        baseline: For ``"gradient"``, the finite row from which each context
            row's offset is measured, shape (n_columns,); ``None`` for the
            mean of ``X_context``, or the item of no content that an
            encoder gives, as :func:`explain` says.
        rows: For ``"loo"``, the context rows to explain: a number of them,
            drawn without replacement, or their distinct positions in
            ``X_context``, shape (n_context_rows_explained,). ``None`` for
            every row.
        random_state: For ``"loo"``, the seed of the rows that an integer
            ``rows`` draws; ``None`` for 0.
        at: For ``"gradient"``, the stage (:func:`stages`) in whose
            columns each context row's gradient is taken, as
            :func:`explain` takes it; ``None`` for as far back as the
            gradient reaches.
        through_encoders: For ``"gradient"``, whether the gradient goes
            through the encoders of a ``Tabularizer`` to the context's
            items, which encodes the whole context on the autograd graph
            once per batch; ``None`` or ``False`` stops at the encoders'
            outputs.
        exact: For ``"loo"``: ``True`` to refit the whole model without
            each row, ``False`` to refit only the model at the end of a
            fitted pipeline behind its steps, as described above. ``None``
            is ``False`` on a fitted pipeline at the input, and ``True``
            on a model with no steps, an unfitted pipeline, or an ensemble
            whose members are pipelines with steps, where ``False`` is
            refused.

    Returns:
        The attributions.

    Raises:
        ValueError: If an argument is not as described above, an option is
            given to the method that does not use it, ``at`` is not one of
            the model's stages, the model of ``"gradient"`` has no
            differentiable forward pass, ``exact=False`` is given where
            only the whole model refits, or the fitted pipeline of
            ``exact=False`` was not fitted on ``X_context``.
        sklearn.exceptions.NotFittedError: If ``method`` is ``"gradient"``
            and ``model`` is not fitted.
    """
    classifies = _is_classification_run(
        model, y, y_context, uses_fitted=method == "gradient"
    )
    metric_names = _check_class_metric_syntax(metric) if classifies else None
    attributed = () if classifies else _check_metric(metric)
    if method not in CONTEXT_METHODS:
        raise ValueError(f"method must be one of {CONTEXT_METHODS}: {method=}")
    _check_options(
        method,
        baseline=baseline,
        rows=rows,
        random_state=random_state,
        at=at,
        through_encoders=through_encoders,
        exact=exact,
    )
    if classifies:
        if y_grid is not None:
            raise ValueError(
                f"a classifier answers on its classes, not on a grid: {y_grid=}"
            )
    exact = _check_exact(exact, method, model, None)
    frozen = exact is False
    baseline = _check_baseline(baseline)
    labels = _Labels(_index(X_context), _index(X))
    X, named = _frame(X)
    if X.empty:
        raise ValueError("X has no rows to explain")
    context, context_targets = _context(
        X_context, y_context, X, classifies=classifies
    )
    classes: npt.NDArray[Any] | None = None
    checked_y: Any
    if classifies:
        classes = np.asarray(context_targets.categories)
        checked_y = _check_class_targets(y, len(X), classes)
        attributed = _resolve_class_metrics(
            typing.cast(tuple[str, ...], metric_names),
            classes,
            bool(context_targets.ordered),
        )
        grid: grid_lib.Grid | None = None
    else:
        y_numeric = _inputs.check_target(y, len(X))
        checked_y = y_numeric
        grid = _grid(y_grid, None, y_numeric, context_targets)
    # Read before the frozen path replaces the model by its last step.
    modalities = _modalities_of(model)
    n_members = _n_members(model)
    if method == "gradient":
        chosen = np.arange(len(context))
        values, full = _context_gradients(
            model,
            context,
            context_targets,
            X,
            checked_y,
            named,
            labels,
            grid,
            attributed,
            baseline,
            at,
            bool(through_encoders),
            classes=classes,
        )
    else:
        chosen = _context_rows(
            rows, len(context), np.random.default_rng(random_state or 0)
        )
        queries = X
        if frozen:
            (context, queries), named = _through_steps(
                model, [context, X], named, labels
            )
            model = _paths._flattened(model)[1]  # noqa: SLF001 - one reading of a pipeline's steps.
        values, full = _leave_one_out(
            model,
            context,
            context_targets,
            queries,
            checked_y,
            named,
            labels,
            grid,
            attributed,
            chosen,
            check=frozen,
            classes=classes,
        )
    return ContextExplanation(
        method,
        attributed,
        values,
        chosen,
        full,
        exact=exact,
        y_context=context_targets,
        y=checked_y,
        modalities=modalities,
        n_members=n_members,
        grid=grid,
    )


@dataclasses.dataclass(frozen=True)
class Buildup:
    """How one row's predicted distribution builds up, from :func:`buildup`.

    Attributes:
        features_added: The features each step adds, first to last; empty
            for the first step.
        grid: The grid of continuous densities and scores, or ``None`` for a
            classifier.
        densities: For regression, the row's predicted density after each
            step on ``grid`` (shape ``(n_steps, n_bins)``); for a
            classifier, the class probabilities in the order of ``classes``
            (shape ``(n_steps, n_classes)``).
        metrics: The metrics of ``scores``, as :func:`explain` takes them.
        scores: Each metric of the row's predicted distribution after each
            step, shape (n_metrics, n_steps), in each metric's units: minus
            a score, so that higher is better, as :class:`Explanation`
            gives them.
        y: The row's true target (float or class label).
        row: The row's position in the ``X`` given.
        exact: Whether each step refitted the whole model (``True``) or
            only the model at the end of a pipeline, behind its fitted
            steps (``False``).
        stage: The stage whose columns are the features, as
            :attr:`Explanation.stage`; ``None`` for the input.
        feature_names: Every feature, in the order of the stage's columns.
        levels: The granularity of each feature of ``feature_names``, as
            :attr:`Explanation.levels`.
        sources: The source column of each feature of ``feature_names``,
            as :attr:`Explanation.sources`.
        n_members: For a :class:`~lazy.models.ensemble.LazyEnsembleModel`,
            its number of members; ``None`` for any other model.
        order_by: How the features were ordered: ``"population"`` or
            ``"row"``, as :func:`buildup`'s ``order`` names the rankings;
            ``None`` for an order given as a list.
        classes: Class labels in probability column order, shape
            ``(n_classes,)``, or ``None`` for regression.
    """

    features_added: tuple[tuple[str, ...], ...]
    grid: grid_lib.Grid | None
    densities: _typing.FloatArray
    metrics: tuple[Metric, ...]
    scores: _typing.FloatArray
    y: Any
    row: int
    exact: bool
    stage: str | None
    feature_names: tuple[str, ...]
    levels: tuple[str, ...]
    sources: tuple[str, ...]
    n_members: int | None
    order_by: str | None
    classes: npt.NDArray[Any] | None = None

    @property
    def steps(self) -> tuple[str, ...]:
        """The label of each step, from ``features_added``.

        ``"no features"``, then ``"+ <feature>"`` for each feature added
        alone, then ``"+ <k> others"`` for the features added together
        last.
        """
        return tuple(
            "no features"
            if not added
            else f"+ {added[0]}"
            if len(added) == 1
            else f"+ {len(added)} others"
            for added in self.features_added
        )

    def plot(
        self, metric: str | Sequence[str] | None = None, **options: Any
    ) -> plotting.BuildupPlot:
        """Draws the build-up as ridges, beside a panel of changes per metric.

        Args:
            metric: The name of one of ``metrics``, or a list of them, one
                panel each; ``None`` for every metric.
            **options: The other arguments of
                :func:`lazy.plotting.plot_buildup`.

        Returns:
            The figure, its axes, the numbers drawn and a caption.
        """
        # Matplotlib is slow to import, and ``import lazy`` leaves it out.
        from lazy import plotting  # noqa: PLC0415 - see above.

        return plotting.plot_buildup(self, metric, **options)


def buildup(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    X: Any,
    y: npt.ArrayLike,
    X_context: Any,
    y_context: npt.ArrayLike,
    *,
    row: int,
    order: Sequence[str] | str = "population",
    explanation: Explanation | None = None,
    max_features: int | None = None,
    groups: Mapping[str, Sequence[str]] | None = None,
    expand: Mapping[str, Any] | None = None,
    at: str | None = None,
    exact: bool | None = None,
    y_grid: grid_lib.Grid | npt.ArrayLike | None = None,
    metric: str | Sequence[str] = "cde_loss",
    random_state: int = 0,
) -> Buildup:
    """How one row's predicted distribution changes as features are added.

    The features are those of :func:`explain` with the same ``at``,
    ``expand`` and ``groups``. Each step adds the next features of
    ``order`` and predicts the row from the features added so far,
    removing the others as :func:`explain`'s ``"shapley"`` does: a clone
    of the model refits on the present features' columns, behind the
    pipeline's fitted steps with ``exact=False``, and the whole rest of
    the model refits at a stage other than the input. The first step has
    no feature and predicts from :func:`explain`'s column of noise, drawn
    from ``random_state`` as :func:`explain` draws it: the model's
    estimate of the target's marginal distribution, whose scores are the
    ``base_values`` of ``explain(method="shapley")`` for the row. The last
    step has every feature.

    A step's change in a score is the marginal contribution of its
    features given those of the steps before it, which depends on the
    order: it is a feature's attribution only for a method that adds the
    features in one fixed order.

    It costs one fit of the model, or of the model at the end of the
    pipeline with ``exact=False``, and one prediction of the row per step:
    at most ``max_features + 2`` steps, or the number of features plus
    one. Without ``explanation``, a ranking costs the fits of
    ``explain(method="loco")`` besides: one per feature, plus one, each
    predicting every row of ``X``, for ``order="population"``; one per
    feature, each predicting the row alone, for ``"row"``, whose whole
    coalition is the last step's.

    Args:
        model: A model; fitted on ``X_context`` and ``y_context`` when
            ``exact=False`` on a pipeline.
        X: Rows, shape (n, n_columns), as the model takes them.
        y: Their true targets, shape (n,).
        X_context: The context, shape (n_context, n_columns).
        y_context: Its targets, shape (n_context,).
        row: The position of the row to build up, in ``X``.
        order: The features to add, first to last, a list of their
            names; or how to rank them by the explanation's attributions to
            its first metric, by absolute value from the largest:
            ``"population"``, by their mean over the explained rows, as
            :func:`~lazy.plotting.plot_importance` ranks them, so that
            every row adds the features in one order; or ``"row"``, by the
            row's own, for which only the row is explained. Features left
            out of a list are added in the last step.
        explanation: An :class:`Explanation` of ``X`` by the same model,
            with the same features, whose attributions rank the features
            when ``order`` is ``"population"`` or ``"row"``. ``None`` for
            :func:`explain` by ``"loco"``, with the same features, metrics
            and ``exact``: of every row of ``X`` for ``"population"``, and
            of the row alone for ``"row"``.
        max_features: The number of features of the order to add one at a
            time, a positive integer; the rest are added together in one
            last step, labelled ``"+ <k> others"``. ``None`` for every
            feature alone.
        groups: As :func:`explain` takes it.
        expand: As :func:`explain` takes it.
        at: As :func:`explain` takes it.
        exact: As :func:`explain` takes it for ``"shapley"``.
        y_grid: The grid of the densities and the scores; ``None`` for the
            fitted model's grid (must be ``None`` for classifiers).
        metric: A name of :data:`METRICS` (or :data:`CLASS_METRICS` and
            :data:`CLASS_PREDICTIONS` for classifiers), or a list of
            distinct names.
        random_state: The seed of the column of noise of the first step.

    Returns:
        The steps' labels, densities and scores.

    Raises:
        ValueError: If ``row`` is not a position in ``X``, ``order`` names
            an unknown feature or one twice, ``explanation`` has other
            features, stage or rows, ``max_features`` is not positive, or
            as :func:`explain` raises for its other arguments.
        TypeError: If ``row`` or ``max_features`` is not an integer.
        sklearn.exceptions.NotFittedError: If ``exact=False`` on a pipeline
            that is not fitted.
    """
    classifies = _is_classification_run(model, y, y_context)
    metric_spec: tuple[str, ...] | tuple[Metric, ...] = (
        _check_class_metric_syntax(metric)
        if classifies
        else _check_metric(metric)
    )
    _check_method("shapley", X_context, y_context)
    if max_features is not None:
        validation.check_scalar(
            max_features, "max_features", numbers.Integral, min_val=1
        )
    if classifies:
        if y_grid is not None:
            raise ValueError(
                f"a classifier answers on its classes, not on a grid: {y_grid=}"
            )
        y_context = _class_categorical_if_numeric(y_context)
    prepared = _prepare(
        model, X, X_context, y_context, "shapley", expand, at, exact
    )
    if prepared.X.empty:
        raise ValueError("X has no rows to explain")
    run = _checked_run(
        prepared,
        model,
        "shapley",
        metric_spec,
        y,
        prepared.y_context,
        y_grid,
        classifies=classifies,
    )
    targets: Any = run.y
    attributed = run.attributed
    grid = run.grid
    classes = run.classes
    validation.check_scalar(
        row, "row", numbers.Integral, min_val=0, max_val=len(prepared.X) - 1
    )
    context = typing.cast(tuple[pd.DataFrame, Any], run.context)
    rows = np.array([int(row)])
    # The row alone, at its own index, which seeds its noise as explain's.
    _, names, levels, origins, distribution_of = _removal(
        dataclasses.replace(prepared, X=prepared.X.iloc[rows]),
        *context,
        groups,
        random_state,
        "buildup",
    )
    # The last step and a ranking of the row's own share the whole
    # coalition's fit.
    whole: list[Any] = []

    def of_row(coalition: npt.NDArray[np.bool_]) -> Any:
        """The row's distribution, for one coalition."""
        if not coalition.all():
            return distribution_of(coalition)
        if not whole:
            whole.append(distribution_of(coalition))
        return whole[0]

    order_by = order if isinstance(order, str) and order in _RANKINGS else None
    # The row's own ranking needs only the row explained.
    one_row = order_by == "row" and explanation is None
    if order_by is not None and explanation is None:
        # The ranking of explain(method="loco") with the same features.
        _warn_of_fits("loco", len(names), None)
        ranked_of: _DistributionFunction = of_row
        if not one_row:
            *_, ranked_of = _removal(
                prepared, *context, groups, random_state, "buildup"
            )
        values, full = _loco(
            _value_function(
                ranked_of,
                targets[rows] if one_row else targets,
                grid,
                attributed,
                classes=classes,
            ),
            len(names),
        )
        explanation = Explanation(
            "loco", attributed, names, values, full, None, prepared.at
        )
    order = _buildup_order(
        order,
        order_by,
        explanation,
        names,
        prepared.at,
        0 if one_row else int(row),
        1 if one_row else len(prepared.X),
    )
    alone = order if max_features is None else order[:max_features]
    rest = tuple(name for name in names if name not in alone)
    added = [(), *((name,) for name in alone), *([rest] if rest else [])]
    present = np.zeros(len(names), dtype=bool)
    densities, scores = [], []
    for features in added:
        present[[names.index(name) for name in features]] = True
        distribution = of_row(present)
        if isinstance(distribution, distributions.CategoricalDistribution):
            target_classes = typing.cast(npt.NDArray[Any], classes)
            densities.append(
                _align_class_probabilities(distribution, target_classes)[0]
            )
        else:
            densities.append(
                distribution.on_grid(typing.cast(grid_lib.Grid, grid))[0]
            )
        scores.append(
            np.stack(
                _distribution_metrics(
                    distribution,
                    targets[rows],
                    grid,
                    attributed,
                    classes=classes,
                )
            )[:, 0]
        )
    row_target: Any = (
        np.asarray(targets)[int(row)]
        if classifies
        else float(targets[int(row)])
    )
    return Buildup(
        tuple(added),
        grid,
        np.stack(densities),
        attributed,
        np.stack(scores, axis=1),
        row_target,
        int(row),
        bool(prepared.exact),
        prepared.at,
        names,
        levels,
        origins,
        _n_members(model),
        order_by,
        classes,
    )


_RANKINGS = ("population", "row")
"""The rankings that :func:`buildup`'s ``order`` may name."""


def _buildup_order(
    order: Sequence[str] | str,
    order_by: str | None,
    explanation: Explanation | None,
    names: tuple[str, ...],
    at: str | None,
    row: int,
    n_rows: int,
) -> tuple[str, ...]:
    """The order of :func:`buildup`, checked or taken from an explanation.

    Args:
        order: ``order`` as given.
        order_by: The ranking ``order`` names; ``None`` for a list.
        explanation: The explanation whose attributions rank the features
            when ``order`` names a ranking.
        names: The features.
        at: The checked stage, ``None`` for the input.
        row: The row's position among the explanation's rows.
        n_rows: The number of rows the explanation must have.

    Returns:
        The features to add, first to last.

    Raises:
        ValueError: If ``order`` names an unknown feature or one twice, or
            ``explanation`` has other features, stage or number of rows.
    """
    if order_by is None:
        if explanation is not None:
            raise ValueError(
                "explanation ranks the features only for order='population'"
                f" or 'row'; with a list of names it is not used: {order=}"
            )
        order = (order,) if isinstance(order, str) else tuple(order)
        unknown = [name for name in order if name not in names]
        if unknown or len(set(order)) < len(order):
            raise ValueError(
                f"order must name features of {list(names)}, each once:"
                f" {order=}"
            )
        return order
    explanation = typing.cast(Explanation, explanation)
    if (
        explanation.feature_names != names
        or explanation.stage != at
        or explanation.values.shape[1] != n_rows
    ):
        raise ValueError(
            "explanation must explain the rows of X with the features of"
            f" buildup, {list(names)} at {at or 'the input'}: it has"
            f" {list(explanation.feature_names)} at"
            f" {explanation.stage or 'the input'}, for"
            f" {explanation.values.shape[1]} rows; pass the same at,"
            " expand and groups"
        )
    # The bar plot's ranking: the first metric's mean, or the row's own
    # attribution, by its size.
    values = explanation.values[0]
    size = np.abs(
        values.mean(axis=0) if order_by == "population" else values[row]
    )
    ranking = np.argsort(-size, kind="stable")
    return tuple(names[index] for index in ranking)


def stages(model: Any) -> tuple[str, ...]:
    """The stages at which :func:`explain` can attribute, for its ``at``.

    A stage is a table whose columns can be the features:

    * ``"input"``: the raw input, ``X`` itself, of every model;
    * the name of a step of a :class:`~lazy.pipeline.LazyPipeline` before
      its model, the user's own steps included: the step's output. A
      step of a pipeline at the end of a pipeline is
      ``<pipeline>__<step>``;
    * ``<step>[<column>]``, as ``"tabularizer['poster']"``, for each
      column of items of a :class:`~lazy.encoders.Tabularizer`: the
      Tabularizer's input with the column's embedding, before any
      reduction, in place of its items;
    * ``<step>[*]``, as ``"tabularizer[*]"``: the Tabularizer's input with
      every column of items at its embedding, right after the encoders,
      and the tabular columns raw. The Tabularizer's own step,
      ``"tabularizer"``, is its output, reduced by its fixed or its
      trained reducer.

    A :class:`~lazy.models.ensemble.LazyEnsembleModel` has the input, and
    the stages that all its members have and up to which they are alike:
    each step before the stage has the same class and parameters, and so
    does the stage's own step, or, at an embedding, the encoder and the
    augmentations of each column it holds. Seeds, batch sizes, caches and
    devices are not compared, so seeded copies of one pipeline are alike.

    Args:
        model: A backend, ``LazyModel``, ``LazyPipeline`` or
            ``LazyEnsembleModel``, fitted or not.

    Returns:
        The stages, from the input to the last step before the model, a
        Tabularizer's embeddings before its output.
    """
    return _paths.stages(model)


def groups_by(  # noqa: GS030 - scikit-learn's X.
    model: Any, X: Any, *, by: str = "modality"
) -> dict[str, list[str]]:
    """The source columns of each modality, or encoder, as ``groups``.

    The groups are those that :func:`explain` takes as ``groups``. Every
    column that is not a column of items of a
    :class:`~lazy.encoders.Tabularizer` of the model is ``"tabular"``.
    A column of items is grouped by:

    * ``by="modality"``: its encoder's modality, such as ``"image"``,
      ``"text"`` or ``"time"``; an ensemble's first member names them.
    * ``by="encoder"``: its encoder, the same class with the same
      parameters, named by the encoder's modality, class and the
      parameters that set what it computes: the network of a pretrained
      encoder, then those not at their defaults, such as
      ``"text: Pretrained(bge-small-en-v1.5)"`` or ``"image: Statistics"``.
      The members of an ensemble, the Tabularizers before it included,
      must read each column with the same encoder, batch sizes, caches,
      devices and seeds aside.

    Each group is then one feature, at any stage whose features are the
    source columns.

    Args:
        model: A backend, ``LazyModel``, ``LazyPipeline`` or
            ``LazyEnsembleModel``, or a pipeline that ends in one, fitted
            or not.
        X: A table with the model's input columns, such as the rows to
            explain.
        by: ``"modality"`` or ``"encoder"``.

    Returns:
        ``{group: source columns}``, the groups in the order of their
        first column, each holding at least one column.

    Raises:
        ValueError: If ``by`` is neither ``"modality"`` nor
            ``"encoder"``, or, with ``by="encoder"``, if two members of an
            ensemble read a column with different encoders.
    """
    if by == "modality":
        return _grouped(X, _modalities_of(model))
    if by != "encoder":
        raise ValueError(f"by must be 'modality' or 'encoder': {by=}")
    members = [
        (name, _new_encoders(tabs))
        for name, tabs in _member_tabularizers(model)
    ]
    (first, encoder_of), *others = members
    for name, other in others:
        for column in dict.fromkeys([*encoder_of, *other]):
            one, another = encoder_of.get(column), other.get(column)
            if _granularity.structure(one) != _granularity.structure(another):
                raise ValueError(
                    f"members {first!r} and {name!r} read column {column!r}"
                    f" with different encoders, {_label(one)} and"
                    f" {_label(another)}, so it has no one encoder; use"
                    " by='modality'"
                )
    # Columns are grouped by what their encoder computes; the label names
    # each group, made unique where two encoders print alike.
    kinds: list[tuple[Any, str]] = []
    group_of = {}
    for column, one in encoder_of.items():
        kind = _granularity.structure(one)
        found = next((name for known, name in kinds if known == kind), None)
        if found is None:
            found = label = _label(one)
            taken = {name for _, name in kinds}
            for k in itertools.count(2):
                if found not in taken:
                    break
                found = f"{label} #{k}"
            kinds.append((kind, found))
        group_of[column] = found
    return _grouped(X, group_of)


def _members(model: Any, name: str = "") -> list[tuple[str, Any]]:
    """The models of an ensemble, nested ensembles opened, or the model.

    Args:
        model: A model, or a ``LazyEnsembleModel``.
        name: The model's name.

    Returns:
        Each member that is no ensemble, as fit makes them, by its name
        in the innermost ensemble; for a model that is no ensemble, the
        model, named ``name``.
    """
    if not isinstance(model, ensemble.LazyEnsembleModel):
        return [(name, model)]
    found = []
    for inner, member in _paths._members(model):  # noqa: SLF001 - the members as fit makes them.
        found += _members(member, inner)
    return found


def _new_encoders(tabs: list[tabularizer_lib.Tabularizer]) -> dict[str, Any]:
    """``{column: encoder}``, unfitted, of each column of items of some."""
    encoder_of = {}
    for tab in tabs:
        for column, encoder in _reading.new_encoders(tab).items():
            encoder_of[str(column)] = encoder
    return encoder_of


def _tabularizers(model: Any) -> list[tabularizer_lib.Tabularizer]:
    """Each ``Tabularizer`` of a model that is no ensemble, in order.

    Args:
        model: A backend, ``LazyModel`` or ``LazyPipeline``.

    Returns:
        The Tabularizers among the steps of a pipeline; none for any other
        model.
    """
    if not isinstance(model, pipeline.LazyPipeline):
        return []
    return [
        step
        for _, step in _paths._flattened(model)[0]  # noqa: SLF001 - one reading of a pipeline's steps.
        if isinstance(step, tabularizer_lib.Tabularizer)
    ]


def _member_tabularizers(
    model: Any,
) -> list[tuple[str, list[tabularizer_lib.Tabularizer]]]:
    """The Tabularizers that each member of an ensemble reads through.

    Args:
        model: As :func:`_item_encoders` takes it.

    Returns:
        For each member of the ensemble at the model's end, nested
        ensembles opened, its name and the Tabularizers before the
        ensemble and in it, in order; for a model with no ensemble, one
        entry for the model itself.
    """
    end = (
        _paths._flattened(model)[1]  # noqa: SLF001 - one reading of a pipeline's steps.
        if isinstance(model, pipeline.LazyPipeline)
        else model
    )
    before = _tabularizers(model)
    return [
        (name, before + _tabularizers(member)) for name, member in _members(end)
    ]


def _item_tabularizers(model: Any) -> list[tabularizer_lib.Tabularizer]:
    """Each ``Tabularizer`` of any model, an ensemble's first member's too.

    Args:
        model: As :func:`_item_encoders` takes it.

    Returns:
        The Tabularizers before the ensemble and in its first member.
    """
    return _member_tabularizers(model)[0][1]


def _item_encoders(model: Any) -> dict[str, Any]:
    """The encoder of each column of items of any model.

    Args:
        model: A backend, ``LazyModel``, ``LazyPipeline`` or
            ``LazyEnsembleModel``, or a pipeline that ends in one; an
            ensemble's first member stands for its members.

    Returns:
        ``{column: encoder}``, unfitted, for each column of items of each
        ``Tabularizer`` before the ensemble and in its first member; empty
        for none.
    """
    return _new_encoders(_item_tabularizers(model))


def _modalities_of(model: Any) -> dict[str, str]:
    """The modality of each column of items of a model.

    Args:
        model: A model, as :func:`_item_encoders` takes it.

    Returns:
        ``{column: modality}``, such as ``"image"``, for each column of
        items of each ``Tabularizer`` of the model, as a fitted one
        records it (``modalities_``); empty for none.
    """
    found: dict[str, str] = {}
    for tab in _item_tabularizers(model):
        modalities = getattr(tab, "modalities_", None)
        if modalities is None:
            modalities = {
                column: encoder.modality
                for column, encoder in _reading.new_encoders(tab).items()
            }
        found |= {str(column): one for column, one in modalities.items()}
    return found


def _crops_of(
    model: Any, explanation: Explanation
) -> dict[str, _typing.Crop] | None:
    """The window of each attributed column of images that its encoders read.

    Args:
        model: A model, as :func:`_item_encoders` takes it.
        explanation: Its explanation, whose ``item_values`` and
            ``element_grids`` give the shapes of the items.

    Returns:
        ``{column: crop}`` as :attr:`Explanation.crops` holds it; ``None``
        for none.
    """
    shapes = {
        source: grid[0]
        for source, grid in (explanation.element_grids or {}).items()
    }
    for source, held in (explanation.item_values or {}).items():
        shapes.setdefault(source, held.shape[2:])
    if not shapes:
        return None
    # Each column's crop by each Tabularizer that reads it, in any member;
    # the Tabularizers before an ensemble are listed for every member.
    crops: dict[str, list[_typing.Crop | None]] = {}
    seen: set[int] = set()
    for _, tabs in _member_tabularizers(model):
        for tab in tabs:
            if id(tab) in seen:
                continue
            seen.add(id(tab))
            named = [name for name in tab.columns if str(name) in shapes]
            for name, (augmentations, encoder) in _reading.new_steps(
                tab, named
            ).items():
                # The fitted encoder, if any, knows the kind of its items.
                encoder = getattr(tab, "encoders_", {}).get(name, encoder)
                # An augmentation that moves the elements, or that does not
                # say how a gradient passes it, moves the window; a block of
                # statistics reads every element.
                moved = any(
                    getattr(step, "gradient_kind", None)
                    not in ("differentiable", "mask")
                    for step in augmentations
                ) or (
                    name in tab.statistics_
                    if hasattr(tab, "statistics_")
                    else tab._statistics_of(name, encoder) is not None  # noqa: SLF001 - the Tabularizer's reading of its columns.
                )
                crops.setdefault(str(name), []).append(
                    None if moved else encoder._crop(shapes[str(name)])  # noqa: SLF001 - the encoders' contract.
                )
    found = {}
    for column, each in crops.items():
        windows = [crop for crop in each if crop is not None]
        if len(windows) == len(each):
            found[column] = (
                (min(c[0][0] for c in windows), max(c[0][1] for c in windows)),
                (min(c[1][0] for c in windows), max(c[1][1] for c in windows)),
            )
    return found or None


def _label(encoder: Any) -> str:
    """An encoder's modality, class and the parameters that identify it.

    Args:
        encoder: An encoder, or ``None`` for a tabular column.

    Returns:
        ``"<modality>: <class>(<value>, <name>=<value>, ...)"``, the
        values of the parameters in the encoder's ``_LABEL_LEAD``, such as
        the network of a pretrained encoder, then each parameter that
        :func:`lazy._granularity.structure` keeps and that is not at its
        default; ``"tabular"`` for ``None``.
    """
    if encoder is None:
        return "tabular"
    params = encoder.get_params(deep=False)
    defaults = inspect.signature(type(encoder)).parameters
    leads = getattr(encoder, "_LABEL_LEAD", ())
    parts = [str(params[key]) for key in leads]
    parts += [
        f"{key}={_shown(params[key])}"
        for key in _granularity.structure(encoder)[1]
        if key not in leads
        and _granularity.structure(params[key])
        != _granularity.structure(defaults[key].default)
    ]
    shown = f"({', '.join(parts)})" if parts else ""
    return f"{encoder.modality}: {type(encoder).__name__}{shown}"


def _shown(value: Any) -> str:
    """A parameter as a label shows it.

    A function or a class by its name, a torch module by its class's name,
    and anything else by its ``repr``.
    """
    if inspect.isroutine(value) or inspect.isclass(value):
        return value.__qualname__
    if hasattr(value, "state_dict") and hasattr(value, "forward"):
        return type(value).__name__
    return repr(value)


def _grouped(  # noqa: GS030 - scikit-learn's X.
    X: Any, group_of: Mapping[str, str]
) -> dict[str, list[str]]:
    """The columns of ``X`` by group, ``"tabular"`` for a column of none.

    Args:
        X: A table.
        group_of: The group of each column of items.

    Returns:
        ``{group: columns}``, the groups in the order of their first
        column.
    """
    groups: dict[str, list[str]] = {}
    raw, _ = _inputs.to_frame(X)
    for column, name in zip(raw.columns, _frame(X)[0].columns, strict=True):
        group = group_of.get(str(column), "tabular")
        groups.setdefault(group, []).append(name)
    return groups


def _open_elements(  # noqa: GS030 - scikit-learn's X.
    model: Any,
    X: pd.DataFrame,
    X_context: pd.DataFrame | None,
    described: list[_granularity.Described],
    expansions: Mapping[str, Any],
    at: str | None,
) -> tuple[Any, pd.DataFrame, Any, list[Any]]:
    """Opens the columns of items that ``expand`` asks into their elements.

    Each such column of the stage's table gives way to a column per
    element of its items, and the model gets a first step that puts the
    items back together (:class:`lazy._granularity.Assembled`), filling a
    left-out element with its mean over the context's items, or over the
    rows' without a context.

    Args:
        model: What predicts from the stage.
        X: The rows at the stage, shape (n, n_columns).
        X_context: The context at the stage, or ``None``.
        described: The stage's columns, described.
        expansions: The checked ``expand``.
        at: The stage, or ``None`` for the input.

    Returns:
        A tuple (model, X, X_context, described): the model behind its
        steps, the tables with the elements' columns, and their
        descriptions.

    Raises:
        ValueError: If a column's items have no fixed elements.
    """
    where = "at the input" if at is None else f"at={at!r}"
    steps = []
    described = list(described)
    for position in reversed(range(len(described))):
        one = described[position]
        expansion = expansions.get(one.source)
        column = X.columns[position]
        if (
            expansion is None
            or expansion.how != "elements"
            or pd.api.types.is_numeric_dtype(X[column])
        ):
            continue
        tables = [X] if X_context is None else [X, X_context]
        shape = _granularity.item_shape(
            [table[column] for table in tables], one.source, where
        )
        features, feature_of, grid = _granularity.element_features(
            one.source, shape, expansion.patch
        )
        names, _, _ = _granularity.element_features(str(column), shape, None)
        items = [_flattened(table[column]) for table in tables]
        flat = [array.astype(np.float64) for array in items]
        steps.append(
            _granularity.Assembled(
                column,
                names,
                shape,
                flat[-1].mean(axis=0),
                list(X.columns[:position]),
                np.result_type(*items),
            )
        )
        X = _inputs.spread(X, position, names, flat[0])
        if X_context is not None:
            X_context = _inputs.spread(X_context, position, names, flat[-1])
        described[position : position + 1] = [
            _granularity.Described(features[k], one.source, "elements", grid)
            for k in feature_of
        ]
    if not steps:
        return model, X, X_context, described
    assembled = [
        (f"elements{index}", step if X_context is not None else step.fit())
        for index, step in enumerate(reversed(steps))
    ]
    return (
        pipeline.LazyPipeline([*assembled, ("model", model)]),
        X,
        X_context,
        described,
    )


def _flattened(items: pd.Series) -> npt.NDArray[Any]:
    """Each item's elements in C order, shape (n_items, n_elements).

    The array has the type that holds every item's values.
    """
    return np.stack([np.asarray(item).ravel() for item in items])


def _warn_of_fits(
    method: str, n_features: int, n_permutations: int | None
) -> None:
    """Warns when ``"shapley"`` or ``"loco"`` fits more than MANY_FITS times.

    Args:
        method: The removal method that refits.
        n_features: The features.
        n_permutations: ``n_permutations`` as given.
    """
    if method == "loco":
        fits = n_features + 1
    elif n_permutations is None and n_features <= EXACT_MAX_FEATURES:
        fits = 2**n_features
    else:
        sampled = n_permutations or DEFAULT_PERMUTATIONS
        fits = sampled * (n_features - 1) + 2
    if fits > MANY_FITS:
        _warnings.warn(
            f"method={method!r} fits the model up to {fits} times, for"
            f" {n_features} features; open fewer columns, or open them into"
            " larger patches, to fit it fewer times",
            _warnings.LazyWarning,
        )


def _context(  # noqa: GS030 - scikit-learn's X, y.
    X_context: Any,
    y_context: Any,
    X: pd.DataFrame,
    *,
    classifies: bool = False,
) -> tuple[pd.DataFrame, Any]:
    """The context, checked against the rows.

    Args:
        X_context: The context features, as given.
        y_context: Their targets, as given.
        X: The rows to explain, shape (n, n_columns).
        classifies: Whether to encode ``y_context`` as classes.

    Returns:
        A tuple (X_context, y_context): the context as a frame, shape
        (n_context, n_columns), and its targets, shape (n_context,).

    Raises:
        ValueError: If the targets are invalid, their number is not the
            context's, or the context has other columns than ``X``.
    """
    context, _ = _frame(X_context)
    targets: Any
    if classifies:
        if y_context is None:
            raise ValueError(
                "This estimator requires y_context to be passed, but "
                "y_context is None"
            )
        encoded = _inputs.encode_classes(y_context, len(context))
        targets = pd.Categorical.from_codes(
            encoded.codes,
            categories=pd.Index(encoded.classes),
            ordered=encoded.ordered,
        )
    else:
        targets = _inputs.check_target(
            y_context, len(context), names=("X_context", "y_context")
        )
    if not context.columns.equals(X.columns):
        raise ValueError(
            "X_context must have the columns of X:"
            f" {list(context.columns)} != {list(X.columns)}"
        )
    return context, targets


def _grid(
    y_grid: grid_lib.Grid | npt.ArrayLike | None,
    model: Any,
    *targets: _typing.FloatArray,
) -> grid_lib.Grid:
    """The grid on which the scores are computed.

    Args:
        y_grid: The grid as given, which wins if not ``None``.
        model: The model as given; its fitted grid, ``grid_`` of the model
            or of a pipeline's last step, is the default.
        *targets: Targets, each of shape (n,), whose range
            :func:`lazy.base.default_grid` covers when the model has no
            fitted grid.

    Returns:
        The grid.

    Raises:
        ValueError: If there is neither a grid nor a target to cover.
    """
    if y_grid is not None:
        return grid_lib.as_grid(y_grid)
    if isinstance(model, pipeline.LazyPipeline):
        model = _paths._flattened(model)[1]  # noqa: SLF001 - one reading of a pipeline's steps.
    fitted = getattr(model, "grid_", None)
    if isinstance(fitted, grid_lib.Grid):
        return fitted
    if not targets:
        raise ValueError(
            "y_grid is needed: the model has no fitted grid (grid_)"
        )
    both = np.concatenate(targets)
    return base.default_grid(float(both.min()), float(both.max()))


def _context_rows(
    rows: int | npt.ArrayLike | None, n_context: int, rng: np.random.Generator
) -> _typing.IntArray:
    """The positions of the context rows that ``"loo"`` explains.

    Args:
        rows: ``rows`` as given.
        n_context: The number of context rows.
        rng: The source of the rows that an integer draws.

    Returns:
        The positions, shape (n_context_rows_explained,): sorted when drawn,
        in the given order when given.

    Raises:
        ValueError: If a number of rows is not in [1, n_context], or the
            positions are not a non-empty 1-D array of distinct integers in
            [0, n_context).
    """
    if rows is None:
        return np.arange(n_context)
    if isinstance(rows, numbers.Integral):
        validation.check_scalar(
            rows, "rows", numbers.Integral, min_val=1, max_val=n_context
        )
        return np.sort(rng.choice(n_context, int(rows), replace=False))
    shape = np.shape(rows)
    if len(shape) != 1 or not shape[0]:
        raise ValueError(
            "rows must be a number of rows or a 1-D array of positions in"
            f" X_context, of at least one: got shape {shape}"
        )
    return _inputs.check_rows(rows, n_context, name="rows")


def _check_method(method: str, X_context: Any, y_context: Any) -> str:  # noqa: GS030 - scikit-learn's X, y.
    """The method to run, with ``"auto"`` resolved.

    Args:
        method: One of :data:`METHODS`, or ``"auto"``.
        X_context: The context features, or ``None``.
        y_context: The context targets, or ``None``.

    Returns:
        One of :data:`METHODS`.

    Raises:
        ValueError: If ``method`` is unknown, only one half of the context
            is given, or the method needs a context and there is none.
    """
    if (X_context is None) != (y_context is None):
        raise ValueError("X_context and y_context must be given together")
    if method == "auto":
        method = "permutation" if X_context is None else "loco"
    if method not in METHODS:
        raise ValueError(
            f"method must be 'auto' or one of {METHODS}: {method=}"
        )
    if method != "permutation" and X_context is None:
        raise ValueError(f"method={method!r} needs X_context and y_context")
    return method


def _check_options(method: str, **options: Any) -> None:
    """Refuses an option that ``method`` does not use.

    Args:
        method: One of :data:`METHODS` or :data:`CONTEXT_METHODS`.
        **options: The options of :func:`explain` or of
            :func:`explain_context`, as given.

    Raises:
        ValueError: If an option of another method is not ``None``.
    """
    used = {
        "shapley": ("n_permutations", "exact"),
        "loco": ("exact",),
        "permutation": ("n_repeats",),
        "gradient": ("baseline", "at", "through_encoders"),
        "integrated_gradients": ("n_steps", "baseline"),
        "loo": ("rows", "random_state", "exact"),
    }
    for name, value in options.items():
        if value is not None and name not in used.get(method, ()):
            raise ValueError(f"{name} does not apply to method={method!r}")


def _n_members(model: Any) -> int | None:
    """The members of the ensemble at the end of a model, as fit makes them.

    Args:
        model: The model as given to :func:`explain`.

    Returns:
        Their number; ``None`` if the model does not end in a
        :class:`~lazy.models.ensemble.LazyEnsembleModel`.
    """
    end = (
        _paths._flattened(model)[1]  # noqa: SLF001 - one reading of a pipeline's steps.
        if isinstance(model, pipeline.LazyPipeline)
        else model
    )
    if not isinstance(end, ensemble.LazyEnsembleModel):
        return None
    return len(_paths._members(end))  # noqa: SLF001 - the members as fit makes them.


def _check_exact(
    exact: bool | None, method: str, model: Any, at: str | None
) -> bool | None:
    """``exact`` as given to :func:`explain`, checked and resolved.

    Args:
        exact: ``exact`` as given.
        method: One of :data:`METHODS` or :data:`CONTEXT_METHODS`.
        model: The model as given.
        at: The checked stage, ``None`` for the input.

    Returns:
        ``None`` for a method that does not refit; else whether the whole
        model refits per coalition. ``None`` as given is ``False`` where
        a fitted pipeline's steps can stay as fitted, and ``True`` where
        they cannot (:func:`_whole_only`).

    Raises:
        ValueError: If ``exact`` is not a bool or ``None``, or is ``False``
            where only the whole model can refit.
    """
    if method not in _REMOVES:
        return None
    if not (exact is None or isinstance(exact, bool)):
        raise ValueError(f"exact must be True, False or None: {exact=}")
    if exact is True:
        return True
    where = _whole_only(model, at, _REMOVES[method])
    if where is None:
        return False
    if exact is False:
        raise ValueError(
            f"exact=False cannot be given {where}: only the whole model can"
            " refit there; pass exact=True or None"
        )
    return True


def _whole_only(model: Any, at: str | None, removes: str) -> str | None:
    """Why only the whole model can refit per coalition, if it can't.

    A fit that leaves out columns needs each step to keep each column on
    one source column, so that the steps' output columns of the left-out
    ones can be dropped; a fit that leaves out a row leaves every column,
    whatever the steps make of them.

    Args:
        model: The model as given to :func:`explain`.
        at: The checked stage, ``None`` for the input.
        removes: What each fit leaves out, ``"columns"`` or ``"rows"``.

    Returns:
        ``None`` if a model behind fitted steps can refit alone, else
        where the model is, as the error of :func:`_check_exact` says it.
    """
    if at is not None:
        return f"at={at!r}, after which the rest of the model refits"
    steps = _steps_of(model)
    end = (
        _paths._flattened(model)[1]  # noqa: SLF001 - one reading of a pipeline's steps.
        if isinstance(model, pipeline.LazyPipeline)
        else model
    )
    if isinstance(end, ensemble.LazyEnsembleModel) and any(
        _steps_of(member) is not None
        for _, member in _paths._members(end)  # noqa: SLF001 - the members as fit makes them.
    ):
        return "on an ensemble whose members are pipelines with steps"
    if steps is None:
        return "on a model with no steps"
    if removes == "columns" and not all(
        _granularity.keeps_sources(step) for step in steps
    ):
        return (
            "on a pipeline with a step that is not known to keep each"
            " column on one source column"
        )
    try:
        validation.check_is_fitted(model)
    except exceptions.NotFittedError:
        return "on a pipeline that is not fitted"
    return None


def _steps_of(model: Any) -> list[Any] | None:
    """The steps of a pipeline before its model; ``None`` if it has none."""
    if not isinstance(model, pipeline.LazyPipeline):
        return None
    steps = [step for _, step in _paths._flattened(model)[0]]  # noqa: SLF001 - one reading of a pipeline's steps.
    return steps or None


def _count(
    value: int | None, name: str, default: int, even: bool = False
) -> int:
    """A count option, such as ``n_repeats``, checked or defaulted.

    Args:
        value: The option as given; ``None`` for its default.
        name: The option's name, for the errors.
        default: Its default.
        even: Whether it must be even, as ``n_permutations`` must.

    Returns:
        The count.

    Raises:
        TypeError: If the value is not an integer.
        ValueError: If it is too small, or odd where it must be even.
    """
    if value is None:
        return default
    validation.check_scalar(value, name, numbers.Integral, min_val=1 + even)
    if even and value % 2:
        raise ValueError(
            "n_permutations must be even, since permutations are drawn in"
            f" antithetic pairs: {value=}"
        )
    return int(value)


def _frame(features: Any) -> tuple[pd.DataFrame, bool]:
    """Features as a DataFrame of their own types, named ``x0, ...`` if not.

    Args:
        features: Features, shape (n, p), in any form a model accepts.

    Returns:
        A tuple (frame, named), as :func:`lazy._inputs.to_frame` returns it,
        with placeholder names for a table without names.
    """
    frame, named = _inputs.to_frame(features)
    if not named:
        frame.columns = _inputs._default_names(frame.shape[1])  # noqa: SLF001 - the shared placeholder names.
    return frame, named


def _index(features: Any) -> pd.Index | None:
    """The row labels of features as given; ``None`` without an index."""
    return features.index if isinstance(features, pd.DataFrame) else None


def _labelled(frame: pd.DataFrame, labels: pd.Index | None) -> pd.DataFrame:
    """``frame`` with the caller's labels of its rows in place of positions.

    A copy of a row, such as a shuffled or a masked one, keeps the row's
    label, so the labels can repeat.

    Args:
        frame: Rows of a table, shape (n, p), indexed by their positions
            in the table as given.
        labels: The labels of the table as given; ``None`` for none.

    Returns:
        The frame with its rows' labels, or as it is without labels.
    """
    if labels is None:
        return frame
    return frame.set_axis(labels.take(frame.index.to_numpy()))


def _table(
    frame: pd.DataFrame, named: bool, labels: pd.Index | None
) -> pd.DataFrame | _typing.FloatArray:
    """``frame`` as a model should get it.

    A model compares the column names of its queries with those of its fit,
    so a table that the caller gave without names goes to it without names.
    A named table carries the caller's labels of its rows.

    Args:
        frame: Features, shape (n, p), indexed by their positions.
        named: Whether the caller named the columns.
        labels: The caller's labels of the table's rows, as
            :func:`_labelled` takes them; ``None`` keeps the positions.

    Returns:
        The frame, or its values when the names are placeholders.
    """
    return _labelled(frame, labels) if named else frame.to_numpy()


def _metric_values(
    model: Any,
    X: pd.DataFrame,  # noqa: GS030 - scikit-learn's X, y.
    y: Any,
    named: bool,
    grid: grid_lib.Grid | None,
    attributed: tuple[Metric, ...],
    labels: pd.Index | None,
    *,
    classes: npt.NDArray[Any] | None = None,
) -> _typing.FloatArray:
    """Every attributed metric of each row's predicted distribution.

    Args:
        model: A fitted model.
        X: Query rows, shape (n, p).
        y: Their true targets, shape (n,).
        named: Whether the caller named the columns; see :func:`_table`.
        grid: The grid on which continuous scores are computed, or ``None``.
        attributed: The metrics.
        labels: The caller's labels of the rows; see :func:`_labelled`.
        classes: Full class order for aligned classifier metrics, or ``None``.

    Returns:
        The metrics, in the order of ``attributed``, shape (n_metrics, n).
    """
    distribution = model.predict_distribution(_table(X, named, labels))
    return np.stack(
        _distribution_metrics(
            distribution, y, grid, attributed, classes=classes
        )
    )


def _distribution_metrics(
    distribution: Any,
    y: Any,
    grid: grid_lib.Grid | None,
    attributed: tuple[Metric, ...],
    *,
    classes: npt.NDArray[Any] | None = None,
) -> list[Any]:
    """The attributed metrics of numpy's or torch's distributions, in order.

    A score is minus its terms in :data:`lazy.metrics._METRICS` or
    :data:`lazy.metrics.CLASS_SCORES`, each lower-is-better; continuous
    predictions return the distribution mean, and classifier predictions
    return ``p_true`` or ``p:<label>``.

    Args:
        distribution: One distribution per row, with ``on_grid`` and
            ``mean`` (continuous) or ``CategoricalDistribution`` (classes).
        y: Their true targets, shape (n,).
        grid: The grid on which continuous scores are computed, or ``None``.
        attributed: The metrics.
        classes: Canonical ``classes_`` order when attributing a classifier,
            so refits missing a singleton class align cleanly.

    Returns:
        The metrics, in the order of ``attributed``, each of the
        distribution's array kind and shape (n,).
    """
    if isinstance(
        distribution,
        (
            distributions.CategoricalDistribution,
            differentiable.TorchCategorical,
        ),
    ):
        if isinstance(distribution, differentiable.TorchCategorical):
            if classes is None:
                raise ValueError(
                    "classes is required to score TorchCategorical"
                )
            target_classes = classes
            probabilities: Any = distribution.probabilities()
            n_rows = probabilities.shape[0]
        else:
            target_classes = (
                distribution.classes if classes is None else classes
            )
            probabilities = _align_class_probabilities(
                distribution, target_classes
            )
            n_rows = len(distribution)
        codes = _class_codes(y, target_classes)
        score_names = [metric.name for metric in attributed if metric.directed]
        terms = (
            metrics._class_terms(probabilities, codes, score_names)  # noqa: SLF001 - shared class terms.
            if score_names
            else {}
        )
        out = []
        rows = np.arange(n_rows)
        for metric in attributed:
            if metric.directed:
                out.append(-terms[metric.name])
            elif metric.name == "p_true":
                out.append(probabilities[rows, codes])
            else:
                column = _resolve_class_label(metric.name[2:], target_classes)
                out.append(probabilities[:, column])
        return out
    checked_grid = typing.cast(grid_lib.Grid, grid)
    scores = [metric.name for metric in attributed if metric.directed]
    terms = (
        metrics._row_terms(  # noqa: SLF001 - the metric registry, for torch too.
            y, checked_grid, distribution.on_grid(checked_grid), scores
        )[1]
        if scores
        else {}
    )
    return [
        -terms[metric.name] if metric.directed else distribution.mean()
        for metric in attributed
    ]


def _removal(
    prepared: _Prepared,
    context: pd.DataFrame,
    context_targets: _typing.FloatArray,
    groups: Mapping[str, Sequence[str]] | None,
    random_state: int,
    label: str,
) -> tuple[
    list[_granularity.Described],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    _DistributionFunction,
]:
    """The features of a removal method, and their distribution function.

    Args:
        prepared: The checked arguments, at the stage.
        context: The checked context at the stage, shape (n_context,
            n_columns).
        context_targets: Its targets, shape (n_context,).
        groups: ``groups`` of :func:`explain`.
        random_state: The seed of the column of noise (:func:`_noise`).
        label: What the errors name, as ``"method='shapley'"``.

    Returns:
        A tuple (described, names, levels, sources, distribution_of): the
        columns with any elements opened, described; each feature's name,
        level and source, as :func:`lazy._granularity.features` gives them;
        and the distribution function of a coalition of the features.
    """
    at, expansions = prepared.at, prepared.expansions
    model, X, context, described = _open_elements(
        prepared.model, prepared.X, context, prepared.described, expansions, at
    )
    names, levels, feature_of, origins = _granularity.features(
        described, expansions, groups, at
    )
    shared = (
        context,
        context_targets,
        X,
        prepared.named,
        prepared.labels,
        feature_of,
        random_state,
    )
    if prepared.exact is False:
        sources = [one.source for one in prepared.described]
        distribution_of = _frozen_distributions(
            model, *shared, described, sources, label
        )
    else:
        distribution_of = _refit_distributions(model, *shared)
    return described, names, levels, origins, distribution_of


def _value_function(
    distribution_of: _DistributionFunction,
    y: Any,
    grid: grid_lib.Grid | None,
    attributed: tuple[Metric, ...],
    *,
    classes: npt.NDArray[Any] | None = None,
) -> _ValueFunction:
    """The value function that scores each coalition's distributions.

    Args:
        distribution_of: The distributions of the explained rows for a
            coalition.
        y: Their true targets, shape (n,).
        grid: The grid on which continuous scores are computed, or ``None``.
        attributed: The metrics.
        classes: Canonical ``classes_`` order when attributing a classifier.

    Returns:
        The value function.
    """

    def values(coalitions: npt.NDArray[np.bool_]) -> _typing.FloatArray:
        """Every metric of every row, for each coalition."""
        return np.stack(
            [
                np.stack(
                    _distribution_metrics(
                        distribution_of(coalition),
                        y,
                        grid,
                        attributed,
                        classes=classes,
                    )
                )
                for coalition in coalitions
            ]
        )

    return values


def _refit_distributions(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    X_context: pd.DataFrame,
    y_context: _typing.FloatArray,
    X: pd.DataFrame,
    named: bool,
    labels: _Labels,
    feature_of: _typing.IntArray,
    random_state: int,
) -> _DistributionFunction:
    """A distribution function that removes absent features and refits.

    For a coalition, a clone of ``model`` is fitted on the context's columns
    of the features present, and predicts the same columns of ``X``. No
    model fits on no column at all, so the empty coalition gets one column
    of standard normal noise: its prediction is then the model's estimate of
    the target's marginal distribution. A clone that takes
    ``categorical_features`` gets the mask of the columns present.

    Args:
        model: The model to clone.
        X_context: The context, shape (n_context, n_columns).
        y_context: Its targets, shape (n_context,).
        X: The rows to explain, shape (n, n_columns).
        named: Whether the caller named the columns; see :func:`_table`.
        labels: The caller's labels of the context's and the rows' rows.
        feature_of: The index of each column's feature, shape (n_columns,).
        random_state: The seed of the column of noise (:func:`_noise`).

    Returns:
        The distribution function. On a coalition that drops some columns,
        it adds the remedy for a step that selects columns to a ValueError
        of the fit.
    """
    noise_context, noise_queries = _noise(random_state, X_context, X)
    is_categorical = _categorical_mask(model, X_context, named)

    def distribution_of(coalition: npt.NDArray[np.bool_]) -> Any:
        """The rows' distributions, for one coalition."""
        context, queries, marked = noise_context, noise_queries, None
        if coalition.any():
            present = coalition[feature_of]
            context, queries = X_context.loc[:, present], X.loc[:, present]
            if is_categorical is not None:
                marked = is_categorical[present]
        params = (
            {} if is_categorical is None else {"categorical_features": marked}
        )
        if named:
            context = _labelled(context, labels.context)
            queries = _labelled(queries, labels.rows)
        if coalition.all() or not coalition.any():
            return _fit_predict(model, params, context, y_context, queries)
        try:
            return _fit_predict(model, params, context, y_context, queries)
        except ValueError as error:
            raise ValueError(
                f"{error} (exact=True refits on the columns a coalition"
                " keeps; if a step selects columns by name or position, use"
                " method='permutation' or a callable column selector)"
            ) from error

    return distribution_of


def _noise(
    random_state: int | np.random.Generator | None, *tables: pd.DataFrame
) -> list[pd.DataFrame]:
    """The column of noise that stands in for no column, of some tables.

    The row of index ``i`` of the ``k``-th table gets the ``i``-th draw of
    standard normal noise seeded from ``(random_state, k)``: its noise does
    not depend on which other rows are asked, so that one row predicted
    alone gets the noise it gets among all the rows, and the context's
    noise does not repeat the rows'.

    Args:
        random_state: The seed; ``None`` or a generator, as numpy's
            ``default_rng`` takes them, gives one draw that seeds the
            noise of every table instead, fresh for ``None``.
        *tables: Tables that came through :func:`_frame`, whose index
            labels are their rows' positions, or rows of such a table, such
            as the context and the rows.

    Returns:
        One column of noise per table, with its index.

    Raises:
        ValueError: If a table has no rows.
    """
    seed = random_state
    if not isinstance(seed, numbers.Integral):
        seed = int(np.random.default_rng(seed).integers(2**63))
    found = []
    for side, table in enumerate(tables):
        if not len(table):
            raise ValueError("a column of noise needs a table with rows")
        rng = np.random.default_rng([int(seed), side])
        drawn = _inputs.noise(rng, pd.RangeIndex(table.index.max() + 1))
        found.append(drawn.loc[table.index])
    return found


def _categorical_mask(
    model: Any, table: pd.DataFrame, named: bool
) -> npt.NDArray[np.bool_] | None:
    """Which columns of a table the model reads as categorical.

    Args:
        model: The model, whose ``categorical_features`` marks them.
        table: The table it is fitted on, shape (n, n_columns).
        named: Whether the table's column names came from the caller.

    Returns:
        One boolean per column, shape (n_columns,); ``None`` for a model
        that takes no ``categorical_features``.
    """
    params = model.get_params()
    if "categorical_features" not in params:
        return None
    return _inputs.categorical_mask(
        params["categorical_features"], table, named
    )


def _fit_predict(
    model: Any,
    params: Mapping[str, Any],
    context: Any,
    y_context: _typing.FloatArray,
    queries: Any,
) -> Any:
    """The distributions of a clone of the model, fitted on a context.

    Args:
        model: The model to clone.
        params: Parameters to set on the clone before it fits.
        context: The context it fits on, shape (n_context, p).
        y_context: Its targets, shape (n_context,).
        queries: The rows it predicts, shape (n, p).

    Returns:
        The rows' distributions.
    """
    clone = sklearn_base.clone(model)
    clone.set_params(**params)
    clone.fit(context, y_context)
    return clone.predict_distribution(queries)


def _frozen_distributions(  # noqa: GS030 - scikit-learn's X, y.
    model: pipeline.LazyPipeline,
    X_context: pd.DataFrame,
    y_context: _typing.FloatArray,
    X: pd.DataFrame,
    named: bool,
    labels: _Labels,
    feature_of: _typing.IntArray,
    random_state: int,
    described: list[_granularity.Described],
    sources: list[str],
    label: str,
) -> _DistributionFunction:
    """A distribution function that refits only the model after the steps.

    The pipeline's steps stay as fitted. For a coalition, a clone of its
    model is fitted on the context's table after them, and predicts the
    rows' table. A column of that table is dropped when every source
    column it reads is absent (:func:`_output_sources`): a source column
    is absent when all its columns at the stage are, its elements
    included. A source column that a reduction which mixes sources reads
    goes in as missing instead, in the context and the rows: a column of
    items as missing items, a tabular column as ``NaN``. A left-out
    element takes its fill, as in :func:`_refit_distributions`.
    A coalition that leaves the model no column gets one column of
    standard normal noise, and a clone's ``categorical_features`` is the
    mask of the columns kept. The steps run once per set of columns of
    items fed as missing, and of elements left out; the tables of the
    sets without elements left out are kept.

    Args:
        model: The fitted pipeline, behind the steps that assemble any
            elements.
        X_context: The context it was fitted on, shape (n_context,
            n_columns).
        y_context: Its targets, shape (n_context,).
        X: The rows to explain, shape (n, n_columns).
        named: Whether the caller named the columns; see :func:`_table`.
        labels: The caller's labels of the context's and the rows' rows.
        feature_of: The index of each column's feature, shape (n_columns,).
        random_state: The seed of the column of noise (:func:`_noise`).
        described: Each column of ``X``, described.
        sources: The source columns, the columns of the pipeline's input.
        label: What the errors name, as ``"method='shapley'"``.

    Returns:
        The distribution function.

    Raises:
        ValueError: If a column of the steps' table comes from no source
            column and from no reduction that mixes sources, so that no
            column can be dropped for a feature, or if the model refitted
            on the whole context predicts other means than the fitted
            model: ``X_context`` is then not its context. The whole
            coalition is fitted first, so this fails before other fits.
    """
    noise = _noise(random_state, X_context, X)
    steps, end = _paths._flattened(model)  # noqa: SLF001 - one reading of a pipeline's steps.
    fitted = [
        step
        for _, step in steps
        if not isinstance(step, _granularity.Assembled)
    ]
    tables_of = _tables_after_steps(model, X_context, X, named, labels)
    (context_full, queries_full), named_out = tables_of((), frozenset())
    reads, mixed = _output_sources(fitted, sources, context_full.shape[1])
    is_categorical = _categorical_mask(end, context_full, named_out)
    elements = np.array([one.kind == "elements" for one in described])
    stage_sources = np.array([one.source for one in described], dtype=object)
    is_mixed = np.isin(stage_sources, list(mixed))

    # Every clone takes the fitted model's seed, so that the whole
    # coalition predicts as it does and a coalition's value holds no other
    # seed's noise.
    seed = getattr(end, "random_state_", None)
    seeded = {} if seed is None else {"random_state": seed}

    def play(coalition: npt.NDArray[np.bool_]) -> Any:
        """The distribution of a clone fitted on a coalition's columns."""
        absent = ~coalition[feature_of]
        dropped = tuple(int(i) for i in np.flatnonzero(absent & elements))
        gone = absent & ~elements
        (context, queries), _ = tables_of(
            dropped, frozenset(X.columns[gone & is_mixed])
        )
        present = set(stage_sources[~absent])
        # With no column left, the coalition is the empty one.
        keep = np.array([not one.isdisjoint(present) for one in reads])
        if keep.any():
            context, queries = context.loc[:, keep], queries.loc[:, keep]
            marked = None if is_categorical is None else is_categorical[keep]
            names = named_out
        else:
            context, queries, marked, names = *noise, None, True
        params = (
            seeded
            if is_categorical is None
            else {**seeded, "categorical_features": marked}
        )
        return _fit_predict(
            end,
            params,
            _table(context, names, labels.context),
            y_context,
            _table(queries, names, labels.rows),
        )

    # The whole coalition first, so that a context the pipeline was not
    # fitted on fails before any other fit.
    full = play(np.ones(int(feature_of.max()) + 1, dtype=bool))
    reference = end.predict_distribution(
        _table(queries_full, named_out, labels.rows)
    )
    remedy = "; pass exact=True to refit the whole pipeline" + _rows_remedy(
        model
    )
    if isinstance(full, distributions.CategoricalDistribution):
        _check_class_context(
            label,
            full,
            reference,
            remedy,
            _rounding(end),
        )
    else:
        _check_context(
            label,
            y_context,
            full.mean(),
            reference.mean(),
            remedy,
            _rounding(end),
        )

    def distribution_of(coalition: npt.NDArray[np.bool_]) -> Any:
        """The rows' distributions, for one coalition."""
        return full if coalition.all() else play(coalition)

    return distribution_of


def _tables_after_steps(
    model: pipeline.LazyPipeline,
    X_context: pd.DataFrame,
    X: pd.DataFrame,
    named: bool,
    labels: _Labels,
) -> Callable[
    [tuple[int, ...], frozenset[Any]], tuple[list[pd.DataFrame], bool]
]:
    """The context's and the rows' tables after a pipeline's fitted steps.

    The tables of each set of missing columns with no dropped column are
    kept: those with dropped columns, elements left out, are nearly one
    per coalition.

    Args:
        model: The fitted pipeline.
        X_context: The context, shape (n_context, n_columns).
        X: The rows, shape (n, n_columns).
        named: Whether the caller named the columns; see :func:`_table`.
        labels: The caller's labels of the context's and the rows' rows.

    Returns:
        A function of the positions of the columns to drop and the names
        of the columns to feed as missing, which returns the tables, as
        :func:`_through_steps` does.
    """
    kept: dict[tuple[tuple[int, ...], frozenset[Any]], Any] = {}

    def tables_of(
        dropped: tuple[int, ...], missing: frozenset[Any]
    ) -> tuple[list[pd.DataFrame], bool]:
        """The tables after the steps, without and with missing columns."""
        key = (dropped, missing)
        if key in kept:
            return kept[key]
        frames = []
        for frame in (X_context, X):
            frame = frame.drop(columns=frame.columns[list(dropped)])
            for column in missing:
                # NaN is a missing value and a missing item alike.
                frame[column] = pd.Series(np.nan, index=frame.index)
            frames.append(frame)
        tables = _through_steps(model, frames, named, labels)
        if not dropped:
            kept[key] = tables
        return tables

    return tables_of


def _output_sources(
    fitted: list[Any], sources: list[str], n_out: int
) -> tuple[list[frozenset[str]], set[str]]:
    """The source columns that each column of a pipeline's steps reads.

    Args:
        fitted: The pipeline's fitted steps.
        sources: The source columns, the columns of the pipeline's input.
        n_out: The number of columns of the steps' output.

    Returns:
        A tuple (reads, mixed): the source columns that each output column
        reads, its own source, or every source that a reduction which
        mixes sources reads, length n_out; and the sources that such
        reductions read.

    Raises:
        ValueError: If the steps' output columns cannot all be described,
            or a column comes from no source column and from no reduction
            that mixes sources, so that no column can be dropped for a
            feature.
    """
    out = _granularity.describe(fitted, sources)
    if out is None or len(out) != n_out:
        raise ValueError(
            "exact=False needs the source column of each column that the"
            " pipeline's steps give, and a step's output columns have no"
            " names; pass exact=True to refit the whole pipeline"
        )
    known = set(sources)
    # A mixed column reads some source columns, and nothing else.
    stray = [
        one.name
        for one in out
        if (
            one.source not in known
            if one.reads is None
            else not one.reads or not one.reads <= known
        )
    ]
    if stray:
        raise ValueError(
            f"exact=False cannot drop the columns {stray} for a feature: a"
            " step mixes source columns in them; pass exact=True to refit"
            " the whole pipeline"
        )
    reads = [one.reads or frozenset({one.source}) for one in out]
    mixed = set().union(*(one.reads for one in out if one.reads is not None))
    return reads, mixed


def _through_steps(
    model: pipeline.LazyPipeline,
    frames: Sequence[pd.DataFrame],
    named: bool,
    labels: _Labels,
) -> tuple[list[pd.DataFrame], bool]:
    """Tables after a fitted pipeline's steps, before its model.

    A step that puts items back together from their elements
    (:class:`lazy._granularity.Assembled`) learns nothing and is fitted
    here; it reads the elements' columns by name, so with one the steps
    get frames whatever ``named``.

    Args:
        model: The fitted pipeline.
        frames: The context's and the rows' tables of its input, each
            shape (n_i, n_columns).
        named: Whether the caller named the columns; see :func:`_table`.
        labels: The caller's labels of the context's and the rows' rows,
            which the steps get; see :func:`_labelled`.

    Returns:
        A tuple (tables, named_out): each table after the steps, as a
        frame, shape (n_i, n_out), indexed by its rows' positions as the
        table of its input is, and whether the steps named their output
        columns.
    """
    steps, _ = _paths._flattened(model)  # noqa: SLF001 - one reading of a pipeline's steps.
    head = [
        step.fit() if isinstance(step, _granularity.Assembled) else step
        for _, step in steps
    ]
    as_frame = named or any(
        isinstance(step, _granularity.Assembled) for step in head
    )
    tables = [
        _inputs.to_frame(
            _stages._through(head, _table(frame, as_frame, rows))  # noqa: SLF001 - the steps as a stage runs them.
        )
        for frame, rows in zip(
            frames, (labels.context, labels.rows), strict=True
        )
    ]
    return [
        table.set_axis(frame.index)
        for (table, _), frame in zip(tables, frames, strict=True)
    ], tables[0][1]


def _leave_one_out(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    X_context: pd.DataFrame,
    y_context: Any,
    X: pd.DataFrame,
    y: Any,
    named: bool,
    labels: _Labels,
    grid: grid_lib.Grid | None,
    attributed: tuple[Metric, ...],
    chosen: _typing.IntArray,
    check: bool,
    *,
    classes: npt.NDArray[Any] | None = None,
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """What each metric loses when a clone is fitted without a row.

    Args:
        model: The model to clone.
        X_context: The context, shape (n_context, n_columns).
        y_context: Its targets, shape (n_context,).
        X: The rows to explain, shape (n, n_columns).
        y: Their true targets, shape (n,).
        named: Whether the caller named the columns; see :func:`_table`.
        labels: The caller's labels of the context's and the rows' rows; a
            clone's context keeps the labels of its rows.
        grid: The grid on which continuous scores are computed, or ``None``.
        attributed: The metrics.
        chosen: The positions of the context rows to leave out, shape (m,).
        check: Whether ``model`` is fitted on ``X_context``, and the clone
            fitted on it must predict its means, on the first
            ``_QUERY_BUDGET`` rows.
        classes: Canonical ``classes_`` order when attributing a classifier.

    Returns:
        A tuple (values, full): each metric with the whole context minus
        that without each row, shape (n_metrics, n, m), and the former,
        shape (n_metrics, n).

    Raises:
        ValueError: If ``check`` and the clone fitted on the whole context
            predicts other outputs than ``model``: ``X_context`` is not its
            context.
    """
    context = _table(X_context, named, labels.context)
    queries = _table(X, named, labels.rows)
    # Behind fitted steps, every clone takes the fitted model's seed, so
    # that the whole context's predicts as it does and a row's difference
    # holds no other seed's noise.
    seed = getattr(model, "random_state_", None) if check else None

    def metric_values(keep: Any) -> tuple[_typing.FloatArray, Any]:
        """Fits a clone on some context rows, and scores every row.

        Args:
            keep: The context rows to fit on: a slice, or their positions.

        Returns:
            A tuple (metrics, distribution): the metrics, shape
            (n_metrics, n), and the rows' predicted distributions.
        """
        distribution = _fit_predict(
            model,
            {} if seed is None else {"random_state": seed},
            context.iloc[keep]
            if isinstance(context, pd.DataFrame)
            else context[keep],
            y_context[keep],
            queries,
        )
        scores = _distribution_metrics(
            distribution, y, grid, attributed, classes=classes
        )
        return np.stack(scores), distribution

    full, distribution = metric_values(slice(None))
    if check:
        reference = model.predict_distribution(queries[:_QUERY_BUDGET])
        remedy = "; pass exact=True to refit the whole pipeline" + _rows_remedy(
            model
        )
        if isinstance(distribution, distributions.CategoricalDistribution):
            _check_class_context(
                "method='loo'",
                distribution[:_QUERY_BUDGET],
                reference,
                remedy,
                _rounding(model),
            )
        else:
            _check_context(
                "method='loo'",
                y_context,
                distribution.mean()[:_QUERY_BUDGET],
                reference.mean(),
                remedy,
                _rounding(model),
            )
    values = np.empty((*full.shape, len(chosen)))
    for index, row in enumerate(chosen):
        keep = np.delete(np.arange(len(X_context)), row)
        values[..., index] = full - metric_values(keep)[0]
    return values, full


def _loco(
    value_function: _ValueFunction, n_features: int
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Each feature's leave-one-covariate-out loss, from ``p + 1`` coalitions.

    Args:
        value_function: From coalitions, shape (m, p), to values, shape
            (m, n_metrics, n_rows).
        n_features: The number of features, p.

    Returns:
        A tuple (values, full): each feature's loss when left out, shape
        (n_metrics, n_rows, p); and the value of the full coalition,
        shape (n_metrics, n_rows).
    """
    coalitions = np.vstack(
        [np.ones(n_features, dtype=bool), ~np.eye(n_features, dtype=bool)]
    )
    table = value_function(coalitions)
    return np.moveaxis(table[0] - table[1:], 0, -1), table[0]


def _exact_shapley(
    value_function: _ValueFunction, n_features: int
) -> tuple[_typing.FloatArray, _typing.FloatArray, _typing.FloatArray]:
    """Shapley values over all ``2**n_features`` coalitions.

    Feature ``j`` gets the sum over the coalitions ``S`` without it of
    ``|S|! (p - |S| - 1)! / p! * (v(S + j) - v(S))``; the weight equals
    ``1 / (p * comb(p - 1, |S|))``.

    Args:
        value_function: From coalitions, shape (m, p), to values, shape
            (m, n_metrics, n_rows).
        n_features: The number of features, p.

    Returns:
        A tuple (values, full, empty): the Shapley values, shape
        (n_metrics, n_rows, p), and the values of the full and of the
        empty coalition, each shape (n_metrics, n_rows).
    """
    p = n_features
    index = np.arange(1 << p)  # A coalition's index is its bit mask.
    coalitions = (index[:, None] >> np.arange(p)) & 1 == 1
    table = value_function(coalitions)
    weights = np.array([1 / (p * math.comb(p - 1, s)) for s in range(p)])
    sizes = coalitions.sum(axis=1)
    values = []
    for j in range(p):
        without = index[~coalitions[:, j]]
        gains = table[without | (1 << j)] - table[without]
        values.append(np.tensordot(weights[sizes[without]], gains, axes=1))
    return np.stack(values, axis=-1), table[-1], table[0]


def _sampled_shapley(
    value_function: _ValueFunction,
    n_features: int,
    n_permutations: int,
    rng: np.random.Generator,
) -> tuple[
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
]:
    """Shapley values from antithetic pairs of permutations.

    Each permutation adds the features one at a time, and a feature's value
    is its mean gain over the permutations. Each permutation is paired with
    its reverse, which makes the values exact when no more than two
    features interact.

    Args:
        value_function: From coalitions, shape (m, p), to values, shape
            (m, n_metrics, n_rows).
        n_features: The number of features, p.
        n_permutations: The even number of permutations.
        rng: The source of the permutations.

    Returns:
        A tuple (values, full, empty, draws): the first three as
        :func:`_exact_shapley` returns them, and the mean gains of each
        antithetic pair, which are independent, shape
        (n_metrics, n_rows, p, n_permutations / 2).
    """
    p = n_features
    half = rng.permuted(np.tile(np.arange(p), (n_permutations // 2, 1)), axis=1)
    orders = np.concatenate([half, half[:, ::-1]])
    # rank[t, j] is the step at which permutation t adds feature j, and its
    # prefix k holds the features added in the first k steps.
    rank = np.argsort(orders, axis=1)
    prefixes = rank[:, None, :] < np.arange(p + 1)[None, :, None]
    coalitions, inverse = np.unique(
        prefixes.reshape(-1, p), axis=0, return_inverse=True
    )
    table = value_function(coalitions)
    step = inverse.reshape(len(orders), p + 1)
    gains = table[step[:, 1:]] - table[step[:, :-1]]  # (t, step, s, n)
    by_feature = np.take_along_axis(gains, rank[:, :, None, None], axis=1)
    values = np.moveaxis(by_feature.mean(axis=0), 0, -1)
    # Permutation t is paired with its reverse, t + n_permutations / 2.
    n_pairs = len(orders) // 2
    pairs = (by_feature[:n_pairs] + by_feature[n_pairs:]) / 2  # (u, p, s, n)
    draws = pairs.transpose(2, 3, 1, 0)
    return values, table[step[0, -1]], table[step[0, 0]], draws


def _permutation(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    X: pd.DataFrame,
    y: Any,
    named: bool,
    labels: pd.Index | None,
    feature_of: _typing.IntArray,
    grid: grid_lib.Grid | None,
    attributed: tuple[Metric, ...],
    n_repeats: int,
    rng: np.random.Generator,
    *,
    classes: npt.NDArray[Any] | None = None,
) -> tuple[_typing.FloatArray, _typing.FloatArray, _typing.FloatArray]:
    """What each metric loses when one feature is shuffled among rows.

    Args:
        model: A fitted model.
        X: The rows to explain, shape (n, n_columns).
        y: Their true targets, shape (n,).
        named: Whether the caller named the columns; see :func:`_table`.
        labels: The caller's labels of the rows; a shuffled row keeps its
            row's label.
        feature_of: The index of each column's feature, shape (n_columns,);
            a feature's columns are shuffled together.
        grid: The grid on which continuous scores are computed, or ``None``.
        attributed: The metrics.
        n_repeats: The shuffles of each feature, which are averaged.
        rng: The source of the shuffles.
        classes: Canonical ``classes_`` order when attributing a classifier.

    Returns:
        A tuple (values, full, draws): the mean loss of each metric, shape
        (n_metrics, n, n_features); the metrics of the rows as they are,
        shape (n_metrics, n); and the loss of each shuffle, shape
        (n_metrics, n, n_features, n_repeats).
    """
    full = _metric_values(
        model, X, y, named, grid, attributed, labels, classes=classes
    )
    n_features = feature_of.max() + 1
    values = np.zeros((*full.shape, n_features))
    draws = np.empty((*values.shape, n_repeats))
    for j in range(n_features):
        columns = feature_of == j
        for r in range(n_repeats):
            shuffled = X.copy()
            moved = X.loc[:, columns].iloc[rng.permutation(len(X))]
            # A frame keeps each column's type, a category's included.
            shuffled.loc[:, columns] = moved.set_axis(X.index)
            draws[..., j, r] = full - _metric_values(
                model,
                shuffled,
                y,
                named,
                grid,
                attributed,
                labels,
                classes=classes,
            )
            values[..., j] += draws[..., j, r]
    return values / n_repeats, full, draws


def _gradient_explanation(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    method: str,
    X_context: pd.DataFrame,
    y_context: Any,
    X: pd.DataFrame,
    y: Any,
    named: bool,
    labels: _Labels,
    grid: grid_lib.Grid | None,
    baseline: _typing.FloatArray | None,
    n_steps: int,
    at: str | None,
    groups: Mapping[str, Sequence[str]] | None,
    expansions: Mapping[str, Any],
    attributed: tuple[Metric, ...],
    *,
    classes: npt.NDArray[Any] | None = None,
) -> Explanation:
    """Gradient times input, or integrated gradients, of every metric.

    Element ``j`` of a leaf ``x`` of a row gets ``x_j - b_j`` times the
    mean of the metric's derivative in ``x_j`` at ``b + (k / m) (x - b)``
    for ``k = 1, ..., m``: at ``x`` alone for ``"gradient"``, whose ``m`` is
    1. Every leaf moves along its own line at once. Each point's metrics
    depend only on its own row, so the gradient of their sum over a batch
    of points is each point's gradient. For ``"integrated_gradients"`` the
    baseline, ``k = 0``, goes in the same pass, which gives its metrics:
    a model that smooths its ranks sizes them by each row's whole path
    (:func:`lazy.models._differentiable.soft_rank_offsets`). A batch holds
    the ``n`` points of each of about ``_QUERY_BUDGET / n`` rows, where
    ``n`` is ``m + 1`` for ``"integrated_gradients"`` and 1 for
    ``"gradient"``.

    Args:
        model: A model fitted on ``X_context`` and ``y_context``.
        method: ``"gradient"`` or ``"integrated_gradients"``.
        X_context: Its context, shape (n_context, n_columns).
        y_context: Its targets, shape (n_context,).
        X: The rows to explain, shape (n, n_columns).
        y: Their true targets, shape (n,).
        named: Whether the caller named the columns; see :func:`_table`.
        labels: The caller's labels of the context's and the rows' rows.
        grid: The grid on which the scores are computed.
        baseline: The baseline ``b``, checked, or ``None`` for each leaf's
            own baselines or else the mean of its context (:func:`_origins`).
        n_steps: The steps ``m``; 1 for ``"gradient"``.
        at: The stage to start at, or ``None``; see :func:`explain`.
        groups: Features to treat as one each, or ``None``.
        expansions: The checked ``expand``.
        attributed: The metrics.
        classes: Canonical ``classes_`` order when explaining a classifier,
            or ``None``.

    Returns:
        The explanation. Its ``base_values`` are the metrics at the
        baseline for ``"integrated_gradients"``, and ``None`` for
        ``"gradient"``. Its ``columns`` are the sums of its values over
        each source column, if ``expand`` opens one. Its ``draws`` are,
        for an even ``m``, the sums of the steps of odd and of even ``k``,
        each weighted ``2 / m``, from the same gradients.

    Raises:
        sklearn.exceptions.NotFittedError: If the model is not fitted.
        ValueError: As :func:`lazy._paths.build` raises, if ``X_context``
            and ``y_context`` are not the model's context, if the baseline
            is not valid, or if torch's inference mode is on.
    """
    label = f"method={method!r}"
    queries = _table(X, named, labels.rows)
    path = _paths.build(
        model,
        queries,
        _table(X_context, named, labels.context),
        y_context,
        label=label,
        at=at,
        context_rows=False,
    )
    _warn_of_barriers(path, label)
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    differentiable.refuse_inference_mode(label)
    context = path.context
    ranked = path.ranked(context)
    _warn_of_ties(ranked, label)
    origins = _origins(path.leaves, baseline)
    # Before any pass: a wrong groups or expand is refused at once.
    layouts = [
        _layout(leaf, expansions, path.stage or at) for leaf in path.leaves
    ]
    described: dict[str, _granularity.Described] = {}
    for layout in layouts:
        for key, one in zip(layout[0], layout[1], strict=True):
            described.setdefault(key, one)
    names, levels, feature_of, sources = _granularity.features(
        list(described.values()), expansions, groups, path.stage or at
    )
    column_features = _granularity.column_features(
        list(described.values()), groups, path.stage or at
    )
    deltas = [
        leaf.queries - origin
        for leaf, origin in zip(path.leaves, origins, strict=True)
    ]
    # The baseline is the first point of integrated gradients' paths, and
    # takes no part in the sum of the gradients.
    n_baseline = int(method == "integrated_gradients")
    fractions = np.arange(1 - n_baseline, n_steps + 1) / n_steps
    n_points = len(fractions)
    chunk = max(1, _QUERY_BUDGET // n_points)
    # One attribution per element: the axes that hold one are summed.
    element_axes = [
        tuple(range(delta.ndim - leaf.element_ndim, delta.ndim))
        for leaf, delta in zip(path.leaves, deltas, strict=True)
    ]
    n_metrics = len(attributed)
    # Each step's weight in the values and, for an even n_steps, in half
    # the gap between the sums of the odd and of the even steps, each a
    # Riemann sum of half the steps on the same points.
    halved = method == "integrated_gradients" and n_steps % 2 == 0
    weights = np.ones((1, n_steps))
    if halved:
        signs = np.where(np.arange(1, n_steps + 1) % 2, 1.0, -1.0)
        weights = np.vstack([weights, signs])
    gradients = [
        np.zeros((n_metrics, *delta.shape[: delta.ndim - len(axes)]))
        for delta, axes in zip(deltas, element_axes, strict=True)
    ]
    keys = list(described)
    # Half the gap, summed into the columns batch by batch, so that no
    # second gradient of every element is kept.
    gap = np.zeros((n_metrics, len(y), len(keys)) if halved else 0)
    full = np.empty((n_metrics, len(y)))
    base = np.empty_like(full)
    distribution = model.predict_distribution(queries)
    remedy = _precision_remedy(model) + _rows_remedy(model)
    rounding = _rounding(model)
    classifies = isinstance(distribution, distributions.CategoricalDistribution)
    if (
        classifies
        and classes is not None
        and not np.array_equal(classes, distribution.classes)
    ):
        raise ValueError(
            f"{label} needs X_context and y_context to be the context the "
            f"model was fitted on: classes {list(classes)} != "
            f"{list(distribution.classes)}{remedy}"
        )
    predicted = None if classifies else distribution.mean()
    exact = None
    if ranked:
        # The model's own metrics, which the smoothed ones depart from;
        # its first batch, unsmoothed, checks the pass against predict.
        exact = np.stack(
            _distribution_metrics(
                distribution, y, grid, attributed, classes=classes
            )
        )
        rows = slice(0, _QUERY_BUDGET)
        if classifies:
            first_probs = _pass_probabilities(
                path, context, [leaf.queries[rows] for leaf in path.leaves]
            )
            _check_class_context(
                label,
                distributions.CategoricalDistribution(
                    probabilities=first_probs,
                    classes=distribution.classes,
                    ordered=distribution.ordered,
                ),
                distribution[rows],
                remedy,
                rounding,
            )
        else:
            first = _pass_means(
                path, context, [leaf.queries[rows] for leaf in path.leaves]
            )
            assert predicted is not None
            _check_context(
                label,
                y_context,
                first,
                predicted[rows],
                remedy,
                rounding,
            )
    sub_batch = _item_sub_batch(path.leaves)
    # Inside torch.no_grad() too, which would build no graph. The context
    # takes no gradient, so a backend may encode it once, without autograd.
    with (
        torch.enable_grad(),
        differentiable.smoothed_ranks(n_points),
        differentiable.constant_context(),
    ):
        for start in range(0, len(y), chunk):
            rows = slice(start, start + chunk)
            # Counted, not inferred: an empty leaf has no -1 to infer.
            count = len(y[rows])
            points = []
            for origin, delta in zip(origins, deltas, strict=True):
                steps = fractions.reshape(-1, *[1] * delta.ndim) * delta[rows]
                # A missing element, NaN in delta, stays missing at k = 0.
                line = (origin[rows] + steps).reshape(
                    n_points * count, *delta.shape[1:]
                )
                points.append(torch.from_numpy(line).requires_grad_())
            # A missing element, NaN on the line, gets 0, whatever gradient
            # a step leaves in it.
            missing = [np.isnan(delta[rows]) for delta in deltas]
            filled = [
                np.where(gone, 0.0, delta[rows])
                for gone, delta in zip(missing, deltas, strict=True)
            ]
            gap_parts = (
                [np.zeros_like(h[:, rows]) for h in gradients] if halved else []
            )
            density_input: Any
            total_points = n_points * count
            chunked = sub_batch is not None and total_points > sub_batch
            if chunked:
                assert sub_batch is not None
                # Encode item leaves in micro-batches so integrated_gradients
                # bounds peak VRAM while keeping exact soft_rank_offsets.
                with torch.no_grad():
                    density_input = _concat_tables(
                        [
                            path.table([p[s : s + sub_batch] for p in points])
                            for s in range(0, total_points, sub_batch)
                        ]
                    )
            else:
                density_input = path.table(points)
            density = path.density(density_input, context)
            targets = (
                np.tile(np.asarray(y[rows], dtype=object), n_points)
                if classifies
                else np.tile(y[rows], n_points)
            )
            values = _distribution_metrics(
                density, targets, grid, attributed, classes=classes
            )
            # The last point, k = m, is the row itself.
            at_points = torch.stack(values).detach().numpy()
            at_points = at_points.reshape(n_metrics, n_points, -1)
            full[:, rows] = at_points[:, -1]
            base[:, rows] = at_points[:, 0]
            if exact is None:
                if isinstance(density, differentiable.TorchCategorical):
                    assert isinstance(
                        distribution, distributions.CategoricalDistribution
                    )
                    n_classes = distribution.probabilities.shape[1]
                    last_probs = (
                        density.probabilities()
                        .detach()
                        .numpy()
                        .reshape(n_points, -1, n_classes)[-1]
                    )
                    _check_class_context(
                        label,
                        distributions.CategoricalDistribution(
                            probabilities=last_probs,
                            classes=distribution.classes,
                            ordered=distribution.ordered,
                        ),
                        distribution[rows],
                        remedy,
                        rounding,
                    )
                else:
                    assert predicted is not None
                    means = density.mean().detach().numpy()
                    _check_context(
                        label,
                        y_context,
                        means.reshape(n_points, -1)[-1],
                        predicted[rows],
                        remedy,
                        rounding,
                    )
            if chunked:
                assert sub_batch is not None
                table_leaves = _flatten_tables(density_input)
                table_grads = [
                    torch.autograd.grad(
                        value.sum(),
                        table_leaves,
                        retain_graph=index < n_metrics - 1,
                        allow_unused=True,
                    )
                    for index, value in enumerate(values)
                ]
                metric_summed = _chunk_table_gradients(
                    path,
                    points,
                    table_grads,
                    weights,
                    n_baseline,
                    count,
                    sub_batch,
                )
            else:
                metric_summed = []
                for index, value in enumerate(values):
                    grad_tuple = torch.autograd.grad(
                        value.sum(),
                        points,
                        retain_graph=index < n_metrics - 1,
                        allow_unused=True,
                    )
                    row_summed: list[npt.NDArray[np.float64] | None] = []
                    for gradient, offset in zip(
                        grad_tuple, filled, strict=True
                    ):
                        if gradient is None:
                            row_summed.append(None)
                        else:
                            grad_np = gradient.detach().cpu().numpy()
                            along = grad_np.reshape(n_points, *offset.shape)[
                                n_baseline:
                            ]
                            row_summed.append(
                                np.tensordot(weights, along, axes=1)
                            )
                    metric_summed.append(row_summed)
            for index, found in enumerate(metric_summed):
                for position, (
                    summed,
                    offset,
                    gone,
                    held,
                    axes,
                ) in enumerate(
                    zip(
                        found,
                        filled,
                        missing,
                        gradients,
                        element_axes,
                        strict=True,
                    )
                ):
                    if summed is not None:
                        scaled = np.where(gone, 0.0, summed * offset)
                        if axes:
                            scaled = scaled.sum(axis=tuple(a + 1 for a in axes))
                        held[index, rows] = scaled[0]
                        if halved:
                            gap_parts[position][index] = scaled[1]
            if halved:
                gap[:, rows] = _by_column(
                    path.leaves,
                    layouts,
                    keys,
                    [part / n_steps for part in gap_parts],
                )
    for held in gradients:
        held /= n_steps
    by_column = _by_column(path.leaves, layouts, keys, gradients)
    item_values: dict[str, _typing.FloatArray] = {}
    for leaf, held in zip(path.leaves, gradients, strict=True):
        if not leaf.per_column:
            name = leaf.names[0]
            item_values[name] = (
                item_values[name] + held if name in item_values else held
            )

    def halves(
        values: _typing.FloatArray, index: _typing.IntArray, n: int
    ) -> _typing.FloatArray | None:
        """The two half-step sums of some features, as draws.

        Args:
            values: The features' attributions, shape
                (n_metrics, n_rows, n).
            index: The feature of each column, shape (n_columns,).
            n: The number of features.

        Returns:
            The sums of the odd and of the even steps, shape
            (n_metrics, n_rows, n, 2); ``None`` for no gap.
        """
        if not halved:
            return None
        half = _granularity.summed(gap, index, n)
        return np.stack([values + half, values - half], axis=-1)

    # A feature's attribution is the sum of its columns', by completeness;
    # so is a source column's, at the column level.
    by_feature = _granularity.summed(by_column, feature_of, len(names))
    explanation = Explanation(
        method,
        attributed,
        names,
        by_feature,
        full,
        base if method == "integrated_gradients" else None,
        path.stage,
        path.barriers,
        item_values or None,
        None if exact is None else full - exact,
        levels,
        sources=sources,
        draws=halves(by_feature, feature_of, len(names)),
        element_grids=_grids(described.values()),
    )
    if column_features is None or column_features[0] == names:
        return explanation
    column_names, column_levels, column_of, column_sources = column_features
    column_values = _granularity.summed(by_column, column_of, len(column_names))
    column_level = dataclasses.replace(
        explanation,
        feature_names=column_names,
        values=column_values,
        levels=column_levels,
        sources=column_sources,
        draws=halves(column_values, column_of, len(column_names)),
        element_grids=None,
    )
    return dataclasses.replace(explanation, columns=column_level)


def _item_sub_batch(leaves: Sequence[_steps.Leaf]) -> int | None:
    """Micro-batch size for item leaves in a gradient pass, or ``None``.

    Args:
        leaves: The path's input leaves.

    Returns:
        ``4`` when any item leaf has rank at least 3 (such as images or
        token embeddings), ``8`` for 1D sequence item leaves, or ``None``
        when every leaf is per-column tabular data.
    """
    item_leaves = [leaf for leaf in leaves if not leaf.per_column]
    if not item_leaves:
        return None
    if any(leaf.queries.ndim >= 3 for leaf in item_leaves):
        return 4
    return 8


def _flatten_tables(tables: Any) -> list[Any]:
    """Extracts tensor leaves from a nested table structure in order."""
    if isinstance(tables, (list, tuple)):
        found: list[Any] = []
        for item in tables:
            found.extend(_flatten_tables(item))
        return found
    return [tables]


def _concat_tables(parts: Sequence[Any]) -> Any:
    """Concatenates nested table structures as detached gradient leaves."""
    first = parts[0]
    if isinstance(first, (list, tuple)):
        return type(first)(
            _concat_tables([part[i] for part in parts])
            for i in range(len(first))
        )
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    joined = first if len(parts) == 1 else torch.cat(list(parts), dim=0)
    return joined.detach().requires_grad_()


def _chunk_table_gradients(
    path: _paths.Path,
    points: Sequence[Any],
    table_grads: Sequence[Sequence[Any]],
    weights: npt.NDArray[np.float64],
    n_baseline: int,
    count: int,
    sub_batch: int,
) -> list[list[npt.NDArray[np.float64] | None]]:
    """Backpropagates and contracts table gradients in micro-batches.

    Skips baseline path points (``[0 : n_baseline * count]``) and reduces
    each micro-batch directly across steps via ``weights`` into arrays of
    shape ``(len(weights), count, ...)`` so peak host memory does not grow
    with ``n_steps``.

    Args:
        path: The differentiable path from raw inputs to density inputs.
        points: Input leaf tensors of shape ``(total, ...)``.
        table_grads: Gradients with respect to flattened table leaves, one
            sequence per metric.
        weights: Step contraction weights, shape ``(n_weights, n_steps)``.
        n_baseline: Number of leading baseline path steps to skip.
        count: Number of rows in the current batch chunk.
        sub_batch: Maximum number of path points per encoder micro-batch.

    Returns:
        Step-contracted gradients as NumPy arrays of shape ``(len(weights),
        count, ...)`` (or ``None`` when unused), indexed
        ``[metric_index][leaf_index]``.
    """
    n_metrics = len(table_grads)
    n_points_total = len(points[0])
    accum: list[list[npt.NDArray[np.float64] | None]] = [
        [None] * len(points) for _ in range(n_metrics)
    ]
    halved = len(weights) > 1
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    for start in range(n_baseline * count, n_points_total, sub_batch):
        stop = min(start + sub_batch, n_points_total)
        sub_points = [p[start:stop].detach().requires_grad_() for p in points]
        sub_leaves = _flatten_tables(path.table(sub_points))
        active: list[tuple[int, list[Any], list[Any]]] = []
        for index, grads in enumerate(table_grads):
            pairs = [
                (leaf_out, grad_leaf[start:stop])
                for leaf_out, grad_leaf in zip(sub_leaves, grads, strict=True)
                if grad_leaf is not None and leaf_out.requires_grad
            ]
            if pairs:
                outputs = [pair[0] for pair in pairs]
                grad_outputs = [pair[1] for pair in pairs]
                active.append((index, outputs, grad_outputs))
        if not active:
            continue
        p_idx = np.arange(start, stop)
        step_idx = (p_idx // count) - n_baseline
        row_idx = p_idx % count
        for pos, (index, outputs, grad_outputs) in enumerate(active):
            found = torch.autograd.grad(
                outputs,
                sub_points,
                grad_outputs=grad_outputs,
                retain_graph=pos < len(active) - 1,
                allow_unused=True,
            )
            for leaf_idx, grad_leaf in enumerate(found):
                if grad_leaf is None:
                    continue
                grad_np = grad_leaf.detach().cpu().numpy()
                target = accum[index][leaf_idx]
                if target is None:
                    target = np.zeros(
                        (len(weights), count, *points[leaf_idx].shape[1:]),
                        dtype=grad_np.dtype,
                    )
                    accum[index][leaf_idx] = target
                w_all = weights[0, step_idx].reshape(
                    -1, *[1] * (grad_np.ndim - 1)
                )
                np.add.at(target[0], row_idx, grad_np * w_all)
                if halved:
                    w_half = weights[1, step_idx].reshape(
                        -1, *[1] * (grad_np.ndim - 1)
                    )
                    np.add.at(target[1], row_idx, grad_np * w_half)
    return accum


def _pass_means(
    path: _paths.Path,
    context: Any,
    leaves: Sequence[npt.NDArray[np.float64]],
) -> _typing.FloatArray:
    """The predicted means of some points, through a path's pass.

    Args:
        path: The path.
        context: The context's table, as ``path.table`` gives it.
        leaves: Each leaf's points, with one row per point.

    Returns:
        The means, shape (n,), computed without a graph.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    with torch.no_grad():
        query = path.table([_paths.tensor(points) for points in leaves])
        dist = path.density(query, context)
        if isinstance(dist, differentiable.TorchCategorical):
            raise RuntimeError(
                "expected continuous TorchDensity from regression path pass"
            )
        return dist.mean().numpy()


def _pass_probabilities(
    path: _paths.Path,
    context: Any,
    leaves: Sequence[npt.NDArray[np.float64]],
) -> _typing.FloatArray:
    """The predicted class probabilities of some points, through a path's pass.

    Args:
        path: The path.
        context: The context's table, as ``path.table`` gives it.
        leaves: Each leaf's points, with one row per point.

    Returns:
        The probabilities, shape (n, n_classes), computed without a graph.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    with torch.no_grad():
        query = path.table([_paths.tensor(points) for points in leaves])
        dist = path.density(query, context)
        if not isinstance(dist, differentiable.TorchCategorical):
            raise RuntimeError(
                "expected TorchCategorical from classifying path pass"
            )
        return dist.probabilities().numpy()


def _warn_of_ties(tables: list[Any], label: str) -> None:
    """Warns when the smoothed ranks meet a column with many ties.

    The smoothed rank spreads the step at each distinct context value over
    its neighbourhood. A value shared by many context rows is a large step,
    and the smoothed model departs most from the exact one around it.

    Args:
        tables: The context's tables that a ranking backend reads, each a
            tensor of shape (n_context, n_columns), as a path's ``ranked``
            gives them. A column that several tables share counts once.
        label: What smooths, for the warning.
    """
    shares: dict[bytes, float] = {}
    for table in tables:
        for column in table.detach().cpu().numpy().T:
            counts = np.unique(column, return_counts=True)[1]
            shares[column.tobytes()] = counts.max() / len(column)
    tied = [share for share in shares.values() if share >= _TIED_SHARE]
    if tied:
        _warnings.warn(
            f"{label} smooths the model's ranks of each query value among"
            f" the context's values; in {len(tied)} column(s) of the"
            f" model's input, one value fills at least {_TIED_SHARE:.0%} of"
            f" the context rows (up to {max(tied):.0%}), and around such a"
            " value the smoothed model departs most from the exact one, as"
            " Explanation.smoothing_gap shows",
            _warnings.LazyWarning,
        )


def _warn_of_barriers(path: _paths.Path, label: str) -> None:
    """Warns of each step that a gradient could not cross."""
    for barrier in path.barriers:
        _warnings.warn(
            f"{label} stops at the output of the step {barrier.step!r}, a"
            f" barrier to gradients: {barrier.reason}",
            _warnings.LazyWarning,
        )


def _check_baseline(
    baseline: npt.ArrayLike | None,
) -> _typing.FloatArray | None:
    """``baseline`` as a float row, checked; ``None`` stays ``None``.

    Args:
        baseline: The baseline as given.

    Returns:
        The baseline, float64, shape (n,), or ``None``.

    Raises:
        ValueError: If it is not a finite row of numbers.
    """
    if baseline is None:
        return None
    try:
        row = np.asarray(baseline, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"baseline must be numbers: {error}") from error
    if row.ndim != 1 or not np.isfinite(row).all():
        raise ValueError(
            f"baseline must be finite, one number per column: got {row}"
        )
    return row


def _origins(
    leaves: Sequence[_steps.Leaf],
    baseline: _typing.FloatArray | None,
    context: bool = False,
) -> list[_typing.FloatArray]:
    """The baseline of each row of each leaf: the point of no feature.

    Without ``baseline``, a leaf's own baselines, if it has them, or else
    the mean of its context. The mean skips a missing element, ``NaN`` in
    the leaf of a column of padded items; an element that no context row
    has takes the mean of all the elements that the context's rows have.

    Args:
        leaves: The leaves of a path.
        baseline: A checked row of numbers, or ``None`` as above.
        context: Whether the baselines are those of the context rows, which
            the path differentiates, not of the rows to explain.

    Returns:
        One array per leaf, of the shape of its rows to explain, or of its
        context rows with ``context``; a read-only view where every row
        has one baseline.

    Raises:
        ValueError: If a baseline is given and the leaves are not one
            table of its width.
    """
    if baseline is None:
        return [
            np.broadcast_to(
                _observed_mean(leaf.context),
                (leaf.context if context else leaf.queries).shape,
            )
            if leaf.baselines is None
            else leaf.baselines
            for leaf in leaves
        ]
    # The members of an ensemble each have a leaf of the same table.
    one_table = all(
        leaf.per_column and leaf.names == leaves[0].names for leaf in leaves
    )
    if not one_table:
        raise ValueError(
            "baseline applies when the features are the columns of one"
            " table; here they are several blocks, so leave it as None"
        )
    n_columns = leaves[0].queries.shape[1]
    if baseline.shape != (n_columns,):
        raise ValueError(
            f"baseline must be finite, of shape ({n_columns},): got {baseline}"
        )
    return [
        np.broadcast_to(
            baseline, (leaf.context if context else leaf.queries).shape
        )
        for leaf in leaves
    ]


def _observed_mean(context: _typing.FloatArray) -> _typing.FloatArray:
    """The mean of a leaf's context rows over the elements they have.

    Args:
        context: A leaf's context, shape (n_context, ...), with ``NaN`` for
            a missing element.

    Returns:
        The mean, shape (...); where no row has an element, the mean of
        every element the rows have.
    """
    observed = np.isfinite(context)
    if observed.all():
        return context.mean(axis=0)
    count = observed.sum(axis=0)
    total = np.where(observed, context, 0.0).sum(axis=0)
    fallback = total.sum() / max(count.sum(), 1)
    return np.where(count > 0, total / np.maximum(count, 1), fallback)


# A leaf's columns: their keys, descriptions, and the column of each
# element of an item, or None for a leaf of a table or a whole item.
_Layout = tuple[
    list[str], list[_granularity.Described], _typing.IntArray | None
]


def _layout(
    leaf: _steps.Leaf, expansions: Mapping[str, Any], stage: str | None
) -> _Layout:
    """The columns that a leaf's attributions are summed into.

    A leaf of a table gives a column per column. A leaf of items gives one
    column, the sum over each item's elements, or, if ``expand`` opens its
    source into elements, a column per element or patch.

    Args:
        leaf: A leaf of a path.
        expansions: The checked ``expand``.
        stage: The stage, for the errors.

    Returns:
        A tuple (keys, described, element_of): each column's key, which
        the same column of other leaves shares, and its description; and,
        for elements, the column of each element of an item, in C order.

    Raises:
        ValueError: If ``expand`` opens a column of items that has no
            fixed elements.
    """
    sources = leaf.sources or leaf.names
    if leaf.per_column:
        kinds = leaf.kinds or ("column",) * len(leaf.names)
        described = [
            _granularity.Described(name, source, kind)
            for name, source, kind in zip(
                leaf.names, sources, kinds, strict=True
            )
        ]
        return list(leaf.names), described, None
    (source,) = sources
    expansion = expansions.get(source)
    if expansion is None or expansion.how != "elements":
        return (
            list(leaf.names),
            [_granularity.Described(leaf.names[0], source, "items")],
            None,
        )
    where = "at the input" if stage is None else f"at={stage!r}"
    reason = None
    if leaf.element_ndim:
        reason = "its encoder reads each element as a vector, a token of a text"
    elif leaf.padded and any(
        part is not None and np.isnan(part).any()
        for part in (leaf.queries, leaf.context)
    ):
        reason = "its items have different lengths, so no fixed elements"
    if reason is not None:
        raise ValueError(
            f"expand[{source!r}]='elements' cannot be given {where}: {reason};"
            " expand it to 'embedding' at its embedding's stage instead"
        )
    names, element_of, grid = _granularity.element_features(
        source, leaf.queries.shape[1:], expansion.patch
    )
    described = [
        _granularity.Described(name, source, "elements", grid) for name in names
    ]
    return names, described, element_of


def _by_column(
    leaves: Sequence[_steps.Leaf],
    layouts: Sequence[_Layout],
    keys: Sequence[str],
    values: Sequence[_typing.FloatArray],
) -> _typing.FloatArray:
    """Each leaf's attributions, summed into its columns (:func:`_layout`).

    Leaves whose columns share a key, as the members of an ensemble do,
    add up.

    Args:
        leaves: The leaves of a path.
        layouts: Each leaf's layout.
        keys: Every column's key, in order.
        values: Each leaf's attributions, shape (n_metrics, n_rows, ...)
            with the leaf's trailing shape, an element's axes summed.

    Returns:
        The columns' attributions, shape (n_metrics, n_rows, n_columns).
    """
    index = {key: position for position, key in enumerate(keys)}
    columns = np.zeros((*values[0].shape[:2], len(keys)))
    for leaf, (names, _, element_of), held in zip(
        leaves, layouts, values, strict=True
    ):
        if leaf.per_column:
            parts = held
        else:
            flat = held.reshape(*held.shape[:2], -1)
            parts = (
                flat.sum(axis=-1, keepdims=True)
                if element_of is None
                else _granularity.summed(flat, element_of, len(names))
            )
        # One by one: a fancy-indexed add would keep one of two columns
        # with the same name.
        for k, key in enumerate(names):
            columns[..., index[key]] += parts[..., k]
    return columns


def _context_gradients(  # noqa: GS030 - scikit-learn's X, y.
    model: Any,
    X_context: pd.DataFrame,
    y_context: Any,
    X: pd.DataFrame,
    y: Any,
    named: bool,
    labels: _Labels,
    grid: grid_lib.Grid | None,
    attributed: tuple[Metric, ...],
    baseline: _typing.FloatArray | None,
    at: str | None,
    through_encoders: bool,
    *,
    classes: npt.NDArray[Any] | None = None,
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Gradient times input of every metric in the context's leaves.

    Context row ``r`` gets the sum over the elements ``j`` of its leaves of
    the metric's derivative in ``x_rj`` times ``x_rj - b_j``. Every
    row's metrics depend on the whole context, so each metric of each
    row takes a backward pass of its own, all through one forward pass per
    batch of ``_QUERY_BUDGET`` rows, which keeps one graph in memory.

    Args:
        model: A model fitted on ``X_context`` and ``y_context``.
        X_context: Its context, shape (n_context, n_columns).
        y_context: Its targets, shape (n_context,).
        X: The rows to explain, shape (n, n_columns).
        y: Their true targets, shape (n,).
        named: Whether the caller named the columns; see :func:`_table`.
        labels: The caller's labels of the context's and the rows' rows.
        grid: The grid on which the scores are computed.
        attributed: The metrics.
        baseline: The baseline ``b``, checked, or ``None`` for each leaf's
            own baselines or else the mean of its context (:func:`_origins`).
        at: The stage to differentiate in, or ``None``; see
            :func:`explain_context`.
        through_encoders: Whether the gradient goes through the encoders
            of a ``Tabularizer`` to the context's items.
        classes: Canonical ``classes_`` order when explaining a classifier,
            or ``None``.

    Returns:
        A tuple (values, full): each context row's attribution, shape
        (n_metrics, n, n_context), and the metrics of the rows, shape
        (n_metrics, n).

    Raises:
        sklearn.exceptions.NotFittedError: If the model is not fitted.
        ValueError: As :func:`lazy._paths.build` raises, if ``X_context``
            and ``y_context`` are not the model's context, if the baseline
            is not valid, or if torch's inference mode is on.
    """
    label = "method='gradient'"
    queries = _table(X, named, labels.rows)
    path = _paths.build(
        model,
        queries,
        _table(X_context, named, labels.context),
        y_context,
        label=label,
        at=at,
        items=through_encoders,
    )
    _warn_of_barriers(path, label)
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    differentiable.refuse_inference_mode(label)
    with torch.no_grad():
        ranked = path.ranked(
            path.table([_paths.tensor(leaf.context) for leaf in path.leaves])
        )
    if ranked:
        _warnings.warn(
            f"{label} takes the gradient in the context rows through the"
            " model's exact ranks of each value among the context's values,"
            " whose gradient is zero: the attributions miss what the ranks"
            " carry. Smoothing the context's ranks would change the model's"
            " predictions too much",
            _warnings.LazyWarning,
        )
    origins = _origins(path.leaves, baseline, context=True)
    offsets = [
        # A missing element of a context row gets 0.
        torch.from_numpy(np.nan_to_num(leaf.context - origin))
        for leaf, origin in zip(path.leaves, origins, strict=True)
    ]
    # A missing element gets 0, whatever gradient a step leaves in it.
    missing = [torch.from_numpy(np.isnan(leaf.context)) for leaf in path.leaves]
    contexts = [
        _paths.tensor(leaf.context).requires_grad_() for leaf in path.leaves
    ]
    n_context = len(y_context)
    values = np.zeros((len(attributed), len(y), n_context))
    full = np.empty((len(attributed), len(y)))
    distribution = model.predict_distribution(queries)
    remedy = _precision_remedy(model) + _rows_remedy(model)
    rounding = _rounding(model)
    classifies = isinstance(distribution, distributions.CategoricalDistribution)
    if (
        classifies
        and classes is not None
        and not np.array_equal(classes, distribution.classes)
    ):
        raise ValueError(
            f"{label} needs X_context and y_context to be the context the "
            f"model was fitted on: classes {list(classes)} != "
            f"{list(distribution.classes)}{remedy}"
        )
    predicted = None if classifies else distribution.mean()
    # Inside torch.no_grad() too, which would build no graph.
    with torch.enable_grad():
        for start in range(0, len(y), _QUERY_BUDGET):
            rows = slice(start, start + _QUERY_BUDGET)
            with torch.no_grad():
                query = path.table(
                    [_paths.tensor(leaf.queries[rows]) for leaf in path.leaves]
                )
            density = path.density(query, path.table(contexts))
            if isinstance(density, differentiable.TorchCategorical):
                assert isinstance(
                    distribution, distributions.CategoricalDistribution
                )
                got = distributions.CategoricalDistribution(
                    probabilities=density.probabilities().detach().numpy(),
                    classes=distribution.classes,
                    ordered=distribution.ordered,
                )
                _check_class_context(
                    label, got, distribution[rows], remedy, rounding
                )
            else:
                assert predicted is not None
                _check_context(
                    label,
                    y_context,
                    density.mean().detach().numpy(),
                    predicted[rows],
                    remedy,
                    rounding,
                )
            at_rows = torch.stack(
                _distribution_metrics(
                    density, y[rows], grid, attributed, classes=classes
                )
            )
            full[:, rows] = at_rows.detach().numpy()
            # One backward pass per metric of a row; the last frees the
            # graph.
            flat = at_rows.reshape(-1)
            n_queries = at_rows.shape[1]
            for index, value in enumerate(flat):
                found = torch.autograd.grad(
                    value,
                    contexts,
                    retain_graph=index < len(flat) - 1,
                    allow_unused=True,
                )
                which, row = divmod(index, n_queries)
                for gradient, offset, gone in zip(
                    found, offsets, missing, strict=True
                ):
                    if gradient is not None:
                        values[which, start + row] += (
                            (gradient.masked_fill_(gone, 0.0) * offset)
                            .reshape(n_context, -1)
                            .sum(dim=1)
                            .numpy()
                        )
    return values, full


def _precision_remedy(model: Any) -> str:
    """What a context error suggests for a model in mixed precision.

    Under ``mixed_precision`` on a GPU, a model's forward pass and its
    ``predict`` both compute in float16 or bfloat16, along different paths,
    so their means can differ by more than the context check's tolerance.

    Args:
        model: The fitted model, a pipeline that ends with one, or an
            ensemble of them.

    Returns:
        The suggestion, from ``"; "``, or ``""`` if no backend of the model
        runs in mixed precision.
    """
    if not any(getattr(b, "mixed_precision_", False) for b in _backends(model)):
        return ""
    return (
        "; the model predicts in mixed precision, whose rounding can exceed"
        " this check: fit it with mixed_precision=False"
    )


def _rows_remedy(model: Any) -> str:
    """What a context error suggests for a model behind a trained network.

    A pipeline whose adaptive reducer kept a network after a step of
    training fits its model on the rows of the context that the
    ``Tabularizer``'s ``context_rows_`` lists, not on every row. The
    members of an ensemble whose reducers split the rows differently fit
    their models on different rows, which no one context can be.

    Args:
        model: The fitted model, a pipeline, or an ensemble of them.

    Returns:
        The suggestion, from ``"; "``, or ``""`` if no ``Tabularizer`` of
        the model left its model fewer rows.
    """
    members = (
        model.estimators_
        if isinstance(model, ensemble.LazyEnsembleModel)
        else [model]
    )
    held = [_rows_left(member) for member in members]
    left = [rows for rows in held if rows is not None]
    if not left:
        return ""
    if len(left) < len(held) or any(
        not np.array_equal(rows, left[0]) for rows in left
    ):
        return (
            "; the members' trained reducers fitted their models on"
            " different rows of the context (their context_rows_), so no"
            " one X_context is every member's: give every member's reducer"
            " the same random_state, as the default does"
        )
    return (
        "; a Tabularizer that kept its trained network fitted the model on"
        " the rows of its context_rows_ alone, so give X_context and"
        " y_context of those rows"
    )


def _rows_left(member: Any) -> _typing.IntArray | None:
    """The rows of the context that a fitted member's model was fitted on.

    Args:
        member: A fitted member of a model.

    Returns:
        The rows that its trained reducers left it, sorted; ``None`` for
        every row, as for a member that is not a pipeline, a kept default
        or a network kept at step 0, which read no target, and a reducer
        pickled before ``context_rows_``.
    """
    if not isinstance(member, pipeline.LazyPipeline):
        return None
    rows = None
    for _, step in _paths._flattened(member)[0]:  # noqa: SLF001 - one reading of a pipeline's steps.
        if (
            isinstance(step, tabularizer_lib.Tabularizer)
            and getattr(step, "kept_", None) == "network"
            and getattr(step, "best_step_", 0) > 0
            and hasattr(step, "context_rows_")
        ):
            own = step.context_rows_
            rows = own if rows is None else np.intersect1d(rows, own)
    return rows


def _rounding(model: Any) -> float:
    """The context check's tolerance, as a fraction of the targets' scale.

    The largest any backend of the model allows
    (``_context_rounding``): under ``mixed_precision``, 2**-8 for float16
    and 2**-5 for bfloat16; else 1e-3.

    Args:
        model: The fitted model, a pipeline that ends with one, or an
            ensemble of them.

    Returns:
        The fraction.
    """
    return max(
        b._context_rounding()  # noqa: SLF001 - lazy's own backends.
        if hasattr(b, "_context_rounding")
        else _ensemble.CONTEXT_ROUNDING
        for b in _backends(model)
    )


def _backends(model: Any) -> list[Any]:
    """The backend models that a fitted model predicts with.

    A pipeline's last step, an ensemble's fitted members (``estimators_``,
    not the unfitted ``models``), each unwrapped from a ``LazyModel``.
    """
    if isinstance(model, pipeline.LazyPipeline):
        model = _paths._flattened(model)[1]  # noqa: SLF001 - one reading of a pipeline's steps.
    if isinstance(model, ensemble.LazyEnsembleModel):
        backends = []
        for member in model.estimators_:
            backends.extend(_backends(member))
        return backends
    return [getattr(model, "estimator_", model)]


def _check_context(
    label: str,
    y_context: _typing.FloatArray,
    means: _typing.FloatArray,
    predicted: _typing.FloatArray,
    remedy: str = "",
    rounding: float = _ensemble.CONTEXT_ROUNDING,
) -> None:
    """Refuses a pass that does not predict what the fitted model predicts.

    The forward pass's context is the caller's; predict's is the fit's.
    Their means agree to float32 rounding, far inside this tolerance, when
    they are the same context and every step's forward gives what its
    ``transform`` gives; for a model refitted on the same table, exactly.

    Args:
        label: What the errors name, as ``"method='shapley'"``.
        y_context: The caller's context targets, shape (n_context,).
        means: Some rows' means from a pass on the caller's context, shape
            (n,).
        predicted: Their means as the fitted model predicts them, shape
            (n,).
        remedy: What the error suggests after its reason, from ``"; "``;
            empty for nothing.
        rounding: The tolerance, as a fraction of the scale of
            ``y_context`` (its standard deviation plus its absolute mean);
            see :func:`_rounding`.

    Raises:
        ValueError: If ``predicted`` differs from ``means``.
    """
    tolerance = rounding * (np.std(y_context) + np.abs(np.mean(y_context)))
    if not np.allclose(means, predicted, rtol=0.0, atol=tolerance):
        raise ValueError(
            f"{label} needs X_context and y_context to be the"
            " context the model was fitted on: a pass of the model on them"
            " predicts means that differ from predict's by up to"
            f" {np.abs(means - predicted).max():.3g}{remedy}"
        )


def _check_class_context(
    label: str,
    got: distributions.CategoricalDistribution,
    expected: distributions.CategoricalDistribution,
    remedy: str = "",
    rounding: float = _ensemble.CONTEXT_ROUNDING,
) -> None:
    """Refuses a classifier check that disagrees with the fitted model."""
    if not np.array_equal(got.classes, expected.classes):
        raise ValueError(
            f"{label} needs X_context and y_context to be the context the "
            f"model was fitted on: classes {list(got.classes)} != "
            f"{list(expected.classes)}{remedy}"
        )
    if not np.allclose(
        got.probabilities, expected.probabilities, rtol=0.0, atol=rounding
    ):
        diff = float(np.abs(got.probabilities - expected.probabilities).max())
        raise ValueError(
            f"{label} needs X_context and y_context to be the context the "
            "model was fitted on: predicted probabilities differ by up to "
            f"{diff:.3g}{remedy}"
        )


def _format_target(value: Any) -> str:
    """Short text label for a context row's target value or class label."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (float, np.floating)):
        return f"{value:.3g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def _final_model(model: Any) -> Any:
    """Unwraps any outer :class:`~lazy.pipeline.LazyPipeline`."""
    while isinstance(model, pipeline.LazyPipeline):
        model = model.steps[-1][1]
    return model


def _is_classification_run(
    model: Any, y: Any, y_context: Any, *, uses_fitted: bool = False
) -> bool:
    """Whether an interp call explains a classifier."""
    end = _final_model(model)
    if uses_fitted:
        fitted_task = getattr(end, "task_", None)
        if fitted_task in ("regression", "classification"):
            return bool(fitted_task == "classification")
    probe = y if y_context is None else y_context
    if probe is None:
        return bool(
            isinstance(end, base.BaseDensityRegressor)
            and end._requested_task() == "classification"  # noqa: SLF001 - package-internal contract.
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (_warnings.LazyWarning, FutureWarning))
        if isinstance(end, base.BaseDensityRegressor):
            requested = end._requested_task()  # noqa: SLF001 - package-internal contract.
            task = _inputs.resolve_task(
                requested,
                probe,
                takes_task=end._takes_task(),  # noqa: SLF001 - package-internal contract.
            )
            if requested == "auto" and _inputs.is_boolean(probe):
                return bool(end._has_class_head())  # noqa: SLF001 - package-internal contract.
            return task == "classification"
        if sklearn_base.is_classifier(end):
            return True
        return _inputs.resolve_task("auto", probe) == "classification"


def _class_categorical_if_numeric(y: Any) -> Any:  # noqa: GS030 - y matches scikit-learn naming.
    """Wraps valid integer/float targets as categorical for classifier cuts."""
    if y is None or _inputs.are_classes(y):
        return y
    try:
        values = _inputs.class_values(y, warn=False)
        encoded = _inputs.encode_classes(values, len(values), warn=False)
    except (ValueError, TypeError):
        return y
    return pd.Categorical.from_codes(
        encoded.codes,
        categories=pd.Index(encoded.classes),
        ordered=encoded.ordered,
    )


def _fitted_class_info(model: Any) -> tuple[npt.NDArray[Any], bool]:
    """Reads ``classes_`` and ``ordered_`` from a fitted classifier."""
    end = _final_model(model)
    classes = getattr(end, "classes_", None)
    if classes is None:
        classes = getattr(model, "classes_", None)
    if classes is None:
        raise exceptions.NotFittedError(
            f"This {type(model).__name__} instance has no classes_; "
            "call 'fit' first"
        )
    ordered = bool(getattr(end, "ordered_", getattr(model, "ordered_", False)))
    return np.asarray(classes), ordered


def _class_codes(y: Any, classes: npt.NDArray[Any]) -> _typing.IntArray:  # noqa: GS030 - y matches scikit-learn naming.
    """Maps validated labels in ``y`` to column indices in ``classes``."""
    values = _inputs.class_values(y, warn=False)
    codes = pd.Index(classes, dtype=object).get_indexer(
        pd.Index(np.asarray(values), dtype=object)
    )
    if (codes < 0).any():
        unknown = list(dict.fromkeys(np.asarray(values)[codes < 0]))
        raise ValueError(
            f"y holds labels {unknown} not among classes {list(classes)}"
        )
    return codes.astype(np.intp)


def _check_class_targets(
    y: Any,
    n_rows: int,
    classes: npt.NDArray[Any],  # noqa: GS030 - y matches scikit-learn naming.
) -> Any:
    """Checks classifier targets against ``n_rows`` and ``classes``."""
    values = _inputs.class_values(y, n_rows)
    if pd.isna(np.asarray(values, dtype=object)).any():
        raise ValueError(
            "y contains missing classes (None or NaN); every row needs a label"
        )
    _class_codes(values, classes)
    return values


def _align_class_probabilities(
    distribution: distributions.CategoricalDistribution,
    classes: npt.NDArray[Any],
) -> _typing.FloatArray:
    """Aligns ``distribution.probabilities`` to ``classes``.

    Zero-fills any class missing from ``distribution.classes``.
    """
    if np.array_equal(distribution.classes, classes):
        return distribution.probabilities
    aligned = np.zeros((distribution.npdf, classes.size), dtype=np.float64)
    index = pd.Index(classes, dtype=object).get_indexer(
        pd.Index(distribution.classes, dtype=object)
    )
    if (index < 0).any():
        extra = list(dict.fromkeys(distribution.classes[index < 0]))
        raise ValueError(
            f"predicted classes {extra} are not among {list(classes)}"
        )
    aligned[:, index] = distribution.probabilities
    return aligned
