# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""From a table with columns of items to a table of numbers.

:class:`Tabularizer` encodes each column of a table that holds items
(images, spectra, texts, time series) with an encoder, and reduces all the
embeddings and the other columns together to a few columns. It is the
step before the model in a pipeline::

    tab = lazy.Tabularizer({"cutout": "image", "notes": "text"})
    model = lazy.make_pipeline(tab, lazy.LazyModel())
    model.fit(table, y)
"""

from __future__ import annotations

import abc
import collections
from collections.abc import Hashable, Iterable, Iterator, Mapping, Sequence
import copy
import dataclasses
import itertools
import math
import numbers
from typing import Any, ClassVar, TypeVar
import warnings

import array_api_compat
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import linalg
from scipy import sparse
from scipy import special
from scipy import stats
from sklearn import base as sklearn_base
from sklearn import preprocessing
from sklearn.utils import extmath
from sklearn.utils import validation

from lazy import _inputs as inputs_lib
from lazy import _steps
from lazy import _typing
from lazy import _warnings
from lazy.encoders import _adaptive
from lazy.encoders import _base
from lazy.encoders import registry
from lazy.models import _differentiable as differentiable
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _members

__all__ = ["Source", "Tabularizer"]

# The methods that project a source, and the prefix of their columns'
# names; ``reducer`` takes them too.
_FIXED = {"pca": "pc", "pls": "pls", "random": "rp"}

# The methods that select some of a source's columns, which pass raw.
_SELECT = ("corr", "qr", "leverage")

# The value of ``Source.columns`` that shares the budget.
_SHARE = "share"

# The label of the table among the sources, in warnings and names.
_TABLE_KEY = "table"

# The kind of a column's block of statistics, in its key among the sources
# and in its names, as ``poster__statistics__mean0``.
_STATISTICS = "statistics"
# The Tabularizer's default table.
_DEFAULT_TABLE = "corr"

# Modalities given a block of statistics under ``Tabularizer(statistics=True)``.
_DEFAULT_STATISTICS_MODALITIES: tuple[str, ...] = ("image", "spectrum")
# Keyword enabling statistics blocks across every registered modality.
_ALL_STATISTICS = "all"


def _statistics_name(modality: str) -> str:
    """Registry name of ``modality``'s default statistics encoder."""
    return f"{modality}_{_STATISTICS}"


def _resolve_statistics_modality(name: str) -> str:
    """Modality of a registered encoder name, default modality, or alias."""
    resolved = registry._DEPRECATED_ENCODERS.get(name, name)  # noqa: SLF001 - shared alias map.
    resolved = registry.DEFAULT_ENCODERS.get(resolved, resolved)
    if resolved not in registry.ENCODERS:
        known = [*registry.DEFAULT_ENCODERS, *registry.list_encoders()]
        raise _hub.unknown_name("encoder", name, known)
    return registry.ENCODERS[resolved].modality


def _check_statistics(
    value: object, name: str, *, allow_all: bool = False
) -> None:
    """Checks a setting of a block of statistics, as :class:`Source` says.

    Args:
        value: The setting.
        name: Where it was given, to start the error.
        allow_all: Whether ``"all"`` is allowed (only on ``Tabularizer``).

    Raises:
        ValueError: If it is none of the permitted values.
    """
    if isinstance(value, Source):
        if value.statistics not in (None, False):
            raise ValueError(
                f"{name} is the Source of a block of statistics, which has"
                f" no block of its own: statistics={value.statistics!r}"
            )
        if isinstance(value.encoder, (list, tuple)):
            raise ValueError(
                f"{name}: a block of statistics reads its column's items"
                " after the column's augmentations, so its encoder takes"
                f" none: encoder={value.encoder!r}"
            )
        return
    if isinstance(value, str) and value == _ALL_STATISTICS:
        if allow_all:
            return
        raise ValueError(
            f"{name}='all' is only valid on Tabularizer; pass"
            " statistics=True on a column's Source"
        )
    if not isinstance(value, (bool, str, _base.BaseEncoder)):
        allowed = "True, False, 'all', " if allow_all else "True, False, "
        raise ValueError(
            f"{name} must be {allowed}an encoder, its name or a"
            f" lazy.Source of the block: {value!r}"
        )


@dataclasses.dataclass(frozen=True)
class Source:
    """How a :class:`Tabularizer` encodes, weights and reduces a source.

    The sources are the columns of items, each one's embedding, and the
    table, the other columns. A value of the Tabularizer's ``columns`` is
    a Source or, for every default, what encodes the column alone;
    ``table`` is a Source or a shortcut for one. :doc:`/guide/encoders`
    explains the workflow.

    Attributes:
        encoder: What encodes a column of items, as ``columns`` takes it: a
            modality, the name of an encoder, an encoder, or a list of
            augmentations that ends with one of those. ``None`` for the
            table, which has no encoder.
        method: How the source is cut to its share of the budget.
            Projections make new columns: ``"pca"``, ``"pls"`` and
            ``"random"``, as the Tabularizer's ``reducer`` makes them.
            Selections keep some of the source's own columns, raw, as
            ``table="keep"`` passes them: ``"corr"`` those whose
            association with the ranks of the targets given to ``fit`` has
            the smallest p-value (Spearman's test for a number, the
            Kruskal-Wallis test for a category of the table); ``"qr"`` those
            that a column-pivoted QR of the standardized source picks
            first, ties in the columns' order; and ``"leverage"`` those of
            the largest rank-``k`` leverage. ``"qr"`` and ``"leverage"``
            read a category of the table as one unit of as many dimensions
            as its values less one, and score it per dimension. ``None``
            takes the Tabularizer's ``reducer``.
        columns: The source's budget: ``"share"`` (the default) shares
            ``n_columns`` with the other sources that share it; a positive
            integer reduces it alone to at most that many columns, which
            count against ``n_columns``, or passes it unchanged if it is no
            wider; ``None`` passes it unchanged, outside ``n_columns``.
        weight: The source's claim on the shared budget, its total
            variance, a finite number of at least 0; ``None`` takes its
            entry of the Tabularizer's ``weights``, or for a block of
            statistics its column's Source's ``weight`` if that is set.
            Only a source that shares the budget takes one.
        statistics: For a column of items, a block of statistics of its
            items beside its embedding, which is a source of its own:
            ``False`` for none; ``True`` for the statistics encoder of the
            column's modality, such as :class:`lazy.image.Statistics` with
            its defaults for images; an encoder, or its name, for another;
            or a Source of the block, whose ``encoder`` is that encoder
            (``None`` for the modality's) and which sets the block's method,
            budget and weight. A block reads the column's items after its
            augmentations. ``None``, the default, takes the Tabularizer's
            ``statistics``, which reaches columns of ``"image"`` and
            ``"spectrum"`` under ``True`` (or every modality under ``"all"``),
            and not a column whose encoder is already its modality's
            statistics encoder.

    Raises:
        ValueError: If ``method``, ``columns``, ``weight`` or
            ``statistics`` is not one of the values above, ``method`` is
            given beside ``columns=None``, which reduces nothing, or
            ``weight`` beside a ``columns`` other than ``"share"``, which
            shares no budget.
    """

    encoder: Any = None
    method: str | None = None
    columns: int | str | None = _SHARE
    weight: float | None = None
    statistics: Any = None

    def __post_init__(self) -> None:
        """Checks the settings, as the class says."""
        methods = (*_FIXED, *_SELECT)
        if self.method is not None and self.method not in methods:
            raise ValueError(
                f"Source's method must be None or one of {methods}:"
                f" method={self.method!r}"
            )
        if self.columns is not None and self.columns != _SHARE:
            # An int, so that a numpy integer budgets as one does.
            object.__setattr__(
                self,
                "columns",
                _base.positive_integer("Source's columns", self.columns),
            )
        if self.columns is None and self.method is not None:
            raise ValueError(
                "a Source with columns=None passes unchanged, so it takes no"
                f" method: method={self.method!r}"
            )
        weight = self.weight
        valid = weight is None or (
            isinstance(weight, numbers.Real)
            and not isinstance(weight, bool)
            and math.isfinite(weight)
            and weight >= 0
        )
        if not valid:
            raise ValueError(
                "Source's weight must be None or a finite number of at least"
                f" 0: weight={weight!r}"
            )
        if weight is not None and self.columns != _SHARE:
            raise ValueError(
                "a Source's weight only ranks its components within the"
                " shared budget, which a Source with"
                f" columns={self.columns!r} does not share; leave its weight"
                f" None: weight={weight!r}"
            )
        if self.statistics is not None:
            _check_statistics(self.statistics, "Source's statistics")


# The values of ``table`` that are shortcuts for a Source.
_TABLES = {
    "reduce": Source(),
    "keep": Source(columns=None),
    **{method: Source(method=method) for method in (*_FIXED, *_SELECT)},
}


@dataclasses.dataclass(frozen=True)
class _Plan:
    """How many columns each source of a fit may keep, and how.

    The sources are the columns of items fitted, in order, then the table
    if it is one.

    Attributes:
        passing: Whether each source passes unchanged.
        own: The cap of each source reduced on its own, by its place.
        shared: The budget that the other sources reduced share, ``None``
            for all their columns.
        methods: The method of each source: its own, or ``reducer``.
        weights: The weight of each source that its Source gives, by its
            place.
    """

    passing: list[bool]
    own: dict[int, int]
    shared: int | None
    methods: list[str]
    weights: dict[int, float]


_FITTED = (
    "encoders_",
    "augmentations_",
    "statistics_",
    "remainder_",
    "table_encoders_",
    "table_numeric_",
    "mean_",
    "scale_",
    "remainder_mean_",
    "remainder_scale_",
    "weights_",
    "noise_floor_",
    "history_",
    "best_step_",
    "kept_",
    "default_loss_",
    "context_rows_",
    "modalities_",
    "embedding_names_",
    "table_block_",
    "_positions",
    "_rest_names",
    "_map",
    "_context",
    "n_features_in_",
    "feature_names_in_",
)


class Tabularizer(sklearn_base.TransformerMixin, sklearn_base.BaseEstimator):
    r"""Encodes the columns of items, and reduces them with the others.

    Each column named in ``columns`` is encoded by its encoder, which a
    modality (``"image"``, ``"spectrum"``, ``"text"`` or ``"time"``, through
    :data:`~lazy.encoders.DEFAULT_ENCODERS`), the name of a registered
    encoder, or an encoder object names. A list gives the steps of
    :mod:`lazy.augment` that transform the column's items first, then its
    encoder, as ``[augment.Dihedral(), "image"]``.

    The output has at most ``n_columns`` columns, whatever the number of
    columns of items. Its sources are each embedding, each block of
    statistics, and the table: the other columns, as ``remainder`` gives
    them. Each column of each source is standardized, and each source gets
    principal components of its own. All the components of the sources
    that share the budget are then ranked together, by the variance each
    explains times its source's weight (``weights``), and the best are
    kept; every source keeps at least its first, if there is room. A
    source's share is how many of its components are kept, and its method
    cuts it to that share: by default the table keeps its columns most
    associated with the targets (``table="corr"``), and every other source
    its principal components, as ``reducer`` says. A source has only the
    components that its rows in the context span beyond the rounding of its
    precision, so sources with fewer in all give fewer columns, with a
    warning. With ``noise_floor=True``, an embedding of a column of items
    that shares the budget and is cut to its principal components has only
    those whose eigenvalue, on its standardized columns, exceeds its noise
    edge ``(1 + sqrt(m / (n - 1)))**2`` for its ``m`` columns that vary
    and ``n`` rows, and always its first. The table, the blocks of
    statistics, a source with a budget of its own and the sources of
    ``"pls"`` and ``"random"`` are ranked as without it.
    :doc:`/guide/encoders` gives the equations. Sources that have
    no more than ``n_columns`` columns between them pass unchanged: the
    embeddings with their encoders' names, and the table's columns as
    ``remainder`` gives them.

    A :class:`Source` sets one source's method, budget and weight: a value
    of ``columns``, or ``table``. A method that selects keeps that many of
    the source's own columns, raw; a source whose share covers its columns
    (the table's as ``remainder`` gives them, before ``categorical_encoder``
    encodes them) passes whole, and the columns of its share that it does
    not use go to the sources still sharing. A source with a budget of its
    own, ``columns=k``, is reduced alone to at most ``k`` columns, or passes
    unchanged if it is no wider, and the others share what is left of
    ``n_columns``. A source with ``columns=None`` passes unchanged, outside
    ``n_columns``. The reduced columns come first, then the embeddings and
    the table that pass unchanged or selected.

    A column of items may have a block of statistics of its items beside
    its embedding (``statistics``, or its :class:`Source`'s), such as
    :class:`lazy.image.Statistics` of its images or
    :class:`lazy.spectrum.Statistics` of its spectra; by default, each
    column of images or spectra has one. The block is a source of its own,
    standardized, weighted, budgeted and cut as any other: by its Source's
    method, or else by ``reducer``, as an embedding is, whatever the
    table's. Its
    columns are named ``<column>__statistics__<name>``, as
    ``poster__statistics__mean0``, and ``<column>__statistics__pc0``
    onwards when reduced. Beside a block, an encoder may leave some of its
    columns to it: :class:`lazy.image.Pretrained` with ``append=None``
    keeps no statistic in its embedding, and the bounds of its stretch at
    ``"item"`` or the fraction clipped at ``"context"`` join the block, as
    ``stretch_low0`` or ``stretch_clipped0`` onwards.

    ``table="keep"`` is ``table=Source(columns=None)``: the table is no
    source, the embeddings alone share the ``n_columns`` columns, and the
    table's columns follow them unchanged, as ``remainder`` gives them,
    each keeping its type, a category and a missing value too, for the
    model to read as it reads a table without a Tabularizer. A table that
    is selected keeps its columns' types likewise.

    Each reduced column of an embedding belongs to one column of items. A
    missing item is therefore ``NaN`` in its own columns alone, which the
    models read as missing features, and its row keeps what its other
    items say. It is left out of the fit of its embedding. A missing or
    infinite value of a reduced table is read as its column's mean.

    The output is a DataFrame with the index of ``X`` and the names of
    :meth:`get_feature_names_out`. The reduced columns are float64, and a
    column of the table that passes unchanged keeps its type.
    ``set_output``, for example with ``transform="polars"``, converts it
    to another container.

    The encoders are frozen. The standardization and the principal
    components are fitted on the rows given to ``fit``, the context, and
    a row's output depends on that row alone.

    ``"pls"`` and ``"random"`` reduce each source in its place, as linear
    maps of the standardized source that train nothing. ``"pls"`` keeps
    partial least squares directions (PLS1, by NIPALS), whose scores covary
    most with the targets given to ``fit``. Each source keeps the fewest
    components whose cross-validated ``Q^2``, over five folds of its rows
    shuffled from ``random_state``, is within one standard error of the
    largest, ranked by each one's share of that ``Q^2`` times the source's
    total weight. A source keeps no column, with a warning, if that ``Q^2``
    is not more than one standard error above 0 or it has fewer than 20
    rows; if it keeps no column of any source it reduces, though the budget
    gives one of them room, those sources are reduced by PCA instead, with a
    warning, whatever passes, is kept or is selected beside them. An
    embedding is fitted on the targets of its rows that have an item.
    ``"random"`` keeps orthonormal directions drawn at random from
    ``random_state``, and shares the columns among the sources in proportion
    to their weights; a source narrower than its share keeps all its
    columns, and the rest go to the others. A source's own budget bounds the
    components that ``"pls"`` cross-validates, and keeps the first
    directions of ``"random"``. A selection takes its share from the
    principal components' variance, so it counts as ``"pca"`` here. The
    sources that share the budget rank their components by their method's
    score when they all have one, ``"pls"``, ``"random"`` or ``"pca"``; when
    they have several, all rank by the principal components' variance, and
    each source's share is then cut by its own method, so ``"pls"`` may keep
    fewer columns than its share, with a warning, and the rest go to no
    other source. ``"corr"`` falls back to PCA, with a warning, when ``fit``
    gets no targets.

    ``reducer="mlp"``, or a torch module, makes the reduction adaptive:
    a network that :meth:`lazy.pipeline.LazyPipeline.fit` trains through
    the frozen model that follows (:class:`~lazy.encoders.AdaptiveReducer`).
    It trains weights, so it is opt-in. ``"mlp"`` fits the default
    reduction first, each source cut by its own method as ``"pca"`` cuts
    it, except that the sources that share the budget are reduced even
    when they fit in it. Its network reads every source at its full
    width, the standardized embeddings and columns of the table, and
    gives as many columns as the default does within ``n_columns``; the
    Tabularizer keeps the network only if it beats the default on the
    validation queries, and the default otherwise (:attr:`kept_`); a kept
    network's model reads every row of the context but the training
    queries (:attr:`context_rows_`). Outside
    a ``LazyPipeline`` it gives the default. A :class:`Source` beside it
    sets the default's method and budget of its source, which the
    ``"separate"`` network follows; a column of items cannot pass
    unchanged (``columns=None``). A module reads the standardized sources
    and the mask of the items a row has, gives every output column, and
    starts as given, which is also what it gives outside a
    ``LazyPipeline``; a :class:`Source` beside it sets no method and no
    budget. With ``table="keep"`` an adaptive reducer reads no column of
    the table, and the model reads the table's columns beside its output,
    in training too, so they must be numeric.

    Attributes:
        columns: Column name (or position, for an array) -> what encodes
            it: a modality, an encoder name or an encoder, or a list of
            augmentations that ends with one of those; or a
            :class:`Source`, which holds that as its ``encoder`` beside the
            column's method, budget, weight and block of statistics.
        n_columns: The most output columns, a positive integer, of the
            sources that share it and those with a budget of their own; the
            sources with ``columns=None``, such as the table with
            ``table="keep"``, pass outside it. ``None`` keeps every column
            of the sources that share it.
        table: What becomes of the table, the columns not in ``columns``
            as ``remainder`` gives them: a :class:`Source`, or a shortcut
            for one. ``"corr"``, the default, is ``Source(method="corr")``,
            which shares the ``n_columns`` columns with the embeddings and
            keeps the table's columns most associated with the targets, raw;
            ``"reduce"`` is ``Source()``, cut by ``reducer``; ``"pca"``,
            ``"pls"``, ``"random"``, ``"qr"`` and ``"leverage"`` are
            ``Source(method=...)``; and ``"keep"`` is
            ``Source(columns=None)``, which passes its columns unchanged
            after the reduced columns, outside the budget.
        statistics: The block of statistics of each column whose
            :class:`Source` sets none, as a Source's ``statistics`` takes
            it: ``True`` (the default) for images and spectra, ``False`` for
            none, ``"all"`` for every modality with a registered statistics
            encoder, an encoder or its name, or a Source of the block.
            Passing an encoder, its name, or a ``Source`` with a non-``None``
            ``encoder`` scopes the Tabularizer-level block to columns of that
            encoder's modality alone (dropping defaults on other modalities
            and opting in matching text or time-series columns), whereas a
            ``Source`` with ``encoder=None`` keeps the ``("image", "spectrum")``
            defaults. Columns whose encoder is already that modality's
            statistics encoder (such as ``"image_statistics"`` or
            ``"spectrum_statistics"``) never get a duplicate block, and text
            or time-series columns get one otherwise only through their own
            ``Source`` or ``statistics="all"``. The statistics encoder of
            images reads each image as a file, a Pillow image or an array of
            shape (height, width) or (height, width, channels); a column of
            other items, such as arrays with the channels first, raises a
            ``ValueError`` at ``fit`` unless its block is ``False``.
        weights: The share of each source in the budget: ``"equal"``
            ranks the components as if every source had the same total
            variance, 1, whatever its width; ``None`` leaves every
            standardized column at variance 1, so that a wider source
            takes more of the budget; a list gives each source its total
            variance: one entry per column of items, in the order of
            ``columns``, then one for the table, which is ignored when
            there is no table or ``table="keep"``; a column's entry is
            also its block of statistics'. A :class:`Source`'s ``weight``
            replaces its source's total variance, and a column's
            Source's is also its block's, unless the block's Source sets
            its own or a budget of its own.
        reducer: What reduces the weighted sources whose :class:`Source`
            sets no method: ``"pca"``, the
            principal components; ``"pls"``, the partial least squares
            directions of each source, which read the targets given to
            ``fit``; ``"random"``, random orthonormal directions of each
            source; ``"mlp"``, a network that reads every source and is
            trained through the model, kept if it beats the default
            reduction, the sources cut as ``"pca"`` cuts them but that
            those sharing the budget are always reduced; a
            ``torch.nn.Module`` from the embeddings, the table and the
            mask to every output column, trained likewise; or an
            :class:`~lazy.encoders.AdaptiveReducer`, which also holds the
            settings of the training and the network's design. An
            adaptive reducer always reduces, to at most ``n_columns``
            columns. It removes no information before its network sees
            it: a source's method and budget set the default's cut, and so
            the network's width, while the network reads every column of
            every source, and only a table that passes unchanged by
            ``columns=None`` passes beside it; to leave a column out, drop
            it from ``X``.
        noise_floor: Whether each embedding of a column of items that
            shares the budget and is cut to its principal components
            (``"pca"``) keeps only those above its noise edge, as the
            Marchenko-Pastur law places it for its columns and rows, and
            always its first; the others go to the sources still sharing
            the budget. ``False`` (the default) keeps every component that
            the rows span. The table, under any ``table``, the blocks of
            statistics, a source with a budget of its own, and the
            sources of ``"pls"`` and ``"random"`` are ranked as without
            it. It acts only when the sources overflow the budget: those
            that fit in it pass whole. It is a heuristic for the budget of
            a small context, not a test against noise: the edge's unit is
            the columns' mean variance, so it cuts real directions when a
            few dominate, as :doc:`/guide/encoders` shows.
        remainder: What becomes of the columns not in ``columns`` before
            they form the table: ``"passthrough"`` keeps them, ``"drop"``
            drops them, and a transformer transforms them, as in
            :class:`~sklearn.compose.ColumnTransformer`; a transformer
            such as ``OneHotEncoder`` encodes columns that are not
            numeric.
        categorical_encoder: The encoder of each column of the table that
            is not numeric, which the reduction reads in its place; a copy
            is fitted per column. ``None`` is
            ``OneHotEncoder(min_frequency=0.01,
            handle_unknown="infrequent_if_exist")``: a column per category,
            the categories of less than 1% of the rows, and unseen ones,
            as one. A column that it makes ``k > 1`` columns of counts as
            one column in the reduction: each of its columns is scaled by
            ``1 / sqrt(k - 1)`` after standardizing. With no reduction,
            with ``table="keep"``, or selected, such columns pass unchanged,
            for the model to read as categories.
        random_state: The seed of the columns' augmentations: augmentation
            ``j`` of column ``k`` whose own ``random_state`` is still its
            default is seeded from ``SeedSequence([random_state, k, j])``;
            one given another seed keeps it. ``None`` leaves each
            augmentation its own seed. It also seeds the directions of
            ``reducer="random"``: those of the embedding of the column at
            place ``k`` of ``columns`` are drawn from
            ``SeedSequence([random_state, k])``, those of its block of
            statistics from ``SeedSequence([random_state, k, 1])``, and the
            table's from ``SeedSequence([random_state, len(columns)])``,
            ``None`` as 0; and so are the folds of ``reducer="pls"``.
        encoders_: The fitted encoder of each column of items, by the
            column's name, in the order of ``columns``.
        augmentations_: The fitted augmentations of each column of items,
            a list in their order, by the column's name.
        statistics_: The fitted encoder of the block of statistics of each
            column of items that has one, by the column's name.
        mean_: The mean of each column of the embeddings, side by side,
            shape (n_embedding_columns,).
        scale_: The standard deviation of each of those columns, of that
            shape.
        remainder_mean_: The mean of the finite values of each column of
            the table, shape (n_tabular,); empty when the table passes
            unchanged.
        remainder_scale_: Their standard deviation, 1 for a column that
            is constant or has no finite value, of that shape.
        noise_floor_: The embeddings whose components ``noise_floor``
            cut, keyed as :attr:`methods_`: each value is a pair (k,
            edge), the number of its principal components whose
            eigenvalue on its standardized columns exceeds ``edge``, its
            noise edge, at least 1. Its share is at most k. Empty when
            ``noise_floor`` is ``False``, or it cut none. A budget that
            the floor alone leaves short does not warn; this records it.
        weights_: The factor of each source, in the order of the keys of
            :attr:`methods_`: each column's embedding, then its block of
            statistics if it has one, and the table last if it is one;
            its square multiplies the variance of its components when
            ``"pca"`` ranks them, shape (n_sources,).
        table_block_: The table's place among the sources, as
            ``weights_`` and ``blocks_`` number them: after the sources of
            the columns of items.
        history_: Set when a pipeline trains the reducer: the mean loss of
            the training queries and of the validation queries that choose
            the best step before each step's update, one row per step from
            0 to the last step run, in the columns ``"train_nll"`` and
            ``"validation_nll"``, or ``"train_crps"`` and
            ``"validation_crps"``, by the reducer's ``objective``; the
            validation loss is ``NaN`` at a step that ran no validation.
        best_step_: Set with ``history_``: the network's best step, the
            row of ``history_`` with the lowest validation loss; 0 if none
            is finite.
        kept_: Set with ``history_``: ``"network"`` if the network of its
            best step is the reduction, or ``"default"`` if the default
            reduction is, the network having not beaten it. A module is
            always kept.
        default_loss_: Set with ``history_``: the default reduction's
            mean loss of the validation queries that decide whether the
            network is kept, which ``history_`` does not hold, in its
            units, the default fitted again without the validation
            queries, and its model reading the support rows and a draw of
            the training queries, as many more rows than the network's
            model reads as a kept default's model reads more than a kept
            network's; ``NaN`` for
            a module, which is compared with no
            default, and for a default that cannot be fitted again so,
            which is then kept with no network trained and no row of
            ``history_``.
        context_rows_: Set with ``history_``: the positions of the rows of
            the context that the pipeline's model reads as its context,
            sorted: every row if the default is kept, or the network at
            step 0, which read no target; else every row but the training
            queries, whose columns the network was fitted to their own
            targets. A method of :func:`lazy.interp.explain` that keeps
            the fitted pipeline, a gradient method or ``exact=False``,
            takes these rows as ``X_context`` and ``y_context``; one that
            refits it takes the whole context, which its refit splits
            again. A Tabularizer pickled before this attribute has none,
            and its pipeline's model read every row.
        remainder_: The fitted transformer of the other columns, or
            ``remainder`` itself for ``"passthrough"`` and ``"drop"``.
        modalities_: The modality of each column of items, such as
            ``"image"``, by the column's name, in the order of ``columns``.
        embedding_names_: The columns of each column's embedding,
            ``<column>__<name>`` with its encoder's names, then those of its
            block of statistics, ``<column>__statistics__<name>``, a list by
            the column's name, in the order of ``columns``.

    A fitted Tabularizer also gives :attr:`components_`,
    :attr:`offset_`, :attr:`blocks_` and :attr:`network_`, the reduction,
    :attr:`sources_`, what each output column reads, :attr:`origins_`,
    the source each comes from, :attr:`methods_`, how each source was cut,
    and :attr:`selected_`, the columns that each selection kept.
    """

    # Set by fit, declared for the type checker: the reduction, a
    # _Components, a _Module or a _Passthrough.
    _map: Any

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        columns: Mapping[Hashable, Any],
        *,
        n_columns: int | None = 120,
        table: str | Source = _DEFAULT_TABLE,
        statistics: Any = True,
        weights: str | Sequence[float] | None = "equal",
        reducer: Any = "pca",
        noise_floor: bool = False,
        remainder: Any = "passthrough",
        categorical_encoder: Any = None,
        random_state: int | None = None,
    ) -> None:
        self.columns = columns
        self.n_columns = n_columns
        self.table = table
        self.statistics = statistics
        self.weights = weights
        self.reducer = reducer
        self.noise_floor = noise_floor
        self.remainder = remainder
        self.categorical_encoder = categorical_encoder
        self.random_state = random_state

    # To a tensor of a table; a path of gradients starts inside, at the
    # leaves of :meth:`_leaves`.
    gradient_kind = "barrier"
    barrier_reason = "a Tabularizer takes a table of items, not their columns"

    @property
    def trains_through_model(self) -> bool:
        """Whether a pipeline trains this step through its model.

        :meth:`lazy.pipeline.LazyPipeline.fit` calls
        :meth:`_fit_through` on a step for which this is true.
        """
        return self._settings() is not None

    @property
    def keeps_sources(self) -> bool:
        """Whether attributions can keep this step as fitted.

        True unless ``remainder`` is a transformer, which may mix the
        tabular columns. Each reduced column then reads one column of
        items, and each kept tabular column is its input column; or,
        where :attr:`mixes_columns`, every output column reads every input
        column, which attributions handle as mixed.
        """
        return isinstance(self.remainder, str)

    @property
    def mixes_columns(self) -> bool:
        """Whether an output column can depend on several columns of items.

        True for a module and for an ``"mlp"`` network that mixes the
        sources (every design but ``"separate"``), which read every
        embedding, and every column of the table unless the table passes
        unchanged; false for ``"pca"``, ``"pls"`` and ``"random"``, and
        for the ``"separate"`` network, whose reduced columns each come
        from one column of items or from the table. Once fitted, it is
        that of the reduction kept: false when an ``"mlp"`` network kept
        the default.
        """
        reduction = self.__dict__.get("_map")
        if reduction is not None:
            return bool(reduction.mixes)
        settings = self._settings()
        return settings is not None and (
            _adaptive.is_module(settings.network)
            or settings.architecture != "separate"
        )

    def _settings(self) -> _adaptive.AdaptiveReducer | None:
        """The settings of an adaptive ``reducer``; ``None`` for a fixed one.

        The fixed reducers are ``"pca"``, ``"pls"`` and ``"random"``.

        Raises:
            ValueError: If ``reducer`` is none of the values documented.
        """
        reducer = self.reducer
        if isinstance(reducer, _adaptive.AdaptiveReducer):
            return reducer
        if _adaptive.is_module(reducer):
            return _adaptive.AdaptiveReducer(network=reducer)
        if isinstance(reducer, str) and reducer in _FIXED:
            return None
        if isinstance(reducer, str) and reducer == "mlp":
            return _adaptive.AdaptiveReducer()
        raise ValueError(
            "reducer must be 'pca', 'pls', 'random', 'mlp', a"
            f" torch.nn.Module or an AdaptiveReducer: {reducer=}"
        )

    @property
    def components_(self) -> _typing.FloatArray | None:
        """The directions kept, ``None`` if there are none.

        The principal components, the partial least squares rotations or
        the random directions, by ``reducer``: each output column is the
        product of one with the standardized sources, less
        :attr:`offset_`. Each is zero outside its own source, over the
        embeddings side by side and then the table, shape
        (n_columns_kept, n_embedding_columns + n_tabular); ``None`` when
        the sources pass unchanged or a module reduces them.
        """
        validation.check_is_fitted(self, "encoders_")
        return self._map.components

    @property
    def offset_(self) -> _typing.FloatArray | None:
        """What is subtracted from the projection, shape (n_columns_kept,).

        ``None`` with :attr:`components_`.
        """
        validation.check_is_fitted(self, "encoders_")
        return self._map.offset

    @property
    def blocks_(self) -> _typing.IntArray | None:
        """The source of each component kept, shape (n_columns_kept,).

        Its place among the sources, as :attr:`weights_` orders them; the
        table's is :attr:`table_block_`. ``None`` with :attr:`components_`.
        """
        validation.check_is_fitted(self, "encoders_")
        return self._map.blocks

    @property
    def network_(self) -> Any:
        """The adaptive reducer's network; ``None`` for a fixed reducer.

        For ``"mlp"``, float64 arrays by name, such as
        ``"hidden_weight"``, as :doc:`/guide/adapter` defines them, once a
        pipeline trained it and kept it, and ``None`` while the default is
        the reduction; for a module, a trained copy of it.
        """
        validation.check_is_fitted(self, "encoders_")
        return self._map.network

    @property
    def sources_(self) -> list[tuple[str | None, Any]]:
        """What each output column reads, a pair per column.

        The pairs are in the order of :meth:`get_feature_names_out`:
        ``("items", column)`` for one column of items, ``column`` as
        ``columns`` names it; ``("table", name)`` for a column of the table
        that passes unchanged or is selected, as all pass with
        ``table="keep"``, ``name`` as ``remainder`` gives it;
        ``("table", None)`` for a reduced column of the table, which reads
        all its columns; and ``(None, None)`` for a column of a module or
        of an ``"mlp"`` network that mixes the sources, which reads every
        source.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
        """
        validation.check_is_fitted(self, "encoders_")
        return self._map.sources(self._item_keys())

    @property
    def origins_(self) -> list[tuple[str | None, Any]]:
        """The source each output column comes from, a pair per column.

        The pairs are in the order of :meth:`get_feature_names_out`, and
        are the keys of :attr:`methods_`: ``("items", column)`` for a
        column of the embedding of a column of items, ``("statistics",
        column)`` for one of its block of statistics, ``("table", None)``
        for a column of the table, reduced or not, and ``(None, None)`` for
        a module's column, which reads every source. :attr:`sources_` gives
        ``("items", column)`` for both blocks of a column.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
        """
        validation.check_is_fitted(self, "encoders_")
        return self._map.origins(self._item_keys())

    @property
    def methods_(self) -> dict[tuple[str, Any], tuple[str, int | None]]:
        """How each source was cut, and how many output columns it gives.

        Keyed as :attr:`origins_` names a source: ``("items", column)``
        for the embedding of each column of items, in the order of
        ``columns``, each followed by ``("statistics", column)`` for its
        block of statistics if it has one, then ``("table", None)`` for
        the table, if it has columns. Each value
        is a pair (method, k): the method that cut the source, ``"pca"``,
        ``"pls"``, ``"random"``, ``"corr"``, ``"qr"`` or ``"leverage"``,
        or ``"pass"`` for a source that passes unchanged, and the number of
        output columns that come from it alone. The sources of a trained
        ``"mlp"`` network that was kept are ``"mlp"``, with the columns of
        each for ``"separate"`` and ``None`` for a design whose columns
        read every source; a module's are ``"module"``, with ``None``.
        Before the training, or when the default was kept, they are the
        default's. A fallback shows as the method that ran: ``"pca"`` for a
        ``"pls"`` that kept no column of any source, or a ``"corr"``
        fitted without targets.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
        """
        validation.check_is_fitted(self, "encoders_")
        return self._map.methods(self._item_keys(), len(self.remainder_mean_))

    @property
    def selected_(self) -> dict[tuple[str, Any], list[str]]:
        """The output columns of each source that a selection kept.

        Keyed as :attr:`methods_` is, for each source selected; each value
        lists the names of its columns, as :meth:`get_feature_names_out`
        gives them, from the first chosen. They reach the output in the
        source's own order. A source whose share covers its columns
        passes whole, and is not listed.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
        """
        validation.check_is_fitted(self, "encoders_")
        found: dict[tuple[str, Any], list[str]] = {}
        keys, names = self._item_keys(), self._source_names()
        for index, chosen in zip(
            getattr(self._map, "raw", ()),
            getattr(self._map, "raw_columns", ()),
            strict=False,
        ):
            if chosen is not None:
                found[keys[index]] = [names[index][j] for j in chosen]
        positions = getattr(self._map, "table_positions", None)
        if positions is not None:
            found["table", None] = _remainder_names(
                [self._rest_names[position] for position in positions]
            )
        return found

    def fit(self, X: Any, y: Any = None) -> Tabularizer:  # noqa: GS030 - scikit-learn's X, y.
        """Builds the encoders, and fits the reduction on the context.

        Each item is encoded once; :meth:`fit_transform` does the same work
        and returns the table.

        Args:
            X: The table: a DataFrame, or an array whose columns are named
                by position.
            y: The targets, one for each row, or ``None``; see
                :meth:`fit_transform`.

        Returns:
            The tabularizer itself.

        Raises:
            TypeError: If ``columns`` is not a mapping, or a value of it is
                neither text nor an encoder, nor a :class:`Source` with an
                encoder.
            UnknownNameError: If a text value is neither a modality nor a
                registered encoder.
            ValueError: If ``columns`` is empty, names a column that
                ``X`` does not have, or one named ``"table"`` beside a
                reduced table, ``n_columns`` is neither a positive integer
                nor ``None``, ``table``, ``weights``, ``reducer``,
                ``remainder`` or ``categorical_encoder`` is not valid, the
                budgets of the sources with their own exceed ``n_columns``
                or leave the others none, a module is given a
                :class:`Source` with a method or a budget of its own, or
                ``"mlp"`` a column of items with ``columns=None``, the
                embeddings to reduce have fewer than two rows with an item
                that is not missing, ``"pls"`` or ``"corr"`` reduces and
                ``y`` is given but is not one finite target per row,
                ``"pls"`` reduces without ``y``, an adaptive reducer passes
                the table unchanged and a column of it is not numeric, or
                two output columns would have one name.
        """
        self.fit_transform(X, y)
        # Only a pipeline's training uses it.
        self.__dict__.pop("_context", None)
        return self

    def fit_transform(self, X: Any, y: Any = None) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """Fits as :meth:`fit` does, and returns the table it encoded.

        If the step trains through the model, it keeps the embeddings of
        ``X`` for :meth:`_fit_through`, which takes them; a fit, a clone
        or a pickle drops them.

        Args:
            X: The table: a DataFrame, or an array whose columns are named
                by position.
            y: The targets, one for each row, or ``None``. Each encoder's
                ``fit`` gets them: a frozen encoder ignores them, and one
                that learns in ``fit``, such as a
                :class:`~lazy.encoders.Network` with ``train``, uses them.
                ``"pls"`` needs them when it reduces, and ``"corr"`` reads
                them.

        Returns:
            The table as :meth:`transform` returns it.

        Raises:
            TypeError: As :meth:`fit` raises it.
            UnknownNameError: As :meth:`fit` raises it.
            ValueError: As :meth:`fit` raises it.
        """
        self._reset()
        if not isinstance(self.columns, Mapping):
            raise TypeError(
                "columns must map a column to a modality, an encoder name or"
                f" an encoder; got {type(self.columns).__name__}"
            )
        if not self.columns:
            raise ValueError("columns must name at least one column")
        return self._fit_table(X, y)

    def _fit_table(self, X: Any, y: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """Fits as :meth:`fit_transform` does, on the columns it is given.

        The columns of items fitted are those of :meth:`_given`. With none,
        the table is the one source, reduced as it is beside embeddings;
        with ``table="keep"``, it passes unchanged. Each column of items
        fitted takes its own :class:`Source` from ``columns``, by its name.

        Args:
            X: The table, as :meth:`fit` takes it.
            y: The targets, as :meth:`fit_transform` takes them.

        Returns:
            The table as :meth:`transform` returns it.

        Raises:
            TypeError: As :meth:`fit` raises it.
            UnknownNameError: As :meth:`fit` raises it.
            ValueError: As :meth:`fit` raises it.
        """
        self._reset()
        self._check_parameters()
        packed, given = self._given(X)
        frame = _frame(packed)
        positions = [_position(frame, column) for _, column, _ in given]
        items, encoded = self._fit_items(frame, given, positions, y)
        rest = frame.drop(columns=frame.columns[positions])
        remainder = self.remainder
        if not isinstance(remainder, str):
            # A transformer has nothing to fit when no column is left.
            remainder = (
                sklearn_base.clone(self.remainder).fit(rest)
                if rest.shape[1]
                else "drop"
            )
        validation.validate_data(self, packed, skip_check_array=True)
        self.__dict__.update(items)
        self.modalities_ = {
            column: encoder.modality
            for column, encoder in self.encoders_.items()
        }
        self.remainder_ = remainder
        self._positions = positions
        try:
            blocks = self._split(encoded)
            del encoded
            kept = self._kept(rest)
            plan = self._plan_of(blocks, kept)
            reducing = (
                kept is not None
                and len(plan.passing) > len(blocks)
                and (not plan.passing[-1] or self._reads_table_whole())
            )
            if kept is not None and not reducing:
                if self.trains_through_model:
                    # The model reads the table beside the network in
                    # training, through its differentiable pass.
                    _numeric_values(kept.iloc[:0], self._passing_table())
                kept = None
            # A table that will pass unchanged is not read as numbers, so
            # a column the model reads but no encoder takes still passes.
            self.table_numeric_ = (
                [] if kept is None else _numeric_positions(kept)
            )
            self.table_encoders_ = (
                []
                if kept is None
                else _table_encoders(kept, self.categorical_encoder)
            )
            others = self._others(rest)
            if others.shape[1] and "table" in map(str, self.encoders_):
                raise ValueError(
                    "columns names a column of items 'table', which is the"
                    " name of the source of the other columns; rename it, or"
                    " set remainder='drop'"
                )
            self._rest_names = self._names_of(rest)
            self.__dict__.update(
                self._fit_reduction(
                    blocks, others, self._weights_of(given), y, plan
                )
            )
            names = pd.Index(self.get_feature_names_out())
            if names.has_duplicates:
                raise ValueError(
                    "the output would name several columns"
                    f" {sorted(set(names[names.duplicated()]))}; rename a"
                    " column of items or of the table"
                )
            table = self._table(self._reduced(blocks, others), rest)
        except Exception:
            self._reset()
            raise
        if self.trains_through_model:
            # For _fit_through, which then encodes no item of X again.
            self._context = (X, blocks, rest)
        return table

    def _check_parameters(self) -> None:
        """Checks the parameters that a fit reads before the columns.

        Raises:
            ValueError: If ``categorical_encoder``, ``n_columns``,
                ``noise_floor``, ``random_state``, ``remainder``,
                ``statistics`` or ``table`` is not valid, a module is
                given a :class:`Source` with a method or a budget of its
                own, or ``"mlp"`` a column of items or a block of
                statistics with ``columns=None``.
        """
        table = self._table_source()
        _check_statistics(self.statistics, "statistics", allow_all=True)
        self._statistics_modalities()
        if self.categorical_encoder is not None and not (
            hasattr(self.categorical_encoder, "fit")
            and hasattr(self.categorical_encoder, "transform")
        ):
            raise ValueError(
                "categorical_encoder must be None or a transformer with fit"
                f" and transform: {self.categorical_encoder!r}"
            )
        if isinstance(self.n_columns, Mapping):
            raise ValueError(
                "n_columns must be a positive integer or None; give a source"
                " a budget of its own with lazy.Source(columns=...) in"
                f" columns or table: n_columns={self.n_columns!r}"
            )
        if self.n_columns is not None:
            _base.positive_integer("n_columns", self.n_columns)
        if self.random_state is not None:
            validation.check_scalar(
                self.random_state, "random_state", numbers.Integral, min_val=0
            )
        if not isinstance(self.noise_floor, (bool, np.bool_)):
            raise ValueError(
                f"noise_floor must be True or False: {self.noise_floor=}"
            )
        plain = isinstance(self.remainder, str) and self.remainder in (
            "passthrough",
            "drop",
        )
        if not plain and not hasattr(self.remainder, "fit_transform"):
            raise ValueError(
                "remainder must be 'passthrough', 'drop' or a transformer:"
                f" {self.remainder=}"
            )
        settings = self._settings()
        if settings is None:
            return
        # An adaptive reducer reads every source it reduces at once.
        specs = {"statistics": self.statistics}
        for column, spec in self.columns.items():
            if isinstance(spec, Source):
                specs[f"columns[{column!r}]"] = spec
                specs[f"columns[{column!r}].statistics"] = spec.statistics
        sources = {
            name: spec
            for name, spec in specs.items()
            if isinstance(spec, Source)
        }
        if not _adaptive.is_module(settings.network):
            # The network reads every source of the columns of items, and
            # the default it must beat reduces them, so none passes beside
            # both.
            passing = [
                name for name, spec in sources.items() if spec.columns is None
            ]
            if passing:
                raise ValueError(
                    "reducer='mlp' reads every source of the columns of"
                    f" items, so {passing} cannot pass unchanged with"
                    " columns=None; give it a budget of its own, or let it"
                    " share n_columns"
                )
            return
        own = [
            name
            for name, spec in sources.items()
            if spec.method is not None or spec.columns != _SHARE
        ]
        if table.method is not None or isinstance(table.columns, int):
            own.append("table")
        if own:
            default = (
                " (table='corr', the default)"
                if "table" in own and self.table == _DEFAULT_TABLE
                else ""
            )
            ways = []
            if "table" in own:
                ways.append(
                    "give the table table='reduce', for the module to read"
                    " it, or table='keep', for it to pass beside the module"
                )
            if own != ["table"]:
                ways.append(
                    "give the other sources' Source no method and"
                    " columns='share'"
                )
            advice = "; ".join(ways)
            raise ValueError(
                f"a module reduces every source together, so {own}{default}"
                f" can set no method and no budget of its own: {advice}"
            )

    def _table_source(self) -> Source:
        """The table's :class:`Source`, from ``table``.

        Raises:
            ValueError: If ``table`` is neither a Source without an
                encoder nor a shortcut for one.
        """
        if isinstance(self.table, Source):
            if self.table.encoder is not None:
                raise ValueError(
                    "the table has no encoder, so its Source takes none:"
                    f" encoder={self.table.encoder!r}"
                )
            if self.table.statistics not in (None, False):
                raise ValueError(
                    "the table has no items, so its Source takes no block of"
                    f" statistics: statistics={self.table.statistics!r}"
                )
            return self.table
        if isinstance(self.table, str) and self.table in _TABLES:
            return _TABLES[self.table]
        raise ValueError(
            f"table must be a lazy.Source or one of {list(_TABLES)}:"
            f" {self.table=}"
        )

    def _item_source(self, column: Hashable) -> Source:
        """The :class:`Source` of a column of items, from ``columns``.

        Args:
            column: A column of ``columns``.

        Returns:
            Its value if that is a Source; else a Source of every default.
        """
        spec = self.columns[column]
        return spec if isinstance(spec, Source) else Source()

    def _statistics_modalities(self) -> tuple[str, ...]:
        """Modalities that ``self.statistics`` adds a block of statistics to."""
        if self.statistics is False:
            return ()
        if (
            isinstance(self.statistics, str)
            and self.statistics == _ALL_STATISTICS
        ):
            return tuple(
                dict.fromkeys(
                    cls.modality
                    for name, cls in registry.ENCODERS.items()
                    if name == _statistics_name(cls.modality)
                )
            )
        target = (
            self.statistics.encoder
            if isinstance(self.statistics, Source)
            else self.statistics
        )
        if isinstance(target, _base.BaseEncoder):
            return (target.modality,)
        if isinstance(target, str):
            return (_resolve_statistics_modality(target),)
        return _DEFAULT_STATISTICS_MODALITIES

    def _statistics_reaches(self, encoder: _base.BaseEncoder) -> bool:
        """Whether ``self.statistics`` adds a block beside ``encoder``."""
        if encoder.modality not in self._statistics_modalities():
            return False
        stats_name = _statistics_name(encoder.modality)
        return not isinstance(encoder, registry.ENCODERS.get(stats_name, ()))

    def _statistics_of(
        self, column: Hashable, encoder: _base.BaseEncoder | None
    ) -> Source | None:
        """The :class:`Source` of a column's block of statistics, if any.

        Args:
            column: A column of ``columns``.
            encoder: Its encoder, used when checking whether
                ``self.statistics`` reaches the column's modality without
                duplicating its statistics encoder; ``None`` for a column
                known to have a block.

        Returns:
            The block's Source, whose ``encoder`` is ``None`` for the
            modality's statistics encoder; ``None`` if it has no block.
        """
        spec = self.columns[column]
        setting = spec.statistics if isinstance(spec, Source) else None
        if setting is None:
            if encoder is not None and not self._statistics_reaches(encoder):
                return None
            setting = (
                True
                if isinstance(self.statistics, str)
                and self.statistics == _ALL_STATISTICS
                else self.statistics
            )
        if setting is False:
            return None
        if setting is True:
            return Source()
        return setting if isinstance(setting, Source) else Source(setting)

    def _source_spec(self, key: tuple[str, Hashable]) -> Source:
        """The :class:`Source` of a source of the columns of items.

        A block of statistics without a method of its own takes
        ``reducer``, as an embedding does, whatever the table's method; one
        that shares the budget without a weight of its own takes its
        column's Source's, as it takes the column's entry of ``weights``.

        Args:
            key: The source's key, as :attr:`methods_` names it.

        Returns:
            Its Source.
        """
        of, column = key
        if of != _STATISTICS:
            return self._item_source(column)
        block = self._statistics_of(column, None)
        assert block is not None  # A block of statistics has a Source.
        weight = self._item_source(column).weight
        shares = block.columns == _SHARE
        if block.weight is None and shares and weight is not None:
            return dataclasses.replace(block, weight=weight)
        return block

    def _plan(self, widths: Sequence[int], n_table: int) -> _Plan:
        """How many columns each source of a fit may keep, and how.

        A source with a budget of its own takes it, or its width if that
        is less, and passes unchanged if it is no wider; one with
        ``columns=None`` passes unchanged and takes none. The others share
        what is left of ``n_columns``, and pass unchanged if their widths
        fit in it; an adaptive reducer never passes them.

        Args:
            widths: The width of each source of the columns of items, in
                the order of :meth:`_item_keys`.
            n_table: The number of the table's columns, as ``remainder``
                gives them, when it is a source; else 0.

        Returns:
            The plan.

        Raises:
            ValueError: If the budgets of the sources with their own add
                up to more than ``n_columns``, or leave no column for the
                others.
        """
        labels = self._source_labels()[: len(widths) + bool(n_table)]
        sizes = [*widths, n_table][: len(labels)]
        specs = [self._source_spec(key) for key in self._item_keys()]
        specs = [*specs, self._table_source()][: len(labels)]
        default = self.reducer if self._settings() is None else "pca"
        caps = {
            index: spec.columns
            for index, spec in enumerate(specs)
            if spec.columns != _SHARE
        }
        # What each source with a budget of its own takes of n_columns.
        taken = {
            index: min(cap, sizes[index])
            for index, cap in caps.items()
            if isinstance(cap, int)
        }
        own = {index: cap for index, cap in taken.items() if cap < sizes[index]}
        shared = (
            None
            if self.n_columns is None
            else self.n_columns - sum(taken.values())
        )
        pooled = [index for index in range(len(sizes)) if index not in caps]
        if shared is not None and shared < bool(pooled):
            room = (
                f"leaves none for {[labels[index] for index in pooled]}"
                if shared == 0
                else "is more than that"
            )
            raise ValueError(
                f"the sources with a budget of their own take"
                f" {sum(taken.values())} columns of"
                f" n_columns={self.n_columns}, which {room}"
            )
        adaptive = self._settings() is not None
        fits = shared is None or sum(sizes[i] for i in pooled) <= shared
        passing = [
            index not in own if index in caps else fits and not adaptive
            for index in range(len(sizes))
        ]
        return _Plan(
            passing,
            own,
            shared,
            [
                "pass" if unchanged else spec.method or default
                for spec, unchanged in zip(specs, passing, strict=True)
            ],
            {
                index: float(spec.weight)
                for index, spec in enumerate(specs)
                if spec.weight is not None
            },
        )

    def _plan_of(
        self, blocks: Sequence[Any], kept: pd.DataFrame | None
    ) -> _Plan:
        """The plan of a fit, from its embeddings and its table.

        Args:
            blocks: Each fitted column's embeddings, shape (n_rows, width).
            kept: The columns of the table, as ``remainder`` gives them,
                or ``None`` for none.

        Returns:
            What :meth:`_plan` gives: the table is a source unless it is
            kept out of the budget.
        """
        outside = self._table_source().columns is None
        n_raw = 0 if kept is None or outside else kept.shape[1]
        return self._plan([block.shape[1] for block in blocks], n_raw)

    def _reads_table_whole(self) -> bool:
        """Whether an ``"mlp"`` network reads the table, whatever covers it.

        The network reads every source but one that passes unchanged by
        ``columns=None``: a table that a selection or a budget of its own
        happens to cover is a source of the network, as one that it does
        not cover, and the default's columns of it set the network's.
        """
        settings = self._settings()
        return (
            settings is not None
            and not _adaptive.is_module(settings.network)
            and self._table_source().columns is not None
        )

    def _passing_table(self) -> str:
        """What passes the table unchanged, for the error of a category."""
        return (
            f"an adaptive reducer with table={self.table!r}, whose table"
            " passes whole beside the network and so reaches the model's"
            " differentiable pass in training,"
        )

    def _given(self, X: Any) -> tuple[Any, list[tuple[int, Hashable, Any]]]:  # noqa: GS030 - scikit-learn's X.
        """The table that a fit reads, and the columns of items it fits.

        Args:
            X: The table, as :meth:`fit` takes it.

        Returns:
            A tuple (table, given): the table as :meth:`_packed` gives it;
            and each column of items to fit, as (its position in
            ``columns``, its name, what encodes it), in that order.
        """
        return self._packed(X), [
            (index, column, spec)
            for index, (column, spec) in enumerate(self.columns.items())
        ]

    def _packed(self, X: Any) -> Any:  # noqa: GS030 - scikit-learn's X.
        """A table as the encoders read it: here, ``X`` itself.

        Args:
            X: A table, as :meth:`fit` or :meth:`transform` takes it.

        Returns:
            ``X``.
        """
        return X

    def _fit_items(
        self,
        frame: pd.DataFrame,
        given: Sequence[tuple[int, Hashable, Any]],
        positions: Sequence[int],
        y: Any,
    ) -> tuple[dict[str, Any], list[_typing.FloatArray]]:
        """Fits some columns' augmentations and encoders, and encodes them.

        Augmentation ``j`` of the entry at ``index`` of ``columns`` is
        seeded from ``SeedSequence([random_state, index, j])``, its
        encoder, after ``k`` augmentations, from ``SeedSequence([
        random_state, index, k])``, and the encoder of its block of
        statistics from ``SeedSequence([random_state, index, k + 1])``,
        whichever columns are fitted. A column read as its embedding
        (:meth:`_reads_items`) has no encoder of statistics.

        Args:
            frame: The table.
            given: The columns, each as (its position in ``columns``, its
                name, what encodes it).
            positions: Each column's position in ``frame``.
            y: The targets, one for each row of ``frame``, which each
                encoder's ``fit`` gets; or ``None``.

        Returns:
            A tuple (fitted, encoded): the fitted attributes
            ``encoders_``, ``augmentations_``, ``statistics_`` and
            ``embedding_names_`` of the columns, by name; and each column's
            encoding of ``frame``'s rows, as :meth:`_encoding` gives it, in
            the order of ``given``.

        Raises:
            ValueError: If a column's block of statistics takes the
                encoder of a modality that has none.
        """
        encoders, augmentations, statistics, names = {}, {}, {}, {}
        encoded = []
        for (index, column, spec), position in zip(
            given, positions, strict=True
        ):
            steps, encoder = _steps_of(column, spec, self.random_state, index)
            block = (
                self._statistics_of(column, encoder)
                if self._reads_items(column)
                else None
            )
            items = _read(encoder, steps, frame.iloc[:, position])
            for step in steps:
                items = step.fit_transform(items)
            moved: tuple[str, ...] = ()
            if block is not None:
                encoder, moved = encoder._beside_statistics(items)  # noqa: SLF001 - the encoders' contract.
            encoders[column] = encoder
            augmentations[column] = steps
            if block is not None:
                statistics[column] = _seeded(
                    _statistics_encoder(column, block, encoder, items),
                    self.random_state,
                    index,
                    len(steps) + 1,
                )
            parts = [encoder.fit_transform(items, y)]
            if block is not None:
                parts.append(statistics[column].fit_transform(items, y))
            names[column] = _names(
                column, encoder, statistics.get(column), moved
            )
            encoded.append(_joined(parts))
        return {
            "encoders_": encoders,
            "augmentations_": augmentations,
            "statistics_": statistics,
            "embedding_names_": names,
        }, encoded

    def _weights_of(
        self, given: Sequence[tuple[int, Hashable, Any]]
    ) -> str | Sequence[float] | None:
        """``weights`` of the columns of items fitted, and of the table.

        Args:
            given: The columns fitted, as :meth:`_given` gives them.

        Returns:
            ``weights``: every column of ``columns`` is fitted.
        """
        del given  # Unused: every column is fitted.
        return self.weights

    def _reads_items(self, column: Hashable) -> bool:
        """Whether a path of gradients can reach a column's items.

        Args:
            column: A column of items.

        Returns:
            True: :meth:`_leaves` then decides by its encoder and items.
        """
        del column  # Unused: every column holds items.
        return True

    def _reset(self) -> None:
        """Removes what a fit set: a failed fit leaves it unfitted."""
        for name in _FITTED:
            self.__dict__.pop(name, None)

    def __getstate__(self) -> dict[str, Any]:
        """The state to pickle, without the embeddings kept for training.

        Returns:
            The instance's attributes, but the context that
            :meth:`fit_transform` keeps for :meth:`_fit_through`.
        """
        state = dict(super().__getstate__())
        state.pop("_context", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle, one from before ``table`` or ``statistics`` too.

        Such a pickle lacks ``table``, which it gets as ``"reduce"``, or
        ``statistics`` or ``noise_floor``, which it gets as ``False``, as
        it was fitted; a fitted one gets no encoder of statistics,
        ``statistics_``, and no cut of the floor, ``noise_floor_``. One
        trained before :attr:`kept_` kept its network, which then started
        from the principal components, and compared it with no default:
        ``kept_`` is ``"network"`` and ``default_loss_`` ``NaN``. Its
        reduction keeps that network. One trained before
        :attr:`context_rows_` has none: its pipeline's model read every row
        of the context, which a refit no longer does for a kept network.

        Args:
            state: The pickled ``__dict__``.
        """
        state.setdefault("table", "reduce")
        state.setdefault("statistics", False)
        state.setdefault("noise_floor", False)
        if "encoders_" in state:
            state.setdefault("statistics_", {})
            state.setdefault("noise_floor_", {})
        if "history_" in state:
            state.setdefault("kept_", "network")
            state.setdefault("default_loss_", math.nan)
        super().__setstate__(state)

    def _layout(self) -> list[tuple[tuple[str, Hashable], int, slice]]:
        """Where each source of the columns of items is in their encodings.

        A column's encoding (:meth:`_encoding`) is its embedding, then its
        block of statistics, whose columns are those that
        ``embedding_names_`` names ``<column>__statistics__<name>``; a
        column read as a part of its embedding may lack either.

        Returns:
            For each source, in order: its key, as :attr:`methods_` names
            it; its column's place among the columns fitted; and its
            columns in the column's encoding.
        """
        found = []
        for place, (column, names) in enumerate(self.embedding_names_.items()):
            prefix = f"{column}__{_STATISTICS}__"
            own = sum(not str(name).startswith(prefix) for name in names)
            if own:
                found.append((("items", column), place, slice(0, own)))
            if own < len(names):
                found.append(
                    ((_STATISTICS, column), place, slice(own, len(names)))
                )
        return found

    def _item_keys(self) -> list[tuple[str, Hashable]]:
        """The key of each source of the columns of items, in order."""
        return [key for key, _, _ in self._layout()]

    def _source_names(self) -> list[list[str]]:
        """The names of the columns of each source of the columns of items."""
        return [
            self.embedding_names_[key[1]][span]
            for key, _, span in self._layout()
        ]

    def _split(self, encoded: Sequence[Any]) -> list[Any]:
        """The sources of the columns of items, from their encodings.

        Args:
            encoded: Each column's encoding, as :meth:`_encoding` gives it,
                in the order of ``encoders_``: numpy arrays or torch
                tensors of shape (n_rows, width).

        Returns:
            Each source's columns, in the order of :meth:`_item_keys`; a
            column's encoding itself when it is one source.
        """
        layout = self._layout()
        counts = collections.Counter(place for _, place, _ in layout)
        return [
            encoded[place] if counts[place] == 1 else encoded[place][:, span]
            for _, place, span in layout
        ]

    def _encoding(self, column: Hashable, items: Any) -> _typing.FloatArray:
        """A column's embedding of some items, then its block of statistics.

        Args:
            column: A column of items of the fit.
            items: Its items, as given.

        Returns:
            The encoding, shape (n_items, len(embedding_names_[column])).
        """
        items = self._augmented(column, items)
        parts = [self.encoders_[column].transform(items)]
        if column in self.statistics_:
            parts.append(self.statistics_[column].transform(items))
        return _joined(parts)

    def _fit_reduction(
        self,
        blocks: list[_typing.FloatArray],
        others: _typing.FloatArray,
        weights: str | Sequence[float] | None,
        y: Any,
        plan: _Plan,
    ) -> dict[str, Any]:
        """The fitted standardization, and the components kept or the module.

        The sources are each embedding, each block of statistics and the
        table, reduced as :doc:`/guide/encoders` states. An embedding or a
        block is fitted on its rows that have an item, and their targets
        for ``"pls"`` and ``"corr"``; the table on every row, with a value
        that is not finite at its column's mean.

        Args:
            blocks: Each source's columns of the context, in the order of
                :meth:`_item_keys`, shape (n_rows, width), a missing item's
                row all ``NaN``.
            others: The columns of the table, shape (n_rows, n_tabular).
            weights: ``weights``, of the columns of ``blocks``.
            y: The targets of the rows, shape (n_rows,), or ``None``; only
                ``"pls"`` and ``"corr"`` read them.
            plan: How many columns each source may keep, and how.

        Returns:
            The fitted attributes ``mean_``, ``scale_``,
            ``remainder_mean_``, ``remainder_scale_``, ``weights_`` and
            ``table_block_``, and the reduction, ``_map``, by name.

        Raises:
            ValueError: If ``weights`` or ``reducer`` is not valid, an
                embedding to reduce has fewer than two rows with an item,
                a module gives more columns than the budget it is left,
                ``"pls"`` reduces and ``y`` is not one finite target per
                row, or ``"corr"`` reduces and ``y`` is given but is not.
        """
        present = [~np.isnan(block).any(axis=1) for block in blocks]
        widths = [block.shape[1] for block in blocks]
        keys = self._item_keys()
        # Each source rounds at its own precision: an embedding or a block
        # of statistics at its encoder's, the table at float64. A column
        # read as its embedding has one encoder for both.
        encoders = [
            self.statistics_.get(column, self.encoders_[column])
            if of == _STATISTICS
            else self.encoders_[column]
            for of, column in keys
        ]
        epsilons = [
            *(float(np.finfo(encoder.precision).eps) for encoder in encoders),
            float(np.finfo(np.float64).eps),
        ]
        moments = [
            _finite_moments(block, eps)
            for block, eps in zip(blocks, epsilons[:-1], strict=True)
        ]
        table_mean, table_scale, varies = _finite_moments(others, epsilons[-1])
        n_tabular = others.shape[1]
        table_scale = table_scale * self._spread(n_tabular)
        # An encoded category counts as one column, as its scale makes it.
        n_numeric = len(self.table_numeric_)
        table_varying = int(varies[:n_numeric].sum())
        start = n_numeric
        for _, _, width in self.table_encoders_:
            table_varying += int(varies[start : start + width].any())
            start += width
        # A column that is constant has no variance to share.
        varying = [int(column_varies.sum()) for _, _, column_varies in moments]
        if n_tabular:
            varying.append(table_varying)
        # A column's entry of a list of weights is each of its sources'.
        places = {column: place for place, column in enumerate(self.encoders_)}
        factors, totals = _factors(
            weights,
            varying,
            len(places),
            plan.weights,
            [places[column] for _, column in keys] + [len(places)],
        )
        fitted: dict[str, Any] = {
            "mean_": np.concatenate([np.empty(0), *(m for m, _, _ in moments)]),
            "scale_": np.concatenate([np.ones(0), *(s for _, s, _ in moments)]),
            "remainder_mean_": table_mean,
            "remainder_scale_": table_scale,
            "weights_": factors,
            "noise_floor_": {},
            "table_block_": len(blocks),
        }
        # The columns of a table that passes beside the reduced columns.
        passing = plan.passing
        passed = (
            list(self._rest_names)
            if self._table_source().columns is None
            or (
                passing[len(blocks) :] == [True]
                and (n_tabular > 0 or not self._reads_table_whole())
            )
            else None
        )
        adaptive = self._settings()
        if adaptive is not None:
            adaptive.check()
        total = sum(widths) + n_tabular
        target = total if plan.shared is None else plan.shared
        # With no source to reduce, as when a refit of explain leaves out
        # every column of items beside a kept table, all pass, whatever the
        # reducer.
        names = self._source_names()
        if all(passing):
            fitted["_map"] = _Passthrough(
                [*itertools.chain(*names), *self._remainder_names()],
                [
                    *itertools.chain.from_iterable(
                        [key] * len(own)
                        for key, own in zip(keys, names, strict=True)
                    ),
                    *(("table", name) for name in self._rest_names),
                ],
            )
            return fitted
        if adaptive is not None and _adaptive.is_module(adaptive.network):
            fitted["_map"] = self._module_map(
                adaptive.network, blocks, others, fitted, passed, plan.shared
            )
            return fitted
        methods = list(plan.methods)
        targets = self._targets(methods, y, len(others))
        for rows, unchanged in zip(present, passing, strict=False):
            if rows.sum() < 2 and not unchanged:
                raise ValueError(
                    f"an embedding to reduce has {rows.sum()} rows with an"
                    " item that is not missing; it needs at least 2"
                )
        # The rows each source is fitted on: the table's are all of them.
        rows_of_source = list(present)
        if n_tabular:
            rows_of_source.append(np.ones(len(others), dtype=bool))
        starts = np.cumsum([0, *widths, n_tabular])
        # A source with no column that varies has nothing to share.
        totals = np.where(np.array(varying) > 0, totals, 0.0)
        # Each source's random directions are drawn by its column's place
        # in columns, and a block of statistics' by that and 1, the table's
        # after them, whichever columns are fitted.
        order = list(self.columns)
        seeds = [
            (order.index(column), *((1,) if of == _STATISTICS else ()))
            for of, column in keys
        ]
        seeds.append((len(order),))
        # The sources reduced: those that share the budget and those that
        # keep their own.
        reduced = [
            index for index in range(len(rows_of_source)) if not passing[index]
        ]
        pooled = [index for index in reduced if index not in plan.own]
        sources: dict[int, _typing.FloatArray] = {}
        for index in reduced:
            rows = rows_of_source[index]
            if index < len(blocks):
                mean, scale, _ = moments[index]
                sources[index] = (blocks[index][rows] - mean) / scale
            else:
                standardized = (others - table_mean) / table_scale
                sources[index] = np.where(
                    np.isfinite(standardized), standardized, 0.0
                )
        # The number of columns each source passes whole: the table's as
        # remainder gives them.
        sizes = [*widths, len(self._rest_names)]
        found: dict[tuple[int, str, int, bool], tuple[Any, ...]] = {}
        # The embeddings whose components the noise floor cut, by place, of
        # the methods of the last ranking: the components kept, the edge
        # that stopped them, and the components the rows span.
        cut: dict[int, tuple[int, float, int]] = {}

        def directions(
            index: int, kind: str, cap: int
        ) -> tuple[tuple[Any, Any], _typing.FloatArray]:
            """A source's directions by ``kind``, at most ``cap``, cached.

            The noise floor cuts those of an embedding that shares the
            budget and is cut to its principal components alone, and
            ``cut`` records it.
            """
            # A block of statistics and the table are columns made by hand,
            # and a budget of its own leaves no column to the others: the
            # floor leaves them whole.
            floored = (
                bool(self.noise_floor)
                and methods[index] == "pca"
                and index < len(keys)
                and keys[index][0] == "items"
                and index not in plan.own
            )
            if (index, kind, cap, floored) not in found:
                rows = rows_of_source[index]
                # Classes reach "corr" alone; "pls" reads numbers.
                center, components, scores, floor = self._directions(
                    kind,
                    sources[index],
                    None
                    if targets is None
                    else np.asarray(targets[rows], dtype=np.float64),
                    cap,
                    epsilons[index],
                    (factors[index], totals[index]),
                    seeds[index],
                    varying[index] if floored else None,
                )
                # A copy, which frees the rest of the decomposition.
                found[index, kind, cap, floored] = (
                    center,
                    components.copy(),
                    scores,
                    floor,
                )
            center, components, scores, floor = found[index, kind, cap, floored]
            if floor is None:
                cut.pop(index, None)
            else:
                cut[index] = floor
            return (center, components), scores

        while True:
            # Sources that share the budget by one projection rank by its
            # score; by several, by the principal components' variance, a
            # score of one unit. A selection's share comes from that
            # variance, so it counts as "pca".
            mixed = (
                len(
                    {
                        "pca" if methods[i] in _SELECT else methods[i]
                        for i in pooled
                    }
                )
                > 1
            )
            fits: dict[int, tuple[_typing.FloatArray, _typing.FloatArray]] = {}
            values: dict[int, _typing.FloatArray] = {}
            for index in reduced:
                kind = (
                    "pca"
                    if methods[index] in _SELECT or (mixed and index in pooled)
                    else methods[index]
                )
                fits[index], values[index] = directions(
                    index, kind, plan.own.get(index, target)
                )
            pool, budget, whole, (kept, scores_of, owners, numbers) = (
                _allocated(
                    reduced,
                    values,
                    varying,
                    pooled,
                    plan.own,
                    target,
                    sizes,
                    methods,
                )
            )
            first = (kept, owners)
            shares: dict[int, int] = {}
            if mixed:
                # Each source's share is then a budget of its own, which a
                # projection other than PCA fills by its own method.
                counts = collections.Counter(np.array(owners)[kept].tolist())
                shares = {index: counts[index] for index in pool}
                for index, share in shares.items():
                    if share and methods[index] in ("pls", "random"):
                        fits[index], values[index] = directions(
                            index, methods[index], share
                        )
                kept, scores_of, owners, numbers = _ranked(
                    reduced, values, varying, [], {**plan.own, **shares}, 0
                )
            owned = np.array(owners, dtype=int)
            pls = {index for index in reduced if methods[index] == "pls"}
            # The sources of "pls" that the budget gives room, a share or a
            # budget of their own.
            roomy = pls & set(owned[kept].tolist())
            if pls:
                # A component that predicts nothing out of fold is left out.
                kept = kept[
                    (np.array(scores_of)[kept] > 0)
                    | ~np.isin(owned[kept], list(pls))
                ]
            chosen = {
                index: self._selected_columns(
                    index == len(blocks),
                    methods[index],
                    sources[index],
                    int((owned[kept] == index).sum()),
                    None if targets is None else targets[rows_of_source[index]],
                    moments[index][2] if index < len(blocks) else varies,
                )
                for index in reduced
                if methods[index] in _SELECT
                and index not in whole
                and (owned[kept] == index).any()
            }
            # The shares of a mixed pool that "pls" fills in part, and the
            # columns that the pool keeps; one it fills not at all, the
            # warning of _warn_unpredictive names.
            unfilled = {
                index: (int((owned[kept] == index).sum()), share)
                for index, share in shares.items()
                if methods[index] == "pls"
                and 0 < (owned[kept] == index).sum() < share
            }
            filled = int(np.isin(owned[kept], pool).sum())
            # The components that project, which the reduction keeps.
            kept = kept[~np.isin(owned[kept], [*chosen, *whole])]
            raw = [
                index
                for index in range(len(blocks))
                if passing[index] or index in whole or index in chosen
            ]
            # PLS keeps no column of any source it reduces, whatever passes,
            # is kept or is selected beside them, though the budget gave
            # one of them room.
            fallback = bool(roomy) and not np.isin(owned[kept], list(pls)).any()
            if pls:
                self._warn_unpredictive(
                    owners,
                    scores_of,
                    [int(rows.sum()) for rows in rows_of_source],
                    pls,
                    fallback=fallback,
                )
            if not fallback:
                break
            # The sources that PLS cut to none are reduced by PCA instead.
            methods = [
                "pca" if method == "pls" else method for method in methods
            ]
        labels = [*keys, ("table", None)]
        fitted["noise_floor_"] = {
            labels[index]: (k, edge) for index, (k, edge, _) in cut.items()
        }
        if "pls" not in methods:
            self._warn_short(*first, starts, pool, budget, plan, cut)
        elif unfilled:
            self._warn_unfilled(unfilled, filled, pool, budget)
        # Only the kept components get a row over all the sources.
        rows_of = np.zeros((len(kept), starts[-1]))
        offsets = np.empty(len(kept))
        blocks_kept = owned[kept]
        for row, (index, number) in enumerate(
            zip(blocks_kept, np.array(numbers)[kept], strict=True)
        ):
            mean, components = fits[index]
            rows_of[row, starts[index] : starts[index + 1]] = components[number]
            offsets[row] = mean @ components[number]
        table = len(blocks)
        if table in chosen:
            passed = [self._rest_names[i] for i in sorted(chosen[table])]
        elif table in whole:
            passed = list(self._rest_names)
        picks = tuple(chosen.get(index) for index in raw)
        kinds = []
        for index in range(table + 1):
            if index == table and not n_tabular:
                kinds.append("pass" if passed else "")
            elif index in whole or passing[index]:
                kinds.append("pass")
            else:
                kinds.append(methods[index])
        fitted["_map"] = _Components(
            rows_of,
            offsets,
            blocks_kept,
            starts,
            table_names=passed,
            raw=tuple(raw),
            raw_names=tuple(
                itertools.chain.from_iterable(
                    names[index]
                    if pick is None
                    else [names[index][j] for j in sorted(pick)]
                    for index, pick in zip(raw, picks, strict=True)
                )
            ),
            raw_columns=picks if any(p is not None for p in picks) else (),
            table_positions=None if table not in chosen else chosen[table],
            kinds=tuple(kinds),
        )
        return fitted

    def _targets(
        self, methods: list[str], y: Any, n_rows: int
    ) -> _typing.FloatArray | _typing.IntArray | None:
        """The targets that ``"pls"`` and ``"corr"`` read, checked.

        A ``"corr"`` source of a fit without targets is reduced by
        ``"pca"`` instead: ``methods`` is changed in place. Targets that
        are not numbers, such as strings, booleans or a pandas categorical,
        are classes, which ``"corr"`` reads and ``"pls"`` does not; numbers,
        integers too, are numbers.

        Args:
            methods: The method of each source.
            y: The targets given to ``fit``, or ``None``.
            n_rows: The number of rows of the context.

        Returns:
            The targets, shape (n_rows,): float64 numbers, or for classes
            that ``"corr"`` alone reads, each row's class as an integer
            from 0; ``None`` if no source reads them.

        Raises:
            ValueError: If ``"pls"`` reduces and ``y`` is not one finite
                number per row, or ``"corr"`` reduces and ``y`` is given but
                is not one finite number or one class per row.

        Warns:
            LazyWarning: If ``"corr"`` falls back to ``"pca"``.
        """
        labels = list(map(str, self._source_labels()))
        correlated = [index for index, m in enumerate(methods) if m == "corr"]
        if correlated and y is None:
            table = len(labels) - 1
            ways = ["pass y to fit"]
            if table in correlated:
                ways.append("set table='reduce'")
            if any(index != table for index in correlated):
                ways.append("give their Source another method")
            _warnings.warn(
                f"{self._method_origin('corr', correlated)} reads the"
                " targets, which fit was not given, so"
                f" {[labels[i] for i in correlated]} are reduced by 'pca'"
                f" instead; for 'corr', {', or '.join(ways)}",
                _warnings.LazyWarning,
            )
            for index in correlated:
                methods[index] = "pca"
        reader = "pls" if "pls" in methods else "corr"
        if reader not in methods:
            return None
        readers = [index for index, m in enumerate(methods) if m == reader]
        try:
            if reader == "corr" and inputs_lib.are_classes(y):
                codes = inputs_lib.encode_classes(y, n_rows, warn=False).codes
                # Numbered as the classes first appear, so that the sums
                # over the classes run in the order they always have.
                return pd.factorize(codes)[0].astype(np.intp)
            return inputs_lib.check_target(y, n_rows)
        except ValueError as error:
            each = (
                "one finite number per row"
                if reader == "pls"
                else "one finite number or one class per row"
            )
            raise ValueError(
                f"{self._method_origin(reader, readers)} needs the targets of"
                f" the rows given to fit, {each}: {error}"
            ) from error

    def _selected_columns(
        self,
        table: bool,
        method: str,
        source: _typing.FloatArray,
        k: int,
        y: _typing.FloatArray | _typing.IntArray | None,
        varies: npt.NDArray[np.bool_],
    ) -> tuple[int, ...]:
        """The ``k`` columns of a source that a selection keeps.

        Args:
            table: Whether the source is the table.
            method: ``"corr"``, ``"qr"`` or ``"leverage"``.
            source: The source's standardized rows in the context, shape
                (n_rows, width).
            k: How many of its columns to keep, fewer than it has.
            y: Their targets, shape (n_rows,), for ``"corr"``.
            varies: Whether each column of ``source`` varies, as
                :func:`_finite_moments` finds it, shape (width,).

        Returns:
            The positions of the columns kept, in the embedding or in the
            table as ``remainder`` gives it, from the first chosen.
        """
        owners = np.arange(source.shape[1])
        grouped: set[int] = set()
        width = source.shape[1]
        if table:
            owners = self._table_owners()
            grouped = {position for position, _, _ in self.table_encoders_}
            width = len(self._rest_names)
        return tuple(
            _selection(method, source, owners, grouped, k, y, width, varies)
        )

    def _table_owners(self) -> _typing.IntArray:
        """The column of the table that each column read as numbers encodes.

        Returns:
            Positions in the table as ``remainder`` gives it, of the
            numeric columns, then of each encoder's columns, as
            :meth:`_others` orders them, shape (n_tabular,).
        """
        return np.array(
            [
                *self.table_numeric_,
                *itertools.chain.from_iterable(
                    [position] * width
                    for position, _, width in self.table_encoders_
                ),
            ],
            dtype=np.intp,
        )

    def _source_labels(self) -> list[Hashable]:
        """The label of each source in messages: its column, or the table's.

        Returns:
            Each source of the columns of items fitted, in order, as its
            names start: its column, or ``<column>__statistics`` for a
            block of statistics; then ``"table"``.
        """
        return [*map(_label, self._item_keys()), _TABLE_KEY]

    def _method_origin(self, method: str, places: Sequence[int]) -> str:
        """What sets a method for some sources, to begin a message.

        Args:
            method: The method, such as ``"pls"`` or ``"corr"``.
            places: The places of the sources that it reduces, the
                table's after those of the columns of items.

        Returns:
            ``"reducer='pls'"``, say, when ``reducer`` sets it for them
            all; else ``"'pls', from ...,"``, naming the ``reducer``, the
            :class:`Source` or the ``table`` shortcut that sets it, and
            ``table='corr'`` as the default.
        """
        keys = self._item_keys()
        reducer = f"reducer={method!r}"
        origins: list[str] = []
        for index in places:
            of, column = keys[index] if index < len(keys) else ("table", None)
            if of == "items" and self._item_source(column).method == method:
                origin = f"columns[{column!r}]=Source(method={method!r})"
            elif (
                of == _STATISTICS
                and (self._statistics_of(column, None) or Source()).method
                == method
            ):
                origin = (
                    f"the statistics of {column!r}, a Source(method={method!r})"
                )
            elif of != "table" or self._table_source().method != method:
                origin = reducer
            elif self.table == _DEFAULT_TABLE:
                origin = f"table={self.table!r} (the default)"
            elif isinstance(self.table, str):
                origin = f"table={self.table!r}"
            else:
                origin = f"table=Source(method={method!r})"
            if origin not in origins:
                origins.append(origin)
        if origins == [reducer]:
            return reducer
        return f"{method!r}, from {' and '.join(origins)},"

    def _warn_short(
        self,
        kept: _typing.IntArray,
        owners: Sequence[int],
        starts: _typing.IntArray,
        pooled: Sequence[int],
        target: int,
        plan: _Plan,
        cut: Mapping[int, tuple[int, float, int]],
    ) -> None:
        """Warns of each budget whose sources span fewer columns than it.

        A budget that the noise floor alone leaves short, whose sources
        span its columns without it, does not warn: :attr:`noise_floor_`
        records the cut.

        Args:
            kept: The components kept, as positions in ``owners``.
            owners: The source of each component, as positions among the
                columns of items fitted, then the table.
            starts: The first column of each source, then their width.
            pooled: The sources that share ``target``.
            target: The budget they share.
            plan: The plan, whose ``own`` caps the other sources.
            cut: The embeddings whose components the noise floor cut, by
                place: the number kept, the edge, and the number the rows
                span.

        Warns:
            LazyWarning: If a budget keeps fewer columns than it asks of
                its sources' columns, and would without the noise floor.
        """
        spans = np.diff(starts).tolist()
        got = np.array(owners, dtype=int)[kept]
        labels = self._source_labels()
        # Each budget: its words, the columns it asks, those it keeps.
        owned = np.array(owners, dtype=int)
        # The components each budget's sources span without the floor.
        dropped = {index: spanned - k for index, (k, _, spanned) in cut.items()}
        budgets = [
            (
                self._budget_words(target, pooled),
                min(target, sum(spans[index] for index in pooled)),
                int(np.isin(got, pooled).sum()),
                int(np.isin(owned, pooled).sum())
                + sum(dropped.get(index, 0) for index in pooled),
            )
        ]
        budgets.extend(
            (
                f"the budget of {labels[index]!r}, {cap},",
                min(cap, spans[index]),
                int((got == index).sum()),
                int((owned == index).sum()),
            )
            for index, cap in plan.own.items()
        )
        reason = "too few rows or linearly dependent columns"
        for words, asked, found, spanned in budgets:
            if found < asked and spanned < asked:
                _warnings.warn(
                    f"the sources reduced to {words} span only"
                    f" {min(spanned, asked)} directions in the context,"
                    f" which has {reason}, so they keep {found} columns",
                    _warnings.LazyWarning,
                )

    def _budget_words(self, target: int, pooled: Sequence[int]) -> str:
        """The shared budget, as a warning names it.

        Args:
            target: The budget that ``pooled`` share.
            pooled: The sources that share it, by their places.

        Returns:
            ``"n_columns=..."``, or the columns it leaves to ``pooled``.
        """
        if target == self.n_columns:
            return f"n_columns={target}"
        labels = self._source_labels()
        return (
            f"the {target} columns that n_columns={self.n_columns} leaves to"
            f" {[labels[index] for index in pooled]}"
        )

    def _warn_unfilled(
        self,
        unfilled: Mapping[int, tuple[int, int]],
        found: int,
        pooled: Sequence[int],
        target: int,
    ) -> None:
        """Warns of a budget that ``"pls"`` leaves short, in a mixed pool.

        Args:
            unfilled: The columns that ``"pls"`` keeps of each source it
                cut to fewer than its share, and the share, by the source's
                place.
            found: The columns that the sources of the budget keep.
            pooled: The sources that share the budget.
            target: The budget.

        Warns:
            LazyWarning: Always: the columns that ``"pls"`` leaves go to no
                other source.
        """
        labels = self._source_labels()
        cuts = ", ".join(
            f"{got} of the {share} columns of the share of {labels[index]!r}"
            for index, (got, share) in unfilled.items()
        )
        origin = self._method_origin("pls", sorted(unfilled))
        _warnings.warn(
            f"the sources reduced to {self._budget_words(target, pooled)} keep"
            f" {found} columns: {origin} keeps"
            f" {cuts}, ranked by the principal components' variance beside"
            " other methods, and the rest go to no other source",
            _warnings.LazyWarning,
        )

    def _warn_unpredictive(
        self,
        owners: Sequence[int],
        scores: Sequence[float],
        n_rows: Sequence[int],
        pls: set[int],
        fallback: bool,
    ) -> None:
        """Warns of the sources of which PLS keeps no column, and why.

        Args:
            owners: The source of each component, as positions among the
                columns of items fitted, then the table.
            scores: The score of each component; a source with none
                positive keeps no column.
            n_rows: The number of rows each source is fitted on.
            pls: The sources that PLS reduces.
            fallback: Whether those sources are reduced by PCA instead, as
                PLS keeps no column of any of them, though the budget gave
                one of them room.

        Warns:
            LazyWarning: If a source has no component of positive score.
        """
        labels = list(map(str, self._source_labels()))
        best: dict[int, float] = {}
        for owner, score in zip(owners, scores, strict=True):
            if owner in pls:
                best[owner] = max(best.get(owner, 0.0), score)
        idle = [owner for owner, score in best.items() if score <= 0]
        if not idle:
            return
        few = [labels[i] for i in idle if n_rows[i] < _PLS_MIN_ROWS]
        flat = [labels[i] for i in idle if n_rows[i] >= _PLS_MIN_ROWS]
        reasons = []
        if few:
            reasons.append(
                f"{few}, which have fewer than {_PLS_MIN_ROWS} rows to"
                " cross-validate on"
            )
        if flat:
            reasons.append(
                f"{flat}, which have no direction that predicts the target"
                " in cross-validation by more than one standard error"
            )
        origin = self._method_origin("pls", sorted(pls))
        message = f"{origin} keeps no column of {', nor of '.join(reasons)}"
        if fallback:
            message += (
                "; as it keeps no column of any source it reduces, they are"
                " reduced by 'pca' instead"
            )
        _warnings.warn(message, _warnings.LazyWarning)

    def _directions(
        self,
        kind: str,
        source: _typing.FloatArray,
        y: _typing.FloatArray | None,
        target: int,
        eps: float,
        weight: tuple[float, float],
        place: tuple[int, ...],
        floor: int | None = None,
    ) -> tuple[
        _typing.FloatArray,
        _typing.FloatArray,
        _typing.FloatArray,
        tuple[int, float, int] | None,
    ]:
        """The directions of one source, and the score that ranks each.

        Args:
            kind: ``"pca"``, ``"pls"`` or ``"random"``.
            source: The source's standardized rows in the context, shape
                (n_rows, width).
            y: Their targets, shape (n_rows,), for ``"pls"``; else
                ``None``.
            target: The number of output columns, ``n_columns``.
            eps: The machine epsilon of the source's precision.
            weight: The source's factor ``f`` and its total variance
                ``v``, 0 if no column varies, as :func:`_factors` gives
                them.
            place: What seeds the source's random directions, or the folds
                of its cross-validation for ``"pls"``: its column's place
                in ``columns``, and 1 for a block of statistics; the
                table's is ``len(columns)``.
            floor: For ``"pca"`` with ``noise_floor``, the number of the
                source's columns that vary, whose components are then cut
                at their noise edge (:func:`_above_noise`); ``None`` for no
                floor.

        Returns:
            A tuple (mean, directions, scores, cut): the mean of the rows,
            shape (width,); the directions as rows, shape (n_directions,
            width); the score of each, shape (n_directions,), by which
            :meth:`_fit_reduction` ranks the directions of all sources;
            and, if the floor cut some of them, the number kept, the edge
            that stopped them and the number before the cut, else
            ``None``.
        """
        factor, total = weight
        seed = 0 if self.random_state is None else self.random_state
        rng = np.random.default_rng([seed, *place])
        if kind == "random":
            # Drawn, not fitted: any number of rows spans them.
            directions = _random_directions(
                source.shape[1], min(source.shape[1], target), rng
            )
            # Sainte-Lague's highest averages: each source's share of the
            # columns is its v over the sum of the v, rounded.
            ranks = 2 * np.arange(len(directions)) + 1
            return source.mean(axis=0), directions, total / ranks, None
        # The centred rows span one direction fewer than they are. No
        # source can keep more than all the columns asked.
        most = min(source.shape[1], len(source) - 1, target)
        if kind == "pca":
            mean, directions, variances = _principal_components(
                source, most, eps
            )
            cut = None
            if floor is not None:
                # The trace of the covariance, over every component.
                total_variance = float(np.square(source - mean).sum()) / max(
                    len(source) - 1, 1
                )
                above, edge = _above_noise(
                    variances, total_variance, floor, len(source)
                )
                if edge is not None:
                    cut = (above, edge, len(variances))
                    directions = directions[:above]
                    variances = variances[:above]
            return mean, directions, variances * factor**2, cut
        assert y is not None  # Given for "pls".
        mean, directions, gains = _partial_least_squares(
            source, y, most, eps, rng
        )
        return mean, directions, gains * total, None

    def _module_map(
        self,
        module: Any,
        blocks: list[_typing.FloatArray],
        others: _typing.FloatArray,
        fitted: Mapping[str, Any],
        passed: list[Any] | None,
        limit: int | None,
    ) -> _Module:
        """A module as the reduction, which states its width.

        Args:
            module: The module, of which the reduction holds a copy.
            blocks: Each source of items' columns of the context, as
                :meth:`_fit_reduction` takes them.
            others: The columns of the table, likewise.
            fitted: The standardization, as :meth:`_fit_reduction` fits it.
            passed: The names of the table's columns that pass beside the
                module's, as ``remainder`` gives them; ``None`` if none do.
            limit: The most columns the module may give, ``None`` for any
                number.

        Returns:
            The reduction, whose width is that of the module's output on
            the context's first row, in evaluation mode.

        Raises:
            ValueError: If the module cannot read its input, as when it was
                sized without a block of statistics that the defaults add,
                or gives more than ``limit`` columns.
        """
        joined, absent = _standardized(
            [block[:1] for block in blocks],
            others[:1],
            fitted["mean_"],
            fitted["scale_"],
            fitted["remainder_mean_"],
            fitted["remainder_scale_"],
        )
        copied = _Module(module, 0).snapshot()
        try:
            width = int(copied(joined, absent).shape[1])
        except RuntimeError as error:
            # What the module reads: the sources, then one column of the
            # mask per source of items.
            given = int(joined.shape[1]) + int(absent.shape[1])
            reads = _first_width(module)
            if (reads is None or reads == given) and not _is_shape_error(error):
                raise
            raise ValueError(
                self._unread_input(blocks, others, given, reads)
            ) from error
        if limit is not None and width > limit:
            raise ValueError(
                f"the reducer's module gives {width} columns, more than"
                f" n_columns={self.n_columns}; set n_columns=None, or a"
                " larger one"
            )
        return dataclasses.replace(copied, width=width, table_names=passed)

    def _unread_input(
        self,
        blocks: Sequence[_typing.FloatArray],
        others: _typing.FloatArray,
        given: int,
        reads: int | None,
    ) -> str:
        """Why a module cannot read its input: what that input is.

        Args:
            blocks: Each source of items' columns, as :meth:`_module_map`
                takes them.
            others: The columns of the table, likewise.
            given: The number of columns the module was given per row.
            reads: The number its first layer reads, if it says.

        Returns:
            The message: the width of each source and of the mask, and the
            width that the module's first layer reads, if it says.
        """
        labels = list(map(str, self._source_labels()))
        widths = [block.shape[1] for block in blocks] + [others.shape[1]]
        parts = [
            f"{label!r} {width}"
            for label, width in zip(labels, widths, strict=False)
            if width
        ]
        read = "" if reads is None else f"; its first layer reads {reads}"
        return (
            f"the reducer's module cannot read its input, of {given} columns"
            f" per row: the standardized sources ({', '.join(parts)}) and"
            f" the mask, one column per source of items, {len(blocks)}"
            f"{read}. A block of statistics, which the defaults give each"
            " column of images or spectra, is a source of its own;"
            " statistics=False leaves it out"
        )

    def transform(self, X: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """The reduced columns of the embeddings and the table.

        Args:
            X: A table with the columns of the one given to ``fit``.

        Returns:
            The table, shape (n_rows, n_features_out), with the index of
            ``X`` and the columns of :meth:`get_feature_names_out`.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
            ValueError: If the columns of ``X`` are not those of ``fit``.
        """
        validation.check_is_fitted(self, "encoders_")
        X = self._packed(X)
        validation.validate_data(self, X, reset=False, skip_check_array=True)
        blocks, rest = self._encoded(X)
        return self._table(self._reduced(blocks, self._others(rest)), rest)

    def _encoded(self, X: Any) -> tuple[list[_typing.FloatArray], pd.DataFrame]:  # noqa: GS030 - scikit-learn's X.
        """Each source's columns of a table's items, and its other columns.

        Args:
            X: A table with the columns of the one given to ``fit``, as
                :meth:`_packed` gives it.

        Returns:
            A tuple (blocks, rest): the columns of each source of the
            columns of items, in the order of :meth:`_item_keys`, each of
            shape (n_rows, width); and the frame of the other columns, as
            given.
        """
        frame = _frame(X)
        encoded = [
            self._encoding(column, frame.iloc[:, position])
            for column, position in zip(
                self.encoders_, self._positions, strict=True
            )
        ]
        return self._split(encoded), frame.drop(
            columns=frame.columns[self._positions]
        )

    def _augmented(self, column: Hashable, items: Any) -> Any:
        """A column's items after its augmentations, in order."""
        steps = self.augmentations_[column]
        items = _read(self.encoders_[column], steps, items)
        for step in steps:
            items = step.transform(items)
        return items

    def _reduced(self, blocks: Sequence[Any], others: Any = None) -> Any:
        """The reduced columns of some rows' embeddings and table.

        One implementation for numpy arrays and for torch tensors, which
        keep their gradients.

        Args:
            blocks: Each source's columns, as :meth:`_encoded` gives them,
                arrays of one kind and of shape (n_rows, width).
            others: The columns of the table, of that kind and of shape
                (n_rows, n_tabular), or ``None`` for none.

        Returns:
            The embeddings side by side if the sources pass unchanged,
            else what the reduction makes of the standardized sources,
            then the embeddings that pass unchanged, without a table that
            passes unchanged, of that kind and shape (n_rows, n_reduced).
        """
        if others is None:
            others = blocks[0][:, :0]
        if self._selects_table():
            # No component reads a selected table, whose columns pass raw:
            # each reads as its mean.
            others = _constant(
                np.full((others.shape[0], len(self.remainder_mean_)), np.nan),
                others,
            )
        return self._map.reduce(blocks, others, self._moments())

    def _selects_table(self) -> bool:
        """Whether the fitted reduction keeps some of the table's columns raw.

        Returns:
            False before ``fit`` has a reduction, or if it does not.
        """
        reduction = getattr(self, "_map", None)
        return getattr(reduction, "table_positions", None) is not None

    def _moments(self) -> Moments:
        """The fitted standardization, as the reductions take it."""
        return (
            self.mean_,
            self.scale_,
            self.remainder_mean_,
            self.remainder_scale_,
        )

    @_ensemble.own_precision()
    def _fit_through(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: Any, later: Sequence[Any], model: Any
    ) -> pd.DataFrame:
        """Trains the adaptive reducer through the model that follows.

        :meth:`lazy.pipeline.LazyPipeline.fit` calls it once this step and the
        later ones are fitted. If ``X`` is the table that :meth:`fit_transform`
        was given, its embeddings, which that kept, are taken and no item is
        encoded again; otherwise ``X`` is encoded. A clone of ``model`` is
        fitted on the support rows, mapped by the network at step 0, and Adam
        lowers the loss of the training queries through the forward of each
        later step and the clone's differentiable pass
        (:class:`~lazy.encoders.AdaptiveReducer`); if the table passes by
        ``columns=None`` (``table="keep"``), the model reads its columns beside
        the network's. For ``"mlp"``, the fitted reduction is the default, which
        the network must beat, scored by :meth:`_floor`. It sets the reduction,
        ``_map``, and through it ``network_``, then ``history_``,
        ``best_step_``, ``kept_``, ``default_loss_`` and ``context_rows_``,
        the rows on which the pipeline fits the later steps and the model
        next; it trains nothing, and sets none of them, if every column
        passes unchanged, as when a refit of :func:`lazy.interp.explain`
        leaves out every column of items beside a table that passes by
        ``columns=None`` (``table="keep"``).

        Args:
            X: The context as this step takes it, with the columns of
                ``fit``.
            y: Its finite targets, shape (n_rows,).
            later: The fitted steps between this one and the model, in
                order; each needs a forward.
            model: The pipeline's model, which is cloned.

        Returns:
            The trained step's table of ``X``, every row.

        Raises:
            ValueError: If an embedding's feature is infinite, a later
                step is a barrier, the model has no differentiable forward
                pass, a part of the split has no row, or a table that
                passes by ``columns=None`` (``table="keep"``) has a column
                that is not numeric.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        reducer = self._settings()
        if reducer is None:
            raise ValueError(f"reducer={self.reducer!r} trains nothing")
        stratify: _typing.IntArray | None = None
        if inputs_lib.are_classes(y) or (
            hasattr(model, "_requested_task")
            and model._requested_task() == "classification"  # noqa: SLF001 - package-internal contract.
        ):
            encoded = inputs_lib.encode_classes(y, len(X), warn=False)
            stratify = encoded.codes
            y = pd.Categorical.from_codes(
                encoded.codes,
                categories=pd.Index(encoded.classes),
                ordered=encoded.ordered,
            )
        else:
            y = np.asarray(y, dtype=np.float64)
        context = self.__dict__.pop("_context", None)
        if isinstance(self._map, _Passthrough):
            # Every source passes, so there is nothing to train.
            return self.transform(X)
        if context is not None and context[0] is X:
            blocks, rest = context[1:]
        else:
            blocks, rest = self._encoded(self._packed(X))
        del context
        # The fitted reduction: the module, or the default that an "mlp"
        # network must beat.
        default = None if _adaptive.is_module(reducer.network) else self._map
        others = self._others(rest, every=True)
        # The columns of a table that passes by columns=None
        # (table="keep"), which the model reads beside the network's, in
        # training too; an "mlp" network reads a table that its default
        # keeps whole by a selection or a budget.
        outside = (
            self._map.table_passes
            and getattr(self._map, "table_positions", None) is None
            and not self._reads_table_whole()
        )
        kept = self._kept(rest) if outside else None
        passed = (
            None
            if kept is None or not kept.shape[1]
            else torch.as_tensor(_numeric_values(kept, self._passing_table()))
        )
        n_blocks = len(blocks)
        # The column of items of each input column; the table's, n_blocks,
        # is never dropped.
        owner = np.concatenate(
            [_owners(blocks), np.full(others.shape[1], n_blocks)]
        )
        # Laid out once: a step changes only the dropped items and the
        # network.
        joined, native = _standardized(
            [torch.as_tensor(block) for block in blocks],
            torch.as_tensor(others),
            *self._moments(),
        )
        rng = np.random.default_rng(reducer.random_state)
        parts = reducer.split(len(y), rng, stratify=stratify)
        generator = torch.Generator().manual_seed(int(rng.integers(2**31 - 1)))
        # The column of items of each source: an embedding and its block
        # of statistics are dropped together, as an item that predict
        # lacks has neither.
        items = list(dict.fromkeys(column for _, column in self._item_keys()))
        column_of = [items.index(column) for _, column in self._item_keys()]
        drops = len(items) > 1 and reducer.block_dropout > 0
        # A missing item's columns, as predict gives them, if the model's
        # pass reads NaN; else 0, their mean.
        fill = np.nan if differentiable.reads_missing(model) else 0.0
        if default is None:
            training, weights = self._map.trainable()
        else:
            # The network replaces the default's columns but a table's
            # that passes by columns=None (table="keep").
            width = len(self.get_feature_names_out()) - (
                0 if passed is None else passed.shape[1]
            )
            if not width:
                # Every column passes beside the network, as when a refit
                # of explain leaves out every column of items beside a
                # table that passes by columns=None (table="keep"): there
                # is nothing to train.
                return self._table(self._reduced(blocks, others), rest)
            training, weights = self._network(
                reducer, default, width, outside, (joined, native), rng
            ).trainable()

        def features(drop: bool, rows: _typing.IntArray) -> Any:
            """Some rows' features as the model reads them, on the graph.

            With ``drop``, each item is treated as missing with the
            probability ``block_dropout``, its embedding and its block of
            statistics together; a row that would lose every item it has
            loses none. A module is in training mode only
            then. A missing item's columns are ``NaN``, as ``predict``
            gives them, if the model's differentiable pass reads a missing
            value; else 0, their mean.
            """
            training.train(drop)
            # A reduction whose rows depend on each other, such as a
            # module with batch normalization, maps every row.
            mapped = rows if training.rowwise else np.arange(len(y))
            inputs, absent = joined[mapped], native[mapped]
            if drop and drops:
                # Drawn for every row, so that the draws do not depend on
                # the rows asked for.
                draws = torch.rand((len(y), len(items)), generator=generator)
                dropped = (draws[mapped] < reducer.block_dropout)[:, column_of]
                dropped[(dropped | absent).all(dim=1)] = False
                absent = absent | dropped
                never = torch.zeros((len(mapped), 1), dtype=torch.bool)
                gone = torch.cat([dropped, never], dim=1)[:, owner]
                inputs = torch.where(gone, 0.0, inputs)
            columns = training(inputs, absent, fill)
            if passed is not None:
                columns = torch.cat(
                    [columns, passed[mapped].to(columns.dtype)], dim=1
                )
            for step in later:
                columns = _steps.forward(step, columns)
            return columns if training.rowwise else columns[rows]

        label = _adaptive.LABEL
        with torch.no_grad():
            start = features(False, np.arange(len(y))).numpy()
        if np.isinf(start).any() or (fill == 0 and np.isnan(start).any()):
            unread = "infinite" if np.isinf(start).any() else "missing"
            raise ValueError(
                f"{label} needs features that the model's differentiable"
                f" pass reads, and the model's features at the start of"
                f" training have an {unread} value"
            )
        support = parts[0]
        floor = None
        try:
            fitted = sklearn_base.clone(model).fit(start[support], y[support])
            backend = differentiable.backend(fitted, label)
            classifies = getattr(fitted, "task_", None) == "classification"
            # The model's buckets, which the output grid need not span.
            buckets = None if classifies else fitted.native_grid
            grid = None if classifies else fitted.grid
            differentiable.check_moving_context(backend, label)
            differentiable.check_member_choice(
                backend, label, reducer.members_per_step
            )
            objective = reducer.objective_for(fitted)
            if default is not None:
                floor = self._floor(
                    X,
                    (blocks, others, rest),
                    y,
                    parts,
                    later,
                    model,
                    (objective, grid),
                    reducer.random_state,
                )
            # A default with no loss to beat is kept, and nothing trains.
            untrained = default is not None and floor is None
            history: list[tuple[float, float]] = []
            if untrained:
                found, self.best_step_ = None, 0
            else:
                if buckets is None or objective == "crps":
                    askable: _typing.BoolArray | None = None
                else:
                    askable = (y >= buckets.y_min) & (y <= buckets.y_max)
                found, history, self.best_step_ = _adaptive.train(
                    reducer,
                    weights,
                    features,
                    y,
                    parts,
                    fitted,
                    training.snapshot,
                    rng,
                    # Under the CRPS, a target outside the buckets has a
                    # finite loss and a gradient, so no row is preferred.
                    askable,
                    objective,
                    grid,
                    bool(np.isnan(fill)),
                    floor,
                )
        finally:
            training.train(False)
        self.default_loss_ = math.nan if floor is None else float(floor.mean())
        self.kept_ = "default" if found is None else "network"
        # A network kept after a step was fitted to the training queries'
        # targets, so the model reads the other rows alone; step 0 read no
        # target.
        trained = found is not None and self.best_step_ > 0
        self.context_rows_ = np.setdiff1d(
            np.arange(len(y)), parts[1] if trained else []
        )
        if found is not None:
            self._map = found
        self.history_ = pd.DataFrame(
            history, columns=[f"train_{objective}", f"validation_{objective}"]
        ).rename_axis("step")
        name = _adaptive.objective_label(objective)
        validation = self.history_[f"validation_{objective}"]
        ran = reducer.n_steps and not untrained
        if ran and not np.isfinite(validation).any():
            reason = (
                "a validation query's target is outside the model's buckets,"
                " which the support rows' targets set; another random_state"
                " splits the rows differently"
                if objective == "nll"
                else "a validation query predicted zero probability or the"
                " network's columns were not finite"
                if objective == "log_loss"
                else "the network's columns were not finite"
            )
            kept_as = (
                "stays as it started"
                if default is None
                else "keeps the default"
            )
            _warnings.warn(
                f"no step had a finite validation {name}, so the reducer"
                f" {kept_as}: {reason}",
                _warnings.LazyWarning,
            )
        elif ran and self.best_step_ == reducer.n_steps:
            _warnings.warn(
                f"the reducer's validation {name} was still falling at its"
                f" last step, {reducer.n_steps}, so the training may not have"
                " converged; more n_steps or a higher learning_rate may"
                " lower it further",
                _warnings.LazyWarning,
            )
        if found is None:
            # The default, as transform gives it.
            return self._table(self._reduced(blocks, others), rest)
        with torch.no_grad():
            reduced = self._map(joined, native)
        return self._table(reduced.numpy(), rest)

    def _floor(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: Any,
        context: tuple[list[_typing.FloatArray], _typing.FloatArray, Any],
        y: Any,
        parts: tuple[
            _typing.IntArray,
            _typing.IntArray,
            _typing.IntArray,
            _typing.IntArray,
        ],
        later: Sequence[Any],
        model: Any,
        scoring: tuple[str, Any],
        random_state: int | None,
    ) -> _typing.FloatArray | None:
        """The default reduction's loss of each validation query that decides.

        The default is scored out of sample: a copy of it is fitted on
        the rows that are not validation queries, as ``fit`` fits it;
        clones of the later steps
        are fitted on its table of those rows, and a clone of the model on
        its support rows and a draw of its training queries
        (:func:`lazy.encoders._adaptive.default_context`): a kept
        default's model reads the training queries too, and a kept
        network's none, so the default's context is as much larger than
        the network's as when they are deployed. The model's prediction
        of each validation query that decides whether the network is kept
        is scored as the training scores the network's
        (:func:`lazy.encoders._adaptive.scored`). So no target of a
        validation query reaches the default, through ``"pls"`` or
        ``"corr"`` either, and the model reads the columns that the
        default selects, a category too, as ``predict`` gives them.

        Args:
            X: The context, as :meth:`_fit_through` takes it.
            context: Its embeddings, the table as numbers
                (:meth:`_others`, every column) and the other columns.
            y: Its targets, shape (n_rows,).
            parts: The split, as
                :meth:`~lazy.encoders.AdaptiveReducer.split` gives it.
            later: The fitted steps between this one and the model.
            model: The pipeline's model, which is cloned.
            scoring: The objective, ``"nll"`` or ``"crps"``, and the grid
                of the CRPS.
            random_state: The reducer's seed, from which the draw of the
                training queries is spawned.

        Returns:
            The losses, shape (n_deciding,); ``None``, with a warning,
            if the default cannot be fitted on the rows that are not
            validation queries, as when they hold one item of a column.
        """
        blocks, others, rest = context
        support, queries, _, deciding = parts
        fitting = np.setdiff1d(np.arange(len(y)), np.concatenate(parts[2:]))
        copied = copy.copy(self)
        failed: ValueError | None = None
        # The fit warned already, of the context.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", _warnings.LazyWarning)
            try:
                refitted = self._fit_reduction(
                    [block[fitting] for block in blocks],
                    others[fitting],
                    self._weights_of(self._given(X)[1]),
                    y[fitting],
                    self._plan_of(blocks, self._kept(rest)),
                )
            except ValueError as error:
                failed = error
        if failed is not None:
            _warnings.warn(
                "the default reduction cannot be fitted again without the"
                f" validation queries ({failed}), so it has no loss to"
                " beat: the network is not trained, and the default is"
                " kept. Another random_state splits the rows differently",
                _warnings.LazyWarning,
            )
            return None
        copied.__dict__.update(refitted)
        reduced = copied._reduced(blocks, others)  # noqa: SLF001 - a copy of this step.
        table = copied._table(reduced, rest)  # noqa: SLF001 - likewise.
        for step in later:
            refitted = sklearn_base.clone(step).fit(
                _rows_of(table, fitting), y[fitting]
            )
            table = refitted.transform(table)
        reads = _adaptive.default_context(
            support, queries, len(y), random_state
        )
        scorer = sklearn_base.clone(model).fit(_rows_of(table, reads), y[reads])
        return _adaptive.scored(
            scorer.predict_distribution(_rows_of(table, deciding)),
            y[deciding],
            *scoring,
        )

    def _network(
        self,
        reducer: _adaptive.AdaptiveReducer,
        default: _Components,
        width: int,
        outside: bool,
        context: tuple[Any, Any],
        rng: np.random.Generator,
    ) -> _Network:
        """The ``"mlp"`` network at step 0, as a reduction.

        The sources are each embedding and block of statistics, and the
        table, unless it passes by ``columns=None`` (``table="keep"``)
        beside the network, as :func:`_standardized` lays
        them out; each is multiplied by its factor of ``weights_``, and all
        by one number, so that a column has a variance of 1 on average over
        the context. A source of factor 0 that the default still gives
        columns is read at a factor of 1: its weight sets its claim on the
        budget, and the network does not read it as constant.

        Args:
            reducer: The settings.
            default: The default reduction, whose columns the network
                replaces: ``"separate"`` gives as many of each source, in
                the default's order.
            width: The number of the default's columns that the network
                replaces, all but a table's that passes by ``columns=None``
                (``table="keep"``).
            outside: Whether the table passes by ``columns=None``
                (``table="keep"``), beside the network's columns.
            context: The context's sources and absent items, as
                :func:`_standardized` gives them, torch tensors.
            rng: The generator that draws the weights.

        Returns:
            The reduction, of numpy arrays.
        """
        joined, absent = (part.numpy() for part in context)
        starts = default.starts
        if outside or starts[-1] == starts[-2]:
            # The table is no source, or it passes beside the network,
            # which then does not read it too.
            starts = starts[: len(self._item_keys()) + 1]
        joined = joined[:, : starts[-1]]
        n_sources = len(starts) - 1
        owners = np.repeat(np.arange(n_sources), np.diff(starts))
        # Each source's place, the table's after the columns of items', of
        # each of the default's columns that the network replaces.
        keys = [*self._item_keys(), ("table", None)]
        order = tuple(
            keys.index(key)
            for key in default.origins(self._item_keys())[:width]
        )
        factor = self.weights_[:n_sources].astype(np.float64)
        factor[(factor == 0) & np.isin(np.arange(n_sources), order)] = 1.0
        weighted = joined * factor[owners]
        spread = math.sqrt(float(weighted.var(axis=0).mean()))
        scale = factor[owners] / (spread if spread > 0 else 1.0)
        shares: tuple[int, ...] = (width,)
        if reducer.architecture == "separate":
            shares = tuple(np.bincount(order, minlength=n_sources).tolist())
        else:
            order = ()
        network = _adaptive.initial(
            reducer.architecture,
            joined * scale,
            absent,
            starts.tolist(),
            shares,
            reducer.hidden,
            rng,
        )
        return _Network(
            network,
            reducer.architecture,
            starts,
            scale,
            shares,
            list(default.table_names or []) if outside else None,
            order,
        )

    def _leaves(  # noqa: GS030 - scikit-learn's X.
        self,
        X: Any,
        X_context: Any,
        items: bool,
        name: str,
        context_rows: bool = True,
    ) -> tuple[list[_steps.Leaf], list[bool], list[_steps.Barrier]]:
        """What a gradient method differentiates of two tables.

        For lazy's own use: :mod:`lazy._paths` starts a path of gradients
        here. A column of items is a leaf of its own: the items themselves
        if ``items`` is set, its encoders (of its embedding and of its block
        of statistics) have a forward and the items have one shape, and its
        encoding (:meth:`_encoding`) otherwise. The other columns, which
        must be numeric, are one last leaf, unless ``remainder`` drops
        them.

        Args:
            X: The rows to explain, with the columns of ``fit``.
            X_context: The context rows, likewise.
            items: Whether to go through the encoders to the items.
            name: The name of this step in its pipeline, for the barriers.
            context_rows: Whether the context rows are differentiated too.
                If not, a leaf of items holds no context, and its baselines
                are those of the rows to explain.

        Returns:
            The leaves; whether each leaf goes through its encoder, in the
            order of ``columns``, and then whether the last leaf goes
            through the transformer of the other columns; and each encoder
            (if ``items`` is set) or transformer that the gradient cannot
            cross, with the reason; as a tuple (leaves, through, barriers).

        Raises:
            ValueError: If a column that passes through is not numeric.
        """
        frames = [_frame(self._packed(table)) for table in (X, X_context)]
        leaves, through, barriers = [], [], []
        for (column, encoder), position in zip(
            self.encoders_.items(), self._positions, strict=True
        ):
            given = [frame.iloc[:, position] for frame in frames]
            label = f"{name}[{column!r}]"
            found = _steps.barrier(label, encoder)
            if column in self.statistics_:
                found = found or _steps.barrier(label, self.statistics_[column])
            for step in self.augmentations_[column]:
                found = found or _steps.barrier(label, step)
            reaches = items and self._reads_items(column)
            if reaches and found is None:
                leaf = self._item_leaf(column, given, context_rows)
                if isinstance(leaf, str):
                    found = _steps.Barrier(label, leaf)
                else:
                    through.append(True)
                    leaves.append(leaf)
                    continue
            through.append(False)
            if reaches and found is not None:
                barriers.append(found)
            leaves.append(
                _steps.Leaf(
                    tuple(self.embedding_names_[column]),
                    self._encoding(column, given[0]),
                    self._encoding(column, given[1]),
                )
            )
        if not (isinstance(self.remainder_, str) and self.remainder_ == "drop"):
            rest = [
                frame.drop(columns=frame.columns[self._positions])
                for frame in frames
            ]
            closed = _steps.barrier(f"{name}[remainder]", self.remainder_)
            # Whether the leaf goes through the remainder's transformer.
            through.append(closed is None)
            if closed is not None:
                # Attribution ends at what the transformer gives.
                barriers.append(closed)
                names = self._remainder_names()
                rest = [
                    pd.DataFrame(self.remainder_.transform(part)).set_axis(
                        names, axis=1
                    )
                    for part in rest
                ]
            if self._map.table_passes:
                remedy = (
                    f" These columns pass through {name!r} unchanged, so"
                    f" passing at={name!r} would also see non-numeric"
                    " columns. Encode them before the pipeline, pass a dense"
                    " transformer through remainder= (such as a"
                    " ColumnTransformer with"
                    " OneHotEncoder(sparse_output=False)), or reduce the"
                    f" table with n_columns= and pass at={name!r}"
                )
            else:
                remedy = (
                    " A categorical_encoder is discrete and has no gradient"
                    " with respect to raw category values. Pass"
                    f" at={name!r} to explain after encoding, encode them"
                    " before the pipeline, or pass a dense transformer"
                    " through remainder= such as a ColumnTransformer with"
                    " OneHotEncoder(sparse_output=False) to stop the gradient"
                    " at its numeric output"
                )
            leaves.append(
                _steps.Leaf(
                    tuple(str(column) for column in rest[0].columns),
                    _numeric_values(rest[0], "a gradient", remedy=remedy),
                    rest[1].to_numpy(dtype=np.float64),
                )
            )
        return leaves, through, barriers

    def _item_leaf(
        self, column: Hashable, given: list[Any], context_rows: bool
    ) -> _steps.Leaf | str:
        """The leaf of a column of items, or why there is none.

        Args:
            column: The column, whose encoder has a forward.
            given: Its items in the rows to explain and in the context.
            context_rows: Whether the context rows are differentiated too;
                see :meth:`_leaves`.

        Returns:
            The leaf, or the reason the gradient stops at the embedding.
        """
        encoder = self.encoders_[column]
        parts: list[Any]
        if context_rows:
            # Stacked together, so that padded items share one length.
            both = encoder._stacked(pd.concat(given, ignore_index=True))  # noqa: SLF001 - the encoders' contract.
            parts = [None] if both is None else np.split(both, [len(given[0])])
        else:
            parts = [encoder._stacked(given[0]), None]  # noqa: SLF001 - the encoders' contract.
        if parts[0] is None:
            return "its items do not all have one shape"
        if self.augmentations_[column] and any(
            np.isnan(part).any() for part in parts if part is not None
        ):
            return (
                "its items are padded, or lack some elements, which its"
                " augmentations' forwards do not read"
            )
        side = 1 if context_rows else 0
        baselines = encoder._baseline(given[side], parts[side])  # noqa: SLF001 - the encoders' contract.
        if baselines is None and not context_rows:
            mean = _context_mean(encoder, given[1], parts[0].shape[1:])
            if mean is None:
                return "its items do not all have one shape"
            baselines = np.broadcast_to(mean, parts[0].shape)
        params = encoder.get_params(deep=False)
        return _steps.Leaf(
            (str(column),),
            parts[0],
            parts[1],
            per_column=False,
            padded=bool(encoder.pads_items),
            baselines=baselines,
            element_ndim=encoder.element_ndim,
            source=(
                type(encoder),
                {
                    key: value
                    for key, value in params.items()
                    if key not in encoder._UNKEYED  # noqa: SLF001 - the encoders' contract.
                },
            ),
        )

    def _forward_leaves(
        self, tensors: Sequence[Any], through: Sequence[bool]
    ) -> Any:
        """The output columns of some rows, from their leaves, on the graph.

        For lazy's own use, with :meth:`_leaves`.

        Args:
            tensors: One torch tensor per leaf of :meth:`_leaves`.
            through: Whether each leaf of a column of items goes through
                its encoder, as :meth:`_leaves` returns it.

        Returns:
            What :meth:`transform` gives for the same rows, to float
            rounding, a torch tensor of shape (n_rows, n_features_out).
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        encoded = []
        for column, tensor, crossed in zip(
            self.encoders_, tensors, through, strict=False
        ):
            if crossed:
                for step in self.augmentations_[column]:
                    tensor = _steps.forward(step, tensor)
                parts = [self.encoders_[column].forward(tensor)]
                if column in self.statistics_:
                    parts.append(self.statistics_[column].forward(tensor))
                tensor = _joined(parts)
            encoded.append(tensor)
        blocks = self._split(encoded)
        others = None
        if len(tensors) > len(encoded):
            kept = tensors[-1]
            others = (
                _steps.forward(self.remainder_, kept) if through[-1] else kept
            )
        if others is None or not self._map.table_passes:
            return self._reduced(blocks, others)
        # The table passes beside the reduction, which reads none of its
        # columns; some of them, if it is selected.
        reduced = self._reduced(blocks, others[:, : len(self.remainder_mean_)])
        positions = getattr(self._map, "table_positions", None)
        if positions is not None:
            others = others[:, sorted(positions)]
        return torch.cat([reduced, others], dim=1)

    def _table(
        self, reduced: _typing.FloatArray, rest: pd.DataFrame
    ) -> pd.DataFrame:
        """The output table of some rows.

        Args:
            reduced: Their reduced columns, as :meth:`_reduced` gives them.
            rest: The other columns of the rows.

        Returns:
            The reduced columns, with the index of ``rest``; if the
            sources pass unchanged, the embeddings; then, if the table
            passes unchanged or is selected, its columns kept, as
            ``remainder`` gives them.
        """
        names = self.get_feature_names_out()
        table = pd.DataFrame(
            reduced, index=rest.index, columns=names[: reduced.shape[1]]
        )
        kept = self._kept(rest) if self._map.table_passes else None
        if kept is None:
            return table
        positions = getattr(self._map, "table_positions", None)
        if positions is not None:
            kept = kept.iloc[:, sorted(positions)]
        kept = kept.set_axis(names[reduced.shape[1] :], axis=1)
        return pd.concat([table, kept], axis=1)

    def _others(
        self, rest: pd.DataFrame, every: bool = False
    ) -> _typing.FloatArray:
        """The columns of the table, as numbers, which the reduction reads.

        The numeric and bool columns that ``remainder`` gives come first,
        then the encoded columns of the others (``table_encoders_``). Those
        reach the output only where the table is reduced; otherwise the
        table passes unchanged, its categories for the model to read.

        Args:
            rest: The columns that are not in ``columns``.
            every: Whether to read them even where the fitted reduction
                selects them, as a network that must beat it does.

        Returns:
            The table as numbers, float64, shape (n_rows, n_tabular); all
            ``NaN`` once a fit selects the table's columns, as
            :meth:`_reduced` reads none of them, unless ``every``.
        """
        # A table that passes unchanged is not read as numbers.
        if not (self.table_numeric_ or self.table_encoders_):
            return np.empty((len(rest), 0))
        if self._selects_table() and not every:
            # The reduction reads none of a selected table's columns, so
            # none is encoded: a category unseen in a column not selected
            # is no error.
            return np.full((len(rest), len(self.remainder_mean_)), np.nan)
        kept = self._kept(rest)
        if kept is None:
            return np.empty((len(rest), 0))
        # The columns as fit split them, by position, whatever their type
        # and names now.
        numeric = kept.iloc[:, self.table_numeric_].apply(
            pd.to_numeric, errors="coerce"
        )
        parts = [numeric.to_numpy(dtype=np.float64)]
        for position, encoder, width in self.table_encoders_:
            values = kept.iloc[:, [position]]
            missing = values.iloc[:, 0].isna().to_numpy()
            # A missing category is NaN in its columns, which then read
            # as their mean, as a missing number does.
            block = np.full((len(kept), width), np.nan)
            if (~missing).any():
                block[~missing] = _dense(encoder.transform(values[~missing]))
            parts.append(block)
        return np.hstack(parts)

    def _spread(self, n_tabular: int) -> _typing.FloatArray:
        """How much each column of the table is shrunk after standardizing.

        Args:
            n_tabular: The number of columns of the table, as numbers.

        Returns:
            1 for a numeric column, and ``sqrt(k - 1)`` for each of the
            ``k > 1`` columns that an encoder makes of one column, so that
            the column counts as one in the reduction; shape (n_tabular,).
        """
        spread = [
            np.full(width, math.sqrt(max(width - 1, 1)))
            for _, _, width in self.table_encoders_
        ]
        n_numeric = n_tabular - sum(map(len, spread))
        return np.concatenate([np.ones(n_numeric), *spread])

    def _kept(self, rest: pd.DataFrame) -> pd.DataFrame | None:
        """The other columns as ``remainder`` leaves them; ``None`` if none.

        Args:
            rest: The columns that are not in ``columns``.

        Returns:
            The frame of the columns kept, with the index of ``rest``.
        """
        if isinstance(self.remainder_, str):
            return rest if self.remainder_ == "passthrough" else None
        made = self.remainder_.transform(rest)
        if isinstance(made, pd.DataFrame):
            return made
        return pd.DataFrame(np.asarray(made), index=rest.index)

    def get_feature_names_out(
        self, input_features: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.object_]:
        """The names of the output columns.

        Args:
            input_features: Ignored; scikit-learn passes it.

        Returns:
            ``<column>__pc0`` onwards for each column's components,
            ``<column>__statistics__pc0`` onwards for its block of
            statistics' and ``table__pc0`` onwards for the table's
            (``__pls0`` from ``"pls"``, ``__rp0`` from ``"random"``, and
            ``__z0`` from a trained ``"separate"`` network that was kept).
            If the sources pass unchanged, ``<column>__<name>`` with each
            encoder's names (``notes__text_hashing_3``,
            ``poster__statistics__mean0``), then ``remainder__<column>``
            for each column of the table. The columns of a module, or of a
            network that mixes the sources, are ``embedding__z0`` onwards.
            Beside reduced columns, a column of items that passes unchanged
            follows them, with its encoder's names, then
            ``remainder__<column>`` for each column of a table that passes
            unchanged.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
        """
        del input_features  # Unused: the fitted table names the columns.
        validation.check_is_fitted(self, "encoders_")
        return np.array(self._map.names(self._item_keys()), dtype=object)

    def _remainder_names(self) -> list[str]:
        """``remainder__<column>`` for each column kept, in order."""
        return _remainder_names(self._rest_names)

    def _names_of(self, rest: pd.DataFrame) -> list[Any]:
        """The names of the columns kept of the context's other columns.

        They are the columns' own labels if they pass through, the names
        the transformer gives if it has ``get_feature_names_out``, and
        else those of the frame it makes.
        """
        if hasattr(self.remainder_, "get_feature_names_out"):
            return list(self.remainder_.get_feature_names_out())
        kept = self._kept(rest)
        return [] if kept is None else list(kept.columns)


def _remainder_names(names: Sequence[Any]) -> list[str]:
    """``remainder__<column>`` for each column of the table, in order."""
    return [f"remainder__{name}" for name in names]


def _names(
    column: Hashable,
    encoder: _base.BaseEncoder,
    statistics: _base.BaseEncoder | None = None,
    moved: Sequence[str] = (),
) -> list[str]:
    """The columns of a column's encoding, as ``embedding_names_``.

    Args:
        column: The column of items.
        encoder: Its fitted encoder.
        statistics: The fitted encoder of its block of statistics, or
            ``None`` for none.
        moved: The names in the block of the last columns of ``encoder``,
            which join it.

    Returns:
        ``<column>__<name>`` with each name of the encoder, then
        ``<column>__statistics__<name>`` for each column of the block:
        ``moved``, then each name of ``statistics`` without its encoder's
        modality and class, as ``mean0``.
    """
    own = [str(name) for name in encoder.get_feature_names_out()]
    kept = len(own) - len(moved)
    block = list(moved)
    if statistics is not None:
        block += _bare(statistics, statistics.get_feature_names_out())
    return [
        *(f"{column}__{name}" for name in own[:kept]),
        *(f"{column}__{_STATISTICS}__{name}" for name in block),
    ]


def _bare(encoder: _base.BaseEncoder, names: Iterable[Any]) -> list[str]:
    """Names of an encoder's columns without its modality and class."""
    prefix = f"{encoder.modality}_{type(encoder).__name__.lower()}_"
    return [str(name).removeprefix(prefix) for name in names]


def _label(key: tuple[str, Hashable]) -> str:
    """How the names of a source of the columns of items start.

    Args:
        key: The source's key, as :attr:`Tabularizer.methods_` names it.

    Returns:
        Its column, or ``<column>__statistics`` for a block of statistics.
    """
    of, column = key
    return f"{column}__{_STATISTICS}" if of == _STATISTICS else str(column)


def _as_source(key: tuple[Any, Any]) -> tuple[Any, Any]:
    """What a source's column reads, as ``sources_`` gives it.

    Args:
        key: The source's key, as :attr:`Tabularizer.origins_` gives it.

    Returns:
        ``("items", column)`` for a block of statistics; else ``key``.
    """
    of, column = key
    return ("items", column) if of == _STATISTICS else key


def _statistics_encoder(
    column: Hashable, block: Source, encoder: _base.BaseEncoder, items: Any
) -> _base.BaseEncoder:
    """A new encoder, unfitted, of a column's block of statistics.

    Args:
        column: The column, for the errors.
        block: The block's :class:`Source`.
        encoder: The column's encoder, unfitted.
        items: The column's items that both encoders read.

    Returns:
        The block's encoder: if ``block`` names none, the statistics
        encoder of ``encoder``'s modality, set to suit the column as its
        ``_as_block_beside`` sets it, with ``encoder``'s ``cache``.

    Raises:
        TypeError: As :func:`_encoder` raises.
        UnknownNameError: As :func:`_encoder` raises.
        ValueError: If ``block`` names no encoder and the modality has no
            statistics encoder, or that encoder cannot read the items.
    """
    if block.encoder is not None:
        return _encoder(column, block.encoder)
    modality = encoder.modality
    name = _statistics_name(modality)
    if name not in registry.ENCODERS:
        raise ValueError(
            f"columns[{column!r}] has a block of statistics, but its"
            f" encoder's modality, {modality!r}, has no statistics encoder;"
            " give the block one, as statistics=lazy.Source(<encoder>)"
        )
    default = registry.get_encoder(name)
    try:
        block_encoder = default._as_block_beside(encoder, items)  # noqa: SLF001 - the encoders' contract.
    except ValueError as error:
        raise ValueError(
            f"columns[{column!r}] has a block of statistics, which"
            f" {name!r} reads of its items: {error}; for no block, set"
            f" statistics=False, or columns[{column!r}]=lazy.Source(...,"
            " statistics=False)"
        ) from error
    # The block files its statistics where the column files its embeddings,
    # so a second fit reads no raw item again.
    if (
        "cache" in encoder.get_params()
        and "cache" in block_encoder.get_params()
    ):
        block_encoder.set_params(cache=encoder.get_params()["cache"])
    return block_encoder


def _joined(parts: Sequence[Any]) -> Any:
    """Arrays of some rows side by side; one part as it is.

    Args:
        parts: Numpy arrays or torch tensors of one kind, shape (n_rows,
            width).

    Returns:
        Them side by side, shape (n_rows, total width).
    """
    if len(parts) == 1:
        return parts[0]
    xp = array_api_compat.array_namespace(*parts)
    return xp.concat(list(parts), axis=1)


# How many context items :func:`_context_mean` stacks at once.
_MEAN_CHUNK = 256


def _context_mean(
    encoder: _base.BaseEncoder, items: Any, shape: tuple[int, ...]
) -> _typing.FloatArray | None:
    """The mean of a column's context items over the elements they have.

    It stacks the items a chunk at a time, so that the whole context is
    never in memory. An element that no item has takes the mean of all
    the elements that the items have.

    Args:
        encoder: The column's encoder, which has a forward.
        items: The context's items.
        shape: The trailing shape of the rows to explain. A padded item is
            aligned with them on its encoder's side and cut to their
            length; the elements it loses are beyond every row to explain.

    Returns:
        The mean, float64, of shape ``shape``; ``None`` if an item is
        missing or has no array, or the items do not stack with that
        shape.
    """
    total, count = np.zeros(shape), np.zeros(shape)
    for start in range(0, len(items), _MEAN_CHUNK):
        part = encoder._stacked(items.iloc[start : start + _MEAN_CHUNK])  # noqa: SLF001 - the encoders' contract.
        if part is None or part.shape[2:] != shape[1:]:
            return None
        if encoder.pads_items:
            length = min(part.shape[1], shape[0])
            aligned = np.full((len(part), *shape), np.nan)
            if encoder.pads_items == "left":
                aligned[:, shape[0] - length :] = part[
                    :, part.shape[1] - length :
                ]
            else:
                aligned[:, :length] = part[:, :length]
            part = aligned
        elif part.shape[1:] != shape:
            return None
        observed = np.isfinite(part)
        total += np.where(observed, part, 0.0).sum(axis=0)
        count += observed.sum(axis=0)
    fallback = total.sum() / max(count.sum(), 1)
    return np.where(count > 0, total / np.maximum(count, 1), fallback)


def _principal_components(
    standardized: _typing.FloatArray, n_components: int, eps: float
) -> tuple[_typing.FloatArray, _typing.FloatArray, _typing.FloatArray]:
    """The leading principal components of the rows of one source.

    This is scikit-learn's ``PCA(svd_solver="full")``: the same SVD, sign
    convention and variances. LAPACK's default driver, ``gesdd``, fails to
    converge on some matrices and platforms; then the SVD runs again with the
    ``gesvd`` driver.

    Unlike scikit-learn's, it keeps only the components that the rows
    span, as :func:`numpy.linalg.matrix_rank` counts them at ``eps`` but
    with ``n_columns`` in place of ``max(n_rows, n_columns)``, so that more
    rows never drop more components; and always the first.

    Args:
        standardized: Standardized rows of one source, shape
            ``(n_rows, n_columns)``.
        n_components: The most components to keep, at most
            ``min(n_rows - 1, n_columns)``.
        eps: The machine epsilon of the precision the source was
            computed in.

    Returns:
        The column means, shape ``(n_columns,)``; the components, shape
        ``(n_kept, n_columns)``, ``n_kept <= n_components``; and the variance
        each explains, shape ``(n_kept,)``.

    Raises:
        numpy.linalg.LinAlgError: If neither driver converges.
    """
    mean = standardized.mean(axis=0)
    centred = standardized - mean
    try:
        u, singular, vt = linalg.svd(centred, full_matrices=False)
    except np.linalg.LinAlgError:
        u, singular, vt = linalg.svd(
            centred, full_matrices=False, lapack_driver="gesvd"
        )
    _, vt = extmath.svd_flip(u, vt, u_based_decision=False)
    variances = singular**2 / (len(standardized) - 1)
    tolerance = singular[0] * standardized.shape[1] * eps
    # A constant source keeps its first component, so a Tabularizer always
    # has a column.
    n_kept = min(n_components, max(1, int((singular > tolerance).sum())))
    return mean, vt[:n_kept], variances[:n_kept]


def _noise_edge(n_varying: int, n_rows: int) -> float:
    """The largest eigenvalue that noise reaches, by Marchenko and Pastur.

    The eigenvalues of the correlation matrix of ``n_varying`` independent
    columns over ``n_rows`` rows, centred, fill
    ``[(1 - sqrt(r))**2, (1 + sqrt(r))**2]`` as both grow, with
    ``r = n_varying / (n_rows - 1)``: the centring leaves the rows
    ``n_rows - 1`` degrees of freedom. This is the upper edge.

    Args:
        n_varying: The columns that vary, at least 1.
        n_rows: The rows, at least 2.

    Returns:
        ``(1 + sqrt(n_varying / (n_rows - 1)))**2``.
    """
    return (1.0 + math.sqrt(n_varying / (n_rows - 1))) ** 2


def _above_noise(
    variances: _typing.FloatArray,
    total_variance: float,
    n_varying: int,
    n_rows: int,
) -> tuple[int, float | None]:
    """How many leading principal components of a source lie above noise.

    Each variance is read in units of the mean variance of the source's
    columns that vary, ``total_variance / n_varying``, which makes it an
    eigenvalue of their correlation matrix when each was standardized on
    these rows, and is compared with :func:`_noise_edge`. The variances
    fall, so those above the edge come first.

    Args:
        variances: The variance that each leading principal component of
            the standardized source explains, falling, shape
            (n_components,).
        total_variance: The source's total variance, the trace of its
            covariance over every component.
        n_varying: The source's columns that vary.
        n_rows: The rows it is fitted on.

    Returns:
        A tuple (k, edge): the number of components above the edge, at
        least 1, so that a source keeps its first, and at most
        ``len(variances)``; and the edge, in units of the mean variance,
        if it cut a component, else ``None``, as with fewer than 2 rows or
        no column that varies, which keep every component.
    """
    unit = total_variance / max(n_varying, 1)
    if n_rows < 2 or n_varying < 1 or unit <= 0:
        return len(variances), None
    edge = _noise_edge(n_varying, n_rows)
    above = max(1, int((variances > edge * unit).sum()))
    if above >= len(variances):
        return len(variances), None
    return above, edge


# The most folds of the cross-validation that ranks the PLS components.
# The folds of the cross-validation of PLS, and the fewest rows that a
# source cross-validates on: four rows a fold, so that each fold's mean
# squared error, whose spread gives the standard error, averages at least
# four.
_PLS_FOLDS = 5
_PLS_MIN_ROWS = 4 * _PLS_FOLDS


def _partial_least_squares(
    standardized: _typing.FloatArray,
    y: _typing.FloatArray,
    n_components: int,
    eps: float,
    rng: np.random.Generator,
) -> tuple[_typing.FloatArray, _typing.FloatArray, _typing.FloatArray]:
    """The partial least squares directions of one source that predict.

    The components are PLS1's (:func:`_nipals`) on all the rows, as many
    as :func:`_chosen_q2` chooses from their cross-validated ``Q^2``
    (:func:`_cross_validated_press`); each one's gain is its share of
    the rise to the chosen ``Q^2`` (:func:`_concave_slopes`). The target
    is divided by its largest absolute value first, and again once
    centred, so that no product overflows or underflows; neither the
    rotations nor the gains depend on its scale.

    Args:
        standardized: Standardized rows of one source, shape
            ``(n_rows, n_columns)``.
        y: Their targets, finite, shape ``(n_rows,)``.
        n_components: The most components to keep, at least 1.
        eps: The machine epsilon of the precision the source was
            computed in.
        rng: The generator that shuffles the rows into folds.

    Returns:
        The column means, shape ``(n_columns,)``; the rotations, shape
        ``(n_kept, n_columns)``, which map the centred rows to the scores,
        as scikit-learn's ``PLSRegression(scale=False).x_rotations_`` do;
        and the gain of each, shape ``(n_kept,)``. A source with no
        component chosen, as when the targets are constant or it has
        fewer than ``_PLS_MIN_ROWS`` rows, keeps one rotation of zeros,
        of gain 0.
    """
    mean = standardized.mean(axis=0)
    centred = standardized - mean
    target = _unit_target(y)
    gains = np.zeros(0)
    if len(centred) >= _PLS_MIN_ROWS:
        press, sizes = _cross_validated_press(
            centred, target, n_components, eps, rng
        )
        gains = _concave_slopes(_chosen_q2(press, sizes))
    found = list(itertools.islice(_nipals(centred, target, eps), len(gains)))
    if not found:
        return mean, np.zeros((1, len(mean))), np.zeros(1)
    weights = np.array([weight for weight, _, _ in found])
    loadings = np.array([loading for _, loading, _ in found])
    # R = W (P^T W)^-1, as rows: R^T solves (W P^T) R^T = W.
    rotations = np.linalg.solve(weights @ loadings.T, weights)
    return mean, rotations, gains[: len(found)]


def _unit_target(y: _typing.FloatArray) -> _typing.FloatArray:
    """The targets centred, with a largest absolute value of 1.

    Args:
        y: Finite targets, shape ``(n_rows,)``.

    Returns:
        The targets less their mean, over the largest absolute value of
        that, shape ``(n_rows,)``; zeros if they are constant up to
        float64 rounding.
    """
    largest = float(np.abs(y).max(initial=0.0))
    if largest == 0:
        return np.zeros_like(y)
    # Divided first, so that the mean and the spread cannot overflow.
    unit = y / largest
    _, _, varies = _finite_moments(unit[:, None], float(np.finfo(float).eps))
    if not varies[0]:
        return np.zeros_like(y)
    centred = unit - unit.mean()
    return centred / np.abs(centred).max()


def _nipals(
    centred: _typing.FloatArray, target: _typing.FloatArray, eps: float
) -> Iterator[tuple[_typing.FloatArray, _typing.FloatArray, float]]:
    """PLS1's components of centred rows, one at a time, by NIPALS.

    Each weight is the covariance of the columns left with the target,
    normalized, with its largest element positive; the columns then lose
    their regression on its score. The columns left are orthogonal to the
    earlier scores, so their covariance with the target is that with the
    target left, which need not be deflated.

    It stops when the columns left are rounding, their Frobenius norm at
    most ``eps * width * ||X||``, as :func:`_principal_components` counts
    the rank but with the Frobenius norm ``||X||`` of the rows in place
    of their largest singular value; or at a weight whose covariance is
    within the rounding of the values, ``eps * ||X|| * ||y||``, the most
    that a relative error of ``eps`` in each value moves it. Each
    component costs four products of the rows, ``O(n_rows * n_columns)``.

    Args:
        centred: Centred rows, shape ``(n_rows, n_columns)``; not
            modified.
        target: Their centred targets, shape ``(n_rows,)``.
        eps: The machine epsilon of the precision of the rows.

    Yields:
        Each component's weight and loading, shape ``(n_columns,)``, and
        the coefficient of the target's regression on its score.
    """
    residual = centred.copy()
    spread = float(np.linalg.norm(residual))
    rounded_columns = eps * centred.shape[1] * spread
    rounded_covariance = eps * spread * float(np.linalg.norm(target))
    first = True
    while first or np.linalg.norm(residual) > rounded_columns:
        first = False
        covariance = residual.T @ target
        size = float(np.linalg.norm(covariance))
        if size <= rounded_covariance:
            return
        weight = covariance / size
        weight *= np.sign(weight[np.argmax(np.abs(weight))])
        score = residual @ weight
        norm = float(score @ score)
        loading = residual.T @ score / norm
        # BLAS's rank-one update, in place: the C-ordered residual's
        # transpose is the Fortran-ordered matrix it updates.
        residual = linalg.blas.dger(
            -1.0, loading, score, a=residual.T, overwrite_a=True
        ).T
        yield weight, loading, float(score @ target) / norm


def _cross_validated_press(
    centred: _typing.FloatArray,
    target: _typing.FloatArray,
    n_components: int,
    eps: float,
    rng: np.random.Generator,
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """The squared errors of PLS1 out of fold, by fold and component.

    The rows are shuffled into ``min(5, n_rows)`` folds. Each fold is
    predicted by PLS1 fitted on the other rows, which are standardized on
    their own means and standard deviations, the held-out rows with them,
    with ``a = 0, 1, ...`` components; with none it is predicted by the
    other rows' mean target.

    Args:
        centred: Centred rows of one source, shape ``(n_rows,
            n_columns)``.
        target: Their centred targets, shape ``(n_rows,)``.
        n_components: The most components.
        eps: The machine epsilon of the precision of the rows.
        rng: The generator that shuffles the rows into folds.

    Returns:
        A tuple (press, sizes): the sum of each fold's squared errors
        with ``a`` components, shape ``(n_evaluated + 1, n_folds)``, up
        to ``n_components`` or until no fold has another component above
        rounding, only ``a = 0`` for a constant target; and the number of
        rows each fold holds out, shape ``(n_folds,)``. It costs
        ``n_folds`` fits of PLS1 on most of the rows.
    """
    folds = [
        _Fold.of(centred, target, held, eps)
        for held in _folds(len(centred), rng)
    ]
    press = [[fold.press() for fold in folds]]
    while sum(press[0]) > 0 and len(press) <= n_components:
        moved = [fold.step() for fold in folds]
        if not any(moved):
            break
        press.append([fold.press() for fold in folds])
    sizes = np.array([len(fold.target) for fold in folds], dtype=float)
    return np.array(press), sizes


def _chosen_q2(
    press: _typing.FloatArray, sizes: _typing.FloatArray
) -> _typing.FloatArray:
    """``Q^2`` of the components a source keeps, by the one-SE rule.

    ``Q^2_a = 1 - PRESS_a / PRESS_0``, with ``PRESS_a`` the squared
    errors of all the folds with ``a`` components. ``PRESS_a / n_rows``
    is about the mean of the folds' mean squared errors, so the standard
    error of ``Q^2_a`` is ``n_rows * sd / (sqrt(n_folds) * PRESS_0)``,
    with ``sd`` the standard deviation of those over the folds. The
    source keeps the fewest components whose ``Q^2`` is within one
    standard error of the largest, and none unless that ``Q^2`` is more
    than one of its own standard errors above 0.

    Args:
        press: The squared errors of each fold with ``a = 0, 1, ...``
            components, shape ``(n_evaluated + 1, n_folds)``, as
            :func:`_cross_validated_press` gives them.
        sizes: The number of rows each fold holds out, shape
            ``(n_folds,)``.

    Returns:
        ``Q^2_a`` for ``a = 1`` to the number kept, shape ``(n_kept,)``;
        empty if none is kept.
    """
    total = press.sum(axis=1)
    if len(total) < 2 or total[0] <= 0:
        return np.zeros(0)
    q2 = 1.0 - total[1:] / total[0]
    errors = press[1:] / sizes
    error = errors.std(axis=1, ddof=1) / np.sqrt(len(sizes))
    error = error * sizes.sum() / total[0]
    peak = int(np.argmax(q2))
    kept = int(np.argmax(q2 >= q2[peak] - error[peak]))
    if q2[kept] <= error[kept]:
        return np.zeros(0)
    return q2[: kept + 1]


def _concave_slopes(q2: _typing.FloatArray) -> _typing.FloatArray:
    """Each component's share of the rise of ``Q^2`` to its peak.

    The slopes of the least concave majorant of the points ``(0, 0)``
    and ``(a, Q^2_a)`` up to the first largest ``Q^2_a``: positive and
    non-increasing, so that ranking components by them keeps each source's
    first ones, and they add up to the peak. A component that predicts
    nothing on its own, but sets up the next that does, shares its slope.

    Args:
        q2: ``Q^2_a`` for ``a = 1, 2, ...``, shape ``(n,)``.

    Returns:
        The slopes of components ``1`` to the peak, shape ``(n_peak,)``;
        empty if no ``Q^2_a`` is positive.
    """
    if not len(q2) or q2.max() <= 0:
        return np.zeros(0)
    points = np.r_[0.0, q2[: int(np.argmax(q2)) + 1]]
    hull = [0]
    for k in range(1, len(points)):
        # Drop a vertex on or under the chord from the one before it.
        while len(hull) > 1 and (points[hull[-1]] - points[hull[-2]]) * (
            k - hull[-2]
        ) <= (points[k] - points[hull[-2]]) * (hull[-1] - hull[-2]):
            hull.pop()
        hull.append(k)
    slopes = np.empty(len(points) - 1)
    for start, end in itertools.pairwise(hull):
        slopes[start:end] = (points[end] - points[start]) / (end - start)
    return slopes


@dataclasses.dataclass
class _Fold:
    """One fold of the cross-validation of PLS1, a component at a time.

    Attributes:
        steps: The components of PLS1 on the other rows, from
            :func:`_nipals`.
        held: The held-out rows, standardized by the others' means and
            standard deviations, shape ``(n_held, n_columns)``.
        target: Their targets, shape ``(n_held,)``.
        guess: Their predictions with the components so far, shape
            ``(n_held,)``.
        rotations: The rotation of each component so far.
        loadings: The loading of each component so far.
    """

    steps: Iterator[tuple[_typing.FloatArray, _typing.FloatArray, float]]
    held: _typing.FloatArray
    target: _typing.FloatArray
    guess: _typing.FloatArray
    rotations: list[_typing.FloatArray] = dataclasses.field(
        default_factory=list
    )
    loadings: list[_typing.FloatArray] = dataclasses.field(default_factory=list)

    @classmethod
    def of(
        cls,
        centred: _typing.FloatArray,
        target: _typing.FloatArray,
        held: _typing.IntArray,
        eps: float,
    ) -> _Fold:
        """The fold that holds out some rows, with no component yet.

        Args:
            centred: All the rows, standardized, shape ``(n_rows,
                n_columns)``.
            target: Their targets, shape ``(n_rows,)``.
            held: The positions of the rows held out.
            eps: The machine epsilon of the precision of the rows.

        Returns:
            The fold, whose predictions are the other rows' mean target.
        """
        others = np.ones(len(centred), dtype=bool)
        others[held] = False
        rows, values = centred[others], target[others]
        # Standardized on these rows alone, as the fit on all rows is on
        # all of them.
        mean, scale, _ = _finite_moments(rows, eps)
        level = float(values.mean())
        return cls(
            _nipals((rows - mean) / scale, values - level, eps),
            (centred[held] - mean) / scale,
            target[held],
            np.full(len(held), level),
        )

    def press(self) -> float:
        """The sum of the squared errors of the predictions so far."""
        return float(((self.target - self.guess) ** 2).sum())

    def step(self) -> bool:
        """Adds the next component; whether there was one above rounding."""
        step = next(self.steps, None)
        if step is not None:
            weight, loading, coefficient = step
            # The newest rotation: its product with each earlier loading
            # is 0 and with its own 1, as for R = W (P^T W)^-1.
            rotation = weight.copy()
            for earlier, one in zip(self.rotations, self.loadings, strict=True):
                rotation -= earlier * (one @ weight)
            self.rotations.append(rotation)
            self.loadings.append(loading)
            self.guess = self.guess + (self.held @ rotation) * coefficient
        return step is not None


def _folds(n_rows: int, rng: np.random.Generator) -> list[_typing.IntArray]:
    """The rows held out by each fold of a cross-validation, shuffled.

    Args:
        n_rows: The number of rows, at least 2.
        rng: The generator of the shuffle.

    Returns:
        ``min(5, n_rows)`` arrays of row positions, of sizes that differ
        by at most 1, which together hold each row once.
    """
    order = rng.permutation(n_rows)
    return np.array_split(order, min(_PLS_FOLDS, n_rows))


def _random_directions(
    width: int, n_directions: int, rng: np.random.Generator
) -> _typing.FloatArray:
    """Orthonormal directions drawn uniformly at random.

    Gram-Schmidt on rows of standard normal draws: the Q of the QR
    decomposition of their transpose, its signs set by R's diagonal,
    which makes the directions uniform over the orthonormal sets (Haar).
    Direction ``i`` depends on the first ``i + 1`` rows drawn alone, so
    fewer directions are the first of more.

    Args:
        width: The number of columns of the source.
        n_directions: The number of directions, at most ``width``.
        rng: The generator of the draws.

    Returns:
        The directions, orthonormal rows, shape ``(n_directions, width)``.
    """
    q, r = np.linalg.qr(rng.standard_normal((n_directions, width)).T)
    return (q * np.sign(np.diag(r))).T


def _ranked(
    reduced: Sequence[int],
    values: Mapping[int, _typing.FloatArray],
    varying: Sequence[int],
    pooled: Sequence[int],
    own: Mapping[int, int],
    target: int,
) -> tuple[_typing.IntArray, list[float], list[int], list[int]]:
    """The components that each budget keeps, by their scores.

    Each budget keeps its best components; a source's first component is
    kept before any other, if each source that shares its budget can keep
    one. The sort is stable, so that components that tie keep their
    order.

    Args:
        reduced: The sources reduced, in order.
        values: The score of each direction of each, by its place.
        varying: The number of columns of each source that vary.
        pooled: The sources that share ``target``.
        own: The cap of each source with a budget of its own.
        target: The budget that ``pooled`` share.

    Returns:
        A tuple (kept, scores, owners, numbers): the components kept, as
        positions in the three lists, sorted; and the score, the source
        and the number within its source of each component of the
        sources of ``pooled`` and ``own``.
    """
    scores: list[float] = []
    owners: list[int] = []
    numbers: list[int] = []
    for index in reduced:
        if index not in pooled and index not in own:
            continue
        room = index in own or target >= len(pooled)
        for number, value in enumerate(values[index]):
            first = number == 0 and room and varying[index] > 0 and value > 0
            scores.append(np.inf if first else float(value))
            owners.append(index)
            numbers.append(number)
    ranked = np.array(scores)
    sources = np.array(owners)
    budgets = [(np.isin(sources, pooled), target)]
    budgets.extend((sources == index, cap) for index, cap in own.items())
    kept = np.sort(
        np.concatenate(
            [
                np.flatnonzero(chosen)[
                    np.argsort(-ranked[chosen], kind="stable")[:budget]
                ]
                for chosen, budget in budgets
            ]
        )
    )
    return kept, scores, owners, numbers


def _allocated(
    reduced: Sequence[int],
    values: Mapping[int, _typing.FloatArray],
    varying: Sequence[int],
    pooled: Sequence[int],
    own: Mapping[int, int],
    target: int,
    sizes: Sequence[int],
    methods: Sequence[str],
) -> tuple[
    list[int],
    int,
    list[int],
    tuple[_typing.IntArray, list[float], list[int], list[int]],
]:
    """Each source's share of the budget, after the shares returned.

    A source selected whose share covers its columns passes whole, and the
    rest of its share returns to the sources still sharing, which are
    ranked again, until no other source's share covers its columns.

    Args:
        reduced: As :func:`_ranked` takes them.
        values: Likewise.
        varying: Likewise.
        pooled: The sources that share ``target`` at first.
        own: As :func:`_ranked` takes them.
        target: The budget that ``pooled`` share at first.
        sizes: The number of columns that each source passes whole.
        methods: The method of each source.

    Returns:
        A tuple (pooled, target, whole, ranked): the sources still
        sharing and their budget; the sources that pass whole, in order;
        and the components kept, as :func:`_ranked` gives them.
    """
    pooled = list(pooled)
    whole: list[int] = []
    while True:
        ranked = _ranked(reduced, values, varying, pooled, own, target)
        kept, _, owners, _ = ranked
        counts = np.bincount(
            np.array(owners, dtype=int)[kept], minlength=len(sizes)
        )
        full = [
            index
            for index in pooled
            if methods[index] in _SELECT and counts[index] >= sizes[index]
        ]
        if not full:
            return pooled, target, sorted(whole), ranked
        whole.extend(full)
        pooled = [index for index in pooled if index not in full]
        target -= sum(sizes[index] for index in full)


def _selection(
    method: str,
    source: _typing.FloatArray,
    owners: _typing.IntArray,
    grouped: set[int],
    k: int,
    y: _typing.FloatArray | _typing.IntArray | None,
    width: int,
    varies: npt.NDArray[np.bool_],
) -> list[int]:
    """The ``k`` columns of a source that a selection keeps, in its order.

    Each column of the source, as given, may be encoded to several columns
    read as numbers, such as a category of the table; it is chosen once,
    with all of them. ``"qr"`` and ``"leverage"`` read each category as
    its unit: an orthonormal basis of its columns, at unit variance per
    dimension, so that neither its number of values nor ``spread`` sets
    its weight (:func:`_units`); a number is read as it is.

    Args:
        method: ``"qr"``, the order in which a QR pivoting by blocks picks
            the columns (:func:`_block_pivots`); ``"leverage"``, the sum of
            each column's squared loadings on the ``k`` leading right
            singular vectors, a category's over its dimensions and divided
            by their number; or ``"corr"``, from the smallest p-value of
            :func:`_association` up.
        source: The standardized rows, shape (n_rows, n_read).
        owners: The column that each column read encodes, shape (n_read,).
        grouped: The columns that are categories.
        k: How many columns to keep, fewer than the source has.
        y: The targets of the rows, shape (n_rows,), for ``"corr"``.
        width: The number of columns of the source, as given; one that is
            read as no column comes last.
        varies: Whether each column read varies, shape (n_read,); a column
            that does not, ``"corr"`` puts last.

    Returns:
        The positions of the columns kept, from the first chosen; ties
        in the order of the columns.
    """
    if method == "corr":
        assert y is not None  # Given for "corr".
        log_p = _association(source, owners, grouped, y, width, varies)
        return np.argsort(log_p, kind="stable")[:k].tolist()
    units, unit_of, dimensions = _units(source, owners, grouped, width)
    if method == "qr":
        return _block_pivots(units, unit_of, dimensions, k)
    _, _, vt = linalg.svd(units, full_matrices=False)
    loadings = np.bincount(
        unit_of, weights=(vt[:k] ** 2).sum(axis=0), minlength=width
    )
    scores = np.divide(
        loadings, dimensions, out=np.zeros(width), where=dimensions > 0
    )
    return np.argsort(-scores, kind="stable")[:k].tolist()


def _units(
    source: _typing.FloatArray,
    owners: _typing.IntArray,
    grouped: set[int],
    width: int,
) -> tuple[_typing.FloatArray, _typing.IntArray, _typing.IntArray]:
    """A source with each category read as an orthonormal unit.

    A numeric column stays as it is. A category's columns are replaced by
    an orthonormal basis of their span, scaled to unit variance per
    dimension, as a standardized column is: a category of ``g`` values
    has ``g - 1`` dimensions, and one of two values reads as its 0/1
    column standardized does, up to sign.

    Args:
        source: The standardized rows, shape (n_rows, n_read).
        owners: The column that each column read encodes, shape (n_read,).
        grouped: The columns that are categories.
        width: The number of columns of the source, as given.

    Returns:
        A tuple (units, unit_of, dimensions): the rows, shape (n_rows,
        n_units); the column that each column of ``units`` reads, shape
        (n_units,); and the number of dimensions of each column of the
        source, 0 for one that is constant or read as no column, shape
        (width,).
    """
    n_rows = len(source)
    parts: list[_typing.FloatArray] = []
    unit_of: list[int] = []
    dimensions = np.zeros(width, dtype=np.intp)
    for owner in range(width):
        columns = source[:, owners == owner]
        if not columns.shape[1]:
            continue
        if owner not in grouped:
            parts.append(columns)
            unit_of.extend([owner] * columns.shape[1])
            dimensions[owner] = columns.shape[1]
            continue
        centred = columns - columns.mean(axis=0)
        left, singular, _ = linalg.svd(centred, full_matrices=False)
        tolerance = singular[:1].max(initial=0.0) * max(centred.shape)
        rank = int((singular > tolerance * np.finfo(np.float64).eps).sum())
        parts.append(left[:, :rank] * math.sqrt(n_rows))
        unit_of.extend([owner] * rank)
        dimensions[owner] = rank
    units = np.hstack(parts) if parts else np.empty((n_rows, 0))
    return units, np.array(unit_of, dtype=np.intp), dimensions


# The relative difference within which two residual norms tie.
_TIE = 1e-9


def _block_pivots(
    units: _typing.FloatArray,
    unit_of: _typing.IntArray,
    dimensions: _typing.IntArray,
    k: int,
) -> list[int]:
    """The first ``k`` columns that a QR pivoting by blocks picks.

    Each step picks the column, a category with all its dimensions, whose
    columns of ``units`` have the largest squared norm per dimension once
    the span of those picked before is projected out, and adds their span.
    Norms within a relative ``_TIE`` of each other tie, and the first
    column wins. A column whose residual is rounding, or that has no
    dimension, follows in the order of the columns.

    Args:
        units: The rows, as :func:`_units` gives them, shape (n_rows,
            n_units).
        unit_of: The column that each column of ``units`` reads, shape
            (n_units,).
        dimensions: The number of dimensions of each column, shape
            (width,).
        k: How many columns to pick.

    Returns:
        The positions of the columns picked, in the order picked.
    """
    width = len(dimensions)
    residual = units.copy()
    norms = np.bincount(
        unit_of, weights=(residual**2).sum(axis=0), minlength=width
    )
    floor = norms.max(initial=0.0) * len(units) * np.finfo(np.float64).eps
    left = [owner for owner in range(width) if dimensions[owner] > 0]
    picked: list[int] = []
    while left and len(picked) < k:
        per = norms[left] / dimensions[left]
        if per.max() <= floor:
            break
        # Norms equal but for rounding tie, and go in the columns' order.
        best = int(np.flatnonzero(per >= per.max() * (1 - _TIE))[0])
        owner = left.pop(best)
        picked.append(owner)
        columns = residual[:, unit_of == owner]
        basis, singular, _ = linalg.svd(columns, full_matrices=False)
        tolerance = singular[:1].max(initial=0.0) * max(columns.shape)
        basis = basis[:, singular > tolerance * np.finfo(np.float64).eps]
        residual -= basis @ (basis.T @ residual)
        norms = np.bincount(
            unit_of, weights=(residual**2).sum(axis=0), minlength=width
        )
    rest = [owner for owner in range(width) if owner not in picked]
    return [*picked, *rest][:k]


def _association(
    source: _typing.FloatArray,
    owners: _typing.IntArray,
    grouped: set[int],
    y: _typing.FloatArray | _typing.IntArray,
    width: int,
    varies: npt.NDArray[np.bool_],
) -> _typing.FloatArray:
    """The log p-value of each column's association with the targets' ranks.

    Each column is scored by how unlikely its association with the ranks
    of the targets is if the two are independent, so that columns of any
    number of values compare on one scale. A numeric column of Spearman
    correlation ``rho`` over ``n`` rows takes the two-sided p-value of
    ``t = rho sqrt((n - 2) / (1 - rho^2))`` under Student's t with
    ``n - 2`` degrees of freedom, as :func:`scipy.stats.spearmanr` gives
    it. A category (its columns read, a row's values together) of ``g``
    values takes the p-value of the Kruskal-Wallis test of the ranks over
    its values: ``H = (n - 1) eta^2``, with ``eta^2`` the share of the
    ranks' variance between its values (with ties, the corrected ``H``),
    under chi-squared with ``g - 1`` degrees of freedom, as
    :func:`scipy.stats.kruskal` gives it. A column that does not vary, a
    category of one value, a constant target, or fewer than 3 rows give
    ``inf``, after every p-value. Targets that are classes are scored as
    :func:`_class_association` scores them.

    Args:
        source: The standardized rows, shape (n_rows, n_read).
        owners: The column that each column read encodes, shape (n_read,).
        grouped: The columns that are categories.
        y: The targets of the rows, shape (n_rows,): float64 numbers, or
            integer classes.
        width: The number of columns.
        varies: Whether each column read varies, shape (n_read,).

    Returns:
        The natural log of each column's p-value, in [-inf, 0], or
        ``inf``; shape (width,).
    """
    if np.issubdtype(y.dtype, np.integer):
        classes = y.astype(np.intp, copy=False)
        return _class_association(
            source, owners, grouped, classes, width, varies
        )
    n_rows = len(y)
    ranked = stats.rankdata(y)
    ranked -= ranked.mean()
    spread = float(ranked @ ranked)
    log_p = np.full(width, np.inf)
    if spread == 0 or n_rows < 3:
        return log_p
    numeric = ~np.isin(owners, list(grouped)) & varies
    ranks = stats.rankdata(source[:, numeric], axis=0)
    ranks -= ranks.mean(axis=0)
    norms = np.sqrt((ranks**2).sum(axis=0) * spread)
    products = ranks.T @ ranked
    rho = np.clip(
        np.divide(
            products, norms, out=np.zeros_like(products), where=norms > 0
        ),
        -1.0,
        1.0,
    )
    log_p[owners[numeric]] = [
        _log_t_tail(r**2, n_rows - 2) if norm > 0 else np.inf
        for r, norm in zip(rho.tolist(), norms.tolist(), strict=True)
    ]
    for owner in grouped:
        mine = owners == owner
        if not varies[mine].any():
            continue
        _, groups = np.unique(source[:, mine], axis=0, return_inverse=True)
        groups = groups.ravel()
        counts = np.bincount(groups)
        if len(counts) < 2:
            continue
        means = np.bincount(groups, weights=ranked) / counts
        statistic = (n_rows - 1) * float(counts @ means**2) / spread
        log_p[owner] = _log_chi2_tail(statistic, len(counts) - 1)
    return log_p


def _class_association(
    source: _typing.FloatArray,
    owners: _typing.IntArray,
    grouped: set[int],
    y: _typing.IntArray,
    width: int,
    varies: npt.NDArray[np.bool_],
) -> _typing.FloatArray:
    """The log p-value of each column's association with classes.

    The scale is that of :func:`_association`. A numeric column takes the
    p-value of the Kruskal-Wallis test of its ranks over the ``c``
    classes, ``H = (n - 1) eta^2`` with ``eta^2`` the share of its ranks'
    variance between the classes (with ties, the corrected ``H``), under
    chi-squared with ``c - 1`` degrees of freedom, as
    :func:`scipy.stats.kruskal` gives it. A category of ``g`` values takes
    the p-value of Pearson's chi-squared test of independence of its
    values and the classes, under chi-squared with ``(g - 1)(c - 1)``
    degrees of freedom, as :func:`scipy.stats.chi2_contingency` gives it
    without Yates' correction. A column that does not vary, a category of
    one value, one class, or fewer than 3 rows give ``inf``.

    Args:
        source: The standardized rows, shape (n_rows, n_read).
        owners: The column that each column read encodes, shape (n_read,).
        grouped: The columns that are categories.
        y: The class of each row, integers, shape (n_rows,).
        width: The number of columns.
        varies: Whether each column read varies, shape (n_read,).

    Returns:
        The natural log of each column's p-value, in [-inf, 0], or
        ``inf``; shape (width,).
    """
    n_rows = len(y)
    log_p = np.full(width, np.inf)
    # The classes of these rows, from 0, as a subset may lack some.
    _, classes = np.unique(y, return_inverse=True)
    classes = classes.ravel()
    sizes = np.bincount(classes).astype(np.float64)
    if len(sizes) < 2 or n_rows < 3:
        return log_p
    numeric = ~np.isin(owners, list(grouped)) & varies
    ranks = stats.rankdata(source[:, numeric], axis=0)
    ranks -= ranks.mean(axis=0)
    spread = (ranks**2).sum(axis=0)
    indicators = np.zeros((n_rows, len(sizes)))
    indicators[np.arange(n_rows), classes] = 1.0
    means = indicators.T @ ranks / sizes[:, None]
    between = (n_rows - 1) * (sizes @ means**2)
    statistics = np.divide(
        between, spread, out=np.zeros_like(between), where=spread > 0
    )
    log_p[owners[numeric]] = [
        _log_chi2_tail(statistic, len(sizes) - 1) if total > 0 else np.inf
        for statistic, total in zip(
            statistics.tolist(), spread.tolist(), strict=True
        )
    ]
    for owner in grouped:
        mine = owners == owner
        if not varies[mine].any():
            continue
        _, groups = np.unique(source[:, mine], axis=0, return_inverse=True)
        groups = groups.ravel()
        counts = np.zeros((groups.max() + 1, len(sizes)))
        np.add.at(counts, (groups, classes), 1.0)
        if len(counts) < 2:
            continue
        expected = np.outer(counts.sum(axis=1), sizes) / n_rows
        statistic = float(((counts - expected) ** 2 / expected).sum())
        log_p[owner] = _log_chi2_tail(
            statistic, (len(counts) - 1) * (len(sizes) - 1)
        )
    return log_p


# The relative change of a continued fraction at which it has converged,
# and the most terms it takes.
_CONVERGED = 1e-15
_TERMS = 10_000


def _log_t_tail(rho_squared: float, dof: int) -> float:
    """The log two-sided p-value of a correlation by Student's t.

    It is ``log(2 sf(|t|))`` for ``t = rho sqrt(dof / (1 - rho^2))``
    under ``dof`` degrees of freedom, which is ``log I_x(dof / 2, 1 / 2)``,
    the regularized incomplete beta function at ``x = 1 - rho^2``. Where
    :func:`scipy.stats.t.logsf` underflows to ``-inf``, it is the
    continued fraction of Numerical Recipes (Press et al. 2007, section
    6.4), which converges there.

    Args:
        rho_squared: The squared correlation, in [0, 1].
        dof: The degrees of freedom, positive.

    Returns:
        The natural log of the p-value; ``-inf`` at ``rho^2 = 1``.
    """
    x = 1.0 - rho_squared
    if x <= 0.0:
        return -np.inf
    with np.errstate(divide="ignore"):
        t = math.sqrt(rho_squared * dof / x)
        log_p = float(stats.t.logsf(t, dof)) + math.log(2.0)
    if np.isfinite(log_p):
        return log_p
    a, b = dof / 2.0, 0.5
    # The fraction of I_x(a, b), x below (a + 1) / (a + b + 2) here.
    c, d = 1.0, 1.0 / (1.0 - (a + b) * x / (a + 1.0))
    h = d
    for m in range(1, _TERMS):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 / (1.0 + numerator * d)
            c = 1.0 + numerator / c
            h *= d * c
        if abs(d * c - 1.0) < _CONVERGED:
            break
    return (
        a * math.log(x)
        + b * math.log1p(-x)
        - float(special.betaln(a, b))
        + math.log(h / a)
    )


def _log_chi2_tail(statistic: float, dof: int) -> float:
    """The log upper tail of chi-squared at ``statistic``.

    It is :func:`scipy.stats.chi2.logsf`, which is ``log Q(dof / 2,
    statistic / 2)``, the regularized upper incomplete gamma function;
    where that underflows to ``-inf``, it is the continued fraction of
    Numerical Recipes (Press et al. 2007, section 6.2), which converges
    there.

    Args:
        statistic: The statistic, at least 0.
        dof: The degrees of freedom, positive.

    Returns:
        The natural log of the upper tail.
    """
    log_p = float(stats.chi2.logsf(statistic, dof))
    if np.isfinite(log_p):
        return log_p
    s, x = dof / 2.0, statistic / 2.0
    b = x + 1.0 - s
    c, d = math.inf, 1.0 / b
    h = d
    for i in range(1, _TERMS):
        numerator = -i * (i - s)
        b += 2.0
        d = 1.0 / (numerator * d + b)
        c = b + numerator / c
        h *= d * c
        if abs(d * c - 1.0) < _CONVERGED:
            break
    return -x + s * math.log(x) - float(special.gammaln(s)) + math.log(h)


def _factors(
    weights: object,
    varying: list[int],
    n_items: int,
    overrides: Mapping[int, float],
    entries: Sequence[int],
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """The factor that multiplies each standardized source, and its total.

    A standardized source has a total variance of its number of columns
    that vary, so the factor that gives it the total variance ``w`` is
    ``sqrt(w / n_varying)``.

    Args:
        weights: ``weights`` as given.
        varying: The number of columns of each source that vary in the
            context: each embedding's, then the table's if there is one.
        n_items: The number of columns of items.
        overrides: The total variance of each source whose
            :class:`Source` gives one, by its place, which replaces what
            ``weights`` gives it.
        entries: The entry of a list of ``weights`` that each source of
            ``varying`` takes: its column's place, or ``n_items`` for the
            table.

    Returns:
        A tuple (factors, totals), each of shape (len(varying),): the
        factors, 1 for a source with no column that varies; and the total
        variance ``w`` that each source counts for, as ``weights`` gives
        it, ``n_varying`` (at least 1) for ``None``.

    Raises:
        ValueError: If ``weights`` is not ``"equal"``, ``None`` or one
            positive finite number per column of items and one for the
            table.
    """
    counts = np.maximum(np.array(varying, dtype=float), 1.0)
    if weights is None:
        factors, totals = np.ones(len(varying)), counts.copy()
    elif isinstance(weights, str):
        if weights != "equal":
            raise ValueError(
                "weights must be 'equal', None or a list of one number per"
                f" column of items and one for the table: {weights=}"
            )
        factors, totals = 1.0 / np.sqrt(counts), np.ones(len(varying))
    else:
        try:
            given = np.asarray(weights, dtype=np.float64)
        except (TypeError, ValueError):
            given = np.empty(0)
        valid = given.shape == (n_items + 1,) and bool(
            (np.isfinite(given) & (given > 0)).all()
        )
        if not valid:
            raise ValueError(
                "weights must be 'equal', None or a list of one positive"
                " number per column of items, in the order of columns, then"
                f" one for the table, last: {n_items + 1} numbers here;"
                f" {weights=}"
            )
        totals = given[list(entries[: len(varying)])]
        factors = np.asarray(np.sqrt(totals / counts))
    for index, weight in overrides.items():
        if index < len(varying):
            totals[index] = weight
            factors[index] = math.sqrt(weight / counts[index])
    return factors, totals


def _rows_of(table: Any, rows: _typing.IntArray) -> Any:
    """Some rows of a table, a DataFrame or an array, by position."""
    return table.iloc[rows] if isinstance(table, pd.DataFrame) else table[rows]


def _dense(values: Any) -> _typing.FloatArray:
    """An encoder's output as a dense float64 array, a sparse one too."""
    if sparse.issparse(values):
        values = values.toarray()
    return np.asarray(values, dtype=np.float64)


def _numeric_positions(frame: pd.DataFrame) -> list[int]:
    """The positions of a table's columns that are numbers or bools."""
    return [
        position
        for position, dtype in enumerate(frame.dtypes)
        if pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
    ]


def _table_encoders(
    kept: pd.DataFrame | None, spec: Any
) -> list[tuple[int, Any, int]]:
    """An encoder of each non-missing, non-numeric column of the table.

    Args:
        kept: The columns of the table, as ``remainder`` gives them, or
            ``None`` for none.
        spec: ``categorical_encoder``, of which each column gets a copy.

    Returns:
        A (position, fitted encoder, number of columns it makes) per
        column that is not numeric and has at least one non-missing value
        in ``fit``, in the table's order.

    Warns:
        LazyWarning: If a non-numeric column has no non-missing value in
            ``fit``; that column is skipped and produces zero columns.
    """
    if kept is None:
        return []
    encoder = (
        preprocessing.OneHotEncoder(
            min_frequency=0.01,
            handle_unknown="infrequent_if_exist",
            sparse_output=False,
        )
        if spec is None
        else spec
    )
    found: list[tuple[int, Any, int]] = []
    numeric = set(_numeric_positions(kept))
    for position in (k for k in range(kept.shape[1]) if k not in numeric):
        # A missing category is no category; it reads as the mean.
        present = kept.iloc[:, [position]].dropna()
        if present.empty:
            _warnings.warn(
                f"categorical column {kept.columns[position]!r} has no"
                " non-missing value in fit and produces 0 encoded columns",
                _warnings.LazyWarning,
            )
            continue
        fitted = sklearn_base.clone(encoder).fit(present)
        found.append((position, fitted, len(fitted.get_feature_names_out())))
    return found


_DEFAULT_NUMERIC_REMEDY = (
    " Encode them through remainder=, a transformer such as"
    " sklearn.preprocessing.OneHotEncoder"
)


def _numeric_values(
    frame: pd.DataFrame,
    label: str,
    *,
    remedy: str = _DEFAULT_NUMERIC_REMEDY,
) -> _typing.FloatArray:
    """The values of the columns of the table, which must be numeric or bool.

    Args:
        frame: The columns of the table, as ``remainder`` gives them.
        label: What needs them numeric, to start the error.
        remedy: Guidance appended to the error after the column list.

    Returns:
        The values, float64, shape (n_rows, n_columns).

    Raises:
        ValueError: If a column is not numeric.
    """
    numeric = set(_numeric_positions(frame))
    other = [
        column
        for position, column in enumerate(frame.columns)
        if position not in numeric
    ]
    if other:
        raise ValueError(
            f"{label} needs the columns of the Tabularizer's table, those"
            f" not in columns, to be numeric; these are not: {list(other)}."
            + remedy
        )
    return frame.to_numpy(dtype=np.float64)


def _finite_moments(
    values: _typing.FloatArray, eps: float
) -> tuple[_typing.FloatArray, _typing.FloatArray, npt.NDArray[np.bool_]]:
    """The mean and standard deviation of each column's finite values.

    Args:
        values: The columns of one source in the context, shape (n_rows,
            n_columns).
        eps: The machine epsilon of the precision the source was
            computed in.

    Returns:
        A tuple (mean, scale, varies), each of shape (n_columns,): 0 and
        1 for a column with no finite value, and a scale of 1 for a
        constant one: one whose finite values are all equal, or whose
        scale is at most ``10 * eps * |mean|``; and whether each column
        varies.
    """
    finite = np.isfinite(values)
    count = np.maximum(finite.sum(axis=0), 1)
    mean = np.where(finite, values, 0.0).sum(axis=0) / count
    variance = np.where(finite, values - mean, 0.0) ** 2
    scale = np.sqrt(variance.sum(axis=0) / count)
    # Equal values are constant whatever the rounding of their mean, whose
    # error grows with the rows summed. A column constant but for rounding
    # has a scale of that rounding, relative to its value: a column in
    # small units still varies.
    highest = values.max(axis=0, where=finite, initial=-np.inf)
    lowest = values.min(axis=0, where=finite, initial=np.inf)
    varying = (highest > lowest) & (scale > 10 * eps * np.abs(mean))
    return mean, np.where(varying, scale, 1.0), varying


def _frame(X: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
    """A table as a DataFrame; an array's columns are named by position."""
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(np.asarray(X)).infer_objects()


def _position(frame: pd.DataFrame, column: Hashable) -> int:
    """The position of a column of a table, by its label.

    Raises:
        ValueError: If the table has no column, or several, of that name.
    """
    try:
        position = frame.columns.get_loc(column)
    except (KeyError, TypeError):
        raise ValueError(
            f"columns names {column!r}, which is not a column of X"
        ) from None
    if not isinstance(position, int):
        raise ValueError(f"X has several columns named {column!r}")
    return position


def _read(encoder: _base.BaseEncoder, steps: list[Any], items: Any) -> Any:
    """A column's items as its augmentations take them.

    The encoder reads each item first (``_read_item``), so that a file or
    a Pillow image reaches an augmentation as the array the encoder would
    read, in the encoder's own mode. A column without augmentations is
    left to the encoder.

    Args:
        encoder: The column's encoder.
        steps: The column's augmentations.
        items: The column, as given.

    Returns:
        ``items`` itself without augmentations, else a list of the items
        as read, a missing one as it is.
    """
    if not steps:
        return items
    return [
        item if _base._is_missing(item) else encoder._read_item(item)  # noqa: SLF001 - the encoders' contract.
        for item in _base._as_items(items)  # noqa: SLF001 - as above.
    ]


def _steps_of(
    column: Hashable, spec: object, random_state: int | None, index: int
) -> tuple[list[Any], _base.BaseEncoder]:
    """New augmentations and a new encoder for one entry of ``columns``.

    Args:
        column: The column's name, for the errors.
        spec: The entry: what names an encoder, or a list of augmentations
            that ends with it, or a :class:`Source` that holds either.
        random_state: The Tabularizer's seed, or ``None``.
        index: The position of the entry in ``columns``.

    Returns:
        A tuple (augmentations, encoder), all unfitted clones; augmentation
        ``j``, and the encoder after ``k`` augmentations, are seeded from
        ``member_seed(random_state, index, j)`` and ``member_seed(
        random_state, index, k)`` if ``random_state`` is given and their
        own seed is still its default.

    Raises:
        TypeError: If an entry of a list but the last is no transformer, a
            Source has no encoder, or as :func:`_encoder` raises.
        UnknownNameError: As :func:`_encoder` raises.
        ValueError: If a list is empty.
    """
    if isinstance(spec, Source):
        if spec.encoder is None:
            raise TypeError(
                f"columns[{column!r}] is a Source without an encoder; give"
                " it one, such as Source('image')"
            )
        spec = spec.encoder
    if not isinstance(spec, (list, tuple)):
        return [], _seeded(_encoder(column, spec), random_state, index, 0)
    if not spec:
        raise ValueError(f"columns[{column!r}] must not be an empty list")
    steps = []
    for position, given in enumerate(spec[:-1]):
        if not hasattr(given, "fit_transform"):
            raise TypeError(
                f"columns[{column!r}] must list augmentations, then what"
                f" encodes the column; got {type(given).__name__} first"
            )
        steps.append(
            _seeded(sklearn_base.clone(given), random_state, index, position)
        )
    encoder = _encoder(column, spec[-1])
    return steps, _seeded(encoder, random_state, index, len(steps))


_Step = TypeVar("_Step")


def _seeded(
    step: _Step, random_state: int | None, index: int, position: int
) -> _Step:
    """A step of a column, seeded by its column and its position.

    Only a step with a ``random_state`` still at its default is seeded,
    and only if the Tabularizer has one.

    Returns:
        ``step`` itself.
    """
    if random_state is not None:
        _members.seed_if_default(
            step, _members.member_seed(random_state, index, position)
        )
    return step


def _encoder(column: Hashable, spec: object) -> _base.BaseEncoder:
    """A new encoder, unfitted, for one entry of ``columns``.

    Raises:
        TypeError: If ``spec`` is neither text nor an encoder.
        UnknownNameError: If ``spec`` names no modality and no encoder.
    """
    if isinstance(spec, _base.BaseEncoder):
        return sklearn_base.clone(spec)
    if not isinstance(spec, str):
        raise TypeError(
            f"columns[{column!r}] must be a modality, an encoder name or an"
            f" encoder; got {type(spec).__name__}"
        )
    return registry.get_encoder(spec)


def _constant(values: Any, like: Any) -> Any:
    """A fitted array, of the kind, type and device of ``like``.

    A torch tensor is returned as it is: a weight in training, which a copy
    would cut off the graph.
    """
    if array_api_compat.is_torch_array(values):
        return values
    xp = array_api_compat.array_namespace(like)
    return xp.asarray(
        values, dtype=like.dtype, device=array_api_compat.device(like)
    )


def _side_by_side(blocks: Sequence[Any], others: Any) -> Any:
    """Some rows' embeddings side by side, of the kind of ``others``.

    Args:
        blocks: Each source of items' columns, shape (n_rows, width).
        others: The rows' columns of the table, of that kind, for the
            number of rows when there is no column of items.

    Returns:
        The embeddings, shape (n_rows, n_embedding_columns).
    """
    if not blocks:
        return others[:, :0]
    xp = array_api_compat.array_namespace(*blocks)
    return xp.concat(list(blocks), axis=1)


def _owners(blocks: Sequence[Any]) -> _typing.IntArray:
    """The position of the block of each column of blocks side by side."""
    return np.repeat(
        np.arange(len(blocks)), [block.shape[1] for block in blocks]
    )


def _through_module(module: Any, standardized: Any) -> Any:
    """A torch module's output columns.

    Args:
        module: The module, which maps its input, of shape (n_rows,
            n_inputs), to the Tabularizer's output, (n_rows, n_columns).
        standardized: Its input: the standardized sources, the embeddings
            and the table, and the item mask, side by side; a numpy array
            or a torch tensor, which keeps its gradient.

    Returns:
        The module's output, of the kind and type of ``standardized``.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    weight = next(iter(module.parameters()), None)
    dtype = standardized.dtype if weight is None else weight.dtype
    if array_api_compat.is_torch_array(standardized):
        return module(standardized.to(dtype)).to(standardized.dtype)
    # Numbers, not a differentiable pass: at the module's own precision.
    with torch.no_grad(), _ensemble.own_precision():
        out = module(torch.as_tensor(standardized, dtype=dtype))
    return out.double().numpy()


def _standardized(
    blocks: Sequence[Any],
    others: Any,
    mean: _typing.FloatArray,
    scale: _typing.FloatArray,
    table_mean: _typing.FloatArray,
    table_scale: _typing.FloatArray,
) -> tuple[Any, Any]:
    """Some rows' sources as a reduction reads them.

    Args:
        blocks: Each source of items' columns, as :attr:`weights_` orders
            them, numpy arrays or torch tensors of shape (n_rows, width).
        others: The columns of the table, of that kind and of shape
            (n_rows, n_tabular).
        mean: ``mean_``.
        scale: ``scale_``.
        table_mean: ``remainder_mean_``.
        table_scale: ``remainder_scale_``.

    Returns:
        A tuple (joined, absent): the embeddings less ``mean`` and over
        ``scale``, side by side, then the table less ``table_mean`` and
        over ``table_scale``, a missing item's columns and a value of the
        table that is not finite 0, their mean, of the kind of ``others``
        and of shape (n_rows, n_embedding_columns + n_tabular); and which
        items a row lacks, bool of that kind and of shape (n_rows,
        n_item_sources), one column per source of items, an embedding or a
        block of statistics.
    """
    wide = _side_by_side(blocks, others)
    xp = array_api_compat.array_namespace(wide)
    absent = (
        xp.stack([xp.any(xp.isnan(block), axis=1) for block in blocks], axis=1)
        if blocks
        else xp.isnan(wide[:, :0])
    )
    zero = _constant(np.zeros(()), wide)
    scaled = (wide - _constant(mean, wide)) / _constant(scale, wide)
    table = (others - _constant(table_mean, wide)) / _constant(
        table_scale, wide
    )
    joined = xp.concat(
        [
            xp.where(absent[:, _owners(blocks)], zero, scaled),
            xp.where(xp.isfinite(table), table, zero),
        ],
        axis=1,
    )
    return joined, absent


def _first_width(module: Any) -> int | None:
    """The number of columns a module's first layer reads, if it says.

    Args:
        module: A torch module.

    Returns:
        The ``in_features`` of its first submodule that has one, such as
        a ``torch.nn.Linear``; ``None`` if none has.
    """
    return next(
        (
            layer.in_features
            for layer in module.modules()
            if isinstance(getattr(layer, "in_features", None), int)
        ),
        None,
    )


def _is_shape_error(error: RuntimeError) -> bool:
    """Whether torch raised an error for operands of the wrong shapes.

    Args:
        error: What a module raised.

    Returns:
        Whether its message is torch's of a mismatch of shapes or sizes.
    """
    message = str(error)
    return any(
        words in message
        for words in (
            "shapes cannot be multiplied",
            "size mismatch",
            "must match the size",
            "Expected size",
        )
    )


def _inputs(joined: Any, absent: Any) -> Any:
    """What a network reads: the sources, then the mask of the items.

    Args:
        joined: The sources, as :func:`_standardized` gives them.
        absent: Which items a row lacks, as :func:`_standardized` gives
            them.

    Returns:
        The sources, then 1 for each source of items whose item a row has
        and 0 for each it lacks, of the kind of ``joined`` and of shape
        (n_rows, n_embedding_columns + n_tabular + n_item_sources).
    """
    xp = array_api_compat.array_namespace(joined)
    return xp.concat([joined, xp.astype(~absent, joined.dtype)], axis=1)


Moments = tuple[
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
    _typing.FloatArray,
]
"""``mean_``, ``scale_``, ``remainder_mean_`` and ``remainder_scale_``."""


class _Standardizing(abc.ABC):
    """A reduction that reads the standardized sources.

    Attributes:
        rowwise: Whether a row's output columns depend on that row alone,
            in training mode too, so that training can map only the rows
            it reads.
        table_names: The names of the table's columns, as ``remainder``
            gives them, that follow the reduced columns unchanged;
            ``None`` if the table is a source reduced.
    """

    rowwise: ClassVar[bool]
    table_names: list[Any] | None

    @property
    def table_passes(self) -> bool:
        """Whether the table's columns follow unchanged."""
        return self.table_names is not None

    def _passed_names(self) -> list[str]:
        """The output names of the table's columns that follow."""
        return _remainder_names(self.table_names or [])

    def _passed_sources(self) -> list[tuple[str, Any]]:
        """``("table", name)`` per column of the table that follows."""
        return [("table", name) for name in self.table_names or []]

    def reduce(
        self, blocks: Sequence[Any], others: Any, moments: Moments
    ) -> Any:
        """Some rows' output columns, of their standardized sources.

        Args:
            blocks: Each source of items' columns, each column's embedding
                then its block of statistics if it has one, numpy arrays
                or torch tensors of shape (n_rows, width).
            others: The columns of the table, of that kind and of shape
                (n_rows, n_tabular).
            moments: The standardization.

        Returns:
            The columns, of that kind and of shape (n_rows, n_columns).
        """
        return self(*_standardized(blocks, others, *moments))

    @abc.abstractmethod
    def __call__(self, joined: Any, absent: Any, fill: float = np.nan) -> Any:
        """The output columns of some rows, of their sources.

        Args:
            joined: The sources, as :func:`_standardized` gives them, a
                numpy array or a torch tensor, which keeps its gradient.
            absent: Which items a row lacks, as :func:`_standardized`
                gives them.
            fill: The value of a column whose item is missing: ``NaN``,
                which the model reads as missing, or 0 in training for a
                model whose differentiable pass takes no ``NaN``.

        Returns:
            The columns, of the kind of ``joined`` and of shape (n_rows,
            n_columns).
        """


@dataclasses.dataclass
class _Components(_Standardizing):
    """A reduction by the components kept, each within its own source.

    The reductions share one contract: ``reduce`` gives some rows' output
    columns from their embeddings and table; ``names`` and ``sources``
    say what each column is; ``table_passes`` whether the table's columns
    follow unchanged; ``components``, ``offset``, ``blocks`` and
    ``network`` are the Tabularizer's attributes of those names. A
    reduction that trains is a :class:`_Standardizing`, and has
    ``trainable``, ``snapshot`` and ``train``.

    Attributes:
        components: The directions kept, each zero outside its own
            source, shape (n_kept, n_embedding_columns + n_tabular).
        offset: What is subtracted from each projection, shape (n_kept,).
        blocks: The source of each component, non-decreasing, shape
            (n_kept,).
        starts: The first column of each source in the sources, then
            their width, shape (n_sources + 1,).
        network: The former ``"mlp"`` network's weights by name, whose
            ``"components"`` stand for ``components``, numpy arrays, which
            a Tabularizer trained before the networks of full width holds
            (:func:`lazy.encoders._adaptive.residual`); ``None`` for the
            components alone.
        prefix: What names the components without a network and without
            ``kinds``: ``"pc"``, ``"pls"`` or ``"rp"``, by the reducer.
            Only a reduction pickled before ``kinds`` reads it.
        constant: Whether the one component is a column of zeros, 0 in
            every row, even one whose item is missing, as ``"pls"`` kept
            before it fell back to PCA. Only a reduction pickled before
            then is one; a fit never sets it now.
        spans: The rows of ``components`` and the columns of the sources
            of each source that keeps a component, as slices.
        table_names: As :class:`_Standardizing` says: those of the
            columns of a selected table, in the table's order.
        raw: The columns of items whose embeddings, or some of their
            columns, follow the reduced columns unchanged, by their place
            among them.
        raw_names: The output names of those embeddings' columns.
        raw_columns: For each of ``raw``, the positions of the columns
            selected from the first chosen, or ``None`` for all; empty
            when none is selected.
        table_positions: The positions of the table's columns selected, as
            ``remainder`` gives it, from the first chosen; ``None`` if the
            table is not selected.
        kinds: The method of each source, ``"pass"`` for one that passes
            unchanged and ``""`` for a table that is none; empty for a
            reduction that ``prefix`` names.
    """

    components: _typing.FloatArray
    offset: _typing.FloatArray
    blocks: _typing.IntArray
    starts: _typing.IntArray
    network: dict[str, Any] | None = None
    prefix: str = "pc"
    constant: bool = False
    table_names: list[Any] | None = None
    raw: tuple[int, ...] = ()
    raw_names: tuple[str, ...] = ()
    raw_columns: tuple[tuple[int, ...] | None, ...] = ()
    table_positions: tuple[int, ...] | None = None
    kinds: tuple[str, ...] = ()
    spans: list[tuple[slice, slice]] = dataclasses.field(init=False, repr=False)
    rowwise: ClassVar[bool] = True

    def __post_init__(self) -> None:
        """Finds each source's block of components."""
        starts = self.starts.tolist()
        bounds = np.searchsorted(self.blocks, range(len(starts))).tolist()
        # Each source's components are rows in a block, since blocks is
        # non-decreasing.
        self.spans = [
            (slice(bounds[k], bounds[k + 1]), slice(starts[k], starts[k + 1]))
            for k in range(len(starts) - 1)
            if bounds[k] < bounds[k + 1]
        ]

    def reduce(
        self, blocks: Sequence[Any], others: Any, moments: Moments
    ) -> Any:
        """The reduced columns, then the embeddings that pass unchanged.

        Args:
            blocks: As :meth:`_Standardizing.reduce` takes them.
            others: Likewise.
            moments: Likewise.

        Returns:
            The columns, of the kind of ``others`` and of shape (n_rows,
            n_kept + n_raw_columns).
        """
        reduced = super().reduce(blocks, others, moments)
        if not self.raw:
            return reduced
        passed = [
            blocks[k] if chosen is None else blocks[k][:, sorted(chosen)]
            for k, chosen in zip(self.raw, self._chosen(), strict=True)
        ]
        return _side_by_side([reduced, *passed], others)

    def _chosen(self) -> tuple[tuple[int, ...] | None, ...]:
        """``raw_columns``, with ``None`` for each of ``raw`` if empty."""
        return self.raw_columns or (None,) * len(self.raw)

    def __call__(self, joined: Any, absent: Any, fill: float = np.nan) -> Any:
        """The reduced columns of some rows, as the base class says."""
        xp = array_api_compat.array_namespace(joined)
        if not self.spans:
            # No component: the columns that pass unchanged are the output.
            return joined[:, :0]
        loadings = _constant(
            self.components
            if self.network is None
            else self.network["components"],
            joined,
        )
        # Each product reads one source's columns alone.
        projected = xp.concat(
            [
                joined[:, columns] @ loadings[rows, columns].T
                for rows, columns in self.spans
            ],
            axis=1,
        )
        # The table, the source after the columns of items, is never
        # missing.
        never = xp.zeros_like(joined[:, :1], dtype=xp.bool)
        gone = xp.concat([absent, never], axis=1)[:, self.blocks]
        zero = _constant(np.zeros(()), joined)
        reduced = xp.where(
            gone, zero, projected - _constant(self.offset, joined)
        )
        if self.constant:
            # A pickle from before the fallback to PCA: a zero rotation
            # and offset, 0 in every row.
            return reduced
        if self.network is not None:
            weights = {
                name: _constant(value, joined)
                for name, value in self.network.items()
            }
            reduced = _adaptive.residual(
                weights, reduced, _inputs(joined, absent), xp
            )
        return xp.where(gone, _constant(np.full((), fill), joined), reduced)

    def names(self, keys: Sequence[tuple[str, Hashable]]) -> list[str]:
        """``<column>__pc0`` onwards per source, ``__z0`` with a network.

        ``<column>__statistics__pc0`` for a block of statistics, ``pls``
        or ``rp`` in place of ``pc`` as ``kinds`` or ``prefix`` says; then
        the names of the embeddings that pass unchanged, and
        ``remainder__<column>`` for each column of a table that follows.

        Args:
            keys: The key of each source of the columns of items, in
                order; the table is ``"table"``.

        Returns:
            The name of each output column.
        """
        labels = [*map(_label, keys), "table"]
        counts = dict.fromkeys(range(len(labels)), 0)
        names = []
        for block in self.blocks:
            kind = (
                "z"
                if self.network is not None
                else _FIXED[self.kinds[block]]
                if self.kinds
                else self.prefix
            )
            names.append(f"{labels[block]}__{kind}{counts[block]}")
            counts[block] += 1
        return names + list(self.raw_names) + self._passed_names()

    def origins(
        self, keys: Sequence[tuple[str, Hashable]]
    ) -> list[tuple[str, Any]]:
        """The source of each output column, as ``origins_`` gives it.

        Args:
            keys: The key of each source of the columns of items, in order.

        Returns:
            Its key, or ``("table", None)``, per reduced column, then per
            column of a source that follows.
        """
        labels = [*keys, ("table", None)]
        widths = np.diff(self.starts).tolist()
        raw = itertools.chain.from_iterable(
            [labels[k]] * (widths[k] if chosen is None else len(chosen))
            for k, chosen in zip(self.raw, self._chosen(), strict=True)
        )
        return [
            *(labels[block] for block in self.blocks),
            *raw,
            *[("table", None)] * len(self.table_names or []),
        ]

    def sources(
        self, keys: Sequence[tuple[str, Hashable]]
    ) -> list[tuple[str, Any]]:
        """What each output column reads, as ``sources_`` gives it.

        Args:
            keys: The key of each source of the columns of items, in order.

        Returns:
            ``("items", column)`` or ``("table", None)`` per reduced
            column, ``("items", column)`` per column of an embedding or a
            block of statistics that follows, then ``("table", name)`` per
            column of a table that follows.
        """
        passed = self._passed_sources()
        origins = self.origins(keys)
        inner = origins[: len(origins) - len(passed)]
        return [*map(_as_source, inner), *passed]

    def methods(
        self, keys: Sequence[tuple[str, Hashable]], n_tabular: int
    ) -> dict[tuple[str, Any], tuple[str, int | None]]:
        """How each source was cut, as ``methods_`` gives it.

        Args:
            keys: The key of each source of the columns of items, in order.
            n_tabular: Unused: ``starts`` holds the table's width. A
                :class:`_Module`, which has no ``starts``, reads it.

        Returns:
            (method, number of output columns) per source.
        """
        del n_tabular  # Unused: starts holds the table's width.
        counts = collections.Counter(self.origins(keys))
        labels = [*keys, ("table", None)]
        return {
            label: (kind, counts[label])
            for label, kind in zip(
                labels, self.kinds or self._kinds(), strict=True
            )
            if kind
        }

    def _kinds(self) -> tuple[str, ...]:
        """``kinds`` of a reduction fitted before it had them."""
        method = (
            "mlp"
            if self.network is not None
            else {prefix: kind for kind, prefix in _FIXED.items()}[self.prefix]
        )
        widths = np.diff(self.starts).tolist()
        kinds = []
        for index, width in enumerate(widths):
            table = index == len(widths) - 1
            if index in self.raw or (table and self.table_names):
                kinds.append("pass")
            else:
                kinds.append(method if width else "")
        return tuple(kinds)

    @property
    def mixes(self) -> bool:
        """Whether a column can read several sources: with a network."""
        return self.network is not None


@dataclasses.dataclass
class _Module(_Standardizing):
    """A reduction by a torch module, with the contract of :class:`_Components`.

    Attributes:
        network: The module, which maps what :func:`_inputs` gives to
            every reduced column.
        width: The number of reduced columns.
        table_names: As :class:`_Standardizing` says.
    """

    network: Any
    width: int
    table_names: list[Any] | None = None
    components: ClassVar[None] = None
    offset: ClassVar[None] = None
    blocks: ClassVar[None] = None
    # A module's rows can depend on each other, as batch normalization's do.
    rowwise: ClassVar[bool] = False
    mixes: ClassVar[bool] = True

    def __call__(self, joined: Any, absent: Any, fill: float = np.nan) -> Any:
        """The output columns of some rows, as :class:`_Components` gives.

        ``fill`` is unused: every column reads every source.
        """
        del fill  # Unused: no column belongs to one item.
        return _through_module(self.network, _inputs(joined, absent))

    def names(self, keys: Sequence[tuple[str, Hashable]]) -> list[str]:
        """``embedding__z0`` onwards, then a following table's columns.

        Each reduced column reads every source.
        """
        del keys  # Unused: no column belongs to one source.
        names = [f"embedding__z{i}" for i in range(self.width)]
        return names + self._passed_names()

    def origins(
        self, keys: Sequence[tuple[str, Hashable]]
    ) -> list[tuple[Any, Any]]:
        """``(None, None)`` per reduced column, then the table's, if any."""
        del keys  # Unused: no column belongs to one source.
        passed = [("table", None)] * len(self.table_names or [])
        return [(None, None)] * self.width + passed

    def sources(
        self, keys: Sequence[tuple[str, Hashable]]
    ) -> list[tuple[Any, Any]]:
        """``(None, None)`` per reduced column, then the table's, if any."""
        del keys  # Unused: no column belongs to one source.
        return [(None, None)] * self.width + self._passed_sources()

    def methods(
        self, keys: Sequence[tuple[str, Hashable]], n_tabular: int
    ) -> dict[tuple[str, Any], tuple[str, int | None]]:
        """``("module", None)`` per source it reads; a passing table's.

        Args:
            keys: The key of each source of the columns of items, in order.
            n_tabular: The number of the table's columns read as numbers.

        Returns:
            (method, number of output columns) per source.
        """
        found: dict[tuple[str, Any], tuple[str, int | None]] = dict.fromkeys(
            keys, ("module", None)
        )
        if self.table_names:
            found["table", None] = ("pass", len(self.table_names))
        elif n_tabular:
            found["table", None] = ("module", None)
        return found

    def train(self, mode: bool) -> None:
        """Puts the module in training mode, or in evaluation mode."""
        self.network.train(mode)

    def trainable(self) -> tuple[_Module, list[Any]]:
        """Itself, which trains in place, and the module's weights."""
        return self, list(self.network.parameters())

    def snapshot(self) -> _Module:
        """A copy of the reduction, its module in evaluation mode."""
        return dataclasses.replace(
            self, network=copy.deepcopy(self.network).eval()
        )


@dataclasses.dataclass
class _Network(_Standardizing):
    """A reduction by an ``"mlp"`` network, as :class:`_Components` is one.

    Attributes:
        network: The network's weights by name, as
            :func:`lazy.encoders._adaptive.forward` reads them, numpy
            arrays, or torch tensors that train.
        architecture: Its design, one of
            ``"separate"``, ``"shared"``, ``"joint"`` or ``"linear"``.
        starts: The first column of each source in the sources, then
            their width, shape (n_sources + 1,): each embedding, then the
            table if it is a source of the network; a table that passes
            beside the network is none.
        scale: What multiplies each column of the sources before the
            network reads it, shape (starts[-1],).
        shares: For ``"separate"``, the number of columns of each source;
            else one entry, the number of columns.
        table_names: As :class:`_Standardizing` says.
        order: For ``"separate"``, the source of each output column, in
            the order of the default reduction's columns, which the
            network's follow; empty for the sources' order.
    """

    network: dict[str, Any]
    architecture: str
    starts: _typing.IntArray
    scale: _typing.FloatArray
    shares: tuple[int, ...]
    table_names: list[Any] | None = None
    order: tuple[int, ...] = ()
    components: ClassVar[None] = None
    offset: ClassVar[None] = None
    blocks: ClassVar[None] = None
    rowwise: ClassVar[bool] = True

    @property
    def mixes(self) -> bool:
        """Whether a column reads every source: in every design but one."""
        return self.architecture != "separate"

    def _owners(self) -> _typing.IntArray:
        """The source of each column of ``"separate"``, shape (n_columns,)."""
        if self.order:
            return np.asarray(self.order)
        return np.repeat(np.arange(len(self.shares)), self.shares)

    def __call__(self, joined: Any, absent: Any, fill: float = np.nan) -> Any:
        """The reduced columns of some rows, as the base class says.

        ``fill`` is the value of the columns of a missing item, which
        only ``"separate"`` has.
        """
        xp = array_api_compat.array_namespace(joined)
        weights = {
            name: _constant(value, joined)
            for name, value in self.network.items()
        }
        # A table that passes beside the network is no source of it.
        joined = joined[:, : int(self.starts[-1])]
        reduced = _adaptive.forward(
            weights,
            self.architecture,
            joined * _constant(self.scale, joined),
            absent,
            self.starts.tolist(),
            self.shares,
        )
        if self.mixes:
            return reduced
        owners = self._owners()
        # The network gives each source's columns together; the k-th of a
        # source goes where the default has its k-th.
        reduced = reduced[:, np.argsort(np.argsort(owners, kind="stable"))]
        # The table, the source after the columns of items, is never
        # missing.
        never = xp.zeros_like(joined[:, :1], dtype=xp.bool)
        gone = xp.concat([absent, never], axis=1)[:, owners]
        return xp.where(gone, _constant(np.full((), fill), joined), reduced)

    def names(self, keys: Sequence[tuple[str, Hashable]]) -> list[str]:
        """``<column>__z0`` per source, or ``embedding__z0`` if they mix.

        ``<column>__statistics__z0`` for a block of statistics, and
        ``table__z0`` for the table; then ``remainder__<column>`` for each
        column of a table that follows.

        Args:
            keys: The key of each source of the columns of items, in
                order.

        Returns:
            The name of each output column.
        """
        if self.mixes:
            names = [f"embedding__z{i}" for i in range(sum(self.shares))]
        else:
            labels = [*map(_label, keys), "table"]
            counts = collections.Counter[int]()
            names = []
            for source in self._owners().tolist():
                names.append(f"{labels[source]}__z{counts[source]}")
                counts[source] += 1
        return names + self._passed_names()

    def origins(
        self, keys: Sequence[tuple[str, Hashable]]
    ) -> list[tuple[Any, Any]]:
        """The source of each output column, as ``origins_`` gives it.

        Args:
            keys: The key of each source of the columns of items, in order.

        Returns:
            Its key, or ``("table", None)``, per column of ``"separate"``,
            ``(None, None)`` per column of a network that mixes the
            sources, then ``("table", None)`` per column of a table that
            follows.
        """
        passed = [("table", None)] * len(self.table_names or [])
        if self.mixes:
            return [(None, None)] * self.shares[0] + passed
        labels = [*keys, ("table", None)]
        return [labels[source] for source in self._owners().tolist()] + passed

    def sources(
        self, keys: Sequence[tuple[str, Hashable]]
    ) -> list[tuple[Any, Any]]:
        """What each output column reads, as ``sources_`` gives it.

        Args:
            keys: The key of each source of the columns of items, in order.

        Returns:
            ``("items", column)`` or ``("table", None)`` per column of
            ``"separate"``, ``(None, None)`` per column of a network that
            mixes the sources, then ``("table", name)`` per column of a
            table that follows.
        """
        passed = self._passed_sources()
        origins = self.origins(keys)
        inner = origins[: len(origins) - len(passed)]
        return [*map(_as_source, inner), *passed]

    def methods(
        self, keys: Sequence[tuple[str, Hashable]], n_tabular: int
    ) -> dict[tuple[str, Any], tuple[str, int | None]]:
        """``("mlp", k)`` per source read, ``k`` ``None`` if they mix.

        Args:
            keys: The key of each source of the columns of items, in order.
            n_tabular: Unused: ``starts`` holds the table's width.

        Returns:
            (method, number of output columns) per source, then a passing
            table's ``("pass", n)``.
        """
        del n_tabular  # Unused: starts holds the table's width.
        labels = [*keys, ("table", None)]
        found: dict[tuple[str, Any], tuple[str, int | None]] = {
            labels[source]: (
                "mlp",
                None if self.mixes else self.shares[source],
            )
            for source in range(len(self.starts) - 1)
        }
        if self.table_names:
            found["table", None] = ("pass", len(self.table_names))
        return found

    def train(self, mode: bool) -> None:
        """Sets training mode, which changes nothing here."""
        del mode  # Unused: the network draws nothing at random.

    def trainable(self) -> tuple[_Network, list[Any]]:
        """A copy whose network trains, and its weights.

        Returns:
            A tuple (training, weights): the copy, whose network is torch
            tensors that require gradients, and those tensors.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        network = {
            name: torch.tensor(value, requires_grad=True)
            for name, value in self.network.items()
        }
        return dataclasses.replace(self, network=network), list(
            network.values()
        )

    def snapshot(self) -> _Network:
        """The reduction of a training copy at its current weights."""
        return dataclasses.replace(
            self,
            network={
                name: value.detach().numpy().copy()
                for name, value in self.network.items()
            },
        )


@dataclasses.dataclass
class _Passthrough:
    """The reduction of sources that pass unchanged, as :class:`_Components`.

    The embeddings pass side by side, and the table's columns follow, as
    ``remainder`` gives them.

    Attributes:
        feature_names: The name of each output column.
        feature_sources: What each output column reads, as ``sources_``
            gives it, but ``("statistics", column)`` for a column of a
            block of statistics, as ``origins_`` gives it.
    """

    feature_names: list[str]
    feature_sources: list[tuple[str, Any]]
    components: ClassVar[None] = None
    offset: ClassVar[None] = None
    blocks: ClassVar[None] = None
    network: ClassVar[None] = None
    table_passes: ClassVar[bool] = True
    mixes: ClassVar[bool] = False

    def reduce(
        self, blocks: Sequence[Any], others: Any, moments: Moments
    ) -> Any:
        """The embeddings side by side, without the table.

        ``moments`` is unused: nothing is standardized.
        """
        del moments  # Unused: the embeddings pass as they are.
        return _side_by_side(blocks, others)

    def names(self, keys: Sequence[tuple[str, Hashable]]) -> list[str]:
        """The names of the embeddings', then the table's, columns."""
        del keys  # Unused: the names are fitted.
        return list(self.feature_names)

    def origins(
        self, keys: Sequence[tuple[str, Hashable]]
    ) -> list[tuple[str, Any]]:
        """Each source's key per column of it, as ``origins_`` gives it."""
        del keys  # Unused: the sources are fitted.
        return [
            ("table", None) if of == "table" else (of, column)
            for of, column in self.feature_sources
        ]

    def sources(
        self, keys: Sequence[tuple[str, Hashable]]
    ) -> list[tuple[str, Any]]:
        """``("items", column)`` per embedding column, then the table's."""
        del keys  # Unused: the sources are fitted.
        return [*map(_as_source, self.feature_sources)]

    def methods(
        self, keys: Sequence[tuple[str, Hashable]], n_tabular: int
    ) -> dict[tuple[str, Any], tuple[str, int | None]]:
        """``("pass", width)`` per source, as ``methods_`` gives it.

        Args:
            keys: Unused: the sources are fitted.
            n_tabular: Unused: the table passes.

        Returns:
            (method, number of output columns) per source.
        """
        del keys, n_tabular  # Unused: every source passes.
        counts = collections.Counter(self.origins([]))
        return {label: ("pass", count) for label, count in counts.items()}
