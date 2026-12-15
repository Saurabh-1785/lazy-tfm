# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""From a table with columns of items to a table of numbers.

:class:`Tabularizer` encodes each column of a table that holds items
(images, texts, time series) with an encoder, and reduces all the
embeddings and the other columns together to a few columns. It is the
step before the model in a pipeline::

    tab = lazy.Tabularizer({"cutout": "image", "notes": "text"})
    model = lazy.make_pipeline(tab, lazy.LazyModel())
    model.fit(table, y)
"""

from __future__ import annotations

import abc
from collections.abc import Hashable, Iterator, Mapping, Sequence
import copy
import dataclasses
import itertools
import math
import numbers
from typing import Any, ClassVar, TypeVar

import array_api_compat
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import linalg
from scipy import sparse
from sklearn import base as sklearn_base
from sklearn import preprocessing
from sklearn.utils import extmath
from sklearn.utils import validation

from lazy import _inputs as inputs_lib
from lazy import _steps
from lazy import _typing
from lazy import _warnings
from lazy import metrics
from lazy.encoders import _adaptive
from lazy.encoders import _base
from lazy.encoders import registry
from lazy.models import _differentiable as differentiable
from lazy.models import _ensemble
from lazy.models import _members

__all__ = ["Tabularizer"]

# The reducers that train nothing, and the prefix of their columns' names.
_FIXED = {"pca": "pc", "pls": "pls", "random": "rp"}

# The values of ``table``.
_TABLE = ("reduce", "keep")

# The keys of a mapping ``n_columns`` that name no column of items: the
# table's budget, and the budget of every source together.
_TABLE_KEY = "table"
_TOTAL_KEY = "total"


@dataclasses.dataclass(frozen=True)
class _Plan:
    """How many columns each source of a fit may keep.

    The sources are the columns of items fitted, in order, then the table
    if it is one.

    Attributes:
        passing: Whether each source passes unchanged.
        own: The cap of each source reduced on its own, by its place.
        shared: The budget that the other sources reduced share, ``None``
            for all their columns.
    """

    passing: list[bool]
    own: dict[int, int]
    shared: int | None


_FITTED = (
    "encoders_",
    "augmentations_",
    "remainder_",
    "table_encoders_",
    "table_numeric_",
    "mean_",
    "scale_",
    "remainder_mean_",
    "remainder_scale_",
    "weights_",
    "history_",
    "best_step_",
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
    modality (``"image"``, ``"text"`` or ``"time"``, through
    :data:`~lazy.encoders.DEFAULT_ENCODERS`), the name of a registered
    encoder, or an encoder object names. A list gives the steps of
    :mod:`lazy.augment` that transform the column's items first, then its
    encoder, as ``[augment.Dihedral(), "image"]``.

    The output has at most ``n_columns`` columns, whatever the number of
    columns of items. Its sources are each embedding and the table: the
    other columns, as ``remainder`` gives them, which must be numeric.
    Each column of each source is standardized, and each source gets
    principal components of its own. All the components are then ranked
    together, by the variance each explains times its source's weight
    (``weights``), and the best ``n_columns`` are kept; every source
    keeps at least its first, if there is room. A source has only the
    components that its rows in the context span beyond the rounding of
    its precision, so sources with fewer in all give fewer columns, with a
    warning. :doc:`/guide/encoders` gives the equations. Sources that
    have no more than ``n_columns`` columns between them pass unchanged:
    the embeddings with their encoders' names, and the table's columns as
    ``remainder`` gives them.

    A mapping ``n_columns`` sets a budget per source. Its keys are the
    columns of ``columns``, ``"table"`` for the table and ``"total"`` for
    every source together. An integer caps that source: it is reduced
    alone, to at most that many of its own components, or passes unchanged
    if it is no wider. ``None`` passes it unchanged, and it counts its
    width. The sources not named share what ``"total"`` leaves of the
    others, as an integer ``n_columns`` is shared, and pass unchanged if
    they fit in it; ``"total": None`` caps them not at all. With no
    ``"total"``, every source must be named, and the total is the sum of
    their budgets. ``{"total": k}`` is ``n_columns=k``. The reduced columns
    come first, then the embeddings and the table that pass unchanged.

    With ``table="keep"``, the table is no source: the embeddings alone
    share the ``n_columns`` columns, and the table's columns follow them
    unchanged, as ``remainder`` gives them, each keeping its type, a
    category and a missing value too, for the model to read as it reads a
    table without a Tabularizer. It is a shortcut that takes the output
    past ``n_columns`` by the table's width;
    ``n_columns={"table": None, "total": k}`` passes the table likewise,
    within ``k`` columns.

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

    ``reducer="pls"`` and ``reducer="random"`` reduce each source in its
    place, as linear maps of the standardized source that train nothing.
    ``"pls"`` keeps partial least squares directions (PLS1, by NIPALS),
    whose scores covary most with the targets given to ``fit``. Each
    source keeps the fewest components whose cross-validated ``Q^2``, over
    five folds of its rows shuffled from ``random_state``, is within one
    standard error of the largest, ranked by each one's share of that
    ``Q^2`` times the source's total weight. A source keeps no column, with
    a warning, if that ``Q^2`` is not more than one standard error above 0
    or it has fewer than 20 rows; if no source keeps one, the output is
    one column of zeros. An embedding is fitted on the targets of its rows
    that have an item.
    ``"random"`` keeps orthonormal directions drawn at random from
    ``random_state``, and shares the columns among the sources in
    proportion to their weights; a source narrower than its share keeps
    all its columns, and the rest go to the others. A source's own cap
    in a mapping ``n_columns`` bounds the components that ``"pls"``
    cross-validates, and keeps the first directions of ``"random"``.

    ``reducer="mlp"``, or a torch module, makes the reduction adaptive:
    a network that :meth:`lazy.pipeline.LazyPipeline.fit` trains through
    the frozen model that follows (:class:`~lazy.encoders.AdaptiveReducer`).
    It trains weights, so it is opt-in. Outside a ``LazyPipeline`` the
    network stays as it starts: PCA for ``"mlp"``, and the module as given.
    An adaptive network reads the standardized embeddings, the
    standardized columns of the table and the mask of the items a row
    has, and gives every output column: ``"mlp"`` gives the components
    kept, each plus a correction that reads all of them. With
    ``table="keep"`` it reads no column of the table, and the model reads
    the table's columns beside its output, in training too, so they must
    be numeric. As the network reads every source it reduces, a mapping
    ``n_columns`` sets only its ``"total"`` and ``"table": None``, which
    passes the table likewise, within the total.

    Attributes:
        columns: Column name (or position, for an array) -> what encodes
            it: a modality, an encoder name or an encoder, or a list of
            augmentations that ends with one of those.
        n_columns: The most output columns, those of the embeddings and
            of the table together, or of the embeddings alone with
            ``table="keep"``; ``None`` keeps every column of every
            source; a mapping sets a budget per source, as above.
        table: What becomes of the table, the columns not in ``columns``
            as ``remainder`` gives them: ``"reduce"`` makes it a source,
            which shares the ``n_columns`` columns with the embeddings;
            ``"keep"`` passes its columns unchanged after the reduced
            columns, outside the budget.
        weights: The share of each source in the budget: ``"equal"``
            ranks the components as if every source had the same total
            variance, 1, whatever its width; ``None`` leaves every
            standardized column at variance 1, so that a wider source
            takes more of the budget; a list gives each source its total
            variance: one entry per column of items, in the order of
            ``columns``, then one for the table, which is ignored when
            there is no table or ``table="keep"``.
        reducer: What reduces the weighted sources: ``"pca"``, the
            principal components; ``"pls"``, the partial least squares
            directions of each source, which read the targets given to
            ``fit``; ``"random"``, random orthonormal directions of each
            source; ``"mlp"``, the components plus a
            residual network, trained through the model; a
            ``torch.nn.Module`` from the embeddings, the table and the
            mask to every output column, trained likewise; or an
            :class:`~lazy.encoders.AdaptiveReducer`, which also holds the
            settings of the training. An adaptive reducer always reduces,
            to at most ``n_columns`` columns.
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
            ``1 / sqrt(k - 1)`` after standardizing. With no reduction, or
            with ``table="keep"``, such columns pass unchanged, for the
            model to read as categories.
        random_state: The seed of the columns' augmentations: augmentation
            ``j`` of column ``k`` whose own ``random_state`` is still its
            default is seeded from ``SeedSequence([random_state, k, j])``;
            one given another seed keeps it. ``None`` leaves each
            augmentation its own seed. It also seeds the directions of
            ``reducer="random"``: those of the source at place ``k`` (the
            table's is ``len(columns)``) are drawn from
            ``SeedSequence([random_state, k])``, ``None`` as 0, and so
            are the folds of ``reducer="pls"``.
        encoders_: The fitted encoder of each column of items, by the
            column's name, in the order of ``columns``.
        augmentations_: The fitted augmentations of each column of items,
            a list in their order, by the column's name.
        mean_: The mean of each column of the embeddings, side by side,
            shape (n_embedding_columns,).
        scale_: The standard deviation of each of those columns, of that
            shape.
        remainder_mean_: The mean of the finite values of each column of
            the table, shape (n_tabular,); empty when the table passes
            unchanged.
        remainder_scale_: Their standard deviation, 1 for a column that
            is constant or has no finite value, of that shape.
        weights_: The factor of each source, the table last if it is
            one, whose square multiplies the variance of its components
            when ``"pca"`` ranks them, shape (n_sources,).
        table_block_: The table's place among the sources, as
            ``weights_`` and ``blocks_`` number them: after the columns of
            items, ``len(encoders_)``.
        history_: Set when a pipeline trains the reducer: the mean loss of
            the training queries and of the validation queries before each
            step's update, one row per step from 0 to the last step run, in
            the columns ``"train_nll"`` and ``"validation_nll"``, or
            ``"train_crps"`` and ``"validation_crps"``, by the reducer's
            ``objective``; the validation loss is ``NaN`` at a step that ran
            no validation.
        best_step_: Set with ``history_``: the kept step, the row of
            ``history_`` with the lowest validation loss; 0 if none is
            finite.
        remainder_: The fitted transformer of the other columns, or
            ``remainder`` itself for ``"passthrough"`` and ``"drop"``.
        modalities_: The modality of each column of items, such as
            ``"image"``, by the column's name, in the order of ``columns``.
        embedding_names_: The columns of each column's embedding,
            ``<column>__<name>`` with its encoder's names, a list by the
            column's name, in the order of ``columns``.

    A fitted Tabularizer also gives :attr:`components_`,
    :attr:`offset_`, :attr:`blocks_` and :attr:`network_`, the reduction,
    and :attr:`sources_`, what each output column reads.
    """

    # Set by fit, declared for the type checker: the reduction, a
    # _Components, a _Module or a _Passthrough.
    _map: Any

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        columns: Mapping[Hashable, Any],
        *,
        n_columns: int | Mapping[Hashable, int | None] | None = 120,
        table: str = "reduce",
        weights: str | Sequence[float] | None = "equal",
        reducer: Any = "pca",
        remainder: Any = "passthrough",
        categorical_encoder: Any = None,
        random_state: int | None = None,
    ) -> None:
        self.columns = columns
        self.n_columns = n_columns
        self.table = table
        self.weights = weights
        self.reducer = reducer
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

        True for an adaptive reducer, whose network reads every embedding,
        and every column of the table unless the table passes unchanged;
        false for ``"pca"``, ``"pls"`` and ``"random"``, whose reduced
        columns each come from one column of items or from the table.
        """
        return self._settings() is not None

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

        Its column's position in ``columns``, or ``len(columns)`` for the
        table; ``None`` with :attr:`components_`.
        """
        validation.check_is_fitted(self, "encoders_")
        return self._map.blocks

    @property
    def network_(self) -> Any:
        """The adaptive reducer's network; ``None`` for a fixed reducer.

        For ``"mlp"``, float64 arrays by name (``"components"``,
        ``"hidden_weight"``, ``"hidden_bias"``, ``"output_weight"`` and
        ``"output_bias"``); for a module, a trained copy of it.
        """
        validation.check_is_fitted(self, "encoders_")
        return self._map.network

    @property
    def sources_(self) -> list[tuple[str | None, Any]]:
        """What each output column reads, a pair per column.

        The pairs are in the order of :meth:`get_feature_names_out`:
        ``("items", column)`` for one column of items, ``column`` as
        ``columns`` names it; ``("table", name)`` for a column of the table
        that passes unchanged, as all do with ``table="keep"`` or
        ``n_columns={"table": None, ...}``, ``name`` as ``remainder`` gives
        it;
        ``("table", None)`` for a reduced column of the table, which reads
        all its columns; and ``(None, None)`` for a module's column, which
        reads every source.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
        """
        validation.check_is_fitted(self, "encoders_")
        return self._map.sources(list(self.encoders_))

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
                neither text nor an encoder.
            UnknownNameError: If a text value is neither a modality nor a
                registered encoder.
            ValueError: If ``columns`` is empty, names a column that
                ``X`` does not have, or one named ``"table"`` beside a
                reduced table, ``n_columns`` is not a positive integer,
                ``None`` or a mapping as documented, ``table``,
                ``weights``, ``reducer``, ``remainder`` or
                ``categorical_encoder`` is not valid, the embeddings to
                reduce have fewer than two rows with an item that is not
                missing, ``reducer="pls"`` reduces and ``y`` is not one
                finite target per row, an adaptive reducer passes the table
                unchanged and a column of it is not numeric, or two output
                columns would have one name.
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
                ``reducer="pls"`` needs them when it reduces.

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
        with ``table="keep"``, it passes unchanged. A mapping
        ``n_columns`` caps the sources it names that are fitted, and
        ignores the others.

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
        encoders, augmentations, blocks = self._fit_items(
            frame, given, positions, y
        )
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
        self.encoders_ = encoders
        self.augmentations_ = augmentations
        self.modalities_ = {
            column: encoder.modality for column, encoder in encoders.items()
        }
        self.embedding_names_ = _embedding_names(encoders)
        self.remainder_ = remainder
        self._positions = positions
        try:
            kept = self._kept(rest)
            # The table is a source unless it is kept out of the budget.
            n_raw = 0 if kept is None or self.table == "keep" else kept.shape[1]
            plan = self._plan(
                list(encoders), [block.shape[1] for block in blocks], n_raw
            )
            reducing = bool(n_raw) and not plan.passing[-1]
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
            if others.shape[1] and "table" in map(str, encoders):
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
                ``random_state``, ``remainder`` or ``table`` is not valid.
        """
        if not (isinstance(self.table, str) and self.table in _TABLE):
            raise ValueError(f"table must be 'reduce' or 'keep': {self.table=}")
        if self.categorical_encoder is not None and not (
            hasattr(self.categorical_encoder, "fit")
            and hasattr(self.categorical_encoder, "transform")
        ):
            raise ValueError(
                "categorical_encoder must be None or a transformer with fit"
                f" and transform: {self.categorical_encoder!r}"
            )
        if isinstance(self.n_columns, Mapping):
            self._check_budgets(self.n_columns)
        elif self.n_columns is not None:
            _base.positive_integer("n_columns", self.n_columns)
        if self.random_state is not None:
            validation.check_scalar(
                self.random_state, "random_state", numbers.Integral, min_val=0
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

    def _check_budgets(self, budgets: Mapping[Hashable, Any]) -> None:
        """Checks a mapping ``n_columns`` against the other parameters.

        Args:
            budgets: ``n_columns``.

        Raises:
            ValueError: If a key names no column of items, nor ``"table"``
                nor ``"total"``; a column of items is named ``"table"`` or
                ``"total"``; ``"table"`` is a key beside ``table="keep"``
                or ``remainder="drop"``; a value is neither ``None`` nor a
                positive integer;
                an adaptive reducer has a key other than ``"total"`` and
                ``"table"``, or ``"table"`` is not ``None``; or there is no
                ``"total"`` and a column of items is not named.
        """
        keys = (_TABLE_KEY, _TOTAL_KEY)
        clash = [column for column in self.columns if column in keys]
        if clash:
            raise ValueError(
                f"columns names columns of items {clash}, which a mapping"
                f" n_columns reads as its keys {list(keys)}; rename them, or"
                " give n_columns as an integer or None"
            )
        unknown = [
            key
            for key in budgets
            if key not in keys and key not in self.columns
        ]
        if unknown:
            raise ValueError(
                f"n_columns names {unknown}, which are not columns of items;"
                f" its keys are the columns of columns, {list(self.columns)},"
                " 'table' and 'total'"
            )
        if _TABLE_KEY in budgets and self.table == "keep":
            raise ValueError(
                "n_columns names 'table', which table='keep' leaves out of"
                " the budget; give the table a budget with table='reduce', or"
                " leave it out of n_columns"
            )
        if _TABLE_KEY in budgets and (
            isinstance(self.remainder, str) and self.remainder == "drop"
        ):
            raise ValueError(
                "n_columns names 'table', which remainder='drop' leaves out"
            )
        for key, value in budgets.items():
            if value is not None:
                _base.positive_integer(f"n_columns[{key!r}]", value)
        if self._settings() is not None:
            mixed = [key for key in budgets if key not in keys]
            if mixed or budgets.get(_TABLE_KEY) is not None:
                raise ValueError(
                    "an adaptive reducer's network reads every source it"
                    " reduces, so n_columns can set only 'total' and"
                    " 'table': None, which passes the table unchanged within"
                    f" the total: n_columns={dict(budgets)}"
                )
            if _TOTAL_KEY not in budgets:
                raise ValueError(
                    "an adaptive reducer takes a mapping n_columns only with"
                    " its 'total', the most columns of its network and of a"
                    f" table that passes: n_columns={dict(budgets)}"
                )
        missing = [column for column in self.columns if column not in budgets]
        if _TOTAL_KEY not in budgets and missing:
            raise ValueError(
                f"n_columns has no 'total', so it must name every source;"
                f" it does not name {missing}"
            )

    def _plan(
        self, columns: Sequence[Hashable], widths: Sequence[int], n_table: int
    ) -> _Plan:
        """How many columns each source of a fit may keep, by ``n_columns``.

        A source that ``n_columns`` names takes its own budget, its width
        if that is ``None`` or at least its width, when it passes
        unchanged. The others share what ``"total"`` leaves, and pass
        unchanged if their widths fit in it; an adaptive reducer never
        passes them.

        Args:
            columns: The columns of items fitted, in order.
            widths: The width of each one's embedding.
            n_table: The number of the table's columns, as ``remainder``
                gives them, when it is a source; else 0.

        Returns:
            The plan.

        Raises:
            ValueError: If ``n_columns`` has no ``"total"`` and does not
                name the table, which is a source; or the budgets of the
                sources it names add up to more than its ``"total"``, or
                leave no column for the others.
        """
        keys = [*columns, _TABLE_KEY][: len(columns) + bool(n_table)]
        sizes = [*widths, n_table][: len(keys)]
        # An integer or None names no source, and is the total.
        budgets = self.n_columns
        if not isinstance(budgets, Mapping):
            budgets = {_TOTAL_KEY: budgets}
        named = {
            index: budgets[key]
            for index, key in enumerate(keys)
            if isinstance(self.n_columns, Mapping) and key in budgets
        }
        if _TOTAL_KEY not in budgets and len(named) < len(keys):
            # Only the table can be missing: fit checks the columns.
            raise ValueError(
                "n_columns has no 'total', so it must name every source; it"
                " does not name 'table', the other columns"
            )
        # What each source named takes, and the cap of each it reduces.
        taken = {
            index: sizes[index] if cap is None else min(cap, sizes[index])
            for index, cap in named.items()
        }
        own = {
            index: cap
            for index, cap in named.items()
            if cap is not None and cap < sizes[index]
        }
        total = budgets.get(_TOTAL_KEY, sum(taken.values()))
        shared = None if total is None else total - sum(taken.values())
        pooled = [index for index in range(len(sizes)) if index not in named]
        if shared is not None and shared < bool(pooled):
            room = (
                f"leaves none for {[keys[index] for index in pooled]}"
                if shared == 0
                else "is more than that"
            )
            raise ValueError(
                f"the sources that n_columns={budgets} names take"
                f" {sum(taken.values())} columns of its total, {total}, which"
                f" {room}"
            )
        adaptive = self._settings() is not None
        fits = shared is None or sum(sizes[i] for i in pooled) <= shared
        passing = [
            index not in own if index in named else fits and not adaptive
            for index in range(len(sizes))
        ]
        return _Plan(passing, own, shared)

    def _passing_table(self) -> str:
        """What passes the table unchanged, for the error of a category."""
        if self.table == "keep":
            return "an adaptive reducer with table='keep'"
        return "an adaptive reducer with n_columns['table']=None"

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
    ) -> tuple[
        dict[Hashable, _base.BaseEncoder],
        dict[Hashable, list[Any]],
        list[_typing.FloatArray],
    ]:
        """Fits some columns' augmentations and encoders, and encodes them.

        Augmentation ``j`` of the entry at ``index`` of ``columns`` is
        seeded from ``SeedSequence([random_state, index, j])``, and its
        encoder, after ``k`` augmentations, from ``SeedSequence([
        random_state, index, k])``, whichever columns are fitted.

        Args:
            frame: The table.
            given: The columns, each as (its position in ``columns``, its
                name, what encodes it).
            positions: Each column's position in ``frame``.
            y: The targets, one for each row of ``frame``, which each
                encoder's ``fit`` gets; or ``None``.

        Returns:
            A tuple (encoders, augmentations, blocks): the fitted encoder
            and the fitted augmentations of each column, by its name; and
            its embeddings of ``frame``'s rows, each of shape (n_rows,
            width), in the order of ``given``.
        """
        encoders, augmentations, blocks = {}, {}, []
        for (index, column, spec), position in zip(
            given, positions, strict=True
        ):
            steps, encoders[column] = _steps_of(
                column, spec, self.random_state, index
            )
            items = _read(encoders[column], steps, frame.iloc[:, position])
            for step in steps:
                items = step.fit_transform(items)
            augmentations[column] = steps
            blocks.append(encoders[column].fit_transform(items, y))
        return encoders, augmentations, blocks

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
        """Restores a pickle, one from before ``table`` too.

        Such a pickle lacks ``table``, which it gets as ``"reduce"``, as it
        was fitted.

        Args:
            state: The pickled ``__dict__``.
        """
        state.setdefault("table", "reduce")
        super().__setstate__(state)

    def _fit_reduction(
        self,
        blocks: list[_typing.FloatArray],
        others: _typing.FloatArray,
        weights: str | Sequence[float] | None,
        y: Any,
        plan: _Plan,
    ) -> dict[str, Any]:
        """The fitted standardization, the components kept and the network.

        The sources are each embedding and the table, reduced as
        :doc:`/guide/encoders` states. An embedding is fitted on its rows
        that have an item, and their targets for ``"pls"``; the table on
        every row, with a value that is not finite at its column's mean.

        Args:
            blocks: Each column's embeddings of the context, shape
                (n_rows, width), a missing item's row all ``NaN``.
            others: The columns of the table, shape (n_rows, n_tabular).
            weights: ``weights``, of the columns of ``blocks``.
            y: The targets of the rows, shape (n_rows,), or ``None``; only
                ``"pls"`` reads them.
            plan: How many columns each source may keep.

        Returns:
            The fitted attributes ``mean_``, ``scale_``,
            ``remainder_mean_``, ``remainder_scale_``, ``weights_`` and
            ``table_block_``, and the reduction, ``_map``, by name.

        Raises:
            ValueError: If ``weights`` or ``reducer`` is not valid, an
                embedding to reduce has fewer than two rows with an item,
                a module gives more columns than the budget it is left, or
                ``"pls"`` reduces and ``y`` is not one finite target per
                row.
        """
        present = [~np.isnan(block).any(axis=1) for block in blocks]
        widths = [block.shape[1] for block in blocks]
        # Each source rounds at its own precision: an embedding at its
        # encoder's, the table at float64.
        epsilons = [
            *(
                float(np.finfo(encoder.precision).eps)
                for encoder in self.encoders_.values()
            ),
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
        factors, totals = _factors(weights, varying, len(blocks))
        fitted: dict[str, Any] = {
            "mean_": np.concatenate([np.empty(0), *(m for m, _, _ in moments)]),
            "scale_": np.concatenate([np.ones(0), *(s for _, s, _ in moments)]),
            "remainder_mean_": table_mean,
            "remainder_scale_": table_scale,
            "weights_": factors,
            "table_block_": len(blocks),
        }
        # The columns of a table that passes beside the reduced columns.
        passing = plan.passing
        passed = (
            list(self._rest_names)
            if self.table == "keep" or passing[len(blocks) :] == [True]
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
        if all(passing):
            fitted["_map"] = _Passthrough(
                [
                    *itertools.chain(*self.embedding_names_.values()),
                    *self._remainder_names(),
                ],
                [
                    *itertools.chain.from_iterable(
                        [("items", column)] * len(names)
                        for column, names in self.embedding_names_.items()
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
        # The fixed reducer, or the one an adaptive network starts from.
        kind = "pca" if adaptive is not None else self.reducer
        targets = None
        if kind == "pls":
            try:
                targets = inputs_lib.check_target(y, len(others))
            except ValueError as error:
                raise ValueError(
                    "reducer='pls' needs the targets of the rows given to"
                    f" fit, one finite value per row: {error}"
                ) from error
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
        # Each source's random directions are drawn by its place in
        # columns, the table's after them, whichever columns are fitted.
        places = [*map(list(self.columns).index, self.encoders_)]
        places.append(len(self.columns))
        # The sources reduced that share the budget, and those that keep
        # their own.
        reduced = [
            index for index in range(len(rows_of_source)) if not passing[index]
        ]
        pooled = [index for index in reduced if index not in plan.own]
        fits: dict[int, tuple[_typing.FloatArray, _typing.FloatArray]] = {}
        scores: list[float] = []
        owners: list[int] = []
        numbers: list[int] = []
        for index in reduced:
            rows = rows_of_source[index]
            if index < len(blocks):
                mean, scale, _ = moments[index]
                source = (blocks[index][rows] - mean) / scale
            else:
                standardized = (others - table_mean) / table_scale
                source = np.where(np.isfinite(standardized), standardized, 0.0)
            budget = plan.own.get(index, target)
            center, components, values = self._directions(
                kind,
                source,
                None if targets is None else targets[rows],
                budget,
                epsilons[index],
                (factors[index], totals[index]),
                places[index],
            )
            # A copy, which frees the rest of the decomposition.
            fits[index] = (center, components.copy())
            # A source's first component is kept before any other, if
            # each source that shares its budget can keep one.
            room = index in plan.own or target >= len(pooled)
            for number, value in enumerate(values):
                first = (
                    number == 0 and room and varying[index] > 0 and value > 0
                )
                scores.append(np.inf if first else float(value))
                owners.append(index)
                numbers.append(number)
        # The best of each budget's components; stable, so that components
        # that tie keep their order.
        ranked = np.array(scores)
        sources = np.array(owners)
        budgets = [(np.isin(sources, pooled), target)]
        budgets.extend(
            (sources == index, cap) for index, cap in plan.own.items()
        )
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
        # The embeddings that pass unchanged, after the reduced columns.
        raw = [index for index in range(len(blocks)) if passing[index]]
        # Whether some column passes unchanged beside the reduced ones.
        beside = bool(raw or passed)
        if kind == "pls":
            self._warn_unpredictive(
                owners,
                scores,
                [int(rows.sum()) for rows in rows_of_source],
                zeros=not beside,
            )
            # A component that predicts nothing out of fold is left out.
            # If no source has one that does and no column passes, the
            # first source's column of zeros stands in: the model needs a
            # column to read.
            kept = (
                kept[np.array(scores)[kept] > 0]
                if max(scores) > 0
                else kept[: int(not beside)]
            )
        else:
            self._warn_short(kept, owners, starts, pooled, target, plan)
        # Only the kept components get a row over all the sources.
        rows_of = np.zeros((len(kept), starts[-1]))
        offsets = np.empty(len(kept))
        blocks_kept = np.array(owners)[kept]
        for row, (index, number) in enumerate(
            zip(blocks_kept, np.array(numbers)[kept], strict=True)
        ):
            mean, components = fits[index]
            rows_of[row, starts[index] : starts[index + 1]] = components[number]
            offsets[row] = mean @ components[number]
        network = (
            None
            if adaptive is None
            else adaptive.initial(
                rows_of,
                starts[-1] + len(blocks),
                np.random.default_rng(adaptive.random_state),
            )
        )
        names = list(self.embedding_names_.values())
        fitted["_map"] = _Components(
            rows_of,
            offsets,
            blocks_kept,
            starts,
            network,
            _FIXED[kind],
            constant=kind == "pls" and max(scores) <= 0 and not beside,
            table_names=passed,
            raw=tuple(raw),
            raw_names=tuple(itertools.chain(*(names[i] for i in raw))),
        )
        return fitted

    def _warn_short(
        self,
        kept: _typing.IntArray,
        owners: Sequence[int],
        starts: _typing.IntArray,
        pooled: Sequence[int],
        target: int,
        plan: _Plan,
    ) -> None:
        """Warns of each budget whose sources span fewer columns than it.

        Args:
            kept: The components kept, as positions in ``owners``.
            owners: The source of each component, as positions among the
                columns of items fitted, then the table.
            starts: The first column of each source, then their width.
            pooled: The sources that share ``target``.
            target: The budget they share.
            plan: The plan, whose ``own`` caps the other sources.

        Warns:
            LazyWarning: If a budget keeps fewer columns than it asks of
                its sources' columns.
        """
        spans = np.diff(starts).tolist()
        got = np.array(owners, dtype=int)[kept]
        labels = [*self.encoders_, _TABLE_KEY]
        # Each budget: its words, the columns it asks, those it keeps.
        budgets = [
            (
                f"n_columns={target}"
                if not isinstance(self.n_columns, Mapping)
                else f"the {target} columns that n_columns leaves to"
                f" {[labels[index] for index in pooled]}",
                min(target, sum(spans[index] for index in pooled)),
                int(np.isin(got, pooled).sum()),
            )
        ]
        budgets.extend(
            (
                f"n_columns[{labels[index]!r}]={cap}",
                min(cap, spans[index]),
                int((got == index).sum()),
            )
            for index, cap in plan.own.items()
        )
        reason = "too few rows or linearly dependent columns"
        for words, asked, found in budgets:
            if found < asked:
                _warnings.warn(
                    f"the sources reduced to {words} span only {found}"
                    f" directions in the context, which has {reason}, so"
                    f" they keep {found} columns",
                    _warnings.LazyWarning,
                )

    def _warn_unpredictive(
        self,
        owners: Sequence[int],
        scores: Sequence[float],
        n_rows: Sequence[int],
        zeros: bool,
    ) -> None:
        """Warns of the sources of which PLS keeps no column, and why.

        Args:
            owners: The source of each component, as positions among the
                columns of items fitted, then the table.
            scores: The score of each component; a source with none
                positive keeps no column.
            n_rows: The number of rows each source is fitted on.
            zeros: Whether a column of zeros stands in if no source
                keeps one; else the columns that pass unchanged do.

        Warns:
            LazyWarning: If a source has no component of positive score.
        """
        labels = [*map(str, self.encoders_), "table"]
        best: dict[int, float] = {}
        for owner, score in zip(owners, scores, strict=True):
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
        message = (
            f"reducer='pls' keeps no column of {', nor of '.join(reasons)}"
        )
        if len(idle) == len(best) and zeros:
            message += (
                f"; as no source keeps one, the output is a column of zeros,"
                f" {labels[owners[0]]}__pls0"
            )
        elif len(idle) == len(best):
            message += (
                "; as no source reduced keeps one, the output is the columns"
                " that pass unchanged"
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
        place: int,
    ) -> tuple[_typing.FloatArray, _typing.FloatArray, _typing.FloatArray]:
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
            place: The source's place in ``columns``, the table's
                ``len(columns)``, which seeds its random directions, or
                the folds of its cross-validation for ``"pls"``.

        Returns:
            A tuple (mean, directions, scores): the mean of the rows,
            shape (width,); the directions as rows, shape (n_directions,
            width); and the score of each, shape (n_directions,), by which
            :meth:`_fit_reduction` ranks the directions of all sources.
        """
        factor, total = weight
        seed = 0 if self.random_state is None else self.random_state
        rng = np.random.default_rng([seed, place])
        if kind == "random":
            # Drawn, not fitted: any number of rows spans them.
            directions = _random_directions(
                source.shape[1], min(source.shape[1], target), rng
            )
            # Sainte-Lague's highest averages: each source's share of the
            # columns is its v over the sum of the v, rounded.
            ranks = 2 * np.arange(len(directions)) + 1
            return source.mean(axis=0), directions, total / ranks
        # The centred rows span one direction fewer than they are. No
        # source can keep more than all the columns asked.
        most = min(source.shape[1], len(source) - 1, target)
        if kind == "pca":
            mean, directions, variances = _principal_components(
                source, most, eps
            )
            return mean, directions, variances * factor**2
        assert y is not None  # Given for "pls".
        mean, directions, gains = _partial_least_squares(
            source, y, most, eps, rng
        )
        return mean, directions, gains * total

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
            blocks: Each column's embeddings of the context, as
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
            ValueError: If the module gives more than ``limit`` columns.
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
        width = int(copied(joined, absent).shape[1])
        if limit is not None and width > limit:
            raise ValueError(
                f"the reducer's module gives {width} columns, more than"
                + (
                    f" the {limit} that n_columns={self.n_columns} leaves it;"
                    " set a larger 'total'"
                    if isinstance(self.n_columns, Mapping)
                    else f" n_columns={self.n_columns}; set n_columns=None,"
                    " or a larger one"
                )
            )
        return dataclasses.replace(copied, width=width, table_names=passed)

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
        """Each column's embeddings of a table, and its other columns.

        Args:
            X: A table with the columns of the one given to ``fit``, as
                :meth:`_packed` gives it.

        Returns:
            A tuple (blocks, rest): the embeddings of each column of items,
            in the order of ``columns``, each of shape (n_rows, width); and
            the frame of the other columns, as given.
        """
        frame = _frame(X)
        blocks = [
            self.encoders_[column].transform(
                self._augmented(column, frame.iloc[:, position])
            )
            for column, position in zip(
                self.encoders_, self._positions, strict=True
            )
        ]
        return blocks, frame.drop(columns=frame.columns[self._positions])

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
            blocks: Each column's embeddings, in the order of ``columns``,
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
        return self._map.reduce(blocks, others, self._moments())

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

        :meth:`lazy.pipeline.LazyPipeline.fit` calls it once this step and
        the later ones are fitted. If ``X`` is the table that
        :meth:`fit_transform` was given, its embeddings, which that kept,
        are taken and no item is encoded again; otherwise ``X`` is
        encoded. A clone of ``model`` is fitted on the support rows, and
        Adam lowers the loss of the training queries through the forward of
        each later step and the clone's differentiable pass
        (:class:`~lazy.encoders.AdaptiveReducer`); if the table passes
        unchanged, the model reads its columns beside the network's. It sets
        the reduction, ``_map``, and through it ``network_``, then
        ``history_`` and ``best_step_``; it trains nothing if every source
        passes unchanged, as when a refit of :func:`lazy.interp.explain`
        leaves out every column of items beside a kept table.

        Args:
            X: The context as this step takes it, with the columns of
                ``fit``.
            y: Its finite targets, shape (n_rows,).
            later: The fitted steps between this one and the model, in
                order; each needs a forward.
            model: The pipeline's model, which is cloned.

        Returns:
            The trained step's table of ``X``, on which the later steps
            and the model are fitted next.

        Raises:
            ValueError: If an embedding's feature is infinite, a later
                step is a barrier, the model has no differentiable forward
                pass, a part of the split has no row, or a kept table has a
                column that is not numeric.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        reducer = self._settings()
        if reducer is None:
            raise ValueError(f"reducer={self.reducer!r} trains nothing")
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
        others = self._others(rest)
        # The columns of a kept table, which the model reads beside the
        # network's, in training too.
        kept = self._kept(rest) if self._map.table_passes else None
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
        del blocks, others
        rng = np.random.default_rng(reducer.random_state)
        parts = reducer.split(len(y), rng)
        training, weights = self._map.trainable()
        generator = torch.Generator().manual_seed(int(rng.integers(2**31 - 1)))
        drops = n_blocks > 1 and reducer.block_dropout > 0
        # A missing item's columns, as predict gives them, if the model's
        # pass reads NaN; else 0, their mean.
        fill = np.nan if differentiable.reads_missing(model) else 0.0

        def features(drop: bool, rows: _typing.IntArray) -> Any:
            """Some rows' features as the model reads them, on the graph.

            With ``drop``, each item is treated as missing with the
            probability ``block_dropout``; a row that would lose every
            item it has loses none. A module is in training mode only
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
                draws = torch.rand((len(y), n_blocks), generator=generator)
                dropped = draws[mapped] < reducer.block_dropout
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
        try:
            fitted = sklearn_base.clone(model).fit(start[support], y[support])
            # The model's buckets, which the output grid need not span.
            buckets = fitted.native_grid
            backend = differentiable.backend(fitted, label)
            objective = reducer.objective_for(backend)
            self._map, history, self.best_step_ = _adaptive.train(
                reducer,
                weights,
                features,
                y,
                parts,
                backend,
                training.snapshot,
                rng,
                # Under the CRPS, a target outside the buckets has a
                # finite loss and a gradient, so no row is preferred.
                None
                if objective == "crps"
                else (y >= buckets.y_min) & (y <= buckets.y_max),
                objective,
                fitted.grid,
                bool(np.isnan(fill)),
            )
        finally:
            training.train(False)
        self.history_ = pd.DataFrame(
            history, columns=[f"train_{objective}", f"validation_{objective}"]
        ).rename_axis("step")
        name = metrics._METRICS[objective].label  # noqa: SLF001 - the score's prose name.
        validation = self.history_[f"validation_{objective}"]
        if reducer.n_steps and not np.isfinite(validation).any():
            reason = (
                "a validation query's target is outside the model's buckets,"
                " which the support rows' targets set; another random_state"
                " splits the rows differently"
                if objective == "nll"
                else "the network's columns were not finite"
            )
            _warnings.warn(
                f"no step had a finite validation {name}, so the reducer"
                f" stays as it started: {reason}",
                _warnings.LazyWarning,
            )
        elif reducer.n_steps and self.best_step_ == reducer.n_steps:
            _warnings.warn(
                f"the reducer's validation {name} was still falling at its"
                f" last step, {reducer.n_steps}, so the training may not have"
                " converged; more n_steps or a higher learning_rate may"
                " lower it further",
                _warnings.LazyWarning,
            )
        with torch.no_grad():
            reduced = self._map(joined, native)
        return self._table(reduced.numpy(), rest)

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
        if ``items`` is set, its encoder has a forward and the items have
        one shape, and its embedding otherwise. The other columns, which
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
                    encoder.transform(self._augmented(column, given[0])),
                    encoder.transform(self._augmented(column, given[1])),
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
            leaves.append(
                _steps.Leaf(
                    tuple(str(column) for column in rest[0].columns),
                    _numeric_values(rest[0], "a gradient"),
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

        blocks = []
        for column, tensor, crossed in zip(
            self.encoders_, tensors, through, strict=False
        ):
            if crossed:
                for step in self.augmentations_[column]:
                    tensor = _steps.forward(step, tensor)
                tensor = self.encoders_[column].forward(tensor)
            blocks.append(tensor)
        others = None
        if len(tensors) > len(blocks):
            kept = tensors[-1]
            others = (
                _steps.forward(self.remainder_, kept) if through[-1] else kept
            )
        if others is None or not self._map.table_passes:
            return self._reduced(blocks, others)
        # The table passes beside the reduction, which does not read it.
        reduced = self._reduced(blocks, others[:, :0])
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
            passes unchanged, its columns, as ``remainder`` gives them.
        """
        names = self.get_feature_names_out()
        table = pd.DataFrame(
            reduced, index=rest.index, columns=names[: reduced.shape[1]]
        )
        kept = self._kept(rest) if self._map.table_passes else None
        if kept is None:
            return table
        kept = kept.set_axis(names[reduced.shape[1] :], axis=1)
        return pd.concat([table, kept], axis=1)

    def _others(self, rest: pd.DataFrame) -> _typing.FloatArray:
        """The columns of the table, as numbers, which the reduction reads.

        The numeric and bool columns that ``remainder`` gives come first,
        then the encoded columns of the others (``table_encoders_``). Those
        reach the output only where the table is reduced; otherwise the
        table passes unchanged, its categories for the model to read.

        Args:
            rest: The columns that are not in ``columns``.

        Returns:
            The table as numbers, float64, shape (n_rows, n_tabular).
        """
        # A table that passes unchanged is not read as numbers.
        if not (self.table_numeric_ or self.table_encoders_):
            return np.empty((len(rest), 0))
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
            ``<column>__pc0`` onwards for each column's components and
            ``table__pc0`` onwards for the table's (``__pls0`` from
            ``"pls"``, ``__rp0`` from ``"random"`` and ``__z0`` from
            ``"mlp"``). If the sources pass unchanged,
            ``<column>__<name>`` with each encoder's names
            (``notes__text_hashing_3``), then ``remainder__<column>`` for
            each column of the table. A module's columns are
            ``embedding__z0`` onwards. Beside reduced columns, a column of
            items that passes unchanged follows them, with its encoder's
            names, then ``remainder__<column>`` for each column of a table
            that passes unchanged.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
        """
        del input_features  # Unused: the fitted table names the columns.
        validation.check_is_fitted(self, "encoders_")
        return np.array(self._map.names(list(self.encoders_)), dtype=object)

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


def _embedding_names(
    encoders: Mapping[Hashable, _base.BaseEncoder],
) -> dict[Hashable, list[str]]:
    """The columns of each column's embedding, as ``embedding_names_``.

    Args:
        encoders: The fitted encoder of each column of items, by its name.

    Returns:
        ``<column>__<name>`` with each encoder's names, by the column's
        name, in the order of ``encoders``.
    """
    return {
        column: _names(column, encoder) for column, encoder in encoders.items()
    }


def _names(column: Hashable, encoder: _base.BaseEncoder) -> list[str]:
    """The columns of a column's embedding, ``<column>__<name>``."""
    return [f"{column}__{name}" for name in encoder.get_feature_names_out()]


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


def _factors(
    weights: object, varying: list[int], n_items: int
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
        return np.ones(len(varying)), counts
    if isinstance(weights, str):
        if weights != "equal":
            raise ValueError(
                "weights must be 'equal', None or a list of one number per"
                f" column of items and one for the table: {weights=}"
            )
        return 1.0 / np.sqrt(counts), np.ones(len(varying))
    try:
        totals = np.asarray(weights, dtype=np.float64)
    except (TypeError, ValueError):
        totals = np.empty(0)
    valid = totals.shape == (n_items + 1,) and bool(
        (np.isfinite(totals) & (totals > 0)).all()
    )
    if not valid:
        raise ValueError(
            "weights must be 'equal', None or a list of one positive number"
            " per column of items, in the order of columns, then one for"
            f" the table, last: {n_items + 1} numbers here; {weights=}"
        )
    totals = totals[: len(varying)]
    return np.asarray(np.sqrt(totals / counts)), totals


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
    """An encoder of each column of the table that is not numeric.

    Args:
        kept: The columns of the table, as ``remainder`` gives them, or
            ``None`` for none.
        spec: ``categorical_encoder``, of which each column gets a copy.

    Returns:
        A (position, fitted encoder, number of columns it makes) per
        column that is not numeric, in the table's order.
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
        fitted = sklearn_base.clone(encoder).fit(present)
        found.append((position, fitted, len(fitted.get_feature_names_out())))
    return found


def _numeric_values(frame: pd.DataFrame, label: str) -> _typing.FloatArray:
    """The values of the columns of the table, which must be numeric or bool.

    Args:
        frame: The columns of the table, as ``remainder`` gives them.
        label: What needs them numeric, to start the error.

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
            " Encode them through remainder=, a transformer such as"
            " sklearn.preprocessing.OneHotEncoder"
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
            that ends with it.
        random_state: The Tabularizer's seed, or ``None``.
        index: The position of the entry in ``columns``.

    Returns:
        A tuple (augmentations, encoder), all unfitted clones; augmentation
        ``j``, and the encoder after ``k`` augmentations, are seeded from
        ``member_seed(random_state, index, j)`` and ``member_seed(
        random_state, index, k)`` if ``random_state`` is given and their
        own seed is still its default.

    Raises:
        TypeError: If an entry of a list but the last is no transformer,
            or as :func:`_encoder` raises.
        UnknownNameError: As :func:`_encoder` raises.
        ValueError: If a list is empty.
    """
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
        blocks: Each column's embeddings, shape (n_rows, width).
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
        blocks: Each column's embeddings, in the order of ``columns``,
            numpy arrays or torch tensors of shape (n_rows, width).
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
        n_item_columns).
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


def _inputs(joined: Any, absent: Any) -> Any:
    """What a network reads: the sources, then the mask of the items.

    Args:
        joined: The sources, as :func:`_standardized` gives them.
        absent: Which items a row lacks, as :func:`_standardized` gives
            them.

    Returns:
        The sources, then 1 for each item a row has and 0 for each it
        lacks, of the kind of ``joined`` and of shape (n_rows,
        n_embedding_columns + n_tabular + n_item_columns).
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
            blocks: Each column's embeddings, numpy arrays or torch
                tensors of shape (n_rows, width).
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
        network: The ``"mlp"`` network's weights by name, whose
            ``"components"`` stand for ``components``, numpy arrays, or
            torch tensors that train; ``None`` for the components alone.
        prefix: What names the components without a network: ``"pc"``,
            ``"pls"`` or ``"rp"``, by the reducer.
        constant: Whether the one component is ``"pls"``'s column of
            zeros, kept when no source predicts: 0 in every row, even one
            whose item is missing.
        spans: The rows of ``components`` and the columns of the sources
            of each source that keeps a component, as slices.
        table_names: As :class:`_Standardizing` says.
        raw: The columns of items whose embeddings follow the reduced
            columns unchanged, by their place among them.
        raw_names: The output names of those embeddings' columns.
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
        return _side_by_side([reduced, *(blocks[k] for k in self.raw)], others)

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
            # A zero rotation and offset: 0 in every row.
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

    def names(self, columns: Sequence[Hashable]) -> list[str]:
        """``<column>__pc0`` onwards per source, ``__z0`` with a network.

        ``pls`` or ``rp`` in place of ``pc``, as ``prefix`` says; then
        the names of the embeddings that pass unchanged, and
        ``remainder__<column>`` for each column of a table that follows.

        Args:
            columns: The columns of items, in order; the table is
                ``"table"``.

        Returns:
            The name of each output column.
        """
        labels = [*map(str, columns), "table"]
        kind = self.prefix if self.network is None else "z"
        counts = dict.fromkeys(range(len(labels)), 0)
        names = []
        for block in self.blocks:
            names.append(f"{labels[block]}__{kind}{counts[block]}")
            counts[block] += 1
        return names + list(self.raw_names) + self._passed_names()

    def sources(self, columns: Sequence[Hashable]) -> list[tuple[str, Any]]:
        """What each output column reads, as ``sources_`` gives it.

        Args:
            columns: The columns of items, in order.

        Returns:
            ``("items", column)`` or ``("table", None)`` per reduced
            column, ``("items", column)`` per column of an embedding that
            follows, then ``("table", name)`` per column of a table that
            follows.
        """
        reduced = [
            ("table", None)
            if block == len(columns)
            else ("items", columns[block])
            for block in self.blocks
        ]
        widths = np.diff(self.starts).tolist()
        raw = itertools.chain.from_iterable(
            [("items", columns[k])] * widths[k] for k in self.raw
        )
        return [*reduced, *raw, *self._passed_sources()]

    def train(self, mode: bool) -> None:
        """Sets training mode, which changes nothing here."""
        del mode  # Unused: the network draws nothing at random.

    def trainable(self) -> tuple[_Components, list[Any]]:
        """A copy whose network trains, and its weights.

        Returns:
            A tuple (training, weights): the copy, whose network is torch
            tensors that require gradients, and those tensors.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        network = {
            name: torch.tensor(value, requires_grad=True)
            for name, value in self._network().items()
        }
        return dataclasses.replace(self, network=network), list(
            network.values()
        )

    def snapshot(self) -> _Components:
        """The reduction of a training copy at its current weights."""
        return dataclasses.replace(
            self,
            network={
                name: value.detach().numpy().copy()
                for name, value in self._network().items()
            },
        )

    def _network(self) -> dict[str, Any]:
        """The network, which training needs.

        Raises:
            ValueError: If there is none: the components alone train
                nothing.
        """
        if self.network is None:
            raise ValueError("principal components alone train nothing")
        return self.network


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

    def __call__(self, joined: Any, absent: Any, fill: float = np.nan) -> Any:
        """The output columns of some rows, as :class:`_Components` gives.

        ``fill`` is unused: every column reads every source.
        """
        del fill  # Unused: no column belongs to one item.
        return _through_module(self.network, _inputs(joined, absent))

    def names(self, columns: Sequence[Hashable]) -> list[str]:
        """``embedding__z0`` onwards, then a following table's columns.

        Each reduced column reads every source.
        """
        del columns  # Unused: no column belongs to one source.
        names = [f"embedding__z{i}" for i in range(self.width)]
        return names + self._passed_names()

    def sources(self, columns: Sequence[Hashable]) -> list[tuple[Any, Any]]:
        """``(None, None)`` per reduced column, then the table's, if any."""
        del columns  # Unused: no column belongs to one source.
        return [(None, None)] * self.width + self._passed_sources()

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
class _Passthrough:
    """The reduction of sources that pass unchanged, as :class:`_Components`.

    The embeddings pass side by side, and the table's columns follow, as
    ``remainder`` gives them.

    Attributes:
        feature_names: The name of each output column.
        feature_sources: What each output column reads, as ``sources_``
            gives it.
    """

    feature_names: list[str]
    feature_sources: list[tuple[str, Any]]
    components: ClassVar[None] = None
    offset: ClassVar[None] = None
    blocks: ClassVar[None] = None
    network: ClassVar[None] = None
    table_passes: ClassVar[bool] = True

    def reduce(
        self, blocks: Sequence[Any], others: Any, moments: Moments
    ) -> Any:
        """The embeddings side by side, without the table.

        ``moments`` is unused: nothing is standardized.
        """
        del moments  # Unused: the embeddings pass as they are.
        return _side_by_side(blocks, others)

    def names(self, columns: Sequence[Hashable]) -> list[str]:
        """The names of the embeddings', then the table's, columns."""
        del columns  # Unused: the names are fitted.
        return list(self.feature_names)

    def sources(self, columns: Sequence[Hashable]) -> list[tuple[str, Any]]:
        """``("items", column)`` per embedding column, then the table's."""
        del columns  # Unused: the sources are fitted.
        return list(self.feature_sources)
