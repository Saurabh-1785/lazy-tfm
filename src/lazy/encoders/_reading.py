# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A Tabularizer that reads the columns it is given, for attributions.

:mod:`lazy.interp` explains a model at a stage inside a
:class:`~lazy.encoders.Tabularizer`, where some columns of items are their
embeddings' columns (:func:`embed`), and refits it on tables with some
columns left out. :class:`Reading` is the Tabularizer of such a model:
:func:`reading` makes one to refit and :func:`fitted_reading` one from a
fitted Tabularizer. None of this is public API.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence
import itertools
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sklearn_base
from sklearn.utils import validation

from lazy import _inputs
from lazy import _typing
from lazy.encoders import _base
from lazy.encoders import tabularizer

__all__ = [
    "Reading",
    "embed",
    "fit_embed",
    "fitted_reading",
    "item_positions",
    "new_encoders",
    "new_steps",
    "reading",
]


class Reading(tabularizer.Tabularizer):
    """A Tabularizer that reads only the columns it is given.

    Each column of items of ``embedded`` is given as some of its
    embedding's columns, as :func:`embed` gives them, and read as they are.
    A column of ``columns`` that a table lacks is left out of the fit, with
    its weight. With no column to read, or none kept, the table is a
    column of standard normal noise, ``"noise"``, drawn afresh for each
    table from a generator that each fit seeds with 0. Each augmentation is
    seeded as the Tabularizer seeds it, by its column's place in
    ``columns``.

    Attributes:
        embedded: Columns of items -> the columns of their embeddings,
            ``<column>__<name>``, in order; empty for none.
    """

    def __init__(
        self,
        columns: Mapping[Hashable, Any],
        *,
        n_columns: int | None,
        table: str | tabularizer.Source,
        statistics: Any,
        weights: str | Sequence[float] | None,
        reducer: Any,
        noise_floor: bool,
        remainder: Any,
        categorical_encoder: Any,
        random_state: int | None,
        embedded: Mapping[Hashable, Sequence[str]],
    ) -> None:
        super().__init__(
            columns,
            n_columns=n_columns,
            table=table,
            statistics=statistics,
            weights=weights,
            reducer=reducer,
            noise_floor=noise_floor,
            remainder=remainder,
            categorical_encoder=categorical_encoder,
            random_state=random_state,
        )
        self.embedded = embedded

    @property
    def _idle(self) -> bool:
        """Whether the fit had no column to read, and reads none."""
        return not self.encoders_ and _drops(self.remainder_)

    def _fit_table(self, X: Any, y: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
        """Fits on the columns it is given; noise if there is none.

        Args:
            X: The table, as :func:`embed` gives it.
            y: The targets, as the Tabularizer's ``_fit_table`` takes them.

        Returns:
            The table as :meth:`transform` returns it.

        Raises:
            TypeError: As :meth:`fit` raises it.
            UnknownNameError: As :meth:`fit` raises it.
            ValueError: As :meth:`fit` raises it.
        """
        frame = tabularizer._frame(X)  # noqa: SLF001 - the Tabularizer's reading of a table.
        names = itertools.chain(self.columns, *self.embedded.values())
        if not frame.shape[1] or (
            _drops(self.remainder)
            and not any(name in frame.columns for name in names)
        ):
            self._reset()
            self._check_parameters()
            self.encoders_: dict[Hashable, _base.BaseEncoder] = {}
            self.remainder_ = "drop"
            table = frame.iloc[:, :0]
        else:
            table = super()._fit_table(X, y)
        self._noise_rng = np.random.default_rng(0)
        return self._noise_if_empty(table)

    def transform(self, X: Any) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X.
        """The Tabularizer's table, or noise if it has no column.

        Args:
            X: A table with the columns of the one given to ``fit``.

        Returns:
            The table, with the index of ``X``.

        Raises:
            sklearn.exceptions.NotFittedError: If it is not fitted.
            ValueError: If the columns of ``X`` are not those of ``fit``.
        """
        validation.check_is_fitted(self, "encoders_")
        if self._idle:
            return self._noise_if_empty(tabularizer._frame(X).iloc[:, :0])  # noqa: SLF001 - as in _fit_table.
        return self._noise_if_empty(super().transform(X))

    def _fit_through(  # noqa: GS030 - scikit-learn's X, y.
        self, X: Any, y: Any, later: Sequence[Any], model: Any
    ) -> pd.DataFrame:
        """Trains as the Tabularizer does, unless it reads no column.

        Args:
            X: The context, as the Tabularizer's ``_fit_through`` takes it.
            y: Its finite targets, shape (n_rows,).
            later: The fitted steps between this one and the model.
            model: The pipeline's model.

        Returns:
            The trained step's table of ``X``.
        """
        if self._idle:
            return self.transform(X)
        return super()._fit_through(X, y, later, model)

    def _noise_if_empty(self, table: pd.DataFrame) -> pd.DataFrame:
        """A table, or a column of noise with its index if it has none."""
        if table.shape[1]:
            return table
        return _inputs.noise(self._noise_rng, table.index)

    def _reset(self) -> None:
        """Removes what a fit set, the generator of noise too."""
        super()._reset()
        self.__dict__.pop("_noise_rng", None)

    def _given(self, X: Any) -> tuple[Any, list[tuple[int, Hashable, Any]]]:  # noqa: GS030 - scikit-learn's X.
        """The packed table, and the columns of items that it has.

        Args:
            X: The table, as :func:`embed` gives it.

        Returns:
            A tuple (table, given), as the Tabularizer's ``_given`` gives
            it: a column given as embedding columns is read by an encoder
            that passes them on.
        """
        packed, present = _packed(self.embedded, X)
        have = tabularizer._frame(packed).columns  # noqa: SLF001 - as in _fit_table.
        return packed, [
            (
                index,
                column,
                _embedding(column, present[column])
                if column in present
                else spec,
            )
            for index, (column, spec) in enumerate(self.columns.items())
            if column in have
        ]

    def _packed(self, X: Any) -> Any:  # noqa: GS030 - scikit-learn's X.
        """A table with each embedding's columns as one column of vectors.

        Args:
            X: A table, as :func:`embed` gives it.

        Returns:
            The table, as :func:`_packed` gives it.
        """
        return _packed(self.embedded, X)[0]

    def _weights_of(
        self, given: Sequence[tuple[int, Hashable, Any]]
    ) -> str | Sequence[float] | None:
        """``weights`` of the columns of items read, and of the table.

        Args:
            given: The columns read, as :meth:`_given` gives them.

        Returns:
            ``weights`` itself, unless it is a list: then the weights of the
            columns read, in order, and the table's, last.
        """
        weights = self.weights
        if weights is None or isinstance(weights, str):
            return weights
        read = {column for _, column, _ in given}
        return [
            *(
                weight
                for column, weight in zip(self.columns, weights, strict=False)
                if column in read
            ),
            *list(weights)[len(self.columns) :],
        ]

    def _reads_items(self, column: Hashable) -> bool:
        """Whether a column is given as its items, not its embedding.

        Args:
            column: A column of items.

        Returns:
            Whether ``column`` is not in ``embedded``.
        """
        return column not in self.embedded


class _Embedding(_base.BaseEncoder):
    """An encoder of items that are embeddings already: vectors of floats.

    It passes each vector on as it is.

    Attributes:
        names: The name of each element of a vector, without the column's
            prefix, as :meth:`get_feature_names_out` gives them.
    """

    modality = "embedding"

    def __init__(
        self,
        names: tuple[str, ...] = (),
        *,
        batch_size: int = _base.BASE_DEFAULTS["batch_size"],
        cache: bool = False,
    ) -> None:
        self.names = names
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        """The length of each vector."""
        return len(self.names)

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """The vectors, stacked."""
        return np.stack([np.asarray(item, dtype=np.float64) for item in items])

    def get_feature_names_out(
        self, input_features: npt.ArrayLike | None = None
    ) -> npt.NDArray[np.object_]:
        """The names of the output columns: ``names``.

        Args:
            input_features: Ignored; scikit-learn passes it.

        Returns:
            ``names``, shape (n_features_out,).
        """
        del input_features  # Unused: the names are given.
        validation.check_is_fitted(self, "_n_features_out")
        return np.array(self.names, dtype=object)


def _embedding(column: Hashable, names: Sequence[str]) -> _Embedding:
    """The encoder of some of a column's embedding columns.

    Args:
        column: The column of items.
        names: Its embedding columns, ``<column>__<name>``.

    Returns:
        An unfitted :class:`_Embedding` of them.
    """
    prefix = f"{column}__"
    return _Embedding(tuple(name.removeprefix(prefix) for name in names))


def _drops(remainder: Any) -> bool:
    """Whether ``remainder`` is ``"drop"``."""
    return isinstance(remainder, str) and remainder == "drop"


def _packed(
    embedded: Mapping[Hashable, Sequence[str]], X: Any
) -> tuple[Any, dict[Hashable, tuple[str, ...]]]:  # noqa: GS030 - scikit-learn's X.
    """A table with each embedding's columns as one column of vectors.

    The columns of each column of items that the table has of its
    embedding are replaced, where the first of them was, by that column of
    items: the vector of their values in each row, or ``None`` for a row
    that lacks one, which the encoders read as a missing item.

    Args:
        embedded: Columns of items -> the columns of their embeddings.
        X: The table.

    Returns:
        A tuple (table, present): the table, ``X`` itself when no column is
        replaced; and the columns of each column of items that it has of
        its embedding, in order, for each that has any.
    """
    frame, present = X, {}
    for column, names in embedded.items():
        kept = tuple(name for name in names if name in frame.columns)
        if not kept:
            continue
        present[column] = kept
        values = frame[list(kept)].to_numpy(dtype=np.float64)
        position = list(frame.columns).index(kept[0])
        frame = frame.drop(columns=list(kept))
        frame.insert(
            position,
            column,
            pd.Series(
                [
                    None if missing else row
                    for row, missing in zip(
                        values, np.isnan(values).any(axis=1), strict=True
                    )
                ],
                index=X.index,
                dtype=object,
            ),
        )
    return frame, present


def reading(
    tab: tabularizer.Tabularizer, embedded: Mapping[Hashable, Sequence[str]]
) -> Reading:
    """An unfitted clone of a Tabularizer that reads the columns it is given.

    The first step of a model cut at a stage, which a removal method of
    :mod:`lazy.interp` refits on tables with some columns left out.

    Args:
        tab: The Tabularizer.
        embedded: Columns of items -> the columns of their embeddings,
            ``<column>__<name>``, in order; empty for none.

    Returns:
        The clone, with ``tab``'s parameters, cloned, and ``embedded``.
    """
    params = sklearn_base.clone(tab).get_params(deep=False)
    params["embedded"] = {
        column: tuple(names) for column, names in embedded.items()
    }
    return Reading(**params)


def fitted_reading(
    tab: tabularizer.Tabularizer, columns: Sequence[Hashable]
) -> Reading:
    """A fitted copy that reads some columns of items as embeddings.

    The copy takes tables as :func:`embed` gives them for ``columns``, and
    gives the Tabularizer's own output for them.

    Args:
        tab: A fitted Tabularizer.
        columns: Columns of items of it.

    Returns:
        The copy, which shares the fitted state.

    Raises:
        sklearn.exceptions.NotFittedError: If ``tab`` is not fitted.
    """
    validation.check_is_fitted(tab, "encoders_")
    params = tab.get_params(deep=False)
    embedded = {
        column: tuple(tab.embedding_names_[column]) for column in columns
    }
    copied = Reading(**(params | {"embedded": embedded}))
    copied.__dict__.update(
        {name: value for name, value in vars(tab).items() if name not in params}
    )
    copied.encoders_ = {
        **tab.encoders_,
        **{
            column: _embedding(column, names).fit([])
            for column, names in embedded.items()
        },
    }
    copied.augmentations_ = {
        **tab.augmentations_,
        **{column: [] for column in columns},
    }
    # The embedding read holds the block of statistics.
    copied.statistics_ = {
        column: encoder
        for column, encoder in tab.statistics_.items()
        if column not in embedded
    }
    return copied


def item_positions(tab: tabularizer.Tabularizer) -> list[int]:
    """The input position of each column of items of a fitted Tabularizer.

    Args:
        tab: A fitted Tabularizer.

    Returns:
        Each column of items' position in the table it was fitted on, in
        the order of ``encoders_``.
    """
    return list(tab._positions)  # noqa: SLF001 - the Tabularizer's own record.


def new_encoders(
    tab: tabularizer.Tabularizer,
) -> dict[Hashable, _base.BaseEncoder]:
    """A new, unfitted encoder of each column of items, by its name.

    Args:
        tab: A Tabularizer, fitted or not.

    Returns:
        The encoders, in the order of ``columns``.

    Raises:
        TypeError: As the Tabularizer's fit raises it.
        UnknownNameError: As the Tabularizer's fit raises it.
        ValueError: As the Tabularizer's fit raises it.
    """
    return {
        column: encoder
        for column, (_, encoder) in new_steps(tab, tab.columns).items()
    }


def new_steps(
    tab: tabularizer.Tabularizer, columns: Iterable[Hashable]
) -> dict[Hashable, tuple[list[Any], _base.BaseEncoder]]:
    """New, unfitted augmentations and encoder of some columns of items.

    Args:
        tab: A Tabularizer, fitted or not.
        columns: Names of its ``columns``; others are skipped.

    Returns:
        ``{column: (augmentations, encoder)}``, in the order of
        ``columns`` of the Tabularizer.

    Raises:
        TypeError: As the Tabularizer's fit raises it.
        UnknownNameError: As the Tabularizer's fit raises it.
        ValueError: As the Tabularizer's fit raises it.
    """
    wanted = set(columns)
    return {
        column: tabularizer._steps_of(column, spec, None, 0)  # noqa: SLF001 - the Tabularizer's reading of a spec.
        for column, spec in tab.columns.items()
        if column in wanted
    }


def embed(
    tab: tabularizer.Tabularizer, columns: Sequence[Hashable], X: Any
) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X.
    """A table with some columns of items replaced by their embeddings.

    The table of the stage ``<step>[<column>]`` of :mod:`lazy.interp`.

    Args:
        tab: A fitted Tabularizer, or one that :func:`fit_embed` fitted.
        columns: Columns of items, which its encoders fitted.
        X: A table with the columns of the one given to ``fit``.

    Returns:
        ``X`` as a DataFrame, with each column's embedding, its columns
        named as ``embedding_names_`` names them, where its items were.

    Raises:
        sklearn.exceptions.NotFittedError: If ``tab`` is not fitted.
    """
    validation.check_is_fitted(tab, "encoders_")
    frame = tabularizer._frame(X)  # noqa: SLF001 - as in Reading._fit_table.
    blocks = [
        tab._encoding(  # noqa: SLF001 - the fitted encoders.
            column, frame.iloc[:, _position(frame, column)]
        )
        for column in columns
    ]
    return _spread(tab, frame, columns, blocks)


def fit_embed(
    tab: tabularizer.Tabularizer,
    columns: Sequence[Hashable],
    X: Any,
    y: Any,
) -> pd.DataFrame:  # noqa: GS030 - scikit-learn's X, y.
    """Fits some columns' augmentations and encoders, then embeds them.

    Each item is encoded once. ``tab`` is then fitted for :func:`embed` of
    ``columns`` alone: it has ``encoders_``, ``augmentations_``,
    ``statistics_`` and ``embedding_names_`` of those columns, and nothing
    else.

    Args:
        tab: A Tabularizer, which is fitted in place.
        columns: Columns of items of its ``columns``.
        X: The table, as the Tabularizer's fit takes it.
        y: Its targets, as the Tabularizer's fit takes them, or ``None``.

    Returns:
        The table as :func:`embed` gives it.

    Raises:
        TypeError: As the Tabularizer's fit raises it.
        UnknownNameError: As the Tabularizer's fit raises it.
        ValueError: As the Tabularizer's fit raises it.
    """
    tab._reset()  # noqa: SLF001 - fitted here, as fit would.
    frame = tabularizer._frame(X)  # noqa: SLF001 - as in Reading._fit_table.
    order = list(tab.columns)
    given = [
        (order.index(column), column, tab.columns[column]) for column in columns
    ]
    positions = [_position(frame, column) for column in columns]
    fitted, blocks = tab._fit_items(frame, given, positions, y)  # noqa: SLF001 - as above.
    tab.__dict__.update(fitted)
    return _spread(tab, frame, columns, blocks)


def _spread(
    tab: tabularizer.Tabularizer,
    frame: pd.DataFrame,
    columns: Sequence[Hashable],
    blocks: Sequence[_typing.FloatArray],
) -> pd.DataFrame:
    """A table with each column's embeddings where its items were.

    Args:
        tab: The Tabularizer whose ``embedding_names_`` name them.
        frame: The table.
        columns: Columns of items of it.
        blocks: Their embeddings, in order, of shape (n_rows, width).

    Returns:
        The table, as :func:`embed` gives it.
    """
    for column, block in zip(columns, blocks, strict=True):
        frame = _inputs.spread(
            frame,
            _position(frame, column),
            tab.embedding_names_[column],
            block,
        )
    return frame


def _position(frame: pd.DataFrame, column: Hashable) -> int:
    """The position of a column of a table, as the Tabularizer finds it."""
    return tabularizer._position(frame, column)  # noqa: SLF001 - as above.
