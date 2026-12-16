# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Coercion of the feature tables and targets the estimators accept.

Every estimator takes its features in whatever tabular form the user has,
following scikit-learn's conventions:

* a 2-D NumPy array, or a nested list;
* a NumPy structured array or record array, one field per column;
* a pandas DataFrame;
* an astropy ``Table`` or ``QTable`` (read by duck typing, so astropy is not
  a dependency): quantities give their values;
* any other object with a ``to_pandas()`` method (polars, for example).

They all become one float64 DataFrame. Anything with a ``mask`` -- a NumPy
masked array, an astropy ``MaskedColumn``, an astropy ``Masked`` array or
quantity (a masked ``QTable`` column) -- has its masked entries read as NaN,
in features and targets alike, never as the values underneath. Missing
values are NaN and pass through untouched, for each model to handle in its
own way; infinities are rejected. Column names are kept when the input has
them (all strings), and then enforced at predict time, as
``feature_names_in_`` is in scikit-learn. As in scikit-learn, an array or
list of strings that hold numbers is refused, and so are column names that
mix strings with other types.

Typical usage example:

  frame, named = _inputs.to_frame(table)
  mask = _inputs.categorical_mask("from_dtype", frame, named)
  features = _inputs.numeric_frame(
      frame, named, _inputs.fit_categories(frame, mask)
  )
  target = _inputs.as_target(table["z"])
"""

from collections.abc import Sequence
import numbers
from typing import Any, Literal, NamedTuple, TypeAlias
import warnings

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse
from sklearn import exceptions
from sklearn.utils import validation

from lazy import _typing
from lazy import _warnings

__all__ = [
    "CLASS_LIKE_FRACTION",
    "CLASS_LIKE_VALUES",
    "TASKS",
    "ClassTarget",
    "Task",
    "are_classes",
    "as_target",
    "categorical_mask",
    "check_target",
    "class_values",
    "encode_classes",
    "is_boolean",
    "resolve_task",
    "fit_categories",
    "noise",
    "numeric_frame",
    "spread",
    "to_frame",
]

_COMPLEX = "Complex data not supported"
_NUMERIC_STRINGS = (
    "X is an array or list of strings that hold numbers, which scikit-learn "
    "refuses too: convert it first, for example with X.astype(float)."
)
_MIXED_NAMES = (
    "X has column names of both str and non-str types: {types}. Feature "
    "names must all be strings, as in scikit-learn: convert them, for "
    "example with X.columns = X.columns.astype(str), or drop them."
)
_COLUMN_VECTOR = (
    "A column-vector y was passed when a 1d array was expected. Please "
    "change the shape of y to (n_samples, ), for example using ravel()."
)


def to_frame(features: Any) -> tuple[pd.DataFrame, bool]:
    """Reads any supported feature table as a DataFrame of its own types.

    Args:
        features: The features, shape (n_samples, n_features), in any of the
            forms the module docstring lists.

    Returns:
        A tuple (frame, named) -- the features with a fresh index and their
        columns' types, and whether the column names came from the input.

    Raises:
        TypeError: If the features are a sparse matrix or array, or their
            column names mix strings with other types.
        ValueError: If the table is not two-dimensional, has no columns, has
            a complex column, or is an array or list of strings that hold
            numbers.
    """
    if sparse.issparse(features):
        raise TypeError(
            "sparse X is not supported; pass dense features, e.g. with "
            "OneHotEncoder(sparse_output=False) or "
            "ColumnTransformer(sparse_threshold=0)"
        )
    frame, named = _to_frame(features)
    if frame.shape[1] == 0:
        raise ValueError(
            f"Found array with 0 feature(s) (shape={frame.shape}) while a "
            "minimum of 1 is required."
        )
    if frame.dtypes.map(pd.api.types.is_complex_dtype).any():
        raise ValueError(_COMPLEX)
    return frame, named


def categorical_mask(
    categorical_features: Any, frame: pd.DataFrame, named: bool
) -> npt.NDArray[np.bool_]:
    """Which columns are categorical, as ``categorical_features`` says.

    Args:
        categorical_features: ``"from_dtype"``, for the columns of pandas'
            ``category`` type that are not ordered; ``None``, for none; or
            the columns as names
            (of a table with names), as integer positions, or as a boolean
            mask with one entry per column.
        frame: The features, as :func:`to_frame` returns them.
        named: Whether the column names came from the input.

    Returns:
        One boolean per column, shape (n_features,).

    Raises:
        ValueError: If ``categorical_features`` names a column that the
            table does not have, has a position out of range, or is a mask
            of the wrong length.
        TypeError: If ``categorical_features`` is of none of these forms.
    """
    n_columns = frame.shape[1]
    if categorical_features is None:
        return np.zeros(n_columns, dtype=bool)
    if isinstance(categorical_features, str):
        if categorical_features != "from_dtype":
            raise ValueError(
                "categorical_features must be 'from_dtype', None, or column"
                f" names, positions or a mask; got {categorical_features!r}"
            )
        return np.array(
            [
                isinstance(t, pd.CategoricalDtype) and not t.ordered
                for t in frame.dtypes
            ]
        )
    spec = np.asarray(categorical_features)
    if spec.ndim != 1:
        raise TypeError(
            "categorical_features must be 'from_dtype', None, or a list of"
            " column names, positions or booleans; got"
            f" {categorical_features!r}"
        )
    mask = np.zeros(n_columns, dtype=bool)
    if spec.size == 0:
        return mask
    if spec.dtype == bool:
        if spec.size != n_columns:
            raise ValueError(
                f"categorical_features is a mask of {spec.size} entries, but"
                f" X has {n_columns} columns"
            )
        return spec.copy()
    if spec.dtype.kind in "iu":
        if spec.size and (spec.min() < -n_columns or spec.max() >= n_columns):
            raise ValueError(
                f"categorical_features has positions {spec.tolist()}, but X"
                f" has {n_columns} columns"
            )
        mask[spec] = True
        return mask
    if spec.dtype.kind in "UO" and named:
        missing = [str(name) for name in spec if name not in frame.columns]
        if missing:
            raise ValueError(
                f"categorical_features names {missing}, which are not"
                " columns of X"
            )
        mask[frame.columns.get_indexer(pd.Index(spec))] = True
        return mask
    raise TypeError(
        "categorical_features must be 'from_dtype', None, or column names"
        " (of X with column names), positions or a boolean mask; got"
        f" {categorical_features!r}"
    )


def fit_categories(
    frame: pd.DataFrame, mask: npt.NDArray[np.bool_]
) -> list[pd.Index | None]:
    """The categories of each column read as codes, in the order of its codes.

    A column is read as codes when it is categorical, or when it is of
    pandas' ordered ``category`` type, whose codes are then numbers in the
    order of its categories. A column of pandas' ``category`` type keeps the
    categories it holds, in the order of its type; any other categorical
    column takes its distinct values that are not missing, sorted. Codes are
    therefore 0 to k - 1 for the k categories present, and encoding the
    codes again changes nothing.

    Args:
        frame: The features, as :func:`to_frame` returns them.
        mask: Which columns are categorical, shape (n_features,).

    Returns:
        For each column, its categories, or ``None`` if it is read as it is.

    Raises:
        ValueError: If a categorical column has no value that is not
            missing.
    """
    categories: list[pd.Index | None] = []
    for position, is_categorical in enumerate(mask):
        column = frame.iloc[:, position]
        ordered = getattr(column.dtype, "ordered", False) is True
        if not (is_categorical or ordered):
            categories.append(None)
            continue
        if isinstance(column.dtype, pd.CategoricalDtype):
            found = column.cat.remove_unused_categories().cat.categories
        else:
            try:
                found = pd.Index(column.dropna().unique()).sort_values()
            except TypeError:
                raise ValueError(
                    f"categorical column {frame.columns[position]!r} holds"
                    " values that cannot be ordered, such as text and"
                    " numbers; give it one type, or pandas' category type"
                ) from None
        if found.empty:
            raise ValueError(
                f"categorical column {frame.columns[position]!r} has no value"
                " that is not missing"
            )
        categories.append(found)
    return categories


def numeric_frame(
    frame: pd.DataFrame, named: bool, categories: list[pd.Index | None]
) -> pd.DataFrame:
    """The features as float64, each categorical column as its codes.

    A categorical column holds the position of each value in its
    categories, 0 to n_categories - 1, and NaN for a missing value or one
    that is not among the categories.

    Args:
        frame: The features, as :func:`to_frame` returns them.
        named: Whether the column names came from the input.
        categories: For each column, its categories, or ``None`` if it is
            not categorical (:func:`fit_categories`).

    Returns:
        A float64 DataFrame with a fresh index, named by the input's names
        or ``x0, x1, ...``.

    Raises:
        ValueError: If a column that is not categorical is not numeric, or
            holds an infinity.
    """
    values = None
    if all(found is None for found in categories):
        try:  # One conversion, column-major, as pandas holds a frame.
            values = frame.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError):
            pass  # The loop below names the columns that fail.
    if values is None:
        values = np.empty(frame.shape, dtype=np.float64, order="F")
        problems = []
        for position, found in enumerate(categories):
            column = frame.iloc[:, position]
            if found is not None:
                codes = found.get_indexer(pd.Index(column))
                values[:, position] = np.where(codes < 0, np.nan, codes)
                continue
            try:
                values[:, position] = column.to_numpy(
                    dtype=np.float64, na_value=np.nan
                )
            except (TypeError, ValueError):
                problems.append(
                    f"'{frame.columns[position]}' ({_kind(column)})"
                )
        if problems:
            raise ValueError(
                "every feature column must be numeric or categorical; not"
                f" numeric: {', '.join(problems)}. Mark a column of"
                " categories with .astype('category') or"
                " categorical_features; encode a column of text, images or"
                " time series with lazy.Tabularizer; convert a date to"
                " numbers, such as days since a reference date"
            )
    infinite = np.isinf(values).any(axis=0)
    if infinite.any():
        names = [str(name) for name in frame.columns[infinite]]
        raise ValueError(
            "X holds infinite values (mark missing values with NaN) in "
            f"columns {names}"
        )
    names = list(frame.columns) if named else _default_names(values.shape[1])
    return pd.DataFrame(values, columns=names)


def as_target(target: Any) -> _typing.FloatArray:
    """Converts target values to a flat float64 array; masked become NaN.

    A column vector, shape (n_samples, 1), is flattened with a
    ``DataConversionWarning``, as scikit-learn's regressors do.

    Args:
        target: Target values, shape (n_samples,): an array, list, pandas
            Series, astropy Column or Quantity, or masked array (NumPy's or
            astropy's).

    Returns:
        The values, shape (n_samples,).

    Raises:
        ValueError: If the target is None, a scalar, complex, or has more
            than one column.

    Warns:
        sklearn.exceptions.DataConversionWarning: If the target is a column
            vector.
    """
    if target is None:
        raise ValueError(
            "This estimator requires y to be passed, but the target y is None"
        )
    data, mask = _unmask(target)
    _reject_complex(data)
    values = np.asarray(data, dtype=np.float64)
    if mask is not None:
        values = np.where(mask, np.nan, values)
    if values.ndim == 2 and values.shape[1] == 1:
        _warnings.warn(_COLUMN_VECTOR, exceptions.DataConversionWarning)
    return validation.column_or_1d(values)


def check_target(
    target: Any, n_rows: int, names: tuple[str, str] = ("X", "y")
) -> _typing.FloatArray:
    """Validates target values against the feature rows they label.

    Args:
        target: Target values, shape (n_rows,), in any form
            :func:`as_target` accepts.
        n_rows: The number of feature rows.
        names: What the errors call the features and the target.

    Returns:
        The values as a float64 array, shape (n_rows,).

    Raises:
        ValueError: If the number of values is not ``n_rows``, or a value
            is not finite.
    """
    features, name = names
    values = as_target(target)
    if values.size != n_rows:
        raise ValueError(
            f"{features} has {n_rows} rows but {name} has {values.size} values"
        )
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    return values


Task: TypeAlias = Literal["auto", "regression", "classification"]
"""The values of a model's ``task`` parameter."""

TASKS: tuple[str, ...] = ("auto", "regression", "classification")
"""The accepted values of ``task``."""

_MISSING_CLASSES = (
    "y contains missing classes (None or NaN); every row needs a label"
)

CLASS_LIKE_VALUES = 20
"""The most distinct values an integer target may have to look like classes.

Under ``task="auto"`` such a target stays a regression, with a warning, when
it has at most this many distinct values and at most
:data:`CLASS_LIKE_FRACTION` of its rows.
"""

CLASS_LIKE_FRACTION = 0.05
"""The largest share of the rows an integer target's distinct values may be
to look like classes; see :data:`CLASS_LIKE_VALUES`.
"""

# What pandas infers of objects that are numbers.
_NUMBERS = ("integer", "floating", "mixed-integer-float", "decimal", "empty")


class ClassTarget(NamedTuple):
    """A target read as classes, by :func:`encode_classes`.

    Attributes:
        codes: Each row's class, an integer in [0, n_classes), shape
            (n_rows,).
        classes: The labels, in the order of their codes, shape
            (n_classes,): sorted, or in category order for a pandas
            categorical. Only labels that occur are kept.
        ordered: Whether the target is a pandas categorical with ordered
            categories, an ordinal target.
    """

    codes: _typing.IntArray
    classes: npt.NDArray[Any]
    ordered: bool


def are_classes(y: Any) -> bool:
    """Whether targets are classes: labels that are not numbers.

    One rule serves ``fit`` under ``task="auto"`` and the Tabularizer's
    ``"corr"`` selection.

    Args:
        y: The targets given to ``fit``, not ``None``.

    Returns:
        Whether they are booleans, strings or bytes, a pandas categorical,
        or objects that pandas does not infer as numbers. Integers are
        numbers.
    """
    dtype = _target_dtype(y)
    if not isinstance(dtype, np.dtype):
        return (
            isinstance(dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
        )
    if dtype.kind == "O":
        inferred = pd.api.types.infer_dtype(
            np.asarray(y, dtype=object).ravel(), skipna=True
        )
        return inferred not in _NUMBERS
    # Booleans, strings and bytes.
    return dtype.kind in "bSU"


def resolve_task(
    task: object, y: Any, *, takes_task: bool = True
) -> Literal["regression", "classification"]:
    """The task a fit runs: ``task``, or under ``"auto"`` what ``y`` holds.

    Under ``"auto"``, targets are classes exactly when :func:`are_classes`
    says so, except labels that all parse as finite numbers (strings or
    bytes such as ``"1.5"``), which stay a regression, with a
    :class:`~lazy.LazyWarning`; a pandas categorical is classes, numbers
    or not. A boolean target is two classes, and the model decides
    whether it can read them as such (:func:`is_boolean`). An integer
    target stays a regression, with a :class:`~lazy.LazyWarning` when it
    looks like classes: at most :data:`CLASS_LIKE_VALUES` distinct values,
    which are at most :data:`CLASS_LIKE_FRACTION` of its rows.

    Args:
        task: The model's ``task`` parameter, one of :data:`TASKS`.
        y: The targets given to ``fit``.
        takes_task: Whether the model has a ``task`` parameter, which the
            warnings then advise; without one, they advise a cast of ``y``.

    Returns:
        ``"regression"`` or ``"classification"``.

    Raises:
        ValueError: If ``task`` is not one of :data:`TASKS`.
    """
    if not (isinstance(task, str) and task in TASKS):
        raise ValueError(f"task must be one of {TASKS}: {task=}")
    if task != "auto":
        return "classification" if task == "classification" else "regression"
    if y is None:
        return "regression"  # check_target names the missing target.
    dtype = _target_dtype(y)
    if are_classes(y):
        if (
            isinstance(dtype, pd.CategoricalDtype)
            or is_boolean(y)
            or not _all_numbers(y)
        ):
            return "classification"
        advice = (
            "Pass task='classification' to read them as labels, or "
            "task='regression' to silence this warning."
            if takes_task
            else "Cast y to float to silence this warning."
        )
        _warnings.warn(
            "y holds text that all parses as numbers, so it is read as a "
            f"regression target on those numbers. {advice}",
            _warnings.LazyWarning,
        )
        return "regression"
    if pd.api.types.is_integer_dtype(dtype):
        values = np.asarray(y)
        n_values = np.unique(values[~pd.isna(values)]).size
        if (
            n_values <= CLASS_LIKE_VALUES
            and n_values <= CLASS_LIKE_FRACTION * values.size
        ):
            advice = (
                "Pass task='classification', or use lazy.LazyClassifier, to "
                "read it as classes, or task='regression' to silence this "
                "warning."
                if takes_task
                else "Cast y to float to silence this warning."
            )
            _warnings.warn(
                f"y holds integers with only {n_values} distinct values in "
                f"{values.size} rows, so it may be classes; it is read as a "
                f"regression target. {advice}",
                _warnings.LazyWarning,
            )
    return "regression"


def _all_numbers(y: Any) -> bool:
    """Whether every target parses as a finite number, as a regression's do."""
    with warnings.catch_warnings():
        # A column vector's warning comes from the fit that reads it.
        warnings.simplefilter("ignore", exceptions.DataConversionWarning)
        try:
            values = as_target(y)
        except (TypeError, ValueError):
            return False
    return bool(np.isfinite(values).all())


def is_boolean(y: Any) -> bool:
    """Whether a target holds booleans: a bool dtype, or bools as objects.

    Args:
        y: The targets given to ``fit``.

    Returns:
        True for booleans, missing values aside.
    """
    if y is None:
        return False
    dtype = _target_dtype(y)
    if pd.api.types.is_bool_dtype(dtype):
        return True
    return (
        isinstance(dtype, np.dtype)
        and dtype.kind == "O"
        and pd.api.types.infer_dtype(
            np.asarray(y, dtype=object).ravel(), skipna=True
        )
        == "boolean"
    )


def class_values(
    y: Any, n_rows: int | None = None, *, warn: bool = True
) -> Any:
    """Class labels as one flat array, or a pandas categorical.

    Args:
        y: Labels, shape (n_rows,) or (n_rows, 1): an array, list, pandas
            Series, categorical or one-column DataFrame, or a masked array.
        n_rows: The number of feature rows they label, or None not to check.
        warn: Whether a column vector, shape (n_rows, 1), warns as it does
            for a regression target.

    Returns:
        A pandas Categorical for a categorical, else a 1-D NumPy array of
        the labels, a masked entry as None.

    Raises:
        ValueError: If ``y`` is not 1-D, or is not ``n_rows`` long.
    """
    if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
        y = y.iloc[:, 0]
    if isinstance(y, pd.Series) and isinstance(y.dtype, pd.CategoricalDtype):
        y = y.array
    if not isinstance(y, pd.Categorical):
        data, mask = _unmask(y)
        y = data if mask is None else _masked(data, mask)
        if isinstance(y, pd.Series | pd.Index):
            y = y.to_numpy()
        if y.ndim == 2 and y.shape[1] == 1:
            if warn:
                _warnings.warn(_COLUMN_VECTOR, exceptions.DataConversionWarning)
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError(f"y must have one class per row; shape {y.shape}")
    if n_rows is not None and len(y) != n_rows:
        raise ValueError(f"X has {n_rows} rows but y has {len(y)} values")
    return y


def encode_classes(y: Any, n_rows: int, *, warn: bool = True) -> ClassTarget:
    """Reads targets as classes, each row's as an integer code.

    The codes follow the labels' sorted order, as scikit-learn's do, or
    the categories' order for a pandas categorical. Labels of several
    types (strings and numbers in one object array, say) sort by the name
    of their type first.

    Args:
        y: The labels, shape (n_rows,), in any form :func:`class_values`
            accepts.
        n_rows: The number of feature rows.
        warn: Whether a column vector warns, as in :func:`class_values`.

    Returns:
        The codes, the labels that occur and whether they are ordered.

    Raises:
        ValueError: If there are not ``n_rows`` labels, or one is missing.
    """
    values = class_values(y, n_rows, warn=warn)
    if isinstance(values, pd.Categorical):
        if (values.codes < 0).any():
            raise ValueError(_MISSING_CLASSES)
        present = np.unique(values.codes)
        labels = np.asarray(values.categories)[present]
        codes = np.searchsorted(present, values.codes).astype(np.intp)
        return ClassTarget(codes, labels, bool(values.ordered))
    codes, uniques = pd.factorize(values)
    if (codes < 0).any():
        raise ValueError(_MISSING_CLASSES)
    first = np.asarray(values)[_first_rows(codes, len(uniques))]
    order = np.array(
        sorted(
            range(first.size), key=lambda i: (type(first[i]).__name__, first[i])
        ),
        dtype=np.intp,
    )
    rank = np.empty(order.size, dtype=np.intp)
    rank[order] = np.arange(order.size)
    return ClassTarget(rank[codes], first[order], False)


def label_codes(
    y: Any,
    classes: npt.ArrayLike,
    *,
    n_rows: int | None = None,
    warn: bool = False,
) -> _typing.IntArray:
    """Each label's column in ``classes``.

    Args:
        y: Class labels in any form :func:`class_values` accepts.
        classes: The known classes in column order, shape (n_classes,).
        n_rows: The number of rows expected, or None not to check.
        warn: Whether a column vector warns, as in :func:`class_values`.

    Returns:
        The integer column index of each label, matching the length of ``y``.

    Raises:
        ValueError: If ``y`` does not match ``n_rows`` or names a label not
            in ``classes``.
    """
    known = np.asarray(classes, dtype=object)
    values = class_values(y, n_rows=n_rows, warn=warn)
    array = np.asarray(values, dtype=object)
    codes = pd.Index(known, dtype=object).get_indexer(
        pd.Index(array, dtype=object)
    )
    if (codes < 0).any():
        unknown = list(dict.fromkeys(array[codes < 0]))
        raise ValueError(
            f"labels {unknown} are not among the classes {list(known)}"
        )
    return codes.astype(np.intp)


def _first_rows(codes: _typing.IntArray, n_classes: int) -> _typing.IntArray:
    """The first row of each code, shape (n_classes,)."""
    first = np.full(n_classes, codes.size, dtype=np.intp)
    np.minimum.at(first, codes, np.arange(codes.size))
    return first


def _target_dtype(y: Any) -> Any:
    """The type of a target's values: numpy's, or a pandas extension type."""
    if isinstance(y, pd.DataFrame) and y.shape[1] == 1:
        y = y.iloc[:, 0]
    dtype = getattr(y, "dtype", None)
    if isinstance(dtype, np.dtype | pd.api.extensions.ExtensionDtype):
        return dtype
    return np.asarray(y).dtype


def check_levels(levels: npt.ArrayLike, *, name: str) -> _typing.FloatArray:
    """Validates cumulative probabilities, as a 1-D array.

    Args:
        levels: The probabilities, a scalar or shape (k,).
        name: The argument's name, for the errors.

    Returns:
        The probabilities as float64, shape (k,); ``levels`` is not modified.

    Raises:
        ValueError: If they are not numbers, are not a scalar or 1-D, or one
            is not finite or lies outside [0, 1].
    """
    message = f"{name} must be a scalar or 1-D array within [0, 1]"
    try:
        out = np.atleast_1d(np.asarray(levels, dtype=np.float64))
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if out.ndim != 1 or not np.all((out >= 0.0) & (out <= 1.0)):
        raise ValueError(message)
    return out


def check_coverage(coverage: float, *, name: str) -> float:
    """Validates the probability inside a central interval.

    Args:
        coverage: The probability, in (0, 1).
        name: The argument's name, for the errors.

    Returns:
        ``coverage``, unchanged.

    Raises:
        ValueError: If it does not lie in (0, 1).
    """
    if not 0.0 < coverage < 1.0:
        raise ValueError(f"{name} must lie in (0, 1): {name}={coverage!r}")
    return coverage


def check_row(name: str, row: Any, n_rows: int) -> None:
    """Checks the position of an explained row.

    Args:
        name: The argument, for the error.
        row: Its value.
        n_rows: The number of explained rows.

    Raises:
        ValueError: If ``row`` is not an integer in [0, ``n_rows``).
    """
    if not (
        isinstance(row, numbers.Integral)
        and not isinstance(row, bool)
        and 0 <= int(row) < n_rows
    ):
        raise ValueError(f"{name} must be a row of the {n_rows}: {row=}")


def check_rows(rows: npt.ArrayLike, n: int, *, name: str) -> _typing.IntArray:
    """Validates positions of rows of a table, flattened.

    Args:
        rows: The positions, of any shape; none at all is allowed.
        n: The number of rows of the table.
        name: The argument's name, for the errors.

    Returns:
        The positions as int64, flattened, in their order.

    Raises:
        ValueError: If they are not integers, are out of ``[0, n)``, or
            repeat.
    """
    rows = np.asarray(rows).ravel()
    if not rows.size:
        return rows.astype(np.int64)
    if not np.issubdtype(rows.dtype, np.integer):
        raise ValueError(
            f"{name} must be integer row positions, not {rows.dtype}"
        )
    if rows.min() < 0 or rows.max() >= n:
        raise ValueError(
            f"{name} must be row positions in [0, {n:,}); got "
            f"{rows.min():,} to {rows.max():,}"
        )
    if np.unique(rows).size != rows.size:
        raise ValueError(f"{name} repeats rows; give each row once")
    return rows.astype(np.int64)


def noise(rng: np.random.Generator, index: pd.Index) -> pd.DataFrame:
    """A column of standard normal noise, which stands in for no columns.

    Args:
        rng: The generator to draw from.
        index: The rows' index.

    Returns:
        One column, ``"noise"``, with that index.
    """
    return pd.DataFrame({"noise": rng.standard_normal(len(index))}, index=index)


def spread(
    table: pd.DataFrame,
    position: int,
    names: Sequence[str],
    block: _typing.FloatArray,
) -> pd.DataFrame:
    """A table with one column replaced by a block of columns.

    Args:
        table: The table.
        position: The column's position.
        names: The block's columns' names.
        block: The block's values, shape (n_rows, len(names)).

    Returns:
        The table, the block's columns where the column was.
    """
    columns = pd.DataFrame(block, index=table.index, columns=list(names))
    return pd.concat(
        [table.iloc[:, :position], columns, table.iloc[:, position + 1 :]],
        axis=1,
    )


def _to_frame(features: Any) -> tuple[pd.DataFrame, bool]:
    """Dispatches on the input's form; see :func:`to_frame`."""
    if isinstance(features, pd.DataFrame):
        frame = features.reset_index(drop=True)
        return frame, _all_strings(frame.columns)
    if hasattr(features, "colnames") and hasattr(features, "columns"):
        return _from_astropy(features), True
    if hasattr(features, "to_pandas"):
        frame = features.to_pandas().reset_index(drop=True)
        return frame, _all_strings(frame.columns)
    if isinstance(features, np.ndarray) and features.dtype.names is not None:
        return _from_structured(features), True
    array, mask = _unmask(features)
    if array.dtype.kind in "SU":
        try:
            array.astype(np.float64)
        except ValueError:
            pass  # Text: numeric_frame names the columns that fail.
        else:
            raise ValueError(_NUMERIC_STRINGS)
    if mask is not None:
        _reject_complex(array)
        array = _masked(array, mask)
    if array.ndim == 1:
        raise ValueError(
            f"X must be 2D, got a 1D array of shape {array.shape}. Reshape "
            "your data either using array.reshape(-1, 1) if your data has a "
            "single feature or array.reshape(1, -1) if it contains a single "
            "sample."
        )
    if array.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {array.shape}")
    return pd.DataFrame(array), False


def _reject_complex(array: Any) -> None:
    """Raises before a cast to float would drop an imaginary part."""
    if np.iscomplexobj(array):
        raise ValueError(_COMPLEX)


def _from_astropy(table: Any) -> pd.DataFrame:
    """An astropy Table's columns as floats, masked entries as NaN."""
    columns: dict[str, npt.NDArray[np.float64]] = {}
    for name in table.colnames:
        column = table[name]
        if getattr(column, "ndim", 1) != 1:
            raise ValueError(
                f"column {name!r} is multidimensional; give one column per "
                "feature"
            )
        columns[str(name)] = _column_values(column)
    return pd.DataFrame(columns)


def _from_structured(array: npt.NDArray[Any]) -> pd.DataFrame:
    """A structured or record array's fields as columns."""
    names = array.dtype.names or ()
    columns: dict[str, npt.NDArray[Any]] = {}
    for name in names:
        field = array[name]
        if field.ndim != 1:
            raise ValueError(
                f"field {name!r} is multidimensional; give one field per "
                "feature"
            )
        columns[str(name)] = _column_values(field)
    return pd.DataFrame(columns)


def _column_values(column: Any) -> npt.NDArray[Any]:
    """One column's values, units dropped and masked entries as NaN."""
    values, mask = _unmask(column)
    return values if mask is None else _masked(values, mask)


def _masked(
    values: npt.NDArray[Any], mask: npt.NDArray[np.bool_]
) -> npt.NDArray[Any]:
    """Values with their masked entries missing: NaN, or None for objects.

    Numbers become float64 and anything else, such as text, objects.
    """
    if values.dtype.kind in "biuf":
        filled = values.astype(np.float64)
        filled[mask] = np.nan
        return filled
    filled = values.astype(object)
    filled[mask] = None
    return filled


def _unmask(
    values: Any,
) -> tuple[npt.NDArray[Any], npt.NDArray[np.bool_] | None]:
    """Splits values into their data, units dropped, and their mask.

    Anything with an array-valued ``mask`` attribute counts as masked: a
    NumPy masked array, an astropy ``MaskedColumn``, and an astropy
    ``Masked`` array or quantity, whose ``value`` is itself masked.

    Args:
        values: An array-like of any shape.

    Returns:
        A tuple (data, mask) -- the values underneath as an array, and the
        mask as a boolean array of the same shape, or ``None`` if the
        values carry no mask.
    """
    mask = getattr(values, "mask", None)
    if callable(mask):  # pandas' Series.mask, a method.
        mask = None
    data = getattr(values, "unmasked", values)  # astropy Masked
    data = getattr(data, "value", data)  # astropy Quantity
    if isinstance(data, np.ma.MaskedArray):
        data = data.data
    data = np.asarray(data)
    if mask is None:
        return data, None
    return data, np.broadcast_to(np.asarray(mask, dtype=bool), data.shape)


def _kind(column: pd.Series) -> str:
    """What a column that is not numeric holds, for an error message."""
    if isinstance(column.dtype, pd.CategoricalDtype):
        return "categories, not marked as categorical"
    if pd.api.types.is_datetime64_any_dtype(column) or isinstance(
        column.dtype, pd.PeriodDtype
    ):
        return "dates"
    return "text or objects"


def _all_strings(columns: pd.Index) -> bool:
    """Whether every column name is a string, as scikit-learn requires.

    Raises:
        TypeError: If the names mix strings with other types.
    """
    kinds = {isinstance(name, str) for name in columns}
    if kinds == {True, False}:
        types = sorted({type(name).__name__ for name in columns})
        raise TypeError(_MIXED_NAMES.format(types=types))
    return kinds == {True}


def _default_names(n_columns: int) -> list[str]:
    """The internal column names of an unnamed table: x0, x1, ..."""
    return [f"x{i}" for i in range(n_columns)]
