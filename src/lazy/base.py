# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The estimator protocol every :mod:`lazy` model implements.

The API is scikit-learn's, with one difference: the natural output of these
models is a conditional density of the target, not a number, so
:meth:`BaseDensityRegressor.predict_proba` is the primary method and
:meth:`BaseDensityRegressor.predict` is a documented reduction of it::

    model = LazyModel("tabfm", n_estimators=4)
    model.fit(X_train, y_train)

    pdfs = model.predict_proba(X_test, y_grid)  # (n_test, n_bins) densities
    y_pred = model.predict(X_test, method="mode")  # (n_test,)
    model.score(X_test, y_test)  # negative CDE loss

``y_grid`` is an argument to the *prediction*, not to the constructor.
Nothing about fitting depends on the output binning -- these models place
their internal bins by the distribution of the context targets, and the grid
only enters at the final, exact rebinning step -- so one fitted model can
answer on as many grids as you like without refitting. The constructor still
accepts ``y_grid`` as a per-model default for when every call would pass the
same thing; a grid given at call time wins, and ``None`` at both levels means
the model's native grid (for an estimator that has none, a uniform grid over
the training targets' range).

Everything scikit-learn expects of an estimator holds: parameters are stored
verbatim by ``__init__`` and never validated there, all validation and all
real work happen in ``fit``, fitted attributes carry a trailing underscore,
and ``get_params`` / ``set_params`` / :func:`sklearn.base.clone` work
unmodified.

A subclass implements :meth:`_fit` and :meth:`_predict_pdf` and nothing else.
Both receive a :class:`pandas.DataFrame` with the columns ``fit`` was given,
and ``_predict_pdf`` is handed the :class:`~lazy.grid.Grid` to answer
on; the base class takes care of validation, grid resolution and
normalization.

A target of classes (``task``, :func:`lazy._inputs.resolve_task`) goes to
:meth:`_fit_classes` instead, with each row's class as a code, and a
subclass that classifies also implements :meth:`_predict_class_proba`; a
boolean target on a model that does not is still a regression on 0 and 1. The
base class keeps the labels: ``classes_``, the codes' order, label every
answer, so ``predict`` returns labels and ``predict_proba`` the
probability of each class, as scikit-learn's classifiers do.

Note on "fitting" an in-context model: none of the backends updates any
weights. ``fit`` stores the labeled rows that become the model's *context*,
and the cost of a prediction scales with how many there are. That is an
implementation detail of the backends, not of this interface -- a classical
estimator can implement the same protocol.
"""

from __future__ import annotations

import abc
from collections.abc import Iterator, Sequence
import numbers
from typing import Any, ClassVar, Literal, NamedTuple, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sklearn_base
from sklearn.utils import metadata_routing
from sklearn.utils import validation

from lazy import _calibration
from lazy import _inputs
from lazy import _typing
from lazy import _warnings
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics

__all__ = [
    "DEFAULT_COVERAGE",
    "DEFAULT_N_BINS",
    "DEFAULT_PADDING",
    "POINT_ESTIMATORS",
    "BaseDensityRegressor",
    "default_grid",
]

DEFAULT_N_BINS = 200
"""Bins of the default grid of a model without a native grid."""

DEFAULT_COVERAGE = 0.95
"""The probability that :meth:`BaseDensityRegressor.predict_interval` and
:meth:`BaseDensityRegressor.predict_set` hold by default."""

DEFAULT_PADDING = 0.05
"""How far that grid extends past the training targets, as a fraction of their
range on each side.
"""

POINT_ESTIMATORS = metrics.POINT_ESTIMATORS
"""Reductions of a density to a single value.

The ``method`` argument of :meth:`BaseDensityRegressor.predict` accepts these.
``mode`` and ``peak_mean`` are the DC1 ``z_PEAK`` and ``z_WEIGHT`` definitions
(see :mod:`lazy.metrics`).
"""

# What the public methods accept as features: any table lazy._inputs reads
# (arrays, structured arrays, DataFrames, astropy Tables, to_pandas()
# objects). Tables from optional packages have no common type, hence Any.
_Features: TypeAlias = Any


class RowScores(NamedTuple):
    """Each row's scores of a model's densities, as ``_row_scores`` gives.

    Package-internal, so not in ``__all__``. Arrays have shape (n_samples,).

    Attributes:
        y: The checked true targets.
        point: The point estimates, or ``None`` if none was asked for.
        pit: The PIT values.
        terms: Each named score's terms, by name, lower is better.
    """

    y: _typing.FloatArray
    point: _typing.FloatArray | None
    pit: _typing.FloatArray
    terms: dict[str, _typing.FloatArray]


_ISSUE = "https://github.com/biprateep/lazy-tfm/issues/695"
"""Where native classification is planned, for the errors of what is not
there yet."""

_NO_GRID = "a classifier answers on its classes, not on a grid: {}"
"""The error of a grid passed to a classifier."""

# predict, score and evaluate reduce each row's density as they go, a block
# of rows at a time, so that no more than about this many bytes of float64
# densities exist at once: all of DC1 on a 5,000-bin native grid would
# otherwise be one 15.6 GB array.
_BLOCK_BYTES = 256 * 2**20


class BaseDensityRegressor(
    sklearn_base.RegressorMixin, sklearn_base.BaseEstimator, abc.ABC
):
    """A regressor that predicts conditional densities, with a scikit-learn API.

    Subclasses must accept a ``y_grid`` parameter and pass it through
    unchanged; see the module docstring. Lazy's models also take
    ``categorical_features``; a subclass without it reads pandas'
    ``category`` columns as categorical.

    Attributes:
        backend: The registered backend name (a key of
            :data:`lazy.ESTIMATORS`), set as a class attribute by each
            backend; ``None`` on a subclass that is not one.
        y_grid: The default output grid as passed to the constructor: a
            :class:`~lazy.grid.Grid`, bin centers, or ``None``.
        grid_: The resolved default output grid, set by :meth:`fit`.
        is_fitted_: ``True`` once :meth:`fit` has run.
        categorical_features: Which columns are categorical:
            ``"from_dtype"`` (the default), for the columns of pandas'
            ``category`` type that are not ordered; ``None``, for none; or
            column names, positions or a boolean mask. A categorical column
            reaches the model as the codes 0 to n_categories - 1 of its
            categories, with NaN for a missing value or a category that
            ``fit`` did not see. A column of pandas' ordered ``category``
            type that is not marked reaches it as the same codes, read as
            numbers in the order of its categories. Integer or boolean
            columns stay numeric unless marked.
        is_categorical_: Which columns are categorical, a boolean array of
            shape (``n_features_in_``,).
        categories_: Each column's categories, in the order of its codes,
            for a column read as codes, or ``None`` for one read as it is.
        n_features_in_: Number of feature columns seen by :meth:`fit`.
        feature_names_in_: Their names, an object array of shape
            (``n_features_in_``,).
        task: What the model predicts: ``"auto"`` (the default), from the
            target as :func:`lazy._inputs.resolve_task` reads it,
            ``"regression"`` or ``"classification"``. A subclass without
            the parameter takes ``"auto"``.
        task_: The task ``fit`` ran, ``"regression"`` or
            ``"classification"``.
        classes_: The labels ``fit`` saw, in the order of the columns of
            :meth:`predict_proba`: sorted, or in category order for a
            pandas categorical. Classification only.
        n_classes_: Their number. Classification only.
        ordered_: Whether they are ordinal, from a pandas categorical with
            ordered categories. Classification only.
        context_prior_: Empirical class frequencies in the training context,
            shape ``(n_classes_,)``. Classification only.
        class_prior_weights_: Per-class prior reweighting factors applied
            at prediction time, shape ``(n_classes_,)``, or ``None``.
            Classification only.
    """

    backend: str | None = None

    # Whether fit and the predict methods hand _fit and _predict_* the
    # features as float64, categorical columns as their codes. A model
    # whose members check their own features sets it False, and gets them
    # as to_frame reads them, so that items (images, text) reach a member
    # that encodes them.
    _numeric_features: ClassVar[bool] = True

    # ``y_grid`` is a call-time option, not per-sample metadata, so
    # scikit-learn's metadata routing never passes it on: a router would
    # split a grid as long as the data between folds.
    __metadata_request__predict: ClassVar[dict[str, str]] = {
        "y_grid": metadata_routing.UNUSED
    }
    __metadata_request__predict_proba: ClassVar[dict[str, str]] = {
        "y_grid": metadata_routing.UNUSED
    }
    __metadata_request__score: ClassVar[dict[str, str]] = {
        "y_grid": metadata_routing.UNUSED,
        "unseen": metadata_routing.UNUSED,
    }

    # Set by each subclass's __init__, which scikit-learn requires to store
    # its parameters verbatim; declared here for the type checker only.
    y_grid: grid_lib.GridLike

    def __sklearn_tags__(self) -> sklearn_base.Tags:
        """scikit-learn's tags: a regressor that accepts NaN features.

        Returns:
            A regressor's tags (which require a target), with ``allow_nan``.
        """
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags

    # -- to be provided by subclasses --------------------------------------

    @abc.abstractmethod
    def _fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        """Stores or fits whatever the backend needs; sets ``*_`` attributes.

        Args:
            X: Validated features, shape (n_samples, n_features).
            y: Finite target values, shape (n_samples,).
        """

    @abc.abstractmethod
    def _predict_pdf(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        """Returns un-normalized densities on ``grid``, one row per row of X.

        Args:
            X: Validated features, with the columns ``fit`` saw, shape
                (n_samples, n_features).
            grid: The grid to answer on.

        Returns:
            Non-negative densities at the bin centers, shape
            (n_samples, grid.n_bins).
        """

    def _fit_classes(self, X: pd.DataFrame, y: _typing.IntArray) -> None:
        """Fits on a target of classes; sets ``*_`` attributes.

        ``classes_``, ``n_classes_`` and ``ordered_`` are set before it
        runs. A subclass that classifies overrides it, and
        :meth:`_predict_class_proba`.

        Args:
            X: Validated features, shape (n_samples, n_features).
            y: Each row's class, a code in [0, ``n_classes_``), shape
                (n_samples,).

        Raises:
            NotImplementedError: Unless the subclass classifies.
        """
        del X, y  # Unused: see the error.
        raise NotImplementedError(
            f"{type(self).__name__} does not classify yet; native "
            f"classification is being added ({_ISSUE})"
        )

    def _predict_class_proba(self, X: pd.DataFrame) -> _typing.FloatArray:
        """Returns each row's probability of each class.

        Called only after :meth:`_fit_classes`, with two classes or more.

        Args:
            X: Validated features, shape (n_samples, n_features).

        Returns:
            Non-negative probabilities, each row with a positive sum, in
            the order of the codes, shape (n_samples, ``n_classes_``).
        """
        del X  # Unused: a subclass that classifies implements this.
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _predict_class_proba"
        )

    def _predict_distribution(
        self, X: pd.DataFrame
    ) -> distributions.Distribution:
        """Returns the native distributions of validated features.

        This default serves estimators that only produce densities on a
        grid: it tabulates them on the default grid as a histogram. Models
        with a native output override it.

        Args:
            X: Validated features, shape (n_samples, n_features).
        """
        grid = self.grid_
        density = grid.normalize(self._predict_pdf(X, grid))
        return distributions.HistogramDistribution(
            grid.edges, density * grid.widths
        )

    def _default_grid(self) -> grid_lib.Grid:
        """The grid to answer on when none is given; called after ``_fit``.

        The constructor's ``y_grid`` (``"native"`` meaning the model's own),
        else :data:`DEFAULT_N_BINS` bins over the training targets' range,
        widened by :data:`DEFAULT_PADDING` of it on each side. Models with a
        native grid override this to make it their default.
        """
        if isinstance(self.y_grid, str) and self.y_grid == grid_lib.NATIVE:
            return self.native_grid
        if self.y_grid is not None:
            return grid_lib.as_grid(self.y_grid)
        return default_grid(*self.y_range_)

    @property
    def native_grid(self) -> grid_lib.Grid:
        """The model's own output grid, available after ``fit``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted
                yet.
            AttributeError: If this estimator has no native grid.
        """
        validation.check_is_fitted(
            self,
            msg=(
                f"This {type(self).__name__} instance is not fitted yet, so "
                "it has no native grid; call 'fit' first"
            ),
        )
        native = getattr(self, "native_grid_", None)
        if native is None:
            raise AttributeError(
                f"{type(self).__name__} has no native grid; pass a grid"
            )
        return native

    # -- the public API ----------------------------------------------------

    def fit(self, X: _Features, y: npt.ArrayLike) -> BaseDensityRegressor:  # noqa: GS030 - scikit-learn's X, y.
        """Fits on labeled rows.

        A fit either succeeds or leaves the estimator unfitted: every fitted
        attribute of an earlier fit is dropped before this one starts, the
        inputs are validated in full before anything is recorded, and a fit
        that raises drops whatever it had set.

        Args:
            X: Features, shape (n_samples, n_features): a NumPy array, a
                structured or record array, a pandas DataFrame, an astropy
                Table, or anything with ``to_pandas()``. Missing values are
                NaN. Column names, when the input has them, are remembered
                and enforced at predict time. Categorical columns are those
                ``categorical_features`` names.
            y: Target values, shape (n_samples,), with n_samples >= 1:
                finite numbers for a regression, labels for a
                classification (``task``).

        Returns:
            The fitted estimator itself.

        Raises:
            ImportError: If the backend's package is not installed.
            ValueError: If a column is neither numeric nor categorical, a
                categorical column has no value, ``categorical_features``
                names a column that ``X`` does not have, ``task`` is not a
                task, or a label is missing.
            TypeError: If ``categorical_features`` is of no accepted form.
            NotImplementedError: If the target is classes and the model
                does not classify.

        Warns:
            FutureWarning: If ``task="auto"`` meets a boolean target: a
                model that classifies reads it as two classes, which lazy
                0.7 read as numbers; any other still reads it as numbers,
                until it classifies.
            LazyWarning: If ``task="auto"`` reads integers that look like
                classes as numbers.
        """
        self._clear_fitted()
        frame, named = _inputs.to_frame(X)
        self._check_not_empty(frame)
        requested = self._requested_task()
        task = _inputs.resolve_task(requested, y, takes_task=self._takes_task())
        if requested == "auto" and _inputs.is_boolean(y):
            task = self._boolean_task()
        target: _inputs.ClassTarget | None = None
        values: _typing.FloatArray | None = None
        if task == "classification":
            target = _inputs.encode_classes(y, len(frame))
        else:
            values = _inputs.check_target(y, len(frame))
        is_categorical = _inputs.categorical_mask(
            getattr(self, "categorical_features", "from_dtype"), frame, named
        )
        categories = _inputs.fit_categories(frame, is_categorical)
        X = (
            _inputs.numeric_frame(frame, named, categories)
            if self._numeric_features
            else frame
        )
        try:
            self.is_categorical_ = is_categorical
            self.categories_ = categories
            self.n_features_in_ = int(X.shape[1])
            if named:
                self.feature_names_in_ = np.asarray(X.columns, dtype=object)
            self.task_ = task
            if target is not None:
                self.classes_ = target.classes
                self.n_classes_ = int(target.classes.size)
                self.ordered_ = target.ordered
                counts = np.bincount(target.codes, minlength=self.n_classes_)
                context_prior = np.asarray(
                    counts / counts.sum(), dtype=np.float64
                )
                self.context_prior_ = context_prior
                prior = getattr(self, "class_prior", "context")
                _calibration.check_class_prior_spec(prior)
                self.class_prior_weights_ = (
                    None
                    if _calibration.is_context_prior(prior)
                    else _calibration.prior_weights(
                        context_prior, prior, self.classes_
                    )
                )
                self._fit_classes(X, target.codes)
            elif values is not None:
                self.y_range_ = (float(np.min(values)), float(np.max(values)))
                self._fit(X, values)
                # After _fit: a model's native grid is known only once it
                # has seen its context.
                self.grid_ = self._default_grid()
        except BaseException:
            self._clear_fitted()
            raise
        self.is_fitted_ = True
        return self

    def predict_proba(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Conditional densities ``p(z | x)`` on ``y_grid``.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).
            y_grid: A :class:`~lazy.grid.Grid`, an array of at least two
                evenly spaced, increasing bin centers, ``"native"`` for the
                model's own grid, or ``None`` for this model's default.

        Returns:
            Densities, shape (n_samples, n_bins). These are **densities**,
            normalized by the grid's convention (the trapezoid rule over the
            bin centers, or ``sum(p * widths) == 1`` on a histogram grid),
            which is how every metric in :mod:`lazy.metrics` integrates
            them. Multiply by ``grid.widths`` for per-bin probability masses.
            Probability outside the grid is dropped before normalizing. For
            a model with a native distribution (every registered backend)
            this is ``predict_distribution(X).on_grid(grid)``.

            A classifier (``task_ == "classification"``) gives instead each
            row's probability of each class, in the order of ``classes_``,
            shape (n_samples, ``n_classes_``), as scikit-learn's
            classifiers do; it takes no ``y_grid``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows, or a classifier is given a
                ``y_grid``.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._refuse_grid(y_grid)
            return self._checked_class_proba(self._check_features(X))
        grid = self._resolve_grid(y_grid)
        return self._densities(self._check_features(X), grid)

    def predict_log_proba(self, X: _Features) -> _typing.FloatArray:  # noqa: GS030 - scikit-learn's X, y.
        """The log of each row's probability of each class; classifiers only.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).

        Returns:
            ``log(predict_proba(X))``, ``-inf`` for a class of probability
            0, shape (n_samples, ``n_classes_``).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a regressor.
            ValueError: If ``X`` has no rows.
        """
        validation.check_is_fitted(self)
        self._require_classes("predict_log_proba", "predict_proba")
        probabilities = self._checked_class_proba(self._check_features(X))
        with np.errstate(divide="ignore"):
            return np.log(probabilities)

    def predict_set(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, coverage: float = DEFAULT_COVERAGE
    ) -> _typing.BoolArray:
        """Each row's smallest set of classes holding ``coverage``.

        The class counterpart of :meth:`predict_interval`: the classes are
        taken from the most probable down until their probability reaches
        ``coverage``, as
        :meth:`~lazy.distributions.CategoricalDistribution.credible_set`
        takes them. ``classes_[mask]`` lists a row's set.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).
            coverage: The probability each set holds, in (0, 1).

        Returns:
            Whether each class is in each row's set, in the order of
            ``classes_``, shape (n_samples, ``n_classes_``).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a regressor.
            ValueError: If ``X`` has no rows, or ``coverage`` is not in
                (0, 1).
        """
        validation.check_is_fitted(self)
        self._require_classes("predict_set", "predict_interval")
        _inputs.check_coverage(coverage, name="coverage")
        return self._class_distribution(X).credible_set(coverage)

    def predict_distribution(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features
    ) -> distributions.Distribution | distributions.CategoricalDistribution:
        """The model's native per-row distributions, on no grid at all.

        A bar-distribution model answers with a
        :class:`~lazy.distributions.HistogramDistribution` over its own
        buckets, a quantile model with a
        :class:`~lazy.distributions.QuantileDistribution`, bagged or dithered
        members with a :class:`~lazy.distributions.MixtureDistribution`. Each
        gives exact ``pdf``, ``cdf``, ``ppf``, ``rvs``, moments and
        ``to_qp()``. A classifier answers with a
        :class:`~lazy.distributions.CategoricalDistribution` over
        ``classes_``.

        Every row's distribution is held at once, ``8 * n_buckets`` bytes per
        row for a bar distribution. :meth:`predict_quantiles`,
        :meth:`predict_interval` and :meth:`predict_pit` hold one of the
        model's chunks of rows at a time instead.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).

        Returns:
            One distribution per row of ``X``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            return self._class_distribution(X)
        return self._predict_distribution(self._check_features(X))

    def predict_quantiles(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        quantiles: npt.ArrayLike = (0.16, 0.5, 0.84),
    ) -> npt.NDArray[Any]:
        """Quantiles of each row's distribution, exactly.

        Computed on the native distribution (:meth:`predict_distribution`),
        never on a grid, so they carry the model's full resolution.
        An ordinal classifier (ordered pandas categories) returns the
        discrete quantiles as labels of ``classes_``; nominal classes raise
        ``TypeError``.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).
            quantiles: Cumulative probabilities within [0, 1], a scalar or
                shape (k,).

        Returns:
            The value or label at each level, shape (n_samples, k).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier on nominal classes.
            ValueError: If ``X`` has no rows, or ``quantiles`` is not a
                scalar or 1-D array within [0, 1]; the model has not run.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._require_ordered("predict_quantiles")
            quantiles = _inputs.check_levels(quantiles, name="quantiles")
            return self._class_distribution(X).ppf(quantiles)
        quantiles = _inputs.check_levels(quantiles, name="quantiles")
        return np.concatenate(
            [
                dist.ppf(quantiles)
                for dist in self._distribution_chunks(self._check_features(X))
            ]
        )

    def predict_interval(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, coverage: float = 0.95
    ) -> npt.NDArray[Any]:
        """The central interval holding ``coverage`` of each row's probability.

        The bounds are the quantiles at ``(1 - coverage) / 2`` and
        ``(1 + coverage) / 2``, computed exactly, as in
        :meth:`predict_quantiles`. An ordinal classifier returns class
        labels; nominal classes raise ``TypeError`` (use :meth:`predict_set`).

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).
            coverage: The probability inside the interval, in (0, 1); 0.95
                gives the 2.5th and 97.5th percentiles.

        Returns:
            The lower and upper bounds, shape (n_samples, 2).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier on nominal classes.
            ValueError: If ``X`` has no rows, or ``coverage`` is not in
                (0, 1).
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._require_ordered("predict_interval")
            _inputs.check_coverage(coverage, name="coverage")
            return self._class_distribution(X).interval(coverage)
        _inputs.check_coverage(coverage, name="coverage")
        return np.concatenate(
            [
                dist.interval(coverage)
                for dist in self._distribution_chunks(self._check_features(X))
            ]
        )

    def predict_pit(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        *,
        random_state: int | np.random.Generator | None = 0,
    ) -> _typing.FloatArray:
        """Each row's probability integral transform (PIT), exactly.

        The PIT of a row is its predicted CDF at its own target value,
        ``F_i(y_i)``. Computed on the native distribution
        (:meth:`predict_distribution`), never on a grid, as in
        :meth:`predict_quantiles`; the PIT values of a well-calibrated
        model are uniform on [0, 1] (:func:`lazy.metrics.pit_statistics`).
        An ordinal classifier returns the randomized discrete PIT
        (Brockwell 2007) seeded by ``random_state``.

        Args:
            X: Features with the columns ``fit`` saw, shape
                (n_samples, n_features).
            y: Finite target values or ordinal class labels, one per row
                of ``X``, shape (n_samples,).
            random_state: Seed or NumPy generator for the randomized
                discrete PIT on ordinal classes; unused for regression.

        Returns:
            The PIT values, within [0, 1], shape (n_samples,).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier on nominal classes.
            ValueError: If ``X`` has no rows, or ``y`` holds labels outside
                ``classes_``.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._require_ordered("predict_pit")
            X = self._check_features(X)
            return self._categorical(X).pit(y, random_state=random_state)
        X = self._check_features(X)
        y = _inputs.check_target(y, len(X))
        pits, start = [], 0
        for dist in self._distribution_chunks(X):
            pits.append(dist.pit(y[start : start + len(dist)]))
            start += len(dist)
        return np.concatenate(pits)

    def predict_pdf(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Alias of :meth:`predict_proba`, for when "pdf" reads better.

        Args:
            X: Features, shape (n_samples, n_features).
            y_grid: The grid to evaluate on; ``None`` for this model's
                default.

        Returns:
            Normalized densities, shape (n_samples, n_bins).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier.
            ValueError: If ``X`` has no rows.
        """
        validation.check_is_fitted(self)
        self._require_numbers("predict_pdf")
        return self.predict_proba(X, y_grid)

    def predict_cdf(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Each row's cumulative distribution at ``y_grid`` or ``classes_``.

        Computed on the native distribution (:meth:`predict_distribution`),
        never on a grid, as in :meth:`predict_quantiles`: column ``j`` of
        row ``i`` is ``F_i(y_grid.centers[j])``. It includes the probability
        below the grid, which :meth:`predict_proba` drops, so column 0
        need not be zero, nor the last column one. A model that predicts
        only densities answers from its default grid's histogram, so
        ``y_grid`` sets where the CDF is read, not its resolution.
        An ordinal classifier returns the cumulative class probabilities
        ``P(Y <= c_j | X)`` across ``classes_``, taking no ``y_grid``.

        Args:
            X: Features, shape (n_samples, n_features).
            y_grid: The grid whose bin centers to evaluate at; ``None`` for
                this model's default. An ordinal classifier takes none.

        Returns:
            The cumulative probabilities within [0, 1], shape
            (n_samples, n_bins) or (n_samples, ``n_classes_``).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier on nominal classes.
            ValueError: If ``X`` has no rows, or an ordinal classifier is
                given a ``y_grid``.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._require_ordered("predict_cdf")
            self._refuse_grid(y_grid)
            return self._class_distribution(X).cdf(self.classes_)
        centers = self._resolve_grid(y_grid).centers
        return np.concatenate(
            [
                dist.cdf(centers)
                for dist in self._distribution_chunks(self._check_features(X))
            ]
        )

    def predict(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        method: str = _warnings.POINT_DEFAULT,
        y_grid: grid_lib.GridLike = None,
    ) -> npt.NDArray[Any]:
        """One value per row, reducing each density by ``method``.

        The four definitions disagree exactly when a PDF is multimodal,
        which is the interesting case: ``mean`` lands between two peaks,
        where there is no probability at all, while ``mode`` and
        ``peak_mean`` pick one. If you want several, call
        :meth:`predict_proba` once and pass the result to
        :func:`lazy.metrics.grid_point_estimates` rather than re-running the
        model per definition.

        Rows are predicted and reduced a block at a time, so the densities
        of all of ``X`` never exist at once, whatever the grid.

        Args:
            X: Features, shape (n_samples, n_features).
            method: One of :data:`POINT_ESTIMATORS`: ``"mode"`` (the peak,
                DC1's ``z_PEAK``), ``"peak_mean"`` (DC1's main-peak weighted
                mean), ``"mean"`` or ``"median"``. The default is
                ``"mode"`` until lazy 0.8.0, which changes it to
                ``"median"``; leaving it out warns.
            y_grid: The grid to evaluate on; ``None`` for this model's
                default.

        Returns:
            Point estimates, shape (n_samples,). A classifier gives each
            row's most probable class (the first of a tie) under
            ``method="mode"``, or the median class under ``method="median"``
            for ordinal classes; it emits no default-change warning and takes
            no ``y_grid``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            resolved = self._check_class_method(method, allow_median=True)
            self._refuse_grid(y_grid)
            dist = self._class_distribution(X)
            return dist.median() if resolved == "median" else dist.mode()
        method = _check_method(
            _warnings.resolve_default(method, "method", "median")
        )
        grid = self._resolve_grid(y_grid)
        X = self._check_features(X)
        return np.concatenate(
            [
                metrics.grid_point_estimate(grid, density, method)
                for _, density in self._density_blocks(X, grid)
            ]
        )

    def score(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        y_grid: grid_lib.GridLike = None,
        *,
        unseen: metrics.Unseen = "raise",
    ) -> float:
        """Negative conditional-density-estimate loss -- higher is better.

        Negated so the scikit-learn convention (greater ``score`` is a better
        model) holds, which is what ``GridSearchCV`` and friends assume.
        Rows are predicted and scored a block at a time, as in
        :meth:`predict`. A classifier is scored by the CDE loss of its
        class probabilities, :func:`lazy.metrics.class_cde_loss` (the
        Brier score minus 1), so that it scores on the basis a regressor
        does.

        Args:
            X: Features, shape (n_samples, n_features).
            y: Finite true target values, or a classifier's labels, shape
                (n_samples,).
            y_grid: The grid to evaluate on; ``None`` for this model's
                default. A classifier takes none.
            unseen: What a classifier does with a label outside
                ``classes_``: ``"raise"``, or ``"floor"`` to score it as a
                class of probability 0, with a warning.

        Returns:
            Minus :func:`lazy.metrics.cde_loss`, or for a classifier minus
            :func:`lazy.metrics.class_cde_loss`.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows, or a classifier is given a
                ``y_grid`` or, under ``unseen="raise"``, a label outside
                ``classes_``.
        """
        rows = self._row_scores(X, y, y_grid, ("cde_loss",), unseen=unseen)
        return metrics._negated_mean(rows.terms["cde_loss"])  # noqa: SLF001 - the metric registry.

    def evaluate(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        method: str = _warnings.POINT_DEFAULT,
        y_grid: grid_lib.GridLike = None,
        *,
        scale: metrics.Scale = "none",
        unseen: metrics.Unseen = "raise",
    ) -> pd.DataFrame:
        """Scores predictions for ``X`` with the full diagnostic metric set.

        A convenience wrapper over :func:`lazy.metrics.summarize`; that
        function is the general-purpose entry point, taking PDFs you already
        have. Rows are predicted and scored a block at a time, as in
        :meth:`predict`, with the same table as a result.

        Args:
            X: Features, shape (n_samples, n_features).
            y: Finite true target values, shape (n_samples,).
            method: The point estimate to score, one of
                :data:`POINT_ESTIMATORS`. The default is ``"mode"`` until
                lazy 0.8.0, which changes it to ``"median"``; leaving it
                out warns.
            y_grid: The grid to evaluate on; ``None`` for this model's
                default.
            scale: How the point metrics (bias, scatter, outlier rates)
                scale residuals. ``"none"``, the default, scores the plain
                ``prediction - y``, in the target's units, outlier
                thresholds included; ``"1+y"`` divides it by ``1 + y``, the
                photometric-redshift convention, which DC1's numbers need.
                See :func:`lazy.metrics.point_metrics`.
            unseen: What a classifier does with a label outside
                ``classes_``, as in :meth:`score`.

        Returns:
            A one-row table labeled with :attr:`name_`; its ``scale``
            column records the choice. A classifier gives instead the table
            of :func:`lazy.metrics.summarize_classes`; it takes only
            ``method="mode"``, ``scale="none"`` and no ``y_grid``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            self._check_class_method(method)
            self._refuse_grid(y_grid)
            if scale != "none":
                raise ValueError(
                    "scale scales the residuals of a regression; a "
                    f"classifier has none: {scale=}"
                )
            X = self._check_features(X)
            return metrics.summarize_classes(
                y,
                self._checked_class_proba(X),
                self.classes_,
                ordered=self.ordered_,
                label=self.name_,
                unseen=unseen,
            )
        method = _check_method(
            _warnings.resolve_default(method, "method", "median")
        )
        if scale not in metrics.SCALES:
            raise ValueError(f"scale must be one of {metrics.SCALES}: {scale=}")
        rows = self._row_scores(X, y, y_grid, metrics.DENSITY_SCORES, method)
        assert rows.point is not None
        return metrics.summarize_scores(
            rows.y,
            rows.point,
            rows.terms["cde_loss"],
            rows.pit,
            point=method,
            label=self.name_,
            scale=scale,
            crps_terms=rows.terms["crps"],
            nll_terms=rows.terms["nll"],
        )

    # -- helpers -----------------------------------------------------------

    def _row_scores(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        y_grid: grid_lib.GridLike,
        names: Sequence[str],
        method: str | None = None,
        *,
        unseen: metrics.Unseen = "raise",
    ) -> RowScores:
        """Each row's terms of the named scores, a block of rows at a time.

        :meth:`score`, :meth:`evaluate` and
        :func:`lazy.metrics.density_scorer` all score through this. A
        classifier gives each name's class counterpart
        (:data:`lazy.metrics.CLASS_COUNTERPARTS`) under the name, the
        codes of the labels as ``y`` and NaN as ``pit``.

        Args:
            X: Features, shape (n_samples, n_features).
            y: Finite true target values, shape (n_samples,).
            y_grid: The grid to score on; ``None`` for this model's default.
            names: Names of scores, as :data:`lazy.metrics.DENSITY_SCORES`
                lists them.
            method: A checked point estimate to add, or ``None``.
            unseen: What a classifier does with a label outside
                ``classes_``, as in :meth:`score`.

        Returns:
            The rows' scores; ``point`` is ``None`` without ``method``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            ValueError: If ``X`` has no rows.
        """
        validation.check_is_fitted(self)
        if self._classifies():
            return self._class_row_scores(X, y, y_grid, names, unseen)
        grid = self._resolve_grid(y_grid)
        X = self._check_features(X)
        y = _inputs.check_target(y, len(X))
        pits, terms, points = [], [], []
        for rows, density in self._density_blocks(X, grid):
            pit, block = metrics._row_terms(y[rows], grid, density, names)  # noqa: SLF001 - the metric registry.
            pits.append(pit)
            terms.append(block)
            if method is not None:
                points.append(
                    metrics.grid_point_estimate(grid, density, method)
                )
        return RowScores(
            y=y,
            point=np.concatenate(points) if points else None,
            pit=np.concatenate(pits),
            terms={
                name: np.concatenate([block[name] for block in terms])
                for name in names
            },
        )

    def _class_row_scores(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        y_grid: grid_lib.GridLike,
        names: Sequence[str],
        unseen: metrics.Unseen,
    ) -> RowScores:
        """:meth:`_row_scores` of a classifier, by each name's counterpart.

        Raises:
            ValueError: If ``y_grid`` is given, a name has no class
                counterpart for these classes, or a label is outside
                ``classes_`` under ``unseen="raise"``.
        """
        self._refuse_grid(y_grid)
        counterparts = [metrics.CLASS_COUNTERPARTS[name] for name in names]
        if "rps" in counterparts and not self.ordered_:
            raise ValueError(
                "the CRPS of classes is the RPS, which needs ordered classes;"
                " these are nominal"
            )
        X = self._check_features(X)
        probabilities = self._checked_class_proba(X)
        codes, _ = metrics._class_rows(  # noqa: SLF001 - the class scores.
            y, probabilities, self.classes_, unseen
        )
        terms = metrics._class_terms(probabilities, codes, counterparts)  # noqa: SLF001 - the class scores.
        return RowScores(
            y=codes.astype(np.float64),
            point=None,
            pit=np.full(len(codes), np.nan),
            terms={
                name: terms[counterpart]
                for name, counterpart in zip(names, counterparts, strict=True)
            },
        )

    def _has_class_head(self) -> bool:
        """Whether this model classifies, as :meth:`_fit_classes` does."""
        fit_classes = type(self)._fit_classes  # noqa: SLF001 - its own hook.
        return fit_classes is not BaseDensityRegressor._fit_classes

    def _boolean_task(self) -> Literal["regression", "classification"]:
        """The task of a boolean target under ``task="auto"``, with a warning.

        Two classes on a model that classifies; until then, the regression
        on 0 and 1 that lazy 0.7 ran.

        Returns:
            ``"classification"`` or ``"regression"``.
        """
        takes_task = self._takes_task()
        if self._has_class_head():
            advice = (
                "Pass task='regression' to keep that, or "
                "task='classification' to silence this warning."
                if takes_task
                else "Cast y to float to keep that."
            )
            _warnings.warn(
                "y is boolean, so it is read as two classes; lazy 0.7 read "
                f"it as a regression on 0 and 1. {advice}",
                FutureWarning,
            )
            return "classification"
        advice = (
            "Pass task='regression' to keep the regression without this "
            "warning."
            if takes_task
            else "Cast y to float to keep the regression without this warning."
        )
        _warnings.warn(
            f"y is boolean, so {type(self).__name__} reads it as a regression "
            "on 0 and 1 until this model supports classification "
            f"({_ISSUE}); it will then read it as two classes. {advice}",
            FutureWarning,
        )
        return "regression"

    def _takes_task(self) -> bool:
        """Whether this model has a ``task`` parameter."""
        return "task" in self.get_params(deep=False)

    def _requested_task(self) -> str:
        """The ``task`` parameter, ``"auto"`` for a model without one."""
        return getattr(self, "task", "auto")

    def _classifies(self) -> bool:
        """Whether the fitted model is a classifier."""
        return getattr(self, "task_", "regression") == "classification"

    def _checked_class_proba(self, X: pd.DataFrame) -> _typing.FloatArray:
        """Each row's probability of each class, checked and normalized.

        Args:
            X: Validated features, shape (n_samples, n_features).

        Returns:
            The probabilities of :meth:`_categorical`, a writable copy,
            shape (n_samples, ``n_classes_``).
        """
        return self._categorical(X).probabilities.copy()

    def _categorical(
        self, X: pd.DataFrame
    ) -> distributions.CategoricalDistribution:
        """The class distributions of validated features, normalized once.

        A context of one class answers it with probability 1, and runs no
        model.

        Args:
            X: Validated features, shape (n_samples, n_features).

        Returns:
            The distributions, whose probabilities are float64 rows that
            sum to one, in the order of ``classes_``.

        Raises:
            RuntimeError: If the subclass answers with the wrong shape,
                or with probabilities that are negative, not finite or
                all 0 in a row.
        """
        if self.n_classes_ == 1:
            probabilities = np.ones((len(X), 1))
        else:
            probabilities = np.asarray(
                self._predict_class_proba(X), dtype=float
            )
        expected = (len(X), self.n_classes_)
        if probabilities.shape != expected:
            raise RuntimeError(
                f"{type(self).__name__} returned {probabilities.shape}, "
                f"expected {expected}"
            )
        if not (
            np.isfinite(probabilities).all()
            and (probabilities >= 0).all()
            and (probabilities.sum(axis=1) > 0).all()
        ):
            raise RuntimeError(
                f"{type(self).__name__} returned class probabilities that "
                "are negative, not finite, or 0 in every class of a row"
            )
        weights = getattr(self, "class_prior_weights_", None)
        if weights is not None and self.n_classes_ > 1:
            probabilities = _calibration.reweight_prior(probabilities, weights)
        return distributions.CategoricalDistribution(
            probabilities, self.classes_, self.ordered_
        )

    def _class_distribution(
        self, X: _Features
    ) -> distributions.CategoricalDistribution:
        """The class distributions of features, once they are checked."""
        return self._categorical(self._check_features(X))

    def _refuse_grid(self, y_grid: grid_lib.GridLike) -> None:
        """Refuses a grid passed to a classifier."""
        if y_grid is not None:
            raise ValueError(_NO_GRID.format(f"{y_grid=}"))

    def _check_class_method(
        self, method: str, *, allow_median: bool = False
    ) -> str:
        """Checks a classifier's point-estimate name."""
        if method == "mode" or (
            allow_median and self.ordered_ and method == "median"
        ):
            return method
        allowed = (
            "'mode' or 'median' (for ordered classes)"
            if allow_median and self.ordered_
            else "'mode'"
        )
        raise ValueError(
            f"a classifier predicts with method {allowed}, got {method!r}"
        )

    def _require_ordered(self, method: str) -> None:
        """Refuses ordinal methods on a classifier fitted on nominal classes.

        Raises:
            TypeError: If the fitted classifier's classes are not ordered.
        """
        if not self.ordered_:
            raise TypeError(
                f"{method} needs ordered classes, and this classifier was "
                "fitted on nominal classes; use predict_set instead"
            )

    def _require_classes(self, method: str, instead: str) -> None:
        """Refuses a method of classifiers on a fitted regressor.

        Args:
            method: The method called.
            instead: The regression method that stands for it.

        Raises:
            TypeError: If the model is a regressor.
        """
        if not self._classifies():
            raise TypeError(
                f"{method} is for classifiers, and this model was fitted as "
                f"a regressor; {instead} is its counterpart"
            )

    def _require_numbers(self, method: str) -> None:
        """Refuses a method of a continuous target on a fitted classifier.

        Args:
            method: The method called.

        Raises:
            TypeError: If the model is a classifier.
        """
        if self._classifies():
            ordinal = (
                "; for ordered classes, predict_cdf, predict_quantiles, "
                "predict_interval and predict_pit are available instead"
                if self.ordered_
                else ""
            )
            raise TypeError(
                f"{method} needs a continuous target, and this model was "
                "fitted as a classifier: use predict_proba, predict_set or "
                f"predict_distribution{ordinal}"
            )

    def _distribution_chunks(
        self, X: pd.DataFrame
    ) -> Iterator[distributions.Distribution]:
        """The native distributions of validated features, in chunks of rows.

        A model that predicts its queries a chunk at a time overrides this to
        yield each chunk's distributions as they are predicted, so that a
        caller reducing them holds one chunk at a time; this default yields
        every row's at once.

        Args:
            X: Validated features, shape (n_samples, n_features), with
                n_samples >= 1.

        Yields:
            The distributions of consecutive rows of ``X``, in order.
        """
        yield self._predict_distribution(X)

    def _density_blocks(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> Iterator[tuple[slice, _typing.FloatArray]]:
        """Normalized densities of validated features, a block at a time.

        Blocks hold about ``_BLOCK_BYTES`` of densities. When the model
        chunks its own queries (a ``chunk_size`` parameter), a block is a
        whole number of those chunks, so that the backend sees exactly the
        chunks it would have seen without blocking.

        Args:
            X: Validated features, shape (n_samples, n_features).
            grid: The grid to answer on.

        Yields:
            Tuples (rows, density): the slice of ``X`` a block covers, and
            its densities, shape (rows, grid.n_bins).
        """
        size = max(1, _BLOCK_BYTES // (8 * grid.n_bins))
        chunk = getattr(self, "chunk_size", None)
        if isinstance(chunk, numbers.Integral) and not isinstance(chunk, bool):
            chunk = int(chunk)
            if chunk > 0:
                size = max(chunk, size - size % chunk)
        for rows, pdfs in self._pdf_blocks(X, grid, size):
            # Rebound, so that the raw block is freed while the caller works.
            pdfs = self._checked_densities(pdfs, rows.stop - rows.start, grid)
            yield rows, pdfs

    def _pdf_blocks(
        self, X: pd.DataFrame, grid: grid_lib.Grid, size: int
    ) -> Iterator[tuple[slice, _typing.FloatArray]]:
        """Un-normalized densities of validated features, a block at a time.

        This default calls :meth:`_predict_pdf` once per block. A model that
        predicts its queries a chunk at a time overrides it to answer every
        block from one pass over its chunks, under one progress bar.

        Args:
            X: Validated features, shape (n_samples, n_features), with
                n_samples >= 1.
            grid: The grid to answer on.
            size: Rows per block; the last block may hold fewer.

        Yields:
            Tuples (rows, pdfs): the slice of ``X`` a block covers, with an
            explicit start and stop, and its densities, shape
            (rows, grid.n_bins).
        """
        for start in range(0, len(X), size):
            rows = slice(start, min(start + size, len(X)))
            block = X.iloc[rows].reset_index(drop=True)
            yield rows, self._predict_pdf(block, grid)

    def _densities(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        """Normalized densities of validated features on ``grid``.

        Args:
            X: Validated features, shape (n_samples, n_features).
            grid: The grid to answer on.

        Returns:
            Densities, shape (n_samples, grid.n_bins).

        Raises:
            RuntimeError: If the backend returns densities of the wrong
                shape.
        """
        return self._checked_densities(self._predict_pdf(X, grid), len(X), grid)

    def _checked_densities(
        self, pdfs: npt.ArrayLike, n_rows: int, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        """``pdfs`` normalized on ``grid``, once their shape is checked.

        Args:
            pdfs: Un-normalized densities from the backend.
            n_rows: The rows they answer.
            grid: The grid they are on.

        Returns:
            Densities, shape (n_rows, grid.n_bins).

        Raises:
            RuntimeError: If ``pdfs`` is not of shape (n_rows, grid.n_bins).
        """
        pdfs = np.asarray(pdfs, dtype=float)
        if pdfs.shape != (n_rows, grid.n_bins):
            raise RuntimeError(
                f"{type(self).__name__} returned {pdfs.shape}, expected"
                f" {(n_rows, grid.n_bins)}"
            )
        return grid.normalize(pdfs)

    @property
    def name_(self) -> str:
        """The label :meth:`evaluate` puts on its row.

        It reads ``"<backend>:<version>"``, or the class name for a subclass
        that is not a registered backend.

        The version is in the label on purpose: a foundation model's version
        is part of the method, so two rows both called ``tabpfn`` that came
        from different checkpoints would be a quietly wrong comparison.
        """
        if self.backend is None:
            return type(self).__name__
        version = getattr(self, "version", None)
        return f"{self.backend}:{version}" if version else self.backend

    def point_estimates(
        self, pdfs: npt.ArrayLike, y_grid: grid_lib.GridLike = None
    ) -> dict[str, _typing.FloatArray]:
        """Every supported reduction of already-computed densities.

        Cheaper than calling :meth:`predict` once per definition, which would
        re-run the model each time.

        Args:
            pdfs: Densities on ``y_grid``, shape (n_samples, n_bins).
            y_grid: The grid they are on; ``None`` for this model's default.

        Returns:
            A dict mapping each name in :data:`POINT_ESTIMATORS` to point
            values, shape (n_samples,).

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            TypeError: If the model is a classifier.
        """
        validation.check_is_fitted(self)
        self._require_numbers("point_estimates")
        grid = self._resolve_grid(y_grid)
        return metrics.grid_point_estimates(grid, pdfs)

    @property
    def grid(self) -> grid_lib.Grid:
        """This model's default output grid. Available only after ``fit``."""
        validation.check_is_fitted(self, "grid_")
        return self.grid_

    def _resolve_grid(self, y_grid: grid_lib.GridLike) -> grid_lib.Grid:
        """A call-time grid, else this model's default."""
        if isinstance(y_grid, str) and y_grid == grid_lib.NATIVE:
            return self.native_grid
        if y_grid is not None:
            return grid_lib.as_grid(y_grid)
        default = getattr(self, "grid_", None)
        return default if default is not None else self._default_grid()

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle, one from before categorical columns included.

        Such a pickle lacks ``categorical_features``, which it gets at its
        default, and, if fitted, ``is_categorical_`` and ``categories_``,
        which it gets as every column numeric, as it was fitted. A pickle
        from before classification lacks ``task``, which it gets at
        ``"auto"``, and, if fitted, ``task_``, which it gets as
        ``"regression"``, as it was fitted.

        Args:
            state: The pickled ``__dict__``.
        """
        names = self._get_param_names()
        if "categorical_features" in names:
            state.setdefault("categorical_features", "from_dtype")
        if "task" in names:
            state.setdefault("task", "auto")
        if "class_prior" in names:
            state.setdefault("class_prior", "context")
        if "n_features_in_" in state:
            state.setdefault("task_", "regression")
        if "n_features_in_" in state and "categories_" not in state:
            n_features = state["n_features_in_"]
            state["is_categorical_"] = np.zeros(n_features, dtype=bool)
            state["categories_"] = [None] * n_features
        super().__setstate__(state)

    def _clear_fitted(self) -> None:
        """Drops every fitted attribute, leaving the estimator unfitted.

        Fitted attributes are those scikit-learn's ``check_is_fitted`` looks
        for: names ending in an underscore, not starting with two.
        """
        for name in [
            name
            for name in vars(self)
            if name.endswith("_") and not name.startswith("__")
        ]:
            delattr(self, name)

    def _check_features(self, X: _Features) -> pd.DataFrame:
        """Coerces features to a DataFrame, consistent with those of ``fit``.

        Feature names follow scikit-learn: a predict-time table with the
        same names in another order is reordered, and a named table meeting
        an unnamed fit (or the reverse) is used by position, with a warning.

        Args:
            X: Features, shape (n_samples, n_features), in any form
                :func:`lazy._inputs.to_frame` accepts.

        Returns:
            The features as a DataFrame with a fresh index, columns labeled
            and ordered as at fit time: float64, categorical columns as
            their codes, unless the model reads its features as given.

        Raises:
            ValueError: If ``X`` has no rows or the wrong number of features.
        """
        frame, named = _inputs.to_frame(X)
        if frame.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {frame.shape[1]} features, but "
                f"{type(self).__name__} is expecting {self.n_features_in_} "
                "features as input"
            )
        self._check_not_empty(frame)
        frame = self._align_to_fit(frame, named)
        if not self._numeric_features:
            return frame
        return _inputs.numeric_frame(frame, True, self.categories_)

    def _check_not_empty(self, X: pd.DataFrame) -> None:
        """Refuses a table with no rows, as scikit-learn does.

        Args:
            X: Features as ``_inputs.to_frame`` returns them, shape
                (n_samples, n_features).
        """
        if X.empty:
            raise ValueError(
                f"Found array with 0 sample(s) (shape={X.shape}) while a "
                f"minimum of 1 is required by {type(self).__name__}."
            )

    def _align_to_fit(self, frame: pd.DataFrame, named: bool) -> pd.DataFrame:
        """Labels and orders predict-time columns as ``fit`` saw them.

        Reads ``feature_names_in_`` from this object only, never through a
        wrapper's attribute delegation.
        """
        fitted = vars(self).get("feature_names_in_")
        if fitted is None:
            if named:
                _warnings.warn(
                    f"X has feature names, but {type(self).__name__} was "
                    "fitted without feature names; using columns by position",
                    _warnings.LazyWarning,
                )
            frame.columns = [f"x{i}" for i in range(frame.shape[1])]
            return frame
        if not named:
            _warnings.warn(
                "X does not have valid feature names, but "
                f"{type(self).__name__} was fitted with feature names; using "
                "columns by position",
                _warnings.LazyWarning,
            )
            frame.columns = list(fitted)
            return frame
        names = np.asarray(frame.columns, dtype=object)
        if np.array_equal(names, fitted):
            return frame
        if set(names) == set(fitted):
            return frame[list(fitted)]
        raise ValueError(
            "feature names differ from those seen during fit:\n"
            f"  fitted:    {list(fitted)}\n"
            f"  predicted: {list(names)}"
        )


def default_grid(low: float, high: float) -> grid_lib.Grid:
    """The grid of a model without one, for targets between two values.

    Args:
        low: The smallest target.
        high: The largest target.

    Returns:
        :data:`DEFAULT_N_BINS` uniform bins over ``[low, high]``, widened by
        :data:`DEFAULT_PADDING` of that range on each side.
    """
    pad = DEFAULT_PADDING * (high - low) or DEFAULT_PADDING
    return grid_lib.Grid.linear(
        low - pad, high + pad, DEFAULT_N_BINS, normalization="trapezoid"
    )


def _check_method(method: str) -> str:
    """Validates a point-estimate name, naming the alternatives if wrong."""
    if method not in POINT_ESTIMATORS:
        raise ValueError(
            f"method must be one of {POINT_ESTIMATORS}, got {method!r}"
        )
    return method
