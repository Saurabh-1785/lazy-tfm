# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Pools of different models: one density from several backends.

:class:`LazyEnsembleModel` fits several models on the same context and
combines their predicted distributions into one, with equal weights unless
``weights`` gives others::

    model = LazyEnsembleModel(["tabpfn", "limix", "tabfm"])
    model.fit(X_train, y_train)
    pdfs = model.predict_proba(X_test)  # the pooled densities

Three pools are available. ``"geometric"`` (the default) is the normalized
product of the members' densities, each raised to its weight (a log pool);
``"linear"`` is their mixture; ``"quantile"`` averages their quantile
functions (Vincentization). The members are evaluated exactly, each on its
own native distribution, and pooled on one fine internal grid
(``native_grid_``) that covers the training targets with a margin on either
side, at least as finely as the finest member resolves them.

A member may also be a :class:`~lazy.pipeline.LazyPipeline` that ends in a
model, so that members see different views of the same table: a pipeline
gets the table as it was given, item columns included, and its steps encode
it for its model::

    model = LazyEnsembleModel([
        lazy.make_pipeline(lazy.Tabularizer(classical), LazyModel("tabpfn")),
        lazy.make_pipeline(lazy.Tabularizer(pretrained), LazyModel("tabpfn")),
    ])

Every member is a full model, so a pool costs about the sum of its members.
The pooled model is itself a :class:`~lazy.base.BaseDensityRegressor`, so it
answers ``predict_proba``, ``predict_quantiles``, ``predict_pit``, ``score``
and ``evaluate`` like any single model, and scikit-learn's ``clone`` and
search objects reach the members' parameters as ``<member>__<parameter>``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
import functools
import inspect
import math
from typing import Any, Literal, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sklearn_base
from sklearn import utils as sklearn_utils

from lazy import _arrays
from lazy import _calibration
from lazy import _inputs
from lazy import _typing
from lazy import _warnings
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy import pipeline
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _members
from lazy.models import lazy_model
from lazy.models import registry

__all__ = [
    "LOG_FLOOR",
    "MAX_POOL_BINS",
    "MIN_POOL_BINS",
    "POOLINGS",
    "POOL_PADDING",
    "QUANTILE_LEVELS",
    "SMALL_CONTEXT_ROWS",
    "EnsembleSizeWarning",
    "LazyEnsembleModel",
]

POOLINGS: tuple[str, ...] = ("geometric", "linear", "quantile")
"""The accepted values of ``pooling``."""

Pooling: TypeAlias = Literal["geometric", "linear", "quantile"]

Member: TypeAlias = str | base.BaseDensityRegressor | pipeline.LazyPipeline
"""What a member may be given as: a backend name, an estimator, or a
pipeline that ends in one."""

POOL_PADDING = 0.25
"""How far the pooling grid extends past the training targets, as a fraction of
their range on each side; the native grid of TabICL is padded alike.
"""

MIN_POOL_BINS = 200
"""The fewest bins the automatic pooling grid has."""

MAX_POOL_BINS = 10_000
"""The most bins the automatic pooling grid has, which bounds the memory of a
pooled prediction at 80 kB per row in float64.
"""

LOG_FLOOR = 1e-10
"""The floor added to every member's density before the geometric pool takes its
logarithm, as a fraction of the uniform density over the pooling grid.
"""

QUANTILE_LEVELS: _typing.FloatArray = np.linspace(0.0, 1.0, 1001)
"""The cumulative levels the quantile pool averages the members at -- 0, 0.001,
..., 1, the ends included, so that the pool has no point masses.
"""

SMALL_CONTEXT_ROWS = 3_000
"""Contexts with fewer rows than this make a pool of several members warn."""

# A bagged member's mixture is inverted exactly on the union of its
# components' edges, unless there are more than this many; it is then read
# at the pooling grid's resolution, since the exact inverse costs time in
# proportion to the components times the union's edges, which grows as the
# square of the number of bags.
_EXACT_PPF_MAX_EDGES = 20_000

# The parameters the ensemble passes on to members that keep their default.
_SHARED_PARAMS = ("random_state", "device")


class EnsembleSizeWarning(_warnings.LazyWarning):
    """The context is small enough for one weak member to spoil the pool."""


class LazyEnsembleModel(base.BaseDensityRegressor):
    """Several models fitted on the same context, their densities pooled.

    Each member is cloned and fitted on the same rows at ``fit``, and
    every prediction pools the members' distributions, with equal weights
    unless ``weights`` gives others.
    Construction stores the arguments and nothing else, as scikit-learn
    requires; the members are checked and built at ``fit``.

    Members are named after their backend (``"tabpfn"``, ``"limix"``, ...),
    with ``_2``, ``_3``, ... appended to repeats, and a member that is not a
    registered backend after its class, in lower case. A pipeline is named
    after the model at its end. ``get_params`` lists
    every member's parameters as ``<name>__<parameter>``, as scikit-learn's
    ``VotingRegressor`` does, so ``clone`` works and a search can tune a
    member: ``GridSearchCV(model, {"tabpfn__n_estimators": [4, 8]})``.

    Args:
        models: The members, a list of backend names (one of
            :func:`lazy.list_estimators`, built as ``LazyModel(name)`` at
            its defaults), configured
            :class:`~lazy.models.lazy_model.LazyModel` instances, or other
            :class:`~lazy.base.BaseDensityRegressor` estimators, such as a
            concrete backend, or :class:`~lazy.pipeline.LazyPipeline`
            pipelines that end in one. A pipeline gets the features as
            ``fit`` and the predict methods receive them; every other
            member gets them as numbers, each categorical column as the
            codes of its categories.
        pooling: ``"geometric"``, the normalized product of the members'
            densities each raised to its weight (a log pool); ``"linear"``,
            their mixture, each weighted by its weight; or ``"quantile"``,
            the weighted average of their quantile functions at
            :data:`QUANTILE_LEVELS`, clipped to the pooling grid.
        weights: Each member's weight in the pool, in the order of
            ``models``: finite, non-negative numbers with a positive, finite
            sum, which ``fit`` divides by it; ``None`` weights the members
            equally. A member of weight zero has no influence on the pool or
            its grid, but is still fitted and evaluated.
        pool_bins: The number of bins of the pooling grid, or ``None`` to
            choose it: as fine as the finest member's median bin width
            inside the grid's range, within :data:`MIN_POOL_BINS` and
            :data:`MAX_POOL_BINS`.
        chunk_size: Query rows pooled at a time, each member being called
            once per chunk (and chunking further by its own ``chunk_size``);
            0 pools every row at once. The members' distributions of one
            chunk are what bounds the memory of a prediction.
        y_grid: Default output grid, as for
            :class:`~lazy.models.lazy_model.LazyModel`: ``None`` is the
            pooling grid (``native_grid_``).
        categorical_features: Which columns are categorical, as for every
            model (:class:`~lazy.base.BaseDensityRegressor`). It decides for
            every member that takes the parameter, whatever its own value,
            except the model at the end of a pipeline, which sees the
            columns its steps make.
        random_state: The seed given to every member whose own
            ``random_state`` is still its default (0); a member given
            another value keeps it. A pipeline passes it to its model, and
            seeds step ``j`` of member ``i``, if its ``random_state`` is
            still its default, from ``SeedSequence([random_state, i, j])``
            (``None`` leaves each step its own seed, so copies of one
            pipeline then augment alike),
            so that members which are copies of one pipeline differ
            in their augmentations (:mod:`lazy.augment`).
        device: The device given to every member whose own ``device`` is
            still its default (``"auto"``); a member given another value
            keeps it. A pipeline passes it to its model only.
        task: What the pool predicts: ``"auto"`` (the default, from the
            target as :func:`lazy._inputs.resolve_task` reads it),
            ``"regression"``, or ``"classification"``. On classes,
            ``"geometric"`` and ``"linear"`` pool the members' class
            probabilities directly on the simplex, and ``"quantile"`` is
            refused. Member models with ``task="auto"`` are fitted with
            the pool's resolved classification task.
        class_prior: Target class prior for classifiers: ``"context"`` (the
            default), ``"uniform"``, a mapping ``{label: weight}``, or a 1-D
            sequence of weights matching ``classes_``. Applied post-pooling
            by Bayes' rule.

    Attributes:
        estimators_: The fitted members, a list, in the order of
            ``models``.
        named_estimators_: The same members by name, a
            :class:`sklearn.utils.Bunch`.
        weights_: Each member's weight in the pool, shape (n_members,),
            summing to one: ``weights`` over its sum, or ``1 / n_members``
            each.
        native_grid_: The pooling grid, a histogram-normalized
            :class:`~lazy.grid.Grid` of equal bins; for a constant target,
            the members' three bins about it.
        constant_target_: Set only when every training target is equal:
            the value, which every row then gets as a point mass, without
            pooling.
        provenance_: What answered: each member's own ``provenance_`` by
            name, and the pooling, weights and pooling grid. A pipeline's
            entry holds the names of its steps and its model's
            ``provenance_``.

    Examples:
        >>> model = LazyEnsembleModel(["tabpfn", "tabfm"])
        >>> model.name_
        'geometric(tabpfn:v3.5, tabfm:v1.0)'
        >>> model.get_params()["tabfm__n_estimators"]
        8
        >>> model.set_params(tabfm__n_estimators=4).models[1]
        LazyModel('tabfm', n_estimators=4)
    """

    # Each member checks its own features, so that a pipeline gets items.
    _numeric_features = False

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        models: Sequence[Member],
        *,
        pooling: Pooling = "geometric",
        weights: npt.ArrayLike | None = None,
        pool_bins: int | None = None,
        chunk_size: int = _ensemble.UNIFORM_DEFAULTS["chunk_size"],
        y_grid: grid_lib.GridLike = None,
        categorical_features: Any = "from_dtype",
        random_state: int | None = 0,
        device: str = "auto",
        task: _inputs.Task = "auto",
        class_prior: Any = "context",
    ):
        self.models = models
        self.pooling = pooling
        self.weights = weights
        self.pool_bins = pool_bins
        self.chunk_size = chunk_size
        self.y_grid = y_grid
        self.categorical_features = categorical_features
        self.random_state = random_state
        self.device = device
        self.task = task
        self.class_prior = class_prior

    # -- naming ------------------------------------------------------------

    @property
    def name_(self) -> str:
        """The ``"<pooling>(<member>, ...)"`` label that ``evaluate`` uses."""
        items = _as_items(self.models)
        if not items:
            return type(self).__name__
        labels = ", ".join(_label(item) for item in items)
        return f"{self.pooling}({labels})"

    # -- scikit-learn parameter protocol -----------------------------------

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Returns this model's parameters and, if deep, its members'.

        Args:
            deep: Whether to add each member, by name, and its parameters as
                ``<name>__<parameter>``. A member given by name is listed as
                ``LazyModel(name)``.

        Returns:
            Parameter name to value.
        """
        params = super().get_params(deep=False)
        if not deep:
            return params
        for name, item in _named_items(self.models):
            member = _as_estimator(item)
            params[name] = member
            for key, value in member.get_params(deep=True).items():
                params[f"{name}__{key}"] = value
        return params

    def set_params(self, **params: Any) -> LazyEnsembleModel:
        """Sets this model's parameters, members' ones included.

        ``<name>=estimator`` replaces a member, and
        ``<name>__<parameter>=value`` sets one of its parameters; a member
        given by name becomes ``LazyModel(name)`` with that parameter set.
        ``models`` itself is replaced by a new list, never changed in place.

        Args:
            **params: New values, by the names :meth:`get_params` lists.

        Returns:
            This model.

        Raises:
            ValueError: If a name is not a parameter of this model or of a
                member.
        """
        own = super().get_params(deep=False)
        if "models" in params:
            self.models = params.pop("models")
        named = _named_items(self.models)
        names = [name for name, _ in named]
        items = [item for _, item in named]
        nested: dict[str, dict[str, Any]] = {}
        for key, value in params.items():
            name, _, sub = key.partition("__")
            if key in own:
                setattr(self, key, value)
            elif name in names and not sub:
                items[names.index(name)] = value
            elif name in names:
                nested.setdefault(name, {})[sub] = value
            else:
                raise ValueError(
                    f"invalid parameter {key!r} for {type(self).__name__}; "
                    f"valid parameters are {sorted(self.get_params(deep=True))}"
                )
        for name, sub_params in nested.items():
            index = names.index(name)
            items[index] = _as_estimator(items[index]).set_params(**sub_params)
        if any(
            new is not old for new, (_, old) in zip(items, named, strict=True)
        ):
            self.models = items
        return self

    # -- fitting -----------------------------------------------------------

    def _has_class_head(self) -> bool:
        """Whether every member in ``models`` classifies."""
        items = _as_items(self.models)
        if not items:
            return True
        for item in items:
            if isinstance(item, str):
                cls = registry.ESTIMATORS.get(item)
                if cls is None or not cls()._has_class_head():  # noqa: SLF001 - package-internal contract.
                    return False
                continue
            end = _model(item)
            if not isinstance(end, base.BaseDensityRegressor):
                return False
            if (
                isinstance(end, lazy_model.LazyModel)
                and end.model not in registry.ESTIMATORS
            ):
                return False
            if not end._has_class_head():  # noqa: SLF001 - package-internal contract.
                return False
        return True

    def _fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        pooling = _check_pooling(self.pooling)
        _check_options(self.pool_bins, self.chunk_size)
        _calibration.check_class_prior_spec(self.class_prior)
        named = _check_models(self.models)
        weights = _arrays.normalized_weights(self.weights, len(named))
        members = [
            (name, _configure(item, self.random_state, self.device, index))
            for index, (name, item) in enumerate(named)
        ]
        for name, member in members:
            if _model(member)._requested_task() == "classification":  # noqa: SLF001 - package-internal contract.
                raise ValueError(
                    f"member {name!r} has task='classification', which "
                    "conflicts with regression; set task='classification' on "
                    f"{type(self).__name__} too"
                )
        _warn_if_small(len(X), int(np.count_nonzero(weights)))
        # Before any member fits, so that a column that only a pipeline can
        # read fails at once.
        contexts = self._member_features(X, [m for _, m in members])
        for (_, member), context in zip(members, contexts, strict=True):
            # A model reads the columns as this ensemble marks them. A
            # pipeline takes no such parameter: its model marks the columns
            # its steps make.
            if "categorical_features" in member.get_params(deep=False):
                member.set_params(categorical_features=self.is_categorical_)
            member.fit(context, y)
        self.estimators_ = [member for _, member in members]
        self.named_estimators_ = sklearn_utils.Bunch(**dict(members))
        self.weights_ = weights
        self.pooling_ = pooling
        if y.min() == y.max():
            # A pool would smear the point mass across a pooling bin, so
            # the ensemble answers it directly, as each backend does.
            self.constant_target_ = float(y[0])
            self.native_grid_ = _ensemble.constant_grid(self.constant_target_)
        else:
            self.native_grid_ = _pool_grid(
                self.y_range_,
                [
                    _member_grid(_model(member))
                    for member, weight in zip(
                        self.estimators_, weights, strict=True
                    )
                    if weight > 0
                ],
                self.pool_bins,
            )
        self.provenance_ = self._provenance(members)

    def _fit_classes(self, X: pd.DataFrame, y: _typing.IntArray) -> None:
        pooling = _check_pooling(self.pooling)
        if pooling == "quantile":
            note = (
                "; for ordered classes averaging the class CDFs equals "
                "pooling='linear'"
                if self.ordered_
                else "; use pooling='geometric' or pooling='linear'"
            )
            raise ValueError(
                f"pooling='quantile' is not defined for classification{note}"
            )
        _check_options(self.pool_bins, self.chunk_size)
        named = _check_models(self.models)
        weights = _arrays.normalized_weights(self.weights, len(named))
        members = [
            (name, _configure(item, self.random_state, self.device, index))
            for index, (name, item) in enumerate(named)
        ]
        for name, member in members:
            end = _model(member)
            requested = end._requested_task()  # noqa: SLF001 - package-internal contract.
            if requested == "regression":
                raise ValueError(
                    f"member {name!r} has task='regression', which conflicts "
                    "with classification"
                )
            if requested == "auto" and "task" in end.get_params(deep=False):
                end.set_params(task="classification")
            if (
                not _calibration.is_context_prior(self.class_prior)
                and isinstance(end, base.BaseDensityRegressor)
                and not _calibration.is_context_prior(
                    getattr(end, "class_prior", "context")
                )
            ):
                raise ValueError(
                    f"member {name!r} sets class_prior, which conflicts with "
                    f"pooling under {type(self).__name__}'s class_prior; keep "
                    "member class_prior='context'"
                )
        _warn_if_small(len(X), int(np.count_nonzero(weights)))
        contexts = self._member_features(X, [m for _, m in members])
        labels = pd.Categorical.from_codes(
            y, categories=pd.Index(self.classes_), ordered=self.ordered_
        )
        for (_, member), context in zip(members, contexts, strict=True):
            if "categorical_features" in member.get_params(deep=False):
                member.set_params(categorical_features=self.is_categorical_)
            member.fit(context, labels)
        self.estimators_ = [member for _, member in members]
        self.named_estimators_ = sklearn_utils.Bunch(**dict(members))
        self.weights_ = weights
        self.pooling_ = pooling
        self.provenance_ = self._provenance(members)

    def _provenance(self, members: list[tuple[str, Any]]) -> dict[str, Any]:
        """What answered, for ``provenance_``."""
        names = [name for name, _ in members]
        recipe: dict[str, Any] = {
            "pooling": self.pooling_,
            "weights": dict(zip(names, self.weights_.tolist(), strict=True)),
            "members": {
                name: getattr(member, "provenance_", None)
                for name, member in members
            },
        }
        if self._classifies():
            recipe["task"] = "classification"
            recipe["n_classes"] = self.n_classes_
            recipe["ordered"] = self.ordered_
            recipe["class_prior"] = self.class_prior
            if self.n_classes_ == 1:
                recipe["constant_class"] = self.classes_[0]
            if self.pooling_ == "geometric" and self.n_classes_ > 1:
                recipe["log_floor"] = LOG_FLOOR
            return recipe
        grid = self.native_grid_
        recipe["pool_grid"] = {
            "y_min": grid.y_min,
            "y_max": grid.y_max,
            "n_bins": grid.n_bins,
            "bin_width": float(grid.widths[0]),
        }
        if hasattr(self, "constant_target_"):
            recipe["constant_target"] = self.constant_target_
        if self.pooling_ == "geometric":
            recipe["log_floor"] = LOG_FLOOR
        if self.pooling_ == "quantile":
            recipe["quantile_levels"] = int(QUANTILE_LEVELS.size)
        return recipe

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle; the members' provenance is read again.

        A member unpickled under ``device="auto"`` records its new device in
        a new ``provenance_``, which the pickled copy here would miss.

        Args:
            state: The pickled ``__dict__``.
        """
        # Pickles from before ``weights`` existed hold equal weights.
        state.setdefault("weights", None)
        state.setdefault("class_prior", "context")
        super().__setstate__(state)
        if "provenance_" in state:
            self.provenance_ = {
                **self.provenance_,
                "members": {
                    name: getattr(member, "provenance_", None)
                    for name, member in self.named_estimators_.items()
                },
            }

    def _default_grid(self) -> grid_lib.Grid:
        """The constructor's grid, else the pooling grid."""
        if self.y_grid is None:
            return self.native_grid
        return super()._default_grid()

    # -- predicting --------------------------------------------------------

    def _predict_class_proba(self, X: pd.DataFrame) -> _typing.FloatArray:
        size = int(self.chunk_size) or len(X)
        chunks = []
        for start in range(0, len(X), size):
            queries = self._member_features(
                X.iloc[start : start + size], self.estimators_
            )
            parts = (
                member.predict_distribution(query)
                for member, query in zip(self.estimators_, queries, strict=True)
            )
            chunks.append(
                _pool_classes(
                    parts,
                    self.weights_,
                    self.pooling_,
                    self.classes_,
                    self.ordered_,
                )
            )
        return np.concatenate(chunks)

    def _predict_distribution(
        self, X: pd.DataFrame
    ) -> distributions.Distribution:
        return distributions.concatenate(list(self._distribution_chunks(X)))

    def _predict_pdf(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        return _ensemble.tabulate(self._distribution_chunks(X), grid)

    def _distribution_chunks(
        self, X: pd.DataFrame
    ) -> Iterator[distributions.Distribution]:
        """The pooled distributions of validated features, chunk by chunk.

        Args:
            X: Validated features, shape (n_samples, n_features), with
                n_samples >= 1.

        Yields:
            One pooled distribution per chunk of rows, in order; for a
            constant target, the members' point mass at it, in one chunk.
        """
        constant = getattr(self, "constant_target_", None)
        if constant is not None:
            yield _ensemble.point_masses(constant, len(X))
            return
        size = int(self.chunk_size) or len(X)
        for start in range(0, len(X), size):
            queries = self._member_features(
                X.iloc[start : start + size], self.estimators_
            )
            # Through each member's public method, which checks the features
            # against what the member was fitted on, one member at a time,
            # so that each member's distribution is freed once the pool has
            # added it.
            parts = (
                member.predict_distribution(query)
                for member, query in zip(self.estimators_, queries, strict=True)
            )
            yield _pool(parts, self.weights_, self.pooling_, self.native_grid_)

    def _member_features(
        self, X: pd.DataFrame, members: Sequence[Any]
    ) -> list[pd.DataFrame]:
        """The features each member gets, in the order of ``members``.

        A pipeline gets the table as given, to encode its items. Every other
        member gets it as numbers, each categorical column as the codes of
        this ensemble's categories, so that a member fitted on codes keeps
        reading codes. Unnamed features reach the members unnamed, as in
        ``LazyModel``.

        Args:
            X: The features as this ensemble read them, its columns in the
                order of ``fit``.
            members: The members.

        Returns:
            One table per member; members of one kind share one table.

        Raises:
            ValueError: If a member that is not a pipeline would get a column
                that is not numeric or categorical.
        """
        named = "feature_names_in_" in vars(self)
        raw = _labeled(X, named)
        if all(isinstance(m, pipeline.LazyPipeline) for m in members):
            return [raw] * len(members)
        numbers = _labeled(
            _inputs.numeric_frame(X, named, self.categories_), named
        )
        return [
            raw if isinstance(m, pipeline.LazyPipeline) else numbers
            for m in members
        ]


def _as_items(models: object) -> list[Any]:
    """The members as a list, or an empty one if ``models`` is not a list."""
    if isinstance(models, list | tuple):
        return list(models)
    return []


def _labeled(X: pd.DataFrame, named: bool) -> pd.DataFrame:
    """A table as named, or with its columns labeled 0, 1, ..., as unnamed."""
    return X if named else X.set_axis(range(X.shape[1]), axis=1)


def _model(member: Any) -> Any:
    """A member's model: the member itself, or the end of its pipeline."""
    while isinstance(member, pipeline.LazyPipeline):
        member = member[-1]
    return member


def _base_name(item: object) -> str:
    """A member's name before repeats are numbered."""
    item = _model(item)
    if isinstance(item, str):
        return item
    if isinstance(item, lazy_model.LazyModel):
        return str(item.model)
    backend = getattr(item, "backend", None)
    if isinstance(backend, str):
        return backend
    return type(item).__name__.lower()


def _named_items(models: object) -> list[tuple[str, Any]]:
    """Each member with its name, repeats numbered ``_2``, ``_3``, ...

    Args:
        models: The ``models`` parameter, which may not be a list yet.

    Returns:
        A list of tuples (name, item), in the order of ``models``.
    """
    seen: dict[str, int] = {}
    named = []
    for item in _as_items(models):
        name = _base_name(item)
        count = seen[name] = seen.get(name, 0) + 1
        named.append((name if count == 1 else f"{name}_{count}", item))
    return named


def _as_estimator(item: Any) -> Any:
    """A member as an estimator: a backend name becomes ``LazyModel(name)``."""
    return lazy_model.LazyModel(item) if isinstance(item, str) else item


def _label(item: object) -> str:
    """A member's label in :attr:`LazyEnsembleModel.name_`."""
    estimator = _as_estimator(item)
    if isinstance(_model(estimator), base.BaseDensityRegressor):
        return estimator.name_
    return repr(item)


def _check_pooling(pooling: object) -> Pooling:
    """Validates ``pooling``."""
    if pooling == "geometric" or pooling == "linear" or pooling == "quantile":
        return pooling
    raise ValueError(f"pooling must be one of {POOLINGS}: {pooling=}")


def _check_options(pool_bins: object, chunk_size: object) -> None:
    """Validates ``pool_bins`` and ``chunk_size``."""
    if pool_bins is not None and (
        not _ensemble.is_integer(pool_bins) or pool_bins < 2
    ):
        raise ValueError(f"pool_bins must be None or an int >= 2: {pool_bins=}")
    _ensemble.check_chunk_size(chunk_size)


def _check_models(models: object) -> list[tuple[str, Member]]:
    """Validates ``models``; returns its items with their names.

    Raises:
        TypeError: If an item is neither a name, a density regressor nor a
            pipeline that ends in one.
        ValueError: If ``models`` is not a non-empty list.
        UnknownNameError: If ``models`` names an unknown backend.
    """
    if not isinstance(models, list | tuple) or not models:
        raise ValueError(
            "models must be a non-empty list of backend names, estimators "
            "or pipelines: "
            f"{models=}"
        )
    for item in models:
        if isinstance(item, str):
            if item not in registry.ESTIMATORS:
                raise _hub.unknown_name(
                    "backend",
                    item,
                    registry.list_estimators(),
                    argument="models",
                )
        elif not isinstance(_model(item), base.BaseDensityRegressor):
            raise TypeError(
                "models must hold backend names, lazy estimators or "
                "LazyPipelines that end in one, not "
                f"{type(item).__name__}: {item!r}"
            )
    return _named_items(models)


def _configure(
    item: Member, random_state: int | None, device: str, index: int
) -> Any:
    """An unfitted copy of a member, with the ensemble's shared settings.

    ``random_state`` and ``device`` replace the member's own only where the
    member's value equals its default, which is how a member that was not
    given one is told apart from one that was (``clone`` writes every
    default out, so whether it was passed explicitly cannot be known). In
    a pipeline, they go to its model only; each other step of a pipeline
    whose ``random_state`` equals its default gets a seed of its own, from
    the member's position and the step's.

    Args:
        item: A backend name, an estimator or a pipeline.
        random_state: The ensemble's seed.
        device: The ensemble's device.
        index: The member's position in the ensemble.

    Returns:
        A new, unfitted estimator or pipeline.
    """
    member = (
        lazy_model.LazyModel(item)
        if isinstance(item, str)
        else sklearn_base.clone(item)
    )
    model = _model(member)
    current = model.get_params(deep=False)
    defaults = _default_params(model)
    shared = dict(zip(_SHARED_PARAMS, (random_state, device), strict=True))
    updates = {
        name: value
        for name, value in shared.items()
        if name in current
        and name in defaults
        and _members.same_value(current[name], defaults[name])
    }
    model.set_params(**updates)
    if isinstance(member, pipeline.LazyPipeline) and random_state is not None:
        for position, (_, step) in enumerate(member.steps[:-1]):
            _members.seed_if_default(
                step, _members.member_seed(random_state, index, position)
            )
    return member


def _default_params(member: base.BaseDensityRegressor) -> dict[str, Any]:
    """The constructor defaults of a member's parameters."""
    if isinstance(member, lazy_model.LazyModel):
        return lazy_model.LazyModel(member.model).get_params()
    return {
        name: parameter.default
        for name, parameter in inspect.signature(
            type(member).__init__
        ).parameters.items()
        if parameter.default is not parameter.empty
    }


def _warn_if_small(n_rows: int, n_members: int) -> None:
    """Warns when a small context meets a pool of several members."""
    if n_members < 2 or n_rows >= SMALL_CONTEXT_ROWS:
        return
    _warnings.warn(
        f"The context has {n_rows:,} rows. On small contexts a pool "
        "can be dragged down by one weak member, and do no better than the "
        "best single model, or worse; 'Ensembles of models' in the "
        "documentation gives the measurements. Consider fewer members, or "
        "the best single model.",
        EnsembleSizeWarning,
    )


def _member_grid(member: base.BaseDensityRegressor) -> grid_lib.Grid:
    """A fitted member's native grid, or its default grid if it has none."""
    native = getattr(member, "native_grid_", None)
    return native if isinstance(native, grid_lib.Grid) else member.grid_


def _pool_grid(
    y_range: tuple[float, float],
    member_grids: Sequence[grid_lib.Grid],
    pool_bins: int | None,
) -> grid_lib.Grid:
    """The equal-bin grid the members are pooled on.

    It spans the training targets padded by :data:`POOL_PADDING` of their
    range on each side, cut to the union of the members' grids where that
    is narrower, since no member places mass beyond its own grid.

    Args:
        y_range: The training targets' minimum and maximum.
        member_grids: Each member's native (or default) grid.
        pool_bins: The number of bins, or ``None`` to choose it.

    Returns:
        A histogram-normalized grid of equal bins.
    """
    low, high = y_range
    pad = POOL_PADDING * (high - low)
    start, stop = low - pad, high + pad
    union_start = min(grid.y_min for grid in member_grids)
    union_stop = max(grid.y_max for grid in member_grids)
    if max(start, union_start) < min(stop, union_stop):
        start, stop = max(start, union_start), min(stop, union_stop)
    if pool_bins is None:
        width = min(_median_width(grid, start, stop) for grid in member_grids)
        n_bins = MAX_POOL_BINS
        if math.isfinite(width):
            n_bins = math.ceil((stop - start) / width)
        pool_bins = min(max(n_bins, MIN_POOL_BINS), MAX_POOL_BINS)
    return grid_lib.Grid.linear(
        start, stop, pool_bins, normalization="histogram"
    )


def _median_width(grid: grid_lib.Grid, start: float, stop: float) -> float:
    """The median width of a grid's bins that overlap [start, stop]."""
    edges = grid.edges
    inside = (edges[1:] > start) & (edges[:-1] < stop)
    if not inside.any():
        return math.inf
    return float(np.median(grid.widths[inside]))


def _pool(
    parts: Iterable[distributions.Distribution],
    weights: _typing.FloatArray,
    pooling: Pooling,
    grid: grid_lib.Grid,
) -> distributions.Distribution:
    """The members' distributions of the same rows, pooled.

    Args:
        parts: One distribution per member, all with the same n_rows rows,
            in member order.
        weights: The members' weights, shape (n_members,), summing to one.
        pooling: ``"geometric"``, ``"linear"`` or ``"quantile"``.
        grid: The pooling grid.

    Returns:
        A :class:`~lazy.distributions.HistogramDistribution` on the pooling
        grid, or for the quantile pool a
        :class:`~lazy.distributions.QuantileDistribution` at
        :data:`QUANTILE_LEVELS`.
    """
    # Through map, which holds no member's distribution once its term is
    # made, where a generator expression would hold the last one.
    if pooling == "quantile":
        quantiles = functools.partial(_quantiles, grid=grid)
        locs = _pooled_sum(weights, map(quantiles, parts))
        return distributions.QuantileDistribution(QUANTILE_LEVELS, locs)
    edges = grid.edges
    if pooling == "linear":
        # The mixture restricted to the grid: the mass each member puts in
        # each bin, averaged before the row is renormalized.
        masses = functools.partial(_masses, edges=edges)
        return distributions.HistogramDistribution(
            edges, _pooled_sum(weights, map(masses, parts))
        )
    floor = LOG_FLOOR / (grid.y_max - grid.y_min)
    log_density = functools.partial(_log_density, grid=grid, floor=floor)
    log_pool = _pooled_sum(weights, map(log_density, parts))
    log_pool -= np.max(log_pool, axis=1, keepdims=True)
    pooled = np.exp(log_pool, out=log_pool)
    pooled *= grid.widths
    return distributions.HistogramDistribution(edges, pooled)


def _checked_member_proba(
    part: Any, classes: npt.NDArray[Any], ordered: bool
) -> _typing.FloatArray:
    """Checks one member's class distribution and returns its probabilities."""
    if not isinstance(part, distributions.CategoricalDistribution):
        raise RuntimeError(
            "a classifying pool expected CategoricalDistribution from every "
            f"member, got {type(part).__name__}"
        )
    if part.ordered != ordered or not np.array_equal(part.classes, classes):
        raise ValueError(
            "every member of a classifying pool must share classes_ and "
            "ordered_: "
            f"{(list(part.classes), part.ordered)} "
            f"!= {(list(classes), ordered)}"
        )
    return part.probabilities


def _pool_classes(
    parts: Iterable[Any],
    weights: _typing.FloatArray,
    pooling: Pooling,
    classes: npt.NDArray[Any],
    ordered: bool,
) -> _typing.FloatArray:
    """Pools members' class probabilities on the K-simplex.

    Args:
        parts: One :class:`~lazy.distributions.CategoricalDistribution` per
            member, all sharing ``classes`` and ``ordered``.
        weights: Member weights, shape (n_members,), summing to one.
        pooling: ``"geometric"`` (normalized weighted log-pool, floored at
            ``LOG_FLOOR / n_classes``) or ``"linear"`` (weighted mixture).
        classes: The pool's ``classes_``.
        ordered: Whether the pool's classes are ordered.

    Returns:
        Pooled probabilities, shape (n_rows, n_classes).
    """
    checked = functools.partial(
        _checked_member_proba, classes=classes, ordered=ordered
    )
    if pooling == "linear":
        return _pooled_sum(weights, map(checked, parts))
    floor = LOG_FLOOR / classes.size

    def log_probs(part: Any) -> _typing.FloatArray:
        return np.log(np.maximum(checked(part), floor))

    log_pool = _pooled_sum(weights, map(log_probs, parts))
    log_pool -= np.max(log_pool, axis=1, keepdims=True)
    pooled = np.exp(log_pool, out=log_pool)
    return pooled / pooled.sum(axis=1, keepdims=True)


def _pooled_sum(
    weights: _typing.FloatArray, terms: Iterable[_typing.FloatArray]
) -> _typing.FloatArray:
    """``sum(weight * term)`` over the members, as Python's ``sum`` gives it.

    ``sum`` starts from 0, which turns a sum of only -0.0 into 0.0; adding
    0.0 at the end does the same, so the bits match.
    """
    total = _arrays.weighted_sum(weights, terms)
    total += 0.0
    return total


def _masses(
    part: distributions.Distribution, edges: _typing.FloatArray
) -> _typing.FloatArray:
    """A member's masses in the pooling grid's bins, shape (n_rows, n_bins).

    A histogram on the pooling grid's own edges gives its renormalized
    masses directly, without the CDF's cumulative sums, which lose a small
    bin's precision.
    """
    if isinstance(part, distributions.HistogramDistribution) and np.array_equal(
        part.bins, edges
    ):
        return part.probabilities
    return part.histogramize(edges).masses


def _log_density(
    part: distributions.Distribution, grid: grid_lib.Grid, floor: float
) -> _typing.FloatArray:
    """A member's log density on the pooling grid, floored at ``floor``."""
    density = _masses(part, grid.edges) / grid.widths
    density += floor
    return np.log(density, out=density)


def _quantiles(
    part: distributions.Distribution, grid: grid_lib.Grid
) -> _typing.FloatArray:
    """A member's quantiles at :data:`QUANTILE_LEVELS`, shape (n_rows, k).

    Each is clipped to the pooling grid, where the levels 0 and 1 (the ends
    of a member's support, which reach far into the tails for a bar
    distribution) would otherwise stretch the pool's outermost thousandths
    across the whole range of the buckets. Exact within the grid, except for
    a mixture whose components' edges number more than
    ``_EXACT_PPF_MAX_EDGES`` (bagged buckets, each bag placing its own),
    which is read on the pooling grid's edges and its own outermost two.
    """
    if (
        isinstance(part, distributions.MixtureDistribution)
        and part.bins.size > _EXACT_PPF_MAX_EDGES
    ):
        bins = part.bins
        edges = np.unique(np.concatenate([bins[[0, -1]], grid.edges]))
        part = part.histogramize(edges)
    return np.clip(part.ppf(QUANTILE_LEVELS), grid.y_min, grid.y_max)
