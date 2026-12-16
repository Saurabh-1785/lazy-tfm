# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A scikit-learn pipeline that keeps a model's density methods.

:class:`sklearn.pipeline.Pipeline` chains transformers before an estimator.
It has none of a model's methods beyond ``predict``, ``predict_proba`` and
``score``, takes their ``method`` and ``y_grid`` by name only, and its
``score`` drops ``y_grid``. :class:`LazyPipeline` defines every prediction
method of :class:`~lazy.base.BaseDensityRegressor` with the model's own
signature, so that a model behind preprocessing steps answers as it does
alone::

    model = lazy.make_pipeline(preprocessing.StandardScaler(), LazyModel())
    model.fit(X_train, y_train)

    lo, med, hi = model.predict_quantiles(X_test, [0.16, 0.5, 0.84]).T
    model.score(X_test, y_test, grid)

Each of these methods transforms ``X`` with every step but the last and
calls the last step, the model, on the result. Everything else is
scikit-learn's: ``clone``, ``get_params``, ``set_params``, slicing, caching
with ``memory``, and the ``<step>__<parameter>`` names a search uses.

``fit`` adds one thing to scikit-learn's. A step that must train through
the model after it, which a scikit-learn step never sees, declares
``trains_through_model`` and implements ``_fit_through(X, y, later,
model)``, which gives its table of every row of ``X`` and may set
``context_rows_``, the positions of the rows that the model may read as its
context. :meth:`LazyPipeline.fit` fits the steps, calls the hook on the
context as the step takes it, then fits the later steps again and the model
on what the trained step gives of those rows. Unless ``fit`` is given
parameters, the model is fitted only then, not also before the training.
The adaptive reducer of :class:`~lazy.encoders.Tabularizer` is such a
step.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import inspect
from typing import Any
import warnings

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import base as sklearn_base
from sklearn import pipeline as sklearn_pipeline
from sklearn import utils as sklearn_utils
from sklearn.utils import metadata_routing
from sklearn.utils import metaestimators
from sklearn.utils import validation

from lazy import _inputs
from lazy import _typing
from lazy import _warnings
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics

__all__ = ["LazyPipeline", "make_pipeline"]

# The methods of a pipeline that predict; LazyPipeline routes no metadata
# through them.
_PREDICTING = (
    "decision_function",
    "predict",
    "predict_log_proba",
    "predict_proba",
    "score",
)

# What the steps accept as features is theirs to say: a table, or the raw
# items (images, text) that an encoder step turns into one.
_Features = Any


def _context_rows(
    steps: Sequence[Any], rows: _typing.IntArray
) -> _typing.IntArray:
    """The rows that a model after fitted steps reads as its context.

    A step that trains through the model may leave it some rows alone,
    those whose columns it did not fit to their own targets: the positions
    of its fit's rows in ``context_rows_``, as a ``Tabularizer`` that kept
    its network sets them.

    Args:
        steps: The fitted steps, each fitted on every row of the context.
        rows: The positions of the context's rows that are left so far.

    Returns:
        Those of ``rows`` that every step leaves, sorted.
    """
    for step in steps:
        rows = np.intersect1d(rows, getattr(step, "context_rows_", rows))
    return rows


def _last_step_has(name: str) -> Callable[[LazyPipeline], bool]:
    """A check that a pipeline's last step has the method ``name``."""

    def check(pipe: LazyPipeline) -> bool:
        """Whether the last step of ``pipe`` has the method."""
        return hasattr(pipe.steps[-1][1], name)

    return check


class LazyPipeline(sklearn_pipeline.Pipeline):
    """A pipeline whose last step is a density model, with its methods.

    The parameters, attributes and fitting are those of
    :class:`sklearn.pipeline.Pipeline`. Every prediction method of
    :class:`~lazy.base.BaseDensityRegressor` is defined here with the
    model's own signature, and is the last step's method of the same name
    on the features that the earlier steps transformed. The last step may
    be any estimator with those methods, another ``LazyPipeline`` included;
    a method that the last step lacks is absent here too, as in
    scikit-learn. The model's attributes stay on the model,
    ``pipe[-1].grid_``, except two that describe the whole pipeline:
    :attr:`name_` and :attr:`provenance_`.

    Each of these methods raises :class:`sklearn.exceptions.NotFittedError`
    before ``fit``. Under scikit-learn's metadata routing they take no
    metadata (see :meth:`get_metadata_routing`).
    """

    def fit(self, X: _Features, y: Any = None, **params: Any) -> LazyPipeline:  # noqa: GS030 - scikit-learn's X, y.
        """Fits every step, then each step that trains through the model.

        If a step trains through the model, ``y`` is checked first, and,
        unless ``params`` are given, the model is fitted once, after the
        training, on what the trained step gives of the rows it leaves the
        model as its context (a Tabularizer's ``context_rows_``).

        Args:
            X: Features as the first step takes them, n_samples rows.
            y: The targets, shape (n_samples,).
            **params: Parameters of the steps' ``fit``, as
                :meth:`sklearn.pipeline.Pipeline.fit` takes them. The fits
                that follow a step trained through the model do not get
                them again.

        Returns:
            The pipeline itself.

        Raises:
            ValueError: If a step trains through the model and ``y`` is
                not finite target values, one per row; or as such a step
                raises it: a later step with no forward, say, or a model
                with no differentiable forward pass.
        """
        trained = [
            index
            for index, (_, step) in enumerate(self.steps[:-1])
            if getattr(step, "trains_through_model", False)
        ]
        if not trained:
            y = _aligned_targets(self.steps, X, y)
            return super().fit(X, y, **params)
        classifies = _resolves_to_classes(self.steps[-1][1], y)
        if classifies:
            encoded = _inputs.encode_classes(y, len(X))
            targets: Any = pd.Categorical.from_codes(
                encoded.codes,
                categories=pd.Index(encoded.classes),
                ordered=encoded.ordered,
            )
            fit_y: Any = targets
        else:
            targets = _inputs.check_target(y, len(X))
            fit_y = y
        model = self.steps[-1]
        try:
            if not params:
                # The model is fitted once, after the training. Metadata
                # routed to it needs it in place.
                self.steps[-1] = (model[0], "passthrough")
            try:
                super().fit(X, fit_y, **params)
            finally:
                self.steps[-1] = model
            # The rows that the model reads as its context.
            rows = np.arange(len(targets))
            for index in trained:
                step = self.steps[index][1]
                later = [
                    inner
                    for _, inner in self.steps[index + 1 : -1]
                    if inner is not None and inner != "passthrough"
                ]
                table = step._fit_through(  # noqa: SLF001 - the hook of such a step.
                    self._through(X, index), targets, later, model[1]
                )
                rows = _context_rows([step], rows)
                table = sklearn_utils._safe_indexing(table, rows)  # noqa: SLF001 - scikit-learn's indexing of a table's rows.
                for inner in later:
                    table = inner.fit_transform(table, targets[rows])
            model[1].fit(table, targets[rows])
        except Exception:
            # A failed fit leaves the pipeline unfitted: the steps from the
            # first trained one on are replaced by unfitted copies.
            self.steps[trained[0] :] = [
                (name, sklearn_base.clone(inner))
                if hasattr(inner, "get_params")
                else (name, inner)
                for name, inner in self.steps[trained[0] :]
            ]
            raise
        return self

    def get_metadata_routing(self) -> metadata_routing.MetadataRouter:
        """scikit-learn's routing, without the methods that predict.

        A search or ``cross_validate`` therefore routes metadata to ``fit``
        alone.

        Returns:
            The routing of :class:`sklearn.pipeline.Pipeline`, in which
            ``predict``, ``predict_proba``, ``score`` and the other methods
            that predict route no metadata to any step.
        """
        inherited = super().get_metadata_routing()
        router = metadata_routing.MetadataRouter(owner=inherited.owner)
        for name, pair in inherited:
            mapping = metadata_routing.MethodMapping()
            for route in pair.mapping:
                if route.caller not in _PREDICTING:
                    mapping.add(caller=route.caller, callee=route.callee)
            router.add(method_mapping=mapping, **{name: pair.router})
        return router

    @property
    def name_(self) -> str:
        """The step names and the model's ``name_``, joined by ``+``.

        For example ``"tabularizer+tabpfn:v3.5"``.
        """
        return "+".join([*self._step_names(), self.steps[-1][1].name_])

    @property
    def provenance_(self) -> dict[str, Any]:
        """The step names and the model's ``provenance_``, as a dict.

        Its keys are ``"steps"`` and ``"model"``, and ``"trained"`` if a
        step was trained through the model: by its name, what it kept,
        such as a Tabularizer's ``kept_`` (``"network"`` or
        ``"default"``).

        Raises:
            AttributeError: If the model has no ``provenance_``, as before
                ``fit``.
        """
        found = {
            "steps": self._step_names(),
            "model": self.steps[-1][1].provenance_,
        }
        trained = {
            name: step.kept_
            for name, step in self.steps[:-1]
            if hasattr(step, "kept_")
        }
        if trained:
            found["trained"] = trained
        return found

    def _step_names(self) -> list[str]:
        """The names of the steps before the model."""
        return [name for name, _ in self.steps[:-1]]

    def _features(self, X: _Features) -> _Features:  # noqa: GS030 - scikit-learn's X, y.
        """``X`` as the last step sees it, after every earlier step.

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        validation.check_is_fitted(self)
        if np.shape(X)[0] == 0:
            raise ValueError(
                f"Found array with 0 sample(s) (shape={np.shape(X)}) while a "
                f"minimum of 1 is required by {type(self).__name__}."
            )
        return self._through(X, len(self.steps) - 1)

    def _through(self, X: _Features, stop: int) -> _Features:  # noqa: GS030 - scikit-learn's X.
        """``X`` after the first ``stop`` steps, the skipped ones aside."""
        for _, step in self.steps[:stop]:
            if step is not None and step != "passthrough":
                X = step.transform(X)
        return X

    @metaestimators.available_if(_last_step_has("predict"))
    def predict(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        method: str = _warnings.POINT_DEFAULT,
        y_grid: grid_lib.GridLike = None,
    ) -> npt.NDArray[Any]:
        """One value per row, reducing each density by ``method``.

        Args:
            X: Features as the first step takes them, n_samples rows.
            method: One of :data:`~lazy.base.POINT_ESTIMATORS`. The default
                is ``"mode"`` until lazy 0.8.0, which changes it to
                ``"median"``; leaving it out warns.
            y_grid: The grid to evaluate on; ``None`` for the model's
                default.

        Returns:
            Point estimates, shape (n_samples,). A classifier returns labels
            of ``classes_``.

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        return self.steps[-1][1].predict(self._features(X), method, y_grid)

    @metaestimators.available_if(_last_step_has("predict_proba"))
    def predict_proba(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Conditional densities on ``y_grid``, or class probabilities.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y_grid: The grid to evaluate on; ``None`` for the model's
                default. A classifier takes only ``None``.

        Returns:
            Normalized densities, shape (n_samples, n_bins); a
            classifier's class probabilities, shape (n_samples, n_classes).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        return self.steps[-1][1].predict_proba(self._features(X), y_grid)

    @metaestimators.available_if(_last_step_has("predict_log_proba"))
    def predict_log_proba(self, X: _Features) -> _typing.FloatArray:  # noqa: GS030 - scikit-learn's X, y.
        """A classifier's log class probabilities.

        Args:
            X: Features as the first step takes them, n_samples rows.

        Returns:
            The logarithms of ``predict_proba``, shape
            (n_samples, n_classes).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        return self.steps[-1][1].predict_log_proba(self._features(X))

    @metaestimators.available_if(_last_step_has("predict_set"))
    def predict_set(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, coverage: float = base.DEFAULT_COVERAGE
    ) -> _typing.BoolArray:
        """A classifier's credible set of classes for each row.

        Args:
            X: Features as the first step takes them, n_samples rows.
            coverage: The probability the set must reach, in (0, 1).

        Returns:
            Which classes are in each row's set, shape
            (n_samples, n_classes).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        return self.steps[-1][1].predict_set(self._features(X), coverage)

    @metaestimators.available_if(_last_step_has("predict_pdf"))
    def predict_pdf(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Alias of ``predict_proba``: densities on ``y_grid``.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y_grid: The grid to evaluate on; ``None`` for the model's
                default.

        Returns:
            Normalized densities, shape (n_samples, n_bins).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        return self.steps[-1][1].predict_pdf(self._features(X), y_grid)

    @metaestimators.available_if(_last_step_has("predict_cdf"))
    def predict_cdf(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, y_grid: grid_lib.GridLike = None
    ) -> _typing.FloatArray:
        """Each row's cumulative distribution at the centers of ``y_grid``.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y_grid: The grid whose bin centers to evaluate at; ``None`` for
                the model's default.

        Returns:
            The probability below each bin center, shape (n_samples, n_bins).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        return self.steps[-1][1].predict_cdf(self._features(X), y_grid)

    @metaestimators.available_if(_last_step_has("predict_distribution"))
    def predict_distribution(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features
    ) -> distributions.Distribution | distributions.CategoricalDistribution:
        """The model's native per-row distributions, on no grid.

        Args:
            X: Features as the first step takes them, n_samples rows.

        Returns:
            One distribution per row of ``X``.

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        return self.steps[-1][1].predict_distribution(self._features(X))

    @metaestimators.available_if(_last_step_has("predict_quantiles"))
    def predict_quantiles(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        quantiles: npt.ArrayLike = (0.16, 0.5, 0.84),
    ) -> npt.NDArray[Any]:
        """Quantiles of each row's native distribution.

        Args:
            X: Features as the first step takes them, n_samples rows.
            quantiles: Cumulative probabilities within [0, 1], a scalar or
                shape (k,).

        Returns:
            The value or label at each level, shape (n_samples, k).

        Raises:
            ValueError: If ``X`` has no rows, or ``quantiles`` is not a
                scalar or 1-D array within [0, 1]; no step has run.
        """
        validation.check_is_fitted(self)
        quantiles = _inputs.check_levels(quantiles, name="quantiles")
        return self.steps[-1][1].predict_quantiles(self._features(X), quantiles)

    @metaestimators.available_if(_last_step_has("predict_interval"))
    def predict_interval(  # noqa: GS030 - scikit-learn's X, y.
        self, X: _Features, coverage: float = 0.95
    ) -> npt.NDArray[Any]:
        """The central interval holding ``coverage`` of each row's probability.

        Args:
            X: Features as the first step takes them, n_samples rows.
            coverage: The probability inside the interval, in (0, 1).

        Returns:
            The lower and upper bounds, shape (n_samples, 2).

        Raises:
            ValueError: If ``X`` has no rows, or ``coverage`` does not lie
                in (0, 1); no step has run.
        """
        validation.check_is_fitted(self)
        _inputs.check_coverage(coverage, name="coverage")
        return self.steps[-1][1].predict_interval(self._features(X), coverage)

    @metaestimators.available_if(_last_step_has("predict_pit"))
    def predict_pit(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        *,
        random_state: int | np.random.Generator | None = 0,
    ) -> _typing.FloatArray:
        """Each row's probability integral transform, ``F_i(y_i)``.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y: Finite target values or ordinal class labels, shape
                (n_samples,).
            random_state: Seed or NumPy generator for ordinal discrete PIT.

        Returns:
            The PIT values, within [0, 1], shape (n_samples,).

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        last = self.steps[-1][1]
        features = self._features(X)
        if isinstance(last, (base.BaseDensityRegressor, LazyPipeline)) or (
            "random_state" in inspect.signature(last.predict_pit).parameters
        ):
            return last.predict_pit(features, y, random_state=random_state)
        return last.predict_pit(features, y)

    @metaestimators.available_if(_last_step_has("evaluate"))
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

        Args:
            X: Features as the first step takes them, n_samples rows.
            y: Finite true target values, shape (n_samples,).
            method: The point estimate to score, one of
                :data:`~lazy.base.POINT_ESTIMATORS`. The default is
                ``"mode"`` until lazy 0.8.0, which changes it to
                ``"median"``; leaving it out warns.
            y_grid: The grid to evaluate on; ``None`` for the model's
                default.
            scale: How the point metrics scale residuals; see
                :func:`lazy.metrics.point_metrics`.
            unseen: What a classifier does with a label outside its
                classes, one of :data:`lazy.metrics.UNSEEN`.

        Returns:
            The one-row table of
            :meth:`BaseDensityRegressor.evaluate
            <lazy.base.BaseDensityRegressor.evaluate>`, labeled with the
            model's ``name_``.

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        return self.steps[-1][1].evaluate(
            self._features(X), y, method, y_grid, scale=scale, unseen=unseen
        )

    @metaestimators.available_if(_last_step_has("score"))
    def score(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        y_grid: grid_lib.GridLike = None,
        *,
        unseen: metrics.Unseen = "raise",
    ) -> float:
        """Negative conditional-density-estimate loss; higher is better.

        Args:
            X: Features as the first step takes them, n_samples rows.
            y: Finite true target values, shape (n_samples,); a
                classifier's true labels.
            y_grid: The grid to score on; ``None`` for the model's default.
            unseen: What a classifier does with a label outside its
                classes, one of :data:`lazy.metrics.UNSEEN`.

        Returns:
            Minus :func:`lazy.metrics.cde_loss`; a classifier's minus
            :func:`lazy.metrics.class_cde_loss`.

        Raises:
            ValueError: If ``X`` has no rows; no step has run.
        """
        return self.steps[-1][1].score(
            self._features(X), y, y_grid, unseen=unseen
        )

    @metaestimators.available_if(_last_step_has("_row_scores"))
    def _row_scores(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: _Features,
        y: npt.ArrayLike,
        y_grid: grid_lib.GridLike,
        names: Sequence[str],
    ) -> base.RowScores:
        """The model's per-row scores of ``X``, for ``density_scorer``."""
        return self.steps[-1][1]._row_scores(  # noqa: SLF001 - delegate.
            self._features(X), y, y_grid, names
        )


def _final_model(estimator: Any) -> Any:
    """The final estimator behind any nested :class:`LazyPipeline`."""
    while isinstance(estimator, LazyPipeline):
        estimator = estimator.steps[-1][1]
    return estimator


def _resolves_to_classes(estimator: Any, y: Any) -> bool:
    """Whether ``estimator`` would fit ``y`` as classes, without warning."""
    end = _final_model(estimator)
    if not isinstance(end, base.BaseDensityRegressor) or y is None:
        return False
    requested = end._requested_task()  # noqa: SLF001 - package-internal contract.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (_warnings.LazyWarning, FutureWarning))
        resolved = _inputs.resolve_task(
            requested,
            y,
            takes_task=end._takes_task(),  # noqa: SLF001 - package-internal contract.
        )
    if requested == "auto" and _inputs.is_boolean(y):
        return bool(end._has_class_head())  # noqa: SLF001 - package-internal contract.
    return resolved == "classification"


def _aligned_targets(  # noqa: GS030 - scikit-learn's X, y.
    steps: Sequence[tuple[str, Any]], X: _Features, y: Any
) -> Any:
    """Marks explicit-classifier integer targets as categorical for Tabularizer.

    When the final model sets ``task="classification"`` (such as
    ``LazyClassifier``) and an earlier step is a ``Tabularizer`` (which reads
    integers as numbers unless wrapped), encoding valid 1-D targets as a pandas
    ``Categorical`` preserves exact class labels while making ``table="corr"``
    use categorical association rather than rank correlation.
    """
    if y is None or _inputs.are_classes(y):
        return y
    has_tabularizer = any(
        hasattr(step, "_table_owners")
        for _, step in steps[:-1]
        if step is not None and step != "passthrough"
    )
    if not has_tabularizer:
        return y
    end = _final_model(steps[-1][1])
    if (
        not isinstance(end, base.BaseDensityRegressor)
        or end._requested_task() != "classification"  # noqa: SLF001 - package-internal contract.
    ):
        return y
    try:
        n_rows = len(X)
        encoded = _inputs.encode_classes(y, n_rows, warn=False)
    except (ValueError, TypeError):
        return y
    return pd.Categorical.from_codes(
        encoded.codes,
        categories=pd.Index(encoded.classes),
        ordered=encoded.ordered,
    )


def make_pipeline(
    *steps: Any,
    memory: Any = None,
    transform_input: list[str] | None = None,
    verbose: bool = False,
) -> LazyPipeline:
    """A :class:`LazyPipeline` of ``steps``, each named after its class.

    The counterpart of :func:`sklearn.pipeline.make_pipeline`, which names
    the steps the same way.

    Args:
        *steps: The transformers, in order, and then the model.
        memory: Where to cache the fitted transformers; see
            :class:`sklearn.pipeline.Pipeline`.
        transform_input: Names of the ``fit`` metadata that the earlier
            steps transform before the model gets them; see
            :class:`sklearn.pipeline.Pipeline`.
        verbose: Whether to print the time each step takes to fit.

    Returns:
        The unfitted pipeline.
    """
    named = sklearn_pipeline.make_pipeline(*steps).steps
    return LazyPipeline(
        named, transform_input=transform_input, memory=memory, verbose=verbose
    )
