# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""One entry point for every backend, chosen by name.

:class:`LazyModel` is the class most code should use. It takes the backend
name as its first argument and forwards everything else to that backend, so
switching between them is a string change rather than an import change::

    model = LazyModel("tabfm", n_estimators=4, n_dither=3)
    model = LazyModel("tabicl", n_estimators=8)
    model = LazyModel("tabpfn", n_estimators=8)
    model = LazyModel("limix", n_estimators=8)
    model = LazyModel("kumo", n_estimators=8)
    model = LazyModel("causilo", n_estimators=8)

    model.fit(X_train, y_train)
    pdfs = model.predict_proba(X_test, y_grid)
    y_pred = model.predict(X_test, method="mode")

The concrete classes (:class:`lazy.models.tabfm.TabFMHistogram`,
:class:`lazy.models.tabicl.TabICLQuantile`,
:class:`lazy.models.tabpfn.TabPFNBarDistribution`,
:class:`lazy.models.limix.LimiXBarDistribution`,
:class:`lazy.models.kumo.KumoQuantile`,
:class:`lazy.models.causilo.CausiloQuantile`) remain importable and behave
identically -- a fitted ``LazyModel`` holds one as ``estimator_`` and delegates
to it. Use the concrete class when you want its parameters documented at your
fingertips; use ``LazyModel`` when the backend is a configuration value, which
is the usual case in a benchmark loop or a config file.

Constructing a model does nothing but store its arguments, as scikit-learn
requires: no weights are downloaded, no GPU is touched, the backend package is
not imported and nothing is validated. The backend is built, and an unknown
backend name or a parameter it does not take is reported, at ``fit``.
"""

from __future__ import annotations

from collections.abc import Iterator
import inspect
from typing import Any, ClassVar

import pandas as pd
from sklearn import base as sklearn_base

from lazy import _typing
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy.models import _hub
from lazy.models import registry

__all__ = ["LazyClassifier", "LazyModel"]


class LazyModel(base.BaseDensityRegressor):
    """A model addressed by backend name.

    The backend's parameters are reachable by ordinary attribute access, and
    after ``fit`` so are its fitted attributes (``inference_``,
    ``regressor_``, ...), so ``model.n_estimators`` and ``model.inference_``
    work without reaching into ``estimator_`` yourself.

    ``get_params`` lists ``model``, ``y_grid`` and every parameter of the
    chosen backend, flattened, so :func:`sklearn.base.clone` and the search
    objects work with no prefix: ``GridSearchCV(model, {"n_dither": [1, 3]})``.

    Args:
        model: Which backend to use; one of :func:`lazy.list_estimators`,
            by default ``"tabpfn"`` (at its default version, TabPFN-3.5).
            Most backends want a GPU: on a machine where PyTorch sees no
            CUDA or MPS device, ``device="auto"`` falls back to the CPU and
            ``fit`` warns unless the backend is CPU-friendly (``"tabicl"``)
            or runs a CPU-friendly version (``"kumo"`` at
            ``version="v1-small"``, ``"tabpfn"`` at ``version="v3.5-fast"``,
            ``"causilo"`` at ``version="v1.0"``). ``"tabfm"`` builds the
            density from a hierarchy of in-context classifiers, ``"tabicl"``,
            ``"kumo"`` and ``"causilo"`` from a quantile regression head,
            ``"tabpfn"`` and ``"limix"`` from the bucket masses TabPFN and
            LimiX-2 predict natively.
        y_grid: Default output grid for this model: a
            :class:`lazy.grid.Grid`, an array of bin centers, or ``None``
            for the backend's native grid (its ``native_grid_`` after fit).
            Every prediction method takes a ``y_grid`` that overrides it
            per call.
        **params: Passed straight to the backend's constructor. See
            :class:`lazy.models.tabfm.TabFMHistogram`,
            :class:`lazy.models.tabicl.TabICLQuantile`,
            :class:`lazy.models.tabpfn.TabPFNBarDistribution`,
            :class:`lazy.models.limix.LimiXBarDistribution`,
            :class:`lazy.models.kumo.KumoQuantile` and
            :class:`lazy.models.causilo.CausiloQuantile` for what each
            accepts; a name the backend does not take raises ``TypeError``
            at ``fit``, naming the class.

    Attributes:
        estimator_: The fitted backend every prediction is delegated to, a
            :class:`lazy.base.BaseDensityRegressor`.

    Examples:
        >>> model = LazyModel("tabfm", n_estimators=4, n_dither=3)
        >>> model.name_
        'tabfm:v1.0'
        >>> model.n_dither
        3
        >>> LazyModel("tabicl", n_estimators=16).get_params()["n_estimators"]
        16
        >>> LazyModel("tabpfn", version="v2.5").name_
        'tabpfn:v2.5'
    """

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        model: str = "tabpfn",
        *,
        y_grid: grid_lib.GridLike = None,
        **params: Any,
    ):
        self.model = model
        self.y_grid = y_grid
        # The backend's own parameters, exactly as given. They cannot be
        # attributes of their own: scikit-learn allows only names from this
        # signature, and which names a backend takes depends on `model`.
        self._params = params

    # -- naming ------------------------------------------------------------

    @property
    def name_(self) -> str:
        """The name asked for and its version, as ``"<backend>:<version>"``.

        Built from ``self.model`` rather than delegated, so the label is the
        name the caller used; the version is appended because a row saying
        only ``tabpfn`` would not say which model produced it. A backend with
        no ``version`` parameter is labeled by name alone.
        """
        version = self.get_params().get("version")
        return f"{self.model}:{version}" if version else str(self.model)

    # Parameters the repr leaves out at these values, beside the backend's
    # defaults.
    _repr_defaults: ClassVar[dict[str, Any]] = {}

    def __repr__(self) -> str:
        defaults = {
            **(_backend_defaults(self.model) or {}),
            **self._repr_defaults,
        }
        params = {
            k: v
            for k, v in sorted(self._params.items())
            if not _is_default(v, defaults, k)
        }
        if self.y_grid is not None:
            params = {"y_grid": self.y_grid, **params}
        inner = ", ".join(f"{k}={v!r}" for k, v in params.items())
        return (
            f"{type(self).__name__}({self.model!r}"
            f"{', ' + inner if inner else ''})"
        )

    # -- delegation --------------------------------------------------------

    def _fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        self._fit_backend(X, y, {})

    def _fit_classes(self, X: pd.DataFrame, y: _typing.IntArray) -> None:
        # The backend gets the codes, as classes whatever their type; this
        # wrapper keeps the labels and applies any non-"context" class_prior.
        params: dict[str, Any] = {"task": "classification"}
        if "class_prior" in self._build().get_params(deep=False):
            params["class_prior"] = "context"
        self._fit_class_prior = getattr(self, "class_prior", "context")
        self._fit_backend(X, y, params)

    @property
    def provenance_(self) -> dict[str, Any]:
        """The fitted backend's ``provenance_``, with wrapper overrides.

        Raises:
            AttributeError: If unfitted or the backend sets no
                ``provenance_``.
        """
        state = self.__dict__
        if "estimator_" not in state or not hasattr(
            state["estimator_"], "provenance_"
        ):
            raise AttributeError(
                f"neither {type(self).__name__} nor its backend has provenance_"
            )
        provenance = dict(state["estimator_"].provenance_)
        if self._classifies():
            provenance["class_prior"] = state.get(
                "_fit_class_prior", getattr(self, "class_prior", "context")
            )
        return provenance

    def _fit_backend(
        self,
        X: pd.DataFrame,
        y: _typing.FloatArray | _typing.IntArray,
        params: dict[str, Any],
    ) -> None:
        """Builds the backend, with ``params`` over this model's, and fits it.

        Args:
            X: Validated features, shape (n_samples, n_features).
            y: The targets, or the classes' codes, shape (n_samples,).
            params: Parameters to set on the backend before it fits.
        """
        estimator = self._build()
        # The backend gets this wrapper's codes, and which columns hold them.
        if "categorical_features" in estimator.get_params(deep=False):
            estimator.set_params(categorical_features=self.is_categorical_)
        estimator.set_params(**params)
        # Unnamed features reach the backend unnamed, so that its fitted
        # attributes (and hence this wrapper's) keep scikit-learn's meaning.
        named = "feature_names_in_" in vars(self)
        estimator.fit(X if named else X.to_numpy(), y)
        # Only once it is fitted, so that a failed fit never leaves an
        # unfitted backend to delegate to.
        self.estimator_ = estimator

    def _has_class_head(self) -> bool:
        """Whether the backend classifies."""
        return self._build()._has_class_head()  # noqa: SLF001 - its own hook.

    def _predict_class_proba(self, X: pd.DataFrame) -> _typing.FloatArray:
        return self.estimator_._predict_class_proba(X)  # noqa: SLF001 - delegate.

    def _predict_pdf(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        # Validation already ran in this wrapper, so the backend's hook is
        # called directly rather than through its public method.
        return self.estimator_._predict_pdf(X, grid)  # noqa: SLF001 - delegate.

    def _density_blocks(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> Iterator[tuple[slice, _typing.FloatArray]]:
        """The backend's densities a block at a time, under its one bar."""
        return self.estimator_._density_blocks(X, grid)  # noqa: SLF001 - delegate.

    def _predict_distribution(
        self, X: pd.DataFrame
    ) -> distributions.Distribution:
        return self.estimator_._predict_distribution(X)  # noqa: SLF001 - delegate.

    def _distribution_chunks(
        self, X: pd.DataFrame
    ) -> Iterator[distributions.Distribution]:
        return self.estimator_._distribution_chunks(X)  # noqa: SLF001 - delegate.

    def _default_grid(self) -> grid_lib.Grid:
        # The backend has already resolved its default (native or not).
        return self.estimator_.grid_

    def _build(self) -> base.BaseDensityRegressor:
        """Returns the unfitted backend these parameters describe, validated.

        Raises:
            UnknownNameError: If ``model`` is not a registered backend.
            TypeError: If the backend does not take one of the parameters.
        """
        if self.model not in registry.ESTIMATORS:
            raise _hub.unknown_name(
                "backend",
                self.model,
                registry.list_estimators(),
                argument="model",
            )
        cls = registry.ESTIMATORS[self.model]
        defaults = _constructor_defaults(cls)
        unknown = sorted(set(self._params) - set(defaults))
        if unknown:
            raise TypeError(
                f"{cls.__name__} does not take "
                f"{', '.join(map(repr, unknown))}; "
                f"its parameters are {sorted(defaults)}"
            )
        return cls(y_grid=self.y_grid, **self._params)

    def __getattr__(self, name: str) -> Any:
        """Exposes the backend's parameters and fitted attributes.

        Only reached for names this object does not define. Reads
        ``__dict__`` directly, so that a half-built object -- during
        unpickling, say -- raises ``AttributeError`` rather than recursing.

        Args:
            name: The attribute looked up.

        Returns:
            For a backend parameter, its value as last given (by the
            constructor or :meth:`set_params`), or its default -- even after
            ``fit``, so a parameter set since reads back as set. For
            anything else, the fitted backend's attribute.

        Raises:
            AttributeError: If neither this object nor its backend has it.
        """
        state = self.__dict__
        if (
            name.startswith("_")
            or "model" not in state
            or "_params" not in state
        ):
            raise AttributeError(name)
        if name in state["_params"]:
            return state["_params"][name]
        defaults = _backend_defaults(state["model"]) or {}
        if name in defaults:
            return defaults[name]
        if "estimator_" in state:
            try:
                return getattr(state["estimator_"], name)
            except AttributeError:
                pass
        backend = registry.ESTIMATORS.get(state["model"])
        if backend is None:
            raise AttributeError(f"LazyModel has no attribute {name!r}")
        raise AttributeError(
            f"neither LazyModel nor {backend.__name__} has attribute {name!r}"
        )

    # -- scikit-learn parameter protocol -----------------------------------
    #
    # `BaseEstimator` reads parameter names off `__init__`, which here ends in
    # `**params` and so would hide every backend parameter from `get_params`,
    # breaking `clone` and every search object. Both methods are therefore
    # implemented directly, flattening the backend's parameters into this
    # one's.

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Returns ``model`` and ``y_grid`` plus everything the backend takes.

        Args:
            deep: Accepted for scikit-learn compatibility and ignored: the
                backend's parameters are always flattened into this model's.

        Returns:
            Parameter name to value, the backend's defaults filled in.
        """
        del deep  # Unused; there are no nested estimators to descend into.
        params: dict[str, Any] = {"model": self.model}
        params.update(_backend_defaults(self.model) or {})
        params.update(self._params)
        params["y_grid"] = self.y_grid
        return params

    def set_params(self, **params: Any) -> LazyModel:
        """Sets parameters, carrying what it can over when ``model`` changes.

        Switching backend keeps every parameter set so far that the new
        backend also takes -- except ``version``, which names the old
        backend's weights -- and drops the rest; a value equal to the old
        backend's default is not carried either, so the new backend's own
        default applies. The other parameters of this call are then set
        on top. So a search over ``{"model": [...]}`` keeps the fixed
        settings it was given (``n_estimators``, ``device``, ...) for every
        backend it tries.

        Args:
            **params: New values for ``model``, ``y_grid`` or any parameter
                of the backend.

        Returns:
            This model.

        Raises:
            ValueError: If the backend does not take one of ``params``.
        """
        if "y_grid" in params:
            self.y_grid = params.pop("y_grid")
        model = params.pop("model", self.model)
        # `is` first, since == is elementwise for an array.
        if model is not self.model and not (
            isinstance(model, str) and model == self.model
        ):
            old_defaults = _backend_defaults(self.model) or {}
            new_defaults = _backend_defaults(model)
            kept = {
                name: value
                for name, value in self._params.items()
                if name != "version"
                and (new_defaults is None or name in new_defaults)
                and not _is_default(value, old_defaults, name)
            }
            self.model = model
            self._params = kept
        defaults = _backend_defaults(self.model)
        if defaults is not None:
            for name in params:
                if name not in defaults:
                    valid = sorted(["model", "y_grid", *defaults])
                    raise ValueError(
                        f"invalid parameter {name!r} for "
                        f"LazyModel({self.model!r}); "
                        f"valid parameters are {valid}"
                    )
        self._params = {**self._params, **params}
        return self


def _is_default(value: Any, defaults: dict[str, Any], name: str) -> bool:
    """Whether ``value`` is the default of parameter ``name``, if it has one."""
    if name not in defaults:
        return False
    try:
        return bool(value == defaults[name])
    except (TypeError, ValueError):  # An array, say, with no single truth.
        return False


def _constructor_defaults(
    cls: type[base.BaseDensityRegressor],
) -> dict[str, Any]:
    """Returns ``{name: default}`` for ``cls``'s parameters but ``y_grid``."""
    return {
        name: parameter.default
        for name, parameter in inspect.signature(
            cls.__init__
        ).parameters.items()
        if name not in ("self", "y_grid")
        and parameter.kind
        not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
    }


def _backend_defaults(model: object) -> dict[str, Any] | None:
    """Returns ``{name: default}`` for a backend's parameters but ``y_grid``.

    Args:
        model: The backend name, which may not be registered.

    Returns:
        The defaults, or ``None`` for a name that is not a registered backend,
        which is not an error until :meth:`LazyModel.fit`.
    """
    cls = registry.ESTIMATORS.get(model) if isinstance(model, str) else None
    if cls is None:
        return None
    return _constructor_defaults(cls)


class LazyClassifier(sklearn_base.ClassifierMixin, LazyModel):
    """A model addressed by backend name, that classifies.

    :class:`LazyModel` with ``task="classification"``, tagged as a
    classifier before it is fitted, so that scikit-learn's tools treat it
    as one: :func:`sklearn.base.is_classifier` is true,
    :func:`~sklearn.model_selection.cross_val_score` splits it with
    stratified folds, and the meta-estimators that need a classifier take
    it. Every label type fits: strings, booleans, integers, a pandas
    categorical. :meth:`~lazy.base.BaseDensityRegressor.predict` returns
    labels of ``classes_``,
    :meth:`~lazy.base.BaseDensityRegressor.predict_proba` each class's
    probability in that order, and :meth:`score` minus the class CDE loss
    (:func:`lazy.metrics.class_cde_loss`), as a regressor's is minus its
    CDE loss; not the accuracy of scikit-learn's classifiers.

    Args:
        model: Which backend to use, as in :class:`LazyModel`. Each
            backend states how many classes it takes, in its
            ``max_classes``; a target with more fails before any weights
            load.
        y_grid: Accepted as :class:`LazyModel` accepts it; a classifier
            answers on its classes, never on a grid.
        **params: Passed to the backend's constructor, as in
            :class:`LazyModel`. ``task`` is ``"classification"``, and may
            be no other.

    Attributes:
        estimator_: The fitted backend every prediction is delegated to.
        classes_: The labels ``fit`` saw, in the order of the columns of
            :meth:`~lazy.base.BaseDensityRegressor.predict_proba`.

    Examples:
        >>> from sklearn import base
        >>> base.is_classifier(LazyClassifier("tabicl"))
        True
        >>> LazyClassifier("tabicl").get_params()["task"]
        'classification'
    """

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        model: str = "tabpfn",
        *,
        y_grid: grid_lib.GridLike = None,
        **params: Any,
    ):
        super().__init__(
            model, y_grid=y_grid, **{"task": "classification", **params}
        )

    # The repr leaves out the task a classifier always has.
    _repr_defaults: ClassVar[dict[str, Any]] = {"task": "classification"}

    def __sklearn_tags__(self) -> sklearn_base.Tags:
        """scikit-learn's tags: a classifier that accepts NaN features.

        Returns:
            A classifier's tags, with ``allow_nan``.
        """
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        tags.classifier_tags = sklearn_base.ClassifierTags()
        tags.regressor_tags = None
        return tags

    def _requested_task(self) -> str:
        """``"classification"``, the only task a classifier takes.

        Raises:
            ValueError: If ``task`` is another.
        """
        task = super()._requested_task()
        if task != "classification":
            raise ValueError(
                "LazyClassifier classifies, so task must be 'classification'"
                f", got {task!r}; LazyModel takes the other tasks"
            )
        return task

    def score(  # noqa: GS030 - scikit-learn's X, y.
        self,
        X: Any,
        y: Any,
        y_grid: grid_lib.GridLike = None,
        *,
        unseen: metrics.Unseen = "raise",
    ) -> float:
        """Minus the class CDE loss, in place of scikit-learn's accuracy.

        Args:
            X: Features, shape (n_samples, n_features).
            y: The true labels, shape (n_samples,).
            y_grid: Must be None: a classifier answers on its classes.
            unseen: What to do with a label outside ``classes_``, one of
                :data:`lazy.metrics.UNSEEN`.

        Returns:
            Minus :func:`lazy.metrics.class_cde_loss`; higher is better.
        """
        return LazyModel.score(self, X, y, y_grid, unseen=unseen)
