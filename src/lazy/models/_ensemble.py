# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The uniform feature layer every foundation-model backend is built on.

Every backend takes the same parameters (:data:`UNIFORM_PARAMS`), with the
same defaults (:data:`UNIFORM_DEFAULTS`; only ``version`` differs), and means
the same thing by them. The "One interface for every model" page of the
documentation (``docs/guide/interface.md``) states that meaning once, and each
backend's class docstring adds only what differs on its model.

A backend translates each parameter to its model's own machinery where the
model has it, and the missing pieces are scaffolded here: rows, transforms,
outlier clipping and column permutations applied per member
(:mod:`._members`), members combined, the queries chunked. Every upstream
setting that changes a prediction is either driven by one of these parameters
or pinned by the backend, so no upstream default decides an answer silently.
A new backend subclasses :class:`ContextEnsembleEstimator`, declares what its
model has natively, and implements four small methods, under the contract
the class docstring sets out. The "Adding a backend" page of the
documentation gives a skeleton module and everything else a backend needs.

Typical usage example:

  class MyBackend(ContextEnsembleEstimator):
      backend = "mine"
      native_output = "histogram"
      ...
      def _fit_group(self, X, y, group): ...
      def _predict_group(self, handle, X): ...
"""

from __future__ import annotations

import abc
from collections.abc import (
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
import contextlib
import dataclasses
import functools
import itertools
import numbers
import pathlib
import sys
import types
from typing import Any, ClassVar, Literal, TypeGuard

import array_api_compat
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.utils import validation

from lazy import _calibration
from lazy import _compat
from lazy import _inputs
from lazy import _typing
from lazy import _warnings
from lazy import base
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _device
from lazy.models import _differentiable
from lazy.models import _ecoc
from lazy.models import _hub
from lazy.models import _locks
from lazy.models import _members
from lazy.models import _progress
from lazy.models import _transforms
from lazy.models import _weights

__all__ = [
    "AUTO",
    "CLASS_EXTENSIONS",
    "MANY_CLASSES",
    "REQUIRED_PROVENANCE",
    "UNIFORM_DEFAULTS",
    "UNIFORM_PARAMS",
    "ContextEnsembleEstimator",
    "ContextSizeWarning",
    "PerformanceWarning",
    "constant_grid",
    "import_extra",
    "point_masses",
    "tabulate",
]

UNIFORM_PARAMS: tuple[str, ...] = (
    "version",
    "n_estimators",
    "transforms",
    "feature_shuffle",
    "max_features",
    "bag_size",
    "kv_cache",
    "y_grid",
    "categorical_features",
    "device",
    "random_state",
    "chunk_size",
    "softmax_temperature",
    "mixed_precision",
    "outlier_threshold",
    "progress",
    "verbose",
    "task",
    "class_shuffle",
    "class_prior",
    "class_extension",
)
"""The parameters every backend's constructor must take, keyword-only."""

UNIFORM_DEFAULTS: dict[str, Any] = {
    "n_estimators": 8,
    "transforms": _transforms.AUTO,
    "feature_shuffle": True,
    "max_features": None,
    "bag_size": None,
    "kv_cache": True,
    "y_grid": None,
    "categorical_features": "from_dtype",
    "device": "auto",
    "random_state": 0,
    "chunk_size": 8_192,
    "softmax_temperature": "auto",
    "mixed_precision": True,
    "outlier_threshold": "auto",
    "progress": "auto",
    "verbose": False,
    "task": "auto",
    "class_shuffle": True,
    "class_prior": "context",
    "class_extension": "auto",
}
"""Every uniform parameter's default, the same on every backend; ``version``
alone is per backend, because the checkpoints are.
"""

CLASS_EXTENSIONS: tuple[str, ...] = ("auto", "ecoc")
"""The accepted values of ``class_extension``."""

AUTO = "auto"
"""The ``softmax_temperature`` and ``outlier_threshold`` value that defers to
the model's own setting.
"""

MANY_CLASSES: tuple[str, ...] = ("hierarchical", "ecoc")
"""How an upstream classifier goes beyond its own number of classes, which a
backend declares in ``many_classes``: a hierarchy of classifiers (TabICL's),
or error-correcting output codes (ECOC, Kumo's and Causilo's).
"""

REQUIRED_PROVENANCE: tuple[str, ...] = (
    *_hub.PROVENANCE_KEYS,
    "n_estimators",
    "transforms",
    "feature_shuffle",
    "random_state",
    "bag_rows",
    "feature_columns",
    "kv_cache",
    "chunk_size",
    "softmax_temperature",
    "mixed_precision",
    "outlier_threshold",
    "groups",
)
"""The keys every fitted backend's ``provenance_`` carries: which weights and
code answered (:data:`lazy.models._hub.PROVENANCE_KEYS`, recorded by
``_load_checkpoint``) and the ensemble's resolved settings (``_recipe``). A
backend may record more. A fit on a constant target runs neither, and
records only ``backend``, ``version`` and ``constant_target``.
"""

_NATIVE_TYPES: dict[str, tuple[type[distributions.Distribution], ...]] = {
    "histogram": (
        distributions.HistogramDistribution,
        distributions.MixtureDistribution,
    ),
    "quantiles": (distributions.QuantileDistribution,),
}
"""The distributions ``_predict_group`` may answer with, by ``native_output``. A
histogram model may answer with a mixture of histograms (TabFM's dithered bins).
"""


_NETWORK_HOOKS = (
    "{} calls _network, so it must implement _network_loader and _read_network"
)
"""The error of a backend that calls ``_network`` without its hooks."""


@contextlib.contextmanager
def own_precision() -> Iterator[None]:
    """Turns off any autocast that the caller opened, on every device.

    A backend runs at the precision that it sets itself, through
    ``mixed_precision``. A caller's autocast would change it, and an
    upstream model may then return a type that NumPy cannot read, such as
    bfloat16. An autocast that upstream opens without a type takes the
    type of the autocast around it, so here each device has torch's
    default type, as outside any autocast. torch is not imported here: if
    no module imported it, no autocast is open.

    Yields:
        Nothing; the caller's autocast and its type are back at the exit.
    """
    torch = sys.modules.get("torch")
    with contextlib.ExitStack() as stack:
        for device, dtype in _TORCH_AUTOCAST_TYPES.items():
            if torch is not None and torch.amp.is_autocast_available(device):
                stack.enter_context(
                    torch.autocast(
                        device, dtype=getattr(torch, dtype), enabled=False
                    )
                )
        yield


# torch's default type of an autocast on each device type;
# test_own_precision_gives_each_device_torchs_default_type checks it.
_TORCH_AUTOCAST_TYPES = {
    "cuda": "float16",
    "cpu": "bfloat16",
    "mps": "float16",
    "xpu": "float16",
}


class ContextSizeWarning(_warnings.LazyWarning):
    """The context is larger than the model was pretrained for."""


class PerformanceWarning(_warnings.LazyWarning):
    """The prediction will be correct but slower than it needs to be."""


CONTEXT_ROUNDING = 1e-3
"""How far a pass's means may stray from ``predict``'s by default, as a
fraction of the targets' scale; see ``_context_rounding``."""

# Each type's unit roundoff, half its machine epsilon.
_UNIT_ROUNDOFF = {"float16": 2.0**-11, "bfloat16": 2.0**-8}


class ContextEnsembleEstimator(base.BaseDensityRegressor, abc.ABC):
    """A pretrained in-context model behind the uniform feature layer.

    Subclasses declare their model's capabilities and pinned recipes as
    class attributes and implement :meth:`_fit_group`,
    :meth:`_predict_group` and :meth:`_native_grid`; everything else --
    validation, checkpoints, bagging, scaffolded transforms, member
    combination, chunking, progress and the native grid -- lives here.

    The contract a subclass meets is the following. Its constructor takes every
    name in ``UNIFORM_PARAMS`` as a keyword, with the default in
    ``UNIFORM_DEFAULTS``, stores each verbatim and takes no ``**kwargs``, so
    that ``cls()`` builds a working estimator (``register`` checks this).
    ``_fit`` splits the ensemble into groups of members that one call of the
    model serves together, and :meth:`_fit_group` returns, for each, a *handle*:
    any object, kept in ``handles_`` (and in ``regressor_`` when there is one
    group) and passed back unchanged to :meth:`_predict_group` for every chunk
    of queries. Besides returning it, a fit may set fitted attributes of its
    own, lower ``kv_cache_`` to the mode that actually ran and add keys to
    ``provenance_``, but it may not change the planned members, their rows or
    their seeds. :meth:`_check_backend_params` and
    :meth:`_check_regression_params` may likewise record the backend's own
    resolved parameters.

    Every answer of :meth:`_predict_group` is checked to be a distribution of
    the kind ``native_output`` declares with one row per query, and each row
    must depend on its own query alone; a prediction leaves the handle as it
    found it. A backend whose members combine by a trimmed average
    (``member_combination="quantile_trimmed_average"``) also implements
    :meth:`_predict_members`, which answers for each member of a group
    separately, so that the trim spans the whole ensemble, and
    :meth:`_member_trim_fraction`, the fraction it trims. After ``_fit``,
    ``provenance_`` holds every key in ``REQUIRED_PROVENANCE``:
    :meth:`_load_checkpoint` records the checkpoint's and :meth:`_recipe` the
    ensemble's.

    A backend classifies by implementing :meth:`_fit_class_group` and
    :meth:`_predict_class_group`, the class counterparts of the two above,
    and declaring for each version in ``max_classes`` how many classes its
    model takes, and in ``many_classes`` what its package does beyond that.
    The base class reads the labels as codes, plans the members as for a
    regression (bags stratified by class), checks the number of classes
    before anything loads, and combines the groups' probabilities by their
    members' shares. A fit of a target of classes on a backend that does not
    classify raises :class:`NotImplementedError` before anything loads; a
    context of one class needs no model, and answers it with probability 1.

    A context whose targets are all equal is fitted here alone, once the
    parameters, ``device`` and ``transforms`` are validated and
    :meth:`_before_fit` has run: no checkpoint loads and no member is
    fitted. ``constant_target_`` records the value, which every query then
    gets as a point mass, a
    :class:`~lazy.distributions.HistogramDistribution` with one zero-width
    bucket, whatever ``native_output`` says. Its native grid has three
    bins, the middle one centred on the value, and its ``provenance_`` holds
    only ``backend``, ``version`` and ``constant_target``.

    A backend that loads its network itself, rather than handing the
    checkpoint to upstream, gets it from :meth:`_network` and implements
    :meth:`_network_loader`, which gives the precision and loader that file
    the network in :mod:`lazy.models._weights`, and :meth:`_read_network`,
    which loads it from a checkpoint path onto ``device_``. A fitted
    estimator pickles and predicts the same after unpickling; that network
    is kept on the instance, which ``__getstate__`` drops, so it is fetched
    again on first use rather than pickled; a fit drops it too, before it
    starts and when it fails. A pickle holds each handle as
    :meth:`_pickled_handle` returns it: a backend that implements it leaves
    out its key/value caches and keeps its context, and its
    :meth:`_rebuild_caches` records them again before the first prediction
    (the defaults pickle a handle whole). ``copy.deepcopy`` goes through the
    pickle methods, so a deep copy rebuilds its caches too. The device is
    resolved into ``device_`` (``"cpu"``, ``"cuda"``, ``"cuda:<index>"`` or
    ``"mps"``) before the checkpoint loads; a backend runs there, in float32
    unless ``mixed_precision_`` is set (only on CUDA). A device its model
    cannot use is named by :meth:`_device_problem`: ``device="auto"`` then
    takes the CPU, and a device named outright raises. Unpickling under
    ``device="auto"`` resolves both again on the machine at hand, so a handle
    that holds a device follows the new ``device_`` in the backend's
    ``__setstate__``.

    Shared code never names a backend. What a backend needs beyond the
    contract above is a hook the package calls on every registered class:
    :meth:`prefetch` for downloads beside the weights,
    :meth:`clear_upstream_caches` for upstream's own caches, :meth:`setup`
    for ``lazy setup``, ``cpu_note`` for the CPU warning,
    :meth:`_device_problem` for a device the model cannot use, and
    :meth:`_relocated_provenance` for the provenance entries a backend
    derives from the device, which unpickling under ``device="auto"``
    brings up to date. Each defaults to doing nothing.

    Attributes:
        display_name: The model's name in progress bars and warnings.
        extra: The pip extra of lazy-tfm that installs the model; empty for
            a backend from another package.
        native_output: ``"histogram"`` or ``"quantiles"``.
        native_transforms: Uniform transform names the model implements,
            mapped to its own tokens.
        auto_tokens: The model's own default recipe as tokens, cycled by
            single-member groups under ``transforms="auto"``.
        supports_native_bagging: Whether the model can run several
            members on different rows in one call, given each member's bag
            (``MemberGroup.member_rows``); the rows are always lazy's, and
            a member with a scaffolded transform is a group of its own.
        member_combination: How the members combine: ``"mixture"`` of
            groups' densities, ``"quantile_average"`` of groups' quantile
            functions weighted by their members, or
            ``"quantile_trimmed_average"`` of every member's quantile
            function, trimmed by :meth:`_member_trim_fraction` (the members
            come from :meth:`_predict_members`).
        kv_cache_modes: The accepted ``kv_cache`` values.
        kv_cache_rtol: How closely cached and uncached outputs agree on a
            CPU; under mixed precision on a GPU they agree to that
            precision's rounding instead.
        recommended_max_context: The context size above which a member's
            context warns and bagging is suggested, or None: where the
            model was measured to degrade, say, or the largest table it was
            pretrained on.
        context_limit_note: What that warning says of the model after its
            name, with ``{limit}`` standing for ``recommended_max_context``;
            empty for "degrades on contexts larger than about {limit:,}
            rows", which suits a limit that was measured.
        chunks_queries: Whether the base class chunks the queries, or the
            model does it itself.
        has_softmax: Whether the model's output passes through a softmax,
            so that ``softmax_temperature`` means something; a model without
            one accepts only ``"auto"``.
        native_categorical: Whether the model encodes categorical columns
            itself, given which they are (:meth:`_categorical_columns`); if
            not, it reads their codes as numbers. Each backend declares it.
        native_outlier_clipping: Whether the model applies the soft outlier
            clip itself, given a threshold; if not, the base class applies
            it to the features before the model sees them.
        native_feature_shuffle: Whether, under ``feature_shuffle``, the
            model itself shuffles the columns of a member that gets a call
            of its own (bagged, or under ``max_features``); if not, the base
            class permutes that member's columns. Every backend shuffles
            the columns of members that share a call.
        cpu_friendly: Whether the model runs at a usable speed on a CPU; if
            not, a fit that falls back to the CPU under ``device="auto"``
            warns.
        cpu_friendly_versions: Versions that run at a usable speed on a CPU
            although the model as a whole does not (a smaller checkpoint,
            say); they fit on a CPU without the warning, which suggests them.
        ranking_versions: Versions whose network ranks each query cell
            among the context's values of its column, a step function of
            the query whose gradient is zero. Their :meth:`_forward_group`
            smooths those ranks while
            :func:`lazy.models._differentiable.smoothed_ranks` is in
            effect, and computes them exactly otherwise.
        differentiable_versions: The versions that have a differentiable
            forward pass, or None for every version. The pass of any other
            version raises NotImplementedError before it runs.
        differentiable_missing: Whether ``_forward_group`` reads a
            missing value, ``NaN``, as ``predict`` reads it, with a
            gradient of 0 in it. If not, ``_differentiable_density``
            refuses a ``NaN``.
        members_pool_as_groups: Whether a group's members combine as
            ``member_combination`` combines the groups: a mixture of their
            densities, or an average, trimmed or not, of their quantiles.
            :mod:`lazy.testing` then checks that a pass of two members of
            a group is the two single members' passes, so combined. TabFM's
            members average their logits instead.
        mixed_precision_dtype: The type the model computes in under
            ``mixed_precision``, ``"float16"`` or ``"bfloat16"``. The
            context check of :mod:`lazy.interp` allows the model's pass
            and ``predict`` to differ by 8 of its unit roundoffs.
        quantile_method: How the model expects a quantile transform's
            quantiles to be computed, a method of :func:`numpy.percentile`.
            lazy's quantile transforms take it, and so do upstream's where
            the backend's :meth:`_import_backend` points them at it
            (:func:`lazy._compat.use_quantile_method`). The default,
            ``"linear"``, is scikit-learn's method before 1.10.
        cpu_note: What the CPU warning adds after "runs slowly on CPU", as a
            clause starting with a space; empty for nothing.
        method_note: How the model gives a distribution, in one sentence,
            for the documentation's table of the backends.
        upstream_package: The package :meth:`_import_backend` imports, such
            as ``"tabicl"``.
        recipes: Each version's own recipe, every upstream setting the
            backend pins for it, by name (:meth:`_pinned_recipe`).
        checkpoints: The pinned weights of a backend from another package,
            one :class:`~lazy.models.Checkpoint` per version, which
            :func:`~lazy.models.registry.register` adds to
            :data:`~lazy.models._hub.CHECKPOINTS`. lazy's own backends pin
            theirs in :mod:`lazy.models._hub` and leave it empty.
        default_version: The version of ``checkpoints`` that the backend
            loads when none is asked for.
        softmax_temperature_key: The recipe setting that
            ``softmax_temperature="auto"`` resolves to, or None for none.
        outlier_threshold_key: The recipe setting that
            ``outlier_threshold="auto"`` resolves to under
            ``transforms="auto"``, or None for no clip.
        max_classes: Each version's largest number of classes its model
            takes natively, by version; a version that is not a key does
            not classify.
        many_classes: Each version's way past ``max_classes``,
            ``"hierarchical"`` or ``"ecoc"`` (``MANY_CLASSES``), as its
            package does it; a version that is not a key refuses more
            classes, before anything loads.
        unconfirmed_classes: The versions whose ``max_classes`` is
            provisional, until their classifier checkpoints are pinned;
            the limit's error says so.
    """

    display_name: ClassVar[str] = ""
    extra: ClassVar[str] = ""
    native_output: ClassVar[Literal["histogram", "quantiles"]] = "histogram"
    native_transforms: ClassVar[Mapping[str, Any]] = {}
    auto_tokens: ClassVar[tuple[Any, ...] | None] = None
    supports_native_bagging: ClassVar[bool] = False
    member_combination: ClassVar[
        Literal["mixture", "quantile_average", "quantile_trimmed_average"]
    ] = "mixture"
    kv_cache_modes: ClassVar[tuple[bool | str, ...]] = (True, False)
    kv_cache_rtol: ClassVar[float] = 1e-5
    recommended_max_context: ClassVar[int | None] = None
    context_limit_note: ClassVar[str] = ""
    chunks_queries: ClassVar[bool] = True
    has_softmax: ClassVar[bool] = True
    native_outlier_clipping: ClassVar[bool] = False
    native_feature_shuffle: ClassVar[bool] = False
    native_categorical: ClassVar[bool | None] = None
    cpu_friendly: ClassVar[bool] = False
    cpu_friendly_versions: ClassVar[tuple[str, ...]] = ()
    ranking_versions: ClassVar[tuple[str, ...]] = ()
    differentiable_versions: ClassVar[tuple[str, ...] | None] = None
    differentiable_missing: ClassVar[bool] = False
    members_pool_as_groups: ClassVar[bool] = True
    mixed_precision_dtype: ClassVar[Literal["float16", "bfloat16"]] = "float16"
    quantile_method: ClassVar[_compat.QuantileMethod] = "linear"
    cpu_note: ClassVar[str] = ""
    method_note: ClassVar[str] = ""
    upstream_package: ClassVar[str] = ""
    recipes: ClassVar[Mapping[str, Mapping[str, Any]]] = {}
    checkpoints: ClassVar[tuple[_hub.Checkpoint, ...]] = ()
    default_version: ClassVar[str] = ""
    softmax_temperature_key: ClassVar[str | None] = None
    outlier_threshold_key: ClassVar[str | None] = None
    max_classes: ClassVar[Mapping[str, int]] = {}
    many_classes: ClassVar[Mapping[str, str]] = {}
    unconfirmed_classes: ClassVar[frozenset[str]] = frozenset()

    # Set by each backend's __init__; declared for the type checker only.
    version: str
    n_estimators: int
    transforms: str | tuple[str, ...]
    feature_shuffle: bool
    max_features: int | float | None
    bag_size: int | float | None
    kv_cache: bool | str
    device: str
    random_state: int | None
    chunk_size: int
    softmax_temperature: float | str
    mixed_precision: bool
    outlier_threshold: float | str | None
    progress: _progress.Progress
    verbose: bool
    task: str
    class_shuffle: bool
    class_prior: Any
    class_extension: str
    # Set by fit; declared for the type checker only.
    provenance_: dict[str, Any]

    # -- the per-backend interface -----------------------------------------

    def _import_backend(self) -> types.ModuleType:
        """Imports the model's package, naming the extra if it is missing.

        The default imports ``upstream_package`` (:func:`import_extra`); a
        backend whose package needs more than an import overrides it.

        Returns:
            The imported package.

        Raises:
            ImportError: Naming the extra when the package is not installed.
            NotImplementedError: If the backend names no package and does
                not override this method.
        """
        if not self.upstream_package:
            raise NotImplementedError(
                f"{type(self).__name__} must set upstream_package or "
                "override _import_backend"
            )
        return import_extra(
            self.upstream_package,
            needed_by=type(self).__name__,
            extra=self.extra,
        )

    def _before_fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        """Prepares a regression; runs once the backend's package is imported.

        It runs before any parameter is validated, so it may set what
        :meth:`_check_regression_params` reads (TabFM clips the context
        targets to its bins' support here). The default does nothing.

        Args:
            X: The whole context, shape (n_rows, n_features).
            y: Its target values, shape (n_rows,).
        """
        del X, y  # Unused: nothing to prepare.

    def _after_fit(self) -> None:
        """Finishes a fit that succeeded, once ``provenance_`` is checked.

        It may record more fitted attributes and provenance keys, but under
        the same rules as :meth:`_fit_group`. The default does nothing.
        """
        return

    def _member_trim_fraction(self) -> float:
        """The fraction of members a trimmed average drops from each tail.

        Read at every prediction under
        ``member_combination="quantile_trimmed_average"``, in [0, 0.5). The
        default trims none; a backend that trims overrides it, reading the
        fraction from its recipe, say.
        """
        return 0.0

    def _check_backend_params(self) -> None:
        """Validates the backend's own parameters; raises ValueError.

        Runs after the uniform parameters are validated and before the
        checkpoint loads, for either task. It may record the backend's
        resolved parameters as fitted attributes.
        """
        return

    def _check_regression_params(self) -> None:
        """Resolves what only a regression needs, after the parameters.

        Runs right after :meth:`_check_backend_params`, in a regression
        alone, once :meth:`_before_fit` has seen the targets (TabFM fixes
        its bins and inference path here).
        """
        return

    @abc.abstractmethod
    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> Any:
        """Fits one group of members; returns a handle for prediction.

        Called once per group, in order, after the checkpoint is loaded. It
        may set fitted attributes of its own, lower ``kv_cache_`` to the
        mode that actually ran and add keys to ``provenance_``; it may not
        change ``member_groups_`` or anything the plan fixed.

        Args:
            X: The group's context features, already restricted to its rows,
                transformed and permuted, shape (n_rows, n_features').
            y: Their target values, shape (n_rows,).
            group: The members to serve and how.

        Returns:
            The handle: any object, which the base class keeps in
            ``handles_`` and passes back unchanged to
            :meth:`_predict_group`. It is pickled with the estimator.
        """

    @abc.abstractmethod
    def _predict_group(
        self, handle: Any, X: _typing.FloatArray
    ) -> distributions.Distribution:
        """Predicts one group's distributions for prepared query features.

        Args:
            handle: What :meth:`_fit_group` returned for the group.
            X: Query features prepared as the group's context was, shape
                (n_queries, n_features').

        Returns:
            One row per query, each depending on its own query alone: a
            :class:`~lazy.distributions.HistogramDistribution` or a
            :class:`~lazy.distributions.MixtureDistribution` of them when
            ``native_output`` is ``"histogram"``, a
            :class:`~lazy.distributions.QuantileDistribution` when it is
            ``"quantiles"``. The base class checks both and raises
            otherwise. A prediction leaves the handle as it found it.
        """

    def _fit_class_group(
        self,
        X: _typing.FloatArray,
        y: _typing.IntArray,
        group: _members.MemberGroup,
    ) -> Any:
        """Fits one group of members on classes; returns a handle.

        The class counterpart of :meth:`_fit_group`, under its rules. The
        model's own permutation of the classes per member follows
        ``class_shuffle``. ``n_classes_`` is the number of classes; a
        group's rows (a bag) may lack some.

        Args:
            X: The group's context features, as :meth:`_fit_group` gets
                them, shape (n_rows, n_features').
            y: Their classes, codes in [0, ``n_classes_``), shape
                (n_rows,).
            group: The members to serve and how.

        Returns:
            The handle, which :meth:`_predict_class_group` gets back.

        Raises:
            NotImplementedError: Unless the backend classifies.
        """
        del X, y, group  # Unused: a backend that classifies implements this.
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _fit_class_group"
        )

    def _predict_class_group(
        self, handle: Any, X: _typing.FloatArray
    ) -> _typing.FloatArray:
        """Predicts one group's class log-probabilities for prepared queries.

        Args:
            handle: What :meth:`_fit_class_group` returned for the group.
            X: Query features prepared as the group's context was, shape
                (n_queries, n_features').

        Returns:
            Each query's log-probability of each class, up to a constant
            per row (logits will do), shape (n_queries, ``n_classes_``),
            each row depending on its own query alone: finite, or ``-inf``
            for a class the group's context lacks, with at least one
            finite entry per row. A prediction leaves the handle as it
            found it.

        Raises:
            NotImplementedError: Unless the backend classifies.
        """
        del handle, X  # Unused: a backend that classifies implements this.
        raise NotImplementedError(
            f"{type(self).__name__} does not implement _predict_class_group"
        )

    def _predict_members(
        self, handle: Any, X: _typing.FloatArray
    ) -> list[distributions.QuantileDistribution]:
        """Predicts each member of one group on its own.

        Needed only under ``member_combination="quantile_trimmed_average"``,
        where the base class calls it instead of :meth:`_predict_group`, so
        that the trim spans every member of the ensemble rather than each
        group's. The answers are checked as :meth:`_predict_group`'s are.

        Args:
            handle: What :meth:`_fit_group` returned for the group.
            X: Query features prepared as the group's context was, shape
                (n_queries, n_features').

        Returns:
            One distribution per member of the group, in member order.

        Raises:
            NotImplementedError: Unless the backend implements it.
        """
        del handle, X  # Unused: a backend that trims implements this.
        raise NotImplementedError(
            f"{type(self).__name__} combines its members by a trimmed "
            "average, so it must implement _predict_members"
        )

    def _forward_group(
        self,
        handle: Any,
        X: Any,
        y: _typing.FloatArray,
        query: Any,
        group: _members.MemberGroup,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> _differentiable.TorchDensity:
        """Predicts one group's densities on torch's autograd graph.

        Optional: a backend that implements it supports
        :meth:`_differentiable_density`, unless it trims over its members,
        when it implements :meth:`_forward_members` instead. Its answer matches
        :meth:`_predict_group`'s for the same features, to float rounding,
        and keeps the gradients of ``X`` and ``query``. It runs no
        preprocessing that is not differentiable, and refuses a group whose
        recipe would.

        Args:
            handle: What :meth:`_fit_group` returned for the group.
            X: The group's context features, prepared, a torch tensor of
                shape (n_rows, n_features').
            y: Their target values, shape (n_rows,).
            query: Query features, prepared, a torch tensor of shape
                (n_queries, n_features').
            group: The members to serve and how.
            context_moves: Whether ``X`` may hold other values than the
                context of ``fit``. A step that the backend fitted on that
                context is then fitted again on ``X``, as a fit on ``X``
                would fit it, so that the answer is that of
                :meth:`_predict_group` for a model fitted on ``X``, as
                :mod:`lazy.testing`'s
                ``the_gradient_pass_follows_a_context_that_moves`` checks.
                It is passed only when true, so a backend written before it
                still serves a context that does not move.
            members: The positions in the group of the members to run, in
                increasing order, or None for every member. The answer is
                then those members' combination, as the group combines all
                of its members, and the graph holds those members alone
                (:func:`lazy.models._differentiable.member_runs`). It is
                passed only for some of the group's members, so a backend
                written before it still serves a pass of every member.

        Returns:
            The densities of the queries.

        Raises:
            NotImplementedError: Unless the backend implements it.
            ValueError: If the group's recipe is not differentiable.
        """
        # Unused: a backend implements this.
        del handle, X, y, query, group, context_moves, members
        raise NotImplementedError(
            f"{type(self).__name__} has no differentiable forward pass"
        )

    def _caches_context(self, X: Any) -> bool:
        """Whether a differentiable pass may encode its context once.

        Inside :func:`lazy.models._differentiable.constant_context`, a
        context that needs no gradient may be encoded once without autograd,
        so that the graph holds the queries alone; ``kv_cache=False`` turns
        this off, as it does the cache of a prediction. A backend adds what
        its own cache needs.

        Args:
            X: The context features, a torch tensor.

        Returns:
            Whether the pass may encode the context once.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        return (
            _differentiable.caches_constant_context()
            and self.kv_cache is not False
            and not (torch.is_grad_enabled() and X.requires_grad)
        )

    def _ranks_queries(self) -> bool:
        """Whether the network ranks each query cell in the context.

        Returns:
            Whether ``version`` is one of ``ranking_versions``.
        """
        return self.version in self.ranking_versions

    def _forward_members(
        self,
        handle: Any,
        X: Any,
        y: _typing.FloatArray,
        query: Any,
        group: _members.MemberGroup,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> list[_differentiable.TorchQuantiles]:
        """Predicts each member of one group on torch's autograd graph.

        :meth:`_forward_group` for a model that trims over its members
        (``member_combination="quantile_trimmed_average"``), as
        :meth:`_predict_members` is :meth:`_predict_group` for it; the
        arguments are :meth:`_forward_group`'s.

        Returns:
            One density per member run (``members``, or every member of
            the group), in member order.

        Raises:
            NotImplementedError: Unless the backend implements it.
        """
        # Unused: a backend implements this.
        del handle, X, y, query, group, context_moves, members
        raise NotImplementedError(
            f"{type(self).__name__} has no differentiable forward pass"
        )

    def _forward_class_group(
        self,
        handle: Any,
        X: Any,
        y: _typing.IntArray,
        query: Any,
        group: _members.MemberGroup,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> _differentiable.TorchCategorical:
        """Predicts one group's class distribution on torch's autograd graph.

        Args:
            handle: What :meth:`_fit_class_group` returned for the group.
            X: Prepared context features on the graph, shape (n_rows, p).
            y: Integer class codes in ``[0, n_classes_)``, shape (n_rows,).
            query: Prepared query features on the graph, shape (n_queries, p).
            group: The group's member specification.
            context_moves: Whether ``X`` differs from the context at fit.
            members: Zero-based positions within ``group`` to run, or None.

        Returns:
            Log-probabilities or logits over all ``n_classes_`` columns as
            a :class:`~lazy.models._differentiable.TorchCategorical`, with
            ``-inf`` in classes absent from the group.

        Raises:
            NotImplementedError: Unless the backend implements it.
        """
        del handle, X, y, query, group, context_moves, members
        raise NotImplementedError(
            f"{type(self).__name__} has no differentiable classification pass"
        )

    def _differentiable_density(
        self,
        query: Any,
        X: Any,
        y: npt.ArrayLike,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> _differentiable.TorchDistribution:
        """The model's densities for ``query``, on torch's autograd graph.

        Every group runs on ``X`` and ``y`` through
        :meth:`_forward_group`, or each of its members through
        :meth:`_forward_members` under a trim, on its own rows and columns
        as at ``fit``, and they are pooled as :meth:`predict_distribution`
        pools them. With ``X`` and ``y`` the context of ``fit``, the densities
        are those of :meth:`predict_distribution`, to float rounding.

        Every group's graph lives until ``backward``, so a large query set
        goes in chunks, its gradients accumulated: the log-likelihood is a
        sum over queries.

        Args:
            query: Query features, a float torch tensor of shape
                (n_queries, n_features_in_).
            X: Context features, a float torch tensor of shape
                (n_context_, n_features_in_), in the order of ``fit``'s.
            y: Their target values, shape (n_context_,).
            context_moves: Whether ``X`` holds other values than the
                context of ``fit``. Each group then fits again on ``X`` the
                steps of the backend's package that were fitted on that
                context (:meth:`_forward_group`). A transform or a clip that
                lazy fitted on that context is a constant on the graph, so
                it would not follow ``X``: such a fit is then refused.
            members: The indices in the ensemble of the members to run, or
                None for every member. The densities are then those of an
                ensemble of these members alone, pooled as
                :meth:`predict_distribution` pools every member: a group
                runs only its members among them (:meth:`_forward_group`),
                weighted by their number, and a group with none does not
                run.

        Returns:
            The pooled densities, whose :meth:`log_prob` keeps the
            gradients of ``query`` and ``X``.

        Raises:
            sklearn.exceptions.NotFittedError: If the model is not fitted.
            NotImplementedError: If the backend has no differentiable
                forward pass.
            ValueError: If a shape does not match the fit, a feature is
                infinite, a feature is missing and the backend is not
                ``differentiable_missing``, the fit is not differentiable
                (:meth:`_check_differentiable`), or ``members`` are not
                distinct indices of the ensemble's members.
        """
        validation.check_is_fitted(self)
        self._check_differentiable(context_moves)
        chosen = None if members is None else self._chosen_members(members)
        with own_precision():
            self._restore_caches()
        classifies = self._classifies()
        if classifies:
            targets: Any = _inputs.label_codes(
                y, self.classes_, n_rows=self.n_context_, warn=False
            )
            if np.ndim(y) != 1 and (np.ndim(y) != 2 or np.shape(y)[1] != 1):
                raise ValueError(
                    f"y must have one class per row; got shape {np.shape(y)}"
                )
        else:
            targets = np.asarray(y, dtype=np.float64)
        shapes = (tuple(query.shape[1:]), tuple(X.shape), targets.shape)
        expected = (
            (self.n_features_in_,),
            (self.n_context_, self.n_features_in_),
            (self.n_context_,),
        )
        if shapes != expected:
            raise ValueError(
                "query, X and y must have the shapes (n, n_features_in_), "
                "(n_context_, n_features_in_) and (n_context_,) of the fit, "
                f"{expected}; got {shapes}"
            )
        for name, tensor in (("query", query), ("X", X)):
            if bool(tensor.isfinite().all()):
                continue
            if bool(tensor.isinf().any()):
                raise ValueError(f"{name} must have no inf")
            if not self.differentiable_missing:
                raise ValueError(
                    f"{name} must have no NaN: {type(self).__name__}'s"
                    " differentiable pass has no rule for a missing value"
                )
        trimmed = (
            not classifies
            and self.member_combination == "quantile_trimmed_average"
        )
        forward_members: Callable[..., Any] = self._forward_members
        forward_group: Callable[..., Any] = (
            self._forward_class_group if classifies else self._forward_group
        )
        if context_moves:
            # Only then, so that a hook written before the argument still
            # serves a context that does not move.
            forward_members = functools.partial(
                forward_members, context_moves=True
            )
            forward_group = functools.partial(forward_group, context_moves=True)
        # Histograms, quantiles, or categoricals; each member's quantiles
        # under a trim, which spans every member run, as predicting.
        parts: list[Any] = []
        # The members each group runs.
        counts = []
        for handle, group, fitted, clipper in zip(
            self.handles_,
            self.member_groups_,
            self.transformers_,
            self.clippers_,
            strict=True,
        ):
            positions = [
                position
                for position, member in enumerate(group.members)
                if chosen is None or member.index in chosen
            ]
            if not positions:
                continue
            counts.append(len(positions))
            # Only for some of the group's members, so that a hook written
            # before the argument still serves a pass of every member.
            some = (
                {"members": positions}
                if len(positions) < group.n_members
                else {}
            )
            rows = slice(None) if group.rows is None else group.rows
            args = (
                handle,
                self._prepare(X[rows], group, fitted, clipper),
                targets[rows],
                self._prepare(query, group, fitted, clipper),
                group,
            )
            if trimmed:
                answers = forward_members(*args, **some)
                if len(answers) != len(positions):
                    raise RuntimeError(
                        f"{type(self).__name__}._forward_members returned "
                        f"{len(answers)} members for {len(positions)}"
                    )
                parts.extend(answers)
            else:
                parts.append(forward_group(*args, **some))
        weights = (
            None if chosen is None else np.array(counts, float) / sum(counts)
        )
        if classifies:
            pool_weights = self._group_weights() if weights is None else weights
            pooled = _differentiable.TorchCategorical.mixture(
                parts, pool_weights, ordered=self.ordered_
            )
            prior_weights = getattr(self, "class_prior_weights_", None)
            if prior_weights is not None:
                return pooled.reweighted(prior_weights)
            return pooled
        return self._pooled(
            parts,
            _differentiable.TorchQuantiles,
            lambda parts, weights: _differentiable.TorchMixture(
                tuple(parts), weights
            ),
            weights,
        )

    def _chosen_members(self, members: Sequence[int]) -> set[int]:
        """The members a pass runs, checked.

        Args:
            members: Indices of the ensemble's members, as
                :meth:`_differentiable_density` takes them.

        Returns:
            The indices.

        Raises:
            ValueError: Unless ``members`` holds at least one index, each
                an integer in [0, n_members), and none twice.
        """
        n_members = sum(group.n_members for group in self.member_groups_)
        given = list(members)
        if (
            not given
            or not all(
                isinstance(member, numbers.Integral)
                and not isinstance(member, bool)
                and 0 <= member < n_members
                for member in given
            )
            or len(set(given)) != len(given)
        ):
            raise ValueError(
                "members must be distinct indices of the ensemble's members,"
                f" integers in [0, {n_members}), at least one; got {given}"
            )
        return {int(member) for member in given}

    def _check_differentiable(self, context_moves: bool = False) -> None:
        """Refuses a fit whose prediction is not differentiable.

        The transforms and the clip that lazy applies itself have forwards
        (:mod:`lazy.models._transforms`), so they pass, with their fitted
        parameters as constants. What the model's own package applies
        inside a member does not.

        Args:
            context_moves: Whether the pass will get a context of other
                values than the fit's, which a fitted transform or clip
                of lazy's would not follow.

        Raises:
            NotImplementedError: If ``version`` is not one of
                ``differentiable_versions``.
            ValueError: If the fit ran a feature transform of the model's
                package other than its ``"none"``, or a clip of the model's
                package, which the pass does not run
                (:meth:`_differentiates_own_recipe`); a categorical
                column, native bagging, or a constant target; or, for a
                context that moves, a transform or a clip of lazy's.
        """
        versions = self.differentiable_versions
        if versions is not None and self.version not in versions:
            raise NotImplementedError(
                f"{self.display_name} {self.version} has no differentiable "
                f"forward pass; its versions with one: {', '.join(versions)}"
            )
        if self._classifies():
            cls_hook = ContextEnsembleEstimator._forward_class_group
            if type(self)._forward_class_group is cls_hook:  # noqa: SLF001
                raise NotImplementedError(
                    f"{type(self).__name__} has no differentiable "
                    "classification pass"
                )
            if self._uses_lazy_ecoc():
                raise NotImplementedError(
                    f"{type(self).__name__} has no differentiable pass for "
                    "LAZY's ECOC classification (class_extension='ecoc') yet "
                    "(#695)"
                )
        if hasattr(self, "constant_target_"):
            raise ValueError(
                "a differentiable forward pass needs a target that is not "
                "constant"
            )
        if self._classifies() and self.n_classes_ == 1:
            raise ValueError(
                "a differentiable forward pass needs more than one class"
            )
        none = self.native_transforms.get("none")
        advice = (
            "fit with transforms=('none',) and outlier_threshold=None, on "
            "numeric columns"
        )
        if not self._differentiates_own_recipe() and (
            (
                self.outlier_threshold_ is not None
                and self.native_outlier_clipping
            )
            or any(
                g.native_transforms is None
                or any(token != none for token in g.native_transforms)
                for g in self.member_groups_
            )
        ):
            problem = (
                f"no feature transform or clip that {self.display_name}'s own"
                " package applies"
            )
            advice += ", or with a transform that lazy applies itself"
        elif context_moves and any(
            step is not None for step in (*self.transformers_, *self.clippers_)
        ):
            problem = (
                "no feature transform or clip fitted on the context, which"
                " would not follow a context that changes"
            )
        elif self.is_categorical_.any():
            problem = "no categorical column"
        elif any(g.member_rows is not None for g in self.member_groups_):
            problem = "no member bagged natively"
        else:
            return
        raise ValueError(
            f"a differentiable forward pass needs {problem}; {advice}"
        )

    def _differentiates_own_recipe(self) -> bool:
        """Whether the pass runs the steps the model's own package applied.

        A backend whose :meth:`_forward_group` reproduces its package's
        transforms and clip for this fit, on the graph, returns True, and
        :meth:`_check_differentiable` then accepts them. None does by
        default.
        """
        return False

    def _context_rounding(self) -> float:
        """How far the pass's means may stray from ``predict``'s.

        As a fraction of the targets' scale (their standard deviation plus
        their absolute mean), for the context check of :mod:`lazy.interp`:
        :data:`CONTEXT_ROUNDING`, or, under ``mixed_precision``, 8 unit
        roundoffs of the type the model computes in (2**-8 for float16,
        2**-5 for bfloat16). Its forward pass and its ``predict`` then
        round along different paths, through many layers: by about 3 of
        float16's on TabICL and about 1 of bfloat16's on TabFM, measured
        on a GPU.
        """
        if getattr(self, "mixed_precision_", False):
            return 8 * _UNIT_ROUNDOFF[self.mixed_precision_dtype]
        return CONTEXT_ROUNDING

    def _group_weights(self) -> _typing.FloatArray:
        """Each group's weight in the pool, its share of the members."""
        weights = np.array([g.n_members for g in self.member_groups_], float)
        return weights / weights.sum()

    @abc.abstractmethod
    def _native_grid(self) -> grid_lib.Grid:
        """The model's own output grid; called at the end of ``_fit``."""

    def _load_checkpoint(self) -> None:
        """Fetches the pinned weights; sets ``checkpoint_`` and provenance.

        An override, say one that defers the download to the first
        prediction, must still set ``provenance_`` to a dict with every key
        in :data:`lazy.models._hub.PROVENANCE_KEYS`, as
        ``Checkpoint.provenance`` gives it.
        """
        spec = self._checkpoint_spec()
        self.checkpoint_ = spec.download()
        self.__dict__.pop("_relocate_checkpoint", None)
        self.provenance_ = spec.provenance(device=self.device_)

    def _checkpoint_spec(self) -> _hub.Checkpoint:
        """The pinned checkpoint of this backend and version."""
        return _hub.get_checkpoint(self.backend or "", self.version)

    def _progress_postfix(
        self, dist: distributions.Distribution
    ) -> dict[str, Any]:
        """Extra progress-bar fields for a predicted chunk."""
        del dist  # Unused.
        return {}

    def _auto_softmax_temperature(self) -> float | None:
        """The recipe's ``softmax_temperature_key`` setting, or None for none.

        Called after the checkpoint is loaded, so a backend whose calibrated
        temperature is stored in the checkpoint can override it to read it
        from there.
        """
        if self.softmax_temperature_key is None:
            return None
        recipe = self._pinned_recipe(self.version)
        return float(recipe[self.softmax_temperature_key])

    def _no_classifier(self) -> str:
        """Why this version refuses classes, naming the versions that don't."""
        found = [
            version
            for version in _hub.list_versions(self.backend or "")
            if type(self)(version=version)._has_class_head()  # noqa: SLF001 - its own class.
        ]
        name = self.display_name
        others = ""
        if found:
            name = f"{name} {self.version}"
            listed = " and ".join(
                [", ".join(found[:-1]), found[-1]] if found[:-1] else found
            )
            others = f" {self.display_name} {listed} classify."
        return (
            f"{name} does not classify yet: lazy is adding each backend's own"
            f" classifier ({base._ISSUE}). To fit numbers as numbers, pass"  # noqa: SLF001 - lazy's own.
            f" task='regression'.{others}"
        )

    def _has_softmax(self) -> bool:
        """Whether the task being fitted ends in a softmax; ``has_softmax``.

        A backend whose classifier has a softmax where its regressor has
        none overrides it to say so by ``task_``.
        """
        return self.has_softmax

    def _temperature(self) -> float:
        """The resolved ``softmax_temperature`` of a model with a softmax."""
        if self.softmax_temperature_ is None:
            raise RuntimeError(
                f"{type(self).__name__} has a softmax but no calibrated "
                "temperature: _auto_softmax_temperature returned None"
            )
        return self.softmax_temperature_

    def _auto_outlier_threshold(self) -> float | None:
        """The recipe's ``outlier_threshold_key`` setting, or None for no clip.

        What ``outlier_threshold="auto"`` resolves to under
        ``transforms="auto"``; under any explicit ``transforms`` it resolves
        to None, so an explicit recipe is all the model sees.
        """
        if self.outlier_threshold_key is None:
            return None
        value = self._pinned_recipe(self.version)[self.outlier_threshold_key]
        return None if value is None else float(value)

    @classmethod
    def _pinned_recipe(cls, version: str) -> Mapping[str, Any]:
        """The model's own recipe at ``version``, read-only from ``recipes``.

        Every upstream setting the backend fixes for that version rather than
        leaving to the installed package: what ``transforms="auto"`` runs,
        and the settings it passes under any ``transforms``. A recipe is read
        from upstream for one checkpoint, so a version gains one only when
        someone has checked it; registering the backend refuses a pinned
        checkpoint without one.

        Args:
            version: A model version with a pinned checkpoint.

        Returns:
            The recipe's settings by name.

        Raises:
            KeyError: If the backend pins no recipe for ``version``.
        """
        if version not in cls.recipes:
            raise KeyError(f"{cls.__name__} pins no recipe for {version!r}")
        return types.MappingProxyType(cls.recipes[version])

    # -- hooks the rest of the package calls on every registered backend ----

    @classmethod
    def prefetch(cls, version: str, *, download: bool = True) -> None:
        """Fetches what the model needs beside its checkpoint's weights.

        :func:`lazy.download_checkpoint` calls it before fetching the
        weights, and :func:`lazy.is_cached` with ``download=False``, so that
        a model with more to fetch (source code that is not on PyPI, say)
        can be warmed up before going offline. The default fetches nothing.

        Args:
            version: The model version whose weights are being fetched.
            download: Whether to fetch what is missing; if False, only check
                that it is already there.

        Raises:
            ImportError: If something the model needs is missing and
                ``download`` is False, or cannot be fetched.
        """
        del version, download  # Unused: nothing to fetch.

    @classmethod
    def clear_upstream_caches(cls) -> None:
        """Empties the caches the upstream package keeps of its own.

        :func:`lazy.clear_model_cache` calls it, so that the memory held by
        an upstream cache of checkpoints or networks comes back with the
        package's own. The default has nothing to empty.
        """
        return

    @classmethod
    def setup(cls, *, dry_run: bool) -> bool:
        """Finishes installing the model where its pip extra cannot.

        ``lazy setup`` calls it on every registered backend, or on those
        named on its command line. It installs or fetches what PyPI cannot
        provide, prints a line saying what it did, and does nothing when the
        extra is not installed or the install is already complete, so that
        it is safe to run again. The default has nothing to do and prints
        nothing.

        Args:
            dry_run: Say what would be done, and change nothing.

        Returns:
            Whether the model is complete, or would be after a dry run;
            True for a model whose extra is not installed.
        """
        del dry_run  # Unused: nothing to do.
        return True

    # -- fitting -----------------------------------------------------------

    def _device_problem(self, device: str) -> str | None:
        """Why this model cannot run on ``device`` here, or None if it can.

        A backend overrides it for a limit of its own model or settings.
        Under ``device="auto"`` a problem moves the model to the CPU, with
        a warning; a device named outright raises.

        Args:
            device: A resolved device, such as ``"mps"``.

        Returns:
            The reason, as a clause, or None.
        """
        del device  # Unused: no limit by default.
        return None

    def _refuse_device(self, device: str, problem: str) -> None:
        """Raises the error for a named device the model cannot use.

        Args:
            device: The device named, such as ``"mps"``.
            problem: Why, from :meth:`_device_problem`.

        Raises:
            ValueError: Always.
        """
        raise ValueError(
            f"{self.display_name} cannot run on device={device!r} here: "
            f"{problem}. Use device='cpu' or device='auto'."
        )

    def _resolve_device(self) -> bool:
        """Sets ``device_`` from ``device``, and ``mixed_precision_`` for it.

        Reduced precision exists only on a GPU; on a CPU every backend runs
        in float32.

        Returns:
            Whether ``"auto"`` moved the model to the CPU, with a warning,
            from a GPU that :meth:`_device_problem` rules out.

        Raises:
            ValueError: If ``device`` is not a device, or names one that
                :meth:`_device_problem` rules out.
            RuntimeError: If the requested accelerator is unavailable.
        """
        device = _device.resolve_device(self.device)
        problem = None if device == "cpu" else self._device_problem(device)
        if problem is not None:
            if not _device.is_auto(self.device):
                self._refuse_device(device, problem)
            _warnings.warn(
                f"{self.display_name} cannot run on device={device!r} here: "
                f"{problem}. device='auto' runs it on the CPU instead; pass "
                "device='cpu' to do so without this warning.",
                PerformanceWarning,
            )
            device = "cpu"
        self.device_ = device
        self.mixed_precision_ = bool(self.mixed_precision) and str(
            self.device_
        ).startswith("cuda")
        return problem is not None

    @own_precision()
    def _fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        # A missing backend package is the likeliest reason a first fit
        # fails, so it is reported before any parameter complaint, except
        # an unknown version: the table of versions needs no package.
        self._check_version()
        self._import_backend()
        self._before_fit(X, y)
        fell_back = self._start_fit()
        if y.min() == y.max():
            self._fit_constant(float(y[0]), len(y))
            return
        self._fit_groups(X, y, fell_back, self._fit_group)
        self.native_grid_ = self._native_grid()
        self.provenance_ = {
            **getattr(self, "provenance_", {}),
            **self._recipe(),
        }
        self._after_fit()

    @own_precision()
    def _fit_classes(self, X: pd.DataFrame, y: _typing.IntArray) -> None:
        # Neither the limit nor a missing class head needs the package, so
        # both are reported before it is imported.
        self._check_version()
        self._check_class_limit()
        if self.n_classes_ > 1 and not self._has_class_head():
            raise NotImplementedError(self._no_classifier())
        self._import_backend()
        fell_back = self._start_fit()
        if self.n_classes_ == 1:
            self.n_context_ = int(len(y))
            self.provenance_ = {
                "backend": self.backend,
                "version": self.version,
                "task": "classification",
                "n_classes": 1,
                "class_prior": self.class_prior,
                "class_extension": self.class_extension,
            }
            return
        self._fit_groups(X, y, fell_back, self._fit_class_group, strata=y)
        ecoc_codebook = getattr(self, "_ecoc_codebook_", None)
        ecoc_info = (
            {
                "lazy_ecoc": {
                    "max_classes": int(self.max_classes[self.version]),
                    "n_tasks": int(len(ecoc_codebook)),
                }
            }
            if ecoc_codebook is not None
            else {}
        )
        self.provenance_ = {
            **getattr(self, "provenance_", {}),
            **self._recipe(),
            "task": "classification",
            "n_classes": self.n_classes_,
            "class_shuffle": self.class_shuffle,
            "class_prior": self.class_prior,
            "class_extension": self.class_extension,
            **ecoc_info,
        }

    def _start_fit(self) -> bool:
        """Validates the parameters, then resolves the seed and the device.

        Runs once the package is imported, for either task.

        Returns:
            Whether ``device="auto"`` moved the model to the CPU, as
            :meth:`_resolve_device` says.
        """
        self._check_uniform_params()
        self._check_backend_params()
        if not self._classifies():
            self._check_regression_params()
        _progress.check_progress(self.progress)
        self.random_state_ = _resolve_seed(self.random_state)
        return self._resolve_device()

    def _fit_groups(
        self,
        X: pd.DataFrame,
        y: _typing.FloatArray | _typing.IntArray,
        fell_back: bool,
        fit_group: Callable[..., Any],
        strata: _typing.IntArray | None = None,
    ) -> None:
        """Loads the checkpoint, plans the members and fits every group.

        Args:
            X: The whole context, shape (n_rows, n_features).
            y: Its targets, or its classes' codes, shape (n_rows,).
            fell_back: Whether ``device="auto"`` moved the model to the CPU,
                which has warned already.
            fit_group: :meth:`_fit_group` or :meth:`_fit_class_group`.
            strata: Each row's class, by which bags are stratified; or None.
        """
        specs = _transforms.parse(self.transforms)
        if not fell_back:
            self._warn_if_slow_on_cpu()
        self._load_checkpoint()
        self.softmax_temperature_: float | None = (
            self._auto_softmax_temperature()
            if self.softmax_temperature == AUTO
            else float(self.softmax_temperature)
        )
        self.outlier_threshold_ = self._resolve_outlier_threshold(specs)
        n_rows, n_features = X.shape
        self.n_context_ = int(n_rows)
        self.bag_rows_ = _members.resolve_count(
            self.bag_size, n_rows, "bag_size"
        )
        n_kept = _members.resolve_count(
            self.max_features, n_features, "max_features"
        )
        self.bagging_ = self.bag_rows_ < n_rows
        self._warn_if_bags_too_small()
        self._warn_if_context_too_large(n_rows)
        self.kv_cache_: bool | str = self.kv_cache
        self.member_groups_ = _members.plan(
            n_estimators=self._n_members(),
            transforms=specs,
            native_transforms=self.native_transforms,
            feature_shuffle=self.feature_shuffle,
            bag_rows=self.bag_rows_,
            n_rows=n_rows,
            n_features=n_features,
            random_state=self.random_state_,
            supports_native_bagging=self.supports_native_bagging,
            auto_tokens=self.auto_tokens,
            n_kept=n_kept,
            native_feature_shuffle=self.native_feature_shuffle,
            strata=strata,
        )
        features = X.to_numpy(dtype=np.float64)
        self.transformers_: list[_transforms.ScaffoldTransform | None] = []
        self.clippers_: list[_transforms.SoftClip | None] = []
        self.handles_: list[Any] = []
        codebook: _typing.IntArray | None = None
        ecoc_slots: list[list[tuple[str, int]]] | None = None
        if self._uses_lazy_ecoc():
            limit = int(self.max_classes[self.version])
            codebook = _ecoc.draw_codebook(
                self.n_classes_, limit, self.random_state_
            )
            ecoc_slots = []
        self._ecoc_codebook_ = codebook
        self._ecoc_slots_ = ecoc_slots
        threshold = self.outlier_threshold_
        scaffold_clip = (
            threshold is not None and not self.native_outlier_clipping
        )
        for group in self.member_groups_:
            rows = slice(None) if group.rows is None else group.rows
            context = features[rows]
            columns = _subset(context, group)
            transformer = (
                None
                if group.scaffold is None
                else _transforms.ScaffoldTransform(
                    group.scaffold,
                    group.seed,
                    _subset(self.is_categorical_, group),
                    self.quantile_method,
                ).fit(columns)
            )
            self.transformers_.append(transformer)
            clipper = None
            if scaffold_clip and threshold is not None:
                transformed = (
                    columns
                    if transformer is None
                    else transformer.transform(columns)
                )
                clipper = _transforms.SoftClip(threshold).fit(
                    transformed, self._transformed_categorical(group)
                )
            self.clippers_.append(clipper)
            prepared = self._prepare(context, group, transformer, clipper)
            self._log(
                f"fitting group {group.index} ({group.n_members} members) on "
                f"{len(prepared)} context rows ({self.device_})"
            )
            if codebook is None:
                self.handles_.append(fit_group(prepared, y[rows], group))
                continue
            slots: list[tuple[str, int]] = []
            y_codes = y[rows].astype(np.intp, copy=False)
            for task_index in range(len(codebook)):
                y_task = _ecoc.encode(codebook, y_codes, task_index)
                if np.unique(y_task).size < 2:
                    slots.append(("constant", int(y_task[0])))
                    continue
                task_group = dataclasses.replace(
                    group, seed=_ecoc.task_seed(group.seed, task_index)
                )
                self.handles_.append(fit_group(prepared, y_task, task_group))
                slots.append(("handle", len(self.handles_) - 1))
            assert ecoc_slots is not None  # Initialized alongside codebook.
            ecoc_slots.append(slots)
        if len(self.handles_) == 1:
            self.regressor_ = self.handles_[0]

    def _has_class_head(self) -> bool:
        """Whether the backend implements the class hooks."""
        hook = type(self)._fit_class_group  # noqa: SLF001 - its own hook.
        return hook is not ContextEnsembleEstimator._fit_class_group

    def _uses_lazy_ecoc(self) -> bool:
        """Whether this classification fit runs LAZY's opt-in ECOC."""
        if not self._classifies() or self.class_extension != "ecoc":
            return False
        limit = self.max_classes.get(self.version)
        return limit is not None and self.n_classes_ > limit

    def _group_n_classes(self) -> int:
        """Class count seen by each native group (``limit`` under ECOC)."""
        if getattr(self, "_ecoc_codebook_", None) is not None:
            return int(self.max_classes[self.version])
        return int(self.n_classes_)

    def _iter_group_handles(
        self,
    ) -> Iterator[tuple[_members.MemberGroup, Any]]:
        """Yields ``(group, handle)`` pairs for all native backend handles."""
        slots = getattr(self, "_ecoc_slots_", None)
        if slots is None:
            yield from zip(self.member_groups_, self.handles_, strict=True)
            return
        for group, group_slots in zip(self.member_groups_, slots, strict=True):
            for kind, value in group_slots:
                if kind == "handle":
                    yield group, self.handles_[value]

    def _check_class_extension(self) -> None:
        """Validates ``class_extension`` before class limits or imports."""
        if not (
            isinstance(self.class_extension, str)
            and self.class_extension in CLASS_EXTENSIONS
        ):
            raise ValueError(
                f"class_extension must be one of {CLASS_EXTENSIONS}: "
                f"{self.class_extension=}"
            )

    def _check_class_limit(self) -> None:
        """Refuses more classes than the model takes, naming who takes them.

        Raises:
            ValueError: If ``n_classes_`` exceeds the version's
                ``max_classes`` and neither its package nor
                ``class_extension="ecoc"`` extends it.
        """
        self._check_class_extension()
        limit = self.max_classes.get(self.version)
        n_classes = self.n_classes_
        if limit is None or n_classes <= limit:
            return
        if self.class_extension == "ecoc" or self.version in self.many_classes:
            return
        caveat = (
            " (unconfirmed until its classifier checkpoint is pinned)"
            if self.version in self.unconfirmed_classes
            else ""
        )
        alternatives = _class_alternatives(
            n_classes, self.backend, self.version
        )
        ecoc_hint = (
            " Or pass class_extension='ecoc' to run LAZY's error-correcting "
            "output codes."
            if self._has_class_head()
            else ""
        )
        raise ValueError(
            f"{self.display_name} {self.version} takes at most {limit} "
            f"classes{caveat}, and this target has {n_classes}. "
            f"{alternatives}{ecoc_hint}"
        )

    def _fit_constant(self, value: float, n_rows: int) -> None:
        """Fits a context whose targets all equal ``value``, with no network.

        Every query's answer is then a point mass at ``value``, as
        scikit-learn's regressors answer a constant target, so neither the
        checkpoint nor the members' contexts are needed. ``provenance_``
        holds ``backend``, ``version`` and ``constant_target``.

        Args:
            value: The context targets' one value.
            n_rows: Context rows ``fit`` was given.
        """
        self.constant_target_ = value
        self.n_context_ = int(n_rows)
        self.native_grid_ = constant_grid(value)
        self.provenance_ = {
            "backend": self.backend,
            "version": self.version,
            "constant_target": value,
        }

    def _check_version(self) -> None:
        """Validates ``version``, before anything is imported or loaded.

        Raises:
            UnknownNameError: If the backend pins no weights at ``version``.
        """
        known = _hub.list_versions(self.backend or "")
        if known and self.version not in known:
            raise _hub.unknown_name(
                "version", self.version, known, self.backend
            )

    def _check_uniform_params(self) -> None:
        """Validates the uniform parameters, before anything is loaded."""
        check_chunk_size(self.chunk_size)
        valid_cache = isinstance(self.kv_cache, bool | str) and any(
            self.kv_cache == mode and type(self.kv_cache) is type(mode)
            for mode in self.kv_cache_modes
        )
        if not valid_cache:
            raise ValueError(
                f"kv_cache must be one of {self.kv_cache_modes}: "
                f"{self.kv_cache=}"
            )
        if not isinstance(self.feature_shuffle, bool):
            raise ValueError(
                f"feature_shuffle must be a bool: {self.feature_shuffle=}"
            )
        if not isinstance(self.class_shuffle, bool):
            raise ValueError(
                f"class_shuffle must be a bool: {self.class_shuffle=}"
            )
        _calibration.check_class_prior_spec(self.class_prior)
        self._check_class_extension()
        _transforms.parse(self.transforms)
        _members.resolve_count(self.bag_size, 1, "bag_size")
        _members.resolve_count(self.max_features, 1, "max_features")
        if self.random_state is not None and not is_integer(self.random_state):
            raise ValueError(
                f"random_state must be an int or None: {self.random_state=}"
            )
        self._n_members()
        temperature = self.softmax_temperature
        if temperature != AUTO:
            if not _is_positive_real(temperature):
                raise ValueError(
                    "softmax_temperature must be 'auto' or a positive number: "
                    f"{self.softmax_temperature=}"
                )
            if not self._has_softmax():
                raise ValueError(
                    f"{self.display_name} has no softmax output, so "
                    "softmax_temperature must be 'auto': "
                    f"{self.softmax_temperature=}"
                )
        if not isinstance(self.mixed_precision, bool):
            raise ValueError(
                f"mixed_precision must be a bool: {self.mixed_precision=}"
            )
        threshold = self.outlier_threshold
        if not (
            threshold is None
            or threshold == AUTO
            or _is_positive_real(threshold)
        ):
            raise ValueError(
                "outlier_threshold must be 'auto', None or a positive number "
                f"of standard deviations: {self.outlier_threshold=}"
            )

    def _resolve_outlier_threshold(
        self, specs: tuple[_transforms.TransformSpec, ...] | None
    ) -> float | None:
        """The clip threshold in force: ``"auto"`` follows ``transforms``.

        Args:
            specs: The parsed ``transforms``; None for the model's own recipe.

        Returns:
            The threshold in standard deviations, or None for no clip.
        """
        if self.outlier_threshold is None:
            return None
        if self.outlier_threshold == AUTO:
            if specs is None:
                return self._auto_outlier_threshold()
            return None
        return float(self.outlier_threshold)

    def _n_members(self) -> int:
        """The ensemble size, validated."""
        n_estimators = self.n_estimators
        if not is_integer(n_estimators) or n_estimators < 1:
            raise ValueError(
                f"n_estimators must be a positive int: {self.n_estimators=}"
            )
        return int(n_estimators)

    def _warn_if_slow_on_cpu(self) -> None:
        """Warns when ``"auto"`` fell back to the CPU for a GPU model."""
        # Imported here: the registry imports every backend, hence this.
        from lazy.models import registry  # noqa: PLC0415

        auto = _device.is_auto(self.device)
        friendly_here = (
            self.cpu_friendly or self.version in self.cpu_friendly_versions
        )
        if friendly_here or not auto or self.device_ != "cpu":
            return
        friendly = []
        for name, cls in sorted(registry.ESTIMATORS.items()):
            if getattr(cls, "cpu_friendly", False):
                friendly.append(f"LazyModel({name!r})")
            friendly.extend(
                f"LazyModel({name!r}, version={version!r})"
                for version in getattr(cls, "cpu_friendly_versions", ())
            )
        models = " or ".join(friendly)
        suggestion = (
            f"For CPU work prefer a CPU-friendly model: {models}. "
            if friendly
            else ""
        )
        _warnings.warn(
            f"PyTorch sees no GPU, so device='auto' runs {self.display_name} "
            f"on the CPU. {self.display_name} runs slowly on CPU"
            f"{self.cpu_note}. {suggestion}Pass "
            "device='cpu' to run it there anyway without this warning; see "
            "'Supported models' in the documentation.",
            PerformanceWarning,
        )

    def _warn_if_bags_too_small(self) -> None:
        """Warns when bags are so small an int was likely meant as a float."""
        if not self.bagging_ or self.bag_rows_ >= _members.MIN_BAG_ROWS:
            return
        _warnings.warn(
            f"bag_size={self.bag_size!r} gives each member only "
            f"{self.bag_rows_} context row(s). An int bag_size is a row "
            "count and a float one a fraction of the context: bag_size=1 is "
            "one row, bag_size=1.0 all of them.",
            _warnings.LazyWarning,
        )

    def _warn_if_context_too_large(self, n_rows: int) -> None:
        """Warns when a member's context exceeds what the model handles."""
        limit = self.recommended_max_context
        if limit is None or self.bag_rows_ <= limit:
            return
        needed = -(-n_rows // limit)
        seen = (
            f"each bag has {self.bag_rows_:,} of the context's {n_rows:,}"
            if self.bagging_
            else f"this one has {n_rows:,}"
        )
        note = (
            self.context_limit_note
            or "degrades on contexts larger than about {limit:,} rows"
        )
        _warnings.warn(
            f"{self.display_name} {note.format(limit=limit)}, and {seen}. "
            "Bag the context in smaller pieces: "
            f"pass bag_size={limit} with n_estimators >= {needed} so the "
            "members together cover it.",
            ContextSizeWarning,
        )

    def _recipe(self) -> dict[str, Any]:
        """What the ensemble was, for ``provenance_``."""
        first = self.member_groups_[0]
        members: list[_members.MemberSpec] = []
        for group in self.member_groups_:
            members.extend(group.members)
        return {
            "n_estimators": int(self.n_estimators),
            "transforms": [
                "auto" if m.transform is None else m.transform.name
                for m in sorted(members, key=lambda m: m.index)
            ],
            "feature_shuffle": self.feature_shuffle,
            "feature_columns": (
                None if first.columns is None else int(first.columns.size)
            ),
            "random_state": self.random_state_,
            "bag_rows": self.bag_rows_ if self.bagging_ else None,
            "kv_cache": self.kv_cache_,
            "chunk_size": int(self.chunk_size),
            "softmax_temperature": self.softmax_temperature_,
            "mixed_precision": self.mixed_precision_,
            "outlier_threshold": self.outlier_threshold_,
            "groups": len(self.member_groups_),
        }

    # -- predicting ----------------------------------------------------------

    def _prepare(
        self,
        features: Any,
        group: _members.MemberGroup,
        transformer: _transforms.ScaffoldTransform | None,
        clipper: _transforms.SoftClip | None = None,
    ) -> Any:
        """A group's view of some features: subset, transformed and permuted.

        The group's columns are taken first, then transformed, clipped and
        permuted. A torch tensor goes through the transform's forward, and
        keeps its gradient through it and the clip.

        Args:
            features: Features, a numpy array or a torch tensor of shape
                (n_rows, n_features).
            group: The member group.
            transformer: Its fitted transform, or None.
            clipper: Its fitted clip, or None.

        Returns:
            The view, of the kind of ``features``, shape (n_rows,
            n_view_columns).
        """
        on_graph = array_api_compat.is_torch_array(features)
        features = _subset(features, group)
        if transformer is not None:
            features = (
                transformer.forward(features)
                if on_graph
                else transformer.transform(features)
            )
        if clipper is not None:
            features = clipper.transform(features)
        if group.permutation is None:
            return features
        return features[:, self._view_columns(group, features.shape[1])]

    def _view_columns(
        self, group: _members.MemberGroup, n_columns: int
    ) -> _typing.IntArray:
        """The column of the transformed features behind each of a view's.

        Args:
            group: The member group.
            n_columns: The columns of its transformed features: those it
                keeps (``max_features``), or twice as many under
                ``"+original"``.

        Returns:
            The group's permutation, applied to both halves alike under
            ``"+original"``; the identity without one. Shape (n_columns,).
        """
        if group.permutation is None:
            return np.arange(n_columns)
        size = group.permutation.size
        return np.concatenate(
            [group.permutation + k * size for k in range(n_columns // size)]
        )

    def _transformed_categorical(
        self, group: _members.MemberGroup
    ) -> npt.NDArray[np.bool_]:
        """Which of a group's transformed columns are categorical.

        Args:
            group: The member group.

        Returns:
            The mask of the features, doubled under ``"+original"``, shape
            (n_transformed_columns,).
        """
        original = group.scaffold is not None and group.scaffold.original
        mask = _subset(self.is_categorical_, group)
        return np.tile(mask, 2 if original else 1)

    def _categorical_columns(
        self, group: _members.MemberGroup
    ) -> npt.NDArray[np.bool_]:
        """Which columns of a group's view are categorical, in its order.

        A backend passes this to its model's own handling of categories in
        :meth:`_fit_group`, where the view is the features it gets.

        Args:
            group: The member group.

        Returns:
            One boolean per column of the view, shape (n_view_columns,):
            the mask of the features, doubled under ``"+original"`` and
            permuted as the view is.
        """
        mask = self._transformed_categorical(group)
        return mask[self._view_columns(group, mask.size)]

    @own_precision()
    def _predict_chunk(
        self, features: _typing.FloatArray
    ) -> distributions.Distribution:
        """Every group's prediction for some query features, combined."""
        self._restore_caches()
        if self.member_combination == "quantile_trimmed_average":
            return self._predict_trimmed(features)
        parts = [
            self._check_group_output(
                self._predict_group(
                    handle, self._prepare(features, group, fitted, clipper)
                ),
                len(features),
            )
            for handle, group, fitted, clipper in zip(
                self.handles_,
                self.member_groups_,
                self.transformers_,
                self.clippers_,
                strict=True,
            )
        ]
        return self._combine(parts)

    def _predict_trimmed(
        self, features: _typing.FloatArray
    ) -> distributions.QuantileDistribution:
        """Every member's prediction, combined by a trimmed average."""
        members: list[distributions.QuantileDistribution] = []
        for handle, group, fitted, clipper in zip(
            self.handles_,
            self.member_groups_,
            self.transformers_,
            self.clippers_,
            strict=True,
        ):
            answers = self._predict_members(
                handle, self._prepare(features, group, fitted, clipper)
            )
            if len(answers) != group.n_members:
                raise RuntimeError(
                    f"{type(self).__name__}._predict_members returned "
                    f"{len(answers)} members for a group of {group.n_members}"
                )
            for answer in answers:
                self._check_group_output(answer, len(features))
                if not isinstance(answer, distributions.QuantileDistribution):
                    raise TypeError("a trimmed average needs quantiles")
                members.append(answer)
        return distributions.QuantileDistribution.trimmed_average(
            members, self._member_trim_fraction()
        )

    def _check_group_output(
        self, part: object, n_rows: int
    ) -> distributions.Distribution:
        """``_predict_group``'s answer, once it is checked against the contract.

        Args:
            part: What ``_predict_group`` returned.
            n_rows: How many query rows it was given.

        Returns:
            ``part`` itself, unchanged.

        Raises:
            TypeError: If ``part`` is not a distribution of the kind
                ``native_output`` declares.
            RuntimeError: If it does not have one row per query.
        """
        kinds = _NATIVE_TYPES[self.native_output]
        if not isinstance(part, kinds):
            expected = " or ".join(kind.__name__ for kind in kinds)
            raise TypeError(
                f"{type(self).__name__}._predict_group returned a "
                f"{type(part).__name__}, but native_output="
                f"{self.native_output!r} needs a {expected}"
            )
        if len(part) != n_rows:
            raise RuntimeError(
                f"{type(self).__name__}._predict_group returned {len(part)} "
                f"rows for {n_rows} query rows"
            )
        return part

    def _combine(
        self, parts: list[distributions.Distribution]
    ) -> distributions.Distribution:
        """Groups' predictions as one, weighted by their members."""
        if len(parts) == 1:
            return parts[0]
        if self.member_combination == "quantile_average" and not all(
            isinstance(part, distributions.QuantileDistribution)
            for part in parts
        ):
            raise TypeError("quantile_average needs quantile outputs")
        return self._pooled(parts, distributions.QuantileDistribution, _mixture)

    def _pooled(
        self,
        parts: list[Any],
        quantiles: type[distributions.QuantileDistribution]
        | type[_differentiable.TorchQuantiles],
        mixture: Callable[[list[Any], _typing.FloatArray], Any],
        weights: _typing.FloatArray | None = None,
    ) -> Any:
        """Parts pooled as ``member_combination`` says, numpy or torch alike.

        Args:
            parts: Each group's answer, or under a trim each member's.
            quantiles: The quantile class, with ``average`` and
                ``trimmed_average``: ``QuantileDistribution`` or
                ``TorchQuantiles``.
            mixture: Mixes parts with the groups' weights.
            weights: Each group's weight, summing to 1, shape (n_parts,),
                or None for its share of the members
                (:meth:`_group_weights`). A trim ignores it.

        Returns:
            The pooled answer.
        """
        if self.member_combination == "quantile_trimmed_average":
            return quantiles.trimmed_average(
                parts, self._member_trim_fraction()
            )
        if weights is None:
            weights = self._group_weights()
        if self.member_combination == "quantile_average":
            return quantiles.average(parts, weights)
        return mixture(parts, weights)

    def _distribution_chunks(
        self, X: pd.DataFrame, size: int | None = None
    ) -> Generator[distributions.Distribution, None, None]:
        """The predicted distributions, chunk by chunk, under one bar.

        Args:
            X: Validated features, shape (n_samples, n_features), with
                n_samples >= 1.
            size: Rows per chunk, at least 1; None takes ``chunk_size``, or
                every row when it is 0. A model that does not chunk its
                queries predicts every row at once.

        Yields:
            One distribution per chunk of rows, in order; for a constant
            target, its point masses.
        """
        if size is None:
            size = int(self.chunk_size) or len(X)
        constant = getattr(self, "constant_target_", None)
        if constant is not None:
            for start in range(0, len(X), size):
                yield point_masses(constant, min(size, len(X) - start))
            return
        yield from self._chunked(
            X, size, self._predict_chunk, self._progress_postfix
        )

    def _chunked(
        self,
        X: pd.DataFrame,
        size: int,
        predict: Callable[[_typing.FloatArray], Any],
        postfix: Callable[[Any], dict[str, Any]] | None = None,
    ) -> Generator[Any, None, None]:
        """Each chunk's answer, chunk by chunk, under one progress bar.

        Args:
            X: Validated features, shape (n_samples, n_features), with
                n_samples >= 1.
            size: Rows per chunk, at least 1. A model that does not chunk
                its queries predicts every row at once.
            predict: Answers the features of a chunk, a float64 array.
            postfix: The progress bar's fields for an answer, or None.

        Yields:
            One answer per chunk of rows, in order.
        """
        features = X.to_numpy(dtype=np.float64)
        if not self.chunks_queries:
            yield predict(features)
            return
        with _progress.bar(
            self.progress,
            total=len(features),
            desc=f"{self.display_name} {self.version}",
            unit="row",
        ) as progress:
            progress.set_postfix(context=self.n_context_)
            for start in range(0, len(features), size):
                stop = min(start + size, len(features))
                self._log(f"rows {start}:{stop} of {len(features)}")
                answers = [predict(features[start:stop])]
                progress.set_postfix(
                    context=self.n_context_,
                    **({} if postfix is None else postfix(answers[0])),
                    refresh=False,
                )
                progress.update(stop - start)
                # Popped, so that this paused generator holds no chunk while
                # its caller works on it.
                yield answers.pop()

    def _predict_class_proba(self, X: pd.DataFrame) -> _typing.FloatArray:
        size = int(self.chunk_size) or len(X)
        return np.concatenate(
            list(self._chunked(X, size, self._predict_class_chunk))
        )

    def _checked_class_logits(
        self, logits: Any, n_rows: int, n_classes: int
    ) -> tuple[_typing.FloatArray, _typing.FloatArray]:
        """Checks group logits and returns ``(logits - max, exp(shifted))``."""
        checked = np.asarray(logits, dtype=np.float64)
        if checked.shape != (n_rows, n_classes):
            raise RuntimeError(
                f"{type(self).__name__}._predict_class_group returned "
                f"{checked.shape}, expected {(n_rows, n_classes)}"
            )
        top = checked.max(axis=1, keepdims=True)
        if np.isnan(checked).any() or not np.isfinite(top).all():
            raise RuntimeError(
                f"{type(self).__name__}._predict_class_group returned NaN"
                ", +inf, or a row with no finite log-probability"
            )
        shifted = checked - top
        return shifted, np.exp(shifted)

    @own_precision()
    def _predict_class_chunk(
        self, features: _typing.FloatArray
    ) -> _typing.FloatArray:
        """Every group's class probabilities, weighted by their members.

        Args:
            features: Query features, shape (n_queries, n_features).

        Returns:
            The probabilities, shape (n_queries, ``n_classes_``).

        Raises:
            RuntimeError: If a group answers with the wrong shape, ``NaN``,
                ``+inf``, or a row of ``-inf``.
        """
        self._restore_caches()
        n_rows = len(features)
        combined = np.zeros((n_rows, self.n_classes_))
        codebook = getattr(self, "_ecoc_codebook_", None)
        slots = getattr(self, "_ecoc_slots_", None)
        if codebook is None or slots is None:
            for handle, group, fitted, clipper, weight in zip(
                self.handles_,
                self.member_groups_,
                self.transformers_,
                self.clippers_,
                self._group_weights(),
                strict=True,
            ):
                _, probs = self._checked_class_logits(
                    self._predict_class_group(
                        handle, self._prepare(features, group, fitted, clipper)
                    ),
                    n_rows,
                    self.n_classes_,
                )
                combined += weight * (probs / probs.sum(axis=1, keepdims=True))
            return combined
        limit = self._group_n_classes()
        for group_slots, group, fitted, clipper, weight in zip(
            slots,
            self.member_groups_,
            self.transformers_,
            self.clippers_,
            self._group_weights(),
            strict=True,
        ):
            prepared = self._prepare(features, group, fitted, clipper)
            task_log_probs: list[_typing.FloatArray] = []
            for kind, value in group_slots:
                if kind == "constant":
                    log_probs = np.full((n_rows, limit), -np.inf)
                    log_probs[:, value] = 0.0
                else:
                    shifted, probs = self._checked_class_logits(
                        self._predict_class_group(
                            self.handles_[value], prepared
                        ),
                        n_rows,
                        limit,
                    )
                    log_probs = shifted - np.log(
                        probs.sum(axis=1, keepdims=True)
                    )
                task_log_probs.append(log_probs)
            decoded = _ecoc.decode(codebook, limit, task_log_probs)
            top = decoded.max(axis=1, keepdims=True)
            finite = np.isfinite(top)
            safe_top = np.where(finite, top, 0.0)
            probs = np.where(finite, np.exp(decoded - safe_top), 0.0)
            totals = probs.sum(axis=1, keepdims=True)
            positive = finite & (totals > 0.0)
            safe_totals = np.where(positive, totals, 1.0)
            combined += weight * np.where(positive, probs / safe_totals, 0.0)
        return combined

    def _predict_distribution(
        self, X: pd.DataFrame
    ) -> distributions.Distribution:
        return distributions.concatenate(list(self._distribution_chunks(X)))

    def _predict_pdf(
        self, X: pd.DataFrame, grid: grid_lib.Grid
    ) -> _typing.FloatArray:
        return self._tabulate(self._distribution_chunks(X), grid)

    def _pdf_blocks(
        self, X: pd.DataFrame, grid: grid_lib.Grid, size: int
    ) -> Iterator[tuple[slice, _typing.FloatArray]]:
        """Every block from one pass over the chunks, under one progress bar.

        A model that does not chunk its queries predicts each block in one
        pass, as the base class does.

        Args:
            X: Validated features, shape (n_samples, n_features), with
                n_samples >= 1.
            grid: The grid to answer on.
            size: Rows per block: a whole number of chunks, or a chunk
                itself when ``chunk_size`` is 0, so each chunk is the one a
                block of its own would have predicted.

        Yields:
            Tuples (rows, pdfs): the slice of ``X`` a block covers, and its
            un-normalized densities, shape (rows, grid.n_bins).
        """
        if not self.chunks_queries:
            yield from super()._pdf_blocks(X, grid, size)
            return
        chunk = int(self.chunk_size) or size
        with contextlib.closing(self._distribution_chunks(X, chunk)) as chunks:
            for start in range(0, len(X), size):
                stop = min(start + size, len(X))
                block = itertools.islice(chunks, -(-(stop - start) // chunk))
                yield slice(start, stop), self._tabulate(block, grid)

    def _tabulate(
        self,
        chunks: Iterable[distributions.Distribution],
        grid: grid_lib.Grid,
    ) -> _typing.FloatArray:
        """Un-normalized densities of consecutive chunks on ``grid``.

        Args:
            chunks: The distributions of consecutive chunks of rows.
            grid: The grid to answer on.

        Returns:
            Densities, shape (rows, grid.n_bins), which the caller
            normalizes once.
        """
        return tabulate(chunks, grid)

    def _default_grid(self) -> grid_lib.Grid:
        """The constructor's grid, else this model's native grid."""
        if self.y_grid is None:
            return self.native_grid
        return super()._default_grid()

    # -- the network ---------------------------------------------------------

    def _network(self) -> Any:
        """The backend's network, loaded once and shared.

        For a backend that loads its network itself, from
        :meth:`_network_loader` and :meth:`_read_network`. The network is
        filed in :mod:`lazy.models._weights` under the backend, version,
        checkpoint, device, and the precision and loader
        :meth:`_network_loader` gives, so every estimator with the same
        settings runs on one network. The instance keeps it under the same
        key, so a change of any of them finds the right network again, and
        drops it on pickling and cloning: an unpickled estimator finds it
        again on first use. The checkpoint is :meth:`_checkpoint`'s, fetched
        on first use.

        Returns:
            The network.
        """
        precision, load = self._network_loader()
        checkpoint = self._checkpoint()
        backend = self.backend or ""
        tables = _hub.tables(backend)[0]
        spec = (
            self._checkpoint_spec()
            if f"{backend}:{self.version}" in tables
            else None
        )
        cache_key = _weights.key(
            backend,
            self.version,
            checkpoint,
            self.device_,
            precision,
            load,
            checkpoint_key=getattr(spec, "key", None),
        )
        cached_key, network = getattr(self, "_network_cache", (None, None))
        if network is None or cached_key != cache_key:
            network = _weights.network(
                cache_key,
                lambda: _differentiable.frozen_on_load(
                    self._read_network(load, checkpoint)
                ),
            )
            self._network_cache = (cache_key, network)
        return network

    def _network_loader(self) -> tuple[Any, Callable[..., Any]]:
        """The weights' precision and the loader; see :meth:`_network`.

        Raises:
            NotImplementedError: Unless the backend implements it.
        """
        raise NotImplementedError(_NETWORK_HOOKS.format(type(self).__name__))

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> Any:
        """Loads the network onto ``device_``; see :meth:`_network`.

        Raises:
            NotImplementedError: Unless the backend implements it.
        """
        del load, checkpoint  # Unused: see the error.
        raise NotImplementedError(_NETWORK_HOOKS.format(type(self).__name__))

    def _clear_fitted(self) -> None:
        """Drops the fitted attributes and the memoized network.

        A fit that fails lets go of the network it loaded, which otherwise
        stays on the device while the estimator lives, even with the cache
        off.
        """
        super()._clear_fitted()
        self.__dict__.pop("_network_cache", None)
        self.__dict__.pop("_caches_pending", None)

    def __getstate__(self) -> dict[str, Any]:
        """Pickles without the network, and each handle as pickling wants it.

        Each handle is pickled as :meth:`_pickled_handle` returns it.
        ``regressor_`` is left out; :meth:`__setstate__` sets it again.
        """
        state = dict(super().__getstate__())
        state.pop("_network_cache", None)
        state.pop("_caches_pending", None)
        state.pop("regressor_", None)
        if "handles_" in state:
            state["handles_"] = [self._pickled_handle(h) for h in self.handles_]
        return state

    def _pickled_handle(self, handle: Any) -> Any:
        """A handle as a pickle holds it, by default the handle itself.

        A backend whose handles hold key/value caches returns a copy
        without them, which keeps whatever :meth:`_rebuild_caches` needs to
        record them again, such as the context. The live handle is left as
        it is.

        Args:
            handle: What :meth:`_fit_group` returned.

        Returns:
            The handle to pickle in its place.
        """
        return handle

    def _rebuild_caches(self) -> None:
        """Records again the caches :meth:`_pickled_handle` left out.

        Called on an unpickled estimator before its first prediction or
        differentiable pass, on ``device_``, under the estimator's lock, so
        that threads predicting at once rebuild once. A call that raises is
        retried by the next prediction, so it must be safe to run again
        after a partial rebuild. The default does nothing.
        """

    def _restore_caches(self) -> None:
        """Rebuilds an unpickled estimator's caches, once, before it predicts.

        Safe from several threads: the first rebuilds under the estimator's
        lock and clears the flag last, so a thread that waited for the lock,
        or that sees the flag cleared, finds every cache rebuilt. A rebuild
        that fails leaves the flag set, so the next prediction tries again.
        """
        if self.__dict__.get("_caches_pending", False):
            with _locks.network_lock(self):
                if self.__dict__.get("_caches_pending", False):
                    self._rebuild_caches()
                    self._caches_pending = False

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle on this machine, not the one that made it.

        A fitted model gets ``regressor_`` again and rebuilds its caches
        before its first prediction (:meth:`_rebuild_caches`). The pickled
        ``checkpoint_`` names a file on the machine that made the pickle.
        :meth:`_checkpoint` looks the pinned checkpoint up again through the
        hub, which downloads it only if this machine lacks it. Only a backend
        that reads its checkpoint after fitting calls it; for the others the
        flag stays unread.

        Under ``device="auto"``, a fitted model resolves ``device_`` and
        ``mixed_precision_`` again, so a model fitted on a GPU predicts on
        the CPU where there is none. ``provenance_`` records them, with the
        backend's own entries from :meth:`_relocated_provenance`. An
        explicit device is kept, unless :meth:`_device_problem` rules it out
        on this machine.

        Args:
            state: The pickled ``__dict__``.

        A pickle made before a uniform parameter existed gets its default.

        Raises:
            ValueError: If the model's explicit device cannot run it here.
        """
        # A pickle from before a uniform parameter existed gets its default.
        for name, default in UNIFORM_DEFAULTS.items():
            state.setdefault(name, default)
        if "handles_" in state:
            state.setdefault("_ecoc_codebook_", None)
            state.setdefault("_ecoc_slots_", None)
        super().__setstate__(state)
        if "handles_" in state:
            self._caches_pending = True
            if len(self.handles_) == 1:  # As _fit sets it.
                self.regressor_ = self.handles_[0]
        if "checkpoint_" in state:
            self._relocate_checkpoint = True
        if "device_" in state and _device.is_auto(self.device):
            self._resolve_device()
            self.provenance_ = {
                **self.provenance_,
                "device": self.device_,
                "mixed_precision": self.mixed_precision_,
                **self._relocated_provenance(),
            }
        elif "device_" in state and self.device_ != "cpu":
            problem = self._device_problem(self.device_)
            if problem is not None:
                self._refuse_device(self.device_, problem)

    def _relocated_provenance(self) -> dict[str, Any]:
        """The backend's provenance entries that follow the device.

        Called by :meth:`__setstate__` once it has resolved ``device_`` and
        ``mixed_precision_`` again, to bring up to date the entries the
        backend's ``_recipe`` derived from them. The default has none.

        Returns:
            Top-level ``provenance_`` entries, which replace the pickled
            ones.
        """
        return {}

    def _checkpoint(self) -> pathlib.Path:
        """The checkpoint path on this machine, relocated after unpickling.

        A backend that defers the download from the fit, by not setting
        ``checkpoint_`` there, gets it here on first use. Safe from several
        threads: the path is assigned before the flag is cleared, so a
        second thread either relocates again, to the same path, or reads
        the new one, never the pickled one.

        Returns:
            ``checkpoint_``, a :class:`pathlib.Path`.
        """
        if "checkpoint_" not in self.__dict__ or self.__dict__.get(
            "_relocate_checkpoint", False
        ):
            self.checkpoint_ = self._checkpoint_spec().download()
            self.__dict__.pop("_relocate_checkpoint", None)
        return self.checkpoint_

    def _log(self, message: str) -> None:
        """Prints a log line when ``verbose``."""
        if self.verbose:
            print(f"[{type(self).__name__}] {message}", flush=True)


def _class_alternatives(
    n_classes: int, backend: str | None, version: str
) -> str:
    """The registered backends that take ``n_classes`` classes, as a sentence.

    Those that classify now come apart from those whose classifiers #695
    adds; a limit that is not confirmed says so.

    Args:
        n_classes: The number of classes.
        backend: The backend that refused them.
        version: Its version, left out; its other versions are named.

    Returns:
        The sentence, which names each one's versions and how it goes past
        its own limit.
    """
    # Imported here: the registry imports every backend, hence this.
    from lazy.models import registry  # noqa: PLC0415

    ready: list[str] = []
    planned: list[str] = []
    for name, cls in sorted(registry.ESTIMATORS.items()):
        limits = {
            v: k
            for v, k in getattr(cls, "max_classes", {}).items()
            if not (name == backend and v == version)
        }
        ways = getattr(cls, "many_classes", {})
        unconfirmed: frozenset[str] = getattr(
            cls, "unconfirmed_classes", frozenset()
        )
        hook = ContextEnsembleEstimator._fit_class_group  # noqa: SLF001 - its hook.
        heads = cls._fit_class_group is not hook
        # Each version classifies, or will, on its own.
        now = {
            v
            for v in limits
            if heads and cls(version=v)._has_class_head()  # noqa: SLF001 - its own hook.
        }
        for classifies in (True, False):
            versions = {
                v: k for v, k in limits.items() if (v in now) is classifies
            }
            native = [v for v, k in sorted(versions.items()) if k >= n_classes]
            beyond = sorted({ways[v] for v in versions if v in ways})
            if native:
                most = max(versions[v] for v in native)
                caveat = (
                    ", unconfirmed" if set(native) <= set(unconfirmed) else ""
                )
                entry = (
                    f"{name} at {' or '.join(native)} (up to {most}{caveat})"
                )
            elif beyond:
                entry = (
                    f"{name} ({' or '.join(beyond).replace('ecoc', 'ECOC')})"
                )
            else:
                continue
            (ready if classifies else planned).append(entry)
    sentences = []
    if ready:
        sentences.append(
            f"Backends that take {n_classes} classes: {'; '.join(ready)}."
        )
    if planned:
        lead = (
            "These will too"
            if ready
            else (
                f"No backend that takes {n_classes} classes classifies yet; "
                "these will"
            )
        )
        sentences.append(
            f"{lead} once their classifiers are added ({base._ISSUE}): "  # noqa: SLF001 - lazy's own.
            f"{'; '.join(planned)}."
        )
    return " ".join(sentences) or "No registered backend takes that many."


def import_extra(
    module: str, *, needed_by: str, extra: str
) -> types.ModuleType:
    """Imports a backend's optional package, naming the extra if it is missing.

    Only the package itself missing is a missing extra; anything it fails to
    import in turn is reported as it is.

    Args:
        module: The package to import, such as ``"tabicl"``.
        needed_by: The class that needs it, for the message.
        extra: The pip extra of lazy-tfm that installs it; empty for a
            backend from another package.

    Returns:
        The imported package.

    Raises:
        ImportError: Naming the extra when ``module`` is not installed, or
            upstream's own when something it imports is missing or broken.
    """
    try:
        # What `import module` runs, so that it fails as the statement would.
        __import__(module)
    except ImportError as error:
        if (error.name or "").partition(".")[0] != module.partition(".")[0]:
            raise
        install = f"pip install 'lazy-tfm[{extra}]'" if extra else "install it"
        raise ImportError(
            f"{needed_by} needs the {module} backend: {install}"
        ) from error
    package = sys.modules[module]
    _compat.bind_submodules(package)
    return package


def _resolve_seed(random_state: int | None) -> int:
    """The ensemble's seed: ``random_state``, or fresh entropy for None.

    Every member's seed is derived from it (:func:`._members.member_seed`);
    a drawn one is kept below 2**31, as an explicit one usually is.
    """
    if random_state is None:
        return int(np.random.SeedSequence().entropy % 2**31)  # type: ignore[operator]  # entropy is an int when drawn
    return int(random_state)


def _subset(
    array: npt.NDArray[Any], group: _members.MemberGroup
) -> npt.NDArray[Any]:
    """The columns of ``array`` (its last axis) that a group keeps.

    Args:
        array: Features, shape (n_rows, n_features), or one value per
            feature, shape (n_features,).
        group: The member group; its ``columns`` (``max_features``), or
            None for all of them.

    Returns:
        ``array`` itself without a subset, else its kept columns in order.
    """
    return array if group.columns is None else array[..., group.columns]


def _is_positive_real(value: object) -> bool:
    """Whether ``value`` is a finite real number above zero, and not a bool."""
    return (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool | np.bool_)
        and bool(np.isfinite(float(value)))
        and float(value) > 0
    )


def check_chunk_size(chunk_size: object) -> None:
    """Checks that ``chunk_size`` is a non-negative integer.

    Args:
        chunk_size: Rows per prediction pass; 0 means one pass.

    Raises:
        ValueError: If ``chunk_size`` is not a non-negative integer.
    """
    if not is_integer(chunk_size) or chunk_size < 0:
        raise ValueError(
            "chunk_size must be a non-negative int (0 means one pass): "
            f"{chunk_size=}"
        )


def is_integer(value: object) -> TypeGuard[int]:
    """Whether ``value`` is a Python or NumPy integer, and not a bool.

    Typed as a guard for ``int``, which NumPy integers stand in for.
    """
    return isinstance(value, numbers.Integral) and not isinstance(
        value, bool | np.bool_
    )


def point_masses(
    value: float, n_rows: int
) -> distributions.HistogramDistribution:
    """A point mass at ``value`` for each of ``n_rows`` rows.

    The answer to a constant target: all of the mass in a zero-width
    bucket at ``value``, between two empty buckets that span the middle bin
    of :func:`constant_grid`, so that ``to_qp`` has bins of nonzero width.

    Args:
        value: The context targets' one value.
        n_rows: How many rows to answer.

    Returns:
        The distributions, one row each.
    """
    low, high = constant_grid(value).edges[1:3]
    masses = np.zeros((n_rows, 3))
    masses[:, 1] = 1.0
    return distributions.HistogramDistribution(
        np.array([low, value, value, high]), masses
    )


def constant_grid(value: float) -> grid_lib.Grid:
    """The native grid of a constant target: ``value`` a bin's centre.

    Three equal bins, histogram-normalized, spanning 1% of ``value`` on
    each side, and at least 0.01. A grid needs two bins; with three, the
    point mass at ``value`` falls in the middle one, whose centre it is (to
    float rounding), so every point estimate on the grid is ``value``.

    Args:
        value: The context targets' one value.

    Returns:
        The grid.
    """
    pad = 0.01 * max(abs(value), 1.0)
    edges = value + pad * np.array([-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0])
    return grid_lib.Grid.from_edges(edges, normalization="histogram")


def tabulate(
    chunks: Iterable[distributions.Distribution], grid: grid_lib.Grid
) -> _typing.FloatArray:
    """Un-normalized densities of consecutive chunks of rows on ``grid``.

    Args:
        chunks: The distributions of consecutive chunks of rows.
        grid: The grid to answer on.

    Returns:
        Densities, shape (rows, grid.n_bins), which the caller normalizes
        once.
    """
    blocks = [
        dist._bin_densities(grid)  # noqa: SLF001 - the caller normalizes once.
        for dist in chunks
    ]
    return blocks[0] if len(blocks) == 1 else np.concatenate(blocks)


def _mixture(
    parts: list[distributions.Distribution], weights: _typing.FloatArray
) -> distributions.Distribution:
    """Histogram parts as one distribution: summed when their buckets agree."""
    components: list[distributions.HistogramDistribution] = []
    component_weights: list[float] = []
    for part, weight in zip(parts, weights, strict=True):
        if isinstance(part, distributions.MixtureDistribution):
            components.extend(part.components)
            component_weights.extend(weight * part.weights)
        elif isinstance(part, distributions.HistogramDistribution):
            components.append(part)
            component_weights.append(float(weight))
        else:
            raise TypeError(
                f"cannot mix a {type(part).__name__}; mixtures take histograms"
            )
    bins = components[0].bins
    if all(np.array_equal(c.bins, bins) for c in components):
        masses = np.zeros_like(components[0].probabilities)
        for weight, component in zip(
            component_weights, components, strict=True
        ):
            masses += weight * component.probabilities
        return distributions.HistogramDistribution(bins, masses)
    return distributions.MixtureDistribution(
        tuple(components), np.asarray(component_weights)
    )
