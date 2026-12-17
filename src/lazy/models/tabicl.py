# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Target distributions from TabICLv2's quantile regression head.

TabICLv2 (Qu et al. 2026) is an in-context tabular foundation model whose
regressor answers with a *distribution*: 999 quantiles of the predictive CDF
per query row, not a single number. :class:`TabICLQuantile` returns them as a
:class:`~lazy.distributions.QuantileDistribution`, whose densities on any
grid come from evaluating the quantile CDF at the bin edges and differencing
(:meth:`~lazy.distributions.QuantileDistribution.on_grid`): every bin gets
exactly the mass the quantiles place inside it.

The uniform features map onto TabICL's own machinery: ``kv_cache`` onto its
key/value cache, ``feature_shuffle`` onto its Latin-square column shuffles,
``outlier_threshold`` onto its soft outlier clip and ``mixed_precision`` onto
its float16 autocast. ``transforms="auto"`` is TabICL's own recipe, pinned
here (:data:`AUTO_NORM_METHODS`, :data:`AUTO_FEAT_SHUFFLE_METHOD`,
:data:`AUTO_OUTLIER_THRESHOLD`): members alternate between no transform and
a Yeo-Johnson power transform, and every column is soft-clipped at four
standard deviations. Of the uniform transforms only ``none`` is TabICL's
own; the others are applied by lazy, since TabICL's methods of the same names
differ from them (see ``native_transforms``). TabICL cannot subsample rows,
so ``bag_size`` is scaffolded: one single-member regressor per bag, their
quantile functions averaged, as TabICL averages its own members.

What TabICL always does to the features, under any ``transforms``: missing
values are filled with the context column's mean; columns with a single
value in the context are dropped; every column is z-scored on the context
and clipped to +-100 standard deviations. Under ``transforms="auto"`` each
member then applies its norm method and the 4-sigma clip; under an explicit
``transforms`` the clip is off unless ``outlier_threshold`` is a number.

Compared with :class:`lazy.models.tabfm.TabFMHistogram`, this backbone is far
smaller (a ~100 MB checkpoint rather than ~6.6 GB) and much faster, at the cost
of a density whose resolution is set by the spacing of the quantiles rather
than by the data.

A target of classes runs TabICL's own classifier (``TabICLClassifier``), from
a checkpoint of its own beside the regressor's, on the same members: each
member also shifts the classes (``class_shuffle``), its logits are averaged
over the members and the softmax is taken at a temperature of 0.9, as
upstream's ``predict_proba`` does. The network takes ten classes; beyond
them it runs upstream's hierarchy of classifiers, which has no key/value
cache, so ``kv_cache`` is then off.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterator, Sequence
import contextlib
import contextvars
import dataclasses
import functools
import itertools
import math
from typing import Any

import numpy as np
from sklearn import base as sklearn_base
from sklearn import preprocessing

from lazy import _typing
from lazy import _warnings
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _device
from lazy.models import _differentiable
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _locks
from lazy.models import _members
from lazy.models import _progress
from lazy.models import _quantile_head
from lazy.models import _weights

__all__ = [
    "AUTO_CLASS_SHUFFLE_METHOD",
    "AUTO_FEAT_SHUFFLE_METHOD",
    "AUTO_NORM_METHODS",
    "AUTO_OUTLIER_THRESHOLD",
    "AUTO_SOFTMAX_TEMPERATURE",
    "NATIVE_PAD",
    "NATIVE_QUANTILE_BINS",
    "TabICLQuantile",
    "quantile_levels",
]

NATIVE_QUANTILE_BINS = _quantile_head.NATIVE_QUANTILE_BINS
"""Described at ``lazy.models._quantile_head.NATIVE_QUANTILE_BINS``."""

NATIVE_PAD = _quantile_head.NATIVE_PAD
"""Described at ``lazy.models._quantile_head.NATIVE_PAD``."""

quantile_levels = _quantile_head.quantile_levels
"""A function of ``n_quantiles`` that returns the cumulative probabilities
TabICL's quantile outputs sit at, an array of shape ``(n_quantiles,)``.
"""

# TabICLv2's own recipe, ``transforms="auto"``, written out here so that the
# installed upstream version cannot change it: the values TabICLRegressor
# 2.2.1 defaults to, each passed explicitly.

AUTO_NORM_METHODS: tuple[str, ...] = ("none", "power")
"""The norm methods members cycle through under ``transforms="auto"``."""

AUTO_FEAT_SHUFFLE_METHOD = "latin"
"""How members' columns are permuted when ``feature_shuffle=True``."""

AUTO_OUTLIER_THRESHOLD = 4.0
"""The soft outlier clip of the recipe, in standard deviations."""

_CLIP_OFF = math.inf
"""The threshold that turns upstream's clip off: its bounds become infinite, and
it then returns every value unchanged.
"""

_PINNED_REGRESSOR_ARGS: dict[str, Any] = {
    # The most members per forward pass; on a GPU, fewer when one pass's
    # column embeddings would not fit (see _memory_plan).
    "batch_size": 8,
    # FlashAttention-3 needs its own package on a Hopper GPU, and swaps the
    # attention kernel where it runs; off, so that the kernel never depends
    # on what happens to be installed.
    "use_fa3": False,
    # Where the column embeddings wait for the row-wise stage. On a CPU
    # upstream keeps them where they are computed; on a GPU, _memory_plan
    # replaces these with an explicit place and an inference config.
    "offload_mode": "auto",
    "disk_offload_dir": None,
    # The checkpoint is handed over by path; a missing file is an error,
    # never a download of upstream's default.
    "allow_auto_download": False,
    # PyTorch's own thread count.
    "n_jobs": None,
    # Built by upstream from the arguments here.
    "inference_config": None,
    "verbose": False,
}
"""Every other TabICLRegressor argument, pinned. None of them changes an answer
beyond float rounding, but none is left to upstream either.
"""

_MEMORY_SHARE = 0.6
"""The largest share of the GPU memory the process may still allocate
(:func:`lazy.models._device.dedicated_memory_left`) that a pass's column
embeddings, beside the key/value caches already recorded, may take."""

_CHUNK_MEMORY_SHARE = 0.25
"""The largest share of the GPU memory the process may hold in all
(:func:`lazy.models._device.memory_allowance`) that upstream sizes a planned
pass's chunks for, in place of the memory free at the time, so that how the
rows and columns are chunked does not depend on other processes."""

_CHUNK_MEMORY_FLOOR = 2 * 2**30
"""The bytes a planned pass's chunks are sized for where a quarter of the
allowance is less, as long as the plan leaves that much: the floor raises the
quarter, never beyond the room."""

_CONTEXT_HEADROOM = 512 * 2**20
"""Bytes of the allowance left to the CUDA context and other device memory
that PyTorch's allocator does not count. Fixed, so that the chunks never
depend on a measurement; the context took 329 MiB on an RTX 5080 with torch
2.14 and CUDA 13 after a fit and a prediction."""


@dataclasses.dataclass
class _Chunking:
    """What a planned pass's chunks are sized beside, and what befell them.

    Attributes:
        residents: :attr:`_MemoryPlan.residents`.
        short: The allowance and the weights' bytes, when the plan left less
            room than upstream's smallest chunk needs; None otherwise.
        out_of_memory: The stages a chunk of which ran out of memory, which
            upstream then ran again in smaller chunks.
    """

    residents: int
    short: tuple[int, int] | None = None
    out_of_memory: set[str] = dataclasses.field(default_factory=set)


_CHUNKING: contextvars.ContextVar[_Chunking | None] = contextvars.ContextVar(
    "_CHUNKING", default=None
)
"""The running pass's :class:`_Chunking`; None outside a plan, where upstream
sizes the chunks for the memory free."""

_HOST_COLUMN_CONFIG: dict[str, Any] = {
    # Upstream's offload would otherwise use page-locked memory, which
    # PyTorch rounds up to a power of two and caches after use, and staging
    # buffers that the shared network's managers keep; ordinary memory of
    # the exact size goes back to the system when freed.
    "max_pinned_memory_mb": 0,
    "use_async": False,
}
"""Upstream's column-stage settings on a GPU: embeddings that leave it go to
ordinary host memory."""

AUTO_CLASS_SHUFFLE_METHOD = "shift"
"""How members permute the classes when ``class_shuffle=True``."""

AUTO_SOFTMAX_TEMPERATURE = 0.9
"""The classifier's softmax temperature under ``softmax_temperature="auto"``."""

_CLASS_RECIPES: dict[str, dict[str, Any]] = {
    "v2": {
        "class_shuffle_method": AUTO_CLASS_SHUFFLE_METHOD,
        "softmax_temperature": AUTO_SOFTMAX_TEMPERATURE,
        # The members' logits are averaged, then the softmax taken.
        "average_logits": True,
        # Above the network's ten classes, upstream's hierarchy.
        "support_many_classes": True,
    },
}
"""The classifier's own settings beyond the regressor's recipe, by version:
the values TabICLClassifier 2.2.1 defaults to, each passed explicitly.
"""

_RECIPES: dict[str, dict[str, Any]] = {
    "v2": {
        "norm_methods": AUTO_NORM_METHODS,
        "feat_shuffle_method": AUTO_FEAT_SHUFFLE_METHOD,
        "outlier_threshold": AUTO_OUTLIER_THRESHOLD,
        **_PINNED_REGRESSOR_ARGS,
    },
}
"""The recipe above, by the versions it was read from upstream for. A new
version joins once its recipe is checked against upstream's.
"""


class TabICLQuantile(
    _quantile_head.QuantileHead, _ensemble.ContextEnsembleEstimator
):
    """Target distributions from the quantiles TabICLv2's regressor predicts.

    The parameters every backend shares mean what :doc:`/guide/interface`
    states; each entry below adds only what differs on TabICL.

    Args:
        version: Which pinned TabICL checkpoint to load.
        n_estimators: Ensemble members; 8 is the value the benchmarks use. A
            TabICL regressor pairs each of its column shuffles with each norm
            method, and has only one shuffle per column (a Latin square), so
            where it would run fewer members than asked, further regressors
            with seeds of their own run the rest; with a single column order
            (``feature_shuffle=False``, or one usable column) members with
            the same transform are identical, so each runs once and is
            weighted by its count. Member ``i`` takes transform ``i`` of the
            cycle, as TabICL's own do.
        transforms: Per-member feature transforms. ``"auto"`` is TabICL's own
            recipe, ``none`` and ``power`` alternating, with the 4-sigma
            clip. Only ``none`` maps onto TabICL's norm methods; every other
            name is applied by lazy and TabICL is run with no norm method of
            its own. An explicit recipe therefore differs from ``"auto"``
            even when it names the same transforms: TabICL's ``power`` is
            fitted on z-scored columns.
        feature_shuffle: TabICL's Latin-square shuffles
            (``feat_shuffle_method="latin"``; ``"none"`` when False). A
            regressor running one member keeps the columns in their given
            order.
        bag_size: Context rows per member. Scaffolded: one regressor per
            bag, with lazy's own column permutation when
            ``feature_shuffle=True``, its transforms, clip and target
            standardization fitted on the bag.
        kv_cache: ``True`` (TabICL's ``"kv"`` cache), ``"repr"`` (cached row
            representations, far smaller, re-running the in-context layers)
            or ``False``. Exact on a CPU, to float32 rounding; on a GPU with
            ``mixed_precision=True`` the cache is stored in float16, and the
            cached and uncached answers agree to float16 rounding (about
            1e-3 of the quantiles' spread). Unless ``False``, the gradient
            methods of :func:`lazy.interp.explain` and an adapter's training
            also read a constant context from a ``"kv"`` cache.
        y_grid: Default output grid; the native grid has equal-width bins,
            1,000 across the training targets' range, which extend a quarter
            of that range beyond it on each side. Densities on a grid carry
            only the mass inside it, renormalized; tabulating a row that puts
            more than 1% of its probability outside the native grid warns.
        device: Where to run.
        random_state: The ensemble's seed. A group's first regressor is
            seeded by the group's first member,
            ``SeedSequence([random_state, i])``, and every other seed is
            derived from that one.
        chunk_size: Query rows per forward pass (999 quantiles per row is
            about 8 kB). TabICL builds its keys and values from the context
            rows alone, but the batch shape can change the kernels: on a
            CPU, a one-row chunk differs by a few parts in a million of the
            quantiles' spread.
        softmax_temperature: Only ``"auto"`` for a regression: TabICL's
            quantile head has no softmax for a temperature to divide, so any
            other value raises ValueError, and ``provenance_`` records None.
            A classifier divides its averaged logits by it; ``"auto"`` is
            upstream's 0.9.
        mixed_precision: On CUDA, TabICL's float16 autocast for every
            context size (``use_amp=True``; upstream's own ``"auto"`` would
            turn it on only from 1,024 context rows or 60 features).
            Otherwise float32 (``use_amp=False``). FlashAttention-3 is
            pinned off either way.
        outlier_threshold: TabICL's own soft clip (``outlier_threshold``
            upstream), applied to each member's z-scored and transformed
            columns. ``"auto"`` is 4.0 under ``transforms="auto"``; None
            makes upstream's bounds infinite, which leaves every value
            unchanged.
        progress: A progress bar over the query rows.
        verbose: Print log messages to stdout.
        task: ``"auto"``, ``"regression"`` or ``"classification"``.
        class_shuffle: TabICL's shifts of the classes per member
            (``class_shuffle_method="shift"``; ``"none"`` when False).
        class_prior: Target class prior for classifiers: ``"context"`` (the
            default), ``"uniform"``, a mapping ``{label: weight}``, or a
            sequence of weights matching ``classes_``.

    Attributes:
        grid_: The resolved default output grid.
        native_grid_: The native grid, histogram-normalised: 1,500 bins over
            the training targets' range (all of them, bagged or not) padded
            by a quarter of it on each side; for a constant target, the
            three bins that ``ContextEnsembleEstimator`` gives it.
        checkpoint_: The pinned checkpoint file, a :class:`pathlib.Path`.
        provenance_: Which weights, code and ensemble answered, as a dict.
        regressor_: The fitted ``tabicl.TabICLRegressor``, or for classes the
            ``tabicl.TabICLClassifier``, when one serves the whole ensemble.
        handles_: Per member group, the fitted regressors that run it, with
            the members each stands for (also in ``provenance_``).
        n_quantiles_: How many quantiles the backbone returns per row.
        n_context_: Context rows ``fit`` was given.

    Examples:
        >>> est = TabICLQuantile(n_estimators=8, chunk_size=50_000)
        >>> est.chunk_size
        50000
    """

    backend = "tabicl"
    display_name = "TabICL"
    method_note = "Quantiles of TabICLv2's regression head."
    extra = "tabicl"
    upstream_package = "tabicl"
    native_output = "quantiles"
    differentiable_missing = True
    # TabICL's other norm methods are not the uniform transforms of the same
    # names: it fits them on z-scored columns (power, robust), with sklearn's
    # defaults (quantile: 1,000 quantiles of a 10,000-row subsample), with
    # its own noise and a trailing rescaling (quantile_rtdl), and nothing
    # rescales their output. lazy applies those names itself.
    native_transforms = {"none": "none"}
    auto_tokens = AUTO_NORM_METHODS
    supports_native_bagging = False
    member_combination = "quantile_average"
    kv_cache_modes = (True, False, "repr")
    # A quantile head: there is no softmax for a temperature to divide.
    has_softmax = False
    native_outlier_clipping = True
    native_categorical = False
    # On a CPU, where the conformance tests run, the cache agrees to float32
    # rounding (about 1e-6 of the quantiles' spread), and so does chunking:
    # most chunk sizes give the same bits, but a one-row chunk takes a
    # different matrix-multiply path in the cached decode, about 6e-6 of the
    # spread away. On a GPU with mixed_precision=True the cache is stored in
    # float16 and the batch shapes change the kernels: both then agree to
    # float16 rounding, about 1e-3 of the spread.
    kv_cache_rtol = 1e-4
    cpu_friendly = True
    recipes = _RECIPES
    # Beyond 10 classes, TabICL's classifier runs a hierarchy of them.
    max_classes = dict.fromkeys(_RECIPES, 10)
    many_classes = dict.fromkeys(_RECIPES, "hierarchical")
    outlier_threshold_key = "outlier_threshold"

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        version: str = "v2",
        n_estimators: int = 8,
        transforms: str | tuple[str, ...] = "auto",
        feature_shuffle: bool = True,
        max_features: int | float | None = None,
        bag_size: int | float | None = None,
        kv_cache: bool | str = True,
        y_grid: grid_lib.GridLike = None,
        categorical_features: Any = "from_dtype",
        device: str = "auto",
        random_state: int | None = 0,
        chunk_size: int = 8_192,
        softmax_temperature: float | str = "auto",
        mixed_precision: bool = True,
        outlier_threshold: float | str | None = "auto",
        progress: _progress.Progress = "auto",
        verbose: bool = False,
        task: str = "auto",
        class_shuffle: bool = True,
        class_prior: Any = "context",
        class_extension: str = "auto",
    ):
        self.version = version
        self.n_estimators = n_estimators
        self.transforms = transforms
        self.feature_shuffle = feature_shuffle
        self.max_features = max_features
        self.bag_size = bag_size
        self.kv_cache = kv_cache
        self.y_grid = y_grid
        self.categorical_features = categorical_features
        self.device = device
        self.random_state = random_state
        self.chunk_size = chunk_size
        self.softmax_temperature = softmax_temperature
        self.mixed_precision = mixed_precision
        self.outlier_threshold = outlier_threshold
        self.progress = progress
        self.verbose = verbose
        self.task = task
        self.class_shuffle = class_shuffle
        self.class_prior = class_prior
        self.class_extension = class_extension

    def _after_fit(self) -> None:
        self._expose_regressor()
        # Every regressor runs on the one shared network, whose head fixes
        # how many quantiles a row gets.
        network = self.handles_[0].regressors[0].model_
        self.n_quantiles_ = int(network.num_quantiles)

    def _expose_regressor(self) -> None:
        """Sets ``regressor_`` to upstream's estimator, when one serves all.

        The base class keeps the one group's handle there.
        """
        handle = self.__dict__.pop("regressor_", None)
        if handle is not None and len(handle.regressors) == 1:
            self.regressor_ = handle.regressors[0]

    def _fit_classes(self, X: Any, y: _typing.IntArray) -> None:
        super()._fit_classes(X, y)
        self._expose_regressor()

    def _checkpoint_spec(self) -> _hub.Checkpoint:
        # The classifier's weights are a file of their own.
        if self._classifies():
            return _hub.get_checkpoint(
                self.backend or "", f"{self.version}:classifier"
            )
        return super()._checkpoint_spec()

    def _has_softmax(self) -> bool:
        return self._classifies()

    def _auto_softmax_temperature(self) -> float | None:
        if self._classifies():
            return float(_CLASS_RECIPES[self.version]["softmax_temperature"])
        return super()._auto_softmax_temperature()

    def _class_shuffle_method(self) -> str:
        """Upstream's ``class_shuffle_method``; ``"none"`` for a regression."""
        if not (self._classifies() and self.class_shuffle):
            return "none"
        return str(_CLASS_RECIPES[self.version]["class_shuffle_method"])

    def _fit_class_group(
        self,
        X: _typing.FloatArray,
        y: _typing.IntArray,
        group: _members.MemberGroup,
    ) -> _RegressorGroup:
        if np.unique(y).size > self.max_classes[self.version]:
            # Upstream's hierarchy of classifiers refuses a key/value cache.
            self.kv_cache_ = False
        return self._fit_members(X, y, group)

    def _predict_class_group(
        self, handle: _RegressorGroup, X: _typing.FloatArray
    ) -> _typing.FloatArray:
        # Each classifier's logits are its members' average; the group's,
        # the average of those by the members each stands for, as upstream
        # averages all its members' before the softmax.
        total = sum(handle.weights)
        pooled: Any = 0.0
        for classifier, weight in zip(
            handle.regressors, handle.weights, strict=True
        ):
            self._attach_network(classifier)
            with (
                _lending(classifier),
                self._planned_prediction(classifier, len(X)),
            ):
                logits = _averaged_logits(classifier, X)
            pooled = pooled + (weight / total) * logits
        logits = np.full((len(X), self._group_n_classes()), -np.inf)
        # A bag that lacks a class has no column for it.
        present = np.asarray(handle.regressors[0].classes_, dtype=np.intp)
        logits[:, present] = pooled / self._temperature()
        return logits

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> _RegressorGroup:
        # Each group is standardized on its own rows, a bagged member on its
        # bag.
        y, offset, scale = _standardized(y)
        # The features stay float64: upstream fits its scaling and power
        # transform in float64, and casts to float32 only for the model.
        handle = self._fit_members(X, y, group)
        return dataclasses.replace(handle, offset=offset, scale=scale)

    def _fit_members(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray | _typing.IntArray,
        group: _members.MemberGroup,
    ) -> _RegressorGroup:
        """Regressors that together run exactly the group's members.

        Upstream pairs each of its column shuffles with each norm method and
        keeps the first ``n_estimators`` pairs, so it runs fewer members
        than asked when there are too few shuffles: a Latin square has one
        per column, and ``feat_shuffle_method="none"`` (or one member) has
        one. The shortfall is made up by further regressors with seeds of
        their own, which start a fresh cycle of the norm methods. When
        there is only one shuffle, every member with a norm method is the
        same member, so each norm method runs once and is weighted by the
        members it stands for.

        A classifier's members also differ by their shift of the classes,
        so with class shuffles on they are all distinct members.

        Args:
            X: The group's prepared context features, float64, shape
                ``(n_rows, n_features)``.
            y: Their standardized targets, float32, or their classes' codes,
                shape ``(n_rows,)``.
            group: The members to run.

        Returns:
            The fitted regressors, with the members each stands for.

        Raises:
            RuntimeError: If upstream ran members other than the planned
                ones, which would make the weights wrong.
        """
        methods = list(
            AUTO_NORM_METHODS
            if group.native_transforms is None
            # A norm method listed twice would give two members the same
            # feature shuffle too, so they would be one member counted twice.
            else _members.cycle_tokens(
                group.native_transforms,
                "TabICL runs each of its transforms once per cycle over "
                "the members, so it cannot weight them as {tokens}; list "
                "each transform once in transforms",
            )
        )
        shuffle = AUTO_FEAT_SHUFFLE_METHOD if group.feature_shuffle else "none"
        varied = shuffle != "none" or self._class_shuffle_method() != "none"
        n_members = group.n_members
        planned = collections.Counter(
            methods[i % len(methods)] for i in range(n_members)
        )

        # Each regressor, with the members it stands for by norm method.
        fitted: list[tuple[Any, collections.Counter[str]]] = []

        def fit(n: int, norm_methods: list[str], seed: int) -> Any:
            # The caches of the group's regressors before it are resident.
            return self._fit_regressor(
                X,
                y,
                (n, norm_methods, shuffle, seed),
                earlier=[regressor for regressor, _ in fitted],
            )

        if varied or n_members <= len(methods):
            first = fit(n_members, methods, group.seed)
            fitted.append((first, _members_run(first)))
            if fitted[0][1].total() < n_members and _n_shuffles(first) == 1:
                # Dropped, and its cache with it, before the others fit.
                fitted = []
                del first
        if not fitted:
            for m in methods:
                fitted.append(
                    (
                        fit(1, [m], group.seed),
                        collections.Counter({m: planned[m]}),
                    )
                )
        while (remaining := n_members - sum(c.total() for _, c in fitted)) > 0:
            seed = _extra_seed(group.seed, len(fitted))
            regressor = fit(remaining, methods, seed)
            fitted.append((regressor, _members_run(regressor)))
        handle = _RegressorGroup(
            regressors=tuple(regressor for regressor, _ in fitted),
            members=tuple(dict(counts) for _, counts in fitted),
            feat_shuffle_method=shuffle,
        )
        if handle.members_by_method() != dict(planned):
            raise RuntimeError(
                f"TabICL ran the members {handle.members_by_method()} where "
                f"{dict(planned)} were planned"
            )
        return handle

    def _regressor(
        self,
        n_estimators: int,
        norm_methods: list[str],
        shuffle: str,
        seed: int,
    ) -> Any:
        """A ``TabICLRegressor``, or ``TabICLClassifier``, set here in full.

        Nothing is left to upstream's defaults: the uniform parameters drive
        what they mean, and the rest of the recipe is pinned
        (:data:`AUTO_NORM_METHODS`, :data:`AUTO_FEAT_SHUFFLE_METHOD`,
        :data:`AUTO_OUTLIER_THRESHOLD`, :data:`_PINNED_REGRESSOR_ARGS`, and
        for classes :data:`_CLASS_RECIPES`).
        """
        tabicl = self._import_backend()
        threshold = self.outlier_threshold_
        estimator = tabicl.TabICLRegressor
        cache = self.kv_cache
        task: dict[str, Any] = {}
        if self._classifies():
            estimator = tabicl.TabICLClassifier
            # Off above ten classes (_fit_class_group).
            cache = self.kv_cache_
            task = {
                **_CLASS_RECIPES[self.version],
                "class_shuffle_method": self._class_shuffle_method(),
                "softmax_temperature": self._temperature(),
            }
        return estimator(
            n_estimators=n_estimators,
            norm_methods=norm_methods,
            feat_shuffle_method=shuffle,
            outlier_threshold=_CLIP_OFF if threshold is None else threshold,
            kv_cache=cache,
            # The pinned checkpoint is handed over by path, never left to
            # TabICL's own default, which upstream is free to bump: this way
            # `CHECKPOINTS` is the authority on which weights answer.
            model_path=str(self.checkpoint_),
            checkpoint_version=self.checkpoint_.name,
            device=_device.indexed(self.device_),
            # Upstream's "auto" switches float16 on only for contexts of
            # 1,024 rows or 60 features; mixed precision means it always.
            use_amp=self.mixed_precision_,
            random_state=seed,
            **_PINNED_REGRESSOR_ARGS,
            **task,
        )

    def _fit_regressor(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray | _typing.IntArray,
        members: tuple[int, list[str], str, int],
        *,
        earlier: list[Any],
    ) -> Any:
        """One regressor, fitted on the shared network under a memory plan.

        Args:
            X: The group's prepared context features.
            y: Their standardized targets, or class codes.
            members: Upstream's ``n_estimators``, norm methods, feature
                shuffle method and seed, as a tuple.
            earlier: The group's regressors fitted before it, whose caches,
                with those of the model's groups before, are resident.

        Returns:
            The fitted ``TabICLRegressor``, its members in a fixed order.
        """
        n, norm_methods, shuffle, seed = members
        regressor = self._regressor(n, norm_methods, shuffle, seed)
        with self._shared_network(regressor) as config:
            plan = _UNPLANNED
            if config is not None and regressor.kv_cache:
                plan = self._memory_plan(
                    config,
                    _cycled(norm_methods, n),
                    X.shape,
                    resident=self._recorded_caches(config, earlier),
                )
                regressor.set_params(**plan.regressor_args())
            try:
                with _chunks_beside(plan):
                    regressor.fit(X, y)
            finally:
                _release_network_cache(regressor)
        return _order_members(regressor, norm_methods)

    def _memory_plan(
        self,
        config: dict[str, Any],
        counts: collections.Counter[str],
        shape: tuple[int, ...],
        *,
        caches: bool = True,
        resident: int = 0,
    ) -> _MemoryPlan:
        """Members per pass, and where a GPU keeps their column embeddings.

        Upstream embeds every column of a pass's members over every row it
        is given, and holds the embeddings until the row-wise stage has
        read them, beside the key/value caches of the members before. The
        pass takes the most members, of the pinned ``batch_size`` halved
        until they fit, whose embeddings take at most
        :data:`_MEMORY_SHARE` of the memory the process may still allocate
        (:func:`lazy.models._device.dedicated_memory_left`) beside the
        caches the pass records after the members before it. When the
        caches alone exceed that share, the model warns, and the
        embeddings are planned against it alone. Where not even one
        member's embeddings fit, they wait in host memory, one member at a
        time, and the model warns. The plan also counts what the pass holds
        on the GPU at most, for the size of upstream's chunks
        (:attr:`_MemoryPlan.residents`).

        Args:
            config: The network's configuration.
            counts: Members by norm method, as upstream runs them, each
                norm method in passes of its own.
            shape: The rows each member embeds and the context's columns,
                (n_rows, n_columns).
            caches: Whether the pass records the members' key/value caches,
                as a fit does; a prediction records none.
            resident: Bytes of the model's key/value caches already
                recorded, which the pass holds beside its own.

        Returns:
            The plan; :data:`_UNPLANNED` on a device without memory of its
            own.
        """
        left = _device.dedicated_memory_left(self.device_)
        if left is None:
            return _UNPLANNED
        n_rows, n_columns = shape
        embeddings, cache = _member_bytes(
            config,
            n_rows,
            n_columns,
            mixed_precision=self.mixed_precision_,
            cache_mode=self.kv_cache,
        )
        if not caches:
            cache = 0
        n_members = counts.total()
        budget = _MEMORY_SHARE * left
        crowded = n_members * cache > budget
        if crowded:
            _warnings.warn(
                f"{self.display_name}'s key/value caches need "
                f"{n_members * cache / 1e9:.1f} GB, more than "
                f"{_MEMORY_SHARE:.0%} of the {left / 1e9:.1f} GB the process "
                f"may still allocate on the GPU ({n_rows:,} context rows). "
                'kv_cache="repr" or kv_cache=False, or fewer context rows, '
                "need less.",
                _ensemble.PerformanceWarning,
            )
        batch = _planned_batch(
            counts, embeddings, cache, budget, crowded=crowded
        )
        if batch is not None:
            held = _pass_residents(counts, embeddings, cache, batch)
            return _MemoryPlan(batch, "gpu", "device", resident + held)
        _warnings.warn(
            f"{self.display_name}'s column embeddings of one member need "
            f"{embeddings / 1e9:.1f} GB ({n_rows:,} rows by {n_columns:,} "
            f"columns), more than {_MEMORY_SHARE:.0%} of the "
            f"{left / 1e9:.1f} GB the process may still allocate on the "
            "GPU leaves beside the key/value caches, so they wait in host "
            "memory, which is slower. Fewer columns keep them on the GPU: "
            "max_features, or a reducer before the model.",
            _ensemble.PerformanceWarning,
        )
        held = _pass_residents(counts, 0, cache, 1)
        return _MemoryPlan(1, "cpu", "host", resident + held)

    def _plans_memory(self) -> bool:
        """Whether the model plans its passes for a GPU's own memory."""
        return _device.has_dedicated_memory(self.device_)

    @contextlib.contextmanager
    def _planned_prediction(
        self, regressor: Any, n_queries: int
    ) -> Iterator[None]:
        """Runs a prediction under a plan for its own rows.

        A cached regressor embeds the queries only, one without a cache the
        context and the queries together; the caches of every member of
        the model are resident by then, counted as allocated for the
        members per pass and as resident for the chunks. The regressor's
        plan for its context is back on exit, so that its provenance and
        pickle keep it.

        Args:
            regressor: A fitted ``TabICLRegressor`` with its network.
            n_queries: The rows of the prediction.

        Yields:
            Nothing.
        """
        config = getattr(regressor, "model_config_", None)
        if config is None or not self._plans_memory():
            yield
            return
        cached = getattr(regressor, "model_kv_cache_", None) is not None
        n_rows = n_queries + (0 if cached else int(regressor.n_samples_in_))
        plan = self._memory_plan(
            config,
            _members_run(regressor),
            (n_rows, int(regressor.n_features_in_)),
            caches=False,
            resident=self._recorded_caches(config),
        )
        before = {
            name: getattr(regressor, name)
            for name in ("batch_size", "offload_mode", "inference_config")
        }
        _set_plan(regressor, plan.regressor_args())
        try:
            with _chunks_beside(plan):
                yield
        finally:
            _set_plan(regressor, before)

    def _recorded_caches(
        self, config: dict[str, Any], also: list[Any] | None = None
    ) -> int:
        """The bytes of the key/value caches the model has recorded so far.

        Counted from their shapes, never measured.

        Args:
            config: The network's configuration.
            also: Regressors not yet in ``handles_`` whose caches count
                too, as a group's earlier regressors during its fit.

        Returns:
            The bytes of every cache of the model's regressors.
        """
        regressors = itertools.chain(
            itertools.chain.from_iterable(
                handle.regressors for handle in getattr(self, "handles_", [])
            ),
            also or [],
        )
        return sum(self._cache_bytes(config, fitted) for fitted in regressors)

    def _cache_bytes(self, config: dict[str, Any], regressor: Any) -> int:
        """The bytes of a fitted regressor's key/value caches, if it has any.

        Args:
            config: The network's configuration.
            regressor: A fitted ``TabICLRegressor``.

        Returns:
            The bytes its members' caches take, by :func:`_member_bytes`;
            0 for a regressor without a cache.
        """
        if getattr(regressor, "model_kv_cache_", None) is None:
            return 0
        _, cache = _member_bytes(
            config,
            int(regressor.n_samples_in_),
            int(regressor.n_features_in_),
            mixed_precision=self.mixed_precision_,
            cache_mode=regressor.kv_cache,
        )
        return _members_run(regressor).total() * cache

    @contextlib.contextmanager
    def _shared_network(
        self, regressor: Any
    ) -> Iterator[dict[str, Any] | None]:
        """Has a regressor's fit load its network through the shared cache.

        Upstream's ``fit`` builds a fresh ``TabICL`` from the checkpoint
        every time. Its network holds nothing a fit needs to keep (the
        key/value caches are the regressor's ``model_kv_cache_``), so every
        fit with the same checkpoint and device runs on one, through
        :mod:`lazy.models._weights`. The loader is swapped on this one
        regressor, for the duration of its fit, so a pickled regressor
        reloads from the checkpoint as upstream's own does. The weights
        stay in float32: ``use_amp`` autocasts and casts nothing.

        Upstream does keep the cache it records last on the network, so the
        fit holds the network's lock (:func:`lazy.models._locks.
        network_lock`) throughout.

        Args:
            regressor: An unfitted ``TabICLRegressor``.

        Yields:
            The network's configuration, as upstream's checkpoint records it,
            or None for a regressor that is not upstream's; the regressor's
            own loader is back on exit.
        """
        load = getattr(type(regressor), "_load_model", None)
        if load is None:  # Not upstream's regressor: nothing to share.
            yield None
            return
        cache_key = _weights.key(
            self.backend,
            self.version,
            self.checkpoint_,
            self.device_,
            "float32",
            load,
            checkpoint_key=getattr(self._checkpoint_spec(), "key", None),
        )
        network, config, path = _weights.network(
            cache_key,
            lambda: _chunked_for_allowance(
                _differentiable.frozen_on_load(_load_network(regressor, load))
            ),
        )

        def shared() -> None:
            regressor.model_ = network
            regressor.model_config_ = dict(config)
            regressor.model_path_ = path

        regressor._load_model = shared  # noqa: SLF001 - upstream's loader.
        try:
            with _locks.network_lock(network):
                yield config
        finally:
            del regressor._load_model  # noqa: SLF001 - upstream's loader.

    def _attach_network(self, regressor: Any) -> None:
        """Hands an unpickled regressor the shared network, on first use.

        A pickle leaves the network out (:meth:`_pickled_handle`), and the
        checkpoint is found again through the hub, where it is on this
        machine, rather than at the pickled path. A fitted regressor that
        holds its network already is left as it is.

        Safe from several threads: the attach runs under the regressor's
        lock, and a thread that waited for it finds the network attached.

        Args:
            regressor: A fitted ``TabICLRegressor``.
        """
        if hasattr(regressor, "model_") or not hasattr(
            type(regressor), "_load_model"
        ):
            return
        # The regressor's lock, not the network's, which _shared_network
        # takes inside it.
        with _locks.network_lock(regressor):
            if hasattr(regressor, "model_"):
                return
            regressor.model_path = str(self._checkpoint())
            with self._shared_network(regressor):
                regressor._load_model()  # noqa: SLF001 - the shared loader.
                # As upstream's fit does: a network just loaded is on the CPU.
                regressor.model_.to(regressor.device_)

    def _predict_group(
        self, handle: _RegressorGroup, X: _typing.FloatArray
    ) -> distributions.QuantileDistribution:
        answers = []
        for regressor in handle.regressors:
            self._attach_network(regressor)
            with (
                _lending(regressor),
                self._planned_prediction(regressor, len(X)),
            ):
                answers.append(
                    np.asarray(
                        regressor.predict(X, output_type="raw_quantiles"),
                        dtype=np.float64,
                    )
                )
        quantiles = np.asarray(_pooled(answers, handle))
        if quantiles.shape[1] != self.n_quantiles_:
            raise RuntimeError(
                f"{self.display_name} returned {quantiles.shape[1]} quantiles "
                f"per row, not {self.n_quantiles_}"
            )
        return distributions.QuantileDistribution(
            quantile_levels(self.n_quantiles_), quantiles
        )

    def _check_differentiable(self, context_moves: bool = False) -> None:
        if (
            self._classifies()
            and self.n_classes_ > self.max_classes[self.version]
            and not self._uses_lazy_ecoc()
        ):
            raise NotImplementedError(
                "TabICL hierarchical classification (more than "
                f"{self.max_classes[self.version]} classes) has no "
                "differentiable forward pass yet (#695)"
            )
        super()._check_differentiable(context_moves)

    def _forward_class_group(
        self,
        handle: _RegressorGroup,
        X: Any,
        y: _typing.IntArray,
        query: Any,
        group: _members.MemberGroup,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> _differentiable.TorchCategorical:
        del group  # Unused: the handle holds the group's classifiers.
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        full = torch.full(
            (len(query), self._group_n_classes()),
            -math.inf,
            dtype=torch.float64,
        )
        present, local_y = np.unique(y, return_inverse=True)
        if present.size < 2:
            full[:, int(present[0])] = 0.0
            return _differentiable.TorchCategorical(full, ordered=self.ordered_)
        cached = self._caches_context(X)
        n_present = int(present.size)
        run_weights = _runs(handle, members)
        total_weight = sum(weight for _, weight in run_weights if weight)
        pooled: Any = 0.0
        for classifier, (runs, weight) in zip(
            handle.regressors, run_weights, strict=True
        ):
            if not weight:
                continue
            self._attach_network(classifier)
            generator = (
                _refitted(classifier, X)
                if context_moves
                else classifier.ensemble_generator_
            )
            views = _differentiable.ensemble_views(
                generator, X, query, generator.unique_filter_.features_to_keep_
            )
            features = _differentiable.ensemble_members(views, generator)
            patterns: list[Any] = []
            for configs in generator.ensemble_configs_.values():
                patterns.extend(pattern for _, pattern in configs)
            y_members = torch.as_tensor(
                np.stack([np.asarray(p)[local_y] for p in patterns]),
                dtype=torch.float32,
                device=self.device_,
            )
            chosen_patterns = patterns
            inverse: Any = None
            if runs is not None:
                ran, inverse = np.unique(runs, return_inverse=True)
                features = features[ran]
                y_members = y_members[ran]
                chosen_patterns = [patterns[r] for r in runs]
            features = features.to(self.device_)
            cache_mode = (
                "kv"
                if classifier.kv_cache is True
                else str(classifier.kv_cache)
            )
            with _lending(classifier):
                model = classifier.model_
                _differentiable.frozen(model)
                with torch.autocast(
                    torch.device(self.device_).type,
                    dtype=torch.float16,
                    enabled=self.mixed_precision_,
                ):
                    if cached:
                        out = _cached_forward(
                            model,
                            features,
                            y_members,
                            cache_mode=cache_mode,
                            return_logits=True,
                            inference_config=classifier.inference_config_,
                        )
                    else:
                        out = _training_forward(model, features, y_members)[
                            ..., :n_present
                        ]
            if inverse is not None:
                out = out[torch.as_tensor(inverse, device=out.device)]
            avg: Any = 0.0
            for member_out, pattern in zip(
                out.float(), chosen_patterns, strict=True
            ):
                avg = avg + member_out[..., pattern]
            avg = avg / len(chosen_patterns)
            pooled = pooled + (weight / total_weight) * avg.cpu().double()
        full[:, np.asarray(present, dtype=np.intp)] = (
            pooled / self._temperature()
        )
        return _differentiable.TorchCategorical(full, ordered=self.ordered_)

    def _forward_group(
        self,
        handle: _RegressorGroup,
        X: Any,
        y: _typing.FloatArray,
        query: Any,
        group: _members.MemberGroup,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> _differentiable.TorchQuantiles:
        del group  # Unused: the handle holds the group's regressors.
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        # As _fit_group, then as upstream's own StandardScaler of the target.
        y, offset, scale = _standardized(y)
        y_scaler = preprocessing.StandardScaler().fit(y[:, None])
        y_train = torch.as_tensor(
            y_scaler.transform(y[:, None])[:, 0],
            dtype=torch.float32,
            device=self.device_,
        )
        # Upstream's inverse scaling and its average over members are in
        # float32, and so are these.
        scale32 = np.float32(y_scaler.scale_[0])
        mean32 = np.float32(y_scaler.mean_[0])
        cached = self._caches_context(X)
        answers, weights = [], []
        for regressor, (runs, weight) in zip(
            handle.regressors, _runs(handle, members), strict=True
        ):
            if not weight:
                continue
            self._attach_network(regressor)
            features = _members_features(
                regressor, X, query, moves=context_moves
            )
            if runs is not None:
                # A run that serves several of the members runs once.
                ran, inverse = np.unique(runs, return_inverse=True)
                features = features[ran]
            features = features.to(self.device_)
            with _lending(regressor):
                # Both forwards keep the queries' graph. Mixed precision
                # autocasts as upstream's predict does.
                model = regressor.model_
                _differentiable.frozen(model)
                with torch.autocast(
                    torch.device(self.device_).type,
                    dtype=torch.float16,
                    enabled=self.mixed_precision_,
                ):
                    out = model.quantile_dist(
                        _cached_forward(model, features, y_train)
                        if cached
                        else _training_forward(model, features, y_train)
                    ).quantiles
            if runs is not None:
                out = out[torch.as_tensor(inverse, device=out.device)]
            # On the CPU for float64, which an Apple GPU lacks.
            answers.append(
                (out.float() * scale32 + mean32).mean(0).cpu().double()
            )
            weights.append(weight)
        return _differentiable.TorchQuantiles(
            quantile_levels(self.n_quantiles_),
            _pooled(
                answers,
                dataclasses.replace(handle, offset=offset, scale=scale),
                weights,
            ),
        )

    def _differentiates_own_recipe(self) -> bool:
        # The pass runs TabICL's "none" and "power" members and its clip
        # (_members_features), whatever the threshold.
        regressors = itertools.chain.from_iterable(
            handle.regressors for handle in self.handles_
        )
        return all(
            not hasattr(regressor, "root_")
            and hasattr(regressor, "ensemble_generator_")
            and set(regressor.ensemble_generator_.ensemble_configs_)
            <= {"none", "power"}
            for regressor in regressors
        )

    def _recipe(self) -> dict[str, Any]:
        threshold = self.outlier_threshold_
        classes = {}
        if self._classifies():
            classes = {
                **_CLASS_RECIPES[self.version],
                "class_shuffle_method": self._class_shuffle_method(),
                "softmax_temperature": self._temperature(),
                "hierarchical": (
                    self.n_classes_ > self.max_classes[self.version]
                    and not self._uses_lazy_ecoc()
                ),
            }
        return {
            **super()._recipe(),
            # What upstream was asked for, and the members each regressor of
            # each group ran.
            "tabicl": {
                "outlier_threshold": threshold,
                "use_amp": self.mixed_precision_,
                "use_fa3": _PINNED_REGRESSOR_ARGS["use_fa3"],
                **classes,
                "groups": [handle.provenance() for handle in self.handles_],
            },
        }

    def _pickled_handle(self, handle: _RegressorGroup) -> _RegressorGroup:
        """A group whose regressors hold neither network nor cache.

        Upstream's own pickle of a regressor leaves the network out but
        reloads it as soon as it is unpickled, from the absolute checkpoint
        path and on the device it was fitted on, one network per regressor.
        Each regressor is pickled as the state upstream's pickle holds, its
        context included, but without its key/value cache, and restored by
        :meth:`__setstate__` without a network, which the first prediction
        attaches, shared (:meth:`_attach_network`).
        """
        return dataclasses.replace(
            handle,
            regressors=tuple(
                _PickledRegressor.of(regressor)
                for regressor in handle.regressors
            ),
        )

    def _rebuild_caches(self) -> None:
        """Records each cached regressor's missing key/value cache again.

        On the shared network, as a fit records it, from the context the
        regressor keeps. A regressor that has its cache, as one from an
        older pickle does, or one a failed rebuild recorded, keeps it. A
        regressor without a plan for this device's memory, as one fitted
        on a CPU or before plans existed has on a GPU, plans its context
        pass first (:meth:`_memory_plan`); ``provenance_`` then records
        each regressor's plan.
        """
        for handle in self.handles_:
            for regressor in handle.regressors:
                if (
                    not regressor.kv_cache
                    or regressor.model_kv_cache_ is not None
                ):
                    continue
                self._attach_network(regressor)
                with _lending(regressor):
                    plan = self._context_plan(regressor)
                    if plan is not _UNPLANNED:
                        _set_plan(regressor, plan.regressor_args())
                    with _chunks_beside(plan):
                        regressor._build_kv_cache()  # noqa: SLF001
        self._refresh_plan_provenance()

    def _context_plan(self, regressor: Any) -> _MemoryPlan:
        """The plan of a fitted regressor's context pass on this device.

        Its own, with what the pass holds counted as a fit counts it, or,
        for a regressor without a plan for this device's memory, a new one.

        Args:
            regressor: A fitted ``TabICLRegressor`` with its network.

        Returns:
            The plan; :data:`_UNPLANNED` on a device without memory of its
            own.
        """
        if not self._plans_memory():
            return _UNPLANNED
        config = regressor.model_config_
        counts = _members_run(regressor)
        shape = (int(regressor.n_samples_in_), int(regressor.n_features_in_))
        # Every cache rebuilt or kept before this one is resident.
        resident = self._recorded_caches(config)
        placement = _PLACEMENTS.get(regressor.offload_mode)
        if placement is None:
            return self._memory_plan(config, counts, shape, resident=resident)
        embeddings, cache = _member_bytes(
            config,
            *shape,
            mixed_precision=self.mixed_precision_,
            cache_mode=regressor.kv_cache,
        )
        if placement == "host":
            embeddings = 0
        return _MemoryPlan(
            regressor.batch_size,
            regressor.offload_mode,
            placement,
            resident
            + _pass_residents(counts, embeddings, cache, regressor.batch_size),
        )

    def _refresh_plan_provenance(self) -> None:
        """Records the regressors' plans as they hold them now."""
        if "tabicl" in getattr(self, "provenance_", {}):
            self.provenance_["tabicl"] = {
                **self.provenance_["tabicl"],
                "groups": [handle.provenance() for handle in self.handles_],
            }

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle, its regressors on this model's device.

        Args:
            state: The pickled ``__dict__``.
        """
        super().__setstate__(state)
        if "handles_" in state:
            self.handles_ = [
                dataclasses.replace(
                    handle,
                    regressors=tuple(
                        self._unpickled_regressor(pickled)
                        for pickled in handle.regressors
                    ),
                )
                for handle in self.handles_
            ]
            self._refresh_plan_provenance()
            # As _after_fit: the TabICLRegressor itself, not the base's handle.
            self.__dict__.pop("regressor_", None)
            if (
                len(self.handles_) == 1
                and len(self.handles_[0].regressors) == 1
            ):
                self.regressor_ = self.handles_[0].regressors[0]

    def _relocated_provenance(self) -> dict[str, Any]:
        return {
            "tabicl": {
                **self.provenance_["tabicl"],
                "use_amp": self.mixed_precision_,
            }
        }

    def _unpickled_regressor(self, pickled: _PickledRegressor) -> Any:
        """A pickled regressor, restored as upstream restores one, but lazily.

        Everything upstream's unpickling does but load the network: the
        device is this model's, and the inference config and any key/value
        cache follow it. Only an older pickle holds a cache; the others
        record theirs before the first prediction (:meth:`_rebuild_caches`).

        Args:
            pickled: The regressor as :meth:`__getstate__` left it.

        Returns:
            The fitted ``TabICLRegressor``, without a network.
        """
        cls: Any = pickled.cls
        regressor = cls.__new__(cls)
        state = dict(pickled.state)
        # Upstream's record of the versions it was pickled with; lazy's own
        # is in provenance_.
        state.pop("_persistence_metadata", None)
        regressor.__dict__.update(state)
        regressor.device = _device.indexed(self.device_)
        regressor.use_amp = self.mixed_precision_
        # Upstream's own steps of unpickling, in its order.
        regressor._resolve_device()  # noqa: SLF001 - upstream's.
        if regressor.offload_mode in _PLACEMENTS and not self._plans_memory():
            # Fitted on a GPU's own memory and restored where there is none:
            # the pinned arguments, as a fit here would leave them.
            regressor.__dict__.update(_UNPLANNED.regressor_args())
        regressor._build_inference_config()  # noqa: SLF001 - upstream's.
        regressor._move_cache_to_device()  # noqa: SLF001 - upstream's.
        return regressor


@dataclasses.dataclass(frozen=True)
class _PickledRegressor:
    """A fitted ``TabICLRegressor`` as a pickle holds it.

    Attributes:
        cls: The regressor's class.
        state: What upstream's ``__getstate__`` returns: everything but the
            network, the device, the checkpoint path and, here, the
            key/value cache.
    """

    cls: type[Any]
    state: dict[str, Any]

    @classmethod
    def of(cls, regressor: Any) -> _PickledRegressor:
        """The pickled form of a fitted regressor, the regressor unchanged."""
        # A shallow copy without the cache, made without upstream's
        # __setstate__, which would load a network.
        kind: Any = type(regressor)
        bare = kind.__new__(kind)
        bare.__dict__.update(regressor.__dict__, model_kv_cache_=None)
        return cls(kind, bare.__getstate__())


@dataclasses.dataclass(frozen=True)
class _RegressorGroup:
    """The fitted regressors that together run one member group.

    Attributes:
        regressors: The ``tabicl.TabICLRegressor`` instances.
        members: For each regressor, the members it stands for, as counts by
            norm method.
        feat_shuffle_method: How upstream permuted the members' columns.
        offset: The mean the group's targets were standardized by.
        scale: Their standard deviation, or 1 for a constant target.
    """

    regressors: tuple[Any, ...]
    members: tuple[dict[str, int], ...]
    feat_shuffle_method: str
    offset: float = 0.0
    scale: float = 1.0

    @property
    def weights(self) -> tuple[int, ...]:
        """How many members each regressor's averaged answer stands for."""
        return tuple(sum(counts.values()) for counts in self.members)

    def members_by_method(self) -> dict[str, int]:
        """The group's members, counted by norm method."""
        total: collections.Counter[str] = collections.Counter()
        for counts in self.members:
            total.update(counts)
        return dict(total)

    def provenance(self) -> dict[str, Any]:
        """What ran, for ``provenance_``."""
        return {
            "feat_shuffle_method": self.feat_shuffle_method,
            "regressors": [
                {
                    "random_state": int(regressor.random_state),
                    "members": counts,
                    # The plan of the context pass; a regressor without a
                    # cache has none, and each prediction plans its own.
                    "batch_size": (
                        int(regressor.batch_size)
                        if regressor.kv_cache
                        else None
                    ),
                    "planned_offload": (
                        _PLACEMENTS.get(regressor.offload_mode)
                        if regressor.kv_cache
                        else None
                    ),
                }
                for regressor, counts in zip(
                    self.regressors, self.members, strict=True
                )
            ],
        }


_PLACEMENTS = {"gpu": "device", "cpu": "host"}
"""Where a plan keeps the column embeddings, by upstream's ``offload_mode``."""


@dataclasses.dataclass(frozen=True)
class _MemoryPlan:
    """Members per pass, and where a GPU keeps their column embeddings.

    Attributes:
        batch_size: Members per forward pass (upstream's ``batch_size``).
        offload_mode: Upstream's ``offload_mode``: ``"gpu"`` or ``"cpu"``
            under a plan, ``"auto"`` without one.
        placement: ``"device"`` or ``"host"`` under a plan; None without
            one, where upstream decides.
        residents: The most bytes the pass holds on the GPU beside the
            network's weights, counted from shapes: the column embeddings
            of the most members it runs at once, where they stay on the
            GPU, every cache of its regressor, which upstream allocates in
            full, and the caches the model recorded before it. Upstream's
            chunks are sized for what is left of the allowance
            (:func:`_capped_batch_size`). None without a plan.
    """

    batch_size: int
    offload_mode: str
    placement: str | None
    residents: int | None = None

    def regressor_args(self) -> dict[str, Any]:
        """The ``TabICLRegressor`` arguments that carry out the plan."""
        return {
            "batch_size": self.batch_size,
            "offload_mode": self.offload_mode,
            "inference_config": (
                None
                if self.placement is None
                else {"COL_CONFIG": dict(_HOST_COLUMN_CONFIG)}
            ),
        }


_UNPLANNED = _MemoryPlan(
    int(_PINNED_REGRESSOR_ARGS["batch_size"]),
    str(_PINNED_REGRESSOR_ARGS["offload_mode"]),
    None,
)
"""The pinned arguments: on a CPU, and on a GPU that shares the system's
memory, where upstream's own choice stands."""


def _set_plan(regressor: Any, args: dict[str, Any]) -> None:
    """Gives a fitted regressor a plan's arguments, and the config they make.

    Args:
        regressor: A fitted ``TabICLRegressor``.
        args: Its ``batch_size``, ``offload_mode`` and ``inference_config``.
    """
    regressor.set_params(**args)
    regressor._build_inference_config()  # noqa: SLF001 - upstream's.


def _cycled(norm_methods: list[str], n: int) -> collections.Counter[str]:
    """Members by norm method when ``n`` members cycle through them."""
    return collections.Counter(
        norm_methods[i % len(norm_methods)] for i in range(n)
    )


def _planned_batch(
    counts: collections.Counter[str],
    embeddings: int,
    cache: int,
    budget: float,
    *,
    crowded: bool,
) -> int | None:
    """The most members per pass, halved from the pinned, that fit.

    A pass fits when its members' embeddings, beside the caches of the
    model's other members, take at most ``budget``; when the caches alone
    exceed it (``crowded``), when the embeddings alone do.

    Args:
        counts: Members by norm method.
        embeddings: One member's column embeddings, in bytes.
        cache: One member's key/value cache, in bytes; 0 for none.
        budget: Bytes the pass may take.
        crowded: Whether every member's cache together exceeds ``budget``.

    Returns:
        The members per pass, or None when not even one member fits.
    """
    batches = [
        b
        for b in (8, 4, 2, 1)
        if b <= int(_PINNED_REGRESSOR_ARGS["batch_size"])
    ]
    for batch in batches:
        if _pass_peak(counts, embeddings, cache, batch) <= budget:
            return batch
    for batch in batches if crowded else []:
        if max(_pass_sizes(counts, batch)) * embeddings <= budget:
            return batch
    return None


def _pass_peak(
    counts: collections.Counter[str], embeddings: int, cache: int, batch: int
) -> int:
    """The most bytes a pass holds: its embeddings and the other caches.

    Args:
        counts: Members by norm method.
        embeddings: One member's column embeddings, in bytes; 0 where they
            wait in host memory.
        cache: One member's key/value cache, in bytes; 0 for none.
        batch: The most members per pass.

    Returns:
        The most, over the passes, of the pass's members' embeddings and
        the caches of the model's other members.
    """
    n_members = counts.total()
    return max(
        (
            size * embeddings + (n_members - size) * cache
            for size in _pass_sizes(counts, batch)
        ),
        default=0,
    )


def _pass_residents(
    counts: collections.Counter[str], embeddings: int, cache: int, batch: int
) -> int:
    """The most bytes a pass holds for the chunks' sake.

    The largest pass's embeddings beside every member's cache: upstream
    allocates a pass's caches in full when it starts recording them. This
    counts more than :func:`_pass_peak`, which sizes the passes, because the
    embeddings are freed before the in-context stage records the bulk of
    the caches; the chunks of every stage are sized for the larger.

    Args:
        counts: Members by norm method.
        embeddings: One member's column embeddings, in bytes; 0 where they
            wait in host memory.
        cache: One member's key/value cache, in bytes; 0 for none.
        batch: The most members per pass.

    Returns:
        The bytes.
    """
    return (
        max(_pass_sizes(counts, batch), default=0) * embeddings
        + counts.total() * cache
    )


def _pass_sizes(counts: collections.Counter[str], batch: int) -> set[int]:
    """The members of each pass upstream runs, ``batch`` at most.

    Upstream splits each norm method's members as evenly as it can
    (``numpy.array_split``) into the fewest passes of ``batch`` at most.

    Args:
        counts: Members by norm method.
        batch: The most members per pass.

    Returns:
        The distinct sizes of the passes.
    """
    sizes = set()
    for count in counts.values():
        if count < 1:
            continue
        passes = math.ceil(count / batch)
        sizes.update({count // passes, math.ceil(count / passes)})
    return sizes


def _member_bytes(
    config: dict[str, Any],
    n_rows: int,
    n_columns: int,
    *,
    mixed_precision: bool,
    cache_mode: object = True,
) -> tuple[int, int]:
    """One member's column embeddings and key/value cache, in bytes.

    Upstream embeds each column, and each class token of the row-wise
    stage, of every row in float32. Its cache holds, per column, the keys
    and values of each column block's inducing points, in float16 under
    mixed precision. Per context row, ``kv_cache=True`` adds those of each
    in-context layer, in the same precision, and ``kv_cache="repr"`` the
    row's representation, counted here in float32.

    Args:
        config: The network's configuration.
        n_rows: Rows embedded: the context's for a cache.
        n_columns: Context columns, before upstream drops constant ones.
        mixed_precision: Whether upstream autocasts to float16.
        cache_mode: The regressor's ``kv_cache``: True (or ``"kv"``),
            ``"repr"``, or False for no cache.

    Returns:
        The embeddings' bytes and the cache's, as a tuple.
    """
    embed_dim = int(config["embed_dim"])
    row_width = int(config["row_num_cls"]) * embed_dim
    columns = n_columns + int(config["row_num_cls"])
    embeddings = columns * n_rows * embed_dim * 4
    if cache_mode is False:
        return embeddings, 0
    itemsize = 2 if mixed_precision else 4
    keys_and_values = 2 * itemsize * embed_dim
    cache = keys_and_values * (
        columns * int(config["col_num_blocks"]) * int(config["col_num_inds"])
    )
    if cache_mode == "repr":
        cache += n_rows * row_width * 4
    else:
        cache += (
            2 * itemsize * n_rows * int(config["icl_num_blocks"]) * row_width
        )
    return embeddings, cache


def _chunked_for_allowance(
    loaded: tuple[Any, dict[str, Any], Any],
) -> tuple[Any, dict[str, Any], Any]:
    """A loaded network whose managers size a planned pass's chunks.

    Upstream sizes each stage's chunks of rows or columns for the memory
    free on the device when the stage starts, so the chunks, and with them
    the kernels' rounding, change with what other processes hold. Under a
    plan, the network's managers size them instead from the allowance, the
    network's weights and what the plan counts (:func:`_capped_batch_size`),
    and note a chunk that runs out of memory all the same
    (:func:`_noted_forward`), which upstream then retries in smaller ones.

    Args:
        loaded: What :func:`_load_network` returned: the network, its
            configuration and its checkpoint's path.

    Returns:
        ``loaded`` itself.
    """
    network = loaded[0]
    managers = [
        manager
        for module in network.modules()
        if (manager := getattr(module, "inference_mgr", None)) is not None
    ]
    if not managers:
        return loaded
    weights = sum(
        tensor.numel() * tensor.element_size()
        for tensor in itertools.chain(network.parameters(), network.buffers())
    )
    for manager in managers:
        manager.estimate_safe_batch_size = functools.partial(
            _capped_batch_size, manager, weights
        )
        if hasattr(manager, "_run_forward"):
            manager._run_forward = functools.partial(  # noqa: SLF001
                _noted_forward, manager
            )
    return loaded


def _capped_batch_size(
    manager: Any,
    weights: int,
    seq_len: int,
    include_inputs: bool = True,
    in_dim: int | None = None,
    max_bs: int = 50_000,
) -> tuple[float, int]:
    """Upstream's ``estimate_safe_batch_size``, from the plan alone.

    Under a plan (:data:`_CHUNKING`), the chunks are sized for a quarter of
    the allowance (:func:`lazy.models._device.memory_allowance`), raised to
    :data:`_CHUNK_MEMORY_FLOOR`, but for no more than the room the plan
    leaves: the allowance less :data:`_CONTEXT_HEADROOM`, the network's
    weights and what the plan counts. Where the room is less than upstream's
    smallest chunk needs, they are sized for that chunk, and the pass warns
    on exit. Never for the memory free. Without a plan, as upstream's. The
    free memory it returns, which upstream's choice of where to keep a
    stage's output reads, is the device's own either way.

    Args:
        manager: Upstream's ``InferenceManager``, configured.
        weights: The bytes of the network's weights.
        seq_len: As upstream's.
        include_inputs: As upstream's.
        in_dim: As upstream's.
        max_bs: As upstream's.

    Returns:
        The free memory in MB and the chunk size, as a tuple.
    """
    from tabicl._model import inference  # noqa: PLC0415 - optional backend.

    estimator = inference.MemoryEstimator
    include_inputs = include_inputs and in_dim is not None
    available = manager.get_available_gpu_memory()
    chunking = _CHUNKING.get()
    allowance = _device.memory_allowance(manager.exe_device)
    budget = available
    if chunking is not None and allowance is not None:
        room = allowance - _CONTEXT_HEADROOM - weights - chunking.residents
        quarter = max(_CHUNK_MEMORY_SHARE * allowance, _CHUNK_MEMORY_FLOOR)
        smallest = estimator.estimate_peak_mem(
            manager.min_batch_size,
            seq_len,
            manager.enc_name,
            include_inputs,
            in_dim,
        )
        budget = min(quarter, room) / 2**20
        if budget * manager.safety_factor < smallest:
            chunking.short = (allowance, weights)
            budget = smallest / manager.safety_factor
    size = estimator.estimate_batch_size(
        seq_len,
        budget * manager.safety_factor,
        manager.enc_name,
        include_inputs,
        in_dim,
    )
    return available, min(max(manager.min_batch_size, size), max_bs)


def _noted_forward(manager: Any, forward_fn: Any, inputs: Any) -> Any:
    """Upstream's ``_run_forward``, noting when it runs out of memory.

    Upstream catches the error and runs the stage again in chunks of half
    the size, down to its smallest, which changes the answer by rounding.
    The stage is noted for :func:`_chunks_beside` to warn of once upstream
    is done; a warning here, under a filter that makes it an error, would
    take the place of the error upstream recovers from.

    Args:
        manager: Upstream's ``InferenceManager``.
        forward_fn: As upstream's.
        inputs: As upstream's.

    Returns:
        What upstream's returns.

    Raises:
        torch.OutOfMemoryError: When the chunk does not fit.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    try:
        return type(manager)._run_forward(  # noqa: SLF001 - upstream's.
            manager, forward_fn, inputs
        )
    except torch.OutOfMemoryError:
        chunking = _CHUNKING.get()
        if chunking is not None:
            chunking.out_of_memory.add(str(manager.enc_name))
        raise


@contextlib.contextmanager
def _chunks_beside(plan: _MemoryPlan) -> Iterator[None]:
    """Sizes the chunks of upstream's passes for a plan, while it runs.

    On a normal exit, after upstream has recovered from any chunk that ran
    out of memory, warns of it, and of a plan that left less room than the
    smallest chunk needs, once each.

    Args:
        plan: The plan; :data:`_UNPLANNED` leaves the chunks to upstream.

    Yields:
        Nothing.
    """
    chunking = None if plan.residents is None else _Chunking(plan.residents)
    token = _CHUNKING.set(chunking)
    try:
        yield
    finally:
        _CHUNKING.reset(token)
    if chunking is not None:
        _warn_of(chunking)


def _warn_of(chunking: _Chunking) -> None:
    """Warns of what befell a planned pass's chunks, if anything did.

    Args:
        chunking: The pass's record.
    """
    if chunking.short is not None:
        allowance, weights = chunking.short
        _warnings.warn(
            f"TabICL's plan leaves its chunks less room than the smallest "
            f"needs: of the {allowance / 1e9:.2f} GB the process may hold on "
            f"the GPU, the network's weights take {weights / 1e9:.2f} GB, "
            f"its embeddings and key/value caches "
            f"{chunking.residents / 1e9:.2f} GB, and "
            f"{_CONTEXT_HEADROOM / 1e9:.2f} GB is kept for the CUDA "
            "context, so a chunk may run out of memory. "
            'kv_cache="repr" or kv_cache=False, fewer context rows, or a '
            "larger allowance need less.",
            _ensemble.PerformanceWarning,
        )
    if chunking.out_of_memory:
        stages = ", ".join(sorted(chunking.out_of_memory))
        _warnings.warn(
            f"TabICL ran out of GPU memory in a chunk sized for its plan "
            f"({stages}), and upstream ran the stage again in smaller "
            "chunks, which changes the answer by rounding: another process "
            "held memory the plan counts on, or this process held more than "
            "it counts.",
            _ensemble.PerformanceWarning,
        )


def _load_network(
    regressor: Any, load: Callable[[Any], None]
) -> tuple[Any, dict[str, Any], Any]:
    """Upstream's loader, run on ``regressor``.

    Args:
        regressor: The ``TabICLRegressor`` whose settings name the
            checkpoint.
        load: Upstream's ``TabICLRegressor._load_model``.

    Returns:
        The network, its config and the checkpoint path, as a tuple
        (network, config, path).
    """
    load(regressor)
    return regressor.model_, regressor.model_config_, regressor.model_path_


def _standardized(
    y: _typing.FloatArray,
) -> tuple[_typing.FloatArray, float, float]:
    """A group's targets standardized in float64, then cast for upstream.

    TabICL works in float32, which cannot resolve a narrow spread about a
    large offset; standardizing in float64 first keeps it.

    Args:
        y: The group's context targets, shape (n_rows,).

    Returns:
        A tuple (standardized, offset, scale): the targets as float32, and
        the mean and standard deviation they were standardized by
        (:func:`~lazy.models._quantile_head.target_scaling`).
    """
    offset, scale = _quantile_head.target_scaling(y)
    return ((y - offset) / scale).astype(np.float32), offset, scale


def _pooled(
    answers: list[Any],
    handle: _RegressorGroup,
    weights: Sequence[int] | None = None,
) -> Any:
    """The group's regressors' quantiles, averaged, in the target's units.

    Upstream averages its members' quantiles; across regressors, each
    average counts for the members it stands for.

    Args:
        answers: Each regressor's averaged quantiles in standardized units,
            numpy arrays or torch tensors, shape (n_queries, n_quantiles).
        handle: The group, with each regressor's member count and the
            target's offset and scale.
        weights: The members each answer stands for, or None for each
            regressor's (``handle.weights``).

    Returns:
        The pooled quantiles, of the type of ``answers``.
    """
    weights = handle.weights if weights is None else weights
    total = sum(weights)
    pooled = sum(
        (weight / total) * answer
        for answer, weight in zip(answers, weights, strict=True)
    )
    return pooled * handle.scale + handle.offset


def _training_forward(model: Any, members: Any, y_train: Any) -> Any:
    """Upstream's training forward of the members, on the graph.

    It gives the inference forward's outputs exactly: the network has no
    dropout, and its modules take their gradient-free path in evaluation
    mode.

    Args:
        model: Upstream's network, frozen.
        members: The members' context rows then query rows, shape
            (n_members, n_rows + n_queries, n_kept).
        y_train: The context's standardized targets or class codes, shape
            (n_rows,) or (n_members, n_rows).

    Returns:
        The queries' raw outputs, shape (n_members, n_queries, width).
    """
    y_batch = y_train.expand(len(members), -1) if y_train.ndim == 1 else y_train
    model.train()
    try:
        return model._train_forward(members, y_batch)  # noqa: SLF001 - upstream's.
    finally:
        model.eval()


class _DirectInference:
    """Upstream's inference manager without its ``torch.no_grad()``.

    Upstream runs each module of its cached forward through an
    ``InferenceManager``, which batches, offloads and turns autograd off.
    This one calls the function on its inputs, so the queries keep their
    graph; the batching is lazy's, by the queries it passes.
    """

    def configure(self, **_: Any) -> None:
        """Takes upstream's settings and ignores them."""

    def __call__(
        self, forward_fn: Callable[..., Any], inputs: Any, **_: Any
    ) -> Any:
        """Runs ``forward_fn`` on ``inputs``, with autograd as it is."""
        return forward_fn(**inputs)


def _cached_forward(
    model: Any,
    members: Any,
    y_train: Any,
    *,
    cache_mode: str = "kv",
    return_logits: bool = False,
    inference_config: Any = None,
) -> Any:
    """The queries' outputs against a cache of the context, on the graph.

    :class:`_DirectInference` takes the place of every module's manager for
    both passes, so the cache stays on the network's device (upstream's
    managers may offload it to the CPU). The context rows go into the
    key/value cache once, under ``no_grad``; the query rows are read against
    it with autograd on, so the graph holds the queries alone. The outputs
    agree with :func:`_training_forward` to float rounding, and the context
    takes no gradient. The caller holds the network (``_lending``), which
    drops the cache on exit.

    Args:
        model: Upstream's network, frozen, in evaluation mode.
        members: The members' context rows then query rows, shape
            (n_members, n_rows + n_queries, n_kept).
        y_train: The context's standardized targets or class codes, shape
            (n_rows,) or (n_members, n_rows).
        cache_mode: ``"kv"`` or ``"repr"``.
        return_logits: Forwarded to ``forward_with_cache`` when classifying.
        inference_config: Optional upstream ``InferenceConfig``.

    Returns:
        The queries' raw outputs, shape (n_members, n_queries, width).
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    n_context = y_train.shape[-1]
    y_batch = y_train.expand(len(members), -1) if y_train.ndim == 1 else y_train
    parts = [part for part in model.modules() if hasattr(part, "inference_mgr")]
    managers = [part.inference_mgr for part in parts]
    for part in parts:
        part.inference_mgr = _DirectInference()
    kwargs: dict[str, Any] = (
        {}
        if inference_config is None
        else {"inference_config": inference_config}
    )
    if return_logits:
        kwargs["return_logits"] = True
    try:
        with torch.no_grad():
            model.forward_with_cache(
                X_train=members[:, :n_context],
                y_train=y_batch,
                store_cache=True,
                cache_mode=cache_mode,
                **kwargs,
            )
        return model.forward_with_cache(
            X_test=members[:, n_context:],
            use_cache=True,
            store_cache=False,
            **kwargs,
        )
    finally:
        for part, manager in zip(parts, managers, strict=True):
            part.inference_mgr = manager


def _runs(
    handle: _RegressorGroup, members: Sequence[int] | None
) -> list[tuple[list[int] | None, int]]:
    """Each regressor's runs that serve some of the group's members.

    The regressors stand for the group's members in turn, each for as many
    as its weight; a regressor may run fewer members than it stands for
    (:func:`lazy.models._differentiable.member_runs`).

    Args:
        handle: The group.
        members: The positions in the group of the members to run, in
            increasing order, or None for every member.

    Returns:
        For each regressor, a tuple (runs, count): the positions of its
        runs in upstream's order (:func:`_members_features`), one per member
        it serves, or None for every run; and the members it serves.
    """
    if members is None:
        return [(None, weight) for weight in handle.weights]
    runs: list[tuple[list[int] | None, int]] = []
    start = 0
    for regressor, weight in zip(
        handle.regressors, handle.weights, strict=True
    ):
        own = [m - start for m in members if start <= m < start + weight]
        runs.append(
            (
                _differentiable.member_runs(
                    own, _members_run(regressor).total(), weight
                ),
                len(own),
            )
        )
        start += weight
    return runs


def _members_features(regressor: Any, X: Any, query: Any, moves: bool) -> Any:
    """Upstream's ensemble view of the context and the queries, in torch.

    What ``EnsembleGenerator.transform(query, mode="both")`` gives, on the
    graph: each norm method's view of the columns kept
    (:func:`lazy.models._differentiable.ensemble_views`), then each
    member's column order, the context rows before the queries.

    Args:
        regressor: A fitted ``TabICLRegressor``, whose norm methods are
            ``"none"`` and ``"power"``.
        X: Context features, a torch tensor of shape (n_rows, n_features).
        query: Query features, a torch tensor of shape (n_queries,
            n_features).
        moves: Whether ``X`` may hold other values than the context of the
            fit. Upstream's encoder and ensemble generator are then fitted
            again on ``X``, as a fit on ``X`` fits them (:func:`_refitted`):
            the columns kept, the members' column orders and the powers of
            the ``"power"`` members are theirs.

    Returns:
        The members' features, float32 on the CPU, shape (n_members, n_rows
        + n_queries, n_kept), each norm method's members in turn, as upstream
        orders them.
    """
    generator = regressor.ensemble_generator_
    if moves:
        generator = _refitted(regressor, X)
    views = _differentiable.ensemble_views(
        generator, X, query, generator.unique_filter_.features_to_keep_
    )
    return _differentiable.ensemble_members(views, generator)


def _refitted(regressor: Any, X: Any) -> Any:
    """A regressor's ensemble generator, fitted again on another context.

    As upstream's ``fit`` makes it: its encoder of the columns, then the
    generator, each a clone of the regressor's, fitted on ``X`` without a
    gradient and on the fit's targets, which the generator of a regressor
    only holds. Its members are put in the fit's order of the norm methods
    (:func:`_order_members`), as lazy's fit puts them: upstream's own order
    changes with the interpreter's string hashing, and the members' features
    are laid out in it. The regressor is left as it is.

    Args:
        regressor: A fitted ``TabICLRegressor``.
        X: Context features, a torch tensor of shape (n_rows, n_features).

    Returns:
        The fitted ``EnsembleGenerator``.
    """
    generator = regressor.ensemble_generator_
    encoded = sklearn_base.clone(regressor.X_encoder_).fit_transform(
        X.detach().cpu().double().numpy()
    )
    refitted = sklearn_base.clone(generator).fit(encoded, generator.y_)
    return _order_generator(refitted, list(generator.ensemble_configs_))


@contextlib.contextmanager
def _lending(regressor: Any) -> Iterator[None]:
    """Holds a fitted regressor's network for one prediction.

    Upstream hands the network the regressor's cache and reads it back from
    the network; on a network other models share, a prediction holds the
    network's lock, so that two threads never answer from each other's
    context, and leaves no cache behind.

    Args:
        regressor: A fitted ``TabICLRegressor``.

    Yields:
        Nothing; the network holds no cache on exit.
    """
    network = getattr(regressor, "model_", None)
    if network is None:  # Not upstream's regressor: nothing shared.
        yield
        return
    with _locks.network_lock(network):
        try:
            yield
        finally:
            _release_network_cache(regressor)


def _release_network_cache(regressor: Any) -> None:
    """Drops what upstream leaves on a shared network, and pinned memory.

    A cached predict hands the network the regressor's cache and leaves it
    there; on a network other models share, it would keep a cache alive
    after its model is gone. Upstream's managers keep the page-locked
    staging buffers of their last offload to host memory on the network
    too, and PyTorch keeps freed page-locked memory cached
    (:func:`lazy.models._device.release_host_memory`). Past ten classes,
    upstream's hierarchy leaves its tree of classifiers, which holds the
    context's row representations, on the ICL module as ``root``.
    """
    network = getattr(regressor, "model_", None)
    if network is None:
        return
    clear = getattr(network, "clear_cache", None)
    if clear is not None:
        clear()
    for module in network.modules():
        module.__dict__.pop("root", None)
        manager = getattr(module, "inference_mgr", None)
        pool = getattr(manager, "_buffer_pool", None)
        if pool is not None:
            pool.clear()
    _device.release_host_memory(getattr(regressor, "device_", "cpu"))


def _members_run(regressor: Any) -> collections.Counter[str]:
    """The members a fitted regressor runs, counted by norm method."""
    configs = regressor.ensemble_generator_.ensemble_configs_
    return collections.Counter(
        {method: len(members) for method, members in configs.items()}
    )


def _n_shuffles(regressor: Any) -> int:
    """How many distinct column orders a fitted regressor's members see.

    A classifier's members count as distinct by their order of the classes
    too.
    """
    configs = regressor.ensemble_generator_.ensemble_configs_
    orders: set[tuple[tuple[int, ...], tuple[int, ...] | None]] = set()
    for members in configs.values():
        orders.update(
            (
                tuple(int(i) for i in shuffle),
                None if classes is None else tuple(int(c) for c in classes),
            )
            for shuffle, classes in members
        )
    return len(orders)


def _order_members(regressor: Any, norm_methods: list[str]) -> Any:
    """Puts a fitted regressor's members in ``norm_methods`` order.

    Upstream groups its members by norm method in the order of a Python
    ``set`` of the method names, which changes with the interpreter's string
    hashing (``PYTHONHASHSEED``), and averages them in that order: the same
    fit then differs between processes in the last float32 digits. The
    members and their caches are keyed by method, so fixing the order
    changes nothing else.

    Args:
        regressor: A fitted ``tabicl.TabICLRegressor``.
        norm_methods: The norm methods it was given.

    Returns:
        The regressor, modified in place.
    """
    _order_generator(regressor.ensemble_generator_, norm_methods)
    return regressor


def _order_generator(generator: Any, norm_methods: list[str]) -> Any:
    """Puts a fitted ``EnsembleGenerator``'s members in ``norm_methods`` order.

    :func:`_order_members`, on the generator alone.

    Args:
        generator: A fitted ``EnsembleGenerator``.
        norm_methods: The norm methods, in the order to keep.

    Returns:
        The generator, modified in place.

    Raises:
        RuntimeError: If it ran a norm method not in ``norm_methods``.
    """
    configs = generator.ensemble_configs_
    generator.ensemble_configs_ = collections.OrderedDict(
        (method, configs[method])
        for method in norm_methods
        if method in configs
    )
    # A classifier undoes its members' class shifts in the order of these,
    # which must stay that of the members.
    shifts = getattr(generator, "class_shuffles_", None)
    if shifts is not None:
        generator.class_shuffles_ = collections.OrderedDict(
            (method, shifts[method]) for method in generator.ensemble_configs_
        )
    if set(generator.ensemble_configs_) != set(configs):
        raise RuntimeError(
            f"TabICL ran norm methods {sorted(configs)} it was not given: "
            f"{norm_methods}"
        )
    return generator


def _averaged_logits(
    classifier: Any, X: _typing.FloatArray
) -> _typing.FloatArray:
    """A fitted classifier's members' averaged logits, before the softmax.

    Upstream's ``predict_proba`` runs its members, undoes their class
    shifts and averages their logits, then takes the softmax through its
    ``softmax``; this runs it with that one step replaced, on this
    classifier alone, to keep the logits.

    Args:
        classifier: A fitted ``TabICLClassifier`` with ``average_logits``,
            holding its network.
        X: Prepared query features, shape (n_queries, n_features).

    Returns:
        The logits, float64, shape (n_queries, n_classes), a column per
        class of the classifier's context, in the order of its
        ``classes_``.

    Raises:
        RuntimeError: If upstream took no softmax of averaged logits.
    """
    found: list[Any] = []

    def keep(logits: Any, axis: int = -1, temperature: float = 1.0) -> Any:
        del axis, temperature  # Unused: lazy takes the softmax.
        found.append(logits)
        return np.ones_like(logits)

    classifier.softmax = keep
    try:
        classifier.predict_proba(X)
    finally:
        del classifier.softmax
    if len(found) != 1:
        raise RuntimeError(
            "TabICL's predict_proba took no softmax of averaged logits"
        )
    return np.asarray(found[0], dtype=np.float64)


def _extra_seed(seed: int, index: int) -> int:
    """The seed of a group's ``index``-th regressor beyond its first.

    Drawn from the group's seed, so that it stays clear of the seeds the
    other groups use, and below 2**31, so that it is a valid seed upstream.
    """
    sequence = np.random.SeedSequence([seed % 2**32, index])
    return int(sequence.generate_state(1)[0] % 2**31)
