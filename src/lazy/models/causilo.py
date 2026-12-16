# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Target distributions from Causilo's quantile regression head.

Causilo (Nums AI 2026) is an in-context tabular foundation model whose
regressor predicts 999 quantiles of the target per query row, at the levels
0.001 to 0.999. Two releases are this backend's versions: ``"v1.5"``, the
default, and ``"v1.0"``, a smaller network. :class:`CausiloQuantile` returns
the quantiles as a :class:`~lazy.distributions.QuantileDistribution`.

Each member group runs as one fitted ``causilo.CausiloRegressor``, which
plans, runs and combines the group's members itself. Its constructor
arguments are pinned per version (:data:`_RECIPES`), never left to the
installed package. The network is loaded once from the pinned checkpoint and
handed to every regressor (:meth:`CausiloQuantile._network`), so upstream
neither downloads nor reads the weights again.

``transforms="auto"`` is Causilo's own recipe. In Causilo 1.5 each member
pairs a random sign flip of each column and of the target with one of three
views of the columns: standardized, robust-scaled (median and interquartile
range, soft-clipped at 3), or Gaussian ranks. Values beyond four standard
deviations of the standardized and robust views are compressed by an
arcsinh. The quantiles combine by a mean that drops a quarter of the members
from each tail. In Causilo 1.0 members cycle through four views: standardized
(upstream's ``"none"``), Gaussian ranks, robust-scaled and power-transformed,
each with its own column order and compressed by an arcsinh beyond four
standard deviations; the quantiles combine by a plain mean. Under an
explicit ``transforms`` the members of a group are identical, so one member
runs for all of them: upstream's first member, the standardized view, with
no sign flips and the columns in the given order. Only ``none`` is
Causilo's own; lazy applies every other transform.
Groups, which bagged members and scaffolded transforms make, combine by a
mean of their quantile functions weighted by their members.

What Causilo always does: it encodes categorical columns as ordinal codes
and adds a log-count column to a column of more than 50 categories, drops
columns that are constant in the context, standardizes the target in
float64, and, in 1.5, orders the columns by their content, so that their
order in the input changes nothing. The arcsinh compression of both
versions also applies under an explicit ``transforms``. On CUDA it always
runs under float16 autocast, and 1.5 computes the output projection of each
feed-forward layer in bfloat16 where the GPU supports it natively.

Both versions have a differentiable forward pass
(:meth:`CausiloQuantile._forward_group`), under an explicit ``transforms``
and under their own recipe. The pass computes on the graph the views that
the members read, runs every member through upstream's network, and
combines their quantiles as upstream does: in 1.5 it flips the signs of
each member's columns and target and trims the members, and in 1.0 it
orders each member's columns as upstream does and averages the members.
Causilo 1.5's network runs each stage
under ``torch.no_grad()`` and ranks each cell among its column's context
values. The pass wraps upstream's functions for both once per process
(:func:`_install_graph_hooks`); the wrappers keep autograd on, and smooth
the ranks of the queries if asked, inside the pass only, so every
prediction runs as upstream's. The pass reads a missing value as
``predict`` does, with a gradient of 0 in it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import contextlib
import contextvars
import dataclasses
import functools
import math
import pathlib
import threading
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn import preprocessing

from lazy import _arrays
from lazy import _typing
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

__all__ = ["CausiloQuantile"]

_N_QUANTILES = 999
"""The quantiles upstream's regression head returns per row, at the levels 0.001
to 0.999 (``outputs`` in both checkpoints' config.json).
"""

_MEMBER_BATCH = 1
"""The members that Causilo's differentiable pass runs together.

A member of Causilo 1.5 takes about 1.6 GiB of activations on 200 context
and 200 query rows of 8 columns, and the backward pass holds one batch's,
so one member at a time bounds it whatever ``n_estimators`` says.
Upstream's ``predict`` runs several together, without autograd: up to 8 in
1.5 on a CPU, and in 1.0 as many as its memory budget holds.
"""

_PINNED_REGRESSOR_ARGS: dict[str, Any] = {
    # The ensemble size is lazy's, so upstream's named modes are off.
    "mode": None,
    # Per-device byte budgets for upstream's planning of its query chunks.
    "device_memory_budget_bytes": None,
    # Keep the fitted float32 views of the context rather than rebuild
    # them for every prediction.
    "retain_preprocessing": True,
    # Every context row in every member; a cap would sample the rows. 1.0
    # has no cap, and ignores it.
    "max_context": None,
}
"""The ``CausiloRegressor`` arguments both versions share, pinned.
``max_context`` changes an answer; the others change it only by float
rounding.
"""

_RECIPES: dict[str, dict[str, Any]] = {
    "v1.0": {
        "regressor": {"model_version": "1.0", **_PINNED_REGRESSOR_ARGS},
        # 1.0's network has no bfloat16 projection.
        "bf16_output_projection": False,
        "autocast": "float16",
    },
    "v1.5": {
        "regressor": {"model_version": "1.5", **_PINNED_REGRESSOR_ARGS},
        # On a CUDA GPU with native bfloat16, as upstream loads 1.5 there.
        "bf16_output_projection": True,
        "autocast": "float16",
    },
}
"""Each version's settings, read from causilo 1.5.1: the arguments of its
``CausiloRegressor``, whether the network is placed with upstream's bfloat16
output projections, and the autocast dtype of every CUDA forward pass, which
upstream offers no way to change.
"""


class CausiloQuantile(
    _quantile_head.QuantileHead, _ensemble.ContextEnsembleEstimator
):
    """Target distributions from the quantiles Causilo predicts.

    The parameters every backend shares mean what :doc:`/guide/interface`
    states; each entry below adds only what differs on Causilo.

    Args:
        version: Which release to load: ``"v1.5"`` (277 million parameters)
            or ``"v1.0"`` (37 million).
        n_estimators: Ensemble members; Causilo 1.5 may run fewer (see
            :doc:`/models/causilo`).
        transforms: Per-member feature transforms; see the module
            docstring.
        feature_shuffle: Causilo 1.5 orders the columns by their content,
            so no permutation changes its answer. Causilo 1.0 gives each
            member but the first a column order of its own, which cannot be
            turned off. A member that runs on its own, bagged or with a
            subset of the columns (``max_features``), has its columns
            permuted by lazy when True.
        bag_size: Context rows per member. Scaffolded: each bag runs as an
            ensemble of one, upstream's first member, fitted on the bag.
        kv_cache: Upstream's key/value cache of the context
            (``use_kv_cache``), recorded at fit; False runs the context
            through the network for every chunk of queries.
        y_grid: Default output grid; the native grid has 1,000 equal bins
            across the training targets' range, extended by a quarter of
            that range on each side. Tabulating a row that puts more than 1%
            of its probability outside the native grid warns.
        categorical_features: The categorical columns reach upstream as
            pandas categorical columns whose categories are their codes, so
            upstream orders them as ``categories_`` does.
        device: Where to run: a CPU, one CUDA GPU or MPS. On CUDA,
            ``mixed_precision=False`` is refused: ``"auto"`` then runs on
            the CPU with a warning, and ``"cuda"`` raises ValueError.
        random_state: The ensemble's seed. A group's regressor is seeded by
            the group's first member, ``SeedSequence([random_state, i])``;
            it draws the members' sign flips (1.5) or column orders (1.0). A
            group of one or two members draws nothing in 1.5.
        chunk_size: Query rows per call of upstream's ``predict``, which
            chunks them again by memory. A query's answer does not depend on
            the other queries, beyond float rounding; on CUDA that rounding is
            float16's (see :doc:`/models/causilo`).
        softmax_temperature: Only ``"auto"``: the quantile head has no
            softmax, so any other value raises ValueError. Recorded in
            ``provenance_`` as None.
        mixed_precision: Must be True on CUDA, where upstream always runs
            under float16 autocast; on a CPU or MPS Causilo runs in float32.
        outlier_threshold: lazy's soft clip of the features, before
            Causilo sees them, when a number. ``"auto"`` is no clip of
            lazy's; Causilo's own arcsinh compression applies anyway.
        progress: A progress bar over the query rows.
        verbose: Print log messages to stdout.
        task: ``"auto"``, ``"regression"`` or ``"classification"``.
        class_shuffle: Whether each member permutes the classes differently
            in classification (``False`` gives identical class ordering).
        class_prior: Target class prior for classifiers: ``"context"`` (the
            default), ``"uniform"``, a mapping ``{label: weight}``, or a
            sequence of weights matching ``classes_``.

    Attributes:
        grid_: The resolved default output grid.
        native_grid_: The native grid, histogram-normalized: 1,500 bins over
            the training targets' range (all of them, bagged or not) padded
            by a quarter of it on each side; for a constant target, the
            three bins that ``ContextEnsembleEstimator`` gives it.
        checkpoint_: The pinned checkpoint's directory, a
            :class:`pathlib.Path`.
        provenance_: Which weights, code and ensemble answered, as a dict.
        handles_: Per member group, its fitted ``causilo.CausiloRegressor``
            and context.
        n_quantiles_: How many quantiles the backbone returns per row.
        n_context_: Context rows ``fit`` was given.

    Examples:
        >>> est = CausiloQuantile(version="v1.0", n_estimators=16)
        >>> est.version, est.n_estimators
        ('v1.0', 16)
    """

    backend = "causilo"
    display_name = "Causilo"
    method_note = (
        "Quantiles of Causilo's regression head, trimmed across members in 1.5."
    )
    extra = "causilo"
    upstream_package = "causilo"
    native_output = "quantiles"
    native_transforms = {"none": "none"}
    supports_native_bagging = False
    member_combination = "quantile_average"
    kv_cache_modes = (True, False)
    has_softmax = False
    native_outlier_clipping = False
    native_categorical = True
    # On an NVIDIA GB10's Arm CPU, at 4 threads, the cached and uncached
    # densities of version 1.0 on the DC1 grid differ by up to 5.4e-5
    # relatively, and the quantiles by up to 3e-6 of their spread.
    kv_cache_rtol = 1e-4
    cpu_friendly_versions = ("v1.0",)
    ranking_versions = ("v1.5",)
    differentiable_missing = True
    recipes = _RECIPES
    # Beyond 10 classes, Causilo's classifier runs error-correcting codes.
    max_classes = dict.fromkeys(_RECIPES, 10)
    many_classes = dict.fromkeys(_RECIPES, "ecoc")

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        version: str = "v1.5",
        n_estimators: int = 8,
        transforms: str | tuple[str, ...] = "auto",
        feature_shuffle: bool = True,
        max_features: int | float | None = None,
        bag_size: int | float | None = None,
        kv_cache: bool = True,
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

    def _device_problem(self, device: str) -> str | None:
        if device.startswith("cuda") and not self.mixed_precision:
            return (
                "upstream runs every CUDA forward pass under float16 "
                "autocast, so mixed_precision=False cannot be honoured"
            )
        return None

    def _after_fit(self) -> None:
        self.n_quantiles_ = _N_QUANTILES

    def _checkpoint_spec(self) -> _hub.Checkpoint:
        # The classifier has a snapshot of its own beside the regressor.
        if self._classifies():
            return _hub.get_checkpoint(
                self.backend or "", f"{self.version}:classifier"
            )
        return super()._checkpoint_spec()

    def _fit_class_group(
        self,
        X: _typing.FloatArray,
        y: _typing.IntArray,
        group: _members.MemberGroup,
    ) -> _CausiloGroup:
        present = np.unique(y)
        handle = _CausiloGroup(
            n_estimators=(
                group.n_members if group.native_transforms is None else 1
            ),
            seed=group.seed,
            context=(X, np.asarray(y, dtype=np.int64)),
            categorical=self._categorical_columns(group),
            constant_class=(int(present[0]) if present.size == 1 else None),
        )
        if handle.constant_class is None:
            self._fit_classifier(handle)
        return handle

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> _CausiloGroup:
        handle = _CausiloGroup(
            n_estimators=(
                group.n_members if group.native_transforms is None else 1
            ),
            seed=group.seed,
            context=(X, y),
            categorical=self._categorical_columns(group),
        )
        self._fit_regressor(handle)
        return handle

    def _fit_upstream_estimator(
        self, handle: _CausiloGroup, estimator: Any, task: str
    ) -> None:
        """Fits a group's upstream estimator on the shared network.

        Args:
            handle: The group, with its context; ``handle.regressor`` is set.
            estimator: Unfitted ``CausiloRegressor`` or ``CausiloClassifier``.
            task: ``"regression"`` or ``"classification"``.
        """
        causilo = self._import_backend()
        network = self._network()
        engine = causilo.estimators.engine_for_fit(estimator, task)
        engine.model = network
        if self._release() == "1.5":
            # 1.5 keeps a network per device and loads any it lacks.
            engine._model_replicas[engine.device] = network  # noqa: SLF001
        X, y = handle.context
        # Upstream sizes its query chunks by a CUDA device's free memory at
        # each call, so calls on one network take turns; on any device, for
        # simplicity.
        with _locks.network_lock(network):
            estimator.fit(_table(X, handle.categorical), y)
        handle.regressor = estimator

    def _fit_regressor(self, handle: _CausiloGroup) -> None:
        """Fits a group's ``CausiloRegressor`` on the shared network."""
        causilo = self._import_backend()
        recipe = self._pinned_recipe(self.version)
        regressor = causilo.CausiloRegressor(
            n_estimators=handle.n_estimators,
            random_state=handle.seed,
            device=_device.indexed(self.device_),
            use_kv_cache=bool(self.kv_cache_),
            # The snapshot holds the pinned regressor; upstream reads its
            # config from there and would download nothing.
            checkpoint_path=str(self._checkpoint() / "regressor"),
            **recipe["regressor"],
        )
        self._fit_upstream_estimator(handle, regressor, "regression")

    def _fit_classifier(self, handle: _CausiloGroup) -> None:
        """Fits a group's ``CausiloClassifier`` on the shared network."""
        causilo = self._import_backend()
        recipe = self._pinned_recipe(self.version)
        classifier = causilo.CausiloClassifier(
            n_estimators=handle.n_estimators,
            random_state=handle.seed,
            device=_device.indexed(self.device_),
            use_kv_cache=bool(self.kv_cache_) and self.class_shuffle,
            checkpoint_path=str(self._checkpoint() / "classifier"),
            **recipe["regressor"],
        )
        self._fit_upstream_estimator(handle, classifier, "classification")
        if not self.class_shuffle:
            with _locks.network_lock(self._network()):
                _disable_class_shuffles(
                    classifier._engine,  # noqa: SLF001 - upstream's engine.
                    self._release(),
                    kv_cache=bool(self.kv_cache_),
                )

    def _predict_class_group(
        self, handle: _CausiloGroup, X: _typing.FloatArray
    ) -> _typing.FloatArray:
        full = np.full((len(X), self._group_n_classes()), -np.inf)
        if handle.constant_class is not None:
            full[:, handle.constant_class] = 0.0
            return full
        table = _table(X, handle.categorical)
        with _locks.network_lock(self._network()):
            state = handle.regressor._engine.state  # noqa: SLF001
            codec = getattr(state, "codec", None) or getattr(
                state.dataset, "codec", None
            )
            if codec is None:
                values = np.asarray(
                    handle.regressor.predict_logits(table), dtype=np.float64
                )
            else:
                probs = np.asarray(
                    handle.regressor.predict_proba(table), dtype=np.float64
                )
                with np.errstate(divide="ignore"):
                    values = np.log(probs)
        classes = np.asarray(handle.regressor.classes_, dtype=np.intp)
        full[:, classes] = values
        return full

    def _predict_group(
        self, handle: _CausiloGroup, X: _typing.FloatArray
    ) -> distributions.QuantileDistribution:
        with _locks.network_lock(self._network()):
            quantiles = np.asarray(
                handle.regressor.predict(
                    _table(X, handle.categorical), output_type="raw"
                ),
                dtype=np.float64,
            )
        if quantiles.shape[1] != self.n_quantiles_:
            raise RuntimeError(
                f"{self.display_name} returned {quantiles.shape[1]} quantiles "
                f"per row, not {self.n_quantiles_}"
            )
        return distributions.QuantileDistribution(
            _quantile_head.quantile_levels(self.n_quantiles_), quantiles
        )

    def _check_differentiable(self, context_moves: bool = False) -> None:
        if (
            self._classifies()
            and self.n_classes_ > self.max_classes[self.version]
            and not self._uses_lazy_ecoc()
        ):
            raise NotImplementedError(
                "Causilo upstream ECOC (more than "
                f"{self.max_classes[self.version]} classes) exposes no logits "
                "and has no differentiable forward pass yet (#695)"
            )
        super()._check_differentiable(context_moves)

    def _forward_class_group(
        self,
        handle: _CausiloGroup,
        X: Any,
        y: _typing.IntArray,
        query: Any,
        group: _members.MemberGroup,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> _differentiable.TorchCategorical:
        import torch  # noqa: PLC0415 - torch comes with the extra.

        full = torch.full(
            (len(query), self._group_n_classes()),
            -math.inf,
            dtype=torch.float64,
        )
        present = np.unique(y)
        if handle.constant_class is not None or present.size < 2:
            c = (
                handle.constant_class
                if handle.constant_class is not None
                else int(present[0])
            )
            full[:, c] = 0.0
            return _differentiable.TorchCategorical(full, ordered=self.ordered_)
        release = self._release()
        network = self._network()
        _differentiable.frozen(network)
        forward = _forward_v1_0 if release == "1.0" else _forward_v1_5
        n_points = _differentiable.rank_smoothing()
        cached = self._caches_context(X)
        with _locks.network_lock(network):
            dataset = (
                _refitted_dataset(
                    handle,
                    X,
                    y,
                    class_shuffle=self.class_shuffle,
                    release=release,
                )
                if context_moves
                else _dataset(handle.regressor)
            )
            plan = getattr(dataset, "ensemble", None)
            if release == "1.0":
                all_members = dataset.members_by_normalization()
                targets_np = np.stack(
                    [dataset.targets_for(m) for m in all_members]
                )
                class_orders: list[Any] = [m.class_order for m in all_members]
            else:
                targets_np = dataset.targets_for(slice(None))
                perms = dataset.ensemble.class_permutations
                class_orders = [perms[i] for i in range(len(perms))]
            targets = torch.as_tensor(
                targets_np, dtype=torch.float32, device=self.device_
            )
            runs: list[int] | None = None
            ran = None
            inverse: Any = None
            if members is not None:
                n_runs = (
                    len(class_orders)
                    if plan is None
                    else len(plan.feature_signs)
                )
                runs = _differentiable.member_runs(
                    members, n_runs, group.n_members
                )
                ran, inverse = np.unique(runs, return_inverse=True)
            out = forward(
                network,
                dataset,
                (X, query, targets),
                cached=cached,
                n_points=n_points if self._ranks_queries() else None,
                runs=None if ran is None else ran.tolist(),
                num_classes=(
                    int(dataset.num_classes) if release == "1.5" else 0
                ),
            )
            if ran is not None:
                out = out[torch.as_tensor(inverse, device=out.device)]
            orders = (
                class_orders
                if runs is None
                else [class_orders[run] for run in runs]
            )
        aligned = []
        n_present = int(present.size)
        for member_out, order in zip(out, orders, strict=True):
            cols = (
                slice(None, n_present)
                if order is None
                else torch.as_tensor(order, device=member_out.device)
            )
            aligned.append(member_out[:, cols].cpu().double())
        logits = torch.stack(aligned, dim=0).mean(dim=0)
        classes = np.asarray(handle.regressor.classes_, dtype=np.intp)
        full[:, classes] = logits
        return _differentiable.TorchCategorical(full, ordered=self.ordered_)

    def _forward_group(
        self,
        handle: _CausiloGroup,
        X: Any,
        y: _typing.FloatArray,
        query: Any,
        group: _members.MemberGroup,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> _differentiable.TorchQuantiles:
        """The group's members, on the graph; see the base class.

        Each member's view of the columns is computed from the context on
        the graph (:func:`_forward_v1_0`, :func:`_forward_v1_5`), so the
        gradients reach both tables, and the targets are standardized in
        float64, as upstream's are. The network runs as upstream's
        ``predict`` runs it, with upstream's own runner, frozen. Each
        member's quantiles are sorted, and the members combine as upstream
        combines them (:func:`_combined`), in float64, which then turns them
        back into the target's units. For a context that moves, upstream's
        plan of the columns (the columns it retains, their order and ties,
        and each member's signs on them) is fitted again on it
        (:func:`_refitted_dataset`), as a fit on it would fit it. Some of
        the members (``members``) combine as upstream combines as many.
        """
        import torch  # noqa: PLC0415 - torch comes with the extra.

        # Upstream's own target scaling, of the targets the pass is given.
        scaler = preprocessing.StandardScaler().fit(y[:, None])
        targets = torch.as_tensor(
            scaler.transform(y[:, None]).T,
            dtype=torch.float32,
            device=self.device_,
        )
        network = self._network()
        _differentiable.frozen(network)
        forward = _forward_v1_0 if self._release() == "1.0" else _forward_v1_5
        n_points = _differentiable.rank_smoothing()
        with _locks.network_lock(network):
            dataset = (
                _refitted_dataset(handle, X, y)
                if context_moves
                else _dataset(handle.regressor)
            )
            # 1.0 flips no target and trims no member: a plain mean.
            plan = getattr(dataset, "ensemble", None)
            runs, ran = None, None
            if members is not None:
                n_runs = (
                    len(dataset.members_by_normalization())
                    if plan is None
                    else len(plan.target_signs)
                )
                runs = _differentiable.member_runs(
                    members, n_runs, group.n_members
                )
                # A run that serves several of the members runs once.
                ran, inverse = np.unique(runs, return_inverse=True)
            out = forward(
                network,
                dataset,
                (X, query, targets),
                cached=self._caches_context(X),
                n_points=n_points if self._ranks_queries() else None,
                runs=None if ran is None else ran.tolist(),
            )
            if ran is not None:
                out = out[torch.as_tensor(inverse, device=out.device)]
        signs, trim = np.ones(len(out)), 0
        if plan is not None:
            signs, trim = plan.target_signs, plan.trim_count
            if runs is not None:
                signs, trim = np.asarray(signs)[runs], _trim(len(runs))
        quantiles = _combined(out, signs, trim) * float(
            scaler.scale_[0]
        ) + float(scaler.mean_[0])
        return _differentiable.TorchQuantiles(
            _quantile_head.quantile_levels(self.n_quantiles_), quantiles
        )

    def _differentiates_own_recipe(self) -> bool:
        # The pass runs each version's own recipe, every member of it
        # (_forward_v1_0, _forward_v1_5).
        return True

    def _release(self) -> str:
        """Upstream's ``model_version``: ``"1.0"`` or ``"1.5"``."""
        return str(
            self._pinned_recipe(self.version)["regressor"]["model_version"]
        )

    def _network_loader(self) -> tuple[str, Callable[..., Any]]:
        """The network's precision (and task) and loader; see :meth:`_network`.

        The weights are float32: upstream autocasts on CUDA and casts
        nothing but 1.5's output projections. Classifier and regressor
        snapshots share a repository path, so classification keeps a key of
        its own.
        """
        precision = (
            "float32:classification" if self._classifies() else "float32"
        )
        return precision, _load_network

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> Any:
        """Builds the version's network on ``device_``; see :meth:`_network`."""
        task = "classification" if self._classifies() else "regression"
        sub = "classifier" if self._classifies() else "regressor"
        return load(
            checkpoint / sub,
            self._pinned_recipe(self.version)["regressor"]["model_version"],
            self.device_,
            self._bf16_output_projection(),
            task=task,
        )

    def _bf16_output_projection(self) -> bool:
        """Whether the network computes its output projections in bfloat16.

        Where the recipe asks for it, on a device upstream's own test finds
        native bfloat16 on: a CUDA GPU that has it, and nowhere else.
        """
        if not (
            self._pinned_recipe(self.version)["bf16_output_projection"]
            and str(self.device_).startswith("cuda")
        ):
            return False
        from causilo.v1_5.execution import precision  # noqa: PLC0415
        import torch  # noqa: PLC0415 - torch comes with the extra.

        device = torch.device(_device.indexed(self.device_))
        return bool(precision.supports_bf16(device))

    def _recipe(self) -> dict[str, Any]:
        recipe = self._pinned_recipe(self.version)
        extra = (
            {
                "ecoc": (
                    self.n_classes_ > self.max_classes[self.version]
                    and not self._uses_lazy_ecoc()
                )
            }
            if self._classifies()
            else {}
        )
        return {
            **super()._recipe(),
            "causilo": {
                **recipe["regressor"],
                **self._precision(),
                **extra,
                "groups": [handle.provenance() for handle in self.handles_],
            },
        }

    def _precision(self) -> dict[str, Any]:
        """The precision upstream runs in on ``device_``, for provenance."""
        return {
            "autocast": (
                self._pinned_recipe(self.version)["autocast"]
                if self.mixed_precision_
                else None
            ),
            "bf16_output_projection": self._bf16_output_projection(),
        }

    def _pickled_handle(self, handle: _CausiloGroup) -> _CausiloGroup:
        """A group without its regressor, which holds the network.

        Upstream's own pickle of a regressor records the checkpoint's hash
        and the versions of its dependencies, and refuses to load under any
        others. The group keeps its context, from which the first
        prediction fits the regressor again (:meth:`_rebuild_caches`).
        """
        return dataclasses.replace(handle, regressor=None)

    def _rebuild_caches(self) -> None:
        """Fits again each group's estimator that a pickle left out.

        The same context and seed give the same estimator as the fit, on
        this model's device.
        """
        fit = (
            self._fit_classifier if self._classifies() else self._fit_regressor
        )
        for handle in self.handles_:
            if handle.regressor is None and handle.constant_class is None:
                fit(handle)

    def _relocated_provenance(self) -> dict[str, Any]:
        return {"causilo": {**self.provenance_["causilo"], **self._precision()}}


@dataclasses.dataclass(eq=False)
class _CausiloGroup:
    """One member group's fitted regressor and its context.

    Attributes:
        n_estimators: The members upstream is asked for.
        seed: The regressor's ``random_state``.
        context: The group's prepared context features and targets.
        categorical: Which columns of the features are categorical, shape
            (n_columns,).
        regressor: The fitted ``causilo.CausiloRegressor`` or
            ``CausiloClassifier``, or None in a pickle or a constant bag.
        constant_class: Single class code when the bag holds one class.
    """

    n_estimators: int
    seed: int
    context: tuple[_typing.FloatArray, _typing.FloatArray | _typing.IntArray]
    categorical: npt.NDArray[np.bool_]
    regressor: Any = None
    constant_class: int | None = None

    def provenance(self) -> dict[str, Any]:
        """What ran, for ``provenance_``; only of a fitted group."""
        return {
            "random_state": self.seed,
            "n_estimators": self.n_estimators,
            "members_run": (
                0
                if self.constant_class is not None
                else _members_run(self.regressor)
            ),
        }


def _table(X: _typing.FloatArray, categorical: npt.NDArray[np.bool_]) -> Any:
    """Features as upstream reads them, with their categorical columns.

    Without categorical columns, the array itself. With them, a DataFrame
    whose categorical columns are pandas categoricals of their codes, NaN
    for a missing or unseen category. Upstream maps categories to ordinal
    codes by value, so every chunk of queries is read alike.

    Args:
        X: The features, shape (n_rows, n_columns).
        categorical: Which columns are categorical, shape (n_columns,).

    Returns:
        An array or a ``pandas.DataFrame`` of shape (n_rows, n_columns).
    """
    if not categorical.any():
        return X
    return pd.DataFrame(
        {
            column: pd.Categorical(X[:, column])
            if is_category
            else X[:, column]
            for column, is_category in enumerate(categorical)
        }
    )


def _dataset(regressor: Any) -> Any:
    """Upstream's fitted ``PreparedDataset`` of a ``CausiloRegressor``."""
    return regressor._engine.state.dataset  # noqa: SLF001 - upstream's.


def _refitted_dataset(
    handle: _CausiloGroup,
    X: Any,
    y: Any,
    *,
    class_shuffle: bool = True,
    release: str = "1.0",
) -> Any:
    """Upstream's ``PreparedDataset`` of a group, fitted on another context.

    Upstream's own preparation of a fit's context (its engine's
    ``prepare_state``, with the regressor's settings), on ``X`` without a
    gradient, and without the cache, which the pass makes itself: so the
    columns retained, their order and ties, the members' plan and their
    signs on the columns are those of a fit on ``X``. The regressor's own
    fitted state is left as it is.

    Args:
        handle: The group, fitted.
        X: The context features, a torch tensor of shape (n_rows,
            n_features).
        y: Their targets, shape (n_rows,).
        class_shuffle: Whether members keep upstream class permutations.
        release: Upstream release (``"1.0"`` or ``"1.5"``).

    Returns:
        The ``PreparedDataset``.
    """
    from causilo import estimators  # noqa: PLC0415 - optional backend.

    regressor = handle.regressor
    engine = regressor._engine  # noqa: SLF001 - upstream's.
    options = estimators.fit_options(regressor, engine)
    options["use_kv_cache"] = False
    values = X.detach().cpu().double().numpy()
    state = engine.prepare_state(
        _table(values, handle.categorical), y, sample_count=None, **options
    )
    dataset = state.dataset
    if not class_shuffle:
        dataset = _dataset_without_class_shuffles(dataset, release)
    return dataset


def _dataset_without_class_shuffles(dataset: Any, release: str) -> Any:
    """Returns a copy of ``dataset`` with identity class permutations."""
    if release == "1.5":
        ensemble = dataset.ensemble
        perms = ensemble.class_permutations
        if perms is None:
            return dataset
        identity = np.broadcast_to(
            np.arange(perms.shape[1], dtype=perms.dtype), perms.shape
        ).copy()
        return dataclasses.replace(
            dataset,
            ensemble=dataclasses.replace(ensemble, class_permutations=identity),
        )
    members = tuple(
        dataclasses.replace(
            member,
            class_order=(
                None
                if member.class_order is None
                else tuple(range(len(member.class_order)))
            ),
        )
        for member in dataset.members
    )
    return dataclasses.replace(dataset, members=members)


def _combined(members: Any, signs: Any, trim: int) -> Any:
    """Upstream's combination of its members' quantiles, on the graph.

    As upstream's ``regression_stats`` and ``trimmed_regression_predictions``
    of the raw quantiles: each member's quantiles are sorted, a member with
    a negative target sign contributes its quantiles negated and reversed,
    and at each level the ``trim`` lowest and the ``trim`` highest members
    are dropped and the rest averaged in float64. The quantiles stay in the
    standardized target. Causilo 1.0's ``regression_predictions`` flips and
    trims none, and turns each member back into the target's units before
    the mean, which changes it by float64 rounding.

    Args:
        members: Each member's raw quantiles, a float32 torch tensor of shape
            (n_members, n_queries, n_quantiles).
        signs: Each member's target sign, +1 or -1, shape (n_members,).
        trim: The members dropped at each end of each level.

    Returns:
        The quantiles, sorted, a float64 tensor of shape (n_queries,
        n_quantiles), on the CPU.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    quantiles = members.sort(dim=-1).values
    flipped = torch.as_tensor(np.asarray(signs) < 0, device=members.device)
    quantiles = torch.where(
        flipped[:, None, None], -quantiles.flip(-1), quantiles
    )
    if trim:
        quantiles = quantiles.sort(dim=0).values[trim:-trim]
    # On the CPU for float64, which an Apple GPU lacks.
    return quantiles.cpu().double().mean(dim=0)


def _trim(n_members: int) -> int:
    """The members Causilo 1.5 drops at each end of an ensemble's levels.

    Args:
        n_members: The ensemble's members.

    Returns:
        Upstream's count for a regression of that many members.
    """
    from causilo.v1_5.data import ensemble  # noqa: PLC0415 - optional.

    return int(ensemble.regression_trim(n_members))


def _forward_v1_0(
    network: Any,
    dataset: Any,
    tables: tuple[Any, Any, Any],
    *,
    cached: bool,
    n_points: int | None,
    runs: Sequence[int] | None = None,
    num_classes: int = 0,
) -> Any:
    """Causilo 1.0's members on the graph: their views and its network.

    The columns upstream retained get the views its members read
    (:func:`_views_v1_0`), in float32, and each member reads its view with
    the columns in its own order, as upstream's ``predict`` packs them. The
    members run in upstream's order (``members_by_normalization``).
    Upstream's ``ModelRunner`` runs the network on them, :data:`_MEMBER_BATCH`
    at a time, as its ``predict`` does, inside :func:`_graph_pass`, which
    keeps upstream's chunk budget for the pass. A constant context goes into
    upstream's cache without autograd, as at fit, one batch's cache at a
    time. Each batch is checkpointed, as in :func:`_forward_v1_5`. Under an
    explicit ``transforms`` upstream's plan is one member: the ``"none"``
    view, with the columns in their order.

    Args:
        network: Upstream's 1.0 network, frozen, on the device of the
            targets.
        dataset: The group's fitted ``PreparedDataset``.
        tables: A tuple (context, query, targets): the context features, a
            torch tensor of shape (n_rows, n_features); the query features,
            shape (n_queries, n_features); and the standardized targets or
            class codes, a float32 tensor of shape (1, n_rows) or
            (n_members, n_rows).
        cached: Whether to encode the context once, without autograd.
        n_points: Unused: 1.0's network ranks no cell, and its Gaussian
            ranks of a query interpolate linearly (:func:`_rank_view`).
        runs: The positions of the members to run, in upstream's order,
            or None for every member.
        num_classes: Unused in 1.0 (accepted for shared signature).

    Returns:
        Each member's raw outputs, a float32 tensor of shape
        (n_members, n_queries, width), the members in upstream's
        order, or those at ``runs``.
    """
    del n_points, num_classes  # Unused: see above.
    from causilo.v1_0.execution import runner  # noqa: PLC0415
    import torch  # noqa: PLC0415 - torch comes with the extra.
    from torch.utils import checkpoint  # noqa: PLC0415 - as torch.

    X, query, targets = tables
    retained = torch.as_tensor(np.flatnonzero(dataset.encoder.retained))
    # On the CPU for float64, which an Apple GPU lacks; upstream's
    # statistics are float64, and its tables float32.
    views = {
        method: torch.cat(view).float().to(targets.device)
        for method, view in _views_v1_0(
            X.cpu()[:, retained].double(),
            query.cpu()[:, retained].double(),
            dataset.normalizers,
        ).items()
    }
    plan = dataset.members_by_normalization()
    if runs is not None:
        plan = [plan[run] for run in runs]
    members = torch.stack(
        [
            views[member.normalization][
                :, torch.as_tensor(member.feature_order)
            ]
            for member in plan
        ]
    )
    if targets.shape[0] > 1:
        labels = targets if runs is None else targets[runs]
    else:
        labels = targets.expand(len(plan), -1)
    model = runner.ModelRunner(network)
    graph = _GraphPass(len(X), len(query), None)

    def run(tables: Any, labels: Any) -> Any:
        """One batch of members through the network, on the graph."""
        with _graph_pass(graph):
            if cached:
                # A context of no gradient, encoded as at fit.
                with torch.no_grad():
                    cache = model.build_cache(tables[:, : len(X)], labels)
                return model.predict_cached(tables[:, len(X) :], cache)
            return model.predict(tables, labels)

    # The backward pass runs each batch again, inside the pass as here,
    # rather than keep every member's activations until it runs.
    return torch.cat(
        [
            checkpoint.checkpoint(
                run,
                members[start : start + _MEMBER_BATCH],
                labels[start : start + _MEMBER_BATCH],
                use_reentrant=False,
            )
            for start in range(0, len(members), _MEMBER_BATCH)
        ]
    )


def _forward_v1_5(
    network: Any,
    dataset: Any,
    tables: tuple[Any, Any, Any],
    *,
    cached: bool,
    n_points: int | None,
    runs: Sequence[int] | None = None,
    num_classes: int = 0,
) -> Any:
    """Causilo 1.5's members on the graph: their views and its network.

    The columns get upstream's fitted order (:func:`_canonical`) and the
    views its members read (:func:`_views_v1_5`). As upstream's
    ``signed_views`` and ``targets_for`` make them, each member reads its
    view in float32 with the signs of its plan on the columns, and the
    targets with its sign or class permutation. Upstream's ``ModelRunner``
    runs the network on the members, :data:`_MEMBER_BATCH` at a time, as its
    ``predict`` does on a CPU, through upstream's direct path; inside,
    :func:`_graph_pass` keeps autograd on and smooths the ranks of the query
    cells if asked. A constant context goes into upstream's cache without
    autograd, as at fit, one batch's cache at a time, on the device. Each
    batch is checkpointed: the backward pass runs it again, inside a pass
    of the same budget, rather than keep its activations, so the graph holds
    one batch's at a time.
    Under an explicit ``transforms`` upstream's plan is one member: the
    identity view, with no sign flips.

    Args:
        network: Upstream's 1.5 network, frozen, on the device of the
            targets.
        dataset: The group's fitted ``PreparedDataset``.
        tables: A tuple (context, query, targets), as
            :func:`_forward_v1_0` takes it.
        cached: Whether to encode the context once, without autograd.
        n_points: The ``n_points`` of the rank smoothing, or None for
            exact ranks.
        runs: The positions of the members to run, in the plan's order,
            or None for every member.
        num_classes: Native class count (0 for regression).

    Returns:
        Each member's raw quantiles or class logits, a float32 tensor of
        shape (n_members, n_queries, width), the members in the plan's
        order, or those at ``runs``.
    """
    from causilo.v1_5.execution import runner  # noqa: PLC0415
    import torch  # noqa: PLC0415 - torch comes with the extra.
    from torch.utils import checkpoint  # noqa: PLC0415 - as torch.

    X, query, targets = tables
    plan = dataset.ensemble
    # On the CPU for float64, as for 1.0; upstream's views are float32.
    views = [
        torch.cat(view).float().to(targets.device)
        for view in _views_v1_5(
            _canonical(X.cpu().double(), dataset.columns),
            _canonical(query.cpu().double(), dataset.columns),
            dataset.view_count,
        )
    ]
    feature_views, feature_signs = plan.feature_views, plan.feature_signs
    target_signs = plan.target_signs
    if runs is not None:
        feature_views = [feature_views[run] for run in runs]
        feature_signs = np.asarray(feature_signs)[runs]
        if target_signs is not None:
            target_signs = np.asarray(target_signs)[runs]
    signs = torch.as_tensor(feature_signs, device=targets.device)
    members = torch.stack(
        [
            views[view] * sign
            for view, sign in zip(feature_views, signs, strict=True)
        ]
    )
    if num_classes > 0:
        targets = targets if runs is None else targets[runs]
    else:
        targets = targets * torch.as_tensor(
            target_signs, device=targets.device
        ).unsqueeze(1)
    model = runner.ModelRunner(network, targets.device)
    graph = _GraphPass(len(X), len(query), n_points)

    def run(tables: Any, labels: Any) -> Any:
        """One batch of members through the network, on the graph."""
        if cached:
            # Without autograd or smoothed ranks, but in the pass's
            # chunks: a context of no gradient, encoded as at fit.
            with (
                torch.no_grad(),
                _graph_pass(dataclasses.replace(graph, n_points=None)),
            ):
                # Upstream's direct builder, on the device: its
                # build_cache may keep a cache on the host on CUDA, which
                # predict_cached streams through reused buffers.
                cache = model._build_cache_direct(  # noqa: SLF001 - upstream's.
                    tables[:, : len(X)],
                    labels,
                    num_classes=num_classes,
                    weights=None,
                )
            with _graph_pass(graph):
                rows = model._encode_cached_rows(tables[:, len(X) :], cache)  # noqa: SLF001 - upstream's.
                return model.prediction.predict_cached(
                    rows, cache.prediction, num_classes=num_classes
                )
        with _graph_pass(graph):
            return model._predict_direct(  # noqa: SLF001 - upstream's.
                tables, labels, num_classes=num_classes, weights=None
            )

    # The backward pass runs each batch again, inside the pass as here,
    # rather than keep every member's activations until it runs.
    return torch.cat(
        [
            checkpoint.checkpoint(
                run,
                members[start : start + _MEMBER_BATCH],
                targets[start : start + _MEMBER_BATCH],
                use_reentrant=False,
            )
            for start in range(0, len(members), _MEMBER_BATCH)
        ]
    )


def _views_v1_0(
    context: Any, query: Any, methods: Any
) -> dict[str, tuple[Any, Any]]:
    """Causilo 1.0's views of both tables, on the graph, one per method.

    As upstream's ``Normalizer`` of each method fits it on the context and
    applies it: ``"none"`` (:func:`_none_view`), ``"rank2gaussian"``
    (:func:`_rank_view`), ``"robust"`` (:func:`_robust_view_v1_0`) and
    ``"power"`` (:func:`_power_view`). Upstream fits each on the context
    without a gradient; here each is fitted again on the context of the
    pass, so a context that moves gets the views a fit on it would get.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.
        methods: The methods, in upstream's order, such as the keys of a
            fitted ``PreparedDataset.normalizers``.

    Returns:
        A dict from each method to its tuple (context, query), each of the
        shape of its table, float64.
    """
    views = {
        "none": _none_view,
        "rank2gaussian": lambda context, query: _rank_view(
            context, query, _fitted_v1_0(context, "rank2gaussian")
        ),
        "robust": _robust_view_v1_0,
        "power": _power_view,
    }
    return {method: views[method](context, query) for method in methods}


def _fitted_v1_0(context: Any, method: str) -> Any:
    """Upstream's 1.0 ``Normalizer`` of ``method``, fitted on the context.

    Fitted on the context of the pass, without a gradient, as upstream
    fits it on the context of a fit. Upstream's table of the context is
    its encoded table indexed by a mask of the columns it retained, which
    numpy lays out column by column; the table here is laid out as that
    one, since numpy's sums, and so the fitted statistics, round by the
    layout.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        method: One of upstream's methods, such as ``"power"``.

    Returns:
        The fitted ``Normalizer``.
    """
    from causilo.v1_0.data import normalization  # noqa: PLC0415

    values = np.ascontiguousarray(context.detach().cpu().numpy())
    # Upstream's FeatureEncoder.fit: numeric[:, retained].
    table = values[:, np.ones(values.shape[1], dtype=bool)]
    return normalization.Normalizer.fit(table, method)


def _scaled_v1_0(context: Any, query: Any, fitted: Any) -> tuple[Any, Any]:
    """Causilo 1.0's filled and standardized tables, on the graph.

    As upstream's ``Normalizer`` of every method but ``"rank2gaussian"``
    makes them: a missing value filled by its column's observed mean (0 for
    a column with none), then each column standardized by the mean and
    population standard deviation of the filled context (1 where that
    deviation is within float64 rounding of 0). The fill, mean and
    deviation are ``fitted``'s
    (:func:`lazy.models._differentiable.pinned`). No ``NaN`` reaches the
    arithmetic, so a missing value's gradient is 0.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.
        fitted: Upstream's ``Normalizer`` fitted on the context
            (:func:`_fitted_v1_0`).

    Returns:
        A tuple (context, query), standardized, with no ``NaN``.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    present, _, mean = _differentiable.observed_mean(context)
    fill = _differentiable.pinned(fitted.fill, mean)
    filled = torch.where(present, context, fill)
    filled_query = torch.where(query.isnan(), fill, query)
    center = filled.mean(dim=0)
    variance = (filled - center).square().mean(dim=0)
    spread = _arrays.deviation(variance, 0.0)
    tolerance = float(np.finfo(np.float64).eps) * center.abs().clamp(min=1.0)
    spread = torch.where(spread <= tolerance, 1.0, spread)
    center = _differentiable.pinned(fitted.center, center)
    spread = _differentiable.pinned(fitted.spread, spread)
    return (filled - center) / spread, (filled_query - center) / spread


def _restored(
    normal: tuple[Any, Any], context: Any, query: Any, fitted: Any
) -> tuple[Any, Any]:
    """Causilo 1.0's last steps of a view: bounds, compression, gaps.

    As upstream's ``Normalizer`` ends every view: each tail beyond the
    bounds of the context's view (:func:`_outlier_bounds`, the values
    ``fitted``'s) is compressed by an arcsinh (:func:`_compressed`), and a
    missing value is ``NaN`` again, which the network embeds as missing.
    A value that the view leaves undefined, ``NaN``, stays so, and the
    bounds of its column are those of the column's other values.

    Args:
        normal: The view of both tables before its bounds, a tuple
            (context, query) of the shapes of ``context`` and ``query``.
        context: The context features, ``NaN`` where a value is missing.
        query: The query features, the same.
        fitted: Upstream's ``Normalizer`` fitted on the context.

    Returns:
        A tuple (context, query), the view.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    values, query_values = normal
    defined = ~values.isnan()
    if defined.all():
        lower, upper = _outlier_bounds(values)
    else:
        # Upstream's bounds of a column with undefined values: those of its
        # other values, or 0 and 0 if it has none.
        bounds = [
            _outlier_bounds(column[kept, None])
            if kept.any()
            else (column.new_zeros(1), column.new_zeros(1))
            for column, kept in zip(values.T, defined.T, strict=True)
        ]
        lower = torch.cat([bound[0] for bound in bounds])
        upper = torch.cat([bound[1] for bound in bounds])
    lower = _differentiable.pinned(fitted.lower, lower)
    upper = _differentiable.pinned(fitted.upper, upper)

    def bounded(view: Any, original: Any) -> Any:
        """The view of a table, compressed, ``NaN`` where undefined."""
        keep = ~(original.isnan() | view.isnan())
        compressed = _compressed(torch.where(keep, view, 0.0), lower, upper)
        return torch.where(keep, compressed, torch.nan)

    return bounded(values, context), bounded(query_values, query)


def _none_view(context: Any, query: Any) -> tuple[Any, Any]:
    """Causilo 1.0's ``"none"`` view of both tables, on the graph.

    As upstream's ``Normalizer`` fits it on the context and applies it: the
    tables filled and standardized (:func:`_scaled_v1_0`), then bounded and
    compressed, with a missing value ``NaN`` again (:func:`_restored`).

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.

    Returns:
        A tuple (context, query), normalized, float64.
    """
    fitted = _fitted_v1_0(context, "none")
    return _restored(
        _scaled_v1_0(context, query, fitted), context, query, fitted
    )


def _robust_view_v1_0(context: Any, query: Any) -> tuple[Any, Any]:
    """Causilo 1.0's ``"robust"`` view of both tables, on the graph.

    As upstream's ``Normalizer`` fits it on the context and applies it: the
    tables filled and standardized (:func:`_scaled_v1_0`), then each column
    less its context median, over its interquartile range divided by
    ``ndtri(3/4) - ndtri(1/4)``, as scikit-learn's
    ``RobustScaler(unit_variance=True)`` fits them (a range below ten times
    the machine epsilon counts as 1), then bounded (:func:`_restored`). The
    median and the range are upstream's, with the gradient of
    :func:`_quartiles`, which reaches the two context values on either side
    of each quartile.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.

    Returns:
        A tuple (context, query), normalized, float64.
    """
    from scipy import special  # noqa: PLC0415 - as scikit-learn's.
    import torch  # noqa: PLC0415 - torch comes with the extra.

    fitted = _fitted_v1_0(context, "robust")
    scaled, query_scaled = _scaled_v1_0(context, query, fitted)
    lower, median, upper = _quartiles(
        scaled, torch.ones_like(scaled, dtype=torch.bool)
    )
    spread = upper - lower
    spread = torch.where(
        spread < 10 * np.finfo(np.float64).eps, 1.0, spread
    ) / float(special.ndtri(0.75) - special.ndtri(0.25))
    center = _differentiable.pinned(fitted.normalizer.center_, median)
    scale = _differentiable.pinned(fitted.normalizer.scale_, spread)
    return _restored(
        ((scaled - center) / scale, (query_scaled - center) / scale),
        context,
        query,
        fitted,
    )


def _power_view(context: Any, query: Any) -> tuple[Any, Any]:
    """Causilo 1.0's ``"power"`` view of both tables, on the graph.

    As upstream's ``Normalizer`` fits it on the context and applies it: the
    tables filled and standardized (:func:`_scaled_v1_0`), then each column's
    Yeo-Johnson power (:func:`lazy.models._differentiable.yeo_johnson`),
    standardized on the context, then bounded (:func:`_restored`). A value
    whose power is not finite is undefined, ``NaN``, as upstream's, and the
    standardization leaves it out. The powers, means and scales are
    upstream's; the powers carry the gradient of their fit
    (:func:`lazy.models._differentiable.yeo_johnson_lambda`), and the means
    and scales that of their arithmetic.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.

    Returns:
        A tuple (context, query), normalized, float64.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    fitted = _fitted_v1_0(context, "power")
    scaled, query_scaled = _scaled_v1_0(context, query, fitted)
    lmbda = _differentiable.yeo_johnson_lambda(
        scaled, fitted.normalizer.power.lambdas_
    )

    def powered(values: Any) -> tuple[Any, Any]:
        """The power of each value, 0 where it is not finite, and where."""
        with torch.no_grad():
            finite = _differentiable.yeo_johnson(values, lmbda).isfinite()
        # The powers of the finite ones only, so that no infinity or NaN
        # reaches the gradient.
        out = _differentiable.yeo_johnson(
            torch.where(finite, values, 0.0), lmbda
        )
        return torch.where(finite, out, 0.0), finite

    (values, finite), (query_values, query_finite) = (
        powered(scaled),
        powered(query_scaled),
    )
    count = finite.sum(dim=0).clamp(min=1)
    mean = values.sum(dim=0) / count
    variance = (
        torch.where(finite, values - mean, 0.0).square().sum(dim=0) / count
    )
    deviation = _arrays.deviation(variance, 0.0)
    # scikit-learn's scale of 1 for a column of no spread.
    deviation = torch.where(
        deviation < 10 * np.finfo(np.float64).eps, 1.0, deviation
    )
    scale = fitted.normalizer.scale
    center = _differentiable.pinned(scale.mean_, mean)
    deviation = _differentiable.pinned(scale.scale_, deviation)
    return _restored(
        (
            torch.where(finite, (values - center) / deviation, torch.nan),
            torch.where(
                query_finite, (query_values - center) / deviation, torch.nan
            ),
        ),
        context,
        query,
        fitted,
    )


def _outlier_bounds(values: Any) -> tuple[Any, Any]:
    """Causilo 1.0's two-pass four-sigma bounds of each column, on the graph.

    As upstream's ``outlier_bounds``: the values more than four standard
    deviations (the N-1 one, at least 1e-6) from their column's mean are
    left out, and the bounds are the mean of the rest plus and minus four
    of their standard deviations (at least 1e-6). A context of one row
    takes no N-1 correction.

    Args:
        values: The standardized context, a torch tensor of shape (n_rows,
            n_features), with no ``NaN``.

    Returns:
        A tuple (lower, upper), each of shape (n_features,).
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    correction = int(len(values) > 1)

    def spread(deviation: Any, count: Any) -> Any:
        """The standard deviation with the correction, at least 1e-6."""
        variance = deviation.square().sum(dim=0) / (count - correction)
        return _arrays.deviation(variance, 0.0).clamp(min=1e-6)

    offset = values - values.mean(dim=0)
    kept = (offset.abs() <= 4 * spread(offset, len(values))).detach()
    # At most (n - 1) / 16 of n values lie beyond four standard deviations,
    # so the second pass keeps two or more, or the one row of a context of
    # one: upstream's guards for an empty column never apply.
    count = kept.sum(dim=0)
    center = torch.where(kept, values, 0.0).sum(dim=0) / count
    final = spread(torch.where(kept, values - center, 0.0), count)
    return center - 4 * final, center + 4 * final


def _compressed(values: Any, lower: Any, upper: Any) -> Any:
    """Each column's tails beyond its bounds compressed by an arcsinh.

    Upstream's ``compress_tails`` in 1.0: a value below ``lower`` becomes
    ``lower - arcsinh(lower - value)``, one above ``upper`` becomes ``upper
    + arcsinh(value - upper)``, and the rest are unchanged. 1.5's
    ``_compress`` clips the value and adds the arcsinh of the excess, which
    gives the same values to the bit, since the arcsinh is odd.

    Args:
        values: A torch tensor of shape (n_rows, n_features).
        lower: Each column's lower bound, shape (n_features,).
        upper: Each column's upper bound, shape (n_features,).

    Returns:
        The values, compressed, of the shape of ``values``.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    values = torch.where(
        values < lower, lower - torch.asinh(lower - values), values
    )
    return torch.where(
        values > upper, upper + torch.asinh(values - upper), values
    )


def _canonical(table: Any, columns: Any) -> Any:
    """Causilo 1.5's order of the columns, on the graph.

    As upstream's ``CanonicalColumns.transform``: the columns it retained,
    in its fitted order, and each block of columns that were equal in the
    context sorted within every row. A zero in such a block becomes +0,
    as upstream makes it; torch sorts a missing value last, as numpy does.
    The sort is stable, so equal values keep their order, and each takes
    the gradient of its own position: the sort has a kink there, where
    either order is a valid gradient.

    Args:
        table: Features, a torch tensor of shape (n_rows, n_columns).
        columns: Upstream's fitted ``CanonicalColumns``.

    Returns:
        A tensor of shape (n_rows, n_retained).
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    ordered = table[:, torch.as_tensor(columns.order)]
    parts = []
    start = 0
    for first, stop in columns.ties:
        # -0 + 0 is +0.
        tied = ordered[:, first:stop] + 0.0
        parts += [ordered[:, start:first], tied.sort(dim=1, stable=True).values]
        start = stop
    return torch.cat([*parts, ordered[:, start:]], dim=1)


def _views_v1_5(context: Any, query: Any, count: int) -> list[tuple[Any, Any]]:
    """Causilo 1.5's first ``count`` views of both tables, on the graph.

    Upstream's ``FeatureViews`` fits as many as its members read, in this
    order: the identity view (:func:`_identity_view`), the robust view
    (:func:`_robust_view`) and the Gaussian ranks (:func:`_rank_view`).

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.
        count: How many views, from 1 to 3.

    Returns:
        A tuple (context, query) per view, each of the shapes of the
        tables.
    """
    views = (_identity_view, _robust_view, _rank_view)
    return [view(context, query) for view in views[:count]]


def _standardized(context: Any, query: Any) -> tuple[Any, Any, Any, Any, Any]:
    """Causilo 1.5's standardization of both tables, on the graph.

    As upstream's ``_fit_standardization`` and ``_standardize``: each column
    less the mean of its present context values, over their population
    standard deviation plus 1e-6. A column whose mean or deviation
    overflows float64 (values of about 1e154 in magnitude and above) takes
    the center, scale and offset of :func:`_scaled_moments` instead
    (:func:`_fitted_moments`), and a value ``x`` of it becomes ``(x / 2 -
    center / 2) / (scale / 2) - offset``, which stays finite where ``x -
    center`` overflows. A missing value is 0 here, so that no ``NaN``
    reaches the arithmetic and its gradient is 0.

    A query value whose standardized value overflows float64, as a far
    value in a column of a small scale does, is infinite of its sign, as
    upstream's is, with a gradient of 0. Its tail, the logarithm of twice
    ``|x - center| / scale``, is computed as upstream's identity view
    computes it, ``log(|x / 2 - center / 2|) - log(scale) + log(4)``,
    with the gradient of each term, and added to the bound
    (:func:`_bounded`).

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.

    Returns:
        A tuple (present, scaled, query_present, query_scaled, query_tail):
        which context values are present, the standardized context, the
        same two of the queries, and the tail of each query value, of the
        queries' shape, 0 where the standardized value is finite, or None
        if no query's standardized value overflows.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    present, extreme, center, deviation, scale, offset = _fitted_moments(
        context
    )
    query_present = ~query.isnan()

    def halved(values: Any, kept: Any) -> Any:
        """Upstream's standardization of a column of scaled moments."""
        # A value not kept is the center here, whose half difference is 0,
        # so that no infinity reaches the division.
        half = torch.where(kept, values, center) * 0.5 - center * 0.5
        return torch.where(kept, half / (scale * 0.5) - offset, 0.0)

    def standardized(kept: Any) -> Any:
        """The standardized queries, 0 where not kept."""
        direct = torch.where(kept & ~extreme, query - center, 0.0) / scale
        if not extreme.any():
            return direct
        return torch.where(extreme, halved(query, kept), direct)

    scaled = deviation / scale
    if extreme.any():
        scaled = torch.where(extreme, halved(context, present), scaled)
    query_scaled = standardized(query_present)
    overflow = query_scaled.detach().isinf()
    tail = None
    if overflow.any():
        # No infinity reaches the arithmetic, so no gradient is NaN.
        finite = standardized(query_present & ~overflow)
        query_scaled = torch.where(overflow, query_scaled.detach(), finite)
        half = torch.where(overflow, query, center) * 0.5 - center * 0.5
        log_half = torch.where(overflow, half, 1.0).abs().log()
        tail = torch.where(overflow, log_half - scale.log() + np.log(4.0), 0.0)
    return present, scaled, query_present, query_scaled, tail


def _fitted_moments(context: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Causilo 1.5's center, scale and offset of each column, on the graph.

    As upstream's ``_fit_standardization``: each column's mean and
    population standard deviation plus 1e-6, of its present values
    (:func:`_direct_moments`), and an offset of 0, or, for a column whose
    mean or deviation overflows float64, those of :func:`_scaled_moments`.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.

    Returns:
        A tuple (present, extreme, center, deviation, scale, offset): which
        context values are present, of its shape; which columns take the
        scaled moments, shape (n_features,); each column's center; each
        context value less it, of its shape, 0 where missing or in a column
        of scaled moments; and each column's scale and offset, each of
        shape (n_features,).
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    present, center, deviation, scale = _direct_moments(context)
    extreme = ~(center.isfinite() & scale.isfinite())
    if not extreme.any():
        offset = torch.zeros_like(center)
        return present, extreme, center, deviation, scale, offset
    # An overflowed moment has no finite gradient, so such a column enters
    # the direct moments as zeros.
    _, center, deviation, scale = _direct_moments(
        torch.where(extreme, 0.0, context)
    )
    scaled_center, scaled_scale, offset = _scaled_moments(
        context, present & extreme
    )
    return (
        present,
        extreme,
        torch.where(extreme, scaled_center, center),
        deviation,
        torch.where(extreme, scaled_scale, scale),
        torch.where(extreme, offset, 0.0),
    )


def _direct_moments(values: Any) -> tuple[Any, Any, Any, Any]:
    """Each column's mean and deviation plus 1e-6, of its present values.

    Args:
        values: A float64 torch tensor of shape (n_rows, n_features),
            ``NaN`` where a value is missing.

    Returns:
        A tuple (present, center, deviation, scale): which values are
        present; each column's mean; each value less it, 0 where missing;
        and each column's population standard deviation plus 1e-6.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    present, count, center = _differentiable.observed_mean(values)
    deviation = torch.where(present, values - center, 0.0)
    variance = deviation.square().sum(dim=0) / count.clamp(min=1)
    scale = _arrays.deviation(variance, 0.0) + 1e-6
    return present, center, deviation, scale


def _scaled_moments(values: Any, kept: Any) -> tuple[Any, Any, Any]:
    """Causilo 1.5's moments of columns in units of a power of two.

    As upstream's ``_scaled_moments``: each column's kept values over the
    power of two ``u`` at or below their largest magnitude ``m``, which
    bounds the mean and the deviation by ``b = m / u``. The center is the
    mean of the scaled values, clipped to ``b``, times ``u``; the residual
    ``r`` is the mean of their deviations from it, and the scale is their
    population standard deviation about ``r``, at most ``b``, times ``u``,
    plus 1e-6. ``u`` and ``b`` take no gradient.

    Args:
        values: A float64 torch tensor of shape (n_rows, n_features).
        kept: Which values enter, of its shape; a column with none gets
            any finite moments.

    Returns:
        A tuple (center, scale, offset) of each column's center, scale and
        ``r u`` over the scale, each of shape (n_features,).
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    count = kept.sum(dim=0).clamp(min=1)
    magnitude = torch.where(kept, values, 0.0).detach().abs().amax(dim=0)
    unit = torch.ldexp(
        torch.ones_like(magnitude), torch.frexp(magnitude).exponent - 1
    )
    bound = magnitude / unit
    scaled = torch.where(kept, values, 0.0) / unit
    mean = scaled.sum(dim=0) / count
    center = mean.clamp(-bound, bound) * unit
    deviation = torch.where(kept, scaled - center / unit, 0.0)
    residual = deviation.sum(dim=0) / count
    variance = (
        torch.where(kept, deviation - residual, 0.0).square().sum(dim=0) / count
    )
    root = _arrays.deviation(variance, 0.0).clamp(max=bound)
    scale = root * unit + 1e-6
    return center, scale, residual * unit / scale


def _bounded(
    context: Any,
    present: Any,
    query: Any,
    query_present: Any,
    query_tail: Any = None,
) -> tuple[Any, Any]:
    """Both tables compressed beyond the context's bounds, missing kept.

    As upstream's ``_fit_bounds`` and ``_compress`` in 1.5: each tail
    beyond the bounds of :func:`_outlier_bounds_v1_5` is compressed by an
    arcsinh (:func:`_compressed`), and a missing value is ``NaN``. An
    infinite query value becomes the bound of its sign, plus or minus its
    tail in ``query_tail``, as upstream's identity view makes it.

    Args:
        context: The context's view before the bounds, a torch tensor of
            shape (n_rows, n_features), finite.
        present: Which context values are present, of its shape.
        query: The queries' view before the bounds, shape (n_queries,
            n_features), finite where ``query_tail`` is None, and with no
            gradient where infinite.
        query_present: Which query values are present, of its shape.
        query_tail: The tail of each query value whose view is infinite
            (:func:`_standardized`), of its shape, or None.

    Returns:
        A tuple (context, query), compressed.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    lower, upper = _outlier_bounds_v1_5(context, present)
    # The context first: the order in which autograd sums the gradients of
    # the bounds follows it.
    bounded = torch.where(
        present, _compressed(context, lower, upper), torch.nan
    )
    if query_tail is None:
        query_bounded = _compressed(query, lower, upper)
    else:
        infinite = query.isinf()
        # No infinity reaches the arithmetic, so no gradient is NaN.
        query_bounded = torch.where(
            infinite,
            torch.where(query < 0, lower - query_tail, upper + query_tail),
            _compressed(torch.where(infinite, 0.0, query), lower, upper),
        )
    return bounded, torch.where(query_present, query_bounded, torch.nan)


def _identity_view(context: Any, query: Any) -> tuple[Any, Any]:
    """Causilo 1.5's identity view of both tables, on the graph.

    As upstream's ``FeatureViews`` fits its view 0 on the context and
    applies it: each column standardized (:func:`_standardized`), each tail
    beyond the context's bounds compressed by an arcsinh, and a missing
    value kept as ``NaN``, with a gradient of 0 (:func:`_bounded`). A query
    value whose standardized value overflows float64 is instead the bound
    of its sign plus or minus its tail, ``log(|x / 2 - center / 2|) -
    log(scale) + log(4)``, as upstream computes it.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.

    Returns:
        A tuple (context, query), normalized, float64.
    """
    present, scaled, query_present, query_scaled, query_tail = _standardized(
        context, query
    )
    return _bounded(scaled, present, query_scaled, query_present, query_tail)


def _robust_view(context: Any, query: Any) -> tuple[Any, Any]:
    """Causilo 1.5's robust view of both tables, on the graph.

    As upstream's ``FeatureViews`` fits its view 1 on the context and
    applies it: each standardized column (:func:`_standardized`) less the
    median of its present context values, over their interquartile range
    (1 where it is 0), as :func:`_quartiles` finds them; then soft-clipped
    at 3, ``v / hypot(1, v / 3)``, or 3 of its sign where it overflows, and
    bounded as the identity view is (:func:`_bounded`). A column with no
    present context value has no median, and its view is ``NaN``, as
    upstream's is, with a gradient of 0.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.

    Returns:
        A tuple (context, query), normalized, float64.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    present, scaled, query_present, query_scaled, _ = _standardized(
        context, query
    )
    observed = present.any(dim=0)
    lower, median, upper = _quartiles(scaled, present)
    median = torch.where(observed, median, 0.0)
    spread = torch.where(observed & (upper != lower), upper - lower, 1.0)

    def clipped(values: Any) -> Any:
        """Upstream's ``_robust``: scaled, then soft-clipped at 3.

        A value that overflows the scaling is 3 of its sign, as upstream
        makes it, with a gradient of 0.
        """
        offset = values - median
        overflow = (offset / spread).detach()
        infinite = overflow.isinf()
        # No infinity reaches the arithmetic, so no gradient is NaN.
        robust = torch.where(infinite, 0.0, offset) / spread
        return torch.where(
            infinite,
            3 * overflow.sign(),
            robust / torch.hypot(torch.ones_like(robust), robust / 3),
        )

    views = _bounded(
        clipped(scaled), present, clipped(query_scaled), query_present
    )
    return (
        torch.where(observed, views[0], torch.nan),
        torch.where(observed, views[1], torch.nan),
    )


def _quartiles(values: Any, present: Any) -> tuple[Any, Any, Any]:
    """Each column's quartiles of its present values, on the graph.

    As upstream's ``_quartiles`` in 1.5, the quartile at the level ``p`` of
    ``n`` sorted values lies at the position ``r = (n - 1) p``, between the
    values at ``floor(r)`` and the next, ``f = r - floor(r)`` of the way: it
    is the lower plus ``f`` times their difference when ``f < 1/2``, else
    the upper less ``1 - f`` times it. The gradient reaches the two values
    on either side. A column with no present value gets any finite value.

    Args:
        values: A torch tensor of shape (n_rows, n_features), any finite
            value at a missing one.
        present: Which values are present, of its shape.

    Returns:
        A tuple (lower, median, upper) of the quartiles at 1/4, 1/2 and 3/4,
        each of shape (n_features,).
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    # The present values first, in order, the missing ones after them.
    ordered = torch.where(present, values, torch.inf).sort(dim=0).values
    ordered = torch.where(ordered.isfinite(), ordered, 0.0)
    last = present.sum(dim=0) - 1
    ranks = last * torch.tensor(
        [[0.25], [0.5], [0.75]], dtype=values.dtype, device=values.device
    )
    below = ranks.long()
    fraction = ranks - below
    lower = ordered.gather(0, below.clamp(min=0))
    upper = ordered.gather(0, torch.minimum(below + 1, last).clamp(min=0))
    difference = upper - lower
    quartiles = torch.where(
        fraction < 0.5,
        lower + fraction * difference,
        upper - (1 - fraction) * difference,
    )
    return quartiles[0], quartiles[1], quartiles[2]


def _rank_view(context: Any, query: Any, fitted: Any = None) -> tuple[Any, Any]:
    """Causilo's view of Gaussian ranks of both tables, on the graph.

    Causilo 1.0's ``Normalizer`` of the method ``"rank2gaussian"``, which
    1.0's members read and 1.5's ``FeatureViews`` fits as its view 2: each
    missing value is
    filled by its column's mean, a value is mapped to its midrank among the
    filled context, interpolated linearly between the context's distinct
    values and held at the extreme ones beyond them, then to the normal
    quantile of that rank, standardized on the context, compressed beyond
    1.0's bounds (:func:`_compressed`), and ``NaN`` again where it was
    missing.

    Upstream fits that normalizer on the context, without a gradient; here
    it is fitted on the context of the pass, unless ``fitted`` is given.
    The context's view is upstream's: it depends only on the ranks of the
    context's values, so its gradient is 0, and so are those of the
    midranks, the standardization and the bounds. The query's view is
    computed on the graph: its interpolation moves with the query value
    and with the two context values on either side of it, and the fill of
    a missing context value with its column's mean.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.
        fitted: Upstream's ``Normalizer`` of ``"rank2gaussian"``, fitted on
            the context, or None to fit it on the context as 1.5 does.

    Returns:
        A tuple (context, query), normalized, float64; the context's has no
        gradient.
    """
    from causilo.v1_0.data import normalization  # noqa: PLC0415
    import torch  # noqa: PLC0415 - torch comes with the extra.

    values = context.detach().cpu().numpy()
    if fitted is None:
        fitted = normalization.Normalizer.fit(values, "rank2gaussian")
    present, _, mean = _differentiable.observed_mean(context)
    # Upstream's fill, which it sums exactly, with the mean's gradient.
    fill = torch.as_tensor(fitted.fill) + (mean - mean.detach())
    filled = torch.where(present, context, fill)
    query_present = ~query.isnan()
    query_filled = torch.where(query_present, query, fill)
    ranks = torch.stack(
        [
            _interpolated(query_filled[:, column], filled[:, column], knots)
            for column, knots in enumerate(fitted.normalizer.knots)
        ],
        dim=1,
    )
    scale = fitted.quantile_scale
    normal = (
        torch.special.ndtri(ranks) - torch.as_tensor(scale.mean_)
    ) / torch.as_tensor(scale.scale_)
    bounded = _compressed(
        normal, torch.as_tensor(fitted.lower), torch.as_tensor(fitted.upper)
    )
    return (
        torch.as_tensor(fitted.transform(values)).double(),
        torch.where(query_present, bounded, torch.nan),
    )


def _interpolated(values: Any, context: Any, knots: Any) -> Any:
    """``numpy.interp`` of values at the context's midranks, on the graph.

    As numpy computes it: a value below the context's smallest distinct
    value or at its largest or above gets the midrank there; one between
    two distinct values ``x_j <= v < x_{j+1}`` gets ``s (v - x_j) + p_j``,
    with the slope ``s = (p_{j+1} - p_j) / (x_{j+1} - x_j)``, which is
    ``p_j`` itself at ``v = x_j``, or ``s (v - x_{j+1}) + p_{j+1}`` where
    the first is ``NaN``, as where ``v - x_j`` overflows. The distinct
    values are the context's, on the graph, so the gradient reaches both
    of them. Near the float64 limit, where ``v - x_j`` is about 1e308, the
    gradient of ``s`` overflows, and the gradients can be ``NaN``.

    Args:
        values: The query values of one column, a float64 torch tensor of
            shape (n_queries,), with no ``NaN``.
        context: The context's values of the column, filled, shape
            (n_rows,), with no ``NaN``.
        knots: Upstream's fitted ``(values, probabilities)`` of the
            column: its distinct values, sorted, and their midranks.

    Returns:
        The interpolated midranks, of the shape of ``values``.

    Raises:
        RuntimeError: If the context's distinct values are not upstream's.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    distinct, probabilities = knots
    ordered = context.sort().values
    first = np.unique(ordered.detach().cpu().numpy(), return_index=True)[1]
    x = ordered[torch.as_tensor(first)]
    if not np.array_equal(x.detach().cpu().numpy(), distinct):
        raise RuntimeError(
            "the context's distinct values are not those Causilo fitted"
        )
    p = torch.as_tensor(probabilities)
    if len(x) == 1:
        return p.expand(values.shape)
    j = (
        torch.searchsorted(x.detach(), values.detach().contiguous(), right=True)
        - 1
    )
    inside = j.clamp(0, len(x) - 2)
    slope = (p[inside + 1] - p[inside]) / (x[inside + 1] - x[inside])
    # Where v - x_j overflows, numpy interpolates from x_{j+1} instead.
    upper = (slope * (values - x[inside]) + p[inside]).detach().isnan()
    between = torch.where(
        upper,
        slope * torch.where(upper, values - x[inside + 1], 0.0) + p[inside + 1],
        slope * torch.where(upper, 0.0, values - x[inside]) + p[inside],
    )
    return torch.where(
        j < 0, p[0], torch.where(j >= len(x) - 1, p[-1], between)
    )


def _outlier_bounds_v1_5(values: Any, present: Any) -> tuple[Any, Any]:
    """Causilo 1.5's two-pass four-sigma bounds of each column, on the graph.

    As upstream's ``outlier_bounds``: the present values below their
    column's mean minus four standard deviations (the N-1 one, at least
    1e-6), or above the mean plus four, are left out, and the bounds are
    the mean of the rest plus and minus four of their standard deviations
    (at least 1e-6). A context of one row takes no N-1 correction, and a
    column of no value or one takes a divisor of 1.

    Args:
        values: The standardized context, a torch tensor of shape (n_rows,
            n_features), any value at a missing one.
        present: Which values are present, of the shape of ``values``.

    Returns:
        A tuple (lower, upper), each of shape (n_features,).
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    correction = int(len(values) > 1)

    def moments(kept: Any) -> tuple[Any, Any]:
        """The mean of the kept values and their deviation, as upstream's."""
        count = kept.sum(dim=0)
        mean = torch.where(kept, values, 0.0).sum(dim=0) / count.clamp(min=1)
        deviation = torch.where(kept, values - mean, 0.0)
        variance = deviation.square().sum(dim=0) / (count - correction).clamp(
            min=1
        )
        return mean, _arrays.deviation(variance, 0.0).clamp(min=1e-6)

    mean, spread = moments(present)
    kept = (
        present & (values >= mean - 4 * spread) & (values <= mean + 4 * spread)
    ).detach()
    center, final = moments(kept)
    return center - 4 * final, center + 4 * final


@dataclasses.dataclass(frozen=True)
class _GraphPass:
    """A differentiable pass of Causilo's network, of either version.

    Attributes:
        n_context: Its context rows.
        n_queries: Its query rows.
        n_points: The ``n_points`` of its rank smoothing
            (:func:`lazy.models._differentiable.smoothed_ranks`), or None
            for exact ranks.
        budgets: Upstream's execution budget of each device, in bytes, as
            the pass first reads it (:func:`_pinned_budget`). A copy by
            ``dataclasses.replace`` shares it.
    """

    n_context: int
    n_queries: int
    n_points: int | None
    budgets: dict[str, int] = dataclasses.field(
        default_factory=dict, compare=False
    )


# The differentiable pass of Causilo that runs in this context, or None
# outside one: a context variable, so that a pass in another thread or task
# changes nothing in this one.
_GRAPH_PASS: contextvars.ContextVar[_GraphPass | None] = contextvars.ContextVar(
    "lazy_causilo_graph_pass", default=None
)

# Held while the hooks of :func:`_install_graph_hooks` are installed, so that
# two threads do not wrap upstream's functions twice.
_HOOKS_LOCK = threading.Lock()


@contextlib.contextmanager
def _graph_pass(graph: _GraphPass) -> Iterator[None]:
    """Runs Causilo's network on the graph inside the block.

    Args:
        graph: The pass.

    Yields:
        Nothing.
    """
    _install_graph_hooks()
    token = _GRAPH_PASS.set(graph)
    try:
        yield
    finally:
        _GRAPH_PASS.reset(token)


def _install_graph_hooks() -> None:
    """Wraps five of upstream's functions, once per process.

    Upstream 1.5 runs each stage of the network through ``run_inference``
    of its module ``execution.chunks``, under ``torch.no_grad()``; it
    streams the layers of a cache held on the host through two reused
    device buffers where ``streamable_layers`` of that module says so; and
    it ranks each cell through ``ecdf_ranks`` of its module
    ``nn.embeddings``. Both versions chunk each stage by
    ``execution_budget`` of their module ``execution.chunks``, from the
    free memory. The wrappers (:func:`_graph_inference`,
    :func:`_pinned_budget`, :func:`_unstreamed`, :func:`_ranked`) change
    nothing outside :func:`_graph_pass`, so every prediction runs as
    upstream's.
    """
    from causilo.v1_0.execution import chunks as chunks10  # noqa: PLC0415
    from causilo.v1_5.execution import chunks  # noqa: PLC0415
    from causilo.v1_5.nn import embeddings  # noqa: PLC0415

    with _HOOKS_LOCK:
        if getattr(chunks.run_inference, "func", None) is not _graph_inference:
            chunks.run_inference = functools.partial(
                _graph_inference, chunks.run_inference
            )
        if getattr(chunks.streamable_layers, "func", None) is not _unstreamed:
            chunks.streamable_layers = functools.partial(
                _unstreamed, chunks.streamable_layers
            )
        for module in (chunks, chunks10):
            budget = module.execution_budget
            if getattr(budget, "func", None) is not _pinned_budget:
                module.execution_budget = functools.partial(
                    _pinned_budget, budget
                )
        if getattr(embeddings.ecdf_ranks, "func", None) is not _ranked:
            embeddings.ecdf_ranks = functools.partial(
                _ranked, embeddings.ecdf_ranks
            )


def _pinned_budget(upstream: Callable[..., Any], device: Any) -> int:
    """Upstream's ``execution_budget``, read once per device in a pass.

    Inside :func:`_graph_pass`, the first reading of a device's budget is
    kept on the pass and returned again, so that the backward pass, which
    runs each batch of members again (:func:`_forward_v1_0`,
    :func:`_forward_v1_5`), chunks every stage as the forward pass did, and
    so builds the same graph.

    Args:
        upstream: Upstream's ``execution_budget``.
        device: The ``torch.device``.

    Returns:
        The budget in bytes.
    """
    graph = _GRAPH_PASS.get()
    if graph is None:
        return int(upstream(device))
    key = str(device)
    if key not in graph.budgets:
        graph.budgets[key] = int(upstream(device))
    return graph.budgets[key]


def _unstreamed(upstream: Callable[..., Any], *args: Any) -> bool:
    """Upstream's ``streamable_layers``, False in a pass on the graph.

    Upstream streams the layers of a cache on the host through two device
    buffers that each layer overwrites, so the attention would read on the
    backward pass what a later layer wrote. The pass keeps its caches on
    the device, which upstream does not stream either; this holds that
    choice whatever the cache.

    Args:
        upstream: Upstream's ``streamable_layers``.
        *args: Its arguments.

    Returns:
        Whether to stream: upstream's answer outside :func:`_graph_pass`,
        and False inside it.
    """
    if _GRAPH_PASS.get() is not None:
        return False
    return bool(upstream(*args))


def _graph_inference(
    upstream: Callable[..., Any],
    device: Any,
    forward: Callable[..., Any],
    *args: Any,
    stage: Any,
) -> Any:
    """Upstream's ``run_inference``, with autograd on in a pass on the graph.

    Inside :func:`_graph_pass`, the stage runs in upstream's precision but
    with autograd as it was outside upstream's ``torch.no_grad()``.

    Args:
        upstream: Upstream's ``run_inference``.
        device: The stage's ``torch.device``.
        forward: The stage.
        *args: Its inputs.
        stage: Upstream's name of the stage, which sets its precision.

    Returns:
        The stage's output.
    """
    if _GRAPH_PASS.get() is None:
        return upstream(device, forward, *args, stage=stage)
    import torch  # noqa: PLC0415 - torch comes with the extra.

    grad = torch.is_grad_enabled()

    def on_graph(*inputs: Any) -> Any:
        """The stage, with autograd as the pass has it."""
        with torch.set_grad_enabled(grad):
            return forward(*inputs)

    return upstream(device, on_graph, *args, stage=stage)


def _ranked(upstream: Callable[..., Any], features: Any, context: Any) -> Any:
    """Upstream's ranks of every cell, the query rows' smoothed if asked.

    Upstream's rank of a present value is its midrank among its column's
    present context values, (the rows below it plus half the rows equal to
    it) over the present rows, so 0 below the context's range and 1 above
    it: the exact count that ``_differentiable.soft_rank_offsets`` assumes.
    Upstream sorts a missing context value last, as +inf; here that padding
    repeats the column's largest present value, an edge of no weight, so
    the offsets see the present values only. The smoothed rank adds the
    offsets over the present rows, held in [0, 1] against rounding. A
    missing query value, and every value of a column with no present
    context value, keeps upstream's rank, ``NaN``. Upstream's ranks carry no
    gradient; the offsets carry one to the present query cells, and none to
    the context or to a missing cell.

    Args:
        upstream: Upstream's ``ecdf_ranks``.
        features: The cells of some columns, a float32 torch tensor of
            shape (..., n_rows, 1): the context rows first, then the
            query rows; or, against a cached context, the query rows
            alone. ``NaN`` where a value is missing.
        context: Each column's context values, sorted, +inf where a value
            is missing, shape (..., n_context, 1).

    Returns:
        The ranks in [0, 1], ``NaN`` where upstream's are, of the shape of
        ``features``.

    Raises:
        RuntimeError: If the rows are not the pass's context and queries.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    ranks = upstream(features, context)
    graph = _GRAPH_PASS.get()
    if graph is None or graph.n_points is None:
        return ranks
    first_query = features.shape[-2] - graph.n_queries
    if (
        first_query not in (0, graph.n_context)
        or context.shape[-2] != graph.n_context
    ):
        raise RuntimeError(
            f"Causilo ranked {features.shape[-2]} rows against "
            f"{context.shape[-2]}, not the {graph.n_queries} queries of the "
            f"pass against its {graph.n_context} context rows"
        )
    # Each column's sorted context, shape (..., 1, n_context), and the count
    # of its present values, shape (..., 1, 1), as upstream counts them.
    padded = context.transpose(-2, -1).contiguous()
    count = torch.searchsorted(
        padded, torch.full_like(padded[..., :1], torch.inf)
    )
    largest = padded.gather(-1, (count - 1).clamp(min=0))
    edges = torch.where(
        padded.isfinite(),
        padded,
        torch.where(count > 0, largest, 0.0),
    )
    values = features[..., first_query:, :].transpose(-2, -1)
    offsets = _differentiable.soft_rank_offsets(
        torch.where(values.isfinite(), values, 0.0),
        edges,
        torch.searchsorted(padded, edges).to(edges.dtype),
        torch.searchsorted(padded, edges, right=True).to(edges.dtype),
        graph.n_points,
    )
    exact = ranks[..., first_query:, :]
    soft = exact + offsets.transpose(-2, -1) / count.clamp(min=1)
    soft = torch.where(exact.isnan(), exact, soft.clamp(0.0, 1.0))
    return torch.cat([ranks[..., :first_query, :], soft], -2)


def _members_run(regressor: Any) -> int:
    """How many members a fitted ``CausiloRegressor`` runs.

    Read from upstream's fitted state: 1.5's plan of sign flips, or 1.0's
    list of members.
    """
    dataset = _dataset(regressor)
    plan = getattr(dataset, "ensemble", None)
    if plan is not None:
        return len(plan.feature_signs)
    return len(dataset.members)


def _disable_class_shuffles(
    engine: Any, release: str, *, kv_cache: bool
) -> None:
    """Replaces each member's class permutation with the identity order.

    Used when ``class_shuffle=False``, then builds the key/value cache when
    requested so cached targets match the unshuffled class ordering.
    """
    state = engine.state
    if (
        state is None
        or not dataclasses.is_dataclass(state)
        or isinstance(state, type)
    ):
        return
    fit_state: Any = state
    if release == "1.5":
        ensemble = fit_state.dataset.ensemble
        perms = ensemble.class_permutations
        dataset = fit_state.dataset
        if perms is not None:
            identity = np.broadcast_to(
                np.arange(perms.shape[1], dtype=perms.dtype), perms.shape
            ).copy()
            dataset = dataclasses.replace(
                dataset,
                ensemble=dataclasses.replace(
                    ensemble, class_permutations=identity
                ),
            )
        caches = fit_state.runner.build_cache(dataset) if kv_cache else None
        engine.state = dataclasses.replace(
            fit_state, dataset=dataset, caches=caches
        )
        return
    from causilo.v1_0.execution import runner as v1_0_runner  # noqa: PLC0415
    import torch  # noqa: PLC0415 - torch comes with the extra.

    members = tuple(
        dataclasses.replace(
            member,
            class_order=(
                None
                if member.class_order is None
                else tuple(range(len(member.class_order)))
            ),
        )
        for member in fit_state.dataset.members
    )
    dataset = dataclasses.replace(fit_state.dataset, members=members)
    code_datasets = (
        None
        if fit_state.code_datasets is None
        else tuple(
            dataclasses.replace(ds, members=members)
            for ds in fit_state.code_datasets
        )
    )
    caches = None
    code_caches = None
    if kv_cache:
        runner = v1_0_runner.ModelRunner(engine.model)
        weights = engine._frequency_weights(dataset)  # noqa: SLF001
        with torch.inference_mode():
            if code_datasets is None:
                caches = engine._build_caches(  # noqa: SLF001
                    runner, dataset, weights=weights
                )
            else:
                code_caches = tuple(
                    engine._build_caches(  # noqa: SLF001
                        runner, ds, weights=weights
                    )
                    for ds in code_datasets
                )
    engine.state = dataclasses.replace(
        fit_state,
        dataset=dataset,
        caches=caches,
        code_datasets=code_datasets,
        code_caches=code_caches,
    )


def _load_network(
    path: pathlib.Path,
    model_version: str,
    device: str,
    bf16_output: bool,
    *,
    task: str = "regression",
) -> Any:
    """Builds a release's regression or classification network.

    Upstream's own loader, which checks the config against the weights, on
    the pinned snapshot rather than upstream's download.

    Args:
        path: The snapshot's head directory, holding ``config.json`` and
            ``model.safetensors``.
        model_version: ``"1.0"`` or ``"1.5"``.
        device: Where the weights go.
        bf16_output: Whether 1.5's feed-forward layers keep a bfloat16 copy
            of their output projections, as upstream places them on a GPU
            with native bfloat16.
        task: ``"regression"`` or ``"classification"``.

    Returns:
        The network, in evaluation mode, on ``device``.
    """
    from causilo import model_selection  # noqa: PLC0415 - optional extra.
    import torch  # noqa: PLC0415 - torch comes with the extra.

    checkpoint = model_selection.read_local_checkpoint(path)
    target = torch.device(_device.indexed(device))
    if model_version == "1.0":
        from causilo.v1_0 import checkpoints  # noqa: PLC0415 - optional.

        return checkpoints.load_checkpoint(checkpoint).to(target)
    from causilo.v1_5 import checkpoints as checkpoints15  # noqa: PLC0415
    from causilo.v1_5.execution import precision  # noqa: PLC0415

    network = checkpoints15.load_checkpoint(checkpoint, task)
    return precision.place_model(
        network, target, bf16_output_projection=bf16_output
    )
