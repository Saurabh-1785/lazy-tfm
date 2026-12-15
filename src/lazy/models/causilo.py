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

Both versions have a differentiable forward pass under an explicit
``transforms`` (:meth:`CausiloQuantile._forward_group`), which runs
upstream's network on the standardized view that it computes on the graph.
Causilo 1.5's network runs each stage under ``torch.no_grad()`` and ranks
each cell among its column's context values. The pass wraps upstream's
functions for both once per process (:func:`_install_graph_hooks`); the
wrappers keep autograd on, and smooth the ranks of the queries if asked,
inside the pass only, so every prediction runs as upstream's. The pass
reads a missing value as ``predict`` does, with a gradient of 0 in it.
Causilo's own recipe has no pass yet.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import contextvars
import dataclasses
import functools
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
from lazy.models import _locks
from lazy.models import _members
from lazy.models import _progress
from lazy.models import _quantile_head

__all__ = ["CausiloQuantile"]

_N_QUANTILES = 999
"""The quantiles upstream's regression head returns per row, at the levels 0.001
to 0.999 (``outputs`` in both checkpoints' config.json).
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

    def _device_problem(self, device: str) -> str | None:
        if device.startswith("cuda") and not self.mixed_precision:
            return (
                "upstream runs every CUDA forward pass under float16 "
                "autocast, so mixed_precision=False cannot be honoured"
            )
        return None

    def _after_fit(self) -> None:
        self.n_quantiles_ = _N_QUANTILES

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

    def _fit_regressor(self, handle: _CausiloGroup) -> None:
        """Fits a group's ``CausiloRegressor`` on the shared network.

        The regressor's engine is made before its fit and handed the
        network, and upstream's fit then reuses that engine. Every argument
        is lazy's or pinned (:data:`_RECIPES`).

        Args:
            handle: The group, with its context; its regressor and the
                members upstream ran are set here.
        """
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
        network = self._network()
        engine = causilo.estimators.engine_for_fit(regressor, "regression")
        engine.model = network
        if recipe["regressor"]["model_version"] == "1.5":
            # 1.5 keeps a network per device and loads any it lacks.
            engine._model_replicas[engine.device] = network  # noqa: SLF001
        X, y = handle.context
        # Upstream sizes its query chunks by a CUDA device's free memory at
        # each call, so calls on one network take turns; on any device, for
        # simplicity.
        with _locks.network_lock(network):
            regressor.fit(_table(X, handle.categorical), y)
        handle.regressor = regressor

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

    def _forward_group(
        self,
        handle: _CausiloGroup,
        X: Any,
        y: _typing.FloatArray,
        query: Any,
        group: _members.MemberGroup,
    ) -> _differentiable.TorchQuantiles:
        """Causilo's one member, on the graph; see the base class.

        The member's view of the columns is computed from the context on
        the graph (:func:`_forward_v1_0`, :func:`_forward_v1_5`), so the
        gradients reach both tables, and the targets are standardized in
        float64, as upstream's are. The network runs as upstream's
        ``predict`` runs it, with upstream's own runner, frozen; its
        quantiles are sorted and turned back into the target's units in
        float64.
        """
        del group  # Unused: the regressor holds the member's columns.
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
        release = self._pinned_recipe(self.version)["regressor"]
        forward = (
            _forward_v1_0
            if release["model_version"] == "1.0"
            else _forward_v1_5
        )
        n_points = _differentiable.rank_smoothing()
        with _locks.network_lock(network):
            out = forward(
                network,
                _dataset(handle.regressor),
                (X, query, targets),
                cached=self._caches_context(X),
                n_points=n_points if self._ranks_queries() else None,
            )
        quantiles = out.sort(dim=-1).values.cpu().double() * float(
            scaler.scale_[0]
        ) + float(scaler.mean_[0])
        return _differentiable.TorchQuantiles(
            _quantile_head.quantile_levels(self.n_quantiles_), quantiles
        )

    def _network_loader(self) -> tuple[str, Callable[..., Any]]:
        """The network's precision and loader; see :meth:`_network`.

        The weights are float32: upstream autocasts on CUDA and casts
        nothing but 1.5's output projections.
        """
        return "float32", _load_network

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> Any:
        """Builds the version's network on ``device_``; see :meth:`_network`."""
        return load(
            checkpoint / "regressor",
            self._pinned_recipe(self.version)["regressor"]["model_version"],
            self.device_,
            self._bf16_output_projection(),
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
        return {
            **super()._recipe(),
            "causilo": {
                **recipe["regressor"],
                **self._precision(),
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
        """Fits again each group's regressor that a pickle left out.

        The same context and seed give the same regressor as the fit, on
        this model's device.
        """
        for handle in self.handles_:
            if handle.regressor is None:
                self._fit_regressor(handle)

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
        regressor: The fitted ``causilo.CausiloRegressor``, or None in a
            pickle.
    """

    n_estimators: int
    seed: int
    context: tuple[_typing.FloatArray, _typing.FloatArray]
    categorical: npt.NDArray[np.bool_]
    regressor: Any = None

    def provenance(self) -> dict[str, Any]:
        """What ran, for ``provenance_``; only of a fitted group."""
        return {
            "random_state": self.seed,
            "n_estimators": self.n_estimators,
            "members_run": _members_run(self.regressor),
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


def _forward_v1_0(
    network: Any,
    dataset: Any,
    tables: tuple[Any, Any, Any],
    *,
    cached: bool,
    n_points: int | None,
) -> Any:
    """Causilo 1.0's member on the graph: its "none" view and its network.

    The columns upstream retained, in the member's order, get the view of
    :func:`_none_view`, and upstream's ``ModelRunner`` runs the network on
    them as its ``predict`` does.

    Args:
        network: Upstream's 1.0 network, frozen, on the device of the
            targets.
        dataset: The group's fitted ``PreparedDataset``.
        tables: A tuple (context, query, targets): the context features, a
            torch tensor of shape (n_rows, n_features); the query features,
            shape (n_queries, n_features); and the standardized targets, a
            float32 tensor of shape (1, n_rows).
        cached: Whether to encode the context once, without autograd.
        n_points: Unused: 1.0 ranks no query cell.

    Returns:
        The raw quantiles, unsorted, a float32 tensor of shape (n_queries,
        n_quantiles).
    """
    del n_points  # Unused: see above.
    from causilo.v1_0.execution import runner  # noqa: PLC0415
    import torch  # noqa: PLC0415 - torch comes with the extra.

    X, query, targets = tables
    # Under an explicit transforms upstream runs one member, its first.
    (member,) = dataset.members
    columns = torch.as_tensor(
        np.flatnonzero(dataset.encoder.retained)[
            np.asarray(member.feature_order)
        ]
    )
    # On the CPU for float64, which an Apple GPU lacks; upstream's
    # statistics are float64, and its tables float32.
    context, queries = (
        part.float().to(targets.device)
        for part in _none_view(
            X.cpu()[:, columns].double(), query.cpu()[:, columns].double()
        )
    )
    model = runner.ModelRunner(network)
    if cached:
        with torch.no_grad():
            cache = model.build_cache(context[None], targets)
        return model.predict_cached(queries[None], cache)[0]
    return model.predict(torch.cat([context, queries])[None], targets)[0]


def _forward_v1_5(
    network: Any,
    dataset: Any,
    tables: tuple[Any, Any, Any],
    *,
    cached: bool,
    n_points: int | None,
) -> Any:
    """Causilo 1.5's member on the graph: its identity view and its network.

    The columns get upstream's fitted order (:func:`_canonical`) and the
    identity view (:func:`_identity_view`), and upstream's ``ModelRunner``
    runs the network on them as its ``predict`` does on a CPU, through
    upstream's direct path; inside, :func:`_graph_pass` keeps autograd on
    and smooths the ranks of the query cells if asked. A constant context
    goes into upstream's cache without autograd, as at fit.

    Args:
        network: Upstream's 1.5 network, frozen, on the device of the
            targets.
        dataset: The group's fitted ``PreparedDataset``.
        tables: A tuple (context, query, targets), as
            :func:`_forward_v1_0` takes it.
        cached: Whether to encode the context once, without autograd.
        n_points: The ``n_points`` of the rank smoothing, or None for
            exact ranks.

    Returns:
        The raw quantiles, unsorted, a float32 tensor of shape (n_queries,
        n_quantiles).
    """
    from causilo.v1_5.execution import runner  # noqa: PLC0415
    import torch  # noqa: PLC0415 - torch comes with the extra.

    _check_identity_member(dataset)
    X, query, targets = tables
    # On the CPU for float64, as for 1.0.
    context, queries = (
        part.float().to(targets.device)
        for part in _identity_view(
            _canonical(X.cpu().double(), dataset.columns),
            _canonical(query.cpu().double(), dataset.columns),
        )
    )
    model = runner.ModelRunner(network, targets.device)
    graph = _GraphPass(len(context), len(queries), n_points)
    if cached:
        with torch.no_grad():
            cache = model.build_cache(context[None], targets, num_classes=0)
        with _graph_pass(graph):
            rows = model._encode_cached_rows(queries[None], cache)  # noqa: SLF001 - upstream's.
            out = model.prediction.predict_cached(
                rows, cache.prediction, num_classes=0
            )
    else:
        with _graph_pass(graph):
            out = model._predict_direct(  # noqa: SLF001 - upstream's.
                torch.cat([context, queries])[None],
                targets,
                num_classes=0,
                weights=None,
            )
    return out[0]


def _none_view(context: Any, query: Any) -> tuple[Any, Any]:
    """Causilo 1.0's ``"none"`` normalization of both tables, on the graph.

    As upstream's ``Normalizer`` fits it on the context and applies it: a
    missing value filled by its column's observed mean (0 for a column
    with none), each column standardized by the mean and population
    standard deviation of the filled context (1 where that deviation is
    within float64 rounding of 0), each tail beyond the bounds of
    :func:`_outlier_bounds` compressed by an arcsinh
    (:func:`_compressed`), and a missing value restored as ``NaN``, which
    the network embeds as missing. No ``NaN`` reaches the arithmetic, so a
    missing value's gradient is 0.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.

    Returns:
        A tuple (context, query), normalized, float64.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    filled, filled_query = _differentiable.mean_filled(context, query)
    center = filled.mean(dim=0)
    variance = (filled - center).square().mean(dim=0)
    spread = _arrays.deviation(variance, 0.0)
    tolerance = float(np.finfo(np.float64).eps) * center.abs().clamp(min=1.0)
    spread = torch.where(spread <= tolerance, 1.0, spread)
    scaled = (filled - center) / spread
    lower, upper = _outlier_bounds(scaled)
    query_scaled = (filled_query - center) / spread
    return (
        torch.where(
            context.isnan(), torch.nan, _compressed(scaled, lower, upper)
        ),
        torch.where(
            query.isnan(), torch.nan, _compressed(query_scaled, lower, upper)
        ),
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


def _check_identity_member(dataset: Any) -> None:
    """Checks that upstream fitted one member: the identity view, unflipped.

    An explicit ``transforms`` always fits that member, as upstream's
    first: view 0, no sign flip of a column or of the target, no trim.

    Args:
        dataset: A fitted Causilo 1.5 ``PreparedDataset``.

    Raises:
        RuntimeError: If upstream fitted another member, which the pass
            does not run.
    """
    plan = dataset.ensemble
    if (
        tuple(plan.feature_views) != (0,)
        or dataset.view_count != 1
        or plan.trim_count
        or not (plan.feature_signs == 1).all()
        or not (plan.target_signs == 1).all()
    ):
        raise RuntimeError(
            "Causilo 1.5 fitted other members than its identity view "
            "without sign flips; the pass runs that member only"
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


def _identity_view(context: Any, query: Any) -> tuple[Any, Any]:
    """Causilo 1.5's identity view of both tables, on the graph.

    As upstream's ``FeatureViews`` fits its view 0 on the context and
    applies it: each column standardized by the mean and the population
    standard deviation of its present context values, plus 1e-6; each
    tail beyond the bounds of :func:`_outlier_bounds_v1_5` compressed by an
    arcsinh (:func:`_compressed`); and a missing value kept as ``NaN``,
    with a gradient of 0. Upstream computes the view of a query value too
    large to standardize in float64 (beyond about 1e308 in magnitude) from
    its logarithm; this does not, as lazy refuses an infinite feature.

    Args:
        context: Context features, a float64 torch tensor of shape
            (n_rows, n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.

    Returns:
        A tuple (context, query), normalized, float64.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    present, count, center = _differentiable.observed_mean(context)
    deviation = torch.where(present, context - center, 0.0)
    variance = deviation.square().sum(dim=0) / count.clamp(min=1)
    scale = _arrays.deviation(variance, 0.0) + 1e-6
    scaled = deviation / scale
    lower, upper = _outlier_bounds_v1_5(scaled, present)
    query_present = ~query.isnan()
    query_scaled = torch.where(query_present, query - center, 0.0) / scale
    return (
        torch.where(present, _compressed(scaled, lower, upper), torch.nan),
        torch.where(
            query_present,
            _compressed(query_scaled, lower, upper),
            torch.nan,
        ),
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
    """A differentiable pass of Causilo 1.5's network.

    Attributes:
        n_context: Its context rows.
        n_queries: Its query rows.
        n_points: The ``n_points`` of its rank smoothing
            (:func:`lazy.models._differentiable.smoothed_ranks`), or None
            for exact ranks.
    """

    n_context: int
    n_queries: int
    n_points: int | None


# The differentiable pass of Causilo 1.5 that runs in this context, or None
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
    """Runs Causilo 1.5's network on the graph inside the block.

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
    """Wraps two of upstream's 1.5 functions, once per process.

    Upstream runs each stage of the network through ``run_inference`` of
    its module ``execution.chunks``, under ``torch.no_grad()``, and ranks
    each cell through ``ecdf_ranks`` of its module ``nn.embeddings``. The
    wrappers (:func:`_graph_inference`, :func:`_ranked`) change nothing
    outside :func:`_graph_pass`, so every prediction runs as upstream's.
    """
    from causilo.v1_5.execution import chunks  # noqa: PLC0415
    from causilo.v1_5.nn import embeddings  # noqa: PLC0415

    with _HOOKS_LOCK:
        if getattr(chunks.run_inference, "func", None) is not _graph_inference:
            chunks.run_inference = functools.partial(
                _graph_inference, chunks.run_inference
            )
        if getattr(embeddings.ecdf_ranks, "func", None) is not _ranked:
            embeddings.ecdf_ranks = functools.partial(
                _ranked, embeddings.ecdf_ranks
            )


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


def _load_network(
    path: pathlib.Path, model_version: str, device: str, bf16_output: bool
) -> Any:
    """Builds a release's regression network from the pinned files.

    Upstream's own loader, which checks the config against the weights, on
    the pinned snapshot rather than upstream's download.

    Args:
        path: The snapshot's ``regressor`` directory, holding
            ``config.json`` and ``model.safetensors``.
        model_version: ``"1.0"`` or ``"1.5"``.
        device: Where the weights go.
        bf16_output: Whether 1.5's feed-forward layers keep a bfloat16 copy
            of their output projections, as upstream places them on a GPU
            with native bfloat16.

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

    network = checkpoints15.load_checkpoint(checkpoint, "regression")
    return precision.place_model(
        network, target, bf16_output_projection=bf16_output
    )
