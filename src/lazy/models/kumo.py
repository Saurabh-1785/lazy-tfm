# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Target distributions from NVIDIA Kumo Tabular's quantile regression head.

Kumo Tabular (NVIDIA 2026) is an in-context tabular foundation model whose
regressor predicts 999 quantiles of the target per query row, at the levels
0.001 to 0.999. It ships in three sizes, which are this backend's versions
(:data:`SIZES`), in NVIDIA's ``structured-data-models`` package (imported as
``sdm``), which the ``kumo`` extra installs. :class:`KumoQuantile` returns the
quantiles as a :class:`~lazy.distributions.QuantileDistribution`.

Upstream runs every member through a *recipe* of preprocessing steps, which
is written out here (:func:`_recipe`, :data:`AUTO_TRANSFORMS`,
:data:`AUTO_OUTLIER_THRESHOLD`, :data:`AUTO_TRIM_FRACTION`,
:data:`_PINNED_RECIPE`) rather than taken from the installed package, so that
an upgrade of it cannot change what ``"auto"`` runs. The uniform features map
onto the recipe: ``transforms="auto"`` cycles the members through upstream's
four transforms, ``feature_shuffle`` is its Latin-square column shuffle,
``outlier_threshold`` its two-pass soft clip, ``kv_cache`` its fitted context
cache and ``mixed_precision`` the float16 autocast NVIDIA runs it in. Of the
uniform transforms only ``none`` is upstream's own; lazy applies the others.
Under ``"auto"`` the members' quantiles combine as upstream combines them,
by a mean that drops the highest and lowest fifth at every level, taken here
over every member of the ensemble
(``member_combination="quantile_trimmed_average"``), so that bagged members,
which run one at a time, combine the same way. The trim belongs to the recipe
as the clip does, so under an explicit ``transforms`` it is dropped with it,
and the quantiles are a plain mean over every member.

What upstream always does to the features, under any ``transforms``: columns
constant in the context are dropped, every column is z-scored on the context
and clipped at 100 standard deviations, each member flips the sign of a
random half of the numerical columns, and at most 500 columns are kept. The
target is z-scored and its sign flipped at random per member, and the answers
are mapped back. The random sign flips of the columns and of the target are
part of how the network is run rather than of the recipe, so they stay under
an explicit ``transforms``. A fit draws them and the column shuffles on a CPU
generator and moves them to the device (:mod:`lazy.models._kumo_draws`), so
they are the same on every device. Kumo has no imputation step: missing
values reach the network, which embeds them itself.

The categorical columns (``categorical_features``) reach upstream as a user's
own categorical columns do, and take its categorical route: their categories
are ordered by value, which for lazy's codes is the order of
``categories_``; a column of more than 50 categories in the context gains a
numerical column of the log count of each row's category there; and the
codes, -1 for a missing or unseen category, are placed after the numerical
columns and go through the numerical pipeline, without the sign flips. The
network is told which columns they are, and embeds them as categories.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import copy
import dataclasses
import functools
import pathlib
import platform
import re
import types
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

from lazy import _typing
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _differentiable
from lazy.models import _ensemble
from lazy.models import _kumo_draws
from lazy.models import _locks
from lazy.models import _members
from lazy.models import _progress
from lazy.models import _quantile_head
from lazy.models import _transforms

__all__ = [
    "AUTO_FEAT_SHUFFLE_METHOD",
    "AUTO_OUTLIER_THRESHOLD",
    "AUTO_TRANSFORMS",
    "AUTO_TRIM_FRACTION",
    "REPOSITORY_COMMIT",
    "SIZES",
    "KumoQuantile",
]

REPOSITORY_COMMIT = "c4e648505c09bbd54768618223b0b8f91b296313"
"""The structured-data-models commit LAZY's recipe was read from and tested on.
"""

_VALIDATED_RELEASE = "structured-data-models==0.3.0"
"""The oldest structured-data-models release Kumo Tabular runs on."""

_MPS_MACOS = (26, 6, 2)
"""The oldest macOS on which Kumo Tabular runs on MPS. Upstream's network
writes matrix products into strided views, which MPS gets wrong on older
macOS; the hardware guide gives the measurements.
"""

SIZES: dict[str, str] = {
    "v1-large": "large",
    "v1-medium": "medium",
    "v1-small": "small",
}
"""The model size each version loads; the sizes share one recipe."""

# Kumo Tabular's own recipe, ``transforms="auto"``, written out here so that
# the installed upstream version cannot change it: the regression branch of
# sdm.models.kumo.tabular.recipe.default_recipe at REPOSITORY_COMMIT.

AUTO_TRANSFORMS: tuple[str, ...] = (
    "identity",
    "power",
    "robust",
    "rank_gaussian",
)
"""The transforms members cycle through under ``transforms="auto"``, by
upstream's position in the ensemble: none, a Yeo-Johnson power transform, a
robust scaling with a soft clip at 3, and a Gaussian rank transform.
"""

AUTO_FEAT_SHUFFLE_METHOD = "latin"
"""How members' columns are permuted when ``feature_shuffle=True``."""

AUTO_OUTLIER_THRESHOLD = 4.0
"""The two-pass soft outlier clip of the recipe, in standard deviations."""

AUTO_TRIM_FRACTION = 0.2
"""The fraction of members dropped from each tail of every quantile; an explicit
``transforms`` drops none.
"""

_PINNED_RECIPE: dict[str, Any] = {
    # Standardize's floor on the standard deviation.
    "standardize_eps": 1e-6,
    # The hard clip after z-scoring, in standard deviations.
    "z_clip": 100.0,
    "robust_soft_clip": 3.0,
    "rank_gaussian_knots": 8192,
    # FlipSign's probability of negating a column, or the target.
    "flip_probability": 0.5,
    "max_columns": 500,
    # AlignCategories: the order of a categorical column's categories, and
    # the count below which a category of the context is dropped.
    "category_order": "value",
    "category_min_frequency": 1,
    # AddCategoryCounts adds a count column to a column of more categories.
    "count_min_cardinality": 50,
    # Members per forward pass: upstream's default, one at a time.
    "estimator_batch_size": 1,
    # The precision NVIDIA's benchmarks and model card run on a GPU.
    "autocast_dtype": "float16",
}
"""The rest of the recipe, and how upstream is run, pinned. ``max_columns``,
``z_clip``, ``flip_probability`` and the categorical settings act under any
``transforms``; ``robust_soft_clip`` and ``rank_gaussian_knots`` belong to the
auto transforms.
"""

_N_QUANTILES = 999
"""The quantiles upstream's regression head returns per row, at the levels 0.001
to 0.999 (``num_quantiles`` of sdm.models.KumoTabular at REPOSITORY_COMMIT, the
same for every size).
"""

# Features in float64 and targets in float32, as upstream is handed them.
_Array: TypeAlias = npt.NDArray[np.floating[Any]]

_RECIPES: dict[str, dict[str, Any]] = {
    version: {
        "size": size,
        "transforms": AUTO_TRANSFORMS,
        "feat_shuffle_method": AUTO_FEAT_SHUFFLE_METHOD,
        "outlier_threshold": AUTO_OUTLIER_THRESHOLD,
        "trim_fraction": AUTO_TRIM_FRACTION,
        **_PINNED_RECIPE,
    }
    for version, size in SIZES.items()
}
"""The recipe above, by the versions it was read from upstream for."""


class KumoQuantile(
    _quantile_head.QuantileHead, _ensemble.ContextEnsembleEstimator
):
    """Target distributions from the quantiles Kumo Tabular predicts.

    The parameters every backend shares mean what :doc:`/guide/interface`
    states; each entry below adds only what differs on Kumo Tabular.

    Args:
        version: Which size to load: ``"v1-large"`` (216 million
            parameters), ``"v1-medium"`` (62 million) or ``"v1-small"`` (28
            million).
        n_estimators: Ensemble members. NVIDIA's benchmarks run 8 with the
            small and medium sizes and 16 with the large one.
        transforms: Per-member feature transforms. ``"auto"`` is Kumo's own
            recipe, cycling none, a power transform, a robust scaling and a
            Gaussian rank transform, with the 4-sigma clip. Only ``none`` is
            Kumo's own; lazy applies every other name, and Kumo then runs
            with no transform of its own. An explicit ``transforms`` also
            drops the recipe's 20% trim, so the members' quantiles are a
            plain mean; the random sign flips of the columns and of the
            target stay under any ``transforms``.
        feature_shuffle: Upstream's Latin-square shuffle. A member that
            runs on its own, bagged or with a subset of the columns
            (``max_features``), has its columns permuted by lazy instead.
        bag_size: Context rows per member. Scaffolded: each bag runs as an
            ensemble of one, with its preprocessing and target
            standardization fitted on the bag.
        kv_cache: Fit upstream's context cache (``fit`` then ``predict``);
            False runs the whole forward pass, recipe included, for every
            chunk. On a CPU the two agree to float rounding. Unless
            ``False``, the gradient methods of :func:`lazy.interp.explain`
            and an adapter's training also read a constant context from
            upstream's cache.
        y_grid: Default output grid; the native grid has 1,000 equal bins
            across the training targets' range, extended by a quarter of
            that range on each side. Tabulating a row that puts more than 1%
            of its probability outside the native grid warns.
        device: Where to run. MPS has no float64, so on MPS the features
            reach upstream in float32 and its recipe runs in float32, as
            upstream's own ``Cast`` does there; elsewhere it runs in
            float64. Before macOS 26.6.2, whose MPS can get upstream's
            network wrong, ``"auto"`` runs it on the CPU with a warning and
            ``"mps"`` raises ValueError.
        random_state: The ensemble's seed. A group of members runs on a
            CPU ``torch.Generator`` seeded by its first member,
            ``SeedSequence([random_state, i])``, which draws the members'
            column shuffles and sign flips, so a fit draws them the same on
            every device. A model saved before lazy 0.6 draws them on the
            device it runs on.
        chunk_size: Query rows per forward pass. The batch shape can change
            the kernels: on a CPU, a one-row chunk differs by a few parts in
            a million of the quantiles' spread.
        softmax_temperature: Only ``"auto"``: the quantile head has no
            softmax, so any other value raises ValueError. Recorded in
            ``provenance_`` as None.
        mixed_precision: On CUDA, upstream under float16 autocast, as NVIDIA
            does.
        outlier_threshold: Upstream's two-pass soft clip of each member's
            transformed columns. ``"auto"`` is 4.0 under
            ``transforms="auto"``.
        progress: A progress bar over the query rows.
        verbose: Print log messages to stdout.

    Attributes:
        grid_: The resolved default output grid.
        native_grid_: The native grid, histogram-normalized: 1,500 bins over
            the training targets' range (all of them, bagged or not) padded
            by a quarter of it on each side; for a constant target, the
            three bins that ``ContextEnsembleEstimator`` gives it.
        checkpoint_: The pinned checkpoint file, a :class:`pathlib.Path`.
        provenance_: Which weights, code and ensemble answered, as a dict.
        handles_: Per member group, its fitted context.
        trim_fraction_: The fraction of members dropped from each tail of
            every quantile: 0.2 under ``transforms="auto"``, 0 under an
            explicit ``transforms``.
        n_quantiles_: How many quantiles the backbone returns per row.
        n_context_: Context rows ``fit`` was given.

    Examples:
        >>> est = KumoQuantile(version="v1-small", n_estimators=16)
        >>> est.version, est.n_estimators
        ('v1-small', 16)
    """

    backend = "kumo"
    display_name = "Kumo Tabular"
    method_note = (
        "Quantiles of Kumo Tabular's regression head, trimmed across members."
    )
    extra = "kumo"
    upstream_package = "sdm"
    native_output = "quantiles"
    # The network fills NaN itself; the pass standardizes around it.
    differentiable_missing = True
    # Kumo's power, robust and rank transforms are fitted on z-scored and
    # clipped columns and are not the uniform transforms of those names;
    # lazy applies those names itself.
    native_transforms = {"none": "identity"}
    auto_tokens = AUTO_TRANSFORMS
    supports_native_bagging = False
    member_combination = "quantile_trimmed_average"
    kv_cache_modes = (True, False)
    has_softmax = False
    native_outlier_clipping = True
    native_categorical = True
    # NVIDIA's training stopped at tables of 60,000 rows; unlike LimiX's
    # limit, it is not where the model was seen to degrade.
    recommended_max_context = 60_000
    context_limit_note = (
        "was pretrained on tables of up to {limit:,} rows, beyond which its "
        "accuracy has not been measured"
    )
    # On a 4-core x86 CPU the cached and uncached densities on the DC1 grid
    # differ by up to 2.2e-4 of a density, and 1.2e-4 of the peak.
    kv_cache_rtol = 1e-3
    cpu_friendly_versions = ("v1-small",)
    recipes = _RECIPES
    outlier_threshold_key = "outlier_threshold"

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        version: str = "v1-large",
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

    def _import_backend(self) -> types.ModuleType:
        # Another package installs as sdm too, so the import alone proves
        # nothing.
        sdm = super()._import_backend()
        if not hasattr(getattr(sdm, "models", None), "KumoTabular"):
            raise ImportError(
                f"{type(self).__name__} needs NVIDIA's structured-data-models, "
                f"but the 'sdm' installed at {getattr(sdm, '__file__', '?')} "
                "has no models.KumoTabular; uninstall the package that "
                "provides it, then pip install 'lazy-tfm[kumo]'"
            )
        oldest = _VALIDATED_RELEASE.partition("==")[2]
        installed = _minor(sdm.__version__)
        if installed and installed < _minor(oldest):
            raise ImportError(
                f"{type(self).__name__} needs structured-data-models {oldest} "
                f"or later, but {sdm.__version__} is installed; the seldon "
                "extra installs that release, and conflicts with the kumo "
                "extra, so pip install 'lazy-tfm[kumo]' in another environment"
            )
        return sdm

    def _check_backend_params(self) -> None:
        # The trim is part of Kumo's recipe, so it follows transforms as
        # outlier_threshold="auto" does: an explicit recipe drops it.
        self.trim_fraction_ = (
            float(self._pinned_recipe(self.version)["trim_fraction"])
            if _transforms.parse(self.transforms) is None
            else 0.0
        )

    def _member_trim_fraction(self) -> float:
        return self.trim_fraction_

    def _device_problem(self, device: str) -> str | None:
        if device != "mps":
            return None
        version = _macos_version()
        if version >= _MPS_MACOS:
            return None
        read = ".".join(map(str, version)) or "no version"
        return (
            f"MPS before macOS {'.'.join(map(str, _MPS_MACOS))} can write "
            "wrong matrix products into strided views, which upstream's "
            "network uses, so its predictions would be wrong (this Python "
            f"reads {read} from platform.mac_ver())"
        )

    def _after_fit(self) -> None:
        self.n_quantiles_ = _N_QUANTILES

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> _KumoGroup:
        # Each group is standardized on its own rows, a bagged member on its
        # bag.
        target, offset, scale = _scaled_target(y)
        tokens = _group_tokens(group)
        categorical = self._categorical_columns(group)
        handle = _KumoGroup(
            n_members=group.n_members,
            seed=group.seed,
            recipe=self._upstream_recipe(group),
            # Upstream's round robin: member k runs token k % len(tokens).
            transforms=tuple(
                tokens[k % len(tokens)] for k in range(group.n_members)
            ),
            feat_shuffle_method=(
                AUTO_FEAT_SHUFFLE_METHOD if group.feature_shuffle else "none"
            ),
            offset=offset,
            scale=scale,
            cpu_draws=True,
            categorical=categorical if categorical.any() else None,
        )
        # The context is kept under either cache setting, so that a pickle,
        # which leaves the cache out, can record it again.
        handle.context = (X, target)
        if self.kv_cache:
            handle.cache = self._record(handle)
        return handle

    def _record(self, handle: _KumoGroup) -> Any:
        """Fits upstream on a group's context; returns its recorded cache.

        Args:
            handle: The group, with its context.

        Returns:
            Upstream's fitted context: its fitted recipe and the members'
            keys and values. The shared network is left holding none.

        Raises:
            RuntimeError: If the group kept no context, which _fit_group
                always sets.
        """
        network = self._network()
        with _lending(network), self._autocast():
            self._fit_context(network, handle, *self._context(handle))
            return network._cache  # noqa: SLF001 - upstream's cache.

    def _fit_context(
        self, network: Any, handle: _KumoGroup, x: Any, target: Any
    ) -> None:
        """Fits upstream's cache of a group's context on the lent network.

        Args:
            network: The shared network, lent by the caller (``_lending``).
            handle: The group.
            x: The context features, as :meth:`_features` gives them.
            target: The standardized targets, a column tensor.
        """
        network.fit(
            x=x,
            y=target,
            recipe=handle.recipe,
            num_estimators=handle.n_members,
            estimator_batch_size=_PINNED_RECIPE["estimator_batch_size"],
            generator=self._generator(handle),
        )

    def _predict_members(
        self, handle: _KumoGroup, X: _typing.FloatArray
    ) -> list[distributions.QuantileDistribution]:
        if self.kv_cache and handle.cache is None:
            # The lock is the estimator's, since a group compares by value
            # and so is not hashable.
            with _locks.network_lock(self):
                self._record_missing(handle)
        network = self._network()
        queries = self._features(X, handle.categorical)
        with self._autocast():
            if handle.cache is None:
                x, target = self._context(handle)
                out = network(
                    x_context=x,
                    y_context=target,
                    x_query=queries,
                    recipe=handle.recipe,
                    num_estimators=handle.n_members,
                    estimator_batch_size=_PINNED_RECIPE["estimator_batch_size"],
                    generator=self._generator(handle),
                )
            else:
                with _lending(network, handle.cache):
                    out = network.predict(queries)
        # Shape (n_members, n_queries, n_quantiles), each member's sorted.
        quantiles = out.numerical.cpu().double().numpy()
        if quantiles.shape[-1] != self.n_quantiles_:
            raise RuntimeError(
                f"{self.display_name} returned {quantiles.shape[-1]} "
                f"quantiles per row, not {self.n_quantiles_}"
            )
        levels = _quantile_head.quantile_levels(self.n_quantiles_)
        return [
            distributions.QuantileDistribution(
                levels, member * handle.scale + handle.offset
            )
            for member in quantiles
        ]

    def _predict_group(
        self, handle: _KumoGroup, X: _typing.FloatArray
    ) -> distributions.QuantileDistribution:
        return distributions.QuantileDistribution.trimmed_average(
            self._predict_members(handle, X), self._member_trim_fraction()
        )

    def _forward_members(
        self,
        handle: _KumoGroup,
        X: Any,
        y: _typing.FloatArray,
        query: Any,
        group: _members.MemberGroup,
    ) -> list[_differentiable.TorchQuantiles]:
        del group  # Unused: the handle holds the group's recipe.
        from sdm.processing import execution  # noqa: PLC0415 - optional.
        import torch  # noqa: PLC0415 - torch comes with the extra.

        # Upstream's recipe changes its tensors in place, which autograd
        # cannot follow: it is fitted here without gradients, for its draws,
        # and each member's features are made again in torch on the graph.
        # Upstream's own features only fill the members' containers.
        target, offset, scale = _scaled_target(y)
        recipe = execution.RecipeExecution(copy.deepcopy(handle.recipe))
        generator = self._generator(handle)
        with torch.no_grad():
            contexts = recipe.fit_transform(
                x=self._features(X.detach().cpu().numpy(), None),
                y=self._tensors(target)[0],
                related_tables=None,
                num_members=handle.n_members,
                generator=generator,
            )
            queries = recipe.transform(
                x=self._features(query.detach().cpu().numpy(), None),
                related_tables=None,
            )
        cached = self._caches_context(X)
        # On the CPU for float64, which an Apple GPU lacks.
        X, query = X.cpu().double(), query.cpu().double()
        features = [
            _member_features(recipe, k, X, query) for k in range(len(contexts))
        ]
        network = self._network()
        _differentiable.frozen(network)
        with _lending(network):
            if cached:
                # Upstream fits the context into its cache without autograd,
                # as predict does, and its predict reads lazy's features of
                # the queries, on the graph.
                with self._autocast():
                    self._fit_context(
                        network,
                        handle,
                        self._features(X.detach().numpy(), None),
                        self._tensors(target)[0],
                    )
                    quantiles = network.predict(
                        self._features(query.detach().numpy(), None),
                        callbacks=(
                            _graph_queries()(
                                [q.to(self.device_) for _, q in features]
                            ),
                        ),
                    ).numerical
            else:
                members = [
                    (
                        context._replace(
                            x=context.x.replace_blocks(
                                numerical=c.to(self.device_)
                            )
                        ),
                        member_query._replace(
                            x=member_query.x.replace_blocks(
                                numerical=q.to(self.device_)
                            )
                        ),
                    )
                    for context, member_query, (c, q) in zip(
                        contexts, queries, features, strict=True
                    )
                ]
                with self._autocast():
                    outs = network._forward_members(  # noqa: SLF001 - upstream's.
                        contexts=[context for context, _ in members],
                        queries=[member_query for _, member_query in members],
                        estimator_batch_size=_PINNED_RECIPE[
                            "estimator_batch_size"
                        ],
                        callbacks=(_keep_graph()(),),
                        generator=generator,
                    )
                # Upstream inverts the target and sorts the quantiles without
                # autocast, as its predict does.
                quantiles = recipe.transform_output(
                    list(recipe.inverse_transform_target(outs))
                ).numerical
        if quantiles.shape[-1] != self.n_quantiles_:
            raise RuntimeError(
                f"{self.display_name} returned {quantiles.shape[-1]} "
                f"quantiles per row, not {self.n_quantiles_}"
            )
        levels = _quantile_head.quantile_levels(self.n_quantiles_)
        return [
            _differentiable.TorchQuantiles(
                levels, member.cpu().double() * scale + offset
            )
            for member in quantiles
        ]

    def _upstream_recipe(self, group: _members.MemberGroup) -> Any:
        """The group's recipe, as upstream's preprocessing objects."""
        return _recipe(
            self._import_backend().processing,
            _group_tokens(group),
            feature_shuffle=group.feature_shuffle,
            outlier_threshold=self.outlier_threshold_,
        )

    def _network_loader(self) -> tuple[str, Callable[..., Any]]:
        """The network's precision and loader; see :meth:`_network`.

        Every fit with the same checkpoint and device runs on one network:
        the fitted context lives in each group's handle, which is handed to
        the network only for the duration of a prediction. The weights are
        float32 whatever ``mixed_precision`` says, which only autocasts.
        """
        return "float32", _load_network

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> Any:
        """Builds the version's network; see :meth:`_network`."""
        return load(
            self._import_backend(),
            checkpoint,
            SIZES[self.version],
            self.device_,
        )

    def _tensors(self, *arrays: _Array) -> tuple[Any, ...]:
        """Arrays as tensors on the device; a 1-D target becomes a column.

        Copied, since the arrays may be read-only views. MPS has no
        float64, so there the features go in float32, the precision
        upstream's ``Cast`` itself falls back to on MPS.
        """
        import torch  # noqa: PLC0415 - torch comes with the extra.

        dtype = torch.float32 if self.device_ == "mps" else None
        return tuple(
            torch.tensor(
                array if array.ndim == 2 else array[:, None],
                dtype=dtype,
                device=self.device_,
            )
            for array in arrays
        )

    def _features(
        self, X: _Array, categorical: npt.NDArray[np.bool_] | None
    ) -> Any:
        """Features as upstream reads them, with their categorical columns.

        Without categorical columns, the tensor of :meth:`_tensors`, which
        upstream reads as numerical. With them, an ``sdm.TableTensor`` whose
        categorical columns hold their codes, -1 for NaN, as categories
        valued by their codes, so that upstream's alignment by value keeps
        lazy's order. Each table names its own categories, so that a chunk
        of queries is read alone.

        Args:
            X: The features, shape (n_rows, n_columns).
            categorical: Which columns are categorical, shape (n_columns,),
                or None for none.

        Returns:
            A ``torch.Tensor`` or an ``sdm.TableTensor`` on the device.
        """
        if categorical is None:
            return self._tensors(X)[0]
        import torch  # noqa: PLC0415 - torch comes with the extra.

        sdm = self._import_backend()
        codes = np.nan_to_num(X[:, categorical], nan=-1).astype(np.int64)
        names = np.arange(X.shape[1]).astype(str)
        return sdm.TableTensor(
            columns={
                sdm.Stype.numerical: names[~categorical].tolist(),
                sdm.Stype.categorical: names[categorical].tolist(),
            },
            numerical=self._tensors(X[:, ~categorical])[0],
            categorical=sdm.CategoricalTensor(
                torch.tensor(codes, device=self.device_),
                categories=[
                    torch.arange(n, device=self.device_)
                    for n in codes.max(axis=0, initial=-1) + 1
                ],
            ),
        )

    def _context(self, handle: _KumoGroup) -> tuple[Any, Any]:
        """A group's context features and targets, as upstream reads them.

        Args:
            handle: The group, with its context.

        Returns:
            The features (:meth:`_features`) and the targets, a column.

        Raises:
            RuntimeError: If the group kept no context, which _fit_group
                always sets.
        """
        if handle.context is None:
            raise RuntimeError("the group kept no context to record from")
        X, target = handle.context
        return self._features(X, handle.categorical), self._tensors(target)[0]

    def _generator(self, handle: _KumoGroup) -> Any:
        """The ``torch.Generator`` that draws a group's recipe, seeded."""
        import torch  # noqa: PLC0415 - torch comes with the extra.

        device = "cpu" if handle.cpu_draws else self.device_
        return torch.Generator(device=device).manual_seed(handle.seed)

    def _autocast(self) -> contextlib.AbstractContextManager[Any]:
        """Upstream's float16 autocast under mixed precision, else nothing."""
        import torch  # noqa: PLC0415 - torch comes with the extra.

        dtype = getattr(torch, _PINNED_RECIPE["autocast_dtype"])
        return torch.amp.autocast(
            "cuda", dtype=dtype, enabled=self.mixed_precision_
        )

    def _autocast_dtype(self) -> str | None:
        """The autocast dtype in force, for ``provenance_``; None for none."""
        if not self.mixed_precision_:
            return None
        return str(_PINNED_RECIPE["autocast_dtype"])

    def _recipe(self) -> dict[str, Any]:
        return {
            **super()._recipe(),
            "kumo": {
                "size": SIZES[self.version],
                "outlier_threshold": self.outlier_threshold_,
                "autocast": self._autocast_dtype(),
                "trim_fraction": self._member_trim_fraction(),
                "groups": [handle.provenance() for handle in self.handles_],
            },
        }

    def _pickled_handle(self, handle: _KumoGroup) -> _KumoGroup:
        """A group without its cache, which can run to gigabytes."""
        return dataclasses.replace(handle, cache=None)

    def _rebuild_caches(self) -> None:
        """Records each group's missing cache again; see _record_missing."""
        for handle in self.handles_:
            self._record_missing(handle)

    def _record_missing(self, handle: _KumoGroup) -> None:
        """Records a group's cache if ``kv_cache`` is on and it has none.

        The same context and seed record the same cache as the fit. A group
        lacks it after unpickling, or after ``kv_cache`` was switched on
        since the fit. The caller holds the estimator's lock.

        Args:
            handle: The group, with its context.
        """
        if self.kv_cache and handle.cache is None:
            handle.cache = self._record(handle)

    def _relocated_provenance(self) -> dict[str, Any]:
        return {
            "kumo": {
                **self.provenance_["kumo"],
                "autocast": self._autocast_dtype(),
            }
        }


@dataclasses.dataclass
class _KumoGroup:
    """One member group's fitted context.

    Attributes:
        n_members: The members upstream runs for the group.
        seed: The seed of the group's ``torch.Generator``.
        recipe: The group's unfitted upstream recipe.
        transforms: Upstream's transform token for each member, in member
            order.
        feat_shuffle_method: How upstream permutes the members' columns,
            ``"latin"`` or ``"none"``.
        offset: The mean the group's targets were standardized by.
        scale: Their standard deviation, or 1 for a constant target.
        cache: Upstream's fitted context (its recipe and the members' keys
            and values) when ``kv_cache=True``, else None; a pickle leaves
            it out.
        context: The prepared context features and standardized targets,
            kept under either ``kv_cache``: without the cache every
            prediction runs on them, and with it an unpickled model records
            the cache from them again.
        cpu_draws: Whether the recipe draws on a CPU generator, the same
            on every device. A group unpickled from a lazy release before
            0.6 lacks it and draws on the model's device, as it did then.
        categorical: Which columns of the group's view are categorical,
            shape (n_view_columns,), or None for none.
    """

    n_members: int
    seed: int
    recipe: Any
    transforms: tuple[str, ...] = ()
    feat_shuffle_method: str = "none"
    offset: float = 0.0
    scale: float = 1.0
    cache: Any = None
    context: tuple[_typing.FloatArray, _Array] | None = None
    cpu_draws: bool = False
    categorical: npt.NDArray[np.bool_] | None = None

    def provenance(self) -> dict[str, Any]:
        """What ran, for ``provenance_``."""
        return {
            "seed": int(self.seed),
            "members": self.n_members,
            "transforms": list(self.transforms),
            "feat_shuffle_method": self.feat_shuffle_method,
        }


def _member_features(
    recipe: Any, member: int, X: Any, query: Any
) -> tuple[Any, Any]:
    """A member's context and query features from a fitted recipe, in torch.

    What upstream's fitted recipe makes of the member's features, on the
    graph: its steps are read in order, with the member's own draws, and
    the standardization is computed again from ``X``. Only the steps of the
    recipe of ``transforms=("none",)`` on numerical columns without a clip
    are known, each by its exact class.

    Args:
        recipe: Upstream's ``RecipeExecution``, fitted on ``X``.
        member: The member's index.
        X: The group's context features, a float64 torch tensor on the CPU,
            shape (n_rows, n_features).
        query: The query features, likewise, shape (n_queries, n_features).

    Returns:
        A tuple (context, query) of float32 tensors on the CPU.

    Raises:
        ValueError: If the recipe has a step this function does not know.
    """
    from sdm import processing as sp  # noqa: PLC0415 - optional extra.

    def apply(step: Any, context: Any, query: Any) -> tuple[Any, Any]:
        """One fitted step, or a sequence of them, on both tables."""
        step = getattr(step, "processor", step)  # An ensemble adapter's.
        kind = type(step)
        if kind is sp.Sequential or kind is sp.StypeDispatch:
            children = (
                step.processors["numerical"]
                if kind is sp.StypeDispatch
                else step
            ).children()
            for child in children:
                context, query = apply(child, context, query)
            return context, query
        if kind is sp.Cast:
            return context.to(step.dtype), query.to(step.dtype)
        if kind is sp.DropConstantColumns:
            kept = list(step._kept_indices[member])  # noqa: SLF001 - upstream's.
            return context[:, kept], query[:, kept]
        if kind is sp.Standardize and step.eps > 0:
            return _differentiable.standardized(context, query, step.eps)
        if kind is sp.Clip and step.method == "hard":
            low, high = step.min_value, step.max_value
            return context.clamp(low, high), query.clamp(low, high)
        if kind is sp.Choice:
            options = list(step.options.children())
            return apply(options[member % len(options)], context, query)
        if kind is sp.Identity:
            return context, query
        if kind is _kumo_draws.FlipSign:
            sign = step._signs[member][0].cpu().to(context.dtype)  # noqa: SLF001 - upstream's.
            return context * sign, query * sign
        if kind is _kumo_draws.ShuffleColumns:
            order = step._permutations[member].cpu()  # noqa: SLF001 - upstream's.
            return context[:, order], query[:, order]
        if kind is sp.SelectColumns and step.method == "first":
            n = step.max_columns
            return context[:, :n], query[:, :n]
        raise ValueError(
            "a differentiable forward pass needs transforms=('none',) on "
            f"numerical columns without a clip; the recipe runs {kind.__name__}"
        )

    for step in recipe.recipe._features.children():  # noqa: SLF001 - upstream's.
        X, query = apply(step, X, query)
    return X.float(), query.float()


@functools.cache
def _keep_graph() -> type:
    """A callback that has upstream's model keep the graph of its inputs."""
    from sdm import models  # noqa: PLC0415 - optional extra.

    class KeepGraph(models.Callback):
        """Asks upstream's model for gradients; changes nothing."""

        requires_grad = True

    return KeepGraph


@functools.cache
def _graph_queries() -> type:
    """A callback that hands upstream's predict lazy's query features."""
    from sdm import models  # noqa: PLC0415 - optional extra.

    class GraphQueries(models.Callback):
        """Puts each member's features on the graph in its own in turn.

        Upstream's predict makes the queries' features without autograd;
        this replaces each member's numerical block, in member order, with
        the one lazy made on the graph, and asks for gradients.
        """

        requires_grad = True

        def __init__(self, features: list[Any]) -> None:
            self._features = iter(features)

        def on_query_preprocessing_end(
            self, model: Any, x: Any, related_tables: Any
        ) -> tuple[Any, Any]:
            del model  # Unused: the features are the member's.
            features = next(self._features)
            return x.replace_blocks(numerical=features), related_tables

    return GraphQueries


def _scaled_target(
    y: _typing.FloatArray,
) -> tuple[_typing.FloatArray, float, float]:
    """A group's targets standardized in float64, then cast for upstream.

    Upstream z-scores the target in its own dtype, and the network reads it
    in float32, which cannot resolve a narrow spread about a large offset;
    standardizing in float64 first keeps it.

    Args:
        y: The group's context targets, shape (n_rows,).

    Returns:
        A tuple (standardized, offset, scale): the targets as float32, and
        the mean and standard deviation they were standardized by.
    """
    offset, scale = _quantile_head.target_scaling(y)
    return ((y - offset) / scale).astype(np.float32), offset, scale


@contextlib.contextmanager
def _lending(network: Any, cache: Any = None) -> Iterator[None]:
    """Holds the shared network for one fit or one prediction.

    Upstream keeps the context of its last ``fit`` on the network itself; on
    a network that other fits share, it is lent for one call, under the
    network's lock, so that two threads never see each other's context.

    Args:
        network: The shared ``sdm.models.KumoTabular``.
        cache: A group's fitted context to lend, or None for a fit.

    Yields:
        Nothing; the network holds no context on exit.
    """
    with _locks.network_lock(network):
        network._cache = cache  # noqa: SLF001 - upstream's cache.
        try:
            yield
        finally:
            network._cache = None  # noqa: SLF001 - upstream's cache.


def _macos_version() -> tuple[int, ...]:
    """This Mac's macOS version, or ``()`` where it cannot be read.

    Read with :func:`platform.mac_ver`, since PyTorch cannot tell the minor
    versions of macOS 26 apart. A Python built against an SDK older than
    macOS 26 reads ``16.0`` there, which is older than :data:`_MPS_MACOS`.

    Returns:
        The version's numbers, such as ``(26, 0, 1)``.
    """
    try:
        return tuple(int(part) for part in platform.mac_ver()[0].split("."))
    except ValueError:
        return ()


def _minor(release: str) -> tuple[int, ...]:
    """The major and minor numbers of a release, such as ``(0, 3)``.

    Args:
        release: A version such as ``"0.3.0"`` or ``"0.3.1.dev2"``.

    Returns:
        Its first two numbers, or ``()`` for a version without them, such
        as the ``"0+unknown"`` of a source checkout.
    """
    match = re.match(r"(\d+)\.(\d+)", release)
    return (int(match[1]), int(match[2])) if match else ()


def _recipe(
    sp: types.ModuleType,
    tokens: tuple[str, ...],
    *,
    feature_shuffle: bool,
    outlier_threshold: float | None,
) -> Any:
    """Upstream's regression recipe for a group, from the pinned settings.

    Categorical columns take upstream's categorical route, and the numerical
    columns its numerical one; each runs the members' transforms.

    Args:
        sp: The ``sdm.processing`` module.
        tokens: The distinct transforms the group's members cycle through,
            in order (:data:`AUTO_TRANSFORMS` under ``"auto"``).
        feature_shuffle: Whether to shuffle the members' columns.
        outlier_threshold: The soft clip in standard deviations, or None.

    Returns:
        An ``sdm.processing.Recipe`` whose output keeps every member.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    pinned = _PINNED_RECIPE
    # A route runs only on a table that has columns of its type, so a
    # numeric table never meets the categorical one.
    features = [
        sp.StypeDispatch(
            numerical=[
                _numerical(sp, tokens, outlier_threshold),
                _kumo_draws.FlipSign(pinned["flip_probability"]),
            ],
            categorical=[
                sp.AlignCategories(
                    sort_by=pinned["category_order"],
                    min_frequency=pinned["category_min_frequency"],
                ),
                sp.AddCategoryCounts(
                    min_cardinality=pinned["count_min_cardinality"]
                ),
                sp.ToNumerical(),
                _numerical(sp, tokens, outlier_threshold),
            ],
        )
    ]
    if feature_shuffle:
        features.append(
            _kumo_draws.ShuffleColumns(method=AUTO_FEAT_SHUFFLE_METHOD)
        )
    features += [
        sp.SelectColumns(pinned["max_columns"], method="first"),
        sp.Cast(torch.float32),
    ]
    return sp.Recipe(
        features=features,
        target=[
            sp.StypeDispatch(
                numerical=[
                    sp.Standardize(),
                    _kumo_draws.FlipSign(pinned["flip_probability"]),
                ]
            )
        ],
        # No average: the members are combined by lazy, over the ensemble.
        output=[sp.SortQuantiles()],
    )


def _numerical(
    sp: types.ModuleType,
    tokens: tuple[str, ...],
    outlier_threshold: float | None,
) -> Any:
    """Upstream's numerical pipeline: scaling, the transforms and the clip.

    Args:
        sp: The ``sdm.processing`` module.
        tokens: The transforms the members cycle through, in order.
        outlier_threshold: The soft clip in standard deviations, or None.

    Returns:
        An ``sdm.processing.Sequential``.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    pinned = _PINNED_RECIPE
    steps = [
        sp.Cast(torch.float64),
        sp.DropConstantColumns(),
        sp.Standardize(eps=pinned["standardize_eps"]),
        sp.Clip(-pinned["z_clip"], pinned["z_clip"]),
        sp.Choice(
            *(_transform(sp, token) for token in tokens),
            method="round_robin",
        ),
    ]
    if outlier_threshold is not None:
        # The log bounds of upstream's recipe; the class defaults to
        # a hard clip.
        steps.append(sp.ClipSigma(threshold=outlier_threshold, method="log"))
    return sp.Sequential(*steps)


def _transform(sp: types.ModuleType, token: str) -> Any:
    """One of upstream's per-member transforms, by its token."""
    if token == "identity":
        return sp.Identity()
    if token == "power":
        return sp.PowerTransform()
    if token == "robust":
        bound = _PINNED_RECIPE["robust_soft_clip"]
        return [
            sp.RobustScale(),
            sp.Clip(-bound, bound, method="saturate"),
        ]
    if token == "rank_gaussian":
        return sp.RankGaussian(max_knots=_PINNED_RECIPE["rank_gaussian_knots"])
    raise ValueError(f"Kumo Tabular has no transform {token!r}")


def _group_tokens(group: _members.MemberGroup) -> tuple[str, ...]:
    """The distinct transforms a group's members cycle through, in order."""
    if group.native_transforms is None:
        return AUTO_TRANSFORMS
    return _members.cycle_tokens(
        group.native_transforms,
        "Kumo Tabular cycles its transforms over the members, so it "
        "cannot run {tokens}",
    )


def _load_network(
    sdm: types.ModuleType, path: pathlib.Path, size: str, device: str
) -> Any:
    """Builds the regression network of a size and loads its weights.

    The network is built without memory (on PyTorch's meta device) and the
    checkpoint's tensors become its parameters, as upstream loads its own;
    the checkpoint is the pinned file rather than upstream's download.

    Args:
        sdm: The ``sdm`` package.
        path: The pinned ``regressor.pt``.
        size: ``"small"``, ``"medium"`` or ``"large"``.
        device: Where the weights go.

    Returns:
        The ``sdm.models.KumoTabular``, in evaluation mode.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    network = sdm.models.KumoTabular(
        task="regression", size=size, pretrained=False, device="meta"
    )
    state = torch.load(path, map_location=device, weights_only=True)
    network.models["regression"].load_state_dict(state, assign=True)
    return network.eval()
