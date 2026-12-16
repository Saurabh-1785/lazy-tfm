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

from collections.abc import Callable, Iterator, Sequence
import contextlib
import copy
import dataclasses
import functools
import math
import pathlib
import platform
import re
import types
from typing import Any, TypeAlias

import numpy as np
import numpy.typing as npt

from lazy import _arrays
from lazy import _typing
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _differentiable
from lazy.models import _ensemble
from lazy.models import _hub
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
        task: ``"auto"``, ``"regression"`` or ``"classification"``.
        class_shuffle: Whether each member shifts the class codes
            (``ShuffleCategories(method="shift")`` upstream).
        class_prior: Target class prior for classifiers: ``"context"`` (the
            default), ``"uniform"``, a mapping ``{label: weight}``, or a
            sequence of weights matching ``classes_``.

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
    # Beyond 10 classes, Kumo's classifier runs error-correcting codes.
    max_classes = dict.fromkeys(_RECIPES, 10)
    many_classes = dict.fromkeys(_RECIPES, "ecoc")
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
                f"or later, but {sdm.__version__} is installed, whose recipe "
                "steps differ; pip install 'lazy-tfm[kumo]' to upgrade it"
            )
        return sdm

    def _checkpoint_spec(self) -> _hub.Checkpoint:
        # The classifier's weights are a file of its own per size.
        if self._classifies():
            return _hub.get_checkpoint(
                self.backend or "", f"{self.version}:classifier"
            )
        return super()._checkpoint_spec()

    def _check_backend_params(self) -> None:
        # The trim is part of Kumo's regression recipe, so it follows
        # transforms as outlier_threshold="auto" does: an explicit recipe
        # drops it, and classification never trims.
        self.trim_fraction_ = (
            float(self._pinned_recipe(self.version)["trim_fraction"])
            if not self._classifies()
            and _transforms.parse(self.transforms) is None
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

    def _make_group(
        self,
        X: _typing.FloatArray,
        target: Any,
        group: _members.MemberGroup,
        *,
        offset: float = 0.0,
        scale: float = 1.0,
    ) -> _KumoGroup:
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
            # The context is kept under either cache setting, so that a
            # pickle, which leaves the cache out, can record it again.
            context=(X, target),
        )
        if self.kv_cache:
            handle.cache = self._record(handle)
        return handle

    def _fit_class_group(
        self,
        X: _typing.FloatArray,
        y: _typing.IntArray,
        group: _members.MemberGroup,
    ) -> _KumoGroup:
        present = np.unique(y)
        if present.size == 1:
            return _KumoGroup(
                n_members=group.n_members,
                seed=group.seed,
                recipe=None,
                constant_class=int(present[0]),
            )
        return self._make_group(X, np.asarray(y, dtype=np.int64), group)

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> _KumoGroup:
        # Each group is standardized on its own rows, a bagged member on its
        # bag.
        target, offset, scale = _scaled_target(y)
        return self._make_group(X, target, group, offset=offset, scale=scale)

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

    def _raw_output(self, handle: _KumoGroup, X: _typing.FloatArray) -> Any:
        """Runs upstream's cached ``predict`` or uncached ``forward``."""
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
                return network(
                    x_context=x,
                    y_context=target,
                    x_query=queries,
                    recipe=handle.recipe,
                    num_estimators=handle.n_members,
                    estimator_batch_size=_PINNED_RECIPE["estimator_batch_size"],
                    generator=self._generator(handle),
                )
            with _lending(network, handle.cache):
                return network.predict(queries)

    def _predict_class_group(
        self, handle: _KumoGroup, X: _typing.FloatArray
    ) -> _typing.FloatArray:
        full = np.full((len(X), self._group_n_classes()), -np.inf)
        if handle.constant_class is not None:
            full[:, handle.constant_class] = 0.0
            return full
        out = self._raw_output(handle, X)
        scores = out.numerical.cpu().double().numpy()
        if scores.ndim == 3:
            scores = scores.squeeze(0)
        present = np.array(
            [int(column) for column in out.numerical_columns], dtype=np.intp
        )
        full[:, present] = scores
        return full

    def _predict_members(
        self, handle: _KumoGroup, X: _typing.FloatArray
    ) -> list[distributions.QuantileDistribution]:
        out = self._raw_output(handle, X)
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

    def _forward_class_group(
        self,
        handle: _KumoGroup,
        X: Any,
        y: _typing.IntArray,
        query: Any,
        group: _members.MemberGroup,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> _differentiable.TorchCategorical:
        del context_moves
        from sdm.processing import execution  # noqa: PLC0415 - optional.
        import torch  # noqa: PLC0415 - torch comes with the extra.
        from torch.utils import checkpoint  # noqa: PLC0415 - as torch.

        full = torch.full(
            (len(query), self._group_n_classes()),
            -math.inf,
            dtype=torch.float64,
        )
        present = np.unique(y)
        if present.size < 2:
            full[:, int(present[0])] = 0.0
            return _differentiable.TorchCategorical(full, ordered=self.ordered_)
        y_table = self._y_table(np.asarray(y, dtype=np.int64))
        recipe = execution.RecipeExecution(copy.deepcopy(handle.recipe))
        generator = self._generator(handle)
        values = X.detach().cpu().numpy()
        with torch.no_grad():
            contexts = recipe.fit_transform(
                x=self._features(values, None),
                y=y_table,
                related_tables=None,
                num_members=handle.n_members,
                generator=generator,
            )
            queries = recipe.transform(
                x=self._features(query.detach().cpu().numpy(), None),
                related_tables=None,
            )
        device = "cpu" if self.device_ == "mps" else self.device_
        X, query = X.to(device).double(), query.to(device).double()
        network = self._network()
        _differentiable.frozen(network)
        cache = None
        if self._caches_context(X):
            with _lending(network), self._autocast():
                self._fit_context(
                    network,
                    handle,
                    self._features(values, None),
                    y_table,
                )
                cache = network._cache  # noqa: SLF001 - upstream's cache.

        runs = _differentiable.member_runs(
            members, len(contexts), group.n_members
        )
        gen_states: dict[int, Any] = {}
        if cache is None and runs:
            n_ecoc = (
                int(present.size)
                if int(present.size) > network.ecoc.max_classes
                else 0
            )
            last = max(runs)
            wanted = set(runs)
            with torch.no_grad():
                for k in range(last + 1):
                    if k in wanted:
                        gen_states[k] = generator.get_state()
                    if n_ecoc and k < last:
                        network.ecoc._draw_codebook(  # noqa: SLF001 - sdm ECOC.
                            n_ecoc, generator.device, generator
                        )

        def run(k: int, X: Any, query: Any, gen_state: Any) -> Any:
            """Member ``k``'s raw logits, made from ``X`` and ``query``."""
            features = _member_features(recipe, k, X, query)
            context, member_query = (
                block._replace(
                    x=block.x.replace_blocks(numerical=table.to(self.device_))
                )
                for block, table in zip(
                    (contexts[k], queries[k]), features, strict=True
                )
            )
            local_gen = None
            if gen_state is not None:
                local_gen = torch.Generator(device=generator.device)
                local_gen.set_state(gen_state)
            with self._autocast():
                return _run_member(
                    network,
                    context,
                    member_query,
                    None if cache is None else cache[k],
                    None if cache is None else cache["kwargs"],
                    local_gen,
                )

        outs = [
            checkpoint.checkpoint(
                run, k, X, query, gen_states.get(k), use_reentrant=False
            )
            for k in runs
        ]
        # Each member's output names its original class columns in shifted
        # order; reorder by column id to align and average without
        # inverse_transform_target (which handles regression only).
        present_cols = np.sort(
            np.array(
                [int(column) for column in outs[0].numerical_columns],
                dtype=np.intp,
            )
        )
        member_scores = []
        for out in outs:
            cols = list(out.numerical_columns)
            order = [cols.index(str(int(col))) for col in present_cols]
            tensor = out.numerical[..., order].cpu().double()
            if tensor.ndim == 3:
                tensor = tensor.squeeze(0)
            member_scores.append(tensor)
        scores = torch.stack(member_scores, dim=0).mean(dim=0)
        full[:, present_cols] = scores
        return _differentiable.TorchCategorical(full, ordered=self.ordered_)

    def _forward_members(
        self,
        handle: _KumoGroup,
        X: Any,
        y: _typing.FloatArray,
        query: Any,
        group: _members.MemberGroup,
        *,
        context_moves: bool = False,
        members: Sequence[int] | None = None,
    ) -> list[_differentiable.TorchQuantiles]:
        # Unused: the handle holds the group's recipe, which is fitted again
        # on X, moved or not.
        del context_moves
        from sdm.processing import execution  # noqa: PLC0415 - optional.
        import torch  # noqa: PLC0415 - torch comes with the extra.
        from torch.utils import checkpoint  # noqa: PLC0415 - as torch.

        # Upstream's recipe changes its tensors in place, which autograd
        # cannot follow: it is fitted here without gradients, for its draws
        # and fitted statistics, and each member's features are made again
        # in torch on the graph (_member_features). Upstream's own features
        # only fill the members' containers.
        target, offset, scale = _scaled_target(y)
        recipe = execution.RecipeExecution(copy.deepcopy(handle.recipe))
        generator = self._generator(handle)
        values = X.detach().cpu().numpy()
        with torch.no_grad():
            contexts = recipe.fit_transform(
                x=self._features(values, None),
                y=self._tensors(target)[0],
                related_tables=None,
                num_members=handle.n_members,
                generator=generator,
            )
            queries = recipe.transform(
                x=self._features(query.detach().cpu().numpy(), None),
                related_tables=None,
            )
        # On the fit's device, whose kernels upstream's recipe ran on, so
        # that the features are upstream's to the bit; on the CPU for an
        # Apple GPU, which lacks float64.
        device = "cpu" if self.device_ == "mps" else self.device_
        X, query = X.to(device).double(), query.to(device).double()
        network = self._network()
        _differentiable.frozen(network)
        cache = None
        if self._caches_context(X):
            # Upstream fits the context into its cache without autograd, as
            # predict does; each member then reads lazy's features of the
            # queries, on the graph.
            with _lending(network), self._autocast():
                self._fit_context(
                    network,
                    handle,
                    self._features(values, None),
                    self._tensors(target)[0],
                )
                cache = network._cache  # noqa: SLF001 - upstream's cache.

        def run(k: int, X: Any, query: Any) -> Any:
            """Member ``k``'s raw quantiles, made from ``X`` and ``query``."""
            features = _member_features(recipe, k, X, query)
            context, member_query = (
                block._replace(
                    x=block.x.replace_blocks(numerical=table.to(self.device_))
                )
                for block, table in zip(
                    (contexts[k], queries[k]), features, strict=True
                )
            )
            with self._autocast():
                return _run_member(
                    network,
                    context,
                    member_query,
                    None if cache is None else cache[k],
                    None if cache is None else cache["kwargs"],
                    generator,
                )

        runs = _differentiable.member_runs(
            members, len(contexts), group.n_members
        )
        # The backward pass runs each member again, from its features on,
        # rather than keep every member's activations until it runs.
        outs = [
            checkpoint.checkpoint(run, k, X, query, use_reentrant=False)
            for k in runs
        ]
        # Upstream inverts each member's target by its position, so a member
        # that does not run is held by a constant, whose answer is dropped.
        ran = dict(zip(runs, outs, strict=True))
        held = outs[0].replace_blocks(numerical=outs[0].numerical.detach())
        # Upstream inverts the target and sorts the quantiles without
        # autocast, as its predict does.
        quantiles = recipe.transform_output(
            list(
                recipe.inverse_transform_target(
                    [ran.get(k, held) for k in range(len(contexts))]
                )
            )
        ).numerical[runs]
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

    def _differentiates_own_recipe(self) -> bool:
        # The pass runs every step of Kumo's recipe (_member_features), on
        # the fit's device. On MPS, upstream runs the recipe in float32,
        # which the pass, in float64 on the CPU, does not reproduce.
        return self.device_ != "mps"

    def _upstream_recipe(self, group: _members.MemberGroup) -> Any:
        """The group's recipe, as upstream's preprocessing objects."""
        return _recipe(
            self._import_backend().processing,
            _group_tokens(group),
            feature_shuffle=group.feature_shuffle,
            outlier_threshold=self.outlier_threshold_,
            task="classification" if self._classifies() else "regression",
            class_shuffle=self.class_shuffle,
        )

    def _network_loader(self) -> tuple[str, Callable[..., Any]]:
        """The network's precision (and task) and loader; see :meth:`_network`.

        Every fit with the same checkpoint and device runs on one network:
        the fitted context lives in each group's handle, which is handed to
        the network only for the duration of a prediction. The weights are
        float32 whatever ``mixed_precision`` says, which only autocasts.
        """
        precision = (
            "float32:classification" if self._classifies() else "float32"
        )
        return precision, _load_network

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> Any:
        """Builds the version's network; see :meth:`_network`."""
        task = "classification" if self._classifies() else "regression"
        return load(
            self._import_backend(),
            checkpoint,
            SIZES[self.version],
            self.device_,
            task=task,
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
        if self._classifies():
            return self._features(X, handle.categorical), self._y_table(
                np.asarray(target, dtype=np.int64)
            )
        return self._features(X, handle.categorical), self._tensors(target)[0]

    def _y_table(self, y: _typing.IntArray) -> Any:
        """Class codes packed as Kumo's single-column categorical target."""
        sdm = self._import_backend()
        import torch  # noqa: PLC0415 - torch comes with the extra.

        present, codes = np.unique(y, return_inverse=True)
        return sdm.TableTensor(
            columns={sdm.Stype.categorical: ["y"]},
            categorical=sdm.CategoricalTensor(
                torch.tensor(
                    codes[:, None], dtype=torch.int64, device=self.device_
                ),
                categories=[
                    torch.tensor(
                        present, dtype=torch.int64, device=self.device_
                    )
                ],
            ),
        )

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
            "kumo": {
                "size": SIZES[self.version],
                "outlier_threshold": self.outlier_threshold_,
                "autocast": self._autocast_dtype(),
                "trim_fraction": self._member_trim_fraction(),
                **extra,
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
        if (
            self.kv_cache
            and handle.cache is None
            and handle.constant_class is None
        ):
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
    constant_class: int | None = None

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
    graph: its steps are read in order, each with the member's own draws
    and fitted statistics, and each step is computed again from ``X``, so
    that the gradient reaches every value that the statistics depend on.
    The steps of Kumo's recipe on numerical columns are known, each by its
    exact class: the standardization (:func:`_standardized`) and the hard
    clip, the four
    transforms of ``"auto"`` (:func:`_power`, :func:`_robust`,
    :func:`_saturated`, :func:`_rank_gaussian`), the soft clip
    (:func:`_sigma_clipped`), the sign flips, the column shuffle and the
    cap on the columns. A missing value stays ``NaN`` through every step,
    with a gradient of 0.

    Args:
        recipe: Upstream's ``RecipeExecution``, fitted on ``X``.
        member: The member's index.
        X: The group's context features, a float64 torch tensor on the
            device the recipe was fitted on, or on the CPU for MPS, shape
            (n_rows, n_features).
        query: The query features, likewise, shape (n_queries, n_features).

    Returns:
        A tuple (context, query) of float32 tensors on that device.

    Raises:
        ValueError: If the recipe has a step this function does not know.
    """
    from sdm import processing as sp  # noqa: PLC0415 - optional extra.

    fitted_steps: dict[type, Callable[..., tuple[Any, Any]]] = {
        sp.PowerTransform: _power,
        sp.RobustScale: _robust,
        sp.RankGaussian: _rank_gaussian,
        sp.ClipSigma: _sigma_clipped,
    }

    def apply(
        step: Any, context: Any, query: Any, member: int
    ) -> tuple[Any, Any]:
        """One fitted step, or a sequence of them, on both tables.

        ``member`` is the member's index among those the step was fitted
        on: a ``Choice`` fits each option on its own members.
        """
        # An ensemble adapter fits a copy of its processor per table it
        # meets, at the member's location.
        processor = getattr(step, "processor", step)
        kind = type(processor)
        if kind is sp.Sequential or kind is sp.StypeDispatch:
            children = (
                step.processors["numerical"]
                if kind is sp.StypeDispatch
                else step
            ).children()
            for child in children:
                context, query = apply(child, context, query, member)
            return context, query
        if kind is sp.Choice:
            chosen = step._option_ids  # noqa: SLF001 - upstream's.
            option = chosen[member]
            return apply(
                step.options[option],
                context,
                query,
                chosen[:member].count(option),
            )
        # The recipe's soft clip is the log one; a hard one is not known.
        if kind in fitted_steps and not (
            kind is sp.ClipSigma and processor.method != "log"
        ):
            group, batch = step._fitted_locations[member]  # noqa: SLF001 - upstream's.
            return fitted_steps[kind](
                context,
                query,
                step._processors[group],  # noqa: SLF001 - upstream's.
                batch,
            )
        if kind is sp.Cast:
            return context.to(processor.dtype), query.to(processor.dtype)
        if kind is sp.DropConstantColumns:
            kept = list(step._kept_indices[member])  # noqa: SLF001 - upstream's.
            return context[:, kept], query[:, kept]
        if kind is sp.Standardize and processor.eps > 0:
            group, batch = step._fitted_locations[member]  # noqa: SLF001 - upstream's.
            fitted = step._processors[group]  # noqa: SLF001 - upstream's.
            if fitted.mean.dtype != context.dtype:
                # On MPS upstream's statistics are float32, the pass's
                # float64 (on the CPU): it fits its own, as without "auto".
                return _differentiable.standardized(
                    context, query, processor.eps
                )
            return _standardized(context, query, fitted, batch)
        if kind is sp.Clip and processor.method == "hard":
            low, high = processor.min_value, processor.max_value
            return context.clamp(low, high), query.clamp(low, high)
        if kind is sp.Clip and processor.method == "saturate":
            return _saturated(context, query, processor.max_value)
        if kind is sp.Identity:
            return context, query
        if kind is _kumo_draws.FlipSign:
            sign = step._signs[member][0].to(context.device)  # noqa: SLF001 - upstream's.
            sign = sign.to(context.dtype)  # MPS has no float64.
            return context * sign, query * sign
        if kind is _kumo_draws.ShuffleColumns:
            order = step._permutations[member].to(context.device)  # noqa: SLF001 - upstream's.
            return context[:, order], query[:, order]
        if kind is sp.SelectColumns and processor.method == "first":
            n = processor.max_columns
            return context[:, :n], query[:, :n]
        raise ValueError(
            "a differentiable forward pass needs Kumo's own recipe or "
            "transforms=('none',), on numerical columns; the recipe runs "
            f"{kind.__name__}"
        )

    for step in recipe.recipe._features.children():  # noqa: SLF001 - upstream's.
        X, query = apply(step, X, query, member)
    return X.float(), query.float()


def _on_present(
    transform: Callable[[Any], Any], *tables: Any
) -> tuple[Any, ...]:
    """An elementwise transform of tables' present values, on the graph.

    Each missing value, ``NaN``, is 0 for the transform and ``NaN`` again
    after it, so that no ``NaN`` reaches its arithmetic: its gradient is 0,
    and the gradient of the transform's parameters is not ``NaN``.

    Args:
        transform: Maps a tensor of finite values to one of its shape.
        *tables: Torch tensors, ``NaN`` where a value is missing.

    Returns:
        Each table, transformed.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    out = []
    for table in tables:
        present = ~table.isnan()
        out.append(
            torch.where(
                present,
                transform(torch.where(present, table, 0.0)),
                torch.nan,
            )
        )
    return tuple(out)


def _standardized(
    context: Any, query: Any, fitted: Any, batch: int
) -> tuple[Any, Any]:
    """Upstream's ``Standardize`` of both tables, on the graph.

    Each column less the mean of the context's present values, over their
    population standard deviation plus ``eps``
    (:func:`lazy.models._differentiable.standardized`'s statistics). The
    mean and deviation are upstream's
    (:func:`lazy.models._differentiable.pinned`): a sum rounds by the order
    of its terms, which differs between devices and layouts.

    Args:
        context: The member's context, a float64 torch tensor of shape
            (n_rows, n_columns), ``NaN`` where a value is missing.
        query: The member's queries, shape (n_queries, n_columns).
        fitted: Upstream's ``Standardize`` fitted on the context.
        batch: The member's index in the batch it was fitted in.

    Returns:
        A tuple (context, query), standardized.

    Raises:
        ValueError: If upstream's mean of a column is not finite, as when
            the column's sum overflows float64: every feature of the
            column would be infinite or ``NaN``. An infinite deviation,
            whose square overflowed, makes the column's features 0, as
            upstream's, and gives them no gradient.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    centre, deviation = fitted.mean[batch, 0], fitted.scale[batch, 0]
    if not centre.isfinite().all():
        raise ValueError(
            "a differentiable forward pass needs each column's mean over "
            "the context to be finite in float64; a column's sum "
            "overflows: rescale it"
        )
    present, count, mean = _differentiable.observed_mean(context)
    variance = torch.where(present, context - mean, 0.0).square().sum(
        dim=0
    ) / count.clamp(min=1)
    mean = _differentiable.pinned(centre, mean)
    scale = _differentiable.pinned(
        deviation, _arrays.deviation(variance, 0.0) + fitted.eps
    )
    return _on_present(lambda x: (x - mean) / scale, context, query)


def _power(
    context: Any, query: Any, fitted: Any, batch: int
) -> tuple[Any, Any]:
    """Upstream's ``PowerTransform`` of both tables, on the graph.

    Each column's Yeo-Johnson power is upstream's, with the gradient of its
    fit (:func:`lazy.models._differentiable.yeo_johnson_lambda`); its
    transform (:func:`lazy.models._differentiable.yeo_johnson`, upstream's
    arithmetic) is then standardized by the mean and population standard
    deviation of the context's transformed present values, 1 for a column
    that upstream finds constant. The mean and deviation are upstream's
    (:func:`lazy.models._differentiable.pinned`). A transformed value
    beyond float64's range is clamped to it, as upstream clamps it, with a
    gradient of 0.

    Args:
        context: The member's context, a float64 torch tensor of shape
            (n_rows, n_columns), ``NaN`` where a value is missing.
        query: The member's queries, shape (n_queries, n_columns).
        fitted: Upstream's ``PowerTransform`` fitted on the context.
        batch: The member's index in the batch it was fitted in.

    Returns:
        A tuple (context, query), transformed.
    """
    from sdm.processing.numerical import _stats  # noqa: PLC0415 - optional.
    import torch  # noqa: PLC0415 - torch comes with the extra.

    lmbda = _differentiable.yeo_johnson_lambda(
        context, fitted.lambdas[batch, 0].to(context)
    )
    present, count, _ = _differentiable.observed_mean(context)
    count = count.clamp(min=1)
    (transformed,) = _on_present(
        lambda x: _differentiable.yeo_johnson(x, lmbda), context
    )
    present_values = torch.where(present, transformed, 0.0)
    mean = present_values.sum(dim=0) / count
    variance = (
        torch.where(present, transformed - mean, 0.0).square().sum(dim=0)
        / count
    )
    constant = _stats._constant_feature_mask(  # noqa: SLF001 - upstream's.
        variance.detach(), mean.detach(), count
    )
    mean = _differentiable.pinned(fitted.mean[batch, 0], mean)
    scale = _differentiable.pinned(
        fitted.scale[batch, 0],
        torch.where(constant, 1.0, _arrays.deviation(variance, 1.0)),
    )
    bound = torch.finfo(context.dtype).max

    def transform(x: Any) -> Any:
        """The standardized power of finite values, clamped as upstream's.

        A value whose power overflows is held at 0 inside, so that its
        infinite slope meets no arithmetic, and is the bound of its sign.
        """
        with torch.no_grad():
            overflows = ~_differentiable.yeo_johnson(x, lmbda).isfinite()
            sign = x.sign()
        x = torch.where(overflows, 0.0, x)
        out = (_differentiable.yeo_johnson(x, lmbda) - mean) / scale
        return torch.where(overflows, bound * sign, out.clamp(-bound, bound))

    return _on_present(transform, context, query)


def _robust(
    context: Any, query: Any, fitted: Any, batch: int
) -> tuple[Any, Any]:
    """Upstream's ``RobustScale`` of both tables, on the graph.

    Each column less the median of the context's present values, over their
    interquartile range (1 where it is 0), each quartile interpolated
    linearly between the two values on either side of it, as
    ``torch.nanquantile`` finds it; the gradient reaches those two values.
    The median and range are upstream's
    (:func:`lazy.models._differentiable.pinned`).

    Args:
        context: The member's context, a float64 torch tensor of shape
            (n_rows, n_columns), ``NaN`` where a value is missing.
        query: The member's queries, shape (n_queries, n_columns).
        fitted: Upstream's ``RobustScale`` fitted on the context.
        batch: The member's index in the batch it was fitted in.

    Returns:
        A tuple (context, query), scaled.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    low, high = (value / 100 for value in fitted.quantile_range)
    levels = torch.tensor(
        [low, 0.5, high], dtype=context.dtype, device=context.device
    )
    lower, median, upper = context.nanquantile(levels, dim=0)
    median = _differentiable.pinned(fitted.median[batch, 0], median)
    scale = _differentiable.pinned(
        fitted.scale[batch, 0],
        torch.where(lower.detach() == upper.detach(), 1.0, upper - lower),
    )
    return _on_present(lambda x: (x - median) / scale, context, query)


def _saturated(context: Any, query: Any, bound: float) -> tuple[Any, Any]:
    """Upstream's ``Clip(method="saturate")`` of both tables, on the graph.

    ``x / sqrt(1 + (x / bound)**2)``, computed as upstream computes it, by
    the magnitude and the sign, which give a gradient of 0 at ``x = 0``;
    its gradient is that of ``x / hypot(1, x / bound)``, 1 there.

    Args:
        context: A float64 torch tensor, ``NaN`` where a value is missing.
        query: Another.
        bound: The bound the values approach, positive.

    Returns:
        A tuple (context, query), clipped.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    def saturated(x: Any) -> Any:
        """Upstream's values, with the gradient of the smooth formula."""
        with torch.no_grad():
            unit = (x / bound).abs()
            root = unit.square().add(1).sqrt()
            value = torch.where(root.isfinite(), unit / root, 1.0)
            value = value * bound * x.sign()
        return _differentiable.pinned(
            value, x / torch.hypot(torch.ones_like(x), x / bound)
        )

    return _on_present(saturated, context, query)


def _rank_gaussian(
    context: Any, query: Any, fitted: Any, batch: int
) -> tuple[Any, Any]:
    """Upstream's ``RankGaussian`` of both tables, on the graph.

    Each value's midrank among the context's present values of its column,
    interpolated linearly between upstream's knots and held at the end ones
    beyond them, then the normal quantile of it, as upstream computes them.
    The knots' midranks are constants; their values are the context's, on
    the graph. So the gradient of a value between two knots, a query's or,
    past ``max_knots`` distinct values, a context value's that is not a
    knot, reaches it and the two knots. A knot held by several tied rows of
    the context passes each of them an equal share of its gradient. A
    context value that is itself a knot moves with its knot, so its own
    rank is constant and its gradient 0, tied or not: a tie is a step of
    the rank, which has no gradient that favours one of the tied rows.

    Args:
        context: The member's context, a float64 torch tensor of shape
            (n_rows, n_columns), ``NaN`` where a value is missing.
        query: The member's queries, shape (n_queries, n_columns).
        fitted: Upstream's ``RankGaussian`` fitted on the context.
        batch: The member's index in the batch it was fitted in.

    Returns:
        A tuple (context, query), transformed.

    Raises:
        RuntimeError: If upstream's knots are not values of the context.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    # Upstream's buffers are on the fit's device, which is the pass's but
    # on MPS.
    values = fitted._values[batch].to(context)  # noqa: SLF001 - knots.
    ranks = fitted._probabilities[batch].to(context)  # noqa: SLF001
    # Each column's present values in order, as rows: (n_columns, n_rows).
    ordered = (
        torch.where(context.isnan(), torch.inf, context)
        .sort(dim=0, stable=True)
        .values.T.contiguous()
    )
    plain = ordered.detach()
    last = values.size(1) - 1
    first = torch.searchsorted(plain, values.contiguous()).clamp(
        max=plain.size(1) - 1
    )
    if not torch.equal(plain.gather(1, first), values):
        raise RuntimeError("upstream's rank knots are not the context's")
    # Each knot is upstream's value plus the mean deviation of the context
    # rows that hold it, which is 0: the tied rows share its gradient
    # equally. Upstream's knots repeat a value its rows tie on, and each
    # copy is the same mean. Shape (n_columns, n_knots).
    group = torch.searchsorted(plain, plain)  # Each row's first tied row.
    ties = torch.searchsorted(plain, plain, right=True) - group
    deviation = torch.where(plain.isfinite(), ordered - plain, 0.0)
    mean = torch.zeros_like(plain).scatter_add(1, group, deviation / ties)
    knots = values + mean.gather(1, first)

    def transform(x: Any, own: bool) -> Any:
        """Upstream's ``_batched_interp`` and normal quantile, on the graph.

        A zero gap between two knots takes a weight of 0, as upstream's;
        its division is never made, so its gradient is not ``NaN``. With
        ``own``, ``x`` is the context, whose values on a knot take a weight
        of 0, and so a constant rank.
        """
        columns = x.T
        if last == 0:
            return torch.special.ndtri(ranks[:, :1].expand_as(columns)).T
        right = torch.searchsorted(
            knots.detach(), columns.detach().contiguous(), right=True
        ).clamp(1, last)
        x0, x1 = knots.gather(1, right - 1), knots.gather(1, right)
        gap = x1 - x0
        apart = gap != 0
        if own:
            apart = apart & (columns.detach() != x0.detach())
        weight = torch.where(
            apart, (columns - x0) / torch.where(apart, gap, 1.0), 0.0
        )
        rank = torch.lerp(
            ranks.gather(1, right - 1), ranks.gather(1, right), weight
        )
        rank = torch.where(columns <= knots[:, :1], ranks[:, :1], rank)
        rank = torch.where(columns >= knots[:, -1:], ranks[:, -1:], rank)
        return torch.special.ndtri(rank).T

    return (
        _on_present(lambda x: transform(x, own=True), context)[0],
        _on_present(lambda x: transform(x, own=False), query)[0],
    )


def _sigma_clipped(
    context: Any, query: Any, fitted: Any, batch: int
) -> tuple[Any, Any]:
    """Upstream's ``ClipSigma(method="log")`` of both tables, on the graph.

    Each column's bounds are its mean plus and minus ``threshold`` standard
    deviations, fitted in two passes on the context
    (:func:`lazy.models._differentiable.soft_clip_bounds`, with upstream's
    floor of 1e-6 on the deviation); a value beyond a bound is bent back
    towards it, ``max(lower - log1p|x|, x)``, then ``min(log1p|x| + upper,
    x)``. The bounds are upstream's
    (:func:`lazy.models._differentiable.pinned`). The bounds of a context of
    one row, whose standardized values are 0 whatever they were, take no
    gradient.

    Args:
        context: The member's context, a float64 torch tensor of shape
            (n_rows, n_columns), ``NaN`` where a value is missing.
        query: The member's queries, shape (n_queries, n_columns).
        fitted: Upstream's ``ClipSigma`` fitted on the context.
        batch: The member's index in the batch it was fitted in.

    Returns:
        A tuple (context, query), clipped.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    lower, upper = (
        torch.as_tensor(
            bound[batch, 0], dtype=context.dtype, device=context.device
        )
        for bound in (fitted.lower_bound, fitted.upper_bound)
    )
    if len(context) > 1:
        bounds = _differentiable.soft_clip_bounds(
            context, fitted.threshold, std_floor=1e-6
        )
        lower = _differentiable.pinned(lower, bounds[0])
        upper = _differentiable.pinned(upper, bounds[1])

    def clipped(x: Any) -> Any:
        """Upstream's log clip, in its order."""
        log_abs = x.abs().log1p()
        return torch.minimum(log_abs + upper, torch.maximum(lower - log_abs, x))

    return _on_present(clipped, context, query)


def _run_member(
    network: Any,
    context: Any,
    query: Any,
    cache: Any,
    kwargs: Any,
    generator: Any,
) -> Any:
    """One member through upstream's network, on the graph.

    Without a cache, the network reads the member's context and queries,
    as its forward pass does. With one, it reads the member's queries
    against the context recorded in it, as its ``predict`` does for each
    member; the cache of the shared network is never read, so a backward
    pass may run this again after the network was lent to another fit.

    Args:
        network: The frozen ``sdm.models.KumoTabular``.
        context: The member's ``MemberContext``, its features on the graph.
        query: The member's ``MemberQuery``, likewise.
        cache: The member's recorded context, upstream's ``Cache`` of its
            batch of one member, or None.
        kwargs: The keywords upstream recorded with the cache, or None.
        generator: The group's generator, which the regression network
            does not draw from.

    Returns:
        The member's raw quantiles, upstream's ``TableTensor``.
    """
    if cache is None:
        (out,) = network._forward_members(  # noqa: SLF001 - upstream's.
            contexts=[context],
            queries=[query],
            estimator_batch_size=1,
            callbacks=(_keep_graph()(),),
            generator=generator,
        )
        return out
    cache = cache.to(query.x.device)
    query = network._prepare_query(  # noqa: SLF001 - upstream's.
        query=query,
        x_schema=cache["x_schemas"][0],
        related_tables_schema=cache["related_tables_schema"],
        callbacks=(),
    )
    (out,) = network._forward_batch(  # noqa: SLF001 - upstream's.
        contexts=None,
        queries=[query],
        cache=cache,
        categorical_mask=cache["categorical_mask"],
        class_values=cache["class_values"],
        callbacks=(),
        requires_grad=True,
        generator=None,
        **kwargs,
    )
    return out


@functools.cache
def _keep_graph() -> type:
    """A callback that has upstream's model keep the graph of its inputs."""
    from sdm import models  # noqa: PLC0415 - optional extra.

    class KeepGraph(models.Callback):
        """Asks upstream's model for gradients; changes nothing."""

        requires_grad = True

    return KeepGraph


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
    task: str = "regression",
    class_shuffle: bool = True,
) -> Any:
    """Upstream's regression or classification recipe for a group.

    Categorical columns take upstream's categorical route, and the numerical
    columns its numerical one; each runs the members' transforms.

    Args:
        sp: The ``sdm.processing`` module.
        tokens: The distinct transforms the group's members cycle through,
            in order (:data:`AUTO_TRANSFORMS` under ``"auto"``).
        feature_shuffle: Whether to shuffle the members' columns.
        outlier_threshold: The soft clip in standard deviations, or None.
        task: ``"regression"`` or ``"classification"``.
        class_shuffle: Whether classification shifts each member's classes.

    Returns:
        An ``sdm.processing.Recipe`` whose regression output keeps every
        member, or whose classification output averages logits/ECOC scores.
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
    if task == "classification":
        target: list[Any] = [
            sp.AlignCategories(sort_by=pinned["category_order"]),
        ]
        if class_shuffle:
            target.append(_kumo_draws.ShuffleCategories(method="shift"))
        return sp.Recipe(
            features=features,
            target=[sp.StypeDispatch(categorical=target)],
            output=[sp.AverageEstimators()],
        )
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
    sdm: types.ModuleType,
    path: pathlib.Path,
    size: str,
    device: str,
    *,
    task: str = "regression",
) -> Any:
    """Builds the regression or classification network and loads its weights.

    The network is built without memory (on PyTorch's meta device) and the
    checkpoint's tensors become its parameters, as upstream loads its own;
    the checkpoint is the pinned file rather than upstream's download.

    Args:
        sdm: The ``sdm`` package.
        path: The pinned ``regressor.pt`` or ``classifier.pt``.
        size: ``"small"``, ``"medium"`` or ``"large"``.
        device: Where the weights go.
        task: ``"regression"`` or ``"classification"``.

    Returns:
        The ``sdm.models.KumoTabular``, in evaluation mode.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    network = sdm.models.KumoTabular(
        task=task, size=size, pretrained=False, device="meta"
    )
    state = torch.load(path, map_location=device, weights_only=True)
    network.models[task].load_state_dict(state, assign=True)
    if task == "classification":
        network.ecoc = _kumo_draws.ECOC(max_classes=10)
    return network.eval()
