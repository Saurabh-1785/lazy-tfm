# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Target distributions from LimiX-2's bucket probabilities.

LimiX-2 (Stable AI) is an in-context tabular foundation model whose regressor
is, underneath, a classifier over 5,000 buckets of the standardized target:
buckets fixed in the checkpoint, stretched and shifted by the context
targets' mean and standard deviation. Upstream's ``predict`` averages its
ensemble members' bucket probabilities and returns their mean; the density is
there and is thrown away one line before the return.
:class:`LimiXBarDistribution` keeps it, as a
:class:`~lazy.distributions.HistogramDistribution` over those buckets, and
its native grid is the buckets themselves.

LimiX's code is loaded from a checkout, an installed copy or a downloaded
archive of the repository (:mod:`lazy.models._limix_source`), and three parts
of its inference path are rebuilt here so that a query's answer depends only
on the context and the seed, never on the other queries in its chunk:

* each member's feature preprocessing is fitted on the context alone
  (:mod:`lazy.models._limix_preprocess`), with upstream's own classes and
  seeds, and without categorical detection or encoding;
* the feature positional embedding is drawn from a dedicated CPU generator;
* the key/value cache (``kv_cache``, default on) is a port: the context goes
  through the network once, at fit, and each chunk of queries attends to it
  (:mod:`lazy.models._limix_stream`). Exact: equal to upstream's forward pass
  to float rounding.

The uniform features: ``transforms`` map onto LimiX's own rebalancing step
where it is the vocabulary's transform (``none``, ``none+original``,
``quantile_uniform``) and are scaffolded otherwise, ``feature_shuffle`` onto
its column shuffler, and ``bag_size`` is scaffolded as the paper's bagged
LimiX-2 was -- one member per bag, running one of upstream's pipelines with
its seeds and column shuffle and standardizing the target on its own bag,
members mixed as densities. LimiX-2 was pretrained on contexts of up to
about 20,000 rows, and a :class:`~lazy.models.ContextSizeWarning` says so
when a member's context is larger: the whole context unbagged, or each bag
when ``bag_size`` itself exceeds 20,000 rows.

Built with StableAI LimiX. The code and weights are released under the Stable
AI Technology Co., Ltd. License 1.0 (Apache-2.0 with attribution terms);
see :data:`lazy.CHECKPOINTS`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import functools
from importlib import util
import math
import pathlib
import types
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import special
from sklearn import preprocessing

from lazy import _typing
from lazy import _warnings
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _bucket_head
from lazy.models import _device
from lazy.models import _differentiable
from lazy.models import _ensemble
from lazy.models import _limix_preprocess
from lazy.models import _limix_source
from lazy.models import _limix_stream
from lazy.models import _members
from lazy.models import _progress

__all__ = ["LimiXBarDistribution"]

# The largest share of free GPU memory the key/value caches may take.
_CACHE_MEMORY_FRACTION = 0.6

_RECIPES: dict[str, dict[str, Any]] = {
    "v2": {
        field.name: getattr(_limix_preprocess.RECIPE, field.name)
        for field in dataclasses.fields(_limix_preprocess.RECIPE)
    },
}
""":data:`lazy.models._limix_preprocess.RECIPE`, by the versions it was read
from upstream for: LimiX-2's first recipe. Upstream's default since its
commit 8f03878, a recipe of 32 members, is not ported. A new version joins
once its recipe is checked against upstream's.
"""


class LimiXBarDistribution(_ensemble.ContextEnsembleEstimator):
    """Target distributions from LimiX-2's bucket probabilities.

    Every feature is numeric. Upstream would treat a column with fewer than
    four distinct values as categorical (on contexts of 100 rows or more) and
    encode it; across the package no model infers categoricals, so LimiX does
    not either.

    Under ``transforms="auto"`` each member runs one of upstream's pipelines,
    pinned in :data:`lazy.models._limix_preprocess.RECIPE`: its constant and
    all-missing context columns dropped, then either a uniform quantile
    transform with the original columns and SVD components appended, or
    upstream's Yeo-Johnson (missing values imputed to the mean,
    standardized), then the column shuffle. Under an explicit
    ``transforms`` a member sees that transform and what LimiX cannot do
    without: the constant and all-missing columns dropped, and inside the
    network missing values replaced by the context mean (with an indicator),
    each column standardized on the context and clipped at 100 standard
    deviations. Either way the context targets are standardized (mean and
    sample standard deviation), as the buckets are in those units.

    The parameters every backend shares mean what :doc:`/guide/interface`
    states; each entry below adds only what differs on LimiX-2.

    Args:
        version: Which pinned LimiX checkpoint to load.
        n_estimators: Ensemble members. Under ``transforms="auto"`` they run
            whole blocks of upstream's eight pipelines, then any remainder
            split between its quantile and power pipelines (quantile first,
            and the odd one), so that any size keeps the recipe's mix: 3
            members are two quantile and one power, and 8, 16, 32 are
            upstream's recipe repeated.
        transforms: Per-member feature transforms. ``"auto"`` is upstream's
            recipe: four quantile members with the original columns and SVD
            components, four power members. ``none``, ``none+original`` and
            ``quantile_uniform`` run as LimiX's own steps, which are exactly
            those transforms; every other name is scaffolded. ``"limix"`` is
            not ``"auto"``: it has no SVD components, and its two transforms
            are the vocabulary's.
        feature_shuffle: Upstream's column shuffler, seeded per member as
            upstream seeds it, permuting every column a member's pipeline
            outputs (the original columns and SVD components among the rest)
            -- bagged members, and members with a subset of the columns
            (``max_features``), too.
        bag_size: Context rows per member. Above about 20,000 context rows
            LimiX-2 needs it: pass ``bag_size=20_000`` with enough members to
            cover the context (a larger bag warns, as a larger context
            does). Each bagged member is one of upstream's pipelines run
            alone on its bag, its transforms, clip and target
            standardization fitted there.
        kv_cache: Run the context through the network once, at fit, and let
            each chunk of queries attend to the result. Exact to the
            rounding of the precision in use; costs about 3 GB of GPU memory
            per member at 20,000 rows of DC1 (12 features). The caches may
            take 0.6 of the GPU memory the process may still allocate at
            fit. Unless every member's cache fits, no member is cached and
            the model warns, since a member run uncached needs memory beside
            the caches. Unless ``False``, the gradient methods of
            :func:`lazy.interp.explain` and an adapter's training also read
            a constant context from a cache, one member at a time.
        y_grid: Default output grid; the native grid is the 5,000 buckets,
            in full.
        device: Where to run. A CUDA device needs triton, which PyTorch
            installs on Linux only; any other device runs without it.
            Without triton, ``"cuda"`` raises ``ValueError``, and ``"auto"``
            runs on the CPU with a warning.
        random_state: The ensemble's seed. A group of members is run with
            the seed of its first member, ``i``, drawn from
            ``SeedSequence([random_state, i])``, which seeds each member's
            rebalancing and shuffle as upstream's ``seed`` does, and its
            feature positional embedding.
        chunk_size: Query rows per forward pass; exact up to float rounding.
        softmax_temperature: Divides the bucket logits before the softmax.
            ``"auto"`` is 0.9, upstream's default and the value LimiX-2 was
            released with.
        mixed_precision: On CUDA, the network under ``torch.autocast``
            (float16), as upstream does, with the key/value cache held in
            that precision.
        outlier_threshold: Scaffolded ahead of each member's pipeline
            (:class:`~lazy.models._transforms.SoftClip`): LimiX-2 has no clip
            of its own (upstream's ``outlier_remove_std`` is never used).
            ``"auto"`` is off under any ``transforms``, as None is.
        progress: A progress bar over the query rows.
        verbose: Print log messages to stdout.
        task: ``"auto"``, ``"regression"`` or ``"classification"``; the
            classification head takes up to 10 classes.
        class_shuffle: Whether each member sees a balanced class
            permutation (``False`` gives identity permutations).
        class_prior: Target class prior for classifiers: ``"context"`` (the
            default), ``"uniform"``, a mapping ``{label: weight}``, or a
            sequence of weights matching ``classes_``.

    Attributes:
        grid_: The resolved default output grid.
        native_grid_: The native grid: the buckets, mapped to the target's
            units with each member group's target mean and standard
            deviation, and merged; under bagging, the union of every
            member's buckets.
        checkpoint_: The pinned checkpoint file, a :class:`pathlib.Path`.
        provenance_: Which weights, code and ensemble answered, as a dict;
            ``limix_pipelines`` lists each member's pipeline token.
        handles_: Every fitted member group.
        borders_: The buckets' borders in standardized units, shape
            (``n_buckets_`` + 1,).
        n_buckets_: How many buckets the network predicts.
        n_context_: Context rows ``fit`` was given.

    Examples:
        >>> est = LimiXBarDistribution(bag_size=20_000, n_estimators=32)
        >>> est.recommended_max_context
        20000
    """

    backend = "limix"
    display_name = "LimiX"
    method_note = "Bucket masses of LimiX-2's 5,000-bucket head."
    extra = "limix"
    native_output = "histogram"
    # The network reads NaN itself, with a mask, as predict gives it.
    differentiable_missing = True
    native_transforms = _limix_preprocess.NATIVE_TRANSFORMS
    # None: the recipe depends on the ensemble's size (whole blocks of
    # upstream's eight, then a balanced remainder), so _fit_group picks each
    # auto member's pipeline by its index.
    auto_tokens = None
    supports_native_bagging = False
    member_combination = "mixture"
    kv_cache_modes = (True, False)
    kv_cache_rtol = 1e-4  # Float rounding: the cached rows batch differently.
    # LimiX-2 clips no outliers; outlier_threshold is scaffolded by SoftClip.
    native_outlier_clipping = False
    native_categorical = False
    # LimiX's own shuffler permutes the columns its pipeline outputs, the
    # original columns and the SVD components among the rest, as upstream
    # does, so a member that runs on its own shuffles natively too.
    native_feature_shuffle = True
    recommended_max_context = 20_000
    recipes = _RECIPES
    max_classes = dict.fromkeys(_RECIPES, 10)
    # LimiXPredictor's default, the value LimiX-2 was released with.
    softmax_temperature_key = "softmax_temperature"
    # No outlier_threshold_key: LimiX-2 clips nothing. LimiXPredictor stores
    # outlier_remove_std and never reads it, and the checkpoint's encoder has
    # remove_outliers off.

    # Why the members run without their key/value caches.
    _uncached_reason: str | None

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        version: str = "v2",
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

    # -- the per-backend interface -------------------------------------------

    def _import_backend(self) -> types.ModuleType:
        try:
            import torch  # noqa: PLC0415, F401 - an optional, heavy extra.
        except ImportError as error:
            if (error.name or "").partition(".")[0] != "torch":
                raise  # torch is there but broken: its own error says how.
            raise _limix_source.missing_dependency("torch") from error
        return _limix_source.load().loading

    @classmethod
    def prefetch(cls, version: str, *, download: bool = True) -> None:
        """Fetches LimiX's source, which is not on PyPI, beside the weights.

        Args:
            version: The model version; every version runs the same source.
            download: Whether to download the source when nothing else has
                it (:func:`lazy.models._limix_source.locate`).

        Raises:
            ImportError: If no source is found or can be downloaded.
        """
        del version  # Unused: one source serves every version.
        _limix_source.locate(download=download)

    @classmethod
    def setup(cls, *, dry_run: bool) -> bool:
        """Downloads LimiX's source into the cache, if nothing else has it.

        The source is not on PyPI, so this downloads it
        (:func:`lazy.models._limix_source.fetch`), which a model otherwise
        does on first use; running it ahead warms the cache before going
        offline.

        Args:
            dry_run: Say what would be downloaded, and download nothing.

        Returns:
            Whether the source is there, or would be after a dry run.
        """
        if any(
            util.find_spec(name) is None for name in ("einops", "kditransform")
        ):
            print(
                "LimiX-2: not installed, skipped ('lazy-tfm[limix]' adds it)."
            )
            return True
        try:
            source = _limix_source.locate(download=False)
        except ImportError:
            print(
                f"LimiX-2: downloading its source from {_limix_source.ARCHIVE}"
            )
            if dry_run:
                return True
            try:
                source = _limix_source.locate()
            except ImportError as error:
                print(f"LimiX-2: {error}")
                return False
        print(f"LimiX-2: source at {source.root} ({source.origin}).")
        return True

    def _load_checkpoint(self) -> None:
        super()._load_checkpoint()
        source = _limix_source.load().source
        self.provenance_ = {
            **self.provenance_,
            "source_commit": source.commit,
            "package": source.package,
            "source_origin": source.origin,
            "attribution": "Built with StableAI LimiX",
        }
        network = self._network()
        if not self._classifies():
            self.borders_ = np.asarray(
                network._reg_borders.detach().cpu().numpy(),  # noqa: SLF001 - no public accessor upstream.
                dtype=np.float64,
            )
            self.n_buckets_ = int(self.borders_.size - 1)

    def _before_fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        del X, y  # Unused: only the reason for no caches is reset.
        self._uncached_reason = None

    @_ensemble.own_precision()
    def _fit_classes(self, X: Any, y: _typing.IntArray) -> None:
        self._uncached_reason = None
        super()._fit_classes(X, y)
        if self.n_classes_ > 1:
            self._after_fit()

    def _after_fit(self) -> None:
        tokens: dict[int, str] = {}
        for group, handle in self._iter_group_handles():
            if not handle["members"]:
                continue
            for member, entry in zip(
                group.members, handle["members"], strict=True
            ):
                tokens[member.index] = entry["pipeline"].token
        pipelines: dict[str, Any] = {
            "limix_pipelines": [tokens[index] for index in sorted(tokens)]
        }
        self.provenance_ = {**self.provenance_, **pipelines}
        if self.kv_cache_:
            self._cache_members()
        self._warn_if_uncached()

    def _group_member_specs(
        self, group: _members.MemberGroup
    ) -> tuple[tuple[str, ...], list[tuple[int, int]]]:
        """The pipeline tokens and seeds for each member in ``group``."""
        recipe = _limix_preprocess.auto_tokens(self._n_members())
        tokens = group.native_transforms or tuple(
            recipe[member.index] for member in group.members
        )
        seeds = _limix_preprocess.member_seeds(group.seed, group.n_members)
        return tokens, list(seeds)

    def _fit_class_group(
        self,
        X: _typing.FloatArray,
        y: _typing.IntArray,
        group: _members.MemberGroup,
    ) -> Any:
        present = np.unique(y)
        if present.size == 1:
            return {"members": [], "constant_class": int(present[0])}
        _, local_y = np.unique(y, return_inverse=True)
        scaler, scaled_X = _fit_cls_scaler(X)
        tokens, seeds = self._group_member_specs(group)
        permutations = _class_permutations(
            group.n_members,
            len(present),
            group.seed,
            shuffle=self.class_shuffle,
        )
        members = []
        for token, member_seed, permutation in zip(
            tokens, seeds, permutations, strict=True
        ):
            pipeline = _limix_preprocess.MemberPipeline(
                token, member_seed, shuffle=group.feature_shuffle
            ).fit(scaled_X)
            member = _limix_stream.Member(
                pipeline.transform(scaled_X),
                permutation[local_y].astype(np.float32),
                seed=group.seed,
                task="classification",
            )
            members.append(
                {
                    "pipeline": pipeline,
                    "member": member,
                    "cache": None,
                    "use_cache": False,
                    "permutation": permutation,
                }
            )
        return {"members": members, "present": present, "scaler": scaler}

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> Any:
        mean, std = _standardisation(y)
        _bucket_edges(self.borders_, mean, std)  # Fails early if they merge.
        tokens, seeds = self._group_member_specs(group)
        members = []
        for token, member_seed in zip(tokens, seeds, strict=True):
            pipeline = _limix_preprocess.MemberPipeline(
                token, member_seed, shuffle=group.feature_shuffle
            ).fit(X)
            member = _limix_stream.Member(
                pipeline.transform(X), (y - mean) / std, seed=group.seed
            )
            members.append(
                {
                    "pipeline": pipeline,
                    "member": member,
                    "cache": None,
                    "use_cache": False,
                }
            )
        return {"members": members, "mean": mean, "std": std}

    def _predict_class_group(
        self, handle: Any, X: _typing.FloatArray
    ) -> _typing.FloatArray:
        full = np.full((len(X), self._group_n_classes()), -np.inf)
        if "constant_class" in handle:
            full[:, handle["constant_class"]] = 0.0
            return full
        present = handle["present"]
        scaled_X = _apply_cls_scaler(handle["scaler"], X)
        temperature = self._temperature()
        member_log_probs = []
        for entry in handle["members"]:
            logits = self._member_logits(entry, scaled_X)[:, : len(present)]
            scaled = logits.astype(np.float64) / temperature
            reordered = scaled[..., entry["permutation"]]
            member_log_probs.append(special.log_softmax(reordered, axis=-1))
        pooled = special.logsumexp(member_log_probs, axis=0) - np.log(
            len(member_log_probs)
        )
        full[:, present] = pooled
        return full

    def _predict_group(
        self, handle: Any, X: _typing.FloatArray
    ) -> distributions.HistogramDistribution:
        masses = np.zeros((len(X), self.n_buckets_))
        for entry in handle["members"]:
            masses += self._member_probabilities(entry, X)
        masses /= len(handle["members"])
        edges = _bucket_edges(self.borders_, handle["mean"], handle["std"])
        return distributions.HistogramDistribution(edges, masses)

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
        del context_moves
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        full = torch.full(
            (len(query), self._group_n_classes()),
            -math.inf,
            dtype=torch.float64,
        )
        present, local_y = np.unique(y, return_inverse=True)
        if present.size < 2:
            full[:, int(present[0])] = 0.0
            return _differentiable.TorchCategorical(full, ordered=self.ordered_)
        temperature = self._temperature()
        network = self._network()
        _differentiable.frozen(network)
        # Scale identically to _fit_class_group (_cls_scaled) in float32,
        # keeping the computation on the CPU autograd graph.
        context, scaled_query = _cls_scaled_torch(
            X.cpu().double(), query.cpu().double()
        )
        values = context.detach().numpy()
        cached = self._caches_context(X) and _limix_stream.cache_supported(
            network
        )
        entries = handle["members"]
        permutations = (
            [entry["permutation"] for entry in entries]
            if len(present) == len(handle["present"])
            else _class_permutations(
                group.n_members,
                len(present),
                group.seed,
                shuffle=self.class_shuffle,
            )
        )
        log_probabilities = []
        for run in _differentiable.member_runs(
            members, len(entries), group.n_members
        ):
            entry = entries[run]
            fitted = entry["pipeline"]
            pipeline = _limix_preprocess.MemberPipeline(
                fitted.token, fitted.seeds, shuffle=fitted.shuffle
            ).fit(values)
            member_context, member_query = pipeline.forward(
                context, scaled_query
            )
            permutation = permutations[run]
            target = permutation[local_y].astype(np.float32)
            forward = self._graph_forward(
                entry, member_context, target, cached=cached
            )
            logits = forward(
                network,
                member_context,
                target,
                member_query,
                seed=entry["member"].seed,
                mixed_precision=self.mixed_precision_,
                task="classification",
            )[:, : len(present)]
            scaled = logits.cpu().double() / temperature
            log_probabilities.append(
                scaled[..., permutation].log_softmax(dim=-1)
            )
        full[:, present] = _differentiable.mean_of_softmaxes(log_probabilities)
        return _differentiable.TorchCategorical(full, ordered=self.ordered_)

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
    ) -> _differentiable.TorchHistogram:
        """The group's members, on the graph; see the base class.

        Each member's pipeline is fitted again on the context passed, so
        that its views follow a context that moves, and its views of both
        tables are upstream's, with the gradient of the same steps in torch
        (:meth:`lazy.models._limix_preprocess.MemberPipeline.forward`). The
        network runs each member with the member's seed, as ``predict``
        does, and the members' probabilities are averaged, as
        :meth:`_predict_group` averages them.
        """
        # Unused: each member's pipeline holds its recipe, and is fitted
        # again on X, moved or not.
        del context_moves
        mean, std = _standardisation(y)
        edges = _bucket_edges(self.borders_, mean, std)
        target = (y - mean) / std
        temperature = self._temperature()
        network = self._network()
        _differentiable.frozen(network)
        # On the CPU in float64, as upstream's pipelines run in numpy.
        context, query = X.cpu().double(), query.cpu().double()
        values = context.detach().numpy()
        # A context that needs no gradient is prefilled once per member,
        # without autograd, and the graph holds the queries alone.
        cached = self._caches_context(X) and _limix_stream.cache_supported(
            network
        )
        entries = handle["members"]
        log_probabilities = []
        for run in _differentiable.member_runs(
            members, len(entries), group.n_members
        ):
            entry = entries[run]
            fitted = entry["pipeline"]
            pipeline = _limix_preprocess.MemberPipeline(
                fitted.token, fitted.seeds, shuffle=fitted.shuffle
            ).fit(values)
            member_context, member_query = pipeline.forward(context, query)
            forward = self._graph_forward(
                entry, member_context, target, cached=cached
            )
            logits = forward(
                network,
                member_context,
                target,
                member_query,
                seed=entry["member"].seed,
                mixed_precision=self.mixed_precision_,
            )
            log_probabilities.append(
                # On the CPU, in float64, which an Apple GPU lacks.
                (logits.cpu().double() / temperature).log_softmax(-1)
            )
        return _differentiable.TorchHistogram(
            edges, _differentiable.mean_of_softmaxes(log_probabilities)
        )

    def _graph_forward(
        self,
        entry: dict[str, Any],
        x: Any,
        y: npt.NDArray[np.floating[Any]],
        *,
        cached: bool,
    ) -> Callable[..., Any]:
        """The member's network on the graph, with its context's cache or not.

        Args:
            entry: The member, as :meth:`_fit_group` records it.
            x: The member's view of the pass's context, a torch tensor of
                shape (n_rows, n_features).
            y: The pass's standardized targets, shape (n_rows,).
            cached: Whether the pass may encode the context once.

        Returns:
            :func:`_limix_stream.forward_graph_cached`, with the cache that
            fit keeps when the context is fit's, or
            :func:`_limix_stream.forward_graph`.
        """
        if not cached:
            return _limix_stream.forward_graph
        return functools.partial(
            _limix_stream.forward_graph_cached,
            cache=self._fitted_cache(entry, x, y),
        )

    def _fitted_cache(
        self, entry: dict[str, Any], x: Any, y: npt.NDArray[np.floating[Any]]
    ) -> list[Any] | None:
        """The member's cache from fit, if the pass gives it fit's context.

        Args:
            entry: The member, as :meth:`_fit_group` records it.
            x: The member's view of the pass's context, a torch tensor of
                shape (n_rows, n_features).
            y: The pass's standardized targets, shape (n_rows,).

        Returns:
            The cache, or None if the member has none or its context
            differs from the pass's in any value.
        """
        member = entry["member"]
        if not (self.kv_cache_ and entry["use_cache"]):
            return None
        same = (
            x.shape == member.x.shape
            and np.array_equal(
                x.detach().numpy().astype(member.x.dtype),
                member.x,
                equal_nan=True,
            )
            and np.array_equal(y, member.y)
        )
        return entry["cache"] if same else None

    def _differentiates_own_recipe(self) -> bool:
        # The pass runs every pipeline of LimiX's (_limix_preprocess.PIPELINES),
        # and LimiX-2 has no clip of its own.
        return True

    def _native_grid(self) -> grid_lib.Grid:
        # Fit has checked that no group's buckets merge.
        return _bucket_head.native_grid(
            _bucket_head.bucket_edges(
                self.borders_, handle["mean"], handle["std"]
            )
            for handle in self.handles_
        )

    def _progress_postfix(
        self, dist: distributions.Distribution
    ) -> dict[str, Any]:
        del dist  # Unused: the bucket count is fixed at fit.
        return {"buckets": self.n_buckets_}

    # -- the network ---------------------------------------------------------

    def _network_loader(self) -> tuple[str, Callable[..., Any]]:
        """The network's precision and loader; see :meth:`_network`.

        Every fit with the same checkpoint and device runs on one network:
        it holds nothing between calls, the key/value caches being each
        member's own. The weights are float32 whatever ``mixed_precision``
        says, which only autocasts.
        """
        return "float32", _limix_stream.load_network

    def _device_problem(self, device: str) -> str | None:
        """Refuses CUDA without triton; see the base class's hook."""
        if device.startswith("cuda") and not _limix_source.has_triton():
            return "it needs triton on CUDA; install triton"
        return None

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> Any:
        """Reads the network from the checkpoint; see :meth:`_network`."""
        self._log(f"loading LimiX network from {checkpoint}")
        return load(checkpoint, self.device_)

    def _cache_members(self) -> None:
        """Caches every member's context if all the caches fit, else none.

        The caches may take a share of the device memory measured before
        the first of them. A member without a cache runs its context with
        each chunk of queries and needs memory beside the caches held, so
        the members are cached all together or not at all.
        """
        network = self._network()
        if not _limix_stream.cache_supported(network):
            self.kv_cache_ = False
            self._uncached_reason = (
                "this checkpoint's layer layout is not supported"
            )
            return
        entries = []
        for handle in self.handles_:
            entries.extend(handle["members"])
        if not entries:
            return
        dtype = _cache_dtype(network, mixed_precision=self.mixed_precision_)
        needed = sum(
            _limix_stream.cache_bytes(
                network,
                len(entry["member"].y),
                entry["member"].x.shape[1],
                dtype,
            )
            for entry in entries
        )
        free = _free_device_memory(network)
        if free is not None and needed > _CACHE_MEMORY_FRACTION * free:
            for entry in entries:
                entry["use_cache"] = False
            self._uncached_reason = (
                f"the caches need {needed / 1e9:.1f} GB and the process had "
                f"{free / 1e9:.1f} GB available"
            )
            return
        for entry in entries:
            entry["cache"] = _limix_stream.prefill(
                network, entry["member"], mixed_precision=self.mixed_precision_
            )
            entry["use_cache"] = True

    def _pickled_handle(self, handle: dict[str, Any]) -> dict[str, Any]:
        """A group without its members' caches."""
        members = [{**entry, "cache": None} for entry in handle["members"]]
        return {**handle, "members": members}

    def _rebuild_caches(self) -> None:
        """Records the members' caches again, within a fresh memory budget.

        Safe to run again after a failure: the caches a failed run recorded
        are dropped first, so that the budget is measured without them.
        """
        if not self.kv_cache_:
            return
        partial = False
        for handle in self.handles_:
            for entry in handle["members"]:
                partial = partial or entry["cache"] is not None
                entry["cache"] = None
        if partial:
            _release_device_memory(self._network())
        self._uncached_reason = None
        self._cache_members()
        self._warn_if_uncached()

    def _warn_if_uncached(self) -> None:
        """Says, once, how many members run without their cache, and why."""
        entries = []
        for handle in self.handles_:
            entries.extend(handle["members"])
        if not entries:
            return
        uncached = sum(not entry["use_cache"] for entry in entries)
        if self._uncached_reason is None or not uncached:
            return
        if uncached == len(entries):
            self.kv_cache_ = False
            off: dict[str, Any] = {"kv_cache": False}
            self.provenance_ = {**self.provenance_, **off}
        _warnings.warn(
            f"LimiX is predicting {uncached} of its {len(entries)} members "
            f"without the key/value cache ({self._uncached_reason}), so every "
            "chunk of queries re-runs their context. The answers are the "
            "same; pass kv_cache=False to silence this. A smaller bag_size "
            "or fewer n_estimators needs less memory and runs faster, but "
            "changes the answers.",
            _ensemble.PerformanceWarning,
        )

    def _member_logits(
        self, entry: dict[str, Any], X: _typing.FloatArray
    ) -> _typing.FloatArray:
        """One member's raw logits for some query rows."""
        network = self._network()
        member = entry["member"]
        queries = entry["pipeline"].transform(X)
        if self.kv_cache_ and entry["use_cache"]:
            return _limix_stream.decode(
                network,
                member,
                entry["cache"],
                queries,
                mixed_precision=self.mixed_precision_,
            )
        return _limix_stream.forward(
            network, member, queries, mixed_precision=self.mixed_precision_
        )

    def _member_probabilities(
        self, entry: dict[str, Any], X: _typing.FloatArray
    ) -> _typing.FloatArray:
        """One member's bucket probabilities for some query rows."""
        logits = self._member_logits(entry, X)
        return _bucket_head.softmax(
            logits.astype(np.float64), self._temperature()
        )

    def __reduce__(self) -> tuple[Any, ...]:
        """Pickles through :func:`_unpickle`, which loads LimiX's code first.

        A fitted model's state holds upstream's preprocessing objects, whose
        classes live under the private alias ``lazy.models._limix_ext``; a
        fresh process has to load LimiX's source before it can find them.
        """
        fitted = "handles_" in self.__dict__
        return (_unpickle, (type(self), fitted), self.__getstate__())


def _unpickle(
    cls: type[LimiXBarDistribution], fitted: bool
) -> LimiXBarDistribution:
    """An empty estimator to restore a pickle into.

    Args:
        cls: The estimator's class.
        fitted: Whether the pickled estimator was fitted, so that its state
            refers to LimiX's code, which is then loaded first.

    Returns:
        An uninitialized instance of ``cls``; pickle sets its state.
    """
    if fitted:
        _limix_source.load()
    return cls.__new__(cls)


def _class_permutations(
    n_members: int, n_classes: int, seed: int, *, shuffle: bool
) -> list[_typing.IntArray]:
    """Permutations mapping local class indices to network slots per member.

    Follows upstream ``LimiXPredictor._predict_cls`` balanced sampling when
    ``shuffle`` is true, and returns the identity order otherwise.
    """
    if not shuffle:
        return [np.arange(n_classes, dtype=np.intp) for _ in range(n_members)]
    rng = np.random.default_rng(seed)
    shufflings = np.argsort(rng.random((n_members * 3, n_classes)), axis=1)
    unique = np.unique(shufflings, axis=0)
    balance_count = n_members // len(unique)
    permutations: list[_typing.IntArray] = []
    for row in unique:
        permutations.extend([row] * balance_count)
    remainder = n_members % len(unique)
    if remainder > 0:
        permutations.extend(
            unique[i] for i in rng.choice(len(unique), size=remainder)
        )
    return permutations


def _standardisation(y: _typing.FloatArray) -> tuple[float, float]:
    """Upstream's target scaling, as a tuple (mean, sample std or 1)."""
    y = np.asarray(y, dtype=np.float64)
    ddof = _limix_preprocess.RECIPE.target_ddof
    if y.min() == y.max():  # Its std may round to 1e-17, not to 0.
        return float(y[0]), 1.0
    std = float(y.std(ddof=ddof)) if y.size > ddof else 0.0
    return float(y.mean()), std if std > 0 else 1.0


def _bucket_edges(
    borders: _typing.FloatArray, mean: float, std: float
) -> _typing.FloatArray:
    """The buckets' borders in the target's units, checked not to merge.

    The checkpoint's borders are increasing, as a bar distribution's must
    be, so the shared non-decreasing rule changes none of them, and a merge
    shows as fewer distinct edges than borders.

    Args:
        borders: The borders in standardized units, shape (n_buckets + 1,).
        mean: The context targets' mean.
        std: Their standard deviation.

    Returns:
        ``borders * std + mean``, made non-decreasing, the same shape.

    Raises:
        ValueError: If the spread is so small against the mean that float64
            cannot tell neighbouring borders apart.
    """
    edges = _bucket_head.bucket_edges(borders, mean, std)
    if np.unique(edges).size < np.unique(borders).size:
        raise ValueError(
            f"the target's spread (standard deviation {std:.3g}) is too "
            f"small against its mean ({mean:.3g}): LimiX's buckets would "
            "be narrower than float64 resolves there and merge. Centre or "
            "rescale the target before fitting, e.g. fit y - y.mean() and "
            "add it back to the predictions."
        )
    return edges


def _cache_dtype(network: Any, *, mixed_precision: bool) -> Any:
    """The dtype the cache is held in: autocast's on CUDA, else float32."""
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    device = next(network.parameters()).device
    if mixed_precision and device.type == "cuda":
        return torch.float16
    return torch.float32


def _release_device_memory(network: Any) -> None:
    """Returns the memory PyTorch holds unused on the network's GPU."""
    _device.release_memory(next(network.parameters()).device)


def _fit_cls_scaler(
    X: _typing.FloatArray,
) -> tuple[tuple[Any, npt.NDArray[np.bool_]], _typing.FloatArray]:
    """Fits upstream's classification ``MinMaxScaler`` on non-empty columns."""
    return _cls_scaled(None, X)


def _apply_cls_scaler(
    state: tuple[Any, npt.NDArray[np.bool_]], X: _typing.FloatArray
) -> _typing.FloatArray:
    """Applies the fitted classification ``MinMaxScaler`` and casts float32."""
    return _cls_scaled(state, X)[1]


def _cls_scaled(
    state: tuple[Any, npt.NDArray[np.bool_]] | None, X: _typing.FloatArray
) -> tuple[tuple[Any, npt.NDArray[np.bool_]], _typing.FloatArray]:
    """Fits (``state is None``) or applies classification ``MinMaxScaler``."""
    values = np.asarray(X, dtype=np.float64)
    if state is None:
        finite_col = ~np.isnan(values).all(axis=0)
        scaler = preprocessing.MinMaxScaler() if finite_col.any() else None
        transform = scaler.fit_transform if scaler is not None else None
    else:
        scaler, finite_col = state
        transform = scaler.transform if scaler is not None else None
    if finite_col.all() and transform is not None:
        scaled = transform(values)
    else:
        scaled = np.full(values.shape, np.nan, dtype=np.float64)
        if transform is not None:
            scaled[:, finite_col] = transform(values[:, finite_col])
    return (scaler, finite_col), np.asarray(scaled, dtype=np.float32)


def _cls_scaled_torch(context: Any, query: Any) -> tuple[Any, Any]:
    """Differentiable twin of :func:`_cls_scaled` in float32 via CPU float64.

    Matches :func:`_cls_scaled` on every finite column (skipping all-NaN
    columns and pinning constant-column divisors to 1.0) while preserving
    exact gradients through both tables.
    """
    import torch  # noqa: PLC0415 - torch comes with the extra.

    present_ctx = ~context.isnan()
    finite_col = present_ctx.any(dim=0)
    if not bool(finite_col.any()):
        return context.float().double(), query.float().double()
    cols = torch.nonzero(finite_col, as_tuple=True)[0]
    c_sub = context[:, cols]
    q_sub = query[:, cols]
    c_mask = present_ctx[:, cols]
    q_mask = ~q_sub.isnan()
    col_min = torch.where(c_mask, c_sub, torch.inf).min(dim=0).values
    col_max = torch.where(c_mask, c_sub, -torch.inf).max(dim=0).values
    spread = col_max - col_min
    scale = torch.where(spread == 0, torch.ones_like(spread), spread)
    fitted_state, _ = _cls_scaled(None, context.detach().numpy())
    scaler, _ = fitted_state
    if scaler is not None:
        expected_range = np.where(
            scaler.data_range_ == 0.0, 1.0, scaler.data_range_
        )
        col_min = _differentiable.pinned(scaler.data_min_, col_min)
        scale = _differentiable.pinned(expected_range, scale)
    scaled_c = torch.where(
        c_mask, (torch.where(c_mask, c_sub, 0.0) - col_min) / scale, torch.nan
    )
    scaled_q = torch.where(
        q_mask, (torch.where(q_mask, q_sub, 0.0) - col_min) / scale, torch.nan
    )
    if bool(finite_col.all()):
        return scaled_c.float().double(), scaled_q.float().double()
    out_c = torch.full_like(context, torch.nan)
    out_q = torch.full_like(query, torch.nan)
    out_c[:, cols] = scaled_c
    out_q[:, cols] = scaled_q
    return out_c.float().double(), out_q.float().double()


def _free_device_memory(network: Any) -> int | None:
    """Free bytes on the network's GPU, or None on CPU."""
    return _device.free_memory(next(network.parameters()).device)
