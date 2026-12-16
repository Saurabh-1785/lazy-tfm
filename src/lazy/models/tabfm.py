# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Densities from TabFM's in-context classifier, as a bin hierarchy.

TabFM (Google, 2026) is an in-context tabular foundation model: it is never
trained on your data, it reads labeled rows as context and answers queries
against them. Its classifier handles at most ten classes, which is far short
of the resolution a conditional density needs, so :class:`TabFMHistogram`
builds the density as a two-level hierarchy of *equal-mass* bins of the target:

* one classifier over ``n_coarse_bins`` quantile bins of the context values;
* one classifier per coarse bin over ``n_fine_bins`` quantile bins inside it,
  with only that bin's context rows as context.

Then ``P(bin | x) = P(coarse | x) * P(fine | coarse, x)``: a
:class:`~lazy.distributions.HistogramDistribution` over the equal-mass bins.
With ``n_dither > 1`` the whole hierarchy is repeated with the bin edges
shifted in quantile space and the results mixed with equal weights (a
:class:`~lazy.distributions.MixtureDistribution`) -- an averaged shifted
histogram, which removes the edge artifacts a single binning leaves behind.
The bins span the constructor grid's range, or the training values'; they
never depend on the grid a prediction is asked on. The native grid is the
union of every dither's edges.

Under ``"auto"`` (the default for both levels) the bin counts follow the
context: :func:`auto_bin_count` gives each level about ``sqrt(n / 5)`` bins,
so a final bin holds about five context rows, and every context of 500 rows
or more gets 10 x 10. Fewer rows per bin than that make the histogram
overconfident, with spikes where the few rows of a bin happen to fall. With
``"grid"`` at both levels, a constructor ``y_grid`` of at most 100 bins
replaces the equal-mass bins altogether: its own bins are the fine classes,
grouped into runs of at most ten for the coarse level, and the density lives
on that grid as it is.

The uniform features map onto TabFM's own machinery: ``kv_cache`` onto the
streaming prefill/decode path (:mod:`lazy.models._icl_stream`),
``feature_shuffle`` and the transforms it has onto its classifier's own
shuffles and ``norm_methods``, ``bag_size`` onto its members' own rows (lazy's
bags, handed to each classifier's members), ``outlier_threshold`` onto its soft
clip and ``mixed_precision`` onto its bfloat16 weights. The rest of TabFM's
recipe is pinned here, so the installed tabfm's defaults decide nothing.

Because the bins are equal-mass they are narrow where the targets are crowded,
so in the busy part of the distribution they are routinely *narrower* than
the output bin.
Mapping them onto the output grid is therefore done by exact, mass-conserving
integration (:meth:`~lazy.distributions.HistogramDistribution.on_grid`),
not by sampling the density at the output bin centers, which would drop whole
bins and lose probability.

The ten-class limit constrains the hierarchy, never the output: ``y_grid`` can
have any number of bins, at any spacing, over any range.

There is deliberately no post-processing stage. There is no probability
sharpening, since TabFM's class probabilities are already well calibrated in
sharpness, and no Gaussian smoothing, since a Gaussian narrower than the output
bin cannot change a density tabulated on it.
"""

from __future__ import annotations

import collections
from collections.abc import Callable, Sequence
import copy
from importlib import util
import inspect
import math
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from lazy import _typing
from lazy import _warnings
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _bucket_head
from lazy.models import _differentiable
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _icl_stream
from lazy.models import _install
from lazy.models import _members
from lazy.models import _progress

__all__ = [
    "AUTO_BINS",
    "GRID_BINS",
    "REPOSITORY_BUILD",
    "TabFMHistogram",
    "TabFMPerformanceWarning",
    "auto_bin_count",
    "grid_groups",
    "quantile_edges",
]


class TabFMPerformanceWarning(_ensemble.PerformanceWarning):
    """TabFM's prediction will be correct but far slower than it needs to be.

    Its own category so that it can be silenced on purpose --
    ``warnings.filterwarnings("ignore", category=TabFMPerformanceWarning)`` --
    without hiding anything else, and so that a test suite can assert it was
    raised.
    """


MAX_CLASSES = 10
"""TabFM's classifier ceiling, and hence the ceiling on each hierarchy level."""

AUTO_BINS = "auto"
"""The ``n_coarse_bins`` and ``n_fine_bins`` value that sizes equal-mass bins
from the context.
"""

GRID_BINS = "grid"
"""The ``n_coarse_bins`` and ``n_fine_bins`` value that takes the bins from the
constructor's grid.
"""

ROWS_PER_BIN = 5
"""Context rows per final bin that ``"auto"`` aims at."""

MAX_GRID_BINS = MAX_CLASSES * MAX_CLASSES
"""The most bins a constructor grid can have for its bins to be the classes: ten
groups of ten.
"""

# TabFM's own recipe, ``transforms="auto"``, written out here so that the
# installed upstream version cannot change it: the values TabFMClassifier
# defaults to, each passed explicitly.

AUTO_NORM_METHODS: tuple[str, ...] = ("none", "power")
"""The norm methods members cycle through under ``transforms="auto"``."""

AUTO_OUTLIER_THRESHOLD = 4.0
"""The soft outlier clip of the recipe, in standard deviations."""

AUTO_MAX_NUM_FEATURES = 500
"""Columns each member sees under the recipe; a wider table is subsampled."""

AUTO_SOFTMAX_TEMPERATURE = 0.9
"""The softmax temperature of the recipe: TabFMClassifier's default, the value
TabFM v1.0 was released with.
"""

_PINNED_CLASSIFIER_ARGS: dict[str, Any] = {
    # Each member sees the class labels cyclically shifted, undone on its
    # logits, which are then averaged before one softmax.
    "class_shift": True,
    "average_logits": True,
    # No calibration, no NNLS member weights, no appended feature crosses or
    # SVD features: the default TabFMClassifier, not its "ensemble" preset.
    "binary_calibration_method": None,
    "multiclass_calibration_method": None,
    "enable_nnls": False,
    "n_feature_crosses": 0,
    "n_svd_features": 0,
    # Inert: no column is categorical, and the steps above are off. Pinned
    # so that nothing is left to upstream.
    "permute_categorical": False,
    "cat_encoder_mode": "appearance",
    "total_svd_pool": None,
    "num_folds_for_cv": 5,
    "nnls_beta": 0.75,
    "calibration_lambda": 1e-2,
    "min_rows_for_single_val_split": 2000,
    "verbose": False,
}
"""Every other TabFMClassifier argument, pinned to the recipe's value."""

_RECIPES: dict[str, dict[str, Any]] = {
    "v1.0": {
        "norm_methods": AUTO_NORM_METHODS,
        "outlier_threshold": AUTO_OUTLIER_THRESHOLD,
        "max_num_features": AUTO_MAX_NUM_FEATURES,
        "softmax_temperature": AUTO_SOFTMAX_TEMPERATURE,
        **_PINNED_CLASSIFIER_ARGS,
    },
}
"""The recipe above, by the versions it was read from upstream for. A new
version joins once its recipe is checked against upstream's.
"""
# v1.1 is a smaller network in the same architecture, for the same
# TabFMClassifier: upstream gives no setting of its own for it.
_RECIPES["v1.1"] = _RECIPES["v1.0"]


REPOSITORY_BUILD = (
    "tabfm[pytorch] @ git+https://github.com/google-research/tabfm"
    "@dc64ff2caf6c01685fb94fee0e10175615c74628"
)
"""The repository build of TabFM, with the KV-cache API, at the commit lazy was
validated on. PyPI refuses direct URLs in an extra, so ``lazy setup`` installs
it (:meth:`TabFMHistogram.setup`); pyproject.toml pins the same commit.
"""

# What `lazy setup` runs in a fresh interpreter to check the TabFM it just
# installed: the running process has already imported the old one.
_CHECK_BUILD = (
    "from lazy.models import _icl_stream; "
    "raise SystemExit(not _icl_stream.streaming_available())"
)

_SLOW_PATH_WARNING = (
    "the installed tabfm lacks part of the KV-cache API that lazy streams "
    "through (TabFM.prefill, TabFM.decode and the helpers listed in "
    "lazy.models._icl_stream.STREAMING_API; the PyPI releases 1.0.0 and "
    "1.0.1 lack it), so "
    "TabFMHistogram is falling back to upstream predict_proba, which "
    "re-encodes the training context for every chunk of query rows "
    "(lazy's uncached path took 47.4 s against 30.1 s cached for 10,000 "
    "context and 10,000 query rows, 1 member, on a GB10 GPU). The answers "
    "agree up to rounding; only the runtime differs. The repository build "
    "has the API; install it with\n"
    "    lazy setup\n"
    "Pass kv_cache=False to accept the slow path and silence this."
)


def auto_bin_count(n_context: int) -> int:
    """Bins per hierarchy level under ``"auto"``, for a context of this size.

    ``floor(sqrt(n_context / 5))``, between 2 and 10: the two levels then make
    about five context rows per final bin, and 500 rows or more give the
    full 10 x 10.

    Args:
        n_context: Context rows, at least 0.

    Returns:
        The bin count of each level.

    Examples:
        >>> [auto_bin_count(n) for n in (10, 100, 277, 499, 500, 10_000)]
        [2, 4, 7, 9, 10, 10]
    """
    # isqrt of the floor is the floor of the square root, exactly.
    root = math.isqrt(int(n_context) // ROWS_PER_BIN)
    return min(MAX_CLASSES, max(2, root))


def grid_groups(n_bins: int) -> _typing.IntArray:
    """Where the coarse groups of a matched grid start and end.

    The fewest consecutive runs of at most ten bins, as even in length as
    they can be: 25 bins make runs of 9, 8 and 8.

    Args:
        n_bins: The grid's bins, from 1 to 100.

    Returns:
        The group boundaries as bin indices, shape ``(n_groups + 1,)``, from
        0 to ``n_bins``.

    Examples:
        >>> grid_groups(25).tolist()
        [0, 9, 17, 25]
        >>> grid_groups(100).tolist()[:3]
        [0, 10, 20]
    """
    n_groups = -(-n_bins // MAX_CLASSES)
    sizes = [len(run) for run in np.array_split(np.arange(n_bins), n_groups)]
    return np.cumsum([0, *sizes])


def quantile_edges(
    values: npt.ArrayLike,
    n_bins: int,
    lo: float,
    hi: float,
    shift: float = 0.0,
) -> _typing.FloatArray:
    """Equal-mass bin edges over ``[lo, hi]``.

    Args:
        values: The values whose quantiles set the edges, shape
            ``(n,)``.
        n_bins: Number of bins.
        lo: The first edge, replacing the lowest quantile.
        hi: The last edge, replacing the highest quantile.
        shift: Moves the interior edges in quantile space, in bins, which is
            what dithering varies between repeats.

    Returns:
        Non-decreasing edges, shape ``(n_bins + 1,)``. With no values at all
        there are no quantiles to take, and the edges are evenly spaced.

    Examples:
        >>> quantile_edges(np.linspace(0, 1, 101), 2, 0.0, 1.0).tolist()
        [0.0, 0.5, 1.0]
        >>> quantile_edges([], 2, 0.0, 1.0).tolist()
        [0.0, 0.5, 1.0]
    """
    values = np.asarray(values, dtype=float)
    if not values.size:
        return np.linspace(lo, hi, n_bins + 1)
    levels = np.clip(
        np.linspace(0.0, 1.0, n_bins + 1) + shift / n_bins, 0.0, 1.0
    )
    edges = np.quantile(values, levels)
    edges[0], edges[-1] = lo, hi
    return np.maximum.accumulate(edges)


class TabFMHistogram(_ensemble.ContextEnsembleEstimator):
    """Target distributions from TabFM's classifier over a bin hierarchy.

    Each in-context stage -- the coarse level and every coarse bin's fine
    level -- is one ``TabFMClassifier`` of ``n_estimators`` members. Within a
    classifier the members' class-shift-corrected logits are averaged and
    divided by the temperature before one softmax (TabFM's own
    ``average_logits``); the levels multiply into bin probabilities; a
    group of members (one per scaffolded transform) and the dithers are then
    density mixtures, weighted by members and equally respectively. Every
    dither runs its classifiers with the same seeds -- the coarse level the
    group's seed, fine level ``j`` that seed plus ``1 + j`` -- so dithers
    differ only by their bin edges. The bin edges are the whole context's,
    for every group and every bag.

    Every ``TabFMClassifier`` argument is set by lazy, none left to the
    installed tabfm. What TabFM still does to the features under any
    ``transforms``: mean-impute missing numeric values (dropping an all-missing
    column), drop constant columns, and standardize each column (clipped
    to +-100); under ``transforms="auto"`` the recipe adds the Yeo-Johnson
    members, the 4-sigma soft clip and, above 500 columns, a random
    500-column subset per member.

    The parameters every backend shares mean what :doc:`/guide/interface`
    states; each entry below adds only what differs on TabFM.

    Args:
        version: Which pinned TabFM checkpoint to load.
        n_estimators: Ensemble members per classifier; each sees its own
            column order and class shift, and more of them reduce member
            noise.
        transforms: Per-member feature transforms. ``"auto"`` is TabFM's own
            recipe, pinned in lazy: members alternate ``none`` and ``power``.
            ``none`` and ``power`` are TabFM's own ``norm_methods``, which
            equal lazy's (TabFM applies them after its standardization); the
            rest are scaffolded, each as a hierarchy of its own, because
            TabFM's namesakes differ (its ``robust`` scales to unit variance,
            its ``quantile`` subsamples 10,000 rows, its ``quantile_rtdl``
            draws other noise). An explicit value also turns off the column
            subsampling.
        feature_shuffle: TabFM's ``feat_shuffle_method="random"``, else
            ``"none"``. Without it every member sees every column in the
            original order, however wide the table, unless ``max_features``
            gives it a subset. A member with a subset runs on its own, with
            lazy's permutation and without the recipe's 500-column cap:
            ``max_features`` sets its width.
        bag_size: Context rows per member. Member ``i`` sees lazy's bag
            ``i``, as on every model: its coarse-level member that bag, its
            member of fine level ``j`` the rows of the bag in coarse bin
            ``j`` (a coarse bin no bag reaches splits its probability over
            its fine bins as the context's rows fall in them). A member of
            TabFM's own transforms keeps its place in the classifier (its
            column order, class shift and the logit average), with its
            standardization, norm method and clip fitted on those rows; a
            member with a scaffolded transform is a hierarchy of its own on
            its bag. Members are run one at a time, whatever
            ``member_batch_size`` says, because their contexts differ in
            length.
        kv_cache: Prefill each member's context once and decode the queries
            against the cache, chunk by chunk (``True``; needs TabFM's
            repository build, and falls back with a
            :class:`TabFMPerformanceWarning` without it), or re-encode the
            context for every chunk of queries (``False``). Each classifier
            is fitted and its context prefilled inside every prediction
            call, so the cache serves the chunks of one call, not later
            calls. In float32 the two paths agree to float rounding. In
            bfloat16 on CUDA, whose kernels round differently for different
            batch shapes, they differ as any two bfloat16 runs do, each as
            far from a float32 run: a row's density by a few percent of its
            peak, and single bins by more. ``mixed_precision=False``
            removes the difference at a higher cost in time. Unless
            ``False``, the gradient methods of :func:`lazy.interp.explain`
            and an adapter's training also prefill a constant context.
        y_grid: Default output grid; the native grid is the union of every
            dither's bin edges. A constructor grid also sets the range the
            bins span; without one they span the training values. With
            ``"grid"`` bins, a constructor grid of at most 100 bins is
            matched: its bins become the classes, see ``n_coarse_bins``. A
            grid passed to a prediction only rebins the answer.
        device: Where to run.
        random_state: The ensemble's seed: a group's classifiers are seeded
            from its first member ``i``, ``SeedSequence([random_state, i])``
            (see the seeds above).
        chunk_size: Query rows per forward pass, on both paths: decoded
            against the cache at a time, or handed to the upstream
            ``predict_proba`` at a time when ``kv_cache=False``. The kernels
            batch differently, so on the CPU in float32 a row's answer
            changes by float rounding, and in bfloat16 on CUDA by the
            rounding ``kv_cache`` describes.
        softmax_temperature: Divides the member-averaged logits before the
            softmax. ``"auto"`` is TabFM's calibrated 0.9, deliberately
            not 1.0.
        mixed_precision: On CUDA, TabFM in bfloat16, the precision it was
            designed for (its weights cast at load); otherwise float32.
        outlier_threshold: TabFM's own two-pass soft clip of each
            standardized column
            (:class:`lazy.models._transforms.SoftClip`). ``"auto"`` is 4.0
            under ``transforms="auto"``; None passes TabFM an infinite
            threshold, which makes its clip the identity.
        n_coarse_bins: Classes at the first hierarchy level: an int from 2
            to 10, ``"auto"`` or ``"grid"``. An int gives equal-mass bins,
            and so does ``"auto"``, with :func:`auto_bin_count` of the
            context size (about five context rows per final bin; 10 from 500
            rows up). ``"grid"``, which both levels must take together,
            needs a constructor ``y_grid`` of at most 100 bins: the grid's
            bins are then the fine classes, grouped into the fewest runs of
            at most ten (:func:`grid_groups`) for the coarse level, so the
            density is built on the grid itself and never rebinned onto it.
            A bin no context row falls in gets zero probability, so a true
            value there has zero density, and a context target outside the
            grid is clipped into an end bin, with a warning. Recorded,
            resolved, in ``provenance_["bins"]``.
        n_fine_bins: Classes within each coarse bin: an int from 2 to 10,
            ``"auto"`` or ``"grid"``, as for ``n_coarse_bins``. The density
            is built on ``n_coarse_bins * n_fine_bins`` equal-mass bins.
        n_dither: Repeats of the whole hierarchy with bin edges shifted by
            ``d/n_dither`` of a bin, mixed with equal weights. 1 disables
            dithering; 3 gives a better likelihood almost everywhere, at
            about three times the compute, and suits runs where accuracy
            matters. ``"grid"`` bins take only 1, since shifted
            copies of the grid's edges would no longer be its edges.
        member_batch_size: Ensemble members processed together (prefilled
            together on the cached path; TabFM's own ``batch_size``), an int
            of at least 1. This and the next two are memory/throughput knobs
            that change the result only by the rounding ``kv_cache``
            describes.
        query_block_rows: Query rows whose member views are built at a time
            on the cached path, bounding host memory; an int of at least 1,
            rounded down to a whole number of ``chunk_size`` chunks (at least
            one), so it never changes the rows per forward pass.
        keep_cache_on_device: Whether the prefilled cache stays on the device
            rather than round-tripping through host memory.
        progress: A progress bar over the in-context stages. It counts
            stages, ``n_dither * (1 + n_coarse_bins)`` of them per member
            group, because each runs over every query row.
        verbose: Print per-level log messages to stdout.
        task: ``"auto"``, ``"regression"`` or ``"classification"``; when
            classifying, TabFM runs one classifier per member group on up
            to 10 classes (``max_classes``).
        class_shuffle: TabFM's cyclic shifts of the classes per member
            (``class_shift=True`` upstream; ``False`` when False).
        class_prior: Target class prior for classifiers: ``"context"`` (the
            default), ``"uniform"``, a mapping ``{label: weight}``, or a
            sequence of weights matching ``classes_``.

    Attributes:
        grid_: The resolved default output grid.
        native_grid_: The union of every dither's equal-mass bin edges, a
            histogram-normalized grid set at fit; under a matched grid, that
            grid.
        inference_: The path actually used: ``"stream"`` or
            ``"predict_proba"``.
        support_: The range the equal-mass bins span, (low, high).
        provenance_: Which weights, code and ensemble answered, as a dict.
        checkpoint_: The pinned checkpoint, a :class:`pathlib.Path`. TabFM
            loads its backbone on the first prediction, so this is set then,
            and dropped by the next fit.
        bins_: How the bins were chosen, for example
            ``"auto equal-mass 7x7"`` or ``"grid 50 bins in 5 groups"``.
        n_coarse_bins_: The resolved coarse classes, or a matched grid's
            groups.
        n_fine_bins_: The resolved fine classes, or the most bins in a
            matched grid's group.
        bin_grid_: The matched constructor grid, or None for equal-mass
            bins.
        n_context_: Context rows ``fit`` was given.

    Examples:
        >>> est = TabFMHistogram(n_estimators=2, n_dither=3)
        >>> est.n_dither
        3
    """

    backend = "tabfm"
    display_name = "TabFM"
    method_note = (
        "A hierarchy of TabFM in-context classifiers over "
        "equal-mass bins of the target."
    )
    extra = "tabfm"
    upstream_package = "tabfm"
    native_output = "histogram"
    differentiable_missing = True
    # A group's members average their logits, as upstream's do.
    members_pool_as_groups = False
    mixed_precision_dtype = "bfloat16"
    # Only TabFM's norm methods that are lazy's transforms: its robust scales
    # to unit variance, its quantile subsamples 10,000 rows and its
    # quantile_rtdl adds different noise, so those three are scaffolded.
    native_transforms = {"none": "none", "power": "power"}
    auto_tokens = AUTO_NORM_METHODS
    supports_native_bagging = True
    native_outlier_clipping = True
    native_categorical = False
    # Float rounding in float32 on CUDA.
    kv_cache_rtol = 1e-4
    chunks_queries = False
    recipes = _RECIPES
    max_classes = dict.fromkeys(_RECIPES, MAX_CLASSES)
    softmax_temperature_key = "softmax_temperature"
    outlier_threshold_key = "outlier_threshold"

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        version: str = "v1.0",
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
        n_coarse_bins: int | str = AUTO_BINS,
        n_fine_bins: int | str = AUTO_BINS,
        n_dither: int = 1,
        member_batch_size: int = 1,
        query_block_rows: int = 262_144,
        keep_cache_on_device: bool = True,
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
        self.n_coarse_bins = n_coarse_bins
        self.n_fine_bins = n_fine_bins
        self.n_dither = n_dither
        self.member_batch_size = member_batch_size
        self.query_block_rows = query_block_rows
        self.keep_cache_on_device = keep_cache_on_device
        self.progress = progress
        self.verbose = verbose
        self.task = task
        self.class_shuffle = class_shuffle
        self.class_prior = class_prior
        self.class_extension = class_extension

    # -- the per-backend interface -------------------------------------------

    @classmethod
    def setup(cls, *, dry_run: bool) -> bool:
        """Installs TabFM's repository build over the release, if need be.

        The extra brings the PyPI release, which has no KV-cache API, and
        PyPI refuses a git URL in an extra, so this installs
        :data:`REPOSITORY_BUILD` over it (:func:`lazy.models._install.install`,
        with pip or uv). In a uv project it prints the ``uv add`` that keeps
        the build instead, since ``uv sync`` would put the release back.

        Args:
            dry_run: Say what would be installed, and install nothing.

        Returns:
            Whether the repository build is installed, or would be after a
            dry run.
        """
        if util.find_spec("tabfm") is None:
            print("TabFM: not installed, skipped ('lazy-tfm[tabfm]' adds it).")
            return True
        if _icl_stream.streaming_available():
            print("TabFM: the repository build is installed.")
            return True
        return _install.install(
            "TabFM",
            REPOSITORY_BUILD,
            what="the repository build",
            check=_CHECK_BUILD,
            missing="the KV-cache API (TabFM.prefill, TabFM.decode and "
            "their helpers)",
            dry_run=dry_run,
        )

    def _check_backend_params(self) -> None:
        for name in ("n_coarse_bins", "n_fine_bins"):
            value = getattr(self, name)
            if _is_auto(value) or _is_grid(value):
                continue
            if not _ensemble.is_integer(value):
                raise ValueError(
                    f"{name} must be 'auto', 'grid' or an int from 2 to "
                    f"{MAX_CLASSES}: {name}={value!r}"
                )
            if value > MAX_CLASSES:
                raise ValueError(
                    f"TabFM classification supports at most {MAX_CLASSES}"
                    f" classes per level, got {name}={value}"
                )
            if value < 2:
                raise ValueError(
                    f"each hierarchy level needs at least two bins: "
                    f"{name}={value}"
                )
        for name in ("n_dither", "member_batch_size", "query_block_rows"):
            value = getattr(self, name)
            if not (_ensemble.is_integer(value) and value >= 1):
                raise ValueError(
                    f"{name} must be an int of at least 1: {name}={value!r}"
                )
        if not isinstance(self.keep_cache_on_device, bool):
            raise ValueError(
                "keep_cache_on_device must be a bool: "
                f"{self.keep_cache_on_device=}"
            )
        self._check_grid_bins()

    def _check_regression_params(self) -> None:
        """Fixes the bins and the inference path for the context's targets."""
        # _fit sets the clipped context targets before the base class
        # validates, so the layout is fixed here, before any group is fitted.
        self._resolve_bins(self.y_context_.size)
        self.inference_ = self._resolve_inference()

    def _resolve_inference(self) -> str:
        """Picks the inference path, failing at fit time, not mid-prediction."""
        if self.kv_cache is False:
            return "predict_proba"  # asked for explicitly; say nothing
        if _icl_stream.streaming_available():
            return "stream"
        # The fallback is correct but re-runs the context forward pass for
        # every chunk of query rows, far slower than the cached path. Both
        # paths give the same answer, so the only symptom is a long run;
        # nothing else reports it, so this warns.
        _warnings.warn(
            _SLOW_PATH_WARNING,
            TabFMPerformanceWarning,
        )
        return "predict_proba"

    def _load_checkpoint(self) -> None:
        # The backbone is several gigabytes and loads lazily on the first
        # prediction (see _network_loader); fit only records what it will
        # load.
        self.provenance_ = _hub.get_checkpoint(
            self.backend, self.version
        ).provenance(device=self.device_)
        if self._classifies():
            self.inference_ = self._resolve_inference()

    def _fit_class_group(
        self,
        X: _typing.FloatArray,
        y: _typing.IntArray,
        group: _members.MemberGroup,
    ) -> Any:
        if self.inference_ == "predict_proba":
            self.kv_cache_ = False
        return {
            "X": _frame(X),
            "y": np.asarray(y, dtype=np.intp),
            "group": group,
        }

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> Any:
        del y  # The clipped targets of the same rows are y_context_'s.
        if self.inference_ == "predict_proba":
            self.kv_cache_ = False
        rows = slice(None) if group.rows is None else group.rows
        return {
            "X": _frame(X),
            "y": self.y_context_[rows],
            "group": group,
        }

    def _before_fit(self, X: pd.DataFrame, y: _typing.FloatArray) -> None:
        del X  # Unused: the bins come from the targets alone.
        # One set of equal-mass bins for the whole ensemble, from the whole
        # context: natively bagged members share a classifier, so they must
        # share its classes, and every group then predicts on the same bins.
        self.support_ = self._support(y)
        self.y_context_ = _clip_to_support(y, self.support_)

    def _resolve_bins(self, n_context: int) -> None:
        """Fixes the bin layout: a matched grid, or equal-mass bin counts.

        Sets ``bin_grid_``, ``n_coarse_bins_``, ``n_fine_bins_`` and
        ``bins_``. Explicit counts need a context row per bin; ``"auto"``
        sizes them so that it has about five.

        Args:
            n_context: Context rows the bins are built from.

        Raises:
            ValueError: If explicit bin counts ask for more bins than there
                are context rows.
        """
        self.bin_grid_ = self._matched_grid()
        if self.bin_grid_ is not None:
            bounds = grid_groups(self.bin_grid_.n_bins)
            self.n_coarse_bins_ = int(bounds.size - 1)
            self.n_fine_bins_ = int(np.diff(bounds).max())
            self.bins_ = (
                f"grid {self.bin_grid_.n_bins} bins in "
                f"{self.n_coarse_bins_} groups"
            )
            return
        auto = auto_bin_count(n_context)
        counts = [
            auto if _is_auto(value) else int(value)
            for value in (self.n_coarse_bins, self.n_fine_bins)
        ]
        self.n_coarse_bins_, self.n_fine_bins_ = counts
        layout = f"equal-mass {counts[0]}x{counts[1]}"
        if _is_auto(self.n_coarse_bins) and _is_auto(self.n_fine_bins):
            self.bins_ = f"auto {layout}"
            return
        self.bins_ = layout
        if n_context < counts[0] * counts[1]:
            raise ValueError(
                f"context has {n_context} rows, fewer than the "
                f"{counts[0] * counts[1]} bins asked for; pass "
                "n_coarse_bins='auto' and n_fine_bins='auto' to size the "
                "bins from the context"
            )

    def _check_grid_bins(self) -> None:
        """Validates ``"grid"`` bins: both levels, a grid, and no dithers."""
        levels = (self.n_coarse_bins, self.n_fine_bins)
        if not any(_is_grid(value) for value in levels):
            return
        if not all(_is_grid(value) for value in levels):
            raise ValueError(
                "'grid' bins take the classes of both levels from y_grid, so "
                "n_coarse_bins and n_fine_bins must both be 'grid': "
                f"n_coarse_bins={self.n_coarse_bins!r}, "
                f"n_fine_bins={self.n_fine_bins!r}"
            )
        if self.y_grid is None or isinstance(self.y_grid, str):
            raise ValueError(
                "'grid' bins are the bins of the constructor's y_grid, so "
                f"they need a grid there: y_grid={self.y_grid!r}"
            )
        n_bins = grid_lib.as_grid(self.y_grid).n_bins
        if n_bins > MAX_GRID_BINS:
            raise ValueError(
                f"'grid' bins hold at most {MAX_GRID_BINS} bins (ten groups "
                f"of ten classes), but y_grid has {n_bins}; pass a coarser "
                "grid, or 'auto' bins, which work with a grid of any size"
            )
        if self.n_dither > 1:
            raise ValueError(
                "n_dither > 1 shifts the bin edges, but 'grid' bins are "
                f"y_grid's own and must keep its edges: n_dither="
                f"{self.n_dither}. Pass n_dither=1, or 'auto' or int bin "
                "counts for dithered equal-mass bins."
            )

    def _matched_grid(self) -> grid_lib.Grid | None:
        """The constructor grid under ``"grid"`` bins, else None."""
        if not _is_grid(self.n_coarse_bins):
            return None
        return grid_lib.as_grid(self.y_grid)

    def _recipe(self) -> dict[str, Any]:
        if self._classifies():
            return super()._recipe()
        return {
            **super()._recipe(),
            "bins": self.bins_,
            "n_dither": int(self.n_dither),
        }

    def _support(self, y: _typing.FloatArray) -> tuple[float, float]:
        """The range the equal-mass bins span: the constructor grid's or z's."""
        if self.y_grid is not None and not isinstance(self.y_grid, str):
            fixed = grid_lib.as_grid(self.y_grid)
            return fixed.y_min, fixed.y_max
        return float(y.min()), float(y.max())

    def _predict_class_group(
        self, handle: Any, X: _typing.FloatArray
    ) -> _typing.FloatArray:
        y, X_context, group = handle["y"], handle["X"], handle["group"]
        present = np.unique(y)
        full = np.full((len(X), self._group_n_classes()), -np.inf)
        if present.size < 2:
            full[:, int(present[0])] = 0.0
            return full
        classes, mean_logits = self._group_logits(
            self._network(),
            group,
            X_context,
            y,
            _frame(X),
            group.seed,
            getattr(group, "member_rows", None),
            raw_fallback=True,
        )
        full[:, classes.astype(int)] = (
            np.asarray(mean_logits, dtype=np.float64) / self._temperature()
        )
        return full

    def _group_logits(
        self,
        model: Any,
        group: _members.MemberGroup,
        X_context: pd.DataFrame,
        labels: _typing.IntArray,
        X_query: pd.DataFrame,
        seed: int,
        member_rows: tuple[_typing.IntArray, ...] | None = None,
        *,
        raw_fallback: bool = False,
    ) -> tuple[np.ndarray, _typing.FloatArray]:
        """Member-averaged logits (before temperature) and ``classes_``."""
        classifier = self._classifier(model, group, seed)
        classifier.fit(X_context.reset_index(drop=True), labels)
        classes = np.asarray(classifier.classes_)
        if member_rows is not None:
            # TabFM stacks its members' contexts into one tensor, so members
            # of different lengths are run one by one, each in its place in
            # the classifier, and their logits averaged as TabFM would.
            members = [
                self._member_logits(model, view, X_query)
                for view in _member_views(classifier, member_rows)
            ]
            return classes, np.mean(members, axis=0)
        if self.inference_ == "stream":
            logits = _icl_stream.classification_logits(
                classifier,
                model,
                {"query": X_query},
                member_batch_size=self.member_batch_size,
                query_block_rows=self.query_block_rows,
                chunk_size=self.chunk_size,
                keep_cache_on_device=self.keep_cache_on_device,
            )
            return classes, logits["query"]["mean_logits"]
        if raw_fallback:
            internal = classifier._predict_proba_internal  # noqa: SLF001 - the raw logits.
            return classes, _in_chunks(
                lambda rows: np.mean(internal(rows), axis=0, dtype=np.float64),
                X_query,
                self.chunk_size,
            )
        return classes, _in_chunks(
            classifier.predict_proba, X_query, self.chunk_size
        )

    def _predict_group(
        self, handle: Any, X: _typing.FloatArray
    ) -> distributions.Distribution:
        model = self._network()
        query = _frame(X)
        shifts = self._shifts()
        parts = []
        with _progress.bar(
            self.progress,
            total=self.n_dither * (1 + self.n_coarse_bins_),
            desc=f"TabFM {self.version} ({len(X):,} rows)",
            unit="stage",
        ) as progress:
            for i, shift in enumerate(shifts):
                self._log(
                    f"dither {i + 1}/{self.n_dither}"
                    f" (edge shift {shift:.2f} bins)"
                )
                probs, edges = self._hierarchy(
                    model,
                    handle,
                    query,
                    shift,
                    progress=progress,
                    dither=f"{i + 1}/{self.n_dither}",
                )
                parts.append(distributions.HistogramDistribution(edges, probs))
        if len(parts) == 1:
            return parts[0]
        return distributions.MixtureDistribution.equal(parts)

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
        # Unused: the hierarchy is fitted again on X and y, moved or not.
        del handle, context_moves
        model = self._network()
        _differentiable.frozen(model)
        y = np.clip(y, *self.support_)
        parts = tuple(
            self._forward_hierarchy(model, group, X, y, query, shift, members)
            for shift in self._shifts()
        )
        if len(parts) == 1:
            return parts[0]
        return _differentiable.TorchMixture(
            parts, np.full(len(parts), 1 / len(parts))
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
        # Unused: the classifier fits again on X and y, moved or not.
        del handle, context_moves
        model = self._network()
        _differentiable.frozen(model)
        log_probabilities = self._log_class_probabilities(
            model,
            group,
            X,
            y,
            self._group_n_classes(),
            query,
            group.seed,
            members,
        )
        return _differentiable.TorchCategorical(
            log_probabilities, ordered=self.ordered_
        )

    def _differentiates_own_recipe(self) -> bool:
        # TabFM's own norm methods here are "none" and "power" alone
        # (native_transforms), which the pass runs with its clip and column
        # subsets (_views), refitted on the pass's context.
        return True

    def _native_grid(self) -> grid_lib.Grid:
        if self.bin_grid_ is not None:
            return self.bin_grid_
        return _bucket_head.native_grid(
            self._edges(self.y_context_, shift)[0] for shift in self._shifts()
        )

    # -- the hierarchy ------------------------------------------------------

    def _edges(
        self, y: _typing.FloatArray, shift: float
    ) -> tuple[
        _typing.FloatArray, _typing.FloatArray, list[_typing.FloatArray]
    ]:
        """Returns a tuple (all edges, coarse edges, fine edges per coarse bin).

        A matched grid's own edges, grouped by :func:`grid_groups`, or the
        equal-mass edges for one dither, spanning ``support_``; the top
        edge is nudged up so the largest value falls inside. Tied targets
        (discrete, zero-inflated or constant ones) collapse neighboring
        quantiles, which leaves zero-width, empty bins: an empty coarse bin
        gets evenly spaced fine edges across itself, and every empty bin
        gets zero probability.
        """
        if self.bin_grid_ is not None:
            edges = np.array(self.bin_grid_.edges)
            bounds = grid_groups(self.bin_grid_.n_bins)
            fine = [
                edges[start : stop + 1]
                for start, stop in zip(bounds[:-1], bounds[1:], strict=True)
            ]
            return edges, edges[bounds], fine
        low, high = self.support_
        coarse = quantile_edges(
            y, self.n_coarse_bins_, low, high + 1e-6 * (high - low), shift
        )
        labels = _bin_labels(coarse, y)
        fine = [
            quantile_edges(
                y[labels == j],
                self.n_fine_bins_,
                coarse[j],
                coarse[j + 1],
                shift,
            )
            for j in range(self.n_coarse_bins_)
        ]
        edges = np.r_[np.concatenate([f[:-1] for f in fine]), coarse[-1]]
        return edges, coarse, fine

    def _hierarchy(
        self,
        model: Any,
        handle: Any,
        X_query: pd.DataFrame,
        shift: float,
        *,
        progress: Any = None,
        dither: str = "1/1",
    ) -> tuple[_typing.FloatArray, _typing.FloatArray]:
        """Bin posteriors for one set of dithered edges.

        Args:
            model: The loaded TabFM backbone.
            handle: The fitted group: its context, targets and members.
            X_query: The query rows.
            shift: Edge shift in quantile space, in bins.
            progress: The bar :meth:`_predict_group` opened, advanced once per
                in-context stage; ``None`` draws nothing.
            dither: Which dither this is, for the bar's label.

        Returns:
            A tuple ``(probs, edges)``: posteriors, shape
            ``(n_query, n_bins)``, and bin edges, shape ``(n_bins + 1,)``.
        """
        y, X_context, group = handle["y"], handle["X"], handle["group"]
        edges, coarse_edges, fine_edges = self._edges(self.y_context_, shift)
        coarse = _bin_labels(coarse_edges, y)
        n_coarse = coarse_edges.size - 1
        # Each member's rows of this group's context, for natively bagged
        # members; None when every member sees all of them.
        member_rows = getattr(group, "member_rows", None)
        _stage(progress, dither, "coarse", y.size)
        p_coarse = self._class_probabilities(
            model,
            group,
            X_context,
            coarse,
            n_coarse,
            X_query,
            group.seed,
            member_rows,
        )
        _done(progress)
        blocks: list[_typing.FloatArray] = []
        for j in range(n_coarse):
            rows = coarse == j
            n_fine = fine_edges[j].size - 1
            fine = _bin_labels(fine_edges[j], y[rows])
            level_rows = (
                None
                if member_rows is None
                else _level_rows(member_rows, np.flatnonzero(rows))
            )
            _stage(
                progress,
                dither,
                f"fine {j + 1}/{n_coarse}",
                int(rows.sum()),
            )
            p_fine = self._class_probabilities(
                model,
                group,
                X_context.iloc[rows],
                fine,
                n_fine,
                X_query,
                group.seed + 1 + j,
                level_rows,
            )
            _done(progress)
            blocks.append(p_fine * p_coarse[:, [j]])
            self._log(
                f"  coarse bin {j + 1}/{n_coarse}"
                f" ({int(rows.sum())} context rows)"
            )
        return np.concatenate(blocks, axis=1), edges

    def _forward_hierarchy(
        self,
        model: Any,
        group: _members.MemberGroup,
        X: Any,
        y: _typing.FloatArray,
        query: Any,
        shift: float,
        members: Sequence[int] | None = None,
    ) -> _differentiable.TorchHistogram:
        """:meth:`_hierarchy` on torch's autograd graph, for one dither.

        Args:
            model: The loaded TabFM backbone.
            group: The members to run.
            X: The group's context features, prepared, a torch tensor of
                shape (n_rows, n_features').
            y: Their target values, clipped to ``support_``, shape
                (n_rows,).
            query: Query features, prepared, a torch tensor of shape
                (n_queries, n_features').
            shift: Edge shift in quantile space, in bins.
            members: The positions in the group of the members that every
                level runs, or None for every member.

        Returns:
            The bin masses of the queries.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        edges, coarse_edges, fine_edges = self._edges(self.y_context_, shift)
        coarse = _bin_labels(coarse_edges, y)
        log_coarse = self._log_class_probabilities(
            model,
            group,
            X,
            coarse,
            coarse_edges.size - 1,
            query,
            group.seed,
            members,
        )
        blocks = []
        for j, level_edges in enumerate(fine_edges):
            rows = np.flatnonzero(coarse == j)
            log_fine = self._log_class_probabilities(
                model,
                group,
                X[torch.as_tensor(rows, device=X.device)],
                _bin_labels(level_edges, y[rows]),
                level_edges.size - 1,
                query,
                group.seed + 1 + j,
                members,
            )
            blocks.append(log_fine + log_coarse[:, [j]])
        return _differentiable.TorchHistogram(edges, torch.cat(blocks, dim=1))

    def _log_class_probabilities(
        self,
        model: Any,
        group: _members.MemberGroup,
        X: Any,
        labels: _typing.IntArray,
        n_classes: int,
        query: Any,
        seed: int,
        members: Sequence[int] | None = None,
    ) -> Any:
        """:meth:`_class_probabilities`, as logs, on torch's autograd graph.

        The classifier is fitted on the detached context, for its kept
        columns, its fitted preprocessing, column orders and class shifts;
        each norm method's view is then made again from ``X`` and ``query``
        on the graph (:func:`_views`), and the members run through the
        backbone as the streamed ``predict`` runs them, in batches of
        ``member_batch_size``, their logits averaged as it averages them.
        The backbone's activations are recomputed in the backward pass
        rather than kept, one member batch at a time, since every level's
        graph lives until then and each would hold about a gigabyte on a
        CPU. Where :meth:`_caches_context` allows, each member batch's
        context is prefilled without autograd, as ``predict`` does, and the
        queries are decoded against it on the graph; the backward pass
        prefills it again, so that one member batch's cache is held at a
        time.

        Args:
            model: The loaded TabFM backbone.
            group: The members to run.
            X: The level's context features, a torch tensor of shape
                (n_rows, n_features').
            labels: Their classes, shape (n_rows,).
            n_classes: The level's class count.
            query: Query features, a torch tensor of shape (n_queries,
                n_features').
            seed: The classifier's seed.
            members: The positions in the group of the members to run,
                whose logits are averaged, or None for every member.

        Returns:
            The log-posteriors, a float64 torch tensor on the CPU, of shape
            (n_queries, n_classes); a class with no context row has
            ``-inf``.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.
        from torch.utils import checkpoint  # noqa: PLC0415 - as torch.

        full = torch.full(
            (len(query), n_classes), -math.inf, dtype=torch.float64
        )
        present = np.unique(labels)
        if present.size < 2:
            full[:, present] = 0.0
            return full
        classifier = self._classifier(model, group, seed)
        classifier.fit(_frame(X.detach().cpu().double().numpy()), labels)
        # Upstream's fitted state, which predict reads too; the checkpoint
        # test compares the two paths.
        generator = classifier.ensemble_generator_
        offsets = _icl_stream.class_shift_offsets(classifier)
        n_rows, n_present = len(labels), int(classifier.n_classes_)
        # Each member's shifted classes, and upstream's -100 for the queries.
        targets = torch.as_tensor(
            np.pad(
                _icl_stream.context_tensors(generator)[1],
                ((0, 0), (0, len(query))),
                constant_values=-100,
            ),
            device=self.device_,
        )
        runs = _differentiable.member_runs(
            members, len(targets), group.n_members
        )
        batch = self.member_batch_size
        cached = self._caches_context(X) and hasattr(model, "prefill")
        views = _views(classifier, X, query)
        methods = list(views)

        def forward(start: int, *tensors: Any) -> Any:
            chosen = runs[start : start + batch]
            part = _differentiable.ensemble_members(
                dict(zip(methods, tensors, strict=True)), generator, chosen
            ).to(self.device_)
            labels = targets[chosen]
            if cached:
                with torch.no_grad():
                    _, cache = model.prefill(
                        part[:, :n_rows], labels[:, :n_rows]
                    )
                return model.decode(part[:, n_rows:], cache)
            sizes = torch.full((len(part),), n_rows, device=self.device_)
            return model(part, labels, sizes)[:, n_rows:]

        # In batches of members, as predict runs them, each checkpointed on
        # its own: a level keeps only the views, and the backward pass holds
        # one batch's activations.
        logits = torch.cat(
            [
                checkpoint.checkpoint(
                    forward, start, *views.values(), use_reentrant=False
                )
                for start in range(0, len(runs), batch)
            ]
        )[..., :n_present]
        # As the streamed predict averages: each member's float32 logits
        # over the member count, summed in float64 in member order. On the
        # CPU for float64, which an Apple GPU lacks.
        mean: Any = 0.0
        shifts = [offsets[run] for run in runs]
        for member, shift in zip(logits.cpu().float(), shifts, strict=True):
            mean = (
                mean
                + (torch.roll(member, -shift, dims=-1) / len(shifts)).double()
            )
        full[:, np.asarray(classifier.classes_, dtype=int)] = torch.log_softmax(
            mean / self._temperature(), dim=-1
        )
        return full

    def _shifts(self) -> list[float]:
        """Each dither's edge shift in quantile space, in bins."""
        return [d / self.n_dither for d in range(self.n_dither)]

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle, refusing one made with ``prior_shift="em"``.

        An accepted pickle drops any ``prior_shift`` or ``bin_prior_``
        entry, which this class neither takes nor sets.

        Args:
            state: The pickled ``__dict__``.

        Raises:
            ValueError: The model was pickled with ``prior_shift="em"``, a
                correction this version no longer applies.
        """
        if state.get("prior_shift") == "em":
            raise ValueError(
                "this TabFM model was pickled with prior_shift='em', which "
                "lazy no longer supports; refit it without prior_shift"
            )
        stale = ("prior_shift", "bin_prior_")
        super().__setstate__({k: v for k, v in state.items() if k not in stale})

    def _class_probabilities(
        self,
        model: Any,
        group: _members.MemberGroup,
        X_context: pd.DataFrame,
        labels: _typing.IntArray,
        n_classes: int,
        X_query: pd.DataFrame,
        seed: int,
        member_rows: tuple[_typing.IntArray, ...] | None = None,
    ) -> _typing.FloatArray:
        """Member-averaged class posteriors, ``(n_query, n_classes)``.

        A level with no context rows gives every class zero probability, and
        one whose rows all share a class gives that class all of it; neither
        has anything for a classifier to learn, so none is run. Nor is one
        when bagging leaves no member any of the level's rows (a fine level
        whose coarse bin no bag reaches): rather than lose the coarse bin's
        probability, each class gets its share of the level's context rows,
        the neutral split -- equal masses for equal-mass fine bins, and zero
        for an empty one.

        Args:
            model: The loaded TabFM backbone.
            group: The members to run.
            X_context: The level's context rows.
            labels: Their classes, shape ``(n_rows,)``.
            n_classes: The level's class count.
            X_query: The query rows.
            seed: The classifier's seed.
            member_rows: Each member's rows of ``X_context``, as positions,
                or None for all of them. A member with none sits the level
                out, and the logits are averaged over the others.

        Returns:
            The posteriors.
        """
        present = np.unique(labels)
        if present.size < 2:
            full = np.zeros((len(X_query), n_classes))
            full[:, present.astype(int)] = 1.0
            return full
        if member_rows is not None and not any(map(len, member_rows)):
            share = np.bincount(labels, minlength=n_classes) / labels.size
            return np.tile(share, (len(X_query), 1))
        if self.inference_ == "predict_proba" and member_rows is None:
            classes, probs = self._group_logits(
                model,
                group,
                X_context,
                labels,
                X_query,
                seed,
                member_rows,
                raw_fallback=False,
            )
            full = np.zeros((probs.shape[0], n_classes))
            full[:, classes.astype(int)] = probs
            return full
        classes, mean_logits = self._group_logits(
            model,
            group,
            X_context,
            labels,
            X_query,
            seed,
            member_rows,
            raw_fallback=True,
        )
        probs = _bucket_head.softmax(mean_logits, self._temperature())

        # A class with no context rows at all never appears in `classes_`; it
        # gets zero probability rather than shifting every later column.
        full = np.zeros((probs.shape[0], n_classes))
        full[:, classes.astype(int)] = probs
        return full

    def _member_logits(
        self, model: Any, view: Any, X_query: pd.DataFrame
    ) -> _typing.FloatArray:
        """One member's class-shift-corrected logits, ``(n_query, n_classes)``.

        Args:
            model: The loaded TabFM backbone.
            view: A one-member classifier from :func:`_member_views`.
            X_query: The query rows.

        Returns:
            The logits, before the temperature.
        """
        if self.inference_ == "stream":
            logits = _icl_stream.classification_logits(
                view,
                model,
                {"query": X_query},
                member_batch_size=1,
                query_block_rows=self.query_block_rows,
                chunk_size=self.chunk_size,
                keep_cache_on_device=self.keep_cache_on_device,
            )
            return logits["query"]["mean_logits"]
        internal = view._predict_proba_internal  # noqa: SLF001 - the raw logits.
        return _in_chunks(
            lambda rows: internal(rows)[0], X_query, self.chunk_size
        )

    def _classifier(
        self,
        model: Any,
        group: _members.MemberGroup,
        seed: int,
    ) -> Any:
        """A ``TabFMClassifier`` with every argument set here.

        Nothing is left to upstream's defaults: the uniform parameters drive
        what they mean, and the rest of TabFM's recipe is pinned
        (:data:`AUTO_NORM_METHODS`, :data:`_PINNED_CLASSIFIER_ARGS`). The
        cache arguments exist on builds with the KV-cache API and not on the
        PyPI release; sending them unconditionally is a ``TypeError``.
        """
        tabfm = self._import_backend()
        kwargs: dict[str, Any] = {
            "model": model,
            "n_estimators": group.n_members,
            # Upstream cycles its norm methods over the members, so the
            # per-member list runs exactly as planned, repeats and all.
            "norm_methods": list(
                AUTO_NORM_METHODS
                if group.native_transforms is None
                else group.native_transforms
            ),
            "feat_shuffle_method": (
                "random" if group.feature_shuffle else "none"
            ),
            # TabFM always runs its clip; an infinite threshold makes it the
            # identity, bit for bit, which is how it is turned off.
            "outlier_threshold": (
                math.inf
                if self.outlier_threshold_ is None
                else self.outlier_threshold_
            ),
            # Upstream draws a member's column subset in shuffled order, so a
            # subsampling member always sees permuted columns: only the auto
            # recipe with shuffles subsamples, and otherwise every member sees
            # every column (in order, without feature_shuffle).
            "max_num_features": (
                AUTO_MAX_NUM_FEATURES
                if group.native_transforms is None and group.feature_shuffle
                else None
            ),
            # Never TabFM's own row draws: bagged members get lazy's bags
            # (_member_views).
            "max_num_rows": None,
            "softmax_temperature": self._temperature(),
            # Informational only in TabFM; the precision is the weights'.
            "use_amp": self.mixed_precision_,
            "batch_size": self.member_batch_size,
            "random_state": seed,
            **_PINNED_CLASSIFIER_ARGS,
            "class_shift": self.class_shuffle if self._classifies() else True,
        }
        accepted = inspect.signature(tabfm.TabFMClassifier.__init__).parameters
        cache_args = {
            "cache_context": False,
            "maybe_quantize_kv_cache": False,
            "keep_cache_on_device": self.keep_cache_on_device,
        }
        kwargs.update({k: v for k, v in cache_args.items() if k in accepted})
        return tabfm.TabFMClassifier(**kwargs)

    # -- backbone -----------------------------------------------------------

    def _network_loader(self) -> tuple[Any, Callable[..., Any]]:
        """The backbone's precision and upstream's loader.

        The checkpoint is up to several gigabytes, so the backbone loads on
        the first prediction, once per process and precision (see
        :meth:`_network`): it holds nothing between calls, the classifiers
        and their caches being built per prediction. Upstream's v1.0.0
        loader reads the architecture from the checkpoint's config.json, so
        it loads every version: it builds the network in float32 and loads
        the stored weights into it (float32 for v1.0, bfloat16 for v1.1).
        TabFM is designed to compute in bfloat16, which it does here only
        under ``mixed_precision`` on CUDA; otherwise, the CPU included, it
        computes in float32.
        """
        from tabfm import (  # noqa: PLC0415 - optional backend, imported at use.
            tabfm_v1_0_0_pytorch as tabfm_v1,
        )
        import torch  # noqa: PLC0415 - optional backend, imported at use.

        precision = (
            getattr(torch, self.mixed_precision_dtype)
            if self.mixed_precision_
            else torch.float32
        )
        return precision, tabfm_v1.load

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> Any:
        """Reads the backbone from the checkpoint.

        Upstream keeps a process-wide cache of its own, which
        :func:`lazy.clear_model_cache` could not empty, so it is bypassed.
        """
        self._log(f"loading TabFM classification checkpoint from {checkpoint}")
        import torch  # noqa: PLC0415 - optional backend, imported at use.

        return load(
            model_type="classification",
            device=self.device_,
            checkpoint_path=str(checkpoint),
            # None keeps upstream's float32 network.
            dtype=getattr(torch, self.mixed_precision_dtype)
            if self.mixed_precision_
            else None,
            use_cache=False,
        )


def _level_rows(
    member_rows: tuple[_typing.IntArray, ...], level: _typing.IntArray
) -> tuple[_typing.IntArray, ...]:
    """Each member's rows of a fine level, as positions in that level.

    Args:
        member_rows: Each member's sorted rows of the group's context.
        level: The sorted rows of the group's context in the coarse bin.

    Returns:
        For each member, the positions in ``level`` of its rows there.

    Examples:
        >>> bag, level = np.array([0, 2, 5]), np.array([2, 3, 5])
        >>> _level_rows((bag,), level)[0].tolist()
        [0, 2]
    """
    return tuple(np.flatnonzero(np.isin(level, rows)) for rows in member_rows)


def _member_views(
    classifier: Any, member_rows: tuple[_typing.IntArray, ...]
) -> list[Any]:
    """One-member copies of a fitted classifier, each on its member's rows.

    Member ``i`` of the classifier keeps what TabFM drew for it -- its norm
    method, column order and class shift, in the place TabFM's shuffle of its
    configurations put them -- and sees only ``member_rows[i]``, on which its
    standardization, norm method and soft clip are refitted, exactly as
    ``EnsembleGenerator.fit`` fits them on a whole context. The labels keep
    the classifier's encoding, so every member answers over the same
    classes.

    Args:
        classifier: A fitted ``TabFMClassifier`` of ``len(member_rows)``
            members.
        member_rows: Each member's rows of the classifier's context, as
            positions, in member order.

    Returns:
        A classifier per member with any rows, in member order.
    """
    from tabfm.src import (  # noqa: PLC0415 - optional backend, imported at use.
        classifier_and_regressor as upstream,
    )

    generator = classifier.ensemble_generator_
    methods = list(generator.norm_methods_)
    n_members = len(member_rows)
    # Upstream deals the norm methods out to members cyclically, then groups
    # the members by method, in member order within each.
    cycle = (methods * -(-n_members // len(methods)))[:n_members]
    taken: collections.Counter[str] = collections.Counter()
    views = []
    for method, rows in zip(cycle, member_rows, strict=True):
        shuffle, shift, permutation, _ = generator.ensemble_configs_[method][
            taken[method]
        ]
        taken[method] += 1
        if not len(rows):
            continue
        member = copy.copy(generator)
        member.X_ = generator.X_[rows]
        member.y_ = generator.y_[rows]
        member.preprocessors_ = {
            method: upstream.PreprocessingPipeline(
                normalization_method=method,
                outlier_threshold=generator.outlier_threshold,
                random_state=generator.random_state,
            ).fit(member.X_)
        }

        def alone(value: Any, method: str = method) -> Any:
            return collections.OrderedDict([(method, [value])])

        member.ensemble_configs_ = alone((shuffle, shift, permutation, None))
        member.feature_shuffle_patterns_ = alone(shuffle)
        member.class_shift_offsets_ = alone(shift)
        member.cat_permutations_ = alone(permutation)
        member.row_subsample_patterns_ = alone(None)
        member.norm_methods_ = [method]
        member.n_estimators = 1
        view = copy.copy(classifier)
        view.ensemble_generator_ = member
        view.n_estimators = 1
        views.append(view)
    return views


def _views(classifier: Any, X: Any, query: Any) -> dict[str, Any]:
    """Each norm method's view of the context and the queries, on the graph.

    The views of ``classifier``'s ``EnsembleGenerator`` that ``predict``
    reads, to the bit, with the gradient of the same steps on the graph
    (:func:`lazy.models._differentiable.ensemble_views`, through
    :func:`~lazy.models._differentiable.pinned`): mean imputation, the
    standardization, the norm method and the soft clip, each fitted on the
    context. A column that no context row has is dropped, as upstream's
    imputer drops it.

    Args:
        classifier: A ``TabFMClassifier`` fitted on ``X``, whose norm
            methods are ``"none"`` and ``"power"``.
        X: Context features, a torch tensor of shape (n_rows, n_features).
        query: Query features, a torch tensor of shape (n_queries,
            n_features).

    Returns:
        Each norm method's view, by method in upstream's order: a float64
        tensor on the CPU, of shape (n_rows + n_queries, n_kept), the context
        rows before the queries.
    """
    generator = classifier.ensemble_generator_
    seen = ~X.detach().isnan().all(dim=0).cpu().numpy()
    keep = seen.copy()
    keep[seen] = generator.unique_filter_.features_to_keep_
    graph = _differentiable.ensemble_views(generator, X, query, keep)
    encoded = generator.unique_filter_.transform(
        classifier.X_encoder_.transform(
            _frame(query.detach().cpu().double().numpy())
        )
    )
    views = {}
    for method, view in graph.items():
        preprocessor = generator.preprocessors_[method]
        exact = np.concatenate(
            [preprocessor.X_transformed_, preprocessor.transform(encoded)]
        )
        views[method] = _differentiable.pinned(exact, view)
    return views


def _in_chunks(
    predict: Callable[[pd.DataFrame], Any],
    X_query: pd.DataFrame,
    chunk_size: int,
) -> _typing.FloatArray:
    """``predict`` on a bounded number of query rows at a time, stacked.

    Upstream's predictions materialise ``n_members x n_query x n_features``
    in one go, which a survey-sized query set cannot afford. Feeding them
    chunks caps that at ``n_members x chunk_size x n_features``. The
    in-context stage builds its keys and values from the context rows alone,
    so query rows never influence one another; the result differs from a
    single pass only by float rounding, the kernels batching differently.
    The context forward pass is repeated per chunk, which is the price.

    Args:
        predict: Maps query rows to an array with one row per query row.
        X_query: The query rows.
        chunk_size: Rows per call; ``0`` passes every row at once.

    Returns:
        The stacked results, float64, ``(n_query, ...)``.
    """
    size = chunk_size if chunk_size > 0 else len(X_query)
    frame = X_query.reset_index(drop=True)
    blocks = [
        np.asarray(predict(frame.iloc[start : start + size]), dtype=float)
        for start in range(0, len(frame), size)
    ]
    return blocks[0] if len(blocks) == 1 else np.concatenate(blocks)


def _is_auto(value: object) -> bool:
    """Whether a bin count is ``"auto"``."""
    return isinstance(value, str) and value == AUTO_BINS


def _is_grid(value: object) -> bool:
    """Whether a bin count is ``"grid"``."""
    return isinstance(value, str) and value == GRID_BINS


def _bin_labels(
    edges: _typing.FloatArray, values: _typing.FloatArray
) -> _typing.IntArray:
    """The bin each value falls in, ``edges[i] <= value < edges[i + 1]``.

    Of several zero-width bins at one value, a value there falls in the last,
    the one of non-zero width above them; values outside the edges go to the
    end bins.
    """
    n_bins = edges.size - 1
    return np.clip(
        np.searchsorted(edges, values, side="right") - 1, 0, n_bins - 1
    )


def _clip_to_support(
    y: _typing.FloatArray, support: tuple[float, float]
) -> _typing.FloatArray:
    """The targets clipped to the bins' range, warning if any lay outside it.

    Args:
        y: The context targets, shape ``(n,)``.
        support: The range the equal-mass bins span, (low, high).

    Returns:
        ``y`` clipped to ``support``, shape ``(n,)``.
    """
    low, high = support
    outside = int(np.count_nonzero((y < low) | (y > high)))
    if outside:
        _warnings.warn(
            f"{outside} of {y.size} training targets lie outside the y_grid "
            f"range [{low:g}, {high:g}]; TabFMHistogram clips them to its "
            "ends, so their probability piles into the end bins. Pass a "
            "y_grid that covers the targets.",
            _warnings.LazyWarning,
        )
    return np.clip(y, low, high)


def _frame(features: _typing.FloatArray) -> pd.DataFrame:
    """Features as the DataFrame TabFM's preprocessing takes.

    Every column is numeric: a categorical column arrives as its codes.

    Args:
        features: The features, shape ``(n_rows, n_columns)``.

    Returns:
        The frame, with columns ``x0``, ``x1``, ...
    """
    return pd.DataFrame(
        features, columns=[f"x{i}" for i in range(features.shape[1])]
    )


def _stage(progress: Any, dither: str, level: str, n_context: int) -> None:
    """Labels the progress bar with the stage about to run."""
    if progress is not None:
        progress.set_postfix(dither=dither, level=level, context=n_context)


def _done(progress: Any) -> None:
    """Advances the progress bar by one stage."""
    if progress is not None:
        progress.update(1)
