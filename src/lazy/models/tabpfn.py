# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Target distributions from TabPFN's bar distribution.

TabPFN (Prior Labs) is an in-context tabular foundation model, and its
regressor does not answer with a number: internally it is a classifier over a
fixed set of *buckets* of the target, and its native output is the probability
mass in each one -- a ``FullSupportBarDistribution``, in the upstream name.
The bucket borders are a fixed array stored in the checkpoint (5,000 buckets
on v3), stretched and shifted by the context targets' mean and standard
deviation: uniform over the bulk, widening far into both tails.

That is already a conditional density estimate, so
:class:`TabPFNBarDistribution` does no post-processing: its predictions are
:class:`~lazy.distributions.HistogramDistribution` objects over those buckets,
mapped onto any grid by exact, mass-conserving integration
(:meth:`~lazy.distributions.HistogramDistribution.on_grid`), and its native
grid is the buckets themselves, in full. The bucket masses rather than
quantiles, because upstream computes its quantiles by inverting this same
piecewise-uniform CDF.

The uniform parameters map onto TabPFN's own machinery: ``kv_cache`` onto its
fit-time key/value cache (at full precision, so exact to float rounding on
a CPU),
``feature_shuffle`` onto its ``FEATURE_SHIFT_METHOD``, ``outlier_threshold``
onto its soft clip, ``OUTLIER_REMOVAL_STD``,
``softmax_temperature`` onto its own and ``mixed_precision`` onto its
``inference_precision``. No setting is left to TabPFN: each version's own
recipe is written out below (:data:`_RECIPES`) and handed over in full,
so neither the checkpoint's stored config nor the installed tabpfn package
decides what runs. A column is categorical only when lazy marks it so
(``categorical_features``), never by upstream's guess (a column with fewer
than four distinct values), and TabPFN encodes it as the recipe says.

A target of classes runs TabPFN's own classifier (``TabPFNClassifier``): from
v3.5 on, one checkpoint holds both heads, and versions v2 to v3 load their own
pinned classifier checkpoint. Each runs the version's classifier recipe
(:data:`_CLASS_RECIPES`), permutes the classes per member (``class_shuffle``),
and averages the members' softmaxes, as upstream's
``average_before_softmax=False`` does. Upstream's balancing of the classes stays
off.

``bag_size`` runs one regressor per member, fitted on that member's bag
alone. TabPFN's own row subsampling (``SUBSAMPLE_SAMPLES``) would fit each
member's preprocessing on its rows but standardize the target, and place the
buckets, with the whole context's mean and standard deviation, and it checks
the whole context against the size limits; a regressor per bag fits all of
it on the bag, as every other model does, and only the bag meets the limits.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import contextvars
import copy
import dataclasses
import functools
import importlib
import io
import itertools
import math
import os
import pathlib
import pickle
import sys
import types
from typing import Any

import numpy as np
from scipy import special

from lazy import _compat
from lazy import _typing
from lazy import _warnings
from lazy import distributions
from lazy import grid as grid_lib
from lazy.models import _bucket_head
from lazy.models import _differentiable
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _members
from lazy.models import _progress

__all__ = [
    "TabPFNBarDistribution",
    "bucket_masses",
    "path_for_tabpfn",
]


def _native_transforms() -> dict[str, tuple[str, bool]]:
    """Uniform transform names TabPFN implements, as (name, append_original).

    Only ``none``: TabPFN's other transforms are not lazy's, so they are
    scaffolded. Its ``power`` is the same Yeo-Johnson but fills missing
    values with the column mean first; its ``quantile_norm`` takes
    ``n // 5`` quantiles, not ``min(1000, n)``; its ``quantile_uni``
    agrees below 100,000 rows, but above them caps the quantiles at 20,000
    and subsamples the rows; and its ``robust`` scales to unit variance,
    not by the IQR.
    """
    return {"none": ("none", False), "none+original": ("none", True)}


_UNQUANTISED_VERSIONS = ("v2", "v2.5", "v2.6")
"""Versions whose architecture has no quantised key/value cache; upstream would
quietly fall back to full precision.
"""


def _preprocessor(
    name: str,
    categorical: str,
    original: bool | str,
    max_features: int,
    svd: str | None,
) -> dict[str, Any]:
    """One upstream ``PreprocessorConfig``, every field written out."""
    return {
        "name": name,
        "categorical_name": categorical,
        "append_original": original,
        "max_features_per_estimator": max_features,
        "global_transformer_name": svd,
        "max_onehot_cardinality": None,
        "differentiable": False,
        "random_sign_flip_numericals": False,
    }


_SHARED_RECIPE: dict[str, Any] = {
    "FEATURE_SHIFT_METHOD": "shuffle",
    "FINGERPRINT_FEATURE": True,
    "FEATURE_SUBSAMPLING_CONSTANT_FEATURE_COUNT": 50,
    "SAMPLE_SUBSAMPLING_METHOD": "auto",
    "FIX_NAN_BORDERS_AFTER_TARGET_TRANSFORM": True,
    "PASSTHROUGH_INF": False,
    "MAX_UNIQUE_FOR_CATEGORICAL_FEATURES": 30,
    "REGRESSION_TARGET_SIGN_FLIP": False,
    "REGRESSION_READOUT": "default",
    "SAMPLE_WEIGHT_MODE": None,
}
"""Settings every version's own recipe shares."""

_RECIPES: dict[str, dict[str, Any]] = {
    "v2": {
        **_SHARED_RECIPE,
        "PREPROCESS_TRANSFORMS": (
            _preprocessor(
                "quantile_uni",
                "ordinal_very_common_categories_shuffled",
                True,
                500,
                "svd",
            ),
            _preprocessor("safepower", "onehot", False, 500, None),
        ),
        "SOFTMAX_TEMPERATURE": 0.9,
        "OUTLIER_REMOVAL_STD": None,
        "POLYNOMIAL_FEATURES": "no",
        "REGRESSION_Y_PREPROCESS_TRANSFORMS": (None, "safepower"),
        "ENABLE_GPU_PREPROCESSING": False,
        "FEATURE_SUBSAMPLING_METHOD": "random",
        "FEATURE_SUBSAMPLING_IMPORTANCE_TOP_K_COUNT": "auto",
    },
    "v2.5": {
        **_SHARED_RECIPE,
        "PREPROCESS_TRANSFORMS": (
            _preprocessor("quantile_uni_coarse", "numeric", "auto", 500, None),
            _preprocessor(
                "squashing_scaler_default",
                "ordinal_very_common_categories_shuffled",
                False,
                500,
                "svd_quarter_components",
            ),
        ),
        "SOFTMAX_TEMPERATURE": 0.9,
        "OUTLIER_REMOVAL_STD": None,
        "POLYNOMIAL_FEATURES": "no",
        "REGRESSION_Y_PREPROCESS_TRANSFORMS": (None, "safepower"),
        "ENABLE_GPU_PREPROCESSING": False,
        "FEATURE_SUBSAMPLING_METHOD": "random",
        "FEATURE_SUBSAMPLING_IMPORTANCE_TOP_K_COUNT": "auto",
    },
    "v2.6": {
        **_SHARED_RECIPE,
        "PREPROCESS_TRANSFORMS": (
            _preprocessor("quantile_uni", "numeric", False, 680, None),
            _preprocessor(
                "quantile_uni",
                "ordinal_very_common_categories_shuffled",
                "auto",
                500,
                "svd_quarter_components",
            ),
        ),
        "SOFTMAX_TEMPERATURE": 0.9,
        "OUTLIER_REMOVAL_STD": None,
        "POLYNOMIAL_FEATURES": 10,
        "REGRESSION_Y_PREPROCESS_TRANSFORMS": ("none",),
        "ENABLE_GPU_PREPROCESSING": False,
        "FEATURE_SUBSAMPLING_METHOD": "balanced",
        "FEATURE_SUBSAMPLING_IMPORTANCE_TOP_K_COUNT": "auto",
    },
    "v3": {
        **_SHARED_RECIPE,
        "PREPROCESS_TRANSFORMS": (
            _preprocessor(
                "squashing_scaler_default",
                "ordinal_very_common_categories_shuffled",
                False,
                500,
                "svd_quarter_components",
            ),
            _preprocessor("quantile_uni", "numeric", "auto", 500, None),
        ),
        "SOFTMAX_TEMPERATURE": 0.9,
        "OUTLIER_REMOVAL_STD": None,
        "POLYNOMIAL_FEATURES": "no",
        "REGRESSION_Y_PREPROCESS_TRANSFORMS": (None, "safepower"),
        "ENABLE_GPU_PREPROCESSING": True,
        "FEATURE_SUBSAMPLING_METHOD": "auto",
        "FEATURE_SUBSAMPLING_IMPORTANCE_TOP_K_COUNT": 150,
    },
    "v3.5": {
        **_SHARED_RECIPE,
        "PREPROCESS_TRANSFORMS": (
            _preprocessor("none", "ordinal_shuffled", False, 768, None),
        ),
        "MAX_UNIQUE_FOR_CATEGORICAL_FEATURES": 1_000_000,
        "SOFTMAX_TEMPERATURE": 1.0,
        "OUTLIER_REMOVAL_STD": 12.0,
        "POLYNOMIAL_FEATURES": "no",
        "REGRESSION_Y_PREPROCESS_TRANSFORMS": (None, "safepower"),
        "ENABLE_GPU_PREPROCESSING": True,
        "FEATURE_SUBSAMPLING_METHOD": "balanced",
        "FEATURE_SUBSAMPLING_IMPORTANCE_TOP_K_COUNT": 150,
    },
}
"""Each version's own recipe (``transforms="auto"``): every ``InferenceConfig``
field that changes a regression prediction on numeric or categorical columns,
as the checkpoint stores it (v2.6 and later) or, for v2 and v2.5, which predate
stored configs, as tabpfn 9.0.0's ``InferenceConfig.get_default`` writes it.
Copied here so that a tabpfn upgrade cannot change what ``"auto"`` runs.
``OUTLIER_REMOVAL_STD`` is the resolved value (upstream's ``"auto"`` is None for
a regressor), and ``SOFTMAX_TEMPERATURE`` the checkpoint's calibrated one; both
are what ``"auto"`` resolves to, and are handed over as such. A categorical
column with more distinct values than ``MAX_UNIQUE_FOR_CATEGORICAL_FEATURES``
(a missing value counts as one) is read as numbers.
"""
# The fast variant is the same recipe on a smaller checkpoint.
_RECIPES["v3.5-fast"] = _RECIPES["v3.5"]

_CLASS_RECIPES: dict[str, dict[str, Any]] = {
    "v2": {
        "PREPROCESS_TRANSFORMS": (
            _preprocessor(
                "quantile_uni_coarse",
                "ordinal_very_common_categories_shuffled",
                "auto",
                1_000_000,
                "svd",
            ),
            _preprocessor("none", "numeric", False, 1_000_000, None),
        ),
        "OUTLIER_REMOVAL_STD": 12.0,
        "CLASS_SHIFT_METHOD": "shuffle",
        "MAX_NUMBER_OF_CLASSES": 10,
        "USE_SKLEARN_16_DECIMAL_PRECISION": False,
    },
    "v2.5": {
        "PREPROCESS_TRANSFORMS": (
            _preprocessor(
                "squashing_scaler_default",
                "ordinal_very_common_categories_shuffled",
                False,
                500,
                "svd_quarter_components",
            ),
            _preprocessor("none", "numeric", False, 500, None),
        ),
        "OUTLIER_REMOVAL_STD": 12.0,
        "CLASS_SHIFT_METHOD": "shuffle",
        "MAX_NUMBER_OF_CLASSES": 10,
        "USE_SKLEARN_16_DECIMAL_PRECISION": False,
    },
    "v2.6": {
        "PREPROCESS_TRANSFORMS": (
            _preprocessor("quantile_uni", "numeric", False, 680, None),
            _preprocessor(
                "quantile_uni",
                "ordinal_very_common_categories_shuffled",
                False,
                500,
                "svd_quarter_components",
            ),
        ),
        "OUTLIER_REMOVAL_STD": None,
        "POLYNOMIAL_FEATURES": "no",
        "CLASS_SHIFT_METHOD": "shuffle",
        "MAX_NUMBER_OF_CLASSES": 10,
        "USE_SKLEARN_16_DECIMAL_PRECISION": False,
    },
    "v3": {
        "PREPROCESS_TRANSFORMS": (
            _preprocessor(
                "squashing_scaler_default",
                "ordinal_very_common_categories_shuffled",
                False,
                200,
                "svd_quarter_components",
            ),
            _preprocessor("quantile_uni", "numeric", False, 200, None),
        ),
        "OUTLIER_REMOVAL_STD": 12.0,
        "CLASS_SHIFT_METHOD": "shuffle",
        "MAX_NUMBER_OF_CLASSES": 160,
        "USE_SKLEARN_16_DECIMAL_PRECISION": False,
    },
    "v3.5": {
        "CLASS_SHIFT_METHOD": "shuffle",
        "MAX_NUMBER_OF_CLASSES": 160,
        "USE_SKLEARN_16_DECIMAL_PRECISION": False,
    },
}
"""The ``InferenceConfig`` fields each classifier changes or adds to its
version's recipe (:data:`_RECIPES`), as each classifier checkpoint stores them
(with ``"auto"`` outlier clipping resolved to ``12.0`` on v2, v2.5 and v3,
and explicit ``None`` on v2.6).
"""
_CLASS_RECIPES["v3.5-fast"] = _CLASS_RECIPES["v3.5"]


def _upstream_settings(
    version: str,
    group: _members.MemberGroup,
    outlier_threshold: float | None,
    n_estimators: int,
    class_shuffle: bool | None = None,
) -> dict[str, Any]:
    """The ``inference_config`` a member group hands TabPFN, as plain data.

    Every prediction-changing field is set here, so none is left to the
    checkpoint or the installed tabpfn: the version's own recipe, or for a
    group of explicit transforms that recipe stripped of its extras. A
    bagged member under the recipe runs the one preprocessor and target
    transform upstream gives that member of the whole ensemble
    (:func:`_recipe_slot`), so the bagged ensemble keeps the recipe's mix.
    A classifier adds its version's :data:`_CLASS_RECIPES`, and hands its
    members the preprocessors alone, having no target transform.

    Args:
        version: The TabPFN version.
        group: The member group.
        outlier_threshold: The resolved ``outlier_threshold``, or None.
        n_estimators: The size of the whole ensemble.
        class_shuffle: For a classifier, whether its members permute the
            classes; None for a regressor.

    Returns:
        ``InferenceConfig`` field names to values, the preprocessors as
        dicts of ``PreprocessorConfig`` fields. ``SUBSAMPLE_SAMPLES`` is
        always None: a bagged member's regressor is given its rows alone.
    """
    settings = {
        field: value
        for field, value in _RECIPES[version].items()
        # Handed over as the estimator's own argument instead.
        if field != "SOFTMAX_TEMPERATURE"
    }
    if class_shuffle is not None:
        settings.update(_CLASS_RECIPES[version])
        if not class_shuffle:
            settings["CLASS_SHIFT_METHOD"] = None
    if group.native_transforms is not None:
        # An explicit recipe: the named transforms and none of the extras,
        # with the version's own limit on features per member and its own
        # encoding of categories (its first that does not read them as
        # numbers). Upstream gives each listed config an equal share of the
        # members, repeats included, so one cycle of the plan keeps its
        # weights.
        preprocessors = settings["PREPROCESS_TRANSFORMS"]
        limit = max(
            config["max_features_per_estimator"] for config in preprocessors
        )
        encoding = next(
            config["categorical_name"]
            for config in preprocessors
            if config["categorical_name"] != "numeric"
        )
        settings["PREPROCESS_TRANSFORMS"] = tuple(
            _preprocessor(name, encoding, original, limit, None)
            for name, original in _shortest_period(group.native_transforms)
        )
        settings["FINGERPRINT_FEATURE"] = False
        settings["POLYNOMIAL_FEATURES"] = "no"
        settings["REGRESSION_Y_PREPROCESS_TRANSFORMS"] = (None,)
    elif group.rows is not None:
        targets = settings["REGRESSION_Y_PREPROCESS_TRANSFORMS"]
        preprocessor, target = _recipe_slot(
            {
                **settings,
                "REGRESSION_Y_PREPROCESS_TRANSFORMS": (
                    targets if class_shuffle is None else (None,)
                ),
            },
            group.members[0].index,
            n_estimators,
        )
        settings["PREPROCESS_TRANSFORMS"] = (preprocessor,)
        settings["REGRESSION_Y_PREPROCESS_TRANSFORMS"] = (target,)
    # No column is guessed to be a category: upstream would otherwise take
    # an undeclared one with fewer than four distinct values in over 100
    # rows for one and encode it. A column needs one value to count as
    # numeric, and one with fewer is constant, which upstream drops anyway.
    settings["MIN_UNIQUE_FOR_NUMERICAL_FEATURES"] = 1
    settings["OUTLIER_REMOVAL_STD"] = outlier_threshold
    if not group.feature_shuffle:
        settings["FEATURE_SHIFT_METHOD"] = None
    settings["SUBSAMPLE_SAMPLES"] = None
    return settings


@dataclasses.dataclass(frozen=True)
class _ConstantClassGroup:
    """A one-row or constant-target class group with a single label."""

    constant_class: int


def _recipe_slot(
    settings: Mapping[str, Any], index: int, n_estimators: int
) -> tuple[dict[str, Any], str | None]:
    """The preprocessor and target transform upstream gives one member.

    Upstream pairs every preprocessor with every target transform and hands
    the pairs out in equal blocks, in order, with any remainder going to the
    first pairs (``generate_regression_ensemble_configs``).

    Args:
        settings: The recipe, with ``PREPROCESS_TRANSFORMS`` and
            ``REGRESSION_Y_PREPROCESS_TRANSFORMS``.
        index: The member's position in the ensemble.
        n_estimators: The size of the whole ensemble.

    Returns:
        A tuple ``(preprocessor, target_transform)``.

    Examples:
        >>> recipe = {
        ...     "PREPROCESS_TRANSFORMS": ("a", "b"),
        ...     "REGRESSION_Y_PREPROCESS_TRANSFORMS": (None, "safepower"),
        ... }
        >>> [_recipe_slot(recipe, i, 5)[0] for i in range(5)]
        ['a', 'a', 'b', 'b', 'a']
        >>> [_recipe_slot(recipe, i, 5)[1] for i in range(5)]
        [None, 'safepower', None, 'safepower', None]
    """
    pairs = list(
        itertools.product(
            settings["PREPROCESS_TRANSFORMS"],
            settings["REGRESSION_Y_PREPROCESS_TRANSFORMS"],
        )
    )
    per_pair = n_estimators // len(pairs)
    if index < per_pair * len(pairs):
        return pairs[index // per_pair]
    return pairs[index - per_pair * len(pairs)]


def _cache_options(kv_cache: bool | str) -> dict[str, Any]:
    """TabPFN's fit mode and cache precision for a ``kv_cache`` value.

    Upstream quantises its cache to int8 by default on v3 and later, which
    changes the outputs; ``True`` asks for full precision, so caching is
    exact. Without the cache, upstream ignores the precision.
    """
    fit_mode = "fit_preprocessors" if kv_cache is False else "fit_with_cache"
    precision = kv_cache if isinstance(kv_cache, str) else "auto"
    return {"fit_mode": fit_mode, "kv_cache_precision": precision}


class TabPFNBarDistribution(_ensemble.ContextEnsembleEstimator):
    """Target distributions from the bucket masses TabPFN predicts.

    The parameters every backend shares mean what :doc:`/guide/interface`
    states; each entry below adds only what differs on TabPFN.

    Args:
        version: Which TabPFN to run, in upstream's own vocabulary: ``"v2"``,
            ``"v2.5"``, ``"v2.6"``, ``"v3"``, ``"v3.5"`` (the default) or
            ``"v3.5-fast"``. Each is a separately pinned checkpoint, so
            sweeping this parameter compares model versions on equal terms.
            They differ in more than accuracy: ``"v2"`` is the only one under
            a commercial-use license, and it and ``"v2.5"`` declare much
            smaller context limits than v3 (see
            ``ignore_pretraining_limits``).
        n_estimators: Ensemble members, each a forward pass over a
            differently preprocessed view of the data.
        transforms: Per-member feature transforms. ``"auto"`` is the
            version's own recipe, pinned in :data:`_RECIPES` and
            :data:`_CLASS_RECIPES`: its preprocessors, including any SVD
            components and original columns they append, the fingerprint
            feature, polynomial features on v2.6 regression, the target
            transforms, and any soft clip. An explicit value has no
            fingerprint or polynomial features, no SVD and the identity
            target transform, and encodes categorical columns as the recipe's
            first preprocessor that encodes them does (ordinal codes, shuffled
            per member; on v2 to v3 only for columns whose rarest category
            has at least ten rows and that have fewer distinct values than a
            tenth of the rows). TabPFN runs only ``none`` natively (its other
            transforms are not the package's) and lazy applies the rest. What
            runs whatever the recipe: the removal of constant columns and
            TabPFN's internal standardization.
        feature_shuffle: TabPFN's own feature shuffling.
        bag_size: Context rows per member. Each member is then a model
            of its own, fitted on its bag: its preprocessing, outlier clip,
            target standardization and buckets all come from those rows, and
            only the bag must lie within the limits
            ``ignore_pretraining_limits`` describes, so bagging is how TabPFN
            takes a context larger than them.
        kv_cache: Cache the context's keys and values at fit: ``True``
            (exact, full precision), ``"int8"`` or ``"fp8"`` (quantised:
            smaller, not exact; v3 and later only), or ``False``.
            ``"fp8"`` cannot run on MPS: there ``device="auto"`` runs on
            the CPU with a warning, and ``device="mps"`` raises
            ValueError. Unless ``False``, the gradient methods of
            :func:`lazy.interp.explain` and an adapter's training also read
            a constant context from a cache.
        y_grid: Default output grid; the native grid is the bar
            distribution's own buckets, in full.
        categorical_features: TabPFN encodes the columns marked categorical
            itself, as each preprocessor of the recipe says, and leaves
            them out of its soft clip. Up to v3, a marked column with more
            than 30 distinct values (a missing value counts as one) is read
            as numbers, as the checkpoints configure it.
        device: Where to run.
        random_state: The ensemble's seed.
        softmax_temperature: Temperature on the bucket logits. ``"auto"`` is
            the version's calibrated value: 0.9, and 1.0 on v3.5 and
            v3.5-fast.
        mixed_precision: On CUDA, TabPFN's autocast (float16) path; float32
            on a CPU, where upstream would choose bfloat16 on CPUs with fast
            bfloat16.
        outlier_threshold: TabPFN's own soft clip (``OUTLIER_REMOVAL_STD``).
            Under ``transforms="auto"``, ``"auto"`` for regression is 12.0 on
            v3.5 and v3.5-fast and none before v3.5; for classification, it is
            12.0 on every version except v2.6 (none).
        ignore_pretraining_limits: Pass ``True`` to run a context larger than
            the row count the checkpoint declares it was pretrained for, or
            more than upstream allows on a CPU, which otherwise raises.
            Predictions beyond that limit are extrapolation, so this is
            opt-in -- though TabPFN-3 declares a million rows. Under
            bagging only each member's bag is checked, so a ``bag_size``
            within the limit runs any context without it.
        chunk_size: Query rows per forward pass. TabPFN's attention builds
            its keys and values from the context rows alone and its
            preprocessors are fitted on the context, so a row's answer does
            not depend on its chunk, to float rounding on a CPU.
        progress: A progress bar over the query rows.
        verbose: Print log messages to stdout.
        task: ``"auto"``, ``"regression"`` or ``"classification"``; v2 to v2.6
            classify up to 10 classes natively and v3 to v3.5-fast up to 160.
            Versions v2 to v3 load their own pinned classifier checkpoints.
        class_shuffle: TabPFN's permutation of the classes per member
            (``CLASS_SHIFT_METHOD="shuffle"``; None when False).
        class_prior: Target class prior for classifiers: ``"context"`` (the
            default), ``"uniform"``, a mapping ``{label: weight}``, or a
            sequence of weights matching ``classes_``.

    Attributes:
        grid_: The resolved default output grid.
        native_grid_: The bar distribution's buckets in the target's units, a
            histogram-normalised grid, set at fit; under bagging, the union
            of every member's buckets.
        checkpoint_: The pinned checkpoint file, a :class:`pathlib.Path`.
        provenance_: Which weights, code and ensemble answered, as a dict.
        regressor_: The fitted ``tabpfn.TabPFNRegressor``, or for classes the
            ``tabpfn.TabPFNClassifier``, when one serves the whole ensemble.
        handles_: Every fitted regressor, one per member group.
        borders_: The first member group's bucket borders in the target's
            units, shape (``n_buckets_`` + 1,); fixed at fit by its context
            targets' mean and spread, which under bagging is its bag's.
        n_buckets_: How many buckets the bar distribution has.
        n_context_: Context rows ``fit`` was given.

    Examples:
        >>> est = TabPFNBarDistribution(n_estimators=8, chunk_size=50_000)
        >>> est.chunk_size
        50000
        >>> TabPFNBarDistribution(version="v2.5").name_
        'tabpfn:v2.5'
    """

    backend = "tabpfn"
    display_name = "TabPFN"
    method_note = "Bucket masses of TabPFN's bar distribution."
    extra = "tabpfn"
    upstream_package = "tabpfn"
    native_output = "histogram"
    native_transforms = _native_transforms()
    # A regressor per bag: upstream's own subsampling standardizes the
    # target on the whole context (see the module docstring).
    supports_native_bagging = False
    native_outlier_clipping = True
    native_categorical = True
    # Only the fast checkpoint is quick enough on a CPU, where upstream
    # allows 5,000 context rows.
    cpu_friendly_versions = ("v3.5-fast",)
    # The v3.5 architecture feeds the network each cell's midrank among the
    # context's values of its column (upstream's `_in_context_ecdf`).
    ranking_versions = ("v3.5", "v3.5-fast")
    differentiable_missing = True
    cpu_note = (
        " and refuses more than 5,000 context rows there (1,000 before v3)"
        " unless ignore_pretraining_limits=True"
    )
    kv_cache_modes = (True, False, "int8", "fp8")
    # Float rounding: the cached rows batch differently. On AMD CPUs the
    # checks' densities agree exactly; on Intel Xeon runners one of 8,000
    # differed by 3.1e-5 relatively, 1.7e-5 of the peak.
    kv_cache_rtol = 1e-4
    recipes = _RECIPES
    # The classes each classifier checkpoint takes natively: 160 from v3 on
    # and 10 before, as each pinned classifier checkpoint declares.
    max_classes = {
        version: recipe["MAX_NUMBER_OF_CLASSES"]
        for version, recipe in _CLASS_RECIPES.items()
    }
    unconfirmed_classes = frozenset()
    softmax_temperature_key = "SOFTMAX_TEMPERATURE"
    outlier_threshold_key = "OUTLIER_REMOVAL_STD"

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        version: str = "v3.5",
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
        ignore_pretraining_limits: bool = False,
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
        self.ignore_pretraining_limits = ignore_pretraining_limits
        self.progress = progress
        self.verbose = verbose
        self.task = task
        self.class_shuffle = class_shuffle
        self.class_prior = class_prior
        self.class_extension = class_extension

    @classmethod
    def clear_upstream_caches(cls) -> None:
        """Empties the checkpoint caches TabPFN keeps of its own.

        TabPFN holds the last checkpoint it read in memory, beside the network
        built from it, and, when ``$TABPFN_MODEL_CACHE_SIZE`` asks, the built
        networks too. Neither is touched before tabpfn is imported.
        """
        model_loading = sys.modules.get("tabpfn.model_loading")
        if model_loading is None:
            return
        cached = model_loading._load_checkpoint_cached  # noqa: SLF001 - upstream's.
        cached.cache_clear()
        model_loading.clear_built_model_cache()

    def _import_backend(self) -> types.ModuleType:
        """Imports ``tabpfn``, its quantiles fitted by ``quantile_method``.

        TabPFN's torch quantile transformer, its GPU path, computes linear
        quantiles, as scikit-learn did before 1.10, so the model expects
        ``"linear"``; its CPU path fits ``AdaptiveQuantileTransformer``, a
        subclass of scikit-learn's, by the installed scikit-learn's method.
        """
        tabpfn = super()._import_backend()
        steps = importlib.import_module(
            "tabpfn.preprocessing.steps.adaptive_quantile_transformer"
        )
        _compat.use_quantile_method(
            steps.AdaptiveQuantileTransformer, self.quantile_method
        )
        return tabpfn

    def _check_backend_params(self) -> None:
        if not isinstance(self.ignore_pretraining_limits, bool):
            raise ValueError(
                "ignore_pretraining_limits must be a bool: "
                f"{self.ignore_pretraining_limits=}"
            )
        if (
            self.kv_cache in ("int8", "fp8")
            and self.version in _UNQUANTISED_VERSIONS
        ):
            raise ValueError(
                f"TabPFN {self.version} has no quantised key/value cache, so "
                f"kv_cache={self.kv_cache!r} would run at full precision; "
                "use kv_cache=True, or version='v3' or later"
            )

    def _device_problem(self, device: str) -> str | None:
        if self.kv_cache == "fp8" and device == "mps":
            return (
                "kv_cache='fp8' needs float8, which PyTorch lacks on MPS; "
                "kv_cache='int8' or True runs there"
            )
        return None

    def _fit_group(
        self,
        X: _typing.FloatArray,
        y: _typing.FloatArray,
        group: _members.MemberGroup,
    ) -> Any:
        # The pinned checkpoint is handed over loaded, never left to
        # TabPFN's own default (the newest version it knows, which moves with
        # the package): this way `CHECKPOINTS` is the authority on which
        # TabPFN answers, and `version` means something.
        # Every other argument is passed too, at the value upstream defaults
        # to today, so that a later default cannot change a prediction.
        # auto_scale_n_estimators acts only on n_estimators="auto", and
        # n_jobs does nothing; both are deprecated upstream.
        tabpfn = self._import_backend()
        regressor = self._fitted(
            tabpfn.TabPFNRegressor(**self._upstream_arguments(tabpfn, group)),
            X,
            y,
        )
        if group.index == 0:
            self.borders_ = _bucket_borders(regressor)
            self.n_buckets_ = int(self.borders_.size - 1)
        return regressor

    def _upstream_arguments(
        self, tabpfn: types.ModuleType, group: _members.MemberGroup
    ) -> dict[str, Any]:
        """The arguments a group's ``TabPFNRegressor`` is handed, in full.

        A ``TabPFNClassifier`` takes them too, with its own
        ``inference_config`` (:meth:`_inference_config`) and one argument
        more, ``balance_probabilities``.
        """
        return {
            "n_estimators": group.n_members,
            "model_path": self._model_specs(tabpfn),
            "device": self.device_,
            "random_state": group.seed,
            "categorical_features_indices": (
                np.flatnonzero(self._categorical_columns(group)).tolist()
                or None
            ),
            "group_col": None,
            "softmax_temperature": self._temperature(),
            "average_before_softmax": False,
            "tuning_config": None,
            "ignore_pretraining_limits": self.ignore_pretraining_limits,
            "show_progress_bar": False,
            "inference_precision": self._inference_precision(),
            "inference_config": self._inference_config(group),
            "presets": None,
            "memory_saving_mode": "auto",
            "enable_torch_compile": False,
            "keep_cache_on_device": True,
            "kv_cache_on_host": None,
            "n_preprocessing_jobs": 1,
            "n_jobs": None,
            "auto_scale_n_estimators": True,
            "differentiable_input": False,
            "eval_metric": None,
            **_cache_options(self.kv_cache),
        }

    def _fitted(self, estimator: Any, X: Any, y: Any) -> Any:
        """Fits upstream's estimator, naming bagging as a way past its limit.

        Args:
            estimator: A ``TabPFNRegressor`` or ``TabPFNClassifier``.
            X: The group's prepared context features.
            y: Their targets, or their classes' codes.

        Returns:
            The fitted estimator.
        """
        try:
            estimator.fit(X, y)
        except (ValueError, RuntimeError) as error:
            remedied = _with_bagging_remedy(error, estimator, len(X), self)
            if remedied is error:
                raise
            raise remedied from error
        # Upstream reads model_path only at fit, so a saved regressor names
        # the checkpoint, as one given the path does, not the spec's copies.
        estimator.model_path = path_for_tabpfn(self.checkpoint_)
        return estimator

    def _active_recipe(self) -> Mapping[str, Any]:
        """The pinned recipe in force for this version and task."""
        base = self._pinned_recipe(self.version)
        if self._classifies() and self.version in _CLASS_RECIPES:
            return {**base, **_CLASS_RECIPES[self.version]}
        return base

    def _auto_softmax_temperature(self) -> float | None:
        return float(self._active_recipe()[self.softmax_temperature_key])

    def _auto_outlier_threshold(self) -> float | None:
        value = self._active_recipe()[self.outlier_threshold_key]
        return None if value is None else float(value)

    def _checkpoint_spec(self) -> _hub.Checkpoint:
        # Versions before v3.5 hold their classification weights in a
        # separate checkpoint; v3.5 and v3.5-fast carry both heads in one.
        spec = super()._checkpoint_spec()
        if self._classifies() and spec.task == "regression":
            return _hub.get_checkpoint(
                self.backend or "", f"{self.version}:classifier"
            )
        return spec

    def _has_class_head(self) -> bool:
        # Only the versions whose classifier lazy pins classify.
        return self.version in _CLASS_RECIPES

    def _fit_class_group(
        self,
        X: _typing.FloatArray,
        y: _typing.IntArray,
        group: _members.MemberGroup,
    ) -> Any:
        present = np.unique(y)
        if present.size == 1:
            return _ConstantClassGroup(int(present[0]))
        tabpfn = self._import_backend()
        return self._fitted(
            tabpfn.TabPFNClassifier(
                **self._upstream_arguments(tabpfn, group),
                # Upstream's own correction for imbalanced classes: off.
                balance_probabilities=False,
            ),
            X,
            y,
        )

    def _predict_class_group(
        self, handle: Any, X: _typing.FloatArray
    ) -> _typing.FloatArray:
        if isinstance(handle, _ConstantClassGroup):
            logits = np.full((len(X), self._group_n_classes()), -np.inf)
            logits[:, handle.constant_class] = 0.0
            return logits
        # Each member's logits, the classes' permutation undone, then the
        # log of the mean of their softmaxes at the temperature, in float64,
        # as upstream's average_before_softmax=False takes it in float32.
        members = np.asarray(handle.predict_raw_logits(X), dtype=np.float64)
        log_probabilities = special.log_softmax(
            members / self._temperature(), axis=-1
        )
        pooled = special.logsumexp(log_probabilities, axis=0) - np.log(
            len(members)
        )
        logits = np.full((len(X), self._group_n_classes()), -np.inf)
        # A bag that lacks a class has no column for it.
        logits[:, np.asarray(handle.classes_, dtype=np.intp)] = pooled
        return logits

    def _model_specs(self, tabpfn: types.ModuleType) -> Any:
        """The shared network, as the model spec of one upstream regressor.

        A ``TabPFNRegressor`` given a checkpoint path loads its own copy of
        the network, so the regressors of a bagged ensemble (one per member)
        would hold ``n_estimators`` copies on the device, and every refit
        would read the checkpoint again. Given a model spec as
        ``model_path``, it runs on the spec's network by reference, so every
        regressor runs on the one :meth:`_network` loads. Upstream's
        networks hold no state between calls (the key/value cache lives in
        the inference engine), so they can share one. A fit moves and
        rescales the bar distribution, and may change the configs, so each
        regressor gets its own copies of them.

        Args:
            tabpfn: The imported ``tabpfn`` package.

        Returns:
            A ``tabpfn.base`` model spec.
        """
        models, architectures, bardist, config = self._network()
        (model,) = models
        return tabpfn.base.ModelSpecs(
            model, *copy.deepcopy((architectures[0], config, bardist))
        )

    def _network_loader(self) -> tuple[Any, Callable[..., Any]]:
        """The estimators' precision (and task when split) and loader.

        A regressor or classifier moves the network to the device and casts it
        in place, so both precision and whether a dedicated classifier
        checkpoint was loaded belong in the network's key.
        """
        tabpfn = self._import_backend()
        precision = self._inference_precision()
        if self._checkpoint_spec().task == "classification":
            precision = f"{precision}:classifier"
        return precision, tabpfn.base.initialize_tabpfn_model

    def _read_network(
        self, load: Callable[..., Any], checkpoint: pathlib.Path
    ) -> Any:
        """Loads the checkpoint onto ``device_``, as its own network.

        Upstream's built-model cache (``$TABPFN_MODEL_CACHE_SIZE``) shares a
        network by reference, and a regressor moves and casts it in place,
        so each of lazy's keys must get a network of its own. The cache is
        keyed by the devices and forced dtype, passed here as the regressor
        computes them.

        Returns:
            Upstream's models, architecture configs, bar distribution and
            inference config.
        """
        tabpfn = self._import_backend()
        precision = self._inference_precision()
        which = (
            "classifier"
            if self._checkpoint_spec().task == "classification"
            else "regressor"
        )
        loaded = load(
            model_path=path_for_tabpfn(checkpoint),
            which=which,
            devices=tabpfn.utils.infer_devices(self.device_),
            # As upstream's determine_precision: autocast forces none.
            force_inference_dtype=None
            if precision == "autocast"
            else precision,
        )
        for model in loaded[0]:
            model.to(self.device_)
        return loaded

    def _inference_precision(self) -> Any:
        """Upstream's ``inference_precision``: autocast, or float32.

        Upstream's own default, ``"auto"``, autocasts on a GPU (float16) and
        on a CPU with fast bfloat16 (AMX, AVX512-BF16, Zen 4); here only
        ``mixed_precision_`` autocasts, which is never on a CPU.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        return "autocast" if self.mixed_precision_ else torch.float32

    def _inference_config(self, group: _members.MemberGroup) -> dict[str, Any]:
        """The ``inference_config`` a group hands TabPFN, ready to pass."""
        import tabpfn.preprocessing.configs  # noqa: PLC0415 - optional extra.

        settings = _upstream_settings(
            self.version,
            group,
            self.outlier_threshold_,
            self._n_members(),
            self._class_shuffle(),
        )
        settings["PREPROCESS_TRANSFORMS"] = [
            tabpfn.preprocessing.configs.PreprocessorConfig(**fields)
            for fields in settings["PREPROCESS_TRANSFORMS"]
        ]
        return settings

    def _class_shuffle(self) -> bool | None:
        """``class_shuffle`` for a classifier, None for a regressor."""
        if self._classifies():
            return self.class_shuffle
        return None

    def _recipe(self) -> dict[str, Any]:
        # What each group handed upstream; a bagged member's rows follow
        # from random_state.
        upstream = [
            _upstream_settings(
                self.version,
                group,
                self.outlier_threshold_,
                self._n_members(),
                self._class_shuffle(),
            )
            for group in self.member_groups_
        ]
        return {
            **super()._recipe(),
            **self._relocated_provenance(),
            "inference_config": upstream,
        }

    def _relocated_provenance(self) -> dict[str, Any]:
        return {
            "inference_precision": (
                "autocast" if self.mixed_precision_ else "float32"
            )
        }

    def __getstate__(self) -> dict[str, Any]:
        """Pickles the regressors without the network, loadable anywhere.

        The regressors share one network (:meth:`_model_specs`), which is
        left out and attached again on unpickling. The rest of each
        regressor, its key/value cache included, goes through
        ``torch.save``, so that :meth:`__setstate__` can load its tensors
        on the CPU, which a plain pickle of CUDA tensors cannot. The live
        model is only read.

        Returns:
            The state to pickle, with ``handles_`` as bytes.
        """
        state = super().__getstate__()
        if "handles_" in state:
            state["handles_"] = _without_networks(state["handles_"])
            state.pop("regressor_", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle, its regressors on this model's device.

        Regressors written by :meth:`__getstate__` load on the CPU and get
        the network from :meth:`_network`, as a fit's do, which needs the
        pinned checkpoint on this machine and downloads it if it is missing.
        A ``handles_`` of whole regressors, each with its network, loads as
        it is; regressors pickled together share that network, which
        ``to`` moves in place, so they should share a device. Upstream's
        ``to`` then moves each regressor's network and key/value cache and
        sets its precision again, from ``inference_precision``, which is
        therefore set first.

        Args:
            state: The pickled ``__dict__``.
        """
        super().__setstate__(state)
        if "handles_" not in state:
            return
        if isinstance(self.handles_, bytes):
            import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

            self.handles_ = torch.load(
                io.BytesIO(self.handles_),
                map_location="cpu",
                weights_only=False,
            )
            real = [
                handle
                for handle in self.handles_
                if not isinstance(handle, _ConstantClassGroup)
            ]
            if real:
                (network,), *_ = self._network()
                for regressor in real:
                    regressor.models_ = [network]
                    # A bag with equal targets runs no network, so no engine.
                    engine = getattr(regressor, "executor_", None)
                    if engine is not None:
                        engine._set_models([network])  # noqa: SLF001 - upstream's.
            if len(self.handles_) == 1:
                self.regressor_ = self.handles_[0]
        else:
            real = [
                handle
                for handle in self.handles_
                if not isinstance(handle, _ConstantClassGroup)
            ]
            # Whole regressors bring their own networks, frozen as a loaded
            # network is, so the pass and predict run the same kernels.
            for regressor in real:
                _differentiable.frozen_on_load(
                    getattr(regressor, "models_", [])
                )
        precision = self._inference_precision()
        for regressor in real:
            regressor.inference_precision = precision
            regressor.to(self.device_)

    def _predict_group(
        self, handle: Any, X: _typing.FloatArray
    ) -> distributions.HistogramDistribution:
        borders, masses = bucket_masses(
            handle.predict(X, output_type="full"), handle
        )
        return distributions.HistogramDistribution(borders, masses)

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
        (config,) = handle.inference_config_.PREPROCESS_TRANSFORMS
        if X.shape[1] > config.max_features_per_estimator:
            raise ValueError(
                "a differentiable forward pass needs at most "
                f"{config.max_features_per_estimator} features per member, "
                "which TabPFN would otherwise subsample; group "
                f"{group.index} has {X.shape[1]}"
            )
        tabpfn = self._import_backend()
        _install_observed_znorm()
        classifier = tabpfn.TabPFNClassifier(
            **{
                **handle.get_params(),
                "model_path": self._model_specs(tabpfn),
                "differentiable_input": True,
                "fit_mode": "fit_preprocessors",
            }
        )
        configs = _differentiable_members(handle.ensemble_configs_)
        initialize = classifier._initialize_for_differentiable_input  # noqa: SLF001 - upstream's.
        n_present = int(present.size)

        def with_members(
            X: Any, y: Any, rng: Any
        ) -> tuple[list[Any], Any, Any]:
            """Upstream's set-up, with the plain fit's members."""
            _, X, y = initialize(X=X, y=y, rng=rng)
            classifier.n_estimators_ = len(configs)
            classifier.n_classes_ = n_present
            classifier.classes_ = torch.arange(n_present)
            return configs, X, y

        classifier._initialize_for_differentiable_input = with_members  # noqa: SLF001 - upstream's.
        device = torch.device(self.device_)
        X_step, query_step = _raw_steps(handle.ensemble_configs_, X, query)
        classifier.fit_with_differentiable_input(
            X_step.to(device, torch.float32),
            torch.as_tensor(local_y, dtype=torch.long, device=device),
        )
        if members is not None:
            engine = classifier.executor_
            engine.ensemble_members = [
                engine.ensemble_members[run]
                for run in _differentiable.member_runs(
                    members, len(engine.ensemble_members), group.n_members
                )
            ]
            classifier.n_estimators_ = len(engine.ensemble_members)
        _differentiable.frozen(*classifier.models_)
        n_points = _differentiable.rank_smoothing()
        smoothing = (
            None
            if n_points is None or not self._ranks_queries()
            else (len(X_step), len(query_step), n_points)
        )
        chunk = None
        if self._caches_context(X_step):
            chunk = (
                int(self.chunk_size)
                if smoothing is None and self.chunk_size
                else max(len(query_step), 1)
            )
        with (
            _soft_query_ranks(smoothing),
            _cached_context(classifier.models_, chunk),
        ):
            raw = classifier.forward(
                query_step.to(device, torch.float32),
                use_inference_mode=True,
                return_raw_logits=True,
            )
        temperature = self._temperature()
        full[:, np.asarray(present, dtype=np.intp)] = (
            _differentiable.mean_of_softmaxes(
                [
                    (member.cpu().double() / temperature).log_softmax(-1)
                    for member in raw
                ]
            )
        )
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
        # Upstream's differentiable path z-normalizes the features where a
        # plain fit's "none" leaves them, which its network reads alike. It
        # runs the plain fit's own members (shuffles, target transforms),
        # with the fingerprint and the soft clip, which read the raw
        # values, computed here; see _differentiable_members.
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        # Unused: upstream's differentiable fit runs on X, moved or not.
        del context_moves

        (config,) = handle.inference_config_.PREPROCESS_TRANSFORMS
        if X.shape[1] > config.max_features_per_estimator:
            raise ValueError(
                "a differentiable forward pass needs at most "
                f"{config.max_features_per_estimator} features per member, "
                "which TabPFN would otherwise subsample; group "
                f"{group.index} has {X.shape[1]}"
            )
        # The target is standardized here in float64, as a plain fit does,
        # since float32 cannot resolve a small spread about a large offset;
        # upstream's own standardization of it is then the identity.
        mean, std = float(np.mean(y)), float(np.std(y))
        if std == 0:
            raise ValueError(
                "a differentiable forward pass needs a target that is not "
                f"constant in any bag; group {group.index}'s is constant"
            )
        tabpfn = self._import_backend()
        _install_observed_znorm()
        regressor = tabpfn.TabPFNRegressor(
            **{
                **handle.get_params(),
                "model_path": self._model_specs(tabpfn),
                "differentiable_input": True,
                "fit_mode": "fit_preprocessors",
            }
        )
        configs = _differentiable_members(handle.ensemble_configs_)
        initialize = regressor._initialize_for_differentiable_input  # noqa: SLF001 - upstream's.

        def with_members(X: Any, rng: Any) -> tuple[list[Any], Any]:
            """Upstream's set-up, with the plain fit's members."""
            _, X = initialize(X=X, rng=rng)
            regressor.n_estimators_ = len(configs)
            return configs, X

        regressor._initialize_for_differentiable_input = with_members  # noqa: SLF001 - upstream's.
        device = torch.device(self.device_)
        X, query = _raw_steps(handle.ensemble_configs_, X, query)
        regressor.fit_with_differentiable_input(
            X.to(device, torch.float32),
            torch.as_tensor(
                (y - mean) / std, dtype=torch.float32, device=device
            ),
        )
        if members is not None:
            # Upstream seeds each member's preprocessing by its place among
            # the members, so every member is fitted, on the context alone,
            # and only those to run are kept.
            engine = regressor.executor_
            engine.ensemble_members = [
                engine.ensemble_members[run]
                for run in _differentiable.member_runs(
                    members, len(engine.ensemble_members), group.n_members
                )
            ]
            regressor.n_estimators_ = len(engine.ensemble_members)
        _differentiable.frozen(*regressor.models_)
        n_points = _differentiable.rank_smoothing()
        smoothing = (
            None
            if n_points is None or not self._ranks_queries()
            else (len(X), len(query), n_points)
        )
        cached = self._caches_context(X)
        # A smoothed rank's bandwidth reads every point of its cell's path,
        # so the queries then go against the cache in one chunk.
        chunk = None
        if cached:
            chunk = (
                int(self.chunk_size)
                if smoothing is None and self.chunk_size
                else max(len(query), 1)
            )
        # use_inference_mode picks upstream's standard path; with
        # differentiable_input it keeps the graph.
        with (
            _soft_query_ranks(smoothing),
            _cached_context(regressor.models_, chunk),
        ):
            _, outputs, borders = regressor.forward(
                query.to(device, torch.float32), use_inference_mode=True
            )
        # Each member's probabilities move onto the shared buckets, from its
        # own where its target was transformed, then are averaged, as
        # predict does with average_before_softmax=False.
        shared = regressor.znorm_space_bardist_.borders
        log_masses = _differentiable.mean_of_softmaxes(
            [
                _shared_log_masses(tabpfn, output, border, shared)
                for output, border in zip(outputs, borders, strict=True)
            ]
        )
        znorm = shared.detach().cpu().numpy()
        return _differentiable.TorchHistogram(
            _bucket_head.bucket_edges(
                np.asarray(znorm, dtype=np.float64), mean, std
            ),
            log_masses,
        )

    def _differentiates_own_recipe(self) -> bool:
        # The pass runs a plain fit's members (_differentiable_members) and
        # its fingerprint and clip (_raw_steps), not its preprocessors: each
        # must be "none" (v3.5's own), adding no column (no originals, SVD
        # or polynomial features), and read every column (v3.5 subsamples
        # above 768).
        real = [
            handle
            for handle in self.handles_
            if not isinstance(handle, _ConstantClassGroup)
        ]
        configs = itertools.chain.from_iterable(
            handle.ensemble_configs_ for handle in real
        )
        return all(
            config.preprocess_config.name == "none"
            and not config.preprocess_config.append_original
            and config.preprocess_config.global_transformer_name is None
            and config.polynomial_features == "no"
            for config in configs
        ) and not any(map(_subsamples_features, real))

    def _native_grid(self) -> grid_lib.Grid:
        return _bucket_head.native_grid(map(_bucket_borders, self.handles_))

    def _progress_postfix(
        self, dist: distributions.Distribution
    ) -> dict[str, Any]:
        del dist  # Unused: the bucket count is fixed at fit.
        return {"buckets": self.n_buckets_}


def _subsamples_features(handle: Any) -> bool:
    """Whether a fitted regressor's members read subsets of the columns."""
    preprocessor = getattr(handle, "ensemble_preprocessor_", None)
    subsets = getattr(preprocessor, "subsample_feature_indices", None) or []
    return any(subset is not None for subset in subsets)


def _differentiable_members(configs: list[Any]) -> list[Any]:
    """A plain fit's members, for upstream's differentiable path.

    Each keeps its shuffle and its target transform; its preprocessor is
    upstream's differentiable "none", and its fingerprint and soft clip are
    left to :func:`_raw_steps`, since upstream's differentiable path would
    apply them to z-normalized features, not to the raw ones that predict
    reads.

    Args:
        configs: The plain fit's ``ensemble_configs_``, whose preprocessors
            are all "none".

    Returns:
        A copy of each, as above.
    """
    from sklearn import base  # noqa: PLC0415 - only the pass needs it.

    return [
        dataclasses.replace(
            config,
            preprocess_config=dataclasses.replace(
                config.preprocess_config, differentiable=True
            ),
            add_fingerprint_feature=False,
            outlier_removal_std=None,
            **(
                {
                    "target_transform": (
                        None
                        if config.target_transform is None
                        else _TorchTarget(base.clone(config.target_transform))
                    )
                }
                if hasattr(config, "target_transform")
                else {}
            ),
        )
        for config in configs
    ]


def _raw_steps(configs: list[Any], X: Any, query: Any) -> tuple[Any, Any]:
    """The fingerprint and the soft clip of a plain fit, on the raw features.

    As predict's: after the constant context columns are dropped, each
    row's fingerprint, a hash of its values in float32, is appended as a
    column, with no gradient; then every column is softly clipped at
    ``outlier_removal_std`` standard deviations, with bounds from the
    context (upstream's ``TorchSoftClipOutliers``). Inside
    :func:`lazy.models._differentiable.smoothed_ranks`, each point of a
    row's path takes the row's own fingerprint, the last block's, so that
    the path changes the features alone. A missing value stays missing,
    with no gradient.

    Args:
        configs: The plain fit's ``ensemble_configs_``.
        X: The context features, a torch tensor of shape (n_rows,
            n_features).
        query: The query features, shape (n_queries, n_features).

    Returns:
        A tuple (context, query), float32, with the fingerprint as the last
        column if the members have one.
    """
    from tabpfn.preprocessing.steps import (  # noqa: PLC0415 - optional extra.
        add_fingerprint_features_step,
    )
    from tabpfn.preprocessing.torch import (  # noqa: PLC0415 - optional extra.
        torch_soft_clip_outliers,
    )
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    first = configs[0]
    if any(
        config.add_fingerprint_feature != first.add_fingerprint_feature
        or config.outlier_removal_std != first.outlier_removal_std
        for config in configs
    ):
        raise ValueError(
            "a differentiable forward pass needs every TabPFN member to share"
            " its fingerprint and its soft clip"
        )
    context = X.float()
    query = query.to(context.device, torch.float32)
    if first.add_fingerprint_feature:
        # Upstream decides which columns are constant in the fit's float64.
        wide = X.detach().double()
        kept = (wide[:1] != wide).any(dim=0) & ~wide.isnan().all(dim=0)
        step = add_fingerprint_features_step.AddFingerprintFeaturesStep()
        step.n_cells_ = int(len(context) * kept.sum())

        def hashed(rows: Any, is_test: bool) -> Any:
            """Each row's fingerprint, a column of shape (n_rows, 1)."""
            _, values, _ = step._transform(  # noqa: SLF001 - upstream's.
                rows.detach()[:, kept].cpu(), is_test=is_test
            )
            return torch.as_tensor(values, dtype=torch.float32).reshape(-1, 1)

        n_points = _differentiable.rank_smoothing() or 1
        if len(query) % n_points:
            raise ValueError(
                f"{len(query)} queries are not {n_points} points of each row"
            )
        rows = query[len(query) - len(query) // n_points :]
        context = torch.cat([context, hashed(context, False).to(context)], 1)
        query = torch.cat(
            [query, hashed(rows, True).repeat(n_points, 1).to(query)], 1
        )
    n_sigma = first.outlier_removal_std
    if n_sigma is not None:
        soft_clip = torch_soft_clip_outliers.TorchSoftClipOutliers(n_sigma)
        lower, upper = _differentiable.soft_clip_bounds(context, n_sigma)
        bounds = {"lower": lower, "upper": upper}

        def clipped(x: Any) -> Any:
            """``x`` softly clipped, a missing value kept out of the clip."""
            missing = x.isnan()
            inside = soft_clip.transform(torch.where(missing, 0.0, x), bounds)
            return torch.where(missing, torch.nan, inside)

        context, query = clipped(context), clipped(query)
    return context, query


def _shared_log_masses(
    tabpfn: Any, output: Any, border: Any, shared: Any
) -> Any:
    """A member's log masses on the shared buckets.

    Args:
        tabpfn: The ``tabpfn`` module.
        output: The member's logits over its own buckets, shape (n_queries,
            n_buckets).
        border: Its buckets' borders, an array.
        shared: The shared buckets' borders, a torch tensor.

    Returns:
        Log masses over the shared buckets, shape (n_queries, n_buckets);
        a bucket the translation leaves empty holds the log of the
        smallest normal float, with no gradient.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    border = torch.as_tensor(border, device=output.device)
    shared = shared.to(output.device)
    # predict's own test for a grid that needs no translation.
    if (
        border.shape == shared.shape
        and border.dtype == shared.dtype
        and torch.equal(border, shared)
    ):
        return output.log_softmax(-1)
    masses = tabpfn.regressor.translate_probs_across_borders(
        output, frm=border, to=shared
    )
    # A bucket the translation leaves empty would put log(0) on the graph,
    # whose gradient is NaN; the smallest normal float stands in for 0.
    return masses.clamp_min(torch.finfo(masses.dtype).tiny).log()


class _TorchTarget:
    """A member's target transform that takes and gives torch tensors.

    Upstream's differentiable path hands its sklearn pipeline the target as
    a tensor, which it cannot read; the target takes no gradient, so it is
    fitted here as an array. Every other attribute is the pipeline's.
    """

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline

    def fit_transform(self, y: Any) -> Any:
        """The pipeline fitted on ``y`` and applied to it, as a tensor."""
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        values = self.pipeline.fit_transform(
            y.detach().cpu().double().numpy().reshape(-1, 1)
        )
        return torch.as_tensor(
            np.asarray(values).ravel(), dtype=y.dtype, device=y.device
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.pipeline, name)


# The forward passes' rank smoothing in this context: their numbers of
# context and query rows and their n_points, or None for exact ranks.
_SOFT_RANKS: contextvars.ContextVar[tuple[int, int, int] | None] = (
    contextvars.ContextVar("lazy_tabpfn_soft_ranks", default=None)
)


@contextlib.contextmanager
def _soft_query_ranks(smoothing: tuple[int, int, int] | None) -> Iterator[None]:
    """Makes the network rank the query cells softly inside the block.

    Args:
        smoothing: The numbers of context and query rows and the
            ``n_points`` of :func:`lazy.models._differentiable.smoothed_ranks`,
            or None for exact ranks.

    Yields:
        Nothing.
    """
    if smoothing is not None:
        _install_soft_ranks()
    token = _SOFT_RANKS.set(smoothing)
    try:
        yield
    finally:
        _SOFT_RANKS.reset(token)


# The query rows of each chunk of a forward pass against a cached context,
# in this context, or None to run the pass whole.
_CACHED_CHUNK: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "lazy_tabpfn_cached_chunk", default=None
)


@contextlib.contextmanager
def _cached_context(networks: list[Any], chunk: int | None) -> Iterator[None]:
    """Makes the networks encode the context rows once inside the block.

    Args:
        networks: The fitted regressor's networks, ``models_``.
        chunk: The query rows of each chunk read against the cache, or
            None to run the networks whole.

    Yields:
        Nothing.
    """
    if chunk is not None:
        for network in networks:
            _install_cache(network.__class__)
    token = _CACHED_CHUNK.set(chunk)
    try:
        yield
    finally:
        _CACHED_CHUNK.reset(token)


@functools.cache
def _install_cache(architecture: Any) -> None:
    """Wraps an architecture's forward to read a cached context, once.

    Inside a context that set :data:`_CACHED_CHUNK`, the wrapper encodes
    the context rows into upstream's cache of keys and values under
    ``torch.no_grad()``, then reads the query rows against it, a chunk at
    a time, so that autograd holds the query rows only. Upstream's pass
    needs a query row, so the cache is built with the first, whose ranks
    are exact: its output is dropped. The query rows' smoothed ranks
    (:func:`_ranked`) read the context through the cache's edges, as
    upstream's exact ranks do. Elsewhere, and for an architecture without
    the cache, upstream's forward runs.

    Args:
        architecture: The class of an upstream network.
    """
    import inspect  # noqa: PLC0415 - only this wrapper needs it.

    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    forward = architecture.forward
    if "return_kv_cache" not in inspect.signature(forward).parameters:
        return
    # An inherited forward is wrapped, once, where it is defined.
    owner = next(c for c in architecture.__mro__ if "forward" in vars(c))
    if owner is not architecture:
        _install_cache(owner)
        return

    # Upstream reads the signature, so the wrapper keeps the forward's.
    @functools.wraps(forward)
    def cached(network: Any, x: Any, y: Any, *args: Any, **kwargs: Any) -> Any:
        chunk = _CACHED_CHUNK.get()
        if chunk is None or not isinstance(x, torch.Tensor):
            return forward(network, x, y, *args, **kwargs)
        n_context = y.shape[0]
        with torch.no_grad(), _soft_query_ranks(None):
            _, cache = forward(
                network,
                x[: n_context + 1],
                y,
                *args,
                return_kv_cache=True,
                **kwargs,
            )
        return torch.cat(
            [
                forward(
                    network,
                    part,
                    y,
                    *args,
                    kv_cache=cache,
                    x_is_test_only=True,
                    **kwargs,
                )
                for part in torch.split(x[n_context:], chunk)
            ]
        )

    architecture.forward = cached


@functools.cache
def _install_observed_znorm() -> None:
    """Makes upstream's differentiable z-normalization skip missing values.

    Upstream's ``DifferentiableZNormStep`` (tabpfn 10.3) fits each column's
    mean and standard deviation with ``mean`` and ``std``, which a single
    ``NaN`` makes ``NaN``. Every value of that column, in the context and
    in the queries, then reads as missing, and every gradient is ``NaN``.
    :func:`_observed_fit` and :func:`_observed_transform` replace its fit
    and transform, once, and keep upstream's own on a table with no
    ``NaN``.
    """
    from tabpfn.preprocessing.steps import (  # noqa: PLC0415 - optional extra.
        differentiable_z_norm_step,
    )

    step = differentiable_z_norm_step.DifferentiableZNormStep
    fit, transform = step._fit, step._transform  # noqa: SLF001 - see above.
    step._fit = functools.partialmethod(_observed_fit, fit)  # noqa: SLF001 - see above.
    step._transform = functools.partialmethod(_observed_transform, transform)  # noqa: SLF001 - see above.


def _observed_fit(
    step: Any, upstream: Callable[..., Any], X: Any, feature_schema: Any
) -> Any:
    """Fits a z-normalization on the values that are present.

    The mean and the standard deviation (``torch.std``'s, with Bessel's
    correction) of each column's present values, as upstream fits them on
    a column with no ``NaN``; a standard deviation of 1 for a column with
    fewer than 2. The deviations of a missing value are 0 before they are
    squared, so its gradient is 0, not ``NaN``.

    Args:
        step: Upstream's ``DifferentiableZNormStep``.
        upstream: Its own ``_fit``.
        X: The context's features, a torch tensor of shape (n_rows,
            n_features), ``NaN`` where a value is missing.
        feature_schema: Upstream's schema, returned unchanged.

    Returns:
        ``feature_schema``.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    if not bool(X.isnan().any()):
        return upstream(step, X, feature_schema)
    present, count, mean = _differentiable.observed_mean(X, keepdim=True)
    deviation = torch.where(present, X - mean, 0.0)
    # The clamp keeps 0 / 0 out of the branch that torch.where drops, whose
    # gradient would otherwise be NaN.
    variance = deviation.square().sum(dim=0, keepdim=True) / (count - 1).clamp(
        min=1
    )
    step.means = mean
    # A column with fewer than 2 present values has no spread: 1, which
    # matches predict on v2.5 (v3.5 departs by about 2e-3 of the targets'
    # standard deviation there).
    step.stds = torch.where(count > 1, variance, 1.0).sqrt()
    return feature_schema


def _observed_transform(
    step: Any, upstream: Callable[..., Any], X: Any, *, is_test: bool = False
) -> tuple[Any, None, None]:
    """Z-normalizes the present values, and keeps a missing one ``NaN``.

    Upstream's network then reads the ``NaN``, as its ``predict`` does: it
    marks the value missing and fills its mean. A missing value enters no
    arithmetic, so its gradient is 0, not ``NaN``.

    Args:
        step: Upstream's ``DifferentiableZNormStep``, fitted.
        upstream: Its own ``_transform``.
        X: Features, a torch tensor of shape (n_rows, n_features).
        is_test: Upstream's flag, passed on.

    Returns:
        Upstream's tuple: the features, then ``None`` twice.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    missing = X.isnan()
    if not bool(missing.any()):
        return upstream(step, X, is_test=is_test)
    filled = torch.where(missing, 0.0, X)
    return (
        torch.where(missing, X, (filled - step.means) / step.stds),
        None,
        None,
    )


@functools.cache
def _install_soft_ranks() -> None:
    """Wraps upstream's ranking function in :func:`_ranked`, once.

    Upstream ranks every cell inside the network, through the module's
    ``_in_context_ecdf``. The wrapper gives upstream's ranks unless this
    context set :data:`_SOFT_RANKS`, so every other prediction is exact.
    """
    import tabpfn.architectures.tabpfn_v3_5  # noqa: PLC0415 - optional extra.

    architecture = tabpfn.architectures.tabpfn_v3_5
    upstream = architecture._in_context_ecdf  # noqa: SLF001 - see above.
    architecture._in_context_ecdf = functools.partial(_ranked, upstream)  # noqa: SLF001 - see above.


def _ranked(upstream: Callable[..., Any], cells: Any, ecdf_context: Any) -> Any:
    """Upstream's ranks of every cell, the query rows' smoothed if asked.

    Inside the context's range, upstream's exact count is the rows below
    plus half those equal, as ``_differentiable.soft_rank_offsets``
    assumes. Beyond the range it is held at the midrank of the nearest
    extreme. So the smoothed rank adds the offsets to the count without
    that hold, 0 below the range and the row count above it, then holds
    the sum between upstream's own ranks beyond both ends: continuous,
    with a kink at a held extreme.

    Args:
        upstream: Upstream's ``_in_context_ecdf``.
        cells: Every cell, shape (batch, rows, columns): the context rows
            first, then the query rows; or, against a cached context, the
            query rows alone.
        ecdf_context: Upstream's edges, and the context rows below and at
            most at each, stacked, shape (3, batch, columns, n_edges).

    Returns:
        The ranks in [0, 1], of the shape of ``cells``.

    Raises:
        RuntimeError: If the rows are not the context's and the queries'.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    ranks = upstream(cells, ecdf_context)
    smoothing = _SOFT_RANKS.get()
    if smoothing is None:
        return ranks
    n_context, n_queries, n_points = smoothing
    # Against a cached context, the query rows come alone.
    rows = cells.shape[1]
    first_query = rows - n_queries
    if first_query not in (0, n_context):
        raise RuntimeError(
            "TabPFN ranked other rows than the context's and the queries':"
            f" {rows} rows for {n_context} + {n_queries}"
        )
    edges, below, at_most = ecdf_context
    first, last = edges[..., :1], edges[..., -1:]
    beyond = torch.cat([first - first.abs() - 1, last + last.abs() + 1], -1)
    held = upstream(beyond.transpose(1, 2), ecdf_context).transpose(1, 2)
    values = cells[:, first_query:].transpose(1, 2).to(edges.dtype)
    exact = ranks[:, first_query:].transpose(1, 2).to(edges.dtype)
    unheld = torch.where(
        values < first, 0.0, torch.where(values > last, 1.0, exact)
    )
    offsets = _differentiable.soft_rank_offsets(
        values, edges, below, at_most, n_points
    )
    soft = torch.clamp(
        unheld + offsets / n_context, held[..., :1], held[..., 1:]
    )
    return torch.cat(
        [ranks[:, :first_query], soft.transpose(1, 2).to(ranks.dtype)], dim=1
    )


def _with_bagging_remedy(
    error: Exception,
    regressor: Any,
    n_rows: int,
    estimator: TabPFNBarDistribution,
) -> Exception:
    """Upstream's size-limit error, saying that bagging is the remedy.

    Upstream checks the context it is given against the rows the checkpoint
    was pretrained for and against its CPU cap, and names only
    ``ignore_pretraining_limits``; a member's context is its bag, so a
    smaller ``bag_size`` is the other way out.

    Args:
        error: What ``TabPFNRegressor.fit`` raised.
        regressor: The regressor that raised it.
        n_rows: The context rows it was given.
        estimator: The estimator fitting it.

    Returns:
        ``error`` itself when it is not a limit on rows, else an error of
        the same type that says how to bag below the limit.
    """
    message = str(error)
    config = getattr(regressor, "inference_config_", None)
    if "Number of samples" in message:
        limit = getattr(config, "MAX_NUMBER_OF_SAMPLES", None)
    elif "Running on CPU with more than" in message:
        limit = getattr(config, "MAX_CPU_SAMPLES", None)
    else:
        return error
    if not isinstance(limit, int):
        return error
    needed = -(-estimator.n_context_ // limit)
    seen = (
        f"each member's bag has {n_rows:,} rows"
        if estimator.bagging_
        else f"the context has {n_rows:,} rows"
    )
    return type(error)(
        f"{message}\nTabPFN {estimator.version} takes at most {limit:,} "
        f"context rows here, and {seen}. Bag the context below the limit "
        f"instead: pass bag_size={limit} (or fewer) with n_estimators >= "
        f"{needed}, so that each member's bag fits and the members together "
        "cover the context."
    )


def _shortest_period(tokens: tuple[Any, ...]) -> tuple[Any, ...]:
    """The shortest prefix of ``tokens`` that repeats to give all of them.

    Upstream shares the members out among its preprocessing configs in
    equal blocks (an explicit recipe has one target transform, the
    identity), so handing it one cycle of the planned transforms, repeats
    included, keeps their weights: exactly when the member count is a
    multiple of the cycle's length, and to within one member otherwise.

    Args:
        tokens: TabPFN's token for each member's transform, in member order.

    Returns:
        The cycle, e.g. ``("power", "power", "none")`` for the tokens of
        ``transforms=("power", "power", "none")``.

    Examples:
        >>> _shortest_period(("a", "b", "a", "b", "a"))
        ('a', 'b')
        >>> _shortest_period(("a", "a", "b", "a", "a", "b"))
        ('a', 'a', 'b')
    """
    for length in range(1, len(tokens)):
        if all(token == tokens[i % length] for i, token in enumerate(tokens)):
            return tokens[:length]
    return tokens


def _without_networks(regressors: list[Any]) -> bytes:
    """Fitted regressors as ``torch.save`` writes them, without the networks.

    Each network unpickles as ``None``, wherever a regressor refers to it.

    Args:
        regressors: Fitted ``tabpfn.TabPFNRegressor`` instances.

    Returns:
        What ``torch.load`` reads back.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    networks: set[int] = set()
    for regressor in regressors:
        networks.update(
            id(network) for network in getattr(regressor, "models_", ())
        )

    class Pickler(pickle.Pickler):
        """Pickles each of ``networks`` as ``None``."""

        def reducer_override(self, obj: Any) -> Any:
            """Writes ``obj`` as ``None`` if it is one of ``networks``.

            Args:
                obj: An object being pickled.

            Returns:
                A reduction to ``None`` for a network, or
                ``NotImplemented``, which pickles ``obj`` as usual.
            """
            if id(obj) in networks:
                return type(None), ()
            return NotImplemented

    buffer = io.BytesIO()
    torch.save(
        regressors,
        buffer,
        # torch.save reads only these two of a pickle module.
        pickle_module=types.SimpleNamespace(__name__="pickle", Pickler=Pickler),
        pickle_protocol=pickle.HIGHEST_PROTOCOL,
    )
    return buffer.getvalue()


_IDENTITY = (-0.0, 1.0)
"""The ``(mean, std)`` for borders already in the target's units: adding
-0.0, unlike 0.0, keeps every float exactly, a border of -0.0 included.
"""


def _bucket_borders(regressor: Any) -> _typing.FloatArray:
    """The fitted regressor's bucket borders in the target's units.

    Upstream keeps them as ``raw_space_bardist_``, but in float32, which
    cannot resolve a narrow spread about a large offset (for targets
    ``1e4 + 0.01 * noise`` most buckets come out zero-width). So they are
    rebuilt here in float64 exactly as upstream builds them, from the
    z-normalised borders and the context targets' mean and standard
    deviation; the buckets, and so the masses in them, are the same ones.

    For a constant target (here, a bag whose targets are all equal) upstream
    skips the model altogether, predicts one bucket around the constant,
    and keeps that bucket (already in the target's units) as
    ``znorm_space_bardist_``.

    Args:
        regressor: A fitted ``tabpfn.TabPFNRegressor``.

    Returns:
        The borders, made non-decreasing, shape ``(n_buckets + 1,)``.
    """
    znorm = regressor.znorm_space_bardist_.borders.detach().cpu().numpy()
    borders = np.asarray(znorm, dtype=np.float64)
    if getattr(regressor, "is_constant_target_", False):
        return _bucket_head.bucket_edges(borders, *_IDENTITY)
    return _bucket_head.bucket_edges(
        borders, float(regressor.y_train_mean_), float(regressor.y_train_std_)
    )


def path_for_tabpfn(path: pathlib.Path) -> pathlib.Path:
    """Returns the path to hand TabPFN, not always the one we downloaded.

    TabPFN decides a checkpoint's format from its *resolved* path
    (``model_loading.load_model`` does ``str(path.resolve())``, and
    ``checkpoint.Checkpoint`` then reads the suffix). In the Hugging Face
    cache a snapshot file is a symlink to a content-addressed blob with no
    extension, so resolving it throws the suffix away: a ``.safetensors``
    checkpoint -- which from ``v3.5`` on is how TabPFN ships -- is then handed
    to ``torch.load`` and dies with an ``UnpicklingError``. The ``.ckpt``
    versions are unharmed, being torch archives already.

    A hardlink beside the blob gives the same bytes a name whose suffix does
    survive ``resolve()``. Nothing is copied -- it is one more directory entry
    for an inode that is already there -- and it lives inside the cache entry
    it belongs to, so deleting the model from the HF cache takes it too.

    The rewrite is conditional on the suffix actually being lost, so it stops
    happening by itself if upstream resolves the path differently, or when
    ``HF_HUB_DISABLE_SYMLINKS`` is set and the snapshot is a real file.

    Args:
        path: The downloaded checkpoint, as
            :meth:`lazy.models._hub.Checkpoint.download` returns it.

    Returns:
        ``path`` itself when its suffix survives resolution; otherwise a
        hardlink to the same blob whose resolved name keeps the suffix.

    Raises:
        RuntimeError: If the hardlink cannot be created, for instance on a
            file system without hardlinks.
    """
    blob = path.resolve()
    if blob.suffix == path.suffix:
        return path
    link = blob.parent.parent / "lazy-suffixed" / blob.name[:12] / path.name
    if not link.exists():
        try:
            link.parent.mkdir(parents=True, exist_ok=True)
            os.link(blob, link)
        except OSError as error:
            raise RuntimeError(
                f"cannot give {path.name} a name TabPFN can read its format "
                f"from ({error}). Set HF_HUB_DISABLE_SYMLINKS=1 and "
                "re-download so the cached file is a real one, or use a "
                "version whose checkpoint is a .ckpt, such as version='v3'."
            ) from error
    return link


def bucket_masses(
    output: Mapping[str, Any], regressor: Any = None
) -> tuple[_typing.FloatArray, _typing.FloatArray]:
    """Returns the bucket borders and masses of a TabPFN full prediction.

    ``output["logits"]`` are log-probabilities over the buckets of
    ``output["criterion"]``, whose ``borders`` are in the raw target's units
    -- the target, here. A softmax turns the first into per-bucket probability
    mass, which is what every upstream reduction (the mean, the quantiles)
    integrates over too, so this is the model's own density and not a reading
    of it.

    Upstream keeps those borders in float32, which cannot resolve a narrow
    spread about a large offset (for targets ``1e4 + 0.01 * noise`` most
    buckets come out zero-width, holding most of the mass). Given the
    regressor, the borders are the same buckets rebuilt in float64, as
    :class:`TabPFNBarDistribution` uses them; without it, upstream's are
    returned, with a warning when some have collapsed.

    Args:
        output: What ``TabPFNRegressor.predict(..., output_type="full")``
            returns; only its ``"criterion"`` and ``"logits"`` are read.
        regressor: The fitted ``tabpfn.TabPFNRegressor`` that returned
            ``output``, to rebuild the borders from; ``None`` for
            upstream's float32 borders.

    Returns:
        A tuple ``(borders, masses)``: the bucket borders in the target's
        units, made non-decreasing, shape ``(n_buckets + 1,)``; and the
        probability mass in each bucket, shape ``(n_rows, n_buckets)``.

    Raises:
        RuntimeError: If the logits do not match the bar distribution's
            buckets.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    criterion, logits = output["criterion"], output["logits"]
    if regressor is not None:
        borders = _bucket_borders(regressor)
    else:
        borders = _bucket_head.bucket_edges(
            np.asarray(
                criterion.borders.detach().cpu().numpy(), dtype=np.float64
            ),
            *_IDENTITY,
        )
        if borders.size > 1 and np.any(np.diff(borders) == 0):
            _warnings.warn(
                "some of TabPFN's float32 bucket borders coincide, so those "
                "buckets have zero width; pass the fitted regressor, "
                "bucket_masses(output, regressor), for float64 borders",
                RuntimeWarning,
            )
    logits = logits.detach()
    if logits.device.type == "mps":  # MPS has no float64.
        logits = logits.cpu()
    masses = torch.softmax(logits.double(), dim=-1).cpu().numpy()
    if masses.ndim != 2 or masses.shape[1] != borders.size - 1:
        raise RuntimeError(
            f"TabPFN returned logits of shape {tuple(masses.shape)} for a bar "
            f"distribution with {borders.size - 1} buckets"
        )
    return borders, masses
