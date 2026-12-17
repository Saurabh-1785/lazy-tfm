# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""LAZY -- Lazy but Accurate *z* for Yinz.

*z* is any continuous quantity you want to predict from tabular features
(the target ``y`` in the code below): a redshift, a metallicity, a mass, a
yield. LAZY predicts its full conditional distribution with pretrained
tabular foundation models. They are never fine-tuned: you hand them labeled
rows as *context* and they answer queries in one forward pass, so there is
no training loop, no hyper-parameter search and no per-dataset retraining --
hence lazy::

    from lazy import LazyModel

    model = LazyModel("tabpfn", version="v3.5")
    model.fit(X_train, y_train)

    pdfs = model.predict_proba(X_test)                 # densities, native grid
    lo, med, hi = model.predict_quantiles(X_test, [0.16, 0.5, 0.84]).T
    y_pred = model.predict(X_test, method="mode")      # point estimates
    model.score(X_test, y_test)                        # negative CDE loss

The API is scikit-learn's, with ``predict_proba`` returning a density on a
grid of the target rather than class probabilities. Six backends ship --
``tabpfn`` and ``limix`` predict bucket masses natively, ``tabicl``,
``kumo`` and ``causilo`` quantiles, ``tabfm`` a hierarchy of in-context
classifiers -- behind one set of parameters, and all of them write
onto whatever :class:`~lazy.grid.Grid` you pass, at prediction time, without
refitting. The package grew out of photometric redshifts, and its benchmark
tools (the DC1 catalog, the HSC selection function, the Data Challenge
metrics) are photo-z's.

The package is laid out as follows.

:mod:`lazy.models`
    :class:`~lazy.models.lazy_model.LazyModel`, its classifier
    :class:`~lazy.models.lazy_model.LazyClassifier`, the concrete backends,
    and the registry they are looked up in.
:mod:`lazy.pipeline`
    :class:`~lazy.pipeline.LazyPipeline`, a scikit-learn pipeline that keeps
    the density methods of the model at its end.
:mod:`lazy.grid`
    :class:`~lazy.grid.Grid`: the output binning, normalization and
    mass-conserving rebinning.
:mod:`lazy.distributions`
    Each model's native answer, with exact ``pdf``, ``cdf``, ``ppf``, moments
    and sampling, and ``to_qp()``.
:mod:`lazy.metrics`
    The LSST DESC PZ Data Challenge PDF and point metrics, and
    :func:`~lazy.metrics.summarize` for the comparison table.
:mod:`lazy.encoders`
    :class:`~lazy.encoders.BaseEncoder`, the contract of the transformers
    that turn items which are not table cells (images, spectra, text, time
    series) into table columns, their registry, the cache of their embeddings,
    and :class:`~lazy.encoders.Tabularizer`, which encodes a table's columns of
    items, and :class:`~lazy.encoders.Source`, the settings of each source.
:mod:`lazy.image`, :mod:`lazy.spectrum`, :mod:`lazy.text`, :mod:`lazy.time`
    The encoders of each kind of item: summary statistics and simple
    transforms that need no download.
:mod:`lazy.augment`
    Augmentations: steps that transform a table, or the items of a column,
    such as a rotation of every image; an ensemble of seeded copies of one
    pipeline averages over them.
:mod:`lazy.interp`
    :func:`~lazy.interp.explain`: which features a model's predicted
    distributions rely on, by Shapley values, leave-one-out or permutation.
:mod:`lazy.calibration`
    Post-fit probability recalibration, label-shift prior adaptation, and
    split-conformal sets (:class:`~lazy.calibration.CalibratedClassifier`).
:mod:`lazy.testing`
    The checks a backend meets with its real weights, for a backend in a
    package of its own. Not imported with :mod:`lazy`: ``from lazy import
    testing``.
:mod:`lazy.plotting`
    The publication style, and the standard diagnostic figures.
:mod:`lazy.datasets`
    The DC1 benchmark catalog, and :class:`~lazy.datasets.Catalog`, which
    turns photometry -- DC1's or your own -- into the feature views a model
    sees. :func:`~lazy.datasets.fetch_dc1_biased` cuts the harder benchmark:
    a spectroscopically selected training set, and representative galaxies to
    calibrate and score with.
:mod:`lazy.selection`
    The spectroscopic selection function behind that split -- RAIL's HSC
    ``GridSelection``, ported -- for biasing a catalog of your own.

Weights are fetched from the Hugging Face Hub on first use and cached
thereafter; :func:`~lazy.models.download_checkpoint` warms that cache ahead of
time.
"""

# This file's imports re-export the public API by name; that is its purpose.
# ruff: noqa: GS001

import importlib
from importlib import metadata
import types
import typing

from lazy import _compat
from lazy import _namespace
from lazy import augment
from lazy import calibration
from lazy import encoders
from lazy import image
from lazy import interp
from lazy import spectrum
from lazy import text
from lazy import time
from lazy._namespace import ImportNameWarning
from lazy._warnings import LazyWarning
from lazy.base import BaseDensityRegressor
from lazy.base import POINT_ESTIMATORS
from lazy.calibration import CalibratedClassifier
from lazy.encoders import Source
from lazy.encoders import Tabularizer
from lazy.grid import as_grid
from lazy.grid import Grid
from lazy.models import CausiloQuantile
from lazy.models import Checkpoint
from lazy.models import CHECKPOINTS
from lazy.models import clear_model_cache
from lazy.models import ContextSizeWarning
from lazy.models import DEFAULT_VERSIONS
from lazy.models import download_checkpoint
from lazy.models import EnsembleSizeWarning
from lazy.models import ESTIMATORS
from lazy.models import get_checkpoint
from lazy.models import get_estimator
from lazy.models import GridCoverageWarning
from lazy.models import is_cached
from lazy.models import KumoQuantile
from lazy.models import LazyClassifier
from lazy.models import LazyEnsembleModel
from lazy.models import LazyModel
from lazy.models import LicenseWarning
from lazy.models import LimiXBarDistribution
from lazy.models import LimiXSourceWarning
from lazy.models import list_estimators
from lazy.models import list_versions
from lazy.models import model_cache_enabled
from lazy.models import PerformanceWarning
from lazy.models import set_model_cache
from lazy.models import TabFMHistogram
from lazy.models import TabFMPerformanceWarning
from lazy.models import TabICLQuantile
from lazy.models import TabPFNBarDistribution
from lazy.models import UnknownNameError
from lazy.pipeline import LazyPipeline
from lazy.pipeline import make_pipeline

try:
    __version__ = metadata.version("lazy-tfm")
except metadata.PackageNotFoundError:  # pragma: no cover - a source tree only.
    __version__ = "0.0.0.dev0"

_namespace.warn_if_shared()  # noqa: GS026 - the check must run at import.
# Before any backend's package is imported, by lazy, the user or a test.
_compat.apply()  # noqa: GS026 - the patches must run at import.

__all__ = [
    "BaseDensityRegressor",
    "CHECKPOINTS",
    "CalibratedClassifier",
    "CausiloQuantile",
    "Checkpoint",
    "ContextSizeWarning",
    "DEFAULT_VERSIONS",
    "ESTIMATORS",
    "EnsembleSizeWarning",
    "Grid",
    "GridCoverageWarning",
    "ImportNameWarning",
    "KumoQuantile",
    "LazyClassifier",
    "LazyEnsembleModel",
    "LazyModel",
    "LazyPipeline",
    "LazyWarning",
    "LicenseWarning",
    "LimiXBarDistribution",
    "LimiXSourceWarning",
    "POINT_ESTIMATORS",
    "PerformanceWarning",
    "Source",
    "TabFMHistogram",
    "TabFMPerformanceWarning",
    "TabICLQuantile",
    "TabPFNBarDistribution",
    "Tabularizer",
    "UnknownNameError",
    "__version__",
    "as_grid",
    "augment",
    "calibration",
    "clear_model_cache",
    "download_checkpoint",
    "encoders",
    "get_checkpoint",
    "get_estimator",
    "image",
    "interp",
    "is_cached",
    "list_estimators",
    "list_versions",
    "make_pipeline",
    "model_cache_enabled",
    "set_model_cache",
    "spectrum",
    "text",
    "time",
]

if typing.TYPE_CHECKING:
    from lazy import datasets as datasets
    from lazy import selection as selection


def __getattr__(name: str) -> types.ModuleType:
    """Imports :mod:`lazy.datasets` or :mod:`lazy.selection` on first access.

    They import h5py and scikit-learn's dataset loaders, which most programs
    never use, so ``import lazy`` leaves them out.

    Args:
        name: The attribute asked for.

    Returns:
        The submodule.

    Raises:
        AttributeError: If ``name`` is not one of those submodules.
    """
    if name in ("datasets", "selection"):
        return importlib.import_module(f"lazy.{name}")
    raise AttributeError(f"module 'lazy' has no attribute {name!r}")
