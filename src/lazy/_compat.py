# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Patches that let upstream packages run on newer releases of what they use.

lazy runs every backend in one environment, at the versions pip resolves, so
that a user can switch models and encoders without a new environment. When a
new release of a shared dependency breaks a backend's package, and that
package has not yet released a fix, a patch here restores what the package
needs, and nothing more. Each patch:

- checks for the break itself, such as a missing name or an earlier
  signature, never a version number, so it does nothing where the break is
  absent;
- leaves every output as it was, which its test checks;
- names the upstream issue, and goes once lazy requires a release with the
  fix.

:func:`apply` runs on ``import lazy``, for the packages lazy imports itself
(scikit-learn), so that a backend's package also imports when the user, or a
test, imports it directly. :func:`patch_quantile_transformers` runs on
LimiX's source as :mod:`lazy.models._limix_source` loads it, and
:func:`bind_submodules` on each backend's package as lazy imports it.

Quantiles are the one case where a dependency's release changes outputs, not
only what imports. scikit-learn 1.10's ``QuantileTransformer`` computes its
quantiles by numpy's ``"averaged_inverted_cdf"`` method, and subsamples with
replacement; every release before took numpy's ``"linear"`` method, and
subsampled without replacement. A backend names the method its model
expects (``quantile_method``), and :class:`QuantileTransformer` and
:func:`use_quantile_method` compute quantiles by it on any release.
"""

from __future__ import annotations

from collections.abc import Callable
import functools
import importlib
import inspect
import os
import sys
import types
from typing import Any, Literal
import warnings

import numpy as np
from sklearn import preprocessing
from sklearn import utils

__all__ = [
    "QuantileMethod",
    "QuantileTransformer",
    "apply",
    "bind_submodules",
    "patch_quantile_transformers",
    "use_quantile_method",
]

# The methods of numpy.percentile.
QuantileMethod = Literal[
    "inverted_cdf",
    "averaged_inverted_cdf",
    "closest_observation",
    "interpolated_inverted_cdf",
    "hazen",
    "weibull",
    "linear",
    "median_unbiased",
    "normal_unbiased",
    "lower",
    "higher",
    "midpoint",
    "nearest",
]


def apply() -> None:
    """Applies the patches to the packages that lazy itself imports."""
    _restore_is_pandas_df()


def _restore_is_pandas_df() -> None:
    """Restores ``sklearn.utils._dataframe.is_pandas_df``, gone in 1.10.

    Every TabPFN release up to 10.4.0 imports it from that private module on
    ``import tabpfn``, and does not call it
    (https://github.com/PriorLabs/TabPFN/issues/1486). A release without
    the module (1.6, for one) needs nothing: TabPFN reads another one.
    """
    try:
        dataframe = importlib.import_module("sklearn.utils._dataframe")
    except ImportError:
        return
    if not hasattr(dataframe, "is_pandas_df"):
        dataframe.is_pandas_df = _is_pandas_df  # type: ignore[attr-defined]


def _is_pandas_df(X: Any) -> bool:
    """Whether ``X`` is a pandas DataFrame, as scikit-learn 1.9 defined it."""
    pandas = sys.modules.get("pandas")
    return pandas is not None and isinstance(X, pandas.DataFrame)


def bind_submodules(package: types.ModuleType) -> None:
    """Binds each imported submodule of ``package`` as its parent's attribute.

    After an import of a package that failed part way, the submodules it
    had imported stay in ``sys.modules``. A later import of the package
    finds them there and does not bind them, so ``package.utils`` fails
    although ``package.utils`` is imported. Only a submodule loaded from
    the package's own directories is bound, so a module put in the
    package's place, such as another package of the same name, gets none
    of it; an attribute the parent already has is left as it is.

    Args:
        package: The imported package.
    """
    roots = tuple(
        os.path.join(path, "") for path in getattr(package, "__path__", ())
    )
    if not roots:
        return
    prefix = package.__name__ + "."
    for name, module in list(sys.modules.items()):
        origin = getattr(getattr(module, "__spec__", None), "origin", None)
        if not (name.startswith(prefix) and (origin or "").startswith(roots)):
            continue
        parent, _, child = name.rpartition(".")
        owner = sys.modules.get(parent)
        # vars, not hasattr, which would run a lazy module __getattr__.
        if owner is not None and child not in vars(owner):
            setattr(owner, child, module)


def patch_quantile_transformers(module: types.ModuleType) -> None:
    """Lets the module's quantile transformers take ``sample_weight=None``.

    scikit-learn 1.10's ``QuantileTransformer.fit`` calls
    ``self._dense_fit(X, random_state, sample_weight=sample_weight)``. A
    subclass that overrides ``_dense_fit`` with the earlier signature, as
    LimiX's ``QTx`` does at the commit lazy pins, then fails on every fit.
    Its override then also takes ``sample_weight``: ``None``, the only value
    lazy's fits pass, runs it as before, and a weight, which it would
    ignore, is refused.

    Args:
        module: A module of upstream code, whose classes are patched in
            place.
    """
    for value in vars(module).values():
        if not (
            isinstance(value, type)
            and issubclass(value, preprocessing.QuantileTransformer)
        ):
            continue
        own = vars(value).get("_dense_fit")
        if own and "sample_weight" not in inspect.signature(own).parameters:
            value._dense_fit = _unweighted(own)  # type: ignore[attr-defined]  # noqa: SLF001


def _unweighted(dense_fit: Callable[..., Any]) -> Callable[..., Any]:
    """``dense_fit``, taking a ``sample_weight`` that must be ``None``."""

    def _dense_fit(
        self: Any, X: Any, random_state: Any, sample_weight: Any = None
    ) -> Any:
        _refuse(self, sample_weight)
        return dense_fit(self, X, random_state)

    return _dense_fit


def _fit_quantiles(
    transformer: preprocessing.QuantileTransformer,
    X: np.ndarray,
    random_state: np.random.RandomState,
    sample_weight: Any = None,
    *,
    method: QuantileMethod,
) -> None:
    """A ``_dense_fit`` whose quantiles take numpy's ``method``.

    As scikit-learn 1.9's ``QuantileTransformer`` fits them for
    ``"linear"``: at most one quantile per row, and a subsample, if one is
    taken, without replacement. It sets ``n_quantiles_``, ``references_``
    and ``quantiles_``.

    Args:
        transformer: The transformer, during its ``fit``.
        X: The rows it is fitted on, shape (n_rows, n_features); missing
            values are ``NaN``.
        random_state: What ``fit`` passes, for the subsample.
        sample_weight: What ``fit`` passes from scikit-learn 1.10; only
            ``None`` is taken.
        method: A method of :func:`numpy.percentile`, such as ``"linear"``.
    """
    _refuse(transformer, sample_weight)
    if transformer.ignore_implicit_zeros:
        warnings.warn(
            "'ignore_implicit_zeros' takes effect only with sparse matrix."
            " This parameter has no effect.",
            stacklevel=2,
        )
    n_rows = X.shape[0]
    transformer.n_quantiles_ = max(1, min(transformer.n_quantiles, n_rows))
    transformer.references_ = np.linspace(0, 1, transformer.n_quantiles_)
    if transformer.subsample is not None and transformer.subsample < n_rows:
        X = utils.resample(
            X,
            replace=False,
            n_samples=transformer.subsample,
            random_state=random_state,
        )
    transformer.quantiles_ = np.nanpercentile(
        X, transformer.references_ * 100, axis=0, method=method
    )


class QuantileTransformer(preprocessing.QuantileTransformer):
    """scikit-learn's quantile transform, its quantiles by a fixed method.

    Its quantiles do not change with the release of scikit-learn
    (:func:`_fit_quantiles`); its transform is scikit-learn's. It takes
    dense input only, as lazy's fits pass. lazy's own quantile transforms
    are this, with their backend's ``quantile_method``.

    Attributes:
        method: The method of :func:`numpy.percentile` its quantiles take.
    """

    def __init__(
        self,
        *,
        method: QuantileMethod = "linear",
        n_quantiles: int = 1000,
        output_distribution: str = "uniform",
        ignore_implicit_zeros: bool = False,
        subsample: int | None = 10_000,
        random_state: Any = None,
        copy: bool = True,
    ) -> None:
        """Initializes an unfitted transform; see scikit-learn's."""
        super().__init__(
            n_quantiles=n_quantiles,
            output_distribution=output_distribution,
            ignore_implicit_zeros=ignore_implicit_zeros,
            subsample=subsample,
            random_state=random_state,
            copy=copy,
        )
        self.method = method

    def _dense_fit(
        self,
        X: np.ndarray,
        random_state: np.random.RandomState,
        sample_weight: Any = None,
    ) -> None:
        """Fits the quantiles; ``fit`` calls it, in every release."""
        _fit_quantiles(self, X, random_state, sample_weight, method=self.method)

    def _sparse_fit(self, X: Any, random_state: Any) -> None:
        """Refuses a sparse matrix, whose quantiles scikit-learn fits."""
        del X, random_state
        raise NotImplementedError(
            f"{type(self).__name__} takes dense input only"
        )


def use_quantile_method(cls: type, method: QuantileMethod) -> None:
    """Makes an upstream quantile transformer's quantiles take ``method``.

    For a subclass of scikit-learn's ``QuantileTransformer`` that keeps its
    quantile fit, such as TabPFN's ``AdaptiveQuantileTransformer``, while
    the installed scikit-learn fits them by another method. A subclass with
    a fit of its own, as LimiX's ``QTx``, has chosen, and is left as it is.
    The patch holds for the process, so a direct use of the class after
    lazy's gets the same quantiles. It covers dense input, as lazy's fits
    pass.

    Args:
        cls: The upstream class, patched in place.
        method: A method of :func:`numpy.percentile`.

    Raises:
        ValueError: If an earlier call patched ``cls`` to another method.
    """
    own = vars(cls).get("_dense_fit")
    if isinstance(own, functools.partialmethod):
        if own.keywords["method"] != method:
            raise ValueError(
                f"{cls.__name__} already fits {own.keywords['method']!r}"
                f" quantiles for another model, not {method!r}"
            )
        return
    if own is not None or _fits_quantiles_by(method):
        return
    cls._dense_fit = functools.partialmethod(_fit_quantiles, method=method)  # type: ignore[attr-defined]


def _refuse(transformer: object, sample_weight: Any) -> None:
    """Raises unless ``sample_weight`` is ``None``: the fits take none."""
    if sample_weight is not None:
        raise NotImplementedError(
            f"{type(transformer).__name__} does not take sample weights"
        )


@functools.cache
def _fits_quantiles_by(method: QuantileMethod) -> bool:
    """Whether the installed scikit-learn fits quantiles by ``method``.

    Five rows and four quantiles, on which ``"linear"`` and
    ``"averaged_inverted_cdf"`` differ.
    """
    X = np.array([[0.0], [1.0], [3.0], [7.0], [15.0]])
    fitted = preprocessing.QuantileTransformer(n_quantiles=4).fit(X)
    expected = np.percentile(X, fitted.references_ * 100, axis=0, method=method)
    return bool(np.array_equal(fitted.quantiles_, expected))
