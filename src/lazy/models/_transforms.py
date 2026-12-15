# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The uniform vocabulary of per-member feature transforms.

Every backend takes ``transforms``: ``"auto"`` (the model's own tuned
recipe, written out by its backend so that the installed upstream version
cannot change it), a recipe name, one transform name, or a sequence of them
that ensemble members cycle through. The names are shared by all models and
mean the same transform on each:

========================  ==================================================
``none``                  no transform
``power``                 Yeo-Johnson power transform, standardized; a
                          column with at most one distinct value in the
                          context (constant, or all missing) is passed
                          through unchanged, as it has nothing to fit
``quantile``              quantile transform to a normal distribution
``quantile_uniform``      quantile transform to a uniform distribution
``quantile_rtdl``         quantile transform to normal after a little noise
``robust``                centring on the median, scaling by the IQR
========================  ==================================================

Any name takes a ``+original`` suffix, which appends the untransformed
features to the transformed ones. Recipes name a sequence: ``"limix"`` is
LimiX-2's own, ``("quantile_uniform+original", "power")``.

Under an explicit ``transforms`` value the model sees that transform and
nothing else optional: each backend turns off its model's extra steps (extra
feature columns, target transforms, outlier clipping unless
``outlier_threshold`` asks for it). What every model still does is its
unavoidable input handling -- standardizing the columns, dropping constant
ones, filling missing values where it cannot take them -- which each
backend's documentation lists.

A backend translates a name to its model's own implementation only when that
implementation is the one defined here; otherwise the transform is applied
here, by :class:`ScaffoldTransform`, before the model sees the features. It is
fitted on the context rows of the member group it serves, never on query
rows. Under bagging a member with a scaffolded transform is a group of its
own on every model, so the transform, and the :class:`SoftClip` after it,
are fitted on that member's own bag.

Typical usage example:

  specs = _transforms.parse(("quantile_uniform+original", "power"))
  transform = _transforms.ScaffoldTransform(specs[0], seed=0).fit(X_context)
"""

from collections.abc import Sequence
import dataclasses
from typing import Any
import warnings

import array_api_compat
import numpy as np
import numpy.typing as npt
from sklearn import preprocessing

from lazy import _arrays
from lazy import _compat
from lazy import _steps
from lazy import _typing

__all__ = [
    "AUTO",
    "BASE_TRANSFORMS",
    "RECIPES",
    "ScaffoldTransform",
    "SoftClip",
    "TransformSpec",
    "parse",
]

AUTO = "auto"
"""The ``transforms`` value meaning each model's own tuned recipe."""

BASE_TRANSFORMS: tuple[str, ...] = (
    "none",
    "power",
    "quantile",
    "quantile_uniform",
    "quantile_rtdl",
    "robust",
)
"""The transform names every backend accepts."""

RECIPES: dict[str, tuple[str, ...]] = {
    "limix": ("quantile_uniform+original", "power"),
}
"""Named recipes: sequences of transforms that members cycle through."""

_ORIGINAL = "+original"


@dataclasses.dataclass(frozen=True)
class TransformSpec:
    """One member's feature transform.

    Attributes:
        base: One of :data:`BASE_TRANSFORMS`.
        original: Whether the untransformed features are appended.
    """

    base: str
    original: bool = False

    @property
    def name(self) -> str:
        """The spec in the vocabulary, e.g. ``"quantile_uniform+original"``."""
        return self.base + (_ORIGINAL if self.original else "")


def parse(transforms: str | Sequence[str]) -> tuple[TransformSpec, ...] | None:
    """Parses a ``transforms`` value into member specs, or None for auto.

    Args:
        transforms: ``"auto"``, a recipe name, a transform name, or a
            non-empty sequence of transform names.

    Returns:
        The specs members cycle through, or None for the model's own recipe.

    Raises:
        ValueError: If a name is not in the vocabulary.
    """
    if isinstance(transforms, str):
        if transforms == AUTO:
            return None
        names: Sequence[str] = RECIPES.get(transforms, (transforms,))
    else:
        names = tuple(transforms)
        if not names:
            raise ValueError("transforms must not be an empty sequence")
    return tuple(_parse_one(name) for name in names)


def _parse_one(name: str) -> TransformSpec:
    """One transform name as a spec."""
    if not isinstance(name, str):
        raise ValueError(f"transform names must be strings: {name=}")
    original = name.endswith(_ORIGINAL)
    base = name.removesuffix(_ORIGINAL) if original else name
    if base not in BASE_TRANSFORMS:
        raise ValueError(
            f"unknown transform {name!r}; use 'auto', a recipe "
            f"{sorted(RECIPES)}, or one of {list(BASE_TRANSFORMS)} "
            f"(optionally with '{_ORIGINAL}')"
        )
    return TransformSpec(base, original)


class ScaffoldTransform:
    """A transform applied by the package for a model that lacks it.

    :meth:`forward` is :meth:`transform` on torch's autograd graph, so a
    gradient passes through every transform of the vocabulary.

    Fitted on its member group's context rows only (see the module
    docstring), so a query row's features never depend on the other query
    rows. Missing values (NaN) are ignored
    when fitting and stay NaN, for the model to handle. Categorical
    columns, which hold codes, pass through.

    Attributes:
        spec: The transform.
        seed: The seed for its randomness (quantile subsampling, noise).
        categorical: Which columns are categorical, shape (n_features,);
            ``None`` for none.
        quantile_method: The method of :func:`numpy.percentile` a quantile
            transform's quantiles take: the backend's ``quantile_method``.
    """

    gradient_kind = "differentiable"

    def __init__(
        self,
        spec: TransformSpec,
        seed: int,
        categorical: npt.NDArray[np.bool_] | None = None,
        quantile_method: _compat.QuantileMethod = "linear",
    ):
        """Initializes an unfitted transform."""
        self.spec = spec
        self.seed = seed
        self.categorical = categorical
        self.quantile_method = quantile_method
        self._transformer: object | None = None
        # Columns the transformer is fitted on and applied to; None for all.
        self._columns: _typing.IntArray | None = None

    def fit(self, features: _typing.FloatArray) -> "ScaffoldTransform":
        """Fits on context features, shape (n_rows, n_features).

        Returns:
            The fitted transform itself.
        """
        n_rows = len(features)
        base = self.spec.base
        rng = np.random.default_rng(self.seed)
        if self.categorical is not None and self.categorical.any():
            self._columns = np.flatnonzero(~self.categorical)
            features = features[:, self._columns]
        if base == "none" or features.shape[1] == 0:
            self._transformer = None
        elif base == "power":
            # Yeo-Johnson cannot fit a column with no spread (sklearn fails
            # cryptically on an all-NaN one), so such columns pass through.
            spread = np.flatnonzero(
                [np.unique(c[~np.isnan(c)]).size > 1 for c in features.T]
            )
            self._columns = (
                spread if self._columns is None else self._columns[spread]
            )
            features = features[:, spread]
            self._transformer = (
                preprocessing.PowerTransformer(
                    method="yeo-johnson", standardize=True
                ).fit(features)
                if spread.size
                else None
            )
        elif base == "robust":
            self._transformer = preprocessing.RobustScaler().fit(features)
        elif base == "quantile_rtdl":
            # RTDL's recipe: a little noise so ties do not collapse, and a
            # quantile count that scales with the context.
            noisy = features + rng.normal(
                0.0, 1e-3, features.shape
            ) * np.nanstd(features, axis=0)
            self._transformer = _quantile(
                "normal",
                max(min(n_rows // 30, 1000), 10),
                n_rows,
                self.seed,
                self.quantile_method,
            ).fit(noisy)
        else:
            # The uniform settings are LimiX-2's (quantile_uniform_all_data).
            distribution = "uniform" if base == "quantile_uniform" else "normal"
            n_quantiles = (
                max(n_rows // 5, 2)
                if base == "quantile_uniform"
                else min(1000, n_rows)
            )
            self._transformer = _quantile(
                distribution,
                n_quantiles,
                n_rows,
                self.seed,
                self.quantile_method,
            ).fit(features)
        return self

    def transform(self, features: _typing.FloatArray) -> _typing.FloatArray:
        """Applies the transform, shape (n_rows, n_features[* 2]).

        With ``+original`` the transformed columns come first, then the
        untransformed ones.
        """
        out = np.array(features, dtype=np.float64)
        if self._transformer is not None:
            columns = slice(None) if self._columns is None else self._columns
            out[:, columns] = self._transformer.transform(  # type: ignore[attr-defined]  # an sklearn transformer
                out[:, columns]
            )
        if self.spec.original:
            out = np.hstack([out, np.asarray(features, dtype=np.float64)])
        return out

    def forward(self, features: Any) -> Any:
        """:meth:`transform` on a torch tensor, on the autograd graph.

        The fitted parameters are constants: the gradient does not see how
        they depend on the context.

        Args:
            features: Features, a float torch tensor of shape (n_rows,
                n_features).

        Returns:
            What :meth:`transform` gives for the same values, to float
            rounding, of the kind of ``features``.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        out = features
        if self._transformer is not None and self._columns is None:
            out = _steps.forward(self._transformer, features)
        elif self._transformer is not None:
            columns = torch.as_tensor(self._columns, device=features.device)
            out = features.index_copy(
                1,
                columns,
                _steps.forward(self._transformer, features[:, columns]),
            )
        if self.spec.original:
            out = torch.cat([out, features], dim=1)
        return out


class SoftClip:
    """The soft outlier clip the backends' models share, for any model.

    Fitted on context features in two passes: the bounds
    ``mean +- threshold * std`` of each column, then the same bounds
    recomputed without the values that fell outside the first ones. A value
    beyond a bound is pulled back to it plus the logarithm of its magnitude,
    ``min(x, upper + log1p(|x|))`` (and its mirror below), so extreme values
    keep their order but lose their leverage. Missing values are ignored when
    fitting and stay missing. A column with no standard deviation to bound it
    by, in either pass (no observed value, or one in a context of several
    rows), passes through unchanged.

    This is TabICL's and TabFM's ``OutlierRemover``, TabPFN's
    ``TorchSoftClipOutliers`` and Kumo Tabular's ``ClipSigma(method="log")``
    (the standard deviation with ``ddof=1``, floored at 1e-6); it is what
    ``outlier_threshold`` means on every backend. They differ only on a
    column this clip passes through for want of a standard deviation:
    ``ClipSigma`` bounds it within ``threshold * 1e-6`` of its one observed
    value, or of 0 when it has none. TabICL and TabFM impute before they
    clip, so no such column reaches their clip; Kumo drops a column with no
    observed context value before its clip, but one with a single observed
    value reaches it.

    Attributes:
        threshold: The bound, in standard deviations.
    """

    def __init__(self, threshold: float):
        """Initializes an unfitted clip at ``threshold`` standard deviations."""
        self.threshold = float(threshold)
        self._lower: _typing.FloatArray | None = None
        self._upper: _typing.FloatArray | None = None

    def fit(
        self,
        features: _typing.FloatArray,
        categorical: npt.NDArray[np.bool_] | None = None,
    ) -> "SoftClip":
        """Fits the bounds on context features, shape (n_rows, n_features).

        Args:
            features: The context features.
            categorical: Which columns are categorical, shape (n_features,),
                which the clip leaves alone; ``None`` for none.

        Returns:
            The fitted clip itself.
        """
        features = np.asarray(features, dtype=np.float64)
        ddof = 1 if len(features) > 1 else 0
        lower, upper = self._bounds(features, ddof)
        clean = np.where(
            (features < lower) | (features > upper), np.nan, features
        )
        lower, upper = self._bounds(clean, ddof)
        if categorical is not None:
            lower = np.where(categorical, -np.inf, lower)
            upper = np.where(categorical, np.inf, upper)
        self._lower, self._upper = lower, upper
        return self

    def _bounds(
        self, features: _typing.FloatArray, ddof: int
    ) -> tuple[_typing.FloatArray, _typing.FloatArray]:
        """``mean -+ threshold * std`` of each column, ignoring NaN."""
        # A column with too few observed values has no standard deviation;
        # numpy warns and gives NaN, which would turn every value the clip
        # sees into NaN. Its bounds are infinite instead: no clip at all.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(features, axis=0)
            std = np.maximum(np.nanstd(features, axis=0, ddof=ddof), 1e-6)
        lower = mean - self.threshold * std
        upper = mean + self.threshold * std
        return (
            np.where(np.isnan(lower), -np.inf, lower),
            np.where(np.isnan(upper), np.inf, upper),
        )

    def transform(self, features: Any) -> Any:
        """Applies the clip, shape (n_rows, n_features).

        One implementation for numpy arrays and for torch tensors, which
        keep their gradients.

        Args:
            features: Features, shape (n_rows, n_features): array-like, read
                as float64, or a float torch tensor.

        Returns:
            The clipped features, of that shape: a float64 numpy array, or
            a tensor of the kind of ``features``.
        """
        if self._lower is None or self._upper is None:
            raise RuntimeError("SoftClip.transform before fit")
        if not array_api_compat.is_torch_array(features):
            features = np.asarray(features, dtype=np.float64)
        xp = array_api_compat.array_namespace(features)
        lower = _arrays.constant(self._lower, features)
        upper = _arrays.constant(self._upper, features)
        with np.errstate(invalid="ignore"):
            out = xp.maximum(lower - xp.log1p(xp.abs(features)), features)
            return xp.minimum(upper + xp.log1p(xp.abs(out)), out)


def _quantile(
    distribution: str,
    n_quantiles: int,
    n_rows: int,
    seed: int,
    method: _compat.QuantileMethod,
) -> _compat.QuantileTransformer:
    """A quantile transformer fitted on all context rows (no subsampling).

    Its quantiles take numpy's ``method``, whatever scikit-learn's release.
    """
    return _compat.QuantileTransformer(
        method=method,
        n_quantiles=max(min(n_quantiles, n_rows), 1),
        output_distribution=distribution,
        subsample=max(n_rows, 1),
        random_state=seed,
    )
