# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Encoders of 1D spectra and spectral profiles.

A spectrum is a 1D numeric array of intensities along a wavelength, frequency
or bin axis. Non-finite values (``NaN`` or ``inf``) mark masked channels and
keep their grid positions. Items with no finite value become rows of ``NaN``.

:class:`Pretrained`
    Runs MOMENT-1-small (via ``transformers``) or MantisV2 (in pure PyTorch)
    from pinned ``safetensors`` weights with no extra wrapper packages.
:class:`Statistics`
    Extracts coverage, distribution moments, continuum trend, roughness,
    regional bin moments, and continuum-subtracted peaks and troughs.

Typical usage example:

  features = lazy.spectrum.Statistics().fit_transform(spectra)
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import os
import pathlib
from typing import Any, ClassVar

import numpy as np
from scipy import ndimage
from scipy import signal

from lazy import _steps
from lazy import _typing
from lazy.encoders import _base
from lazy.encoders import _network
from lazy.encoders import _pretrained

__all__ = ["STATISTICS", "Pretrained", "Statistics"]

STATISTICS: tuple[str, ...] = (
    "valid_frac",
    "valid_span",
    "mean",
    "std",
    "median",
    "iqr",
    "dynamic_range",
    "skewness",
    "kurtosis",
    "log_rms",
    "slope",
    "curvature",
    "roughness",
)
"""The global columns of :class:`Statistics`, in order."""

_POOLINGS = ("spatial", "mean")


def _spectrum_data(item: Any) -> tuple[_typing.FloatArray, _typing.BoolArray]:
    """Validates one 1D spectrum and returns ``(array, finite_mask)``."""
    spectrum = np.asarray(item, dtype=float)
    if spectrum.ndim != 1:
        raise ValueError(
            "a spectrum must be one-dimensional; got an item of shape"
            f" {spectrum.shape}"
        )
    finite = np.isfinite(spectrum)
    if not finite.any():
        raise ValueError("a spectrum has no finite value")
    return spectrum, finite


class _SpectrumEncoder(_base.BaseEncoder):
    """Shared input contract for spectral encoders."""

    modality = "spectrum"

    def _array(self, item: Any) -> _typing.FloatArray | None:
        """One spectrum, shape (length,), ``NaN`` at masked positions."""
        try:
            spectrum, finite = _spectrum_data(item)
        except ValueError:
            return None
        return spectrum if finite.all() else np.where(finite, spectrum, np.nan)


def _safe_std(values: _typing.FloatArray, mean: float) -> float:
    """Computes overflow-safe population std via max-abs normalization."""
    centred = values - mean
    span = float(np.max(np.abs(centred)))
    if span == 0.0:
        return 0.0
    scaled = centred / span
    return span * math.sqrt(float(np.dot(scaled, scaled)) / values.size)


def _shape_moments(
    good_vals: _typing.FloatArray,
    mean: float,
    std: float,
    peak: float,
) -> tuple[float, float]:
    """Computes overflow-safe unbiased Fisher-Pearson skewness and kurtosis."""
    n = good_vals.size
    if (
        n < 3
        or peak == 0.0
        or std <= 1e-12 * peak
        or float(np.ptp(good_vals)) == 0.0
    ):
        return 0.0, 0.0
    scaled = (good_vals - mean) / std
    skew = float((scaled**3).mean()) * math.sqrt(n * (n - 1)) / (n - 2)
    if n < 4:
        return (skew if math.isfinite(skew) else 0.0), 0.0
    excess = float((scaled**4).mean()) - 3.0
    kurt = ((n + 1) * excess + 6.0) * (n - 1) / ((n - 2) * (n - 3))
    return (
        skew if math.isfinite(skew) else 0.0,
        kurt if math.isfinite(kurt) else 0.0,
    )


def _safe_log_rms(good_vals: _typing.FloatArray, peak: float) -> float:
    """Computes overflow-safe base-10 log RMS normalized by peak magnitude."""
    if peak == 0.0:
        return -300.0
    scaled = good_vals / peak
    mean_sq = float(np.dot(scaled, scaled)) / good_vals.size
    return math.log10(peak) + 0.5 * math.log10(max(mean_sq, 1e-300))


def _global_statistics(
    length: int,
    good_idx: _typing.IntArray,
    good_vals: _typing.FloatArray,
) -> tuple[list[float], float, float, float, float]:
    """Computes global coverage, moments, quantiles, peak, and scale."""
    valid_frac = float(good_vals.size / length)
    valid_span = float((good_idx[-1] - good_idx[0] + 1) / length)
    mean = float(good_vals.mean())
    std = _safe_std(good_vals, mean)
    peak = float(np.max(np.abs(good_vals)))
    q5, q25, median, q75, q95 = np.percentile(
        good_vals, [5.0, 25.0, 50.0, 75.0, 95.0]
    )
    iqr = float(q75 - q25)
    dynamic_range = float(q95 - q5)
    scale = max(iqr, std)
    skew, kurt = _shape_moments(good_vals, mean, std, peak)
    log_rms = _safe_log_rms(good_vals, peak)
    values = [
        valid_frac,
        valid_span,
        mean,
        std,
        float(median),
        iqr,
        dynamic_range,
        skew,
        kurt,
        log_rms,
    ]
    return values, float(median), std, scale, peak


def _quadratic_fit(
    coord: _typing.FloatArray, normed: _typing.FloatArray
) -> tuple[float, float]:
    """Fits ``curvature`` and ``slope`` robustly using centered normal eqs."""
    mean_c = float(coord.mean())
    shifted = coord - mean_c
    s2 = shifted * shifted
    matrix = np.column_stack((s2, shifted, np.ones_like(shifted)))
    try:
        coeffs = np.linalg.solve(matrix.T @ matrix, matrix.T @ normed)
        curvature = float(coeffs[0])
        slope = float(coeffs[1] - 2.0 * curvature * mean_c)
        return slope, curvature
    except np.linalg.LinAlgError:
        poly = np.polyfit(coord, normed, deg=2)
        return float(poly[1]), float(poly[0])


def _trend_and_roughness(
    length: int,
    good_idx: _typing.IntArray,
    good_vals: _typing.FloatArray,
    median: float,
    std: float,
    scale: float,
    peak: float,
) -> tuple[list[float], _typing.FloatArray]:
    """Computes quadratic continuum trend and first-difference roughness."""
    all_finite = good_vals.size == length
    filled = (
        good_vals
        if all_finite
        else np.interp(
            np.arange(length, dtype=float), good_idx.astype(float), good_vals
        )
    )
    if peak == 0.0 or scale <= 1e-12 * peak:
        return [0.0, 0.0, 0.0], filled
    coord = (good_idx / max(length - 1, 1)) - 0.5
    normed = (good_vals - median) / scale
    if good_vals.size >= 3 and coord[-1] > coord[0]:
        slope, curvature = _quadratic_fit(coord, normed)
    elif good_vals.size >= 2 and coord[-1] > coord[0]:
        poly = np.polyfit(coord, normed, deg=1)
        slope, curvature = float(poly[0]), 0.0
    else:
        slope, curvature = 0.0, 0.0
    if length > 1:
        step_diffs = np.diff(filled / peak)
        roughness = _safe_std(step_diffs, float(step_diffs.mean())) / max(
            std / peak, 1e-12
        )
    else:
        roughness = 0.0
    return [slope, curvature, roughness], filled


def _bin_moments(
    segment: _typing.FloatArray, median: float, scale: float
) -> tuple[float, float]:
    """Computes normalized bin mean and std using overflow-safe scaling."""
    if not segment.size:
        return 0.0, 0.0
    bin_mean = float(segment.mean())
    return (
        (bin_mean - median) / scale,
        _safe_std(segment, bin_mean) / scale,
    )


def _bin_statistics(
    spectrum: _typing.FloatArray,
    finite: _typing.BoolArray,
    n_bins: int,
    median: float,
    scale: float,
) -> list[float]:
    """Computes normalized mean and std within equal-index spectral bins."""
    if n_bins == 0:
        return []
    edges = np.linspace(0, len(spectrum), n_bins + 1, dtype=int)
    slices = np.split(spectrum, edges[1:-1])
    if finite.all():
        valid_segments = slices
    else:
        mask_slices = np.split(finite, edges[1:-1])
        valid_segments = [
            segment[seg_mask]
            for segment, seg_mask in zip(slices, mask_slices, strict=True)
        ]
    features: list[float] = []
    for segment in valid_segments:
        features.extend(_bin_moments(segment, median, scale))
    return features


def _extremum_features(
    residual: _typing.FloatArray, count: int, distance: int
) -> list[float]:
    """Positions, amplitudes, and prominences of the top ``count`` peaks."""
    if count == 0:
        return []
    indices, properties = signal.find_peaks(
        residual, prominence=0.5, distance=distance
    )
    if not len(indices):
        return [0.0] * (3 * count)
    order = np.argsort(-properties["prominences"])[:count]
    span = max(len(residual) - 1, 1)
    features: list[float] = []
    for index in order:
        pos = int(indices[index])
        features.extend(
            (
                float(pos / span),
                float(residual[pos]),
                float(properties["prominences"][index]),
            )
        )
    missing = count - len(features) // 3
    features.extend([0.0] * (3 * missing))
    return features


def _peak_and_trough_features(
    filled: _typing.FloatArray,
    n_peaks: int,
    n_troughs: int,
    scale: float,
) -> list[float]:
    """Finds top continuum-subtracted peaks and troughs in O(L) time."""
    if n_peaks == 0 and n_troughs == 0:
        return []
    length = len(filled)
    window = max(5, (length // 32) | 1)
    smooth = ndimage.uniform_filter1d(filled, size=window, mode="nearest")
    diff = filled - smooth
    mad_scale = float(np.median(np.abs(diff))) * 1.4826
    residual = diff / max(mad_scale, scale * 0.05)
    distance = max(2, length // 64)
    return [
        *_extremum_features(residual, n_peaks, distance),
        *_extremum_features(-residual, n_troughs, distance),
    ]


class Statistics(_SpectrumEncoder):
    """Domain-agnostic summary statistics along a 1D spectral axis.

    Computes coverage, moments, polynomial continuum trend, roughness, and
    normalized bin moments over each spectrum. Also locates continuum-subtracted
    peaks and troughs. Order statistics and peak positions make this encoder a
    gradient barrier.

    Attributes:
        n_bins: Number of equal-index regional bins (0 omits bin features).
        n_peaks: Number of top local peaks recorded (0 omits peaks).
        n_troughs: Number of top local troughs recorded (0 omits troughs).
        batch_size: The most spectra encoded in one batch.
        cache: Whether, or where, to file embeddings on disk; see
            :class:`~lazy.encoders.BaseEncoder`.
    """

    barrier_reason = (
        "spectral statistics compute order statistics and peak positions"
    )

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        n_bins: int = 16,
        n_peaks: int = 3,
        n_troughs: int = 2,
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        self.n_bins = n_bins
        self.n_peaks = n_peaks
        self.n_troughs = n_troughs
        self.batch_size = batch_size
        self.cache = cache

    def _width(self) -> int:
        """Validates parameters and returns total summary column count."""
        n_bins = _base.non_negative_integer("n_bins", self.n_bins)
        n_peaks = _base.non_negative_integer("n_peaks", self.n_peaks)
        n_troughs = _base.non_negative_integer("n_troughs", self.n_troughs)
        return len(STATISTICS) + 2 * n_bins + 3 * (n_peaks + n_troughs)

    def _names(self) -> list[str]:
        """Feature names covering global, regional bin, and peak columns."""
        names = list(STATISTICS)
        for index in range(self.n_bins):
            names.extend((f"bin{index}_mean", f"bin{index}_std"))
        for index in range(self.n_peaks):
            names.extend(
                (
                    f"peak{index}_position",
                    f"peak{index}_height",
                    f"peak{index}_prominence",
                )
            )
        for index in range(self.n_troughs):
            names.extend(
                (
                    f"trough{index}_position",
                    f"trough{index}_depth",
                    f"trough{index}_prominence",
                )
            )
        return names

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """Encodes one batch of spectra into summary statistics."""
        width = (
            len(STATISTICS)
            + 2 * self.n_bins
            + 3 * (self.n_peaks + self.n_troughs)
        )
        rows = np.zeros((len(items), width), dtype=float)
        head_len = len(STATISTICS)
        for row_idx, item in enumerate(items):
            spectrum, finite = _spectrum_data(item)
            length = len(spectrum)
            all_finite = bool(finite.all())
            good_idx = (
                np.arange(length, dtype=np.intp)
                if all_finite
                else np.flatnonzero(finite)
            )
            good_vals = spectrum if all_finite else spectrum[good_idx]
            head, median, std, scale, peak = _global_statistics(
                length, good_idx, good_vals
            )
            trend, filled = _trend_and_roughness(
                length, good_idx, good_vals, median, std, scale, peak
            )
            rows[row_idx, :head_len] = [*head, *trend]
            if peak == 0.0 or scale <= 1e-12 * peak:
                continue
            bins = _bin_statistics(spectrum, finite, self.n_bins, median, scale)
            extrema = _peak_and_trough_features(
                filled, self.n_peaks, self.n_troughs, scale
            )
            rows[row_idx, head_len:] = [*bins, *extrema]
        return rows


@dataclasses.dataclass(frozen=True)
class _Recipe:
    """Configuration of one pinned pretrained spectral backbone.

    Attributes:
        states: Hidden width of each patch token before pooling.
        package: Primary library loading the weights (recorded in checkpoints).
        module: Lazy helper module in ``lazy`` holding the loader.
        loader: Name of the loader function inside ``module``.
        requires: Extra packages needed alongside ``package``.
    """

    states: int
    package: str
    module: str
    loader: str
    requires: tuple[str, ...] = ()


class Pretrained(_pretrained.PretrainedEncoder, _SpectrumEncoder):
    """Differentiable pretrained embeddings for 1D spectra.

    Loads ``moment-1-small`` (via ``transformers``) or ``mantis-v2`` (pure
    PyTorch) from pinned ``safetensors`` weights without extra wrapper
    packages. Missing channels (``NaN`` or ``inf``) are linearly interpolated
    with endpoint holding on the autograd graph. The mean and standard
    deviation of finite entries are appended to each embedding.

    Attributes:
        model: Pretrained backbone, ``"moment-1-small"`` by default.
        pooling: Token aggregation over the spectral axis: ``"spatial"``
            (the default) pools tokens into ``n_bins`` spectral regions and
            ``n_groups`` channel groups; ``"mean"`` averages patch tokens.
        n_bins: Number of spectral regions when ``pooling="spatial"``.
        n_groups: Number of feature groups when ``pooling="spatial"``.
        device: ``"auto"``, or a torch device such as ``"cpu"``.
        batch_size: The most spectra encoded in one pass.
        cache: Whether, or where, to file embeddings on disk; see
            :class:`~lazy.encoders.BaseEncoder`.
    """

    package = "safetensors"
    gradient_kind = "differentiable"
    _KEYED_UNLESS: ClassVar[dict[str, Any]] = {
        "pooling": "spatial",
        "n_bins": 16,
        "n_groups": 64,
    }
    recipes = {
        "moment-1-small": _Recipe(
            512,
            package="transformers",
            module="_spectrum_moment",
            loader="load_moment",
            requires=("safetensors",),
        ),
        "mantis-v2": _Recipe(
            256,
            package="safetensors",
            module="_spectrum_mantis",
            loader="load_mantis",
        ),
    }

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        model: str = "moment-1-small",
        pooling: str = "spatial",
        n_bins: int = 16,
        n_groups: int = 64,
        device: str = "auto",
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = True,
    ) -> None:
        self.model = model
        self.pooling = pooling
        self.n_bins = n_bins
        self.n_groups = n_groups
        self.device = device
        self.batch_size = batch_size
        self.cache = cache

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores pickled instances with current pooling defaults."""
        for key, default in self._KEYED_UNLESS.items():
            state.setdefault(key, default)
        super().__setstate__(state)

    def _package(self) -> str:
        """The primary distribution that constructs and loads ``model``."""
        return self._recipe().package

    def _pooled_width(self) -> int:
        """Validates pooling options and returns pooled backbone width."""
        if self.pooling not in _POOLINGS:
            raise ValueError(
                f"pooling must be one of {', '.join(map(repr, _POOLINGS))}:"
                f" pooling={self.pooling!r}"
            )
        n_bins = _base.positive_integer("n_bins", self.n_bins)
        n_groups = _base.positive_integer("n_groups", self.n_groups)
        states = self._recipe().states
        if self.pooling == "mean":
            return states
        return n_bins * min(n_groups, states)

    def _width(self) -> int:
        """Embedding width: pooled states plus mean and scale."""
        return self._pooled_width() + 2

    def _names(self) -> list[str]:
        """Feature names ``0``..``width - 3``, ``mean``, and ``scale``."""
        width = self._pooled_width()
        return [*(str(index) for index in range(width)), "mean", "scale"]

    def _length(self, item: Any) -> int:
        """Number of spectral channels, grouping similar lengths in batches."""
        return int(np.size(item))

    def _load(self, path: os.PathLike[str], device: str) -> Any:
        """Loads the frozen PyTorch spectral backbone onto ``device``."""
        recipe = self._recipe()
        module = importlib.import_module(f"lazy.{recipe.module}")
        loader = getattr(module, recipe.loader)
        return loader(pathlib.Path(path), device)

    def _stack(self, items: Any) -> Any:
        """Validates a stacked 2D batch of spectra on torch's graph."""
        if (
            items.ndim != 2
            or not items.shape[1]
            or not bool(items.isfinite().any(dim=1).all())
        ):
            raise _steps.BarrierError(
                f"{type(self).__name__} has a forward only for spectra of one"
                " length with at least one finite value per spectrum"
            )
        return items

    def _embed(self, network: Any, items: list[Any]) -> _typing.FloatArray:
        """Encodes length-grouped spectra via the PyTorch backbone."""
        import torch  # noqa: PLC0415 - optional, heavy extra.

        arrays = []
        for item in items:
            spectrum, finite = _spectrum_data(item)
            arrays.append(
                spectrum if finite.all() else np.where(finite, spectrum, np.nan)
            )
        embeddings = np.empty((len(items), self._width()), dtype=float)
        for rows in _network.by_shape(arrays):
            batch = torch.from_numpy(np.stack([arrays[row] for row in rows]))
            embedded = self._embedded(network, batch)
            embeddings[rows] = embedded.cpu().numpy()
        return embeddings

    def forward(self, items: Any) -> Any:
        """Differentiable spectral embeddings on torch's autograd graph.

        Args:
            items: Stacked spectra, a float torch tensor of shape
                (n, length), where ``NaN`` marks masked channels.

        Returns:
            What ``transform`` gives, shape (n, width), matching the type
            and device of ``items``.

        Raises:
            lazy._steps.BarrierError: If ``items`` is not 2D or a row has
                no finite value.
        """
        items = self._stack(items)
        network = self._network()
        embeddings = self._in_passes(
            items, lambda part: self._embedded(network, part)
        )
        return embeddings.to(items)

    def _embedded(self, network: Any, spectra: Any) -> Any:
        """Computes differentiable embeddings for one equal-length batch."""
        import torch  # noqa: PLC0415 - optional, heavy extra.

        spread = _pretrained.series_spread(spectra)
        filled = _network.interpolate_gaps(spectra)
        weight = next(network.parameters())
        tokens = network.tokens(filled.to(weight.device, torch.float32))
        if self.pooling == "mean":
            pooled = tokens.mean(dim=1)
        else:
            pooled = _pretrained.spatial_pool(
                tokens, self.n_bins, self.n_groups
            )
        return torch.cat([pooled.to(spread), spread], dim=1)
