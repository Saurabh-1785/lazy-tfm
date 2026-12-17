# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The contract of the encoders that run a pretrained network.

A pretrained encoder runs one of several frozen networks, which its
``model`` parameter names. Each model's weights are pinned to a commit on
the Hugging Face Hub in :data:`lazy.encoders.CHECKPOINTS`, keyed by the
encoder's modality and the model, and its recipe (pooling, prompt, context)
is pinned in the encoder's class. The weights download on first use, with
a :class:`~lazy.LicenseWarning`, or ahead of time through
:func:`lazy.download_checkpoint`, and load once per process and device, in
the cache that the models share (:func:`lazy.clear_model_cache` empties
it). The packages come from the ``encoders`` extra, or from the extra
that a network's checkpoint names (``Checkpoint.extra``).

A subclass declares ``recipes`` (model name -> recipe, with the width of
an embedding as ``width``) and the import name of its ``package``, which
:meth:`PretrainedEncoder._package` may vary by model, and implements
:meth:`PretrainedEncoder._load` and :meth:`PretrainedEncoder._embed`.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
from importlib import metadata
import math
import os
from typing import Any, ClassVar

import numpy as np

from lazy import _arrays
from lazy import _typing
from lazy import _warnings
from lazy.encoders import _base
from lazy.models import _device
from lazy.models import _differentiable
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _weights

__all__ = [
    "EXTRA",
    "PINNED",
    "POOLINGS",
    "PretrainedEncoder",
    "SequencePretrainedEncoder",
    "load_quietly",
    "series_spread",
    "spatial_pool",
    "warn_of_cuts",
]

EXTRA = "encoders"
"""The extra of lazy-tfm that installs the packages of the encoders."""

PINNED: dict[str, str] = {"dtype": "float32", "attn_implementation": "sdpa"}
"""What ``transformers`` loads a network with, never left to its defaults:
the precision, which a model's config may set lower, and the attention."""

POOLINGS: tuple[str, ...] = ("mean", "spatial")
"""Supported token aggregation modes for 1D pretrained sequence encoders."""


class PretrainedEncoder(_base.BaseEncoder):
    """An encoder that runs a frozen network with pinned weights.

    Beyond :class:`~lazy.encoders.BaseEncoder`, its constructor takes
    ``model`` and ``device``. An embedding depends on its own item alone,
    up to float rounding: a batch pads its items to one shape.

    The cache keys an embedding by the versions of lazy, of the package
    that loads the network and of torch, the repository and the revision
    of the weights, the class and its parameters but ``device`` and those
    in ``_AFTER_CACHE``. The cache is on by default.

    Attributes:
        model: The network, one of ``recipes``; see
            :func:`lazy.list_versions` with the modality.
        device: ``"auto"`` (CUDA, then Apple's MPS, then the CPU), or a
            torch device such as ``"cpu"`` or ``"cuda:1"``.
    """

    recipes: ClassVar[Mapping[str, Any]]
    package: ClassVar[str]
    barrier_reason = "lazy runs its network without gradients"
    # The networks run in float32, as PINNED loads them.
    precision = np.float32

    _UNKEYED: ClassVar[tuple[str, ...]] = (*_base.BASE_PARAMS, "device")
    _LABEL_LEAD: ClassVar[tuple[str, ...]] = ("model",)

    # Set by each encoder's __init__; declared for the type checker only.
    model: str
    device: Any

    @abc.abstractmethod
    def _load(self, path: os.PathLike[str], device: str) -> Any:
        """Builds the network from the downloaded weights.

        Args:
            path: The snapshot directory of the model's checkpoint.
            device: The torch device to put it on.

        Returns:
            Whatever :meth:`_embed` needs: the network, its preprocessor.
        """

    @abc.abstractmethod
    def _embed(self, network: Any, items: list[Any]) -> _typing.FloatArray:
        """The embeddings of a batch, without gradients.

        Args:
            network: What :meth:`_load` returned.
            items: At most ``batch_size`` items, none of them missing.

        Returns:
            The embeddings, shape (len(items), :meth:`_width`).
        """

    def _recipe(self) -> Any:
        """The recipe of ``model``.

        Raises:
            UnknownNameError: If ``model`` is not one of ``recipes``.
        """
        try:
            return self.recipes[self.model]
        except (KeyError, TypeError):
            raise _hub.unknown_name(
                "model", self.model, sorted(self.recipes), argument="model"
            ) from None

    def _checkpoint(self) -> _hub.Checkpoint:
        """The pinned weights of ``model``."""
        return _hub.get_checkpoint(self.modality, self.model)

    def _width(self) -> int:
        """The width of the model's embedding; checks ``model``."""
        return self._recipe().width

    def fit(self, X: Any, y: Any = None) -> PretrainedEncoder:  # noqa: GS030 - scikit-learn's X, y.
        """Checks the model, the package, the device and the column.

        Args:
            X: One column of items; see :class:`~lazy.encoders.BaseEncoder`.
            y: Ignored; scikit-learn passes it.

        Returns:
            The encoder itself.

        Raises:
            UnknownNameError: If ``model`` is not one of ``recipes``.
            ImportError: If the extra of ``model`` is not installed.
            ValueError: If ``device`` is not a device, or a parameter of
                :class:`~lazy.encoders.BaseEncoder` is not valid.
            RuntimeError: If ``device`` names an accelerator that is not
                there.
        """
        self._recipe()
        self._import()
        _device.resolve_device(self.device)
        super().fit(X, y)
        return self

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """The embeddings of a batch, from the network of this process."""
        torch = self._import()
        network = self._network()
        with torch.inference_mode():
            return np.asarray(self._embed(network, items), dtype=float)

    def _network(self) -> Any:
        """What :meth:`_load` returns, loaded once per process and device."""
        device = _device.resolve_device(self.device)
        checkpoint = self._checkpoint()
        path = checkpoint.download()
        # The class is part of the key: a subclass may load differently.
        key = _weights.key(
            checkpoint.backend,
            checkpoint.version,
            path,
            device,
            "float32",
            type(self),
        )
        return _weights.network(
            key,
            lambda: _differentiable.frozen_on_load(self._load(path, device)),
        )

    def _import(self) -> Any:
        """Imports the packages; returns torch.

        Raises:
            ImportError: If the extra of ``model`` is not installed.
        """
        name = f"lazy.{self.modality}.{type(self).__name__}"
        extra = self._checkpoint().extra or EXTRA
        for package in (self._package(), *self._requires()):
            _ensemble.import_extra(package, needed_by=name, extra=extra)
        return _ensemble.import_extra("torch", needed_by=name, extra=extra)

    def _package(self) -> str:
        """The module that loads ``model``; a subclass may vary it by model."""
        return self.package

    def _requires(self) -> tuple[str, ...]:
        """The packages ``model`` runs on besides the loader, by name.

        A recipe lists them as ``requires``, a name that is both the
        distribution's and the module's; most need none.
        """
        return getattr(self._recipe(), "requires", ())

    def _identity_head(self) -> list[str]:
        """The versions of lazy, its packages and torch; the weights' commit."""
        checkpoint = self._checkpoint()
        return [
            *super()._identity_head(),
            metadata.version(checkpoint.package),
            *(metadata.version(package) for package in self._requires()),
            metadata.version("torch"),
            checkpoint.repo_id,
            checkpoint.revision or "",
        ]


class SequencePretrainedEncoder(PretrainedEncoder):
    """Pretrained 1D sequence encoder pooling states into fixed columns."""

    POOLINGS: ClassVar[tuple[str, ...]] = POOLINGS
    pooling: str
    n_bins: int
    n_groups: int

    def _pooled_width(self) -> int:
        """Validates pooling options and returns pooled backbone width."""
        _base.one_of("pooling", self.pooling, self.POOLINGS)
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


def load_quietly(network: Any, path: os.PathLike[str]) -> Any:
    """Loads a network with :data:`PINNED`, without transformers' report.

    A checkpoint can hold weights that the network does not use, such as
    the text tower of a model of two towers or a forecast head, which
    transformers would list as unexpected.

    Args:
        network: A ``transformers`` class of network, such as ``AutoModel``.
        path: The snapshot directory of the checkpoint.

    Returns:
        The network, in evaluation mode.
    """
    import transformers  # noqa: PLC0415 - an optional, heavy extra.

    verbosity = transformers.logging.get_verbosity()
    transformers.logging.set_verbosity_error()
    try:
        return network.from_pretrained(path, **PINNED).eval()
    finally:
        transformers.logging.set_verbosity(verbosity)


def warn_of_cuts(
    encoder: PretrainedEncoder,
    dropped: _typing.FloatArray,
    reads: str,
    remedy: str,
) -> None:
    """Warns once if the network of an encoder reads only part of some items.

    Args:
        encoder: The encoder.
        dropped: The share of each item, none of them missing, that the
            network does not read, shape (n_items,), each in [0, 1).
        reads: What the network reads, as ``"the last 512 values of a
            series"``.
        remedy: What fits an item to it, as ``"resample or bin the
            series"``.
    """
    cut = dropped > 0
    if not cut.any():
        return
    name = f"lazy.{encoder.modality}.{type(encoder).__name__}"
    share = 100 * float(dropped.max())
    # Floored to a tenth near 100%, which rounding would otherwise show.
    if share > 99.9:
        share = math.floor(share * 10) / 10
    _warnings.warn(
        f"{name}(model={encoder.model!r}) reads {reads}, so it cuts"
        f" {cut.sum()} of the {len(dropped)} items that are not missing and"
        f" drops up to {share:.3g}% of one. The embedding is"
        " of the part read, and the part dropped gets no attribution: its"
        " gradient is 0 because the network does not read it, not because"
        f" it does not matter. To read each item whole, {remedy} to fit, or"
        f" use a network with a longer context; {name} lists each"
        " network's.",
        _warnings.LazyWarning,
    )


def spatial_pool(tokens: Any, n_bins: int, n_groups: int) -> Any:
    """Pools token states over sequence bins and feature groups.

    Args:
        tokens: Token states, a float torch tensor of shape
            (n, patches, states) or (patches, states).
        n_bins: Number of bins pooled along the patch axis.
        n_groups: Target number of feature groups pooled across states.

    Returns:
        Pooled embeddings, shape (n, n_bins * min(n_groups, states)) or
        (n_bins * min(n_groups, states)) for a 2D input, on the device and
        type of ``tokens``.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.
    from torch.nn import functional  # noqa: PLC0415 - as above.

    single = tokens.ndim == 2
    if single:
        tokens = tokens[None]
    n_items, patches, width = tokens.shape
    binned = (
        tokens
        if patches == n_bins
        else functional.adaptive_avg_pool1d(
            tokens.transpose(1, 2), n_bins
        ).transpose(1, 2)
    )
    groups = min(n_groups, width)
    if width % groups == 0:
        pooled = (
            binned.view(n_items, n_bins, groups, width // groups)
            .mean(dim=3)
            .reshape(n_items, n_bins * groups)
        )
    else:
        chunks = torch.tensor_split(binned, groups, dim=2)
        pooled = torch.stack(
            [chunk.mean(dim=2) for chunk in chunks], dim=2
        ).reshape(n_items, n_bins * groups)
    return pooled[0] if single else pooled


def _finite_row_spread(row: Any, work_dtype: Any) -> Any:
    """Computes overflow-safe finite ``[mean, std]`` of one 1D series."""
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    observed = row[row.isfinite()].to(work_dtype)
    mean = observed.mean()
    centred = observed - mean
    scale = centred.detach().abs().amax().clamp(min=1e-30)
    scaled_var = (centred / scale).square().mean()
    std = scale * _arrays.deviation(scaled_var, 0.0)
    return torch.stack([mean, std])


def series_spread(rows: Any) -> Any:
    """Mean and overflow-safe standard deviation over finite values.

    Args:
        rows: 2D float torch tensor or sequence of 1D float tensors with
            ``NaN`` or ``inf`` at missing positions. Each row must hold at
            least one finite value.

    Returns:
        Float tensor of shape (n, 2) holding ``[mean, std]`` per row, computed
        in float64 (float32 on MPS) with finite gradients on constant rows.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    if not isinstance(rows, (list, tuple)) and rows.ndim == 2:
        work_dtype = (
            torch.float32 if rows.device.type == "mps" else torch.float64
        )
        if bool(rows.isfinite().all()):
            vals = rows.to(work_dtype)
            mean = vals.mean(dim=1)
            centred = vals - mean[:, None]
            scale = (
                centred.detach()
                .abs()
                .amax(dim=1, keepdim=True)
                .clamp(min=1e-30)
            )
            scaled_var = (centred / scale).square().mean(dim=1, keepdim=True)
            std = (scale * _arrays.deviation(scaled_var, 0.0)).squeeze(1)
            return torch.stack([mean, std], dim=1)
    work_dtype = (
        torch.float32 if rows[0].device.type == "mps" else torch.float64
    )
    return torch.stack([_finite_row_spread(row, work_dtype) for row in rows])
