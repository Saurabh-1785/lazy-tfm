# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Encoders of images.

An image is an array of shape (height, width) or (height, width,
channels), the path of an image file, or a Pillow image. An array keeps
its values and may have any number of channels; a file or a Pillow image
is read as 8-bit values with 1 (grey), 3 (RGB) or 4 (RGBA) channels,
except an image of one channel of more than 8 bits, which keeps its
values. Every image of a column has one number of channels, and every
value is finite.

:class:`Pretrained`
    A frozen vision network, chosen by ``model``: the default of the
    modality ``"image"``. Its weights download on first use; it needs the
    ``encoders`` extra.
:class:`Statistics`
    Summary statistics of each channel's values.
:class:`Pixels`
    The image itself, averaged down to a few pixels.

Typical usage example:

  columns = lazy.image.Pixels(size=4).fit_transform(paths)
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Iterator
import dataclasses
import functools
from importlib import metadata
import itertools
import math
import os
import pathlib
from typing import Any, ClassVar

import array_api_compat
import numpy as np
import numpy.typing as npt
from PIL import Image

from lazy import _arrays
from lazy import _steps
from lazy import _typing
from lazy import _warnings
from lazy.encoders import _base
from lazy.encoders import _pretrained

__all__ = ["STATISTICS", "Pixels", "Pretrained", "Statistics"]

STATISTICS: tuple[str, ...] = (
    "mean",
    "std",
    "min",
    "q25",
    "median",
    "q75",
    "max",
    "gradient",
)
"""The columns that :class:`Statistics` gives for each channel, in order."""

_QUARTILES = (0.0, 0.25, 0.5, 0.75, 1.0)

# The Pillow mode that reads a file with each number of channels.
_MODES = {1: "L", 3: "RGB", 4: "RGBA"}


class _ImageEncoder(_base.BaseEncoder):
    """The classical image encoders' ``n_channels``, reading and cache key.

    Their embeddings are differentiable in the pixels.
    """

    modality = "image"
    gradient_kind = "differentiable"

    # Set by each encoder's __init__; declared for the type checker only.
    n_channels: int | None

    def fit(self, X: Any, y: Any = None) -> _ImageEncoder:  # noqa: GS030 - scikit-learn's X, y.
        """Checks the parameters; sets the number of channels if not given.

        Args:
            X: One column of images. With ``n_channels=None``, the first
                image that is not missing sets ``n_channels_``
                (:func:`_inferred_channels`); 3 if every image is missing.
            y: Ignored; scikit-learn passes it.

        Returns:
            The encoder itself.

        Raises:
            TypeError: If ``X`` is not a column of items.
            ValueError: If a parameter is not valid, or ``X`` has more than
                one column; with ``n_channels=None``, if the first image is
                not a file, a Pillow image or a channels-last array.
        """
        channels = self.n_channels
        if channels is None:
            first = next(
                (
                    item
                    for item in _base._as_items(X)  # noqa: SLF001 - the encoders' reading.
                    if not _base._is_missing(item)  # noqa: SLF001 - as above.
                ),
                None,
            )
            channels = 3 if first is None else _inferred_channels(first)
        self.n_channels_ = channels
        super().fit(X, y)
        return self

    def _count(self) -> int | None:
        """``n_channels``, or ``n_channels_`` once fitted."""
        return getattr(self, "n_channels_", self.n_channels)

    def _width(self) -> int:
        """The columns per channel, times the number of channels."""
        channels = _base.positive_integer("n_channels", self._count())
        return self._per_channel() * channels

    @abc.abstractmethod
    def _per_channel(self) -> int:
        """The number of columns per channel; checks the parameters."""

    def _pixels(self, item: Any) -> _typing.FloatArray:
        """One image as an array, shape (height, width, n_channels).

        Raises:
            ValueError: If the image has another number of channels, no
                pixel, or a value that is not finite.
        """
        pixels = np.asarray(self._read_item(item), dtype=float)
        if pixels.ndim == 2:
            pixels = pixels[:, :, np.newaxis]
        channels = self._count()
        if pixels.ndim != 3 or pixels.shape[2] != channels:
            raise ValueError(
                "an image must have the shape (height, width) or (height,"
                f" width, {channels}), as n_channels says, or, with"
                " n_channels=None, the first image that fit got; got"
                f" {pixels.shape}: set n_channels to the images' number of"
                " channels"
            )
        return _finite(pixels)

    def _read_item(self, item: Any) -> Any:
        """A file or a Pillow image as an array, in ``n_channels``' mode."""
        return _read(item, self._converted)

    def _array(self, item: Any) -> _typing.FloatArray | None:
        """One image as an array, shape (height, width, n_channels)."""
        return self._pixels(item)

    def _stack(self, items: Any) -> Any:
        """Stacked images, shape (n, height, width, n_channels).

        Args:
            items: A float torch tensor of that shape, or of shape (n,
                height, width) for images of one channel.

        Returns:
            The images with their axis of channels.

        Raises:
            lazy._steps.BarrierError: If the tensor has another shape.
        """
        if items.ndim == 3:
            items = items[..., None]
        if items.ndim != 4 or items.shape[3] != self._count():
            raise _steps.BarrierError(
                f"{type(self).__name__} has a forward only for images of"
                f" one size with {self._count()} channels; got a tensor"
                f" of shape {tuple(items.shape)}"
            )
        return items

    def _converted(self, image: Image.Image) -> Image.Image:
        """A Pillow image in the mode of ``n_channels``.

        An image of one band of more than 8 bits (16-bit integers, 32-bit
        integers or floats) keeps its values. With ``n_channels=None``, any
        other is read as RGB, whatever its mode or the other images', as
        :class:`Pretrained` reads it.

        Raises:
            ValueError: If ``n_channels`` is not 1, 3 or 4, or the image has
                more than 8 bits and ``n_channels`` is not 1.
        """
        channels = self.n_channels
        if channels is None:
            return image if _is_deep(image) else image.convert("RGB")
        if channels not in _MODES:
            raise ValueError(
                f"an image file has 1, 3 or 4 channels: n_channels={channels}"
            )
        if _is_deep(image):
            if channels != 1:
                raise ValueError(
                    f"an image of mode {image.mode} has one channel of more"
                    f" than 8 bits: set n_channels=1; n_channels={channels}"
                )
            return image
        return image.convert(_MODES[channels])

    def _as_block_beside(
        self, encoder: _base.BaseEncoder, items: Any
    ) -> _base.BaseEncoder:
        """The encoder of a column's block, with the column's channels.

        Args:
            encoder: The column's encoder. Its ``n_channels``, if it has
                one, is the block's.
            items: The column's images: files, Pillow images or arrays of
                shape (height, width) or (height, width, channels). Without
                ``n_channels`` beside it, the first image not missing sets
                the block's: 1 for an array of two dimensions or a file or
                Pillow image of one band, the length of the last axis for
                an array of three, and 3 for a file or Pillow image of more
                bands, which reads as RGB.

        Returns:
            The encoder, its ``n_channels`` set; as it was if every image
            is missing.

        Raises:
            ValueError: If an item that is not missing, a file or a Pillow
                image is not an array of two or three dimensions, or is one
                of three whose first axis looks like its channels: of
                length 1, 3 or 4, before two longer than 4.
        """
        present = [item for item in items if not _base._is_missing(item)]  # noqa: SLF001 - the encoders' reading of a missing item.
        for item in present:
            _check_layout(item)
        channels = getattr(encoder, "n_channels", None)
        if isinstance(channels, int):
            return self.set_params(n_channels=channels)
        if present:
            return self.set_params(n_channels=_channels(present[0]))
        return self

    def _item_bytes(self, item: Any) -> bytes:
        """The content of an image: of the file, for a path.

        A Pillow image is keyed by its pixels as this encoder reads them,
        since its own bytes may leave out a palette.
        """
        if isinstance(item, Image.Image):
            item = self._converted(item)
        return _image_bytes(item) or super()._item_bytes(item)


def _check_layout(item: Any) -> None:
    """Checks that an image is a file, a Pillow image or a channels-last array.

    Args:
        item: An image, not missing.

    Raises:
        ValueError: If it is neither a file nor a Pillow image, and not an
            array of shape (height, width) or (height, width, channels); or
            if it is an array of three dimensions whose first axis, of
            length 1, 3 or 4, before two longer than 4, looks like its
            channels.
    """
    if isinstance(item, (str, os.PathLike, Image.Image)):
        return
    shape = _shape(item)
    if len(shape) not in (2, 3):
        raise ValueError(
            "an image must be a file, a Pillow image or an array of shape"
            " (height, width) or (height, width, channels); got an item of"
            f" type {type(item).__name__} and shape {tuple(shape)}"
        )
    if len(shape) == 3 and shape[0] in (1, 3, 4) and min(shape[1:]) > 4:
        raise ValueError(
            "an image must be an array of shape (height, width) or (height,"
            f" width, channels); got shape {tuple(shape)}, which looks like"
            " (channels, height, width): move its channels last"
        )


def _channels(item: Any) -> int:
    """How many channels a block of statistics reads of an image."""
    if isinstance(item, (str, os.PathLike)):
        with Image.open(item) as image:
            return _channels(image)
    if isinstance(item, Image.Image):
        return 1 if len(item.getbands()) == 1 else 3
    shape = _shape(item)
    return 1 if len(shape) == 2 else int(shape[-1])


def _inferred_channels(item: Any) -> int:
    """The channels that ``n_channels=None`` reads of an image.

    Each image's own: 1 for a file or a Pillow image of one band of more
    than 8 bits, which keeps its values, and 3 for any other, which reads
    as RGB, as :class:`Pretrained` reads it; 1 for an array of two
    dimensions, and the length of the last axis for an array of three.

    Args:
        item: An image, not missing.

    Returns:
        The number of channels; 3 for an array of another number of
        dimensions, which ``transform`` refuses, saying how an image is
        read.

    Raises:
        ValueError: If it is an array of three dimensions that looks like
            (channels, height, width) (:func:`_check_layout`).
    """
    if isinstance(item, (str, os.PathLike)):
        with Image.open(item) as image:
            return _inferred_channels(image)
    if isinstance(item, Image.Image):
        return 1 if _is_deep(item) else 3
    shape = _shape(item)
    if len(shape) == 2:
        return 1
    if len(shape) == 3:
        _check_layout(item)
        return int(shape[-1])
    return 3


def _shape(item: Any) -> tuple[int, ...]:
    """The shape of an image that is an array, a list or a tensor."""
    return tuple(item.shape if hasattr(item, "shape") else np.shape(item))


def _is_deep(image: Image.Image) -> bool:
    """Whether a Pillow image is one band of more than 8 bits."""
    return image.mode in ("I", "F") or image.mode.startswith("I;16")


def _read(item: Any, convert: Callable[[Image.Image], Image.Image]) -> Any:
    """A file or a Pillow image as an array; any other item as it is.

    Args:
        item: One image.
        convert: What makes of a Pillow image the one that is read.

    Returns:
        The array of the converted image, or ``item`` itself.
    """
    if isinstance(item, (str, os.PathLike)):
        with Image.open(item) as image:
            return _read(image, convert)
    if isinstance(item, Image.Image):
        return np.asarray(convert(item))
    return item


def _rgb(image: Image.Image) -> Image.Image:
    """A Pillow image as RGB, unless it is one band of more than 8 bits."""
    return image if _is_deep(image) else image.convert("RGB")


def _finite(pixels: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """``pixels``, checked to hold at least one value, all finite.

    Raises:
        ValueError: If it is empty or a value is not finite.
    """
    if not pixels.size or not np.isfinite(pixels).all():
        raise ValueError(
            "an image must have pixels, all of them finite; got the shape"
            f" {pixels.shape}"
        )
    return pixels


def _image_bytes(item: Any) -> bytes | None:
    """The content of a file or of a Pillow image; ``None`` for others."""
    if isinstance(item, (str, os.PathLike)):
        return b"file:" + pathlib.Path(item).read_bytes()
    if isinstance(item, Image.Image):
        return f"pillow:{item.mode}:{item.size}:".encode() + item.tobytes()
    return None


class Statistics(_ImageEncoder):
    """Summary statistics of each channel of each image.

    Each channel gives the columns of :data:`STATISTICS`: the ``mean``,
    the ``std`` (the population one), the ``min``, the quartiles ``q25``,
    ``median`` and ``q75``, and the ``max`` of its values, and
    ``gradient``, the mean absolute difference between pixels that are
    neighbours in a row or in a column (0 for an image of one pixel). The
    columns are grouped by statistic: ``mean0``, ``mean1``, ..., then
    ``std0``, and so on.

    Attributes:
        n_channels: The number of channels of every image; ``None`` (the
            default) for each image's own: 1 for an array of two
            dimensions, the length of the last axis for an array of three,
            1 for a file or a Pillow image of one band of more than 8 bits,
            and 3 for any other file or Pillow image, which reads as RGB,
            grey too. ``fit`` takes the number of the first image that is
            not missing; 3 if every image is missing.
        batch_size: The most images encoded in one batch.
        cache: Whether, or where, to file the embeddings on disk; see
            :class:`~lazy.encoders.BaseEncoder`.
        n_channels_: The number of channels read: ``n_channels``, or the
            first image's.
    """

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        n_channels: int | None = None,
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        self.n_channels = n_channels
        self.batch_size = batch_size
        self.cache = cache

    def _per_channel(self) -> int:
        """One column per statistic."""
        return len(STATISTICS)

    def _names(self) -> list[str]:
        """``mean0``, ``mean1``, ..., ``gradient<n_channels - 1>``."""
        channels = range(self._count() or 0)
        names: list[str] = []
        for statistic in STATISTICS:
            names.extend(f"{statistic}{channel}" for channel in channels)
        return names

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """The statistics, shape (len(items), 8 * n_channels)."""
        return np.array([_statistics(self._pixels(item)) for item in items])

    def forward(self, items: Any) -> Any:
        """The statistics of stacked images, on torch's autograd graph.

        A quartile's gradient goes to the pixels it is interpolated from,
        and the standard deviation of a channel of one value has none.

        Args:
            items: Images, a float torch tensor of shape (n, height, width,
                n_channels).

        Returns:
            What ``transform`` gives, shape (n, 8 * n_channels).
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        items = self._stack(items)
        values = items.reshape(len(items), -1, items.shape[-1])
        variance = values.var(dim=1, correction=0)
        std = torch.where(
            variance > 0, torch.where(variance > 0, variance, 1.0).sqrt(), 0.0
        )
        quartiles = torch.quantile(values, values.new_tensor(_QUARTILES), dim=1)
        steps = [items.diff(dim=axis).abs() for axis in (1, 2)]
        n_steps = sum(step[0, :, :, 0].numel() for step in steps)
        gradient = sum(step.sum(dim=(1, 2)) for step in steps) / max(n_steps, 1)
        return torch.cat([values.mean(dim=1), std, *quartiles, gradient], dim=1)


def _statistics(pixels: _typing.FloatArray) -> _typing.FloatArray:
    """The statistics of one image, flat, grouped by statistic."""
    values = pixels.reshape(-1, pixels.shape[2])
    steps = [np.abs(np.diff(pixels, axis=axis)) for axis in (0, 1)]
    n_steps = sum(step[:, :, 0].size for step in steps)
    gradient = sum(step.sum(axis=(0, 1)) for step in steps) / max(n_steps, 1)
    return np.concatenate(
        [
            values.mean(axis=0),
            values.std(axis=0),
            *np.quantile(values, _QUARTILES, axis=0),
            gradient,
        ]
    )


class Pixels(_ImageEncoder):
    """Each image, averaged down to ``size`` by ``size`` pixels.

    The image is cut into ``size`` equal bands of rows and ``size`` equal
    bands of columns, and each output pixel is the mean of the image over
    its cell, with a pixel that straddles two cells shared by area. The
    mean of the image is therefore kept, and an image smaller than
    ``size`` is spread over the cells. The columns are ``y<i>x<j>c<k>``
    for row band ``i``, column band ``j`` and channel ``k``.

    Attributes:
        size: The number of output pixels along each side.
        n_channels: The number of channels of every image; ``None`` (the
            default) for each image's own: 1 for an array of two
            dimensions, the length of the last axis for an array of three,
            1 for a file or a Pillow image of one band of more than 8 bits,
            and 3 for any other file or Pillow image, which reads as RGB,
            grey too. ``fit`` takes the number of the first image that is
            not missing; 3 if every image is missing.
        batch_size: The most images encoded in one batch.
        cache: Whether, or where, to file the embeddings on disk; see
            :class:`~lazy.encoders.BaseEncoder`.
        n_channels_: The number of channels read: ``n_channels``, or the
            first image's.
    """

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        size: int = 8,
        n_channels: int | None = None,
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = False,
    ) -> None:
        self.size = size
        self.n_channels = n_channels
        self.batch_size = batch_size
        self.cache = cache

    def _per_channel(self) -> int:
        """One column per output pixel."""
        return _base.positive_integer("size", self.size) ** 2

    def _names(self) -> list[str]:
        """``y0x0c0``, ``y0x0c1``, ..., in the order of the flat array."""
        cells = itertools.product(
            range(self.size), range(self.size), range(self._count() or 0)
        )
        return [f"y{row}x{column}c{channel}" for row, column, channel in cells]

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """The small images, flat: (len(items), size * size * n_channels)."""
        rows = []
        for item in items:
            pixels = self._pixels(item)
            height, width, _ = pixels.shape
            down = _area_weights(height, self.size)
            across = (
                down if width == height else _area_weights(width, self.size)
            )
            # (c, h, w) -> (c, size, size) -> (size, size, c).
            small = down @ pixels.transpose(2, 0, 1) @ across.T
            rows.append(small.transpose(1, 2, 0).ravel())
        return np.array(rows)

    def forward(self, items: Any) -> Any:
        """The small images of stacked images, on torch's autograd graph.

        Args:
            items: Images, a float torch tensor of shape (n, height, width,
                n_channels).

        Returns:
            What ``transform`` gives, shape (n, size * size *
            n_channels).
        """
        items = self._stack(items)
        down, across = (
            items.new_tensor(_area_weights(n, self.size))
            for n in items.shape[1:3]
        )
        # (n, c, h, w) -> (n, c, size, size) -> (n, size, size, c).
        small = down @ items.permute(0, 3, 1, 2) @ across.T
        return small.permute(0, 2, 3, 1).reshape(len(items), -1)


def _area_weights(n_in: int, n_out: int) -> _typing.FloatArray:
    """The weights that average ``n_in`` pixels into ``n_out`` equal cells.

    Returns:
        The share of each cell that each input pixel covers, shape
        (n_out, n_in); each row sums to 1.
    """
    edges = np.linspace(0, n_in, n_out + 1)[:, np.newaxis]
    pixel = np.arange(n_in)
    overlap = np.minimum(edges[1:], pixel + 1) - np.maximum(edges[:-1], pixel)
    return np.asarray(np.clip(overlap, 0, None) * n_out / n_in)


def _bilinear(x: _typing.FloatArray) -> _typing.FloatArray:
    """Pillow's bilinear (triangle) kernel, at distances ``x`` in pixels."""
    return np.clip(1.0 - np.abs(x), 0.0, None)


def _bicubic(x: _typing.FloatArray) -> _typing.FloatArray:
    """Pillow's bicubic kernel (Keys, a = -0.5), at distances ``x``."""
    a = -0.5
    x = np.abs(x)
    near = ((a + 2) * x - (a + 3)) * x * x + 1
    far = (((x - 5) * x + 8) * x - 4) * a
    return np.where(x < 1, near, np.where(x < 2, far, 0.0))


# Each resampling filter of the processors, as Pillow defines it
# (Resample.c): its support at unit scale, in pixels, and its kernel.
_FILTERS = {"bilinear": (1.0, _bilinear), "bicubic": (2.0, _bicubic)}


def _resampling(
    n_in: int, start: float, stop: float, n_out: int, resample: str
) -> tuple[npt.NDArray[np.int64], _typing.FloatArray]:
    """The weights that resample a span of one axis as Pillow does.

    They are those of Pillow's ``Image.resize`` with a ``box``, in float:
    the span [start, stop) of ``n_in`` pixels becomes ``n_out`` pixels,
    and a kernel widened by the reduction smooths as it shrinks. Each
    output pixel reads only the input pixels in Pillow's window around
    it, so the weights form a sparse matrix.

    Args:
        n_in: The number of pixels along the axis.
        start: Where the span starts, in pixels.
        stop: Where it stops, in pixels.
        n_out: The number of output pixels.
        resample: A key of :data:`_FILTERS`.

    Returns:
        A tuple (indices, weights): the (output, input) index of each
        weight that is not 0, shape (2, n_weights), in row-major order,
        and the weights, shape (n_weights,). The weights of each output
        pixel sum to 1.
    """
    support, kernel = _FILTERS[resample]
    scale = (stop - start) / n_out
    stretch = max(scale, 1.0)
    centre = start + (np.arange(n_out) + 0.5) * scale
    # Pillow's window: from the first input pixel whose centre is within
    # the widened support, as wide as Pillow allocates; the kernel is 0
    # beyond its support.
    reach = support * stretch
    first = np.maximum(np.trunc(centre - reach + 0.5), 0).astype(np.int64)
    pixel = first[:, None] + np.arange(2 * math.ceil(reach) + 1)
    distance = (pixel + 0.5 - centre[:, None]) / stretch
    weights = np.where(pixel < n_in, kernel(distance), 0.0)
    weights /= weights.sum(axis=1, keepdims=True)
    kept = weights != 0
    return np.stack([np.nonzero(kept)[0], pixel[kept]]), weights[kept]


@functools.lru_cache(maxsize=64)
def _sparse_resampling(
    n_in: int, start: float, stop: float, n_out: int, resample: str, dtype: Any
) -> Any:
    """The weights of :func:`_resampling`, as a sparse torch tensor.

    Args:
        n_in: The number of pixels along the axis.
        start: Where the span starts, in pixels.
        stop: Where it stops, in pixels.
        n_out: The number of output pixels.
        resample: A key of :data:`_FILTERS`.
        dtype: The torch type of the weights.

    Returns:
        A COO tensor of shape (n_out, n_in) on the CPU, which no caller
        changes; a caller moves it to its images' device.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    indices, values = _resampling(n_in, start, stop, n_out, resample)
    # Not an inference tensor, even when first built by a transform: a
    # forward on the autograd graph reuses it.
    with torch.inference_mode(False):
        return torch.sparse_coo_tensor(
            torch.from_numpy(indices),
            torch.from_numpy(values).to(dtype),
            size=(n_out, n_in),
            # Built in row-major order, with no repeated index.
            check_invariants=False,
            is_coalesced=True,
        )


@dataclasses.dataclass(frozen=True)
class _Recipe:
    """How one model turns an image into an embedding.

    The preprocessing is the processor's saved with the weights
    (``preprocessor_config.json``), pinned here: the image is resampled
    to ``side`` by ``side`` pixels, its 8-bit values scaled to [0, 1],
    then normalized by ``mean`` and ``std``. That is the framing ``"crop"``;
    :data:`_FRAMINGS` lists the others, which keep the whole image.

    Attributes:
        width: The width of the embedding.
        network: The class of transformers that loads the network.
        output: The output of the network that is the embedding.
        resample: The filter, a key of :data:`_FILTERS`.
        side: The side of the square the network reads, in pixels.
        shortest_edge: If set, the image is resized for its shorter side
            to have this many pixels, and the central square of ``side``
            is cut, as transformers' processors do.
        zoom: If set, the central square of ``1 / zoom`` of the shorter
            side is resized to ``side``; with neither, the whole image is.
        mean: The mean of each channel, subtracted after scaling.
        std: The standard deviation of each channel, divided by last.
        requires: The packages the network runs on besides transformers.
        fill: The colour that pads an image to the square, on [0, 1],
            for the framing ``"pad"``; ``mean`` if not set, which normalizes
            to 0.
        patch: The size of the network's patch, or its total stride, in
            pixels: both sides of an image read at the framing ``"native"``
            are multiples of it. If not set, the network reads only its
            own square, and has no framing ``"native"``.
        interpolate: Whether the network is told to interpolate its
            position embeddings to an input that is not its square, as
            CLIP and SigLIP are; DINOv2 always does, and a convolutional
            network has none.
        mid_width: Width of the middle hidden stage when it differs from
            ``width`` (such as Zoobot's ConvNeXt stage); ``None`` when
            equal.
    """

    width: int
    network: str = "AutoModel"
    output: str = "pooler_output"
    resample: str = "bicubic"
    side: int = 224
    shortest_edge: int | None = None
    zoom: float | None = None
    mean: tuple[float, float, float] = (0.0, 0.0, 0.0)
    std: tuple[float, float, float] = (1.0, 1.0, 1.0)
    requires: tuple[str, ...] = ()
    fill: tuple[float, float, float] | None = None
    patch: int | None = None
    interpolate: bool = False
    mid_width: int | None = None

    def embedding_width(self, layer: str) -> int:
        """The network's embedding width for ``layer``."""
        mid = self.mid_width or self.width
        if layer == "mid":
            return mid
        if layer == "concat_mid_last":
            return mid + self.width
        return self.width

    def span(self, n: int, short: int) -> tuple[float, float]:
        """The span of an axis that becomes the ``side`` pixels read.

        Args:
            n: The number of pixels along the axis.
            short: The number along the image's shorter axis.

        Returns:
            A tuple (start, stop), in pixels.
        """
        if self.shortest_edge is not None:
            # transformers' get_resize_output_image_size and center_crop.
            resized = (
                self.shortest_edge
                if n == short
                else int(self.shortest_edge * n / short)
            )
            top = (resized - self.side) // 2
            return top * n / resized, (top + self.side) * n / resized
        if self.zoom is not None:
            half = short / self.zoom / 2
            return n / 2 - half, n / 2 + half
        return 0.0, float(n)

    def axis(
        self, n: int, short: int, long: int, framing: str
    ) -> tuple[float, float, int]:
        """How one axis of an image is resampled, at a framing.

        Args:
            n: The number of pixels along the axis.
            short: The number along the image's shorter axis.
            long: The number along its longer axis.
            framing: One of :data:`_FRAMINGS`.

        Returns:
            A tuple (start, stop, n_out): the span of the axis that is
            read, in pixels, and the number of pixels it becomes.
        """
        if framing == "crop":
            return *self.span(n, short), self.side
        if framing == "pad":
            # The longer side becomes the square's; the shorter keeps the
            # aspect ratio, rounded to the nearest pixel.
            return 0.0, float(n), max(1, round(self.side * n / long))
        # "native": the shorter side becomes the square's, unless that
        # makes the longer one more than _NATIVE_LONGEST squares, and each
        # side the nearest multiple of the patch.
        patch = self.patch or 1  # Fit checks that the network has one.
        scale = min(self.side / short, _NATIVE_LONGEST * self.side / long)
        return 0.0, float(n), max(1, round(n * scale / patch)) * patch

    def pixels(self, images: Any, framing: str = "crop") -> Any:
        """What the network reads of images, on torch's autograd graph.

        The images are resampled on their own device, by a product with
        each axis's sparse weights; on Apple's MPS, which has no sparse
        product, on the CPU, and the gradient follows them there and back.

        Args:
            images: Images of one size, a float torch tensor of shape (n,
                height, width) or (n, height, width, 3), with 8-bit values
                (0 to 255).
            framing: One of :data:`_FRAMINGS`.

        Returns:
            The pixels, a tensor of shape (n, 3, side, side), or (n, 3,
            rows, columns) at the framing ``"native"``, of the type and on
            the device of ``images``. A pixel of the padding is a constant,
            which no gradient reaches.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        device = images.device
        if device.type == "mps":
            images = images.cpu()
        grey = images.ndim == 3
        if grey:
            images = images[..., None]
        n, height, width, channels = images.shape
        short, long = sorted((height, width))
        spans = [
            self.axis(axis, short, long, framing) for axis in (height, width)
        ]
        rows, columns = (
            _sparse_resampling(axis, *span, self.resample, images.dtype).to(
                images.device
            )
            for axis, span in zip((height, width), spans, strict=True)
        )
        n_rows, n_columns = (span[2] for span in spans)
        # Pillow resamples each row, then each column, and clips each pass
        # to the 8-bit range, which the overshoot of the bicubic kernel
        # leaves. Each pass is (n_out, axis) @ (axis, the rest).
        across = torch.sparse.mm(columns, images.permute(2, 0, 1, 3).flatten(1))
        across = across.clamp(0, 255).unflatten(1, (n, height, channels))
        resized = torch.sparse.mm(rows, across.permute(2, 1, 0, 3).flatten(1))
        resized = resized.clamp(0, 255).unflatten(1, (n, n_columns, channels))
        # (rows, n, columns, channels) -> (n, channels, rows, columns).
        resized = resized.permute(1, 3, 0, 2)
        resized = resized.to(device)
        if grey:
            resized = resized.expand(-1, 3, -1, -1)
        mean, std = (
            _arrays.constant(np.array(values)[:, None, None], resized)
            for values in (self.mean, self.std)
        )
        pixels = (resized / 255 - mean) / std
        if framing != "pad":
            return pixels
        fill = np.subtract(self.fill or self.mean, self.mean) / self.std
        fill = _arrays.constant(fill[:, None, None], pixels)
        wide, tall = self.side - n_columns, self.side - n_rows
        # Symmetric, the odd pixel at the end: (left, right, top, bottom).
        margins = (wide // 2, wide - wide // 2, tall // 2, tall - tall // 2)
        return torch.nn.functional.pad(pixels - fill, margins) + fill


# The normalization of DINOv2's and of CLIP's processors.
_IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
_OPENAI = (
    (0.48145466, 0.4578275, 0.40821073),
    (0.26862954, 0.26130258, 0.27577711),
)

# The version of Pretrained's preprocessing, in its cache identity, so
# that a cache filed before a change to it is not read: bump it with
# every change to what the networks read of an image.
_PREPROCESSING = 2

# The ways Pretrained frames an image in its network's input.
_FRAMINGS = ("crop", "pad", "native")

_NATIVE_LONGEST = 4
"""At the framing ``"native"``, the most squares that an image's longer
side spans; a longer image is resized to fit."""

# The ways Pretrained sets the bounds of the stretch.
_STRETCHES = ("item", "context")

# The ways Pretrained reads an image's bands: as RGB, or each band alone.
_BANDS = ("auto", "rgb", "each")

# The layers Pretrained can extract from a vision network.
_LAYERS = ("last", "mid", "concat_mid_last")

# The statistics of each band that Pretrained can append, and those it
# appends by default under each stretch.
_STATISTICS = ("low", "high", "mean", "std", "clipped")
_APPENDED = {"item": ("low", "high"), "context": ("mean", "std", "clipped")}

# What a stretch removes that Statistics does not keep, by ``stretch``.
_BESIDE_STATISTICS = {"item": ("low", "high"), "context": ("clipped",)}

# The default stretch of an image that is not 8-bit: the percentiles of each
# band that map to 0 and 1, and the softening of the asinh that follows.
_PERCENTILES, _SOFTENING = (1.0, 99.0), 20.0


class Pretrained(_pretrained.PretrainedEncoder):
    r"""The embedding of each image, from a frozen vision network.

    ``model`` picks one of the networks of ``recipes``, each pinned to a
    commit on the Hugging Face Hub with its preprocessing (resizing,
    cropping, normalization): ``"clip-vit-base-patch16"`` (the default),
    ``"dinov2-with-registers-small"``, ``"dinov2-large"``,
    ``"siglip2-base-patch16-224"`` and ``"zoobot-encoder-convnext_nano"``.
    The embedding is the class token for DINOv2, the attention-pooled
    tokens for SigLIP 2, the projected class token for CLIP and the pooled
    features of the last stage for Zoobot, a network trained on galaxy
    images. Zoobot reads, at the framing ``"crop"``, the central square of
    an image, of 1/1.2 of its shorter side, at 224 by 224 pixels with
    values in [0, 1]. By default (``layer="last"``), the network returns its
    final embedding; ``"mid"`` reads the middle block, and
    ``"concat_mid_last"`` joins both.
    :doc:`/guide/encoders` lists the networks and gives the evidence behind
    the choice.

    The preprocessing runs in torch, in float64: the image is resampled
    with the filter of the network's processor, with Pillow's weights,
    without rounding to 8 bits in between.

    ``framing`` sets how an image fills the network's input, a square of
    224 by 224 pixels. ``"crop"``, the default, is the network's own
    preprocessing above, which cuts the edges of an image that is not
    square. ``"pad"`` keeps the whole image: its longer side is resized to
    224 pixels, its shorter side keeps the aspect ratio, and the square is
    padded evenly on both sides of the shorter one with the network's mean
    colour, which normalizes to 0; Zoobot, which does not normalize, is
    padded with mid-grey, 0.5.
    ``"native"`` keeps the aspect ratio and every pixel without padding:
    the shorter side is resized to 224 pixels, or less if the longer side
    would then span more than four squares (896 pixels), and each side to
    the nearest multiple of the network's patch (14 pixels for DINOv2, 16
    for SigLIP 2 and CLIP, the total stride of 32 for Zoobot). The network
    then reads that size, with its position embeddings interpolated, so
    that an image of one shape is a pass of its own.

    The networks read RGB. ``bands`` sets how an image's bands reach
    them. At ``"auto"``, the default, an image of 3 bands is read as RGB,
    and an image of any other number, such as a cutout of 4 or 5 bands of
    fluxes, has each band embedded alone, as a grey image, which the
    network reads as RGB of that band repeated: its embeddings are joined
    in band order, ``n_bands`` times the network's width, named
    ``band0_0`` onwards. A grey image, of one band, is so read as RGB of
    its band, as it always was. ``transform`` warns, once per call, of
    images that have neither one nor three bands. ``"each"`` embeds every
    band alone, 3 included;
    ``"rgb"`` reads only images of 3 bands. lazy never chooses which bands
    are red, green and blue: that is the order of the image's bands.
    Every image of a column must give one number of columns: of one band
    or of 3 read as RGB, or of the number of bands of the first image that
    ``fit`` gets.

    The network reads 8-bit values. A file, a Pillow image or a ``uint8`` array
    is read as such: a file or a Pillow image as RGB, and an array of four
    channels as RGBA, whose alpha is dropped. An array of another type, or a
    file of one band of more than 8 bits, such as an image of fluxes, is
    stretched first, band by band: with :math:`a` and :math:`b` the band's
    bounds and :math:`s` the softening (``stretch_softening``, 20 by
    default), its values :math:`v` map to :math:`\operatorname{asinh}(s x) /
    \operatorname{asinh}(s)`, with :math:`x = (v - a) / (b - a)`, clipped to
    [0, 1], then to 0 to 255. ``stretch`` sets the bounds, at the
    percentiles ``stretch_percentiles`` (the 1st and the 99th by default):

    - ``"item"``, the default: the percentiles of the image's own band.
      The stretch keeps the image's contrast but removes its brightness
      and the ratios between its bands, its colour.
    - ``"context"``: the percentiles of all the pixels of the band in the
      images that ``fit`` gets that are not 8-bit, the same for every
      image. Brightness and colour then compare across images, up to the
      clip at the high bound, which saturates the brightest pixels, such
      as the cores of compact sources. ``fit`` holds those pixels in
      memory, and every image that is not 8-bit must have their number of
      bands.

    What the stretch removes is appended as columns after the embedding:
    statistics of each band of the image as it is read, before the
    stretch, one column per band (a grey image's band repeated as RGB's
    three), named by the statistic and the band, such as ``mean0``. A
    :class:`~lazy.Tabularizer` that reduces them with the embedding may
    keep little of them (#669); one that gives the column a block of
    statistics takes them into the block, as ``append`` says.
    ``append`` names them, from ``"low"`` and ``"high"``, the bounds of the
    stretch; ``"mean"`` and ``"std"``, the mean and the standard deviation
    of the band's pixels; and ``"clipped"``, the fraction of the band's
    flux above the low bound that lies above the high bound, which the
    stretch saturates. By default, ``"item"`` appends ``("low", "high")``,
    which keep the image's brightness and colour, and ``"context"``
    appends ``("mean", "std", "clipped")``, which keep what the clip
    removes. An 8-bit image, which is not stretched, has the bounds 0 and
    255, and so nothing clipped.

    A gradient passes every network: ``forward`` gives the embeddings of images
    of one size on torch's autograd graph, without the cache, so that an
    attribution reaches each pixel. It reaches the values of an image that
    is stretched through the stretch, which ``forward`` computes; at
    ``"context"``, the fitted bounds are constants, which get no gradient,
    and so does the fraction clipped, through the flux above the bounds. A
    band embedded alone has its own gradient: it reaches only its own
    embedding and statistics. Under ``"crop"``, the pixels cut away get no
    gradient, but for an image stretched at ``"item"``, whose bounds come
    from every pixel, or one with a mean, a standard deviation or a fraction
    clipped appended; the padding of ``"pad"`` is not of the image, and gets
    none.

    Attributes:
        model: The network; ``"clip-vit-base-patch16"`` by default.
        layer: The network stage extracted: ``"last"`` (the default),
            ``"mid"`` for the middle block, or ``"concat_mid_last"`` to join
            both.
        framing: How an image fills the network's input: ``"crop"`` (the
            default), ``"pad"`` or ``"native"``; it changes the
            embeddings, and is part of the cache's key.
        bands: How an image's bands reach the network: ``"auto"`` (the
            default), ``"rgb"`` or ``"each"``, as above; part of the
            cache's key.
        stretch: The bounds of the stretch of an image that is not 8-bit:
            ``"item"`` (the default) or ``"context"``.
        append: The statistics of each band appended to the embedding, a
            tuple of ``"low"``, ``"high"``, ``"mean"``, ``"std"`` and
            ``"clipped"``, in order; ``None`` (the default) for those of
            ``stretch``. The cache holds every statistic with the network's
            embedding, so a change of ``append`` reads the cache all the
            same. In a :class:`~lazy.Tabularizer` that gives the column a
            block of statistics, ``None`` keeps in the embedding none of
            them: what the block's statistics lack joins the block, the
            bounds ``"low"`` and ``"high"`` at ``"item"`` and
            ``"clipped"`` at ``"context"``, named ``stretch_low0``,
            ``stretch_high0``, ``stretch_clipped0`` and so on.
        stretch_percentiles: The percentiles of a band that the stretch
            maps to 0 and 1; ``(1, 99)`` by default.
        stretch_softening: The softening :math:`s` of the asinh; 20 by
            default. A smaller one is closer to linear.
        device: ``"auto"``, or a torch device such as ``"cpu"``.
        batch_size: The most images in one forward pass.
        cache: Whether, or where, to file the embeddings on disk; see
            :class:`~lazy.encoders.BaseEncoder`.
        bounds_: At ``stretch="context"``, the low and the high of each
            band, shape (2, n_bands); ``None`` at ``"item"``, or when no
            image that ``fit`` got is not 8-bit.
        clipped_: At ``stretch="context"``, the fraction of each band's
            flux above the low bound that lies above the high bound, over
            the images that ``fit`` got that are not 8-bit, shape
            (n_bands,): what the stretch saturates. ``None`` when
            ``bounds_`` is.
        stretched_: Whether the first image that ``fit`` got is not 8-bit,
            so that ``forward`` stretches the images it takes.
        n_bands_: The number of bands of the first image that ``fit`` got
            that is not missing, as read; ``None`` if every one was. The
            columns are those of RGB before ``fit``.
    """

    modality = "image"
    package = "transformers"
    gradient_kind = "differentiable"
    # The cache holds every statistic; append picks some (_output_columns).
    _AFTER_CACHE: ClassVar[tuple[str, ...]] = ("append",)
    # Left out of the key at the values they had before they existed, so
    # that the caches filed then are still read.
    _KEYED_UNLESS: ClassVar[dict[str, Any]] = {
        "framing": "crop",
        "bands": "auto",
        "stretch_percentiles": _PERCENTILES,
        "stretch_softening": _SOFTENING,
        "layer": "last",
    }
    # Each processor's settings, from its preprocessor_config.json at the
    # pinned commit. CLIP's omits the scale, whose default is 1 / 255.
    recipes = {
        "dinov2-with-registers-small": _Recipe(
            384,
            shortest_edge=256,
            mean=_IMAGENET[0],
            std=_IMAGENET[1],
            patch=14,
        ),
        "dinov2-large": _Recipe(
            1024,
            shortest_edge=256,
            mean=_IMAGENET[0],
            std=_IMAGENET[1],
            patch=14,
        ),
        "siglip2-base-patch16-224": _Recipe(
            768,
            "SiglipVisionModel",
            resample="bilinear",
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
            patch=16,
            interpolate=True,
        ),
        "clip-vit-base-patch16": _Recipe(
            512,
            "CLIPVisionModelWithProjection",
            "image_embeds",
            shortest_edge=224,
            mean=_OPENAI[0],
            std=_OPENAI[1],
            patch=16,
            interpolate=True,
        ),
        # Zoobot's preprocessing at test time, from galaxy-datasets'
        # minimal_view_config: no normalization, which its config.json,
        # copied from ImageNet's ConvNeXt, would wrongly apply. Its
        # padding is mid-grey; its patch is the ConvNeXt's total stride.
        "zoobot-encoder-convnext_nano": _Recipe(
            640,
            resample="bilinear",
            zoom=1.2,
            requires=("timm",),
            fill=(0.5, 0.5, 0.5),
            patch=32,
            mid_width=320,
        ),
    }

    def __init__(  # noqa: D107 - arguments documented on the class.
        self,
        *,
        model: str = "clip-vit-base-patch16",
        framing: str = "crop",
        bands: str = "auto",
        stretch: str = "item",
        append: tuple[str, ...] | None = None,
        stretch_percentiles: tuple[float, float] = _PERCENTILES,
        stretch_softening: float = _SOFTENING,
        layer: str = "last",
        device: str = "auto",
        batch_size: int = 64,
        cache: bool | str | os.PathLike[str] = True,
    ) -> None:
        self.model = model
        self.framing = framing
        self.bands = bands
        self.stretch = stretch
        self.append = append
        self.stretch_percentiles = stretch_percentiles
        self.stretch_softening = stretch_softening
        self.layer = layer
        self.device = device
        self.batch_size = batch_size
        self.cache = cache

    def _load(self, path: os.PathLike[str], device: str) -> Any:
        """The network, on ``device``.

        Raises:
            ImportError: If torchvision, which transformers' image networks
                import, was built for another torch than the one installed;
                transformers reports this only as a network it could not
                import.
        """
        import transformers  # noqa: PLC0415 - an optional, heavy extra.

        try:
            network = getattr(transformers, self._recipe().network)
            # A checkpoint of two towers holds the text tower's weights too.
            loaded = _pretrained.load_quietly(network, path)
        except (ImportError, RuntimeError) as error:
            mismatch = _torchvision_mismatch()
            if mismatch is None:
                raise
            raise ImportError(mismatch) from error
        return loaded.to(device)

    def fit(self, X: Any, y: Any = None) -> Pretrained:  # noqa: GS030 - scikit-learn's X, y.
        """Checks the parameters, and fits the stretch at ``"context"``.

        Args:
            X: One column of images; see the class docstring. At
                ``stretch="context"`` every image is read.
            y: Ignored; scikit-learn passes it.

        Returns:
            The encoder itself.

        Raises:
            TypeError: If ``X`` is not a column of items.
            ValueError: If ``framing`` is not one of ``"crop"``, ``"pad"``
                and ``"native"``, or is ``"native"`` for a network that
                reads only its own square; if ``bands`` is not one of
                ``"auto"``, ``"rgb"`` and ``"each"``, or is ``"rgb"`` and
                the first image has another number of bands than 3; if
                ``layer`` is not one of ``"last"``, ``"mid"`` and
                ``"concat_mid_last"``; if ``stretch`` is not ``"item"`` or
                ``"context"``; if ``append`` names another statistic, or one
                twice; if ``stretch_percentiles`` are not two percentiles in
                increasing order, or
                ``stretch_softening`` is not positive; if ``batch_size``,
                ``cache``
                or ``device`` is not valid; if ``X`` has more than one
                column; or if an image is not valid, or, at
                ``"context"``, two images that are not 8-bit differ in
                their number of bands.
            UnknownNameError: If ``model`` is not one of ``recipes``.
            ImportError: If the extra of ``model`` is not installed.
            RuntimeError: If ``device`` names an accelerator that is not
                there.
        """
        self._check_options()
        self._check_stretch()
        # Before the base's fit, which marks the encoder fitted.
        items = (
            item
            for item in _base._as_items(X)  # noqa: SLF001 - the encoders' reading.
            if not _base._is_missing(item)  # noqa: SLF001 - as above.
        )
        first = next(items, None)
        n_bands, stretched = None, False
        if first is not None:
            pixels, stretched = _native(first)
            n_bands = _n_bands(pixels)
            del pixels  # Not held while the context's images are read.
            self._layout(n_bands)  # Refuses what bands="rgb" cannot read.
        bounds = clipped = None
        if self.stretch == "context" and first is not None:
            bounds, clipped = _context_bounds(
                [first, *items], tuple(self.stretch_percentiles)
            )
        # The width depends on it, which the base's fit sets.
        self.n_bands_ = n_bands
        super().fit(X, y)
        self.stretched_ = stretched
        self.bounds_ = bounds
        self.clipped_ = clipped
        return self

    def _check_options(self) -> None:
        """Checks framing, band, layer and stretch option names."""
        for name, value, choices in (
            ("framing", self.framing, _FRAMINGS),
            ("bands", self.bands, _BANDS),
            ("layer", self.layer, _LAYERS),
            ("stretch", self.stretch, _STRETCHES),
        ):
            _base.one_of(name, value, choices)
        if self.framing == "native" and self._recipe().patch is None:
            raise ValueError(
                "framing='native' needs a network that reads an image of any"
                f" size, and {self.model!r} does not; use framing='pad' to"
                " keep the whole image"
            )

    def _check_stretch(self) -> None:
        """Checks ``append``, ``stretch_percentiles`` and the softening."""
        if isinstance(self.append, str):
            raise ValueError(
                "append takes a tuple of statistics, such as ('mean',):"
                f" append={self.append!r}"
            )
        appended = self._appended()
        if any(name not in _STATISTICS for name in appended) or len(
            set(appended)
        ) < len(appended):
            raise ValueError(
                "append takes each of"
                f" {', '.join(map(repr, _STATISTICS))} at most once:"
                f" append={self.append!r}"
            )
        try:
            percentiles = np.asarray(self.stretch_percentiles, dtype=float)
            softening = float(self.stretch_softening)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "stretch_percentiles takes two numbers and stretch_softening"
                f" one: stretch_percentiles={self.stretch_percentiles!r},"
                f" stretch_softening={self.stretch_softening!r}"
            ) from error
        if (
            percentiles.shape != (2,)
            or not 0 <= percentiles[0] < percentiles[1] <= 100
        ):
            raise ValueError(
                "stretch_percentiles takes two percentiles from 0 to 100,"
                " in increasing order:"
                f" stretch_percentiles={self.stretch_percentiles!r}"
            )
        if not (np.isfinite(softening) and softening > 0):
            raise ValueError(
                "stretch_softening must be positive and finite:"
                f" stretch_softening={self.stretch_softening!r}"
            )

    def _layout(self, n_bands: int | None) -> tuple[int, int]:
        """How an image of ``n_bands`` bands is embedded, under ``bands``.

        An image of 3 bands is read as RGB, unless ``bands="each"``; any
        other has each band embedded alone, as a grey image, which the
        network reads as RGB of that band repeated. A grey image, of one
        band, is therefore embedded as RGB of its band, as its
        statistics are.

        Args:
            n_bands: The number of bands of an image as it is read; ``None``
                for no image, which is read as RGB.

        Returns:
            A tuple (n_embeddings, n_columns): the number of the network's
            embeddings joined in the image's, and of the columns of each
            appended statistic, one per band; 1 and 3 for an image read as
            RGB or a grey one.

        Raises:
            ValueError: If ``bands="rgb"`` and ``n_bands`` is not 3.
        """
        if n_bands is None:
            return 1, 3
        if self.bands == "rgb" and n_bands != 3:
            raise ValueError(
                "bands='rgb' reads an image of 3 bands as RGB; got an image"
                f" of {n_bands}. Use bands='auto' or bands='each' to embed"
                " each band alone, as a grey image, or give 3-band images,"
                " choosing which bands are red, green and blue"
            )
        if n_bands == 1 or (n_bands == 3 and self.bands != "each"):
            return 1, 3
        return n_bands, n_bands

    def _fitted_bands(self) -> int | None:
        """``n_bands_``; ``None``, which reads as RGB, before ``fit``.

        A pickle from before ``n_bands_`` existed has ``None`` too.
        """
        return getattr(self, "n_bands_", None)

    def _same_layout(self, n_bands: int) -> bool:
        """Whether an image of ``n_bands`` bands is embedded as fit's were."""
        try:
            return self._layout(n_bands) == self._layout(self._fitted_bands())
        except ValueError:
            return False

    def _check_bands(self, n_bands: int) -> None:
        """Refuses images that are not embedded as fit's first one was.

        Raises:
            ValueError: If an image of ``n_bands`` bands gives another
                number of columns.
        """
        if not self._same_layout(n_bands):
            self._layout(n_bands)  # Says why, at bands="rgb".
            raise ValueError(
                f"Pretrained(bands={self.bands!r}) was fitted on images of"
                f" {self._fitted_bands()} bands, and an image of {n_bands}"
                " gives other columns: give a column images of one number"
                " of bands"
            )

    def _width(self) -> int:
        """The network's width per embedding, and the appended columns."""
        n_embeddings, n_columns = self._layout(self._fitted_bands())
        layer_width = self._recipe().embedding_width(self.layer)
        return n_embeddings * layer_width + n_columns * len(self._appended())

    def _cached_width(self) -> int:
        """The network's width per embedding, and every statistic's columns."""
        n_embeddings, n_columns = self._layout(self._fitted_bands())
        layer_width = self._recipe().embedding_width(self.layer)
        return n_embeddings * layer_width + n_columns * len(_STATISTICS)

    def _output_columns(self) -> list[int]:
        """The network's columns, then those of the appended statistics.

        A cached row is the network's embeddings, then each statistic of
        ``_STATISTICS`` for each band.

        Returns:
            :meth:`_width` positions in a cached row.
        """
        n_embeddings, n_columns = self._layout(self._fitted_bands())
        layer_width = self._recipe().embedding_width(self.layer)
        width = n_embeddings * layer_width
        columns = list(range(width))
        for name in self._appended():
            start = width + n_columns * _STATISTICS.index(name)
            columns.extend(range(start, start + n_columns))
        return columns

    def _names(self) -> list[str] | None:
        """The network's columns, then the appended columns.

        The network's are numbered, ``0`` onwards, or, for an image whose
        bands are embedded alone, ``band0_0`` onwards: the band, then the
        column of its embedding.
        """
        n_embeddings, n_columns = self._layout(self._fitted_bands())
        appended = self._appended()
        if n_embeddings == 1 and not appended:
            return None
        layer_width = self._recipe().embedding_width(self.layer)
        if n_embeddings == 1:
            names = [str(i) for i in range(layer_width)]
        else:
            names = []
            for band in range(n_embeddings):
                names.extend(f"band{band}_{i}" for i in range(layer_width))
        for name in appended:
            names.extend(f"{name}{band}" for band in range(n_columns))
        return names

    def _beside_statistics(
        self, items: Any
    ) -> tuple[Pretrained, tuple[str, ...]]:
        """The encoder beside a Tabularizer's block of statistics.

        With ``append=None``, it appends what :class:`Statistics` lacks of
        what the stretch removes, and leaves those columns to the block:
        the bounds at ``stretch="item"``, the fraction clipped at
        ``"context"``. An ``append`` given is kept in the embedding.

        Args:
            items: The column's images that the encoder reads; the first
                that is not missing sets the number of bands, as at
                ``fit``.

        Returns:
            A tuple (encoder, moved): itself, and the names in the block of
            the columns that join it, ``stretch_low0`` onwards, one per
            band of each statistic.

        Raises:
            ValueError: If the first image is not valid, or ``bands="rgb"``
                cannot read it.
        """
        if self.append is not None:
            return self, ()
        first = next(
            (
                item
                for item in _base._as_items(items)  # noqa: SLF001 - the encoders' reading.
                if not _base._is_missing(item)  # noqa: SLF001 - as above.
            ),
            None,
        )
        n_bands = None if first is None else _n_bands(_native(first)[0])
        _, n_columns = self._layout(n_bands)
        moved = _BESIDE_STATISTICS[self.stretch]
        bands = itertools.product(moved, range(n_columns))
        names = tuple(f"stretch_{name}{band}" for name, band in bands)
        return self.set_params(append=moved), names

    def _appended(self) -> tuple[str, ...]:
        """The statistics of each band that the embedding ends with."""
        if self.append is None:
            return _APPENDED[self.stretch]
        return tuple(self.append)

    def transform(self, X: Any) -> _typing.FloatArray:  # noqa: GS030 - scikit-learn's X.
        """The embedding of each image, then its appended statistics.

        At ``bands="auto"``, it warns once per call if some images have
        neither one nor three bands.

        Args:
            X: One column of images; see the class docstring.

        Returns:
            The embeddings, shape (n, n_features_out), with a row of NaN
            for each missing image.

        Raises:
            sklearn.exceptions.NotFittedError: If the encoder is not fitted.
            TypeError: If ``X`` is not a column of items.
            ValueError: If ``X`` has more than one column, or an image is
                not valid or is not embedded as the first that ``fit``
                got.
        """
        embeddings = super().transform(X)
        if self.bands == "auto":
            _warn_of_bands(self, X)
        return embeddings

    def _identity_head(self) -> list[str]:
        """The base's, the preprocessing's version, the fitted bounds."""
        head = [*super()._identity_head(), f"preprocessing {_PREPROCESSING}"]
        if self.stretch != "context":
            return head
        bounds = None if self.bounds_ is None else self.bounds_.tolist()
        return [*head, f"bounds {bounds}"]

    def _array(self, item: Any) -> _typing.FloatArray | None:
        """One image as it is read, before any stretch.

        Returns:
            The image (:func:`_raw`); ``None`` if it is 8-bit and the
            first image ``fit`` got is not, or the reverse, since
            ``forward`` reads the images of one kind.
        """
        image, deep = _raw(item)
        return image if deep == self.stretched_ else None

    def _crop(self, shape: tuple[int, ...]) -> _typing.Crop | None:
        """The pixels that the framing ``"crop"`` reads, if not all.

        Args:
            shape: The images' shape, (height, width) or (height, width,
                bands).

        Returns:
            The (start, stop) of the rows and of the columns whose pixels
            any output pixel's resampling weighs; ``None`` at another
            framing, for images that ``stretch="item"`` stretches by the
            percentiles of every pixel, when a statistic of every pixel is
            appended, or when they are every pixel.
        """
        # An unfitted encoder does not know whether its images are stretched.
        stretched = getattr(self, "stretched_", False)
        every_pixel = (stretched and self.stretch == "item") or not set(
            self._appended()
        ) <= {"low", "high"}
        if self.framing != "crop" or every_pixel:
            return None
        recipe = self._recipe()
        height, width = shape[:2]
        short, long = sorted((height, width))
        spans = []
        for n in (height, width):
            start, stop, n_out = recipe.axis(n, short, long, "crop")
            indices, _ = _resampling(n, start, stop, n_out, recipe.resample)
            spans.append((int(indices[1].min()), int(indices[1].max()) + 1))
        if spans == [(0, height), (0, width)]:
            return None
        return spans[0], spans[1]

    def _embed(self, network: Any, items: list[Any]) -> _typing.FloatArray:
        """The embedding of each image, then every statistic of each band.

        Consecutive images of one shape and kind are stretched and
        resampled together, on the network's device (on the CPU for Apple's
        MPS, which has no float64), at most :data:`_STACK_BYTES` of them at
        their full size in float64 (:func:`_stacks`). An 8-bit stack moves
        to the device as ``uint8``, an eighth of the bytes, and becomes
        float64 there. The stretch and the
        resampling take a few times that while they run. The stacks that
        the network reads at one size, all of them but at the framing
        ``"native"``, pass it together, in passes of at most
        ``batch_size`` images (:meth:`_passes`); the base class gives this
        at most ``batch_size`` images.

        Raises:
            ValueError: If an image is embedded otherwise than the first
                that ``fit`` got (:meth:`_check_bands`).
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        recipe = self._recipe()
        device = network.device
        if device.type == "mps":
            device = torch.device("cpu")
        n_embeddings, n_columns = self._layout(self._fitted_bands())
        columns = np.empty((len(items), n_columns * len(_STATISTICS)))
        groups: dict[tuple[int, ...], list[tuple[list[int], Any]]] = {}
        for rows, images, deep in _stacks(items):
            self._check_bands(_n_bands(images[0]))
            on_device = images.to(device).double()
            stretched, bounds = self._stretched(on_device, deep)
            columns[rows] = (
                _band_statistics(on_device, bounds, _STATISTICS, n_columns)
                .cpu()
                .numpy()
            )
            del on_device  # Not held while the stack is resampled.
            # As the network reads them (_embedded): float32.
            grey = _each_band(stretched, n_embeddings)
            read = recipe.pixels(grey, self.framing).float()
            groups.setdefault(tuple(read.shape[1:]), []).append((rows, read))
        layer_width = recipe.embedding_width(self.layer)
        embeddings = np.empty(
            (len(items), n_embeddings * layer_width), dtype=np.float32
        )
        for stacks in groups.values():
            rows = []
            for part, _ in stacks:
                rows.extend(part)
            group = torch.cat([read for _, read in stacks])
            embedded = self._passes(network, group).reshape(len(rows), -1)
            embeddings[rows] = embedded.float().cpu().numpy()
        return np.hstack([embeddings, columns])

    def forward(self, items: Any) -> Any:
        """The embeddings of stacked images, on torch's autograd graph.

        It runs the network on its ``device``, without the cache, in
        passes of at most ``batch_size`` images.

        A band embedded alone reaches only its own embedding and its own
        statistics: each band gets its own gradient.

        Args:
            items: Images of one size, as they are read (:meth:`_array`):
                8-bit values from 0 to 255, or, if the first image ``fit``
                got is not 8-bit, values to stretch. A float torch tensor
                of shape (n, height, width) or (n, height, width, bands),
                with the bands of the images ``fit`` got.

        Returns:
            What ``transform`` gives, shape (n, width), of the type and on
            the device of ``items``.

        Raises:
            lazy._steps.BarrierError: If ``items`` has another shape, or
                another number of bands than ``fit``'s images, so that
                ``transform`` would refuse its images.
            ValueError: If, at ``stretch="context"``, the images have
                another number of bands than the bounds.
        """
        n_bands = 1 if items.ndim == 3 else items.shape[-1]
        if items.ndim not in (3, 4) or not self._same_layout(n_bands):
            raise _steps.BarrierError(
                "Pretrained has a forward only for images of one size, of"
                f" {self._fitted_bands()} bands as fit's were; got a tensor of"
                f" shape {tuple(items.shape)}"
            )
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        network, recipe = self._network(), self._recipe()
        appended = self._appended()
        n_embeddings, n_columns = self._layout(n_bands)

        def embedded(part: Any) -> Any:
            stretched, bounds = self._stretched(part, self.stretched_)
            grey = _each_band(stretched, n_embeddings)
            pixels = recipe.pixels(grey, self.framing)
            embeddings = self._passes(network, pixels).reshape(len(part), -1)
            embeddings = embeddings.to(bounds)
            if not appended:
                return embeddings
            columns = _band_statistics(part, bounds, appended, n_columns)
            return torch.cat([embeddings, columns.to(bounds)], dim=1)

        return self._in_passes(items, embedded).to(items)

    def _passes(self, network: Any, pixels: Any) -> Any:
        """The network's embeddings, in passes of at most ``batch_size``.

        Args:
            network: What :meth:`_load` returned.
            pixels: What :meth:`_Recipe.pixels` gives, shape (m, 3, rows,
                columns): one image per item, or one per band of each.

        Returns:
            The embeddings, a tensor of shape (m, width) on the device of
            the network, on the autograd graph of ``pixels``.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        size = _base.positive_integer("batch_size", self.batch_size)
        if len(pixels) <= size:
            return self._embedded(network, pixels)
        return torch.cat(
            [
                self._embedded(network, pixels[start : start + size])
                for start in range(0, len(pixels), size)
            ]
        )

    def _stretched(self, images: Any, deep: bool) -> tuple[Any, Any]:
        """Images on the 8-bit scale, and the bounds of their stretch.

        Args:
            images: Images of one size, a float torch tensor of shape (n,
                height, width) or (n, height, width, bands), as they are
                read.
            deep: Whether they are not 8-bit, and so stretched.

        Returns:
            A tuple (images, bounds): the images from 0 to 255, of the
            shape of ``images``, on their autograd graph; and the low and
            the high of each band, shape (n, 2, n_bands), 0 and 255 for
            8-bit images.

        Raises:
            ValueError: If, at ``stretch="context"``, the images are not
                8-bit and ``fit`` got none such, or they have another
                number of bands.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        bands = images if images.ndim == 4 else images[..., None]
        n, n_bands = len(images), bands.shape[-1]
        if not deep:
            eight_bit = _arrays.constant(np.array([[0.0], [255.0]]), images)
            return images, eight_bit.expand(n, 2, n_bands)
        if self.stretch == "item":
            bounds = _percentiles(
                bands.flatten(1, 2), tuple(self.stretch_percentiles)
            )
        else:
            fitted = self.bounds_
            if fitted is None or fitted.shape[1] != n_bands:
                fitted_bands = 0 if fitted is None else fitted.shape[1]
                raise ValueError(
                    f"stretch='context' has bounds for {fitted_bands} bands,"
                    " from the images that fit got that are not 8-bit; an"
                    f" image that is not 8-bit has {n_bands}"
                )
            bounds = _arrays.constant(fitted, images).expand(n, 2, n_bands)
        low, high = bounds[:, None, None, 0], bounds[:, None, None, 1]
        # A band of one value has no contrast to stretch: it maps to 0.
        span = torch.where(high > low, high - low, 1.0)
        softening = float(self.stretch_softening)
        scaled = torch.asinh(softening * (bands - low) / span)
        unit = (scaled / np.arcsinh(softening)).clamp(0.0, 1.0)
        return (unit * 255).reshape(images.shape), bounds

    def _embedded(self, network: Any, pixels: Any) -> Any:
        """The embeddings of what the network reads, on the autograd graph.

        Args:
            network: What :meth:`_load` returned.
            pixels: What :meth:`_Recipe.pixels` gives, shape (n, 3, rows,
                columns).

        Returns:
            The embeddings, a tensor of shape (n, width) on the device of
            the network.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        recipe = self._recipe()
        settings = (
            {"interpolate_pos_encoding": True}
            if self.framing == "native" and recipe.interpolate
            else {}
        )
        if self.layer != "last":
            settings["output_hidden_states"] = True
        result = network(
            pixel_values=pixels.to(network.device, torch.float32), **settings
        )
        if self.layer == "last":
            return getattr(result, recipe.output)
        states = result.hidden_states
        mid = _pool_hidden_layer(network, states[len(states) // 2])
        if self.layer == "mid":
            return mid
        return torch.cat([mid, getattr(result, recipe.output)], dim=1)

    def _read_item(self, item: Any) -> Any:
        """An image as an augmentation takes it: RGB, or a deep band.

        A file or a Pillow image becomes an array; an 8-bit array of four
        channels loses its alpha, as :func:`_native` drops it, so that an
        augmentation that makes it float does not make the alpha a band.
        """
        read = _read(item, _rgb)
        shape = _shape(read)
        if (
            len(shape) == 3
            and shape[2] == 4
            and getattr(read, "dtype", None) == np.uint8
        ):
            return read[:, :, :3]
        return read

    def _item_bytes(self, item: Any) -> bytes:
        """The content of an image: of the file for a path, else its RGB."""
        if isinstance(item, Image.Image):
            item = _rgb(item)
        return _image_bytes(item) or super()._item_bytes(item)


def _pool_hidden_layer(network: Any, state: Any) -> Any:
    """One hidden layer's states pooled as the network's head pools the last."""
    # Dispatch per architecture: ConvNeXt 4D stage maps (Zoobot), CLIP,
    # SigLIP 2, then DINOv2 (or CLS fallback).
    if state.ndim == 4:
        import torch  # noqa: PLC0415 - optional, heavy extra.

        pooled = state.mean(dim=(2, 3))
        return torch.nn.functional.layer_norm(pooled, (pooled.shape[-1],))
    if hasattr(network, "visual_projection") and hasattr(
        network, "vision_model"
    ):
        cls_token = network.vision_model.post_layernorm(state[:, 0, :])
        return network.visual_projection(cls_token)
    if hasattr(network, "head") and hasattr(network, "post_layernorm"):
        return network.head(network.post_layernorm(state))
    if hasattr(network, "layernorm"):
        return network.layernorm(state)[:, 0]
    return state[:, 0]


_INSTALLATION = "https://lazy-tfm.readthedocs.io/en/latest/installation.html"
"""The page that lists the torchvision built for each torch."""


def _torchvision_mismatch() -> str | None:
    """Why torchvision cannot run beside torch, if it is installed and cannot.

    A torchvision built for another torch fails on import, as its C++
    operators, such as ``torchvision::nms``, do not load; transformers
    then reports only that it could not import an image network. It is
    checked only once a network has failed to load.

    Returns:
        The message of the error to raise; ``None`` if torchvision is not
        installed or loads with its operators, so that the failure lies
        elsewhere.
    """
    try:
        version = metadata.version("torchvision")
        torch_version = metadata.version("torch")
    except metadata.PackageNotFoundError:
        return None
    try:
        import torch  # noqa: PLC0415 - an optional, heavy extra.
        import torchvision  # noqa: F401, PLC0415 - imported to test it loads.

        torch.ops.torchvision.nms  # noqa: B018 - raises if it did not load.
    except Exception as error:  # noqa: BLE001 - any failure is the mismatch.
        detail = f"{type(error).__name__}: {error}"
    else:
        return None
    return (
        f"torchvision {version} was built for another torch than torch"
        f" {torch_version}: its C++ operators did not load ({detail}), so"
        " transformers cannot import the image network. Install the"
        f" torchvision built for torch {torch_version}, from the index"
        f" torch came from, as {_INSTALLATION} lists"
    )


def _warn_of_bands(encoder: Pretrained, X: Any) -> None:  # noqa: GS030 - scikit-learn's X.
    """Warns once if images have neither one nor three bands, naming ``bands``.

    Args:
        encoder: The encoder, at ``bands="auto"``.
        X: The column of images it embedded.
    """
    counts = [
        _band_count(item)
        for item in _base._as_items(X)  # noqa: SLF001 - the encoders' reading.
        if not _base._is_missing(item)  # noqa: SLF001 - as above.
    ]
    non_standard = [count for count in counts if count not in (1, 3)]
    if not non_standard:
        return
    other = sorted(set(non_standard))
    n_other = len(non_standard)
    _warnings.warn(
        f"lazy.image.Pretrained reads an image of 3 bands as RGB, and"
        f" {n_other} of the {len(counts)} images that are not missing have"
        f" another number of bands ({', '.join(map(str, other))}): it"
        " embeds each of their bands alone, as a grey image, and joins the"
        " embeddings in band order."
        " Set bands='each' to embed every band alone, 3-band images too,"
        " or bands='rgb' to read only 3-band images, as RGB; either"
        f" choice silences this warning. model={encoder.model!r}",
        _warnings.LazyWarning,
    )


def _band_count(item: Any) -> int:
    """The number of bands of an image as it is read, without its pixels.

    Args:
        item: An image, not missing, that :func:`_native` reads.

    Returns:
        The number of bands of what :func:`_native` gives.
    """
    if isinstance(item, (str, os.PathLike)):
        with Image.open(item) as image:
            return _band_count(image)
    if isinstance(item, Image.Image):
        return 1 if _is_deep(item) else 3
    array = item if hasattr(item, "dtype") else np.asarray(item)
    if array.ndim == 3 and array.shape[2] == 4 and array.dtype == np.uint8:
        return 3  # RGBA, whose alpha is dropped.
    return _n_bands(array)


def _raw(item: Any) -> tuple[_typing.FloatArray, bool]:
    """One image as it is read, before any stretch, and whether it is deep.

    Returns:
        A tuple (pixels, deep): the image as float, shape (height, width)
        or (height, width, bands); and whether it is not 8-bit, so that
        the network reads it stretched.

    Raises:
        ValueError: If an array has neither two nor three axes, no pixel,
            or a value that is not finite.
    """
    pixels, deep = _native(item)
    return pixels.astype(float, copy=False), deep


def _native(item: Any) -> tuple[npt.NDArray[Any], bool]:
    """One image as :func:`_raw` gives it, but an 8-bit one as ``uint8``.

    An array of one band is read as one of two axes, and an 8-bit array
    of four as RGBA, whose alpha is dropped, as Pillow drops a file's.

    Returns:
        A tuple (pixels, deep): the image, shape (height, width) or
        (height, width, bands), as ``uint8`` if it is 8-bit and as
        float64 otherwise; and whether it is not 8-bit.

    Raises:
        ValueError: As :func:`_raw`.
    """
    array = np.asarray(_read(item, _rgb))
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim == 3 and array.shape[2] == 4 and array.dtype == np.uint8:
        array = array[:, :, :3]  # RGBA: the alpha goes, as Pillow drops it.
    if array.ndim not in (2, 3):
        raise ValueError(
            "an image for a pretrained network has the shape (height,"
            f" width) or (height, width, bands); got {array.shape}"
        )
    _check_layout(array)  # Refuses (bands, height, width).
    deep = array.dtype != np.uint8
    _finite(array)
    return array.astype(float) if deep else array, deep


def _context_bounds(
    items: list[Any], percentiles: tuple[float, ...]
) -> tuple[_typing.FloatArray, _typing.FloatArray] | tuple[None, None]:
    """The bounds of ``stretch="context"``, from the context's images.

    Args:
        items: The images, none missing.
        percentiles: The low and the high percentile, from 0 to 100.

    Returns:
        A tuple (bounds, clipped): the percentiles of all the pixels of
        each band of the images that are not 8-bit, shape (2, n_bands);
        and the fraction of each band's flux above the low bound that lies
        above the high bound, shape (n_bands,). ``(None, None)`` if every
        image is 8-bit.

    Raises:
        ValueError: If an image is not valid, or two that are not 8-bit
            differ in their number of bands.
    """
    pixels = []
    for item in items:
        image, deep = _native(item)  # A deep image is float64 already.
        if deep:
            pixels.append(image.reshape(image.shape[0] * image.shape[1], -1))
    if not pixels:
        return None, None
    counts = sorted({one.shape[1] for one in pixels})
    if len(counts) > 1:
        raise ValueError(
            "stretch='context' needs the images that are not 8-bit to"
            f" have one number of bands; got {counts}"
        )
    pooled = np.concatenate(pixels)
    pixels.clear()  # One copy of the pixels at a time.
    bounds = np.percentile(pooled, percentiles, axis=0, overwrite_input=True)
    # Band by band, so that at most two of a band's copies are held on top.
    clipped = np.array(
        [
            _clipped(pooled[:, band], bounds[0, band], bounds[1, band], axis=0)
            for band in range(pooled.shape[1])
        ]
    )
    return bounds, clipped


def _clipped(pixels: Any, low: Any, high: Any, axis: int) -> Any:
    """The fraction of the flux above ``low`` that lies above ``high``.

    Args:
        pixels: Values of one or more bands, a numpy array or a torch
            tensor.
        low: The low bound, broadcastable to ``pixels``.
        high: The high bound, at least ``low``, broadcastable likewise.
        axis: The axis of ``pixels`` to sum over.

    Returns:
        The fraction, from 0 to 1, with ``axis`` summed away; 0 where no
        flux lies above ``low``, so none above ``high``. On the autograd
        graph of a tensor.
    """
    xp = array_api_compat.array_namespace(pixels)
    above_low, above_high = (
        xp.sum(xp.clip(pixels - bound, min=0.0), axis=axis)
        for bound in (low, high)
    )
    whole = xp.where(above_low > 0, above_low, xp.ones_like(above_low))
    return above_high / whole


def _band_statistics(
    images: Any, bounds: Any, statistics: tuple[str, ...], n_columns: int
) -> Any:
    """The appended statistics of each band of images, before the stretch.

    Args:
        images: Images of one size, as they are read, a float torch tensor
            of shape (n, height, width) or (n, height, width, n_bands).
        bounds: The low and the high of each band, shape (n, 2, n_bands),
            from :meth:`Pretrained._stretched`.
        statistics: Names from ``_STATISTICS``.
        n_columns: The columns of each statistic: ``n_bands``, or 3 for a
            grey image, whose band is repeated as RGB.

    Returns:
        The columns, shape (n, n_columns * len(statistics)): each
        statistic of each band in turn; on the autograd graph of
        ``images`` and ``bounds``.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    bands = images if images.ndim == 4 else images[..., None]
    pixels = bands.flatten(1, 2)  # (n, height * width, n_bands)

    def statistic(name: str) -> Any:
        if name == "low":
            return bounds[:, 0]
        if name == "high":
            return bounds[:, 1]
        if name == "mean":
            return pixels.mean(1)
        if name == "std":
            # Of the values scaled by a power of 2 at least the band's
            # largest magnitude, so that no square overflows; the scaling
            # is exact, and the scale is a constant of the gradient. It is
            # found on the CPU, a few numbers per image, so that it needs
            # no frexp on the device. torch's std, unlike a root of the
            # variance, gives a band of one value a gradient of 0, not NaN.
            largest = pixels.detach().abs().amax(1, keepdim=True).cpu()
            power = torch.ldexp(torch.ones_like(largest), largest.frexp()[1])
            scale = power.to(pixels)
            return (pixels / scale).std(1, correction=0) * scale[:, 0]
        return _clipped(pixels, bounds[:, None, 0], bounds[:, None, 1], axis=1)

    columns = [
        statistic(name).expand(len(images), n_columns) for name in statistics
    ]
    return torch.stack(columns, dim=1).flatten(1)


def _n_bands(pixels: Any) -> int:
    """The number of bands of one image as read, an array or a tensor."""
    return 1 if pixels.ndim == 2 else int(pixels.shape[2])


def _each_band(images: Any, n_embeddings: int) -> Any:
    """Images as the network reads them: whole, or each band alone.

    Args:
        images: Images of one size, a torch tensor of shape (n, height,
            width) or (n, height, width, n_bands).
        n_embeddings: How many embeddings an image gives
            (:meth:`Pretrained._layout`).

    Returns:
        ``images`` if an image gives one embedding; else its bands as grey
        images, shape (n * n_bands, height, width), each image's bands in
        turn.
    """
    if n_embeddings == 1:
        return images
    return images.permute(0, 3, 1, 2).flatten(0, 1)


_STACK_BYTES = 2**28
"""The most bytes of full-size float64 images that ``Pretrained`` stretches
and resamples together. While it stacks deep images, the host holds about
twice that: the images as read, and the stack. It stacks 8-bit images as
``uint8``, which take an eighth of the bytes."""


def _stacks(items: list[Any]) -> Iterator[tuple[list[int], Any, bool]]:
    """Consecutive images of one shape and kind, stacked.

    Args:
        items: Images, none of them missing.

    Yields:
        Tuples (rows, images, deep): the positions of the images in
        ``items``; the images as they are read (:func:`_native`), a torch
        tensor of shape (n, height, width) or (n, height, width, bands) on
        the CPU, ``uint8`` for 8-bit images and float64 otherwise, of at most
        :data:`_STACK_BYTES` in float64 but for one image; and whether they
        are not 8-bit.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    rows: list[int] = []
    images: list[npt.NDArray[Any]] = []
    kind: tuple[tuple[int, ...], bool] = ((), False)
    for row, item in enumerate(items):
        image, deep = _native(item)
        # In float64 bytes, which the stack takes on the device.
        full = (len(images) + 1) * image.size * np.dtype(float).itemsize
        full = full > _STACK_BYTES
        if images and ((image.shape, deep) != kind or full):
            yield rows, torch.from_numpy(np.stack(images)), kind[1]
            rows, images = [], []
        kind = image.shape, deep
        rows.append(row)
        images.append(image)
    if images:
        yield rows, torch.from_numpy(np.stack(images)), kind[1]


def _percentiles(values: Any, percentiles: tuple[float, ...]) -> Any:
    """Percentiles along the second axis, as numpy's linear method gives.

    Each by the two order statistics it lies between, which
    ``torch.kthvalue`` finds without a sort; ``torch.quantile`` would
    refuse a large input.

    Args:
        values: A float torch tensor of shape (n, m, k).
        percentiles: The percentiles, from 0 to 100.

    Returns:
        The percentiles, shape (n, len(percentiles), k), on the autograd
        graph of ``values``.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    position = np.array(percentiles) / 100 * (values.shape[1] - 1)
    below = np.floor(position).astype(int)
    above = np.minimum(below + 1, values.shape[1] - 1)
    weight = _arrays.constant((position - below)[:, None], values)
    low, high = (
        torch.stack(
            [values.kthvalue(int(k) + 1, dim=1).values for k in ranks], dim=1
        )
        for ranks in (below, above)
    )
    return low + weight * (high - low)
