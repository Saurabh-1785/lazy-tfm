"""An encoder from any torch module that a user brings.

:class:`Network` wraps a :class:`torch.nn.Module`, such as a network
trained elsewhere, as an encoder of images, series or texts, without a
subclass. It runs the module frozen, in evaluation mode, on the items as
they are read, and gives its output as the embedding. With ``train``, it
first trains its copy of the module on the items and targets that ``fit``
gets, such as with :class:`~lazy.encoders.Supervised`.

Typical usage example:

  encoder = lazy.encoders.Network(cnn)
  pipe = lazy.LazyPipeline([("tabularize", lazy.Tabularizer()), ...])
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import copy
import hashlib
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from lazy import _inputs
from lazy import _steps
from lazy import _typing
from lazy import _warnings
from lazy.encoders import _base
from lazy.models import _device
from lazy.models import _differentiable


class Network(_base.BaseEncoder):
    """The output of a user's torch module on each item, frozen.

    ``fit`` copies the module to ``device`` and runs it on the first item,
    which sets the width of the embedding; the module the caller passed is
    not changed. By default the copy is not trained: an item's embedding
    does not depend on the items that ``fit`` got.

    With ``train``, ``fit`` then trains the copy, and freezes it after.
    ``train`` is called as ``train(network, items, y, random_state)``:

    - ``network``: a torch module, in training mode, that maps a batch to
      its embeddings, of shape (n, width), as ``transform`` would give
      them but on the autograd graph. A batch is a float torch tensor of
      n images or series of one shape, as read, on any device; or a list
      of n texts. Its parameters are the copy's, which collect gradients.
      Its ``width`` is the embedding's.
      Only the parameters that collect gradients in ``module`` collect
      them here, so a part of the module that the caller froze, such as
      a pretrained backbone, stays as it is.
    - ``items``: the items that ``fit`` got that are not missing and, if
      ``fit`` got targets, have a finite target, as they are read: arrays
      of float64, or strings.
    - ``y``: their targets, a float64 array of shape (len(items),); or
      ``None`` if ``fit`` got none, for a trainer that needs none.
    - ``random_state``: this encoder's ``random_state``.

    ``train`` changes the copy's weights in place, and returns nothing.
    :class:`~lazy.encoders.Supervised` is one such trainer. In a
    :class:`~lazy.encoders.Tabularizer`, ``fit`` gets the targets of the
    context, so the context's embeddings come from a network trained on
    those same rows: they fit the context better than a query's do.

    An item is read by its ``modality``:

    - ``"image"``: an array of shape (height, width) or (height, width,
      bands), with any number of bands, such as a cutout of five bands of
      fluxes; or a file or a Pillow image, read as its array. The values
      are as read: no stretch, no resizing, and 8-bit values from 0 to
      255.
    - ``"time"``: an array of shape (length,) or (length, channels).
    - ``"spectrum"``: an array of shape (length,) or (length, channels).
    - ``"text"``: a string.

    A value of a series that is not finite, ``NaN`` or infinite, is a gap.
    With ``missing="interpolate"``, the default, the module reads the
    series with each gap filled linearly between the nearest finite values
    before and after it, in the same channel, and an end that is a gap
    holds the nearest finite value: the series as :func:`numpy.interp`
    gives it at each position. With ``missing="refuse"``, a gap is an
    error. A series with no finite value at all is a missing item, which
    gets a row of ``NaN``; so, at ``"interpolate"``, is a series of which
    one channel has no finite value, such as a light curve with no
    observation in one passband, since nothing in that channel fills it:
    ``fit`` and its training skip it, and ``transform`` warns once per call
    of how many it found. An image must have finite pixels, whatever
    ``missing`` says: a fill along one axis would depend on the image's
    orientation.

    ``preprocess`` maps a batch of items to the module's input. For an
    image or a series, it takes a float torch tensor of the items' shape
    with a first axis of n items, in the module's float type and on its
    device. By default an image becomes channels first, (n, bands, height,
    width), a grey image one band, and a series is passed as it is. A
    text has no default: ``preprocess`` takes the list of strings, and
    returns what the module takes, such as a tokenizer's tensors, which
    are moved to the module's device. The module is called with the
    result: with a dict as keywords, with a tuple as positional
    arguments, and with anything else as its one argument.

    ``output`` maps the module's output to the embeddings, a tensor of
    shape (n, ...) whose later axes are flattened, such as
    ``lambda out: out.pooler_output``. By default the output is that
    tensor.

    Items of one shape pass the module together, at most ``batch_size``
    of them. The module runs outside any autocast that the caller opened,
    at its own precision.

    A gradient reaches the items of an image or a series, as attribution
    needs, when ``preprocess``, the module and ``output`` are written in
    torch: ``fit`` checks that the gradient reaches the first item.
    Otherwise, and for texts, the encoder is a barrier to gradients
    (``gradient_kind``). The gradient pass fills a series' gaps as
    ``transform`` does: a filled value is a fixed linear function of the
    finite values beside it, so its gradient goes to them, and a gap has
    none.

    The cache keys an embedding by the module's class, a digest of its
    weights and buffers, after any training, and the qualified names of
    ``preprocess`` and ``output``. A module trained in ``fit`` has new
    weights at each fit, so its embeddings are read from the cache only
    within that fit's encoder. With a cache, these must be functions
    of a module, not lambdas, local functions or functions of a script,
    whose names may not tell them apart. An edit of a function that
    keeps its name keeps the key, so ``cache`` is off by default; clear
    the cache (:func:`lazy.encoders.clear_embedding_cache`) after such an
    edit.

    Attributes:
        module: The torch module.
        modality: What the module reads: ``"image"`` (the default),
            ``"spectrum"``, ``"time"`` or ``"text"``.
        missing: What a gap in a series becomes: ``"interpolate"`` (the
            default) or ``"refuse"``; part of the cache's key.
        preprocess: What maps a batch of items to the module's input;
            ``None`` for the default of ``modality``.
        output: What maps the module's output to the embeddings; ``None``
            for the output itself.
        device: ``"auto"``, or a torch device such as ``"cpu"``.
        batch_size: The most items in one pass of the module.
        cache: Whether, or where, to file the embeddings on disk; see
            :class:`~lazy.encoders.BaseEncoder`. ``False`` by default.
        train: What trains the copy of the module in ``fit``; ``None``, the
            default, for no training.
        random_state: The seed that ``train`` gets; a
            :class:`~lazy.encoders.Tabularizer` with a seed sets it, if it
            is ``None``.
        module_: The frozen copy of ``module`` on ``device``, trained if
            ``train`` is given.
        differentiable_: Whether a gradient reaches the items.
    """

    pads_items: ClassVar[str] = ""
    # The device changes an embedding only by rounding. The module and the
    # functions are keyed by _unkeyed_parameter, by digest and by name. The
    # seed changes only the trained weights, which the digest keys.
    _UNKEYED: ClassVar[tuple[str, ...]] = (
        *_base.BASE_PARAMS,
        "device",
        "random_state",
    )
    # A cache filed before missing existed holds series without gaps, which
    # "interpolate" reads as they were read then.
    _KEYED_UNLESS: ClassVar[dict[str, Any]] = {"missing": "interpolate"}

    def __init__(
        self,
        module: Any = None,
        *,
        modality: str = "image",
        missing: str = "interpolate",
        preprocess: Callable[[Any], Any] | None = None,
        output: Callable[[Any], Any] | None = None,
        device: str = "auto",
        batch_size: int = 64,
        cache: bool | str | Any = False,
        train: Callable[..., None] | None = None,
        random_state: int | None = None,
    ) -> None:
        self.module = module
        # An instance chooses its modality, which other encoders fix.
        self.modality = modality  # type: ignore[misc]
        self.missing = missing
        self.preprocess = preprocess
        self.output = output
        self.device = device
        self.batch_size = batch_size
        self.cache = cache
        self.train = train
        self.random_state = random_state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle, one from before ``missing`` too.

        Such a pickle gets ``missing="interpolate"``, the default, which
        reads a series without gaps as it read it.

        Args:
            state: The pickled ``__dict__``.
        """
        state.setdefault("missing", "interpolate")
        super().__setstate__(state)

    @property
    def gradient_kind(self) -> str:  # type: ignore[override]  # By fit.
        """``"differentiable"`` if a gradient reaches the items."""
        differentiable = getattr(self, "differentiable_", True)
        return "differentiable" if differentiable else "barrier"

    @property
    def barrier_reason(self) -> str:  # type: ignore[override]  # By fit.
        """Why no gradient reaches the items."""
        if self.modality == "text":
            return "a Network of texts reads strings, which have no gradient"
        return (
            "no gradient reaches the items through this Network's"
            " preprocess, module and output; write them in torch"
        )

    @property
    def precision(self) -> type[np.floating[Any]]:  # type: ignore[override]  # By module.
        """The float type of the module's weights, float64 before ``fit``.

        bfloat16, which numpy lacks, reads as float16, whose rounding is
        finer.
        """
        dtype = str(getattr(self, "dtype_", "torch.float64"))
        if dtype in ("torch.float16", "torch.bfloat16"):
            return np.float16
        return np.float32 if dtype == "torch.float32" else np.float64

    def __sklearn_clone__(self) -> Network:
        """An unfitted copy that shares the module, which ``fit`` copies."""
        params = self.get_params(deep=False)
        module = params.pop("module")
        clone = type(self)(module, **copy.deepcopy(params))
        # As scikit-learn's clone: set_output's and routing's settings.
        for name in ("_sklearn_output_config", "_metadata_request"):
            if name in self.__dict__:
                setattr(clone, name, copy.deepcopy(self.__dict__[name]))
        return clone

    # -- scikit-learn's interface --------------------------------------------

    def fit(self, X: Any, y: Any = None) -> Network:  # noqa: GS030 - scikit-learn's X, y.
        """Copies the module to ``device``, and runs it on the first item.

        Args:
            X: One column of items; see the class docstring. One at least
                is not missing.
            y: The targets, one for each item, or ``None``; ``train`` gets
                them, and without ``train`` they are ignored.

        Returns:
            The encoder itself.

        Raises:
            TypeError: If ``module`` is not a torch module, ``preprocess``,
                ``output`` or ``train`` is not callable, or ``X`` is not a
                column of items.
            ValueError: If ``modality`` is not one of
                :data:`~lazy.encoders.MODALITIES`; if it is ``"text"`` and
                ``preprocess`` is ``None``; if ``missing`` is not
                ``"interpolate"`` or ``"refuse"``; if every item is
                missing; if the first item cannot be read; if the module's
                output is not a tensor of one row per item; if ``train`` is
                given with another number of targets than items, or with
                fewer than two items that are not missing and have a finite
                target; or if ``device``, ``batch_size`` or ``cache`` is not
                valid.
            RuntimeError: If ``device`` names an accelerator that is not
                there.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        if not isinstance(self.module, torch.nn.Module):
            raise TypeError(
                "module must be a torch.nn.Module; got"
                f" {type(self.module).__name__}"
            )
        if self.modality not in _base.MODALITIES:
            raise ValueError(
                "modality must be one of"
                f" {', '.join(map(repr, _base.MODALITIES))}:"
                f" modality={self.modality!r}"
            )
        if self.missing not in _MISSING:
            raise ValueError(
                f"missing must be one of {', '.join(map(repr, _MISSING))}:"
                f" missing={self.missing!r}"
            )
        if self.modality == "text" and self.preprocess is None:
            raise ValueError(
                "a Network of texts needs preprocess, which maps a list of"
                " strings to the module's input, such as a tokenizer's"
            )
        for name, value in (
            ("preprocess", self.preprocess),
            ("output", self.output),
            ("train", self.train),
        ):
            if value is not None and not callable(value):
                raise TypeError(f"{name} must be callable or None")
        device = _device.resolve_device(self.device)
        first = next(
            (
                item
                for item in _base._as_items(X)  # noqa: SLF001 - the encoders' reading.
                if not self._skipped(item)
            ),
            None,
        )
        if first is None:
            raise ValueError(
                "a Network sets its width from the first item that is not"
                " missing, and every item that fit got is missing, or, at"
                " missing='interpolate', is a series with a channel of no"
                " finite value"
            )
        module = _copy_module(self.module).to(device).eval()
        # The weights that the caller froze stay frozen in training.
        self._learnable = [value.requires_grad for value in module.parameters()]
        _differentiable.frozen(module)
        self.module_, self.device_ = module, torch.device(device)
        self.dtype_ = next(
            (
                value.dtype
                for value in (*module.parameters(), *module.buffers())
                if value.is_floating_point()
            ),
            torch.float32,
        )
        self.digest_: str | None = None  # Taken when the cache needs it.
        with torch.enable_grad():
            if self.modality == "text":
                probe = self._embedded([self._text(first)])
                differentiable = False
            else:
                items = torch.from_numpy(self._read(first)[None])
                items.requires_grad_(True)
                probe = self._embedded(items)
                differentiable = bool(probe.requires_grad)
        self.width_ = int(probe.shape[1])
        self.differentiable_ = differentiable
        if self.train is not None:
            self._train(self.train, X, y)
        super().fit(X, y)
        return self

    def forward(self, items: Any) -> Any:
        """The embeddings of stacked items, on torch's autograd graph.

        It runs the module without the cache, in passes of at most
        ``batch_size`` items.

        Args:
            items: Images or series of one shape, as they are read
                (:meth:`_array`), a float torch tensor of shape (n, ...);
                ``NaN`` in a series marks a gap, which is filled as
                ``transform`` fills it.

        Returns:
            What ``transform`` gives, shape (n, width), of the type and on
            the device of ``items``.

        Raises:
            lazy._steps.BarrierError: If no gradient reaches the items.
        """
        if self.gradient_kind == "barrier":
            raise _steps.BarrierError(self.barrier_reason)
        return self._in_passes(items, self._embedded).to(items)

    def _train(self, train: Callable[..., None], X: Any, y: Any) -> None:  # noqa: GS030 - scikit-learn's X, y.
        """Trains the copy of the module with ``train``, then freezes it.

        Args:
            train: The trainer.
            X: The column of items that ``fit`` got.
            y: Their targets, or ``None``.

        Raises:
            ValueError: If ``y`` is not one target for each item, or fewer
                than two items are not missing and have a finite target.
        """
        items = list(_base._as_items(X))  # noqa: SLF001 - the encoders' reading.
        kept = np.array([not self._skipped(item) for item in items])
        targets: Any
        if y is None:
            targets = None
        elif _inputs.are_classes(y):
            values = _inputs.class_values(y)
            if len(values) != len(items):
                raise ValueError(
                    f"a Network with train got {len(values)} targets for"
                    f" {len(items)} items"
                )
            if isinstance(values, pd.Categorical):
                kept &= values.codes >= 0
            else:
                kept &= ~pd.isna(np.asarray(values, dtype=object))
            targets = values
        else:
            targets = _inputs.as_target(y)
            if len(targets) != len(items):
                raise ValueError(
                    f"a Network with train got {len(targets)} targets for"
                    f" {len(items)} items"
                )
            kept &= np.isfinite(targets)
        rows = np.flatnonzero(kept)
        if len(rows) < 2:
            raise ValueError(
                "a Network with train needs two items at least that are not"
                f" missing and have a finite target; got {len(rows)}"
            )
        read = self._text if self.modality == "text" else self._filled
        with self._trainable() as network:
            train(
                network,
                [read(items[row]) for row in rows],
                None if targets is None else targets[rows],
                self.random_state,
            )

    @contextlib.contextmanager
    def _trainable(self) -> Iterator[Any]:
        """The fitted copy of the module, to train within the block.

        Yields:
            A torch module whose parameters are the copy's, in training
            mode, that maps a batch to its embeddings on the autograd
            graph; see the class docstring. The parameters that do not
            collect gradients in ``module`` do not collect them here
            either. After the block, the copy is frozen and in evaluation
            mode.
        """
        with _differentiable.training(self.module_, self._learnable):
            yield _Trainable(self)

    # -- the per-encoder interface -------------------------------------------

    def _width(self) -> int:
        """The width of the module's output on the first item."""
        return self.width_

    def transform(self, X: Any) -> _typing.FloatArray:  # noqa: GS030 - scikit-learn's X.
        """The embedding of each item; a row of ``NaN`` for a missing one.

        At ``missing="interpolate"``, a series with a channel of no finite
        value is missing too, and it warns once of how many there are.

        Args:
            X: One column of items; see the class docstring.

        Returns:
            The embeddings, shape (n, width).

        Raises:
            sklearn.exceptions.NotFittedError: If the encoder is not fitted.
            TypeError: If ``X`` is not a column of items.
            ValueError: If ``X`` has more than one column, or an item
                cannot be read.
        """
        items = list(_base._as_items(X))  # noqa: SLF001 - the encoders' reading.
        unobserved = [
            not _base._is_missing(item) and self._unobserved(item)  # noqa: SLF001 - as above.
            for item in items
        ]
        n_unobserved = sum(unobserved)
        if n_unobserved:
            items = [
                None if skip else item
                for item, skip in zip(items, unobserved, strict=True)
            ]
            _warnings.warn(
                f"a Network gives a row of NaN to {n_unobserved} of"
                f" {len(items)} series that have a channel with no finite"
                " value, as missing items: nothing in such a channel fills"
                " its gaps. Pass missing='refuse' to raise an error at"
                " them instead",
                _warnings.LazyWarning,
            )
        return super().transform(items)

    def _skipped(self, item: Any) -> bool:
        """Whether ``fit`` passes over an item: missing, or unobserved."""
        return _base._is_missing(item) or self._unobserved(item)  # noqa: SLF001 - the encoders' reading.

    def _unobserved(self, item: Any) -> bool:
        """Whether a series, at ``"interpolate"``, has a channel of no value.

        Such a series is missing: nothing in that channel fills its gaps.
        An item that cannot be read is left to :meth:`_read` to refuse.
        """
        if self.modality not in ("time", "spectrum") or (
            self.missing != "interpolate"
        ):
            return False
        try:
            array = np.asarray(self._read_item(item), dtype=float)
        except (TypeError, ValueError):
            return False
        return array.ndim == 2 and not np.isfinite(array).any(axis=0).all()

    def _encode(self, items: list[Any]) -> _typing.FloatArray:
        """The embeddings of a batch, items of one shape passing together."""
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        with torch.inference_mode():
            if self.modality == "text":
                texts = [self._text(item) for item in items]
                return self._embedded(texts).double().cpu().numpy()
            embeddings = np.empty((len(items), self.width_))
            arrays = [self._read(item) for item in items]
            for rows in by_shape(arrays):
                stack = torch.from_numpy(np.stack([arrays[i] for i in rows]))
                embedded = self._embedded(stack)
                embeddings[rows] = embedded.double().cpu().numpy()
        return embeddings

    def _array(self, item: Any) -> _typing.FloatArray | None:
        """One image or series as it is read, ``NaN`` in a gap of a series.

        Returns:
            The array; ``None`` for a text, or an item that is refused.
        """
        if self.modality == "text":
            return None
        try:
            return self._read(item)
        except ValueError:
            return None

    def _read_item(self, item: Any) -> Any:
        """A file or a Pillow image as its array; other items as they are."""
        if self.modality != "image":
            return item
        from lazy import image  # noqa: PLC0415 - lazy.image imports this.

        return image._read(item, image._rgb)  # noqa: SLF001 - one reading of images.

    def _item_bytes(self, item: Any) -> bytes:
        """The content of an image's file or Pillow image, else the base's."""
        if self.modality == "image":
            from lazy import image  # noqa: PLC0415 - lazy.image imports this.

            # As read: a Pillow image's own bytes may leave out its palette.
            if isinstance(item, image.Image.Image):
                item = image._rgb(item)  # noqa: SLF001 - as above.
            content = image._image_bytes(item)  # noqa: SLF001 - as above.
            if content is not None:
                return content
        return super()._item_bytes(item)

    def _unkeyed_parameter(self, value: object) -> Any:
        """The module by its class and digest, a function by its name.

        Raises:
            TypeError: If ``value`` is another object the base refuses, or
                a callable whose name may not identify it: a lambda, a
                function defined in a function or in a script
                (``__main__``), or an object, such as a tokenizer.
        """
        if value is self.module:
            if self.digest_ is None:
                self.digest_ = _digest(self.module_)
            return f"{_qualname(type(value))} {self.digest_}"
        if value is self.train:
            # The digest of the trained weights keys what it did.
            return _qualname(value)
        if callable(value):
            name = _qualname(value)
            # An object, such as a tokenizer, is named by its class alone.
            if (
                "<" in name
                or name.startswith("__main__.")
                or not hasattr(value, "__qualname__")
            ):
                raise TypeError(
                    f"a Network with a cache keys preprocess and output by"
                    f" name, and {name} may not identify its function:"
                    " define a function in a module, or pass cache=False"
                )
            return name
        return super()._unkeyed_parameter(value)

    # -- the module's pass ---------------------------------------------------

    def _read(self, item: Any) -> _typing.FloatArray:
        """An image or a series as a float64 array, ``NaN`` in each gap.

        Raises:
            ValueError: If it has another number of axes or no value; if
                a value is not finite and the item is an image or
                ``missing`` is ``"refuse"``; or if a channel of a series
                has no finite value.
        """
        array = np.asarray(self._read_item(item), dtype=float)
        axes = (2, 3) if self.modality == "image" else (1, 2)
        if array.ndim not in axes or not array.size:
            raise ValueError(
                f"a Network of modality {self.modality!r} reads arrays of"
                f" {' or '.join(map(str, axes))} axes; got the shape"
                f" {array.shape}"
            )
        finite = np.isfinite(array)
        if finite.all():
            return array
        if self.modality == "image":
            raise ValueError(
                "a Network of images reads finite values; fill or drop the"
                " missing pixels first (missing= fills the gaps of series"
                " alone)"
            )
        if self.missing == "refuse":
            raise ValueError(
                "a Network with missing='refuse' reads finite values; fill"
                " or drop the missing ones first, or pass"
                " missing='interpolate' to fill each gap linearly"
            )
        if not finite.any(axis=0).all():
            raise ValueError(
                "a Network fills a gap of a series from the finite values of"
                " its channel, and a channel of this series has none; drop"
                " or fill that channel first"
            )
        return np.where(finite, array, np.nan)

    def _filled(self, item: Any) -> _typing.FloatArray:
        """An image or a series as a finite float64 array, its gaps filled.

        It is what the module reads, which ``train`` gets.

        Raises:
            ValueError: As :meth:`_read`.
        """
        return interpolate_gaps(self._read(item)[None])[0]

    def _text(self, item: Any) -> str:
        """One text, checked to be a string."""
        if not isinstance(item, str):
            raise ValueError(
                f"a Network of texts reads strings; got {type(item).__name__}"
            )
        return item

    def _embedded(self, items: Any) -> Any:
        """The module's output on a batch, on the autograd graph.

        Args:
            items: Images or series of one shape, a float torch tensor of
                shape (n, ...), ``NaN`` in a gap of a series, which is
                filled (:func:`interpolate_gaps`); or a list of n texts.

        Returns:
            The embeddings, a tensor of shape (n, width) on the module's
            device.

        Raises:
            ValueError: If the output is not a tensor of n rows, or of
                another width than ``fit`` found.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        if self.modality == "text":
            assert self.preprocess is not None  # Checked by fit.
            inputs = _to_device(self.preprocess(items), self.device_)
        else:
            if self.modality in ("time", "spectrum"):
                items = interpolate_gaps(items)
            batch = items.to(self.device_, self.dtype_)
            preprocess = self.preprocess or _DEFAULTS[self.modality]
            inputs = preprocess(batch)
        if isinstance(inputs, dict):
            result = self.module_(**inputs)
        elif isinstance(inputs, tuple):
            result = self.module_(*inputs)
        else:
            result = self.module_(inputs)
        if self.output is not None:
            result = self.output(result)
        n = len(items)
        if not isinstance(result, torch.Tensor) or result.ndim < 1:
            raise ValueError(
                "a Network's output must be a tensor of one row per item;"
                f" got {type(result).__name__}: pass output= to pick it"
            )
        if len(result) != n:
            raise ValueError(
                f"a Network's output has {len(result)} rows for {n} items"
            )
        embeddings = result.reshape(n, -1)
        width = getattr(self, "width_", embeddings.shape[1])
        if embeddings.shape[1] != width:
            raise ValueError(
                f"a Network's output has {embeddings.shape[1]} columns, and"
                f" fit found {width}"
            )
        return embeddings


_MISSING = ("interpolate", "refuse")
"""What a Network's ``missing`` can say of a gap in a series."""


def interpolate_gaps(values: Any) -> Any:
    """Series with each gap filled linearly along their first axis.

    A gap's value is ``(1 - w) * a + w * b``, with ``a`` and ``b`` the
    nearest finite values before and after it in its channel and ``w`` its
    share of the way from ``a`` to ``b``; a gap at an end takes the nearest
    finite value. That is :func:`numpy.interp` at each position, to
    rounding. A finite value is kept, exactly.

    Args:
        values: Items of one shape, a float numpy array or torch tensor of
            shape (n, length, ...); ``NaN`` marks a gap.

    Returns:
        ``values`` itself if it has no gap; else the filled items, of its
        shape, type and device, on the autograd graph of the finite values
        alone: a gap's gradient is 0.

    Raises:
        ValueError: If a channel of an item has no finite value, which
            nothing fills.
    """
    is_numpy = isinstance(values, np.ndarray)
    finite = np.isfinite(values) if is_numpy else values.isfinite()
    if finite.all():
        return values
    finite = finite if is_numpy else finite.cpu().numpy()
    if not finite.any(axis=1).all():
        raise ValueError(
            "a Network fills a gap of a series from the finite values of"
            " its channel, and a channel of a series has none; such a"
            " series is a missing item, which transform gives a row of NaN"
        )
    length = finite.shape[1]
    index = np.arange(length).reshape(1, length, *[1] * (finite.ndim - 2))
    index = np.broadcast_to(index, finite.shape)
    before = np.maximum.accumulate(np.where(finite, index, -1), axis=1)
    after = np.minimum.accumulate(
        np.where(finite, index, length)[:, ::-1], axis=1
    )[:, ::-1]
    # At an end, both neighbours are the nearest finite value.
    left = np.where(before < 0, after, before)
    right = np.where(after == length, before, after)
    span = right - left
    weight = np.where(span > 0, (index - left) / np.maximum(span, 1), 0.0)
    # The values at the neighbours of each position, and the weight of the
    # one after it.
    ends: Any
    share: Any = weight
    if is_numpy:
        ends = [np.take_along_axis(values, i, 1) for i in (left, right)]
    else:
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        ends = [
            torch.take_along_dim(
                values,
                torch.from_numpy(np.ascontiguousarray(i)).to(values.device),
                1,
            )
            for i in (left, right)
        ]
        share = torch.from_numpy(weight).to(values)
    return (1 - share) * ends[0] + share * ends[1]


_interpolated = interpolate_gaps


def by_shape(items: list[Any]) -> list[list[int]]:
    """The positions of items, grouped by shape, in order within a group.

    Args:
        items: Arrays, or texts, which all share the shape ``()``.

    Returns:
        One list of positions for each shape, in the order of first sight.
    """
    groups: dict[tuple[int, ...], list[int]] = {}
    for position, item in enumerate(items):
        groups.setdefault(np.shape(item), []).append(position)
    return list(groups.values())


def _Trainable(network: Network) -> Any:  # noqa: N802 - a class, made lazily.
    """A torch module that embeds a batch as ``network`` does, for ``train``.

    Its parameters are those of ``network.module_``. Called on a float
    tensor of items of one shape, or on a list of texts, it gives their
    embeddings, of shape (n, width), on the module's device and on the
    autograd graph.

    Args:
        network: The fitted encoder, whose ``module_`` is to be trained.

    Returns:
        The module.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    class Trainable(torch.nn.Module):
        """The encoder's pass, as a module whose parameters train."""

        def __init__(self) -> None:
            super().__init__()
            self.module = network.module_
            self.width = network.width_

        def forward(self, items: Any) -> Any:
            """The embeddings of a batch, on the autograd graph."""
            return network._embedded(items)  # noqa: SLF001 - the encoder's own pass.

    return Trainable()


def _channels_first(images: Any) -> Any:
    """Images (n, height, width[, bands]) as (n, bands, height, width)."""
    if images.ndim == 3:
        return images[:, None]
    return images.permute(0, 3, 1, 2)


_DEFAULTS: dict[str, Callable[[Any], Any]] = {
    "image": _channels_first,
    "spectrum": lambda series: series,
    "time": lambda series: series,
}


def _to_device(inputs: Any, device: Any) -> Any:
    """Tensors in a dict, tuple or list, or a tensor, moved to ``device``."""
    if isinstance(inputs, dict):
        return {key: _to_device(value, device) for key, value in inputs.items()}
    if isinstance(inputs, (tuple, list)):
        return type(inputs)(_to_device(value, device) for value in inputs)
    return inputs.to(device) if hasattr(inputs, "to") else inputs


def _digest(module: Any) -> str:
    """A digest of a module's weights and buffers, by name, type and value.

    Args:
        module: A torch module.

    Returns:
        The SHA-256 of its state, in hexadecimal.
    """
    import torch  # noqa: PLC0415 - an optional, heavy extra.

    digest = hashlib.sha256()
    for name, value in module.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}:".encode())
        # Its bytes, whatever its type, as numpy has no bfloat16.
        digest.update(memoryview(tensor.view(-1).view(torch.uint8).numpy()))
    return digest.hexdigest()


def _copy_module(module: Any) -> Any:
    """Deep-copies a module, keeping descriptor attributes shared.

    ``staticmethod`` and ``classmethod`` objects cannot be pickled by
    ``copy.deepcopy`` and are immutable, so pre-seeding them in ``memo``
    reuses them by identity while cloning parameters, buffers and nested
    containers.

    Args:
        module: A torch module.

    Returns:
        An independent copy whose parameters and buffers are cloned,
        with any reachable ``staticmethod`` or ``classmethod`` objects
        reused by identity in the local memo dict.
    """
    memo: dict[int, Any] = {}
    seen: set[int] = set()
    stack: list[Any] = [module]
    while stack:
        current = stack.pop()
        cid = id(current)
        if cid in seen:
            continue
        seen.add(cid)
        if isinstance(current, (staticmethod, classmethod)):
            memo[cid] = current
            continue
        # Read __dict__ and __slots__ without triggering __getattr__, and walk
        # containers separately so subclasses with __dict__ (like OrderedDict)
        # still expose their elements.
        try:
            attrs = object.__getattribute__(current, "__dict__")
        except AttributeError:
            attrs = None
        if isinstance(attrs, dict):
            stack.extend(attrs.values())
        for cls in type(current).__mro__:
            slots = cls.__dict__.get("__slots__", ())
            if isinstance(slots, str):
                slots = (slots,)
            for slot in slots:
                if slot in ("__dict__", "__weakref__"):
                    continue
                try:
                    stack.append(object.__getattribute__(current, slot))
                except AttributeError:
                    pass
        if isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, (list, tuple, set, frozenset)):
            stack.extend(current)
    return copy.deepcopy(module, memo)


def _qualname(function: Any) -> str:
    """The module and qualified name of a function or a class."""
    module = getattr(function, "__module__", "")
    name = getattr(function, "__qualname__", type(function).__qualname__)
    return f"{module}.{name}"
