"""A trainer for :class:`~lazy.encoders.Network`: supervised, by a head.

:class:`Supervised` trains a network's module to predict the context's
targets through a temporary linear head, which it then drops, so that the
embeddings hold what predicts the target. The head classifies each target
into one of ``n_bins`` bins of equal count, so it learns a distribution
of the target, as a density model reads it.

Typical usage example:

  encoder = lazy.encoders.Network(cnn, train=lazy.encoders.Supervised())
"""

from __future__ import annotations

from collections.abc import Iterator
import dataclasses
import math
import numbers
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.utils import validation

from lazy import _inputs
from lazy import _typing
from lazy.encoders import _network


@dataclasses.dataclass(frozen=True)
class Supervised:
    """Trains a network on the targets, through a head that it then drops.

    The head is a linear map from the embedding to ``n_bins`` logits. Each
    target is labelled by its bin, between quantiles of the targets, and
    the loss is the cross-entropy of the labels. AdamW updates the
    network's weights and the head's together, in batches of items of one
    shape. ``validation_fraction`` of the items, drawn at random, are held
    out: after each epoch, their loss is computed, and training stops when
    it has not fallen for ``patience`` epochs. The weights of the epoch
    with the lowest held-out loss are kept. With no item held out, every
    epoch runs, and the last weights are kept.

    The items are stacked once, in the module's dtype, and each batch is
    moved to the module's device as it is used.

    Layers that act differently in training, such as dropout and batch
    normalization, run in training mode, and draw from torch's own
    generator, which ``random_state`` does not seed. On a GPU, some torch
    operations are not deterministic either, so two fits can differ.

    Attributes:
        n_bins: The most bins of the targets, 2 or more; tied targets give
            fewer.
        epochs: The most passes over the training items.
        learning_rate: AdamW's learning rate, above 0.
        weight_decay: AdamW's weight decay, 0 or more.
        batch_size: The most items in one step.
        validation_fraction: The share of the items held out, from 0 to
            below 1.
        patience: The epochs without a lower held-out loss before training
            stops.

    Raises:
        TypeError: If a count is not an integer, or a rate or share is not
            a real number.
        ValueError: If a setting is out of its range.
    """

    n_bins: int = 64
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    validation_fraction: float = 0.2
    patience: int = 10

    def __post_init__(self) -> None:
        """Checks the settings; see the class docstring."""
        for name in ("n_bins", "epochs", "batch_size", "patience"):
            validation.check_scalar(
                getattr(self, name),
                name,
                numbers.Integral,
                min_val=2 if name == "n_bins" else 1,
            )
        for name, bounds in (
            ("learning_rate", "neither"),
            ("weight_decay", "left"),
        ):
            validation.check_scalar(
                getattr(self, name),
                name,
                numbers.Real,
                min_val=0.0,
                max_val=math.inf,
                include_boundaries=bounds,
            )
        validation.check_scalar(
            self.validation_fraction,
            "validation_fraction",
            numbers.Real,
            min_val=0.0,
            max_val=1.0,
            include_boundaries="left",
        )

    def __call__(
        self,
        network: Any,
        items: list[Any],
        y: _typing.FloatArray,
        random_state: int | None,
    ) -> None:
        """Trains ``network`` in place, as a Network's ``train``.

        Args:
            network: The trainable network; see
                :class:`~lazy.encoders.Network`.
            items: The items, as read.
            y: Their targets, shape (len(items),); ``None`` is refused.
            random_state: The seed of the split, the head and the order of
                the batches.

        Raises:
            ValueError: If ``y`` is ``None``, or the network has no
                floating-point weight.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        if y is None:
            raise ValueError(
                "Supervised needs the targets: fit(X, y), or a pipeline,"
                " whose Tabularizer passes them"
            )
        weight = next(
            (
                value
                for value in network.parameters()
                if value.is_floating_point()
            ),
            None,
        )
        if weight is None:
            raise ValueError(
                "Supervised trains a module's floating-point weights, and"
                " this module has none"
            )
        rng = np.random.default_rng(random_state)
        if _inputs.are_classes(y):
            encoded = _inputs.encode_classes(y, len(items), warn=False)
            labels = encoded.codes.astype(np.int64)
            n_labels = int(encoded.classes.size)
            held_rows, fit_rows = _stratified_holdout(
                labels, self.validation_fraction, rng
            )
            n_held = len(held_rows)
            held = _Groups(items, labels, held_rows, weight)
            fitted = _Groups(items, labels, fit_rows, weight)
        else:
            labels = _labels(y, self.n_bins)
            n_labels = int(labels.max()) + 1
            order = rng.permutation(len(items))
            n_held = int(round(self.validation_fraction * len(items)))
            if n_held == len(items):
                n_held = 0
            held = _Groups(items, labels, order[:n_held], weight)
            fitted = _Groups(items, labels, order[n_held:], weight)
        head = torch.nn.Linear(network.width, n_labels)
        with torch.no_grad():
            head.weight.copy_(
                torch.from_numpy(
                    rng.normal(
                        0.0,
                        1.0 / math.sqrt(network.width),
                        (n_labels, network.width),
                    )
                )
            )
            head.bias.zero_()
        head.to(weight.device, weight.dtype)
        optimizer = torch.optim.AdamW(
            [*network.parameters(), *head.parameters()],
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        def loss_of(batch: Any, target: Any) -> Any:
            """The mean cross-entropy of one batch, on the graph."""
            logits = head(network(batch).to(weight.dtype))
            return torch.nn.functional.cross_entropy(logits, target)

        best, best_state, waited = math.inf, None, 0
        for _ in range(self.epochs):
            network.train()
            for batch, target in fitted.batches(self.batch_size, rng):
                optimizer.zero_grad()
                loss_of(batch, target).backward()
                optimizer.step()
            if not n_held:
                continue
            network.eval()
            total = torch.zeros((), dtype=weight.dtype, device=weight.device)
            with torch.no_grad():
                for batch, target in held.batches(self.batch_size):
                    total += loss_of(batch, target) * len(target)
            loss = float(total) / n_held
            if loss < best:
                best, waited = loss, 0
                best_state = {
                    key: value.detach().clone()
                    for key, value in network.state_dict().items()
                }
            else:
                waited += 1
                if waited >= self.patience:
                    break
        if best_state is not None:
            network.load_state_dict(best_state)


class _Groups:
    """Some of the items, stacked once by shape, to draw batches from."""

    def __init__(
        self, items: list[Any], labels: Any, rows: Any, weight: Any
    ) -> None:
        """Stacks the items of ``rows``, by shape.

        Args:
            items: The items, as read: float64 arrays, or texts.
            labels: The label of each item, int64, shape (len(items),).
            rows: The positions of the items to hold, an int array.
            weight: A weight of the module: the arrays take its dtype, and
                the labels go to its device.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        picked = [items[row] for row in rows]
        self.groups: list[tuple[Any, Any]] = []
        for positions in _network.by_shape(picked):
            members = [picked[position] for position in positions]
            if isinstance(members[0], str):
                stack: Any = members
            else:
                stack = torch.from_numpy(np.stack(members)).to(weight.dtype)
            target = torch.from_numpy(labels[rows[positions]])
            self.groups.append((stack, target.to(weight.device)))

    def batches(
        self, batch_size: int, rng: np.random.Generator | None = None
    ) -> Iterator[tuple[Any, Any]]:
        """The batches and their labels, shuffled within a shape by ``rng``.

        Args:
            batch_size: The most items in a batch.
            rng: What shuffles the items; ``None`` keeps their order.

        Yields:
            Each batch, a float tensor or a list of texts, and its labels,
            an int64 tensor on the module's device.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        for stack, target in self.groups:
            n = len(target)
            order = np.arange(n) if rng is None else rng.permutation(n)
            for start in range(0, n, batch_size):
                part = torch.from_numpy(order[start : start + batch_size])
                if isinstance(stack, list):
                    batch: Any = [stack[position] for position in part]
                else:
                    batch = stack[part]
                yield batch, target[part.to(target.device)]


def _stratified_holdout(
    labels: npt.NDArray[np.int64],
    fraction: float,
    rng: np.random.Generator,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """Stratified train/validation split keeping every class in fit_rows."""
    n = len(labels)
    n_held = int(round(fraction * n))
    if n_held <= 0 or n_held == n:
        return np.empty(0, dtype=np.intp), rng.permutation(n).astype(np.intp)
    unique = np.unique(labels)
    buckets = [
        rng.permutation(np.flatnonzero(labels == code)).tolist()
        for code in unique
    ]
    eligible = np.array([max(0, len(b) - 1) for b in buckets], dtype=np.intp)
    total_eligible = int(eligible.sum())
    if total_eligible == 0:
        return np.empty(0, dtype=np.intp), rng.permutation(n).astype(np.intp)
    take_total = min(n_held, total_eligible)
    exact = take_total * eligible / total_eligible
    takes = np.floor(exact).astype(np.intp)
    remainder = take_total - int(takes.sum())
    if remainder:
        frac = np.where(takes < eligible, exact - takes, -1.0)
        tie_break = rng.random(len(buckets))
        order = np.lexsort((tie_break, -frac))
        for idx in order[:remainder]:
            takes[idx] += 1
    held: list[int] = []
    fit: list[int] = []
    for bucket, take in zip(buckets, takes, strict=True):
        k = int(take)
        held.extend(bucket[:k])
        fit.extend(bucket[k:])
    return (
        rng.permutation(np.asarray(held, dtype=np.intp)).astype(np.intp),
        rng.permutation(np.asarray(fit, dtype=np.intp)).astype(np.intp),
    )


def _labels(y: _typing.FloatArray, n_bins: int) -> Any:
    """Each target's bin, between quantiles of the targets.

    Args:
        y: The targets, finite, shape (n,).
        n_bins: The most bins.

    Returns:
        The labels, an int64 array of shape (n,), from 0 to the number of
        distinct inner edges.
    """
    inner = np.quantile(y, np.linspace(0.0, 1.0, n_bins + 1)[1:-1])
    return np.searchsorted(np.unique(inner), y, side="right").astype(np.int64)
