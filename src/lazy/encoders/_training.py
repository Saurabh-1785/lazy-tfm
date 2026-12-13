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

import copy
import dataclasses
import math
import numbers
from typing import Any

import numpy as np

from lazy import _typing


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

    Layers that act differently in training, such as dropout and batch
    normalization, run in training mode, and draw from torch's own
    generator, which ``random_state`` does not seed. On a GPU, some torch
    operations are not deterministic either, so two fits can differ.

    Attributes:
        n_bins: The most bins of the targets; tied targets give fewer.
        epochs: The most passes over the training items.
        learning_rate: AdamW's learning rate.
        weight_decay: AdamW's weight decay.
        batch_size: The most items in one step.
        validation_fraction: The share of the items held out, from 0 to
            below 1.
        patience: The epochs without a lower held-out loss before training
            stops.
    """

    n_bins: int = 64
    epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    validation_fraction: float = 0.2
    patience: int = 10

    def __call__(
        self,
        network: Any,
        items: list[Any],
        y: _typing.FloatArray,
        random_state: int | None,
    ) -> None:
        """Trains ``network`` in place; see the class docstring.

        Args:
            network: The trainable network that
                :class:`~lazy.encoders.Network` passes: a torch module that
                maps a list of items to embeddings, with a ``width``.
            items: The items, as read.
            y: Their targets, a float64 array of shape (len(items),).
            random_state: The seed of the split, the head and the batches.

        Raises:
            ValueError: If a setting is not valid, or the network has no
                floating-point weight to train.
        """
        import torch  # noqa: PLC0415 - an optional, heavy extra.

        self._check()
        rng = np.random.default_rng(random_state)
        labels = _labels(y, self.n_bins)
        n_labels = int(labels.max()) + 1
        order = rng.permutation(len(items))
        n_held = int(round(self.validation_fraction * len(items)))
        if n_held < 1 or len(items) - n_held < 1:
            n_held = 0
        held, fitted = order[:n_held], order[n_held:]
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
        head = torch.nn.Linear(network.width, n_labels)
        with torch.no_grad():
            scale = 1.0 / math.sqrt(network.width)
            head.weight.copy_(
                torch.from_numpy(
                    rng.normal(0.0, scale, (n_labels, network.width))
                )
            )
            head.bias.zero_()
        head.to(weight.device, weight.dtype)
        optimizer = torch.optim.AdamW(
            [*network.parameters(), *head.parameters()],
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        target = torch.from_numpy(labels).to(weight.device)

        def loss_of(rows: Any) -> Any:
            """The mean cross-entropy of one batch, on the graph."""
            embeddings = network([items[row] for row in rows])
            logits = head(embeddings.to(head.weight.dtype))
            return torch.nn.functional.cross_entropy(
                logits, target[torch.as_tensor(rows, device=target.device)]
            )

        best, best_state, waited = math.inf, None, 0
        for _ in range(self.epochs):
            network.train()
            for rows in _batches(
                items, rng.permutation(fitted), self.batch_size
            ):
                optimizer.zero_grad()
                loss_of(rows).backward()
                optimizer.step()
            if not n_held:
                continue
            network.eval()
            with torch.no_grad():
                total = sum(
                    float(loss_of(rows)) * len(rows)
                    for rows in _batches(items, held, self.batch_size)
                )
            loss = total / n_held
            if loss < best:
                best, waited = loss, 0
                best_state = copy.deepcopy(network.state_dict())
            else:
                waited += 1
                if waited >= self.patience:
                    break
        if best_state is not None:
            network.load_state_dict(best_state)

    def _check(self) -> None:
        """Raises unless every setting is valid.

        Raises:
            ValueError: If a count is not a positive integer (``n_bins`` at
                least 2), a rate is not positive and finite, the weight
                decay is negative, or ``validation_fraction`` is not in
                [0, 1).
        """
        for name in ("n_bins", "epochs", "batch_size", "patience"):
            value = getattr(self, name)
            least = 2 if name == "n_bins" else 1
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Integral)
                or value < least
            ):
                raise ValueError(
                    f"Supervised's {name} must be an integer of {least} or"
                    f" more; got {value!r}"
                )
        if not (
            isinstance(self.learning_rate, numbers.Real)
            and math.isfinite(self.learning_rate)
            and self.learning_rate > 0
        ):
            raise ValueError(
                "Supervised's learning_rate must be positive and finite; got"
                f" {self.learning_rate!r}"
            )
        if not (
            isinstance(self.weight_decay, numbers.Real)
            and math.isfinite(self.weight_decay)
            and self.weight_decay >= 0
        ):
            raise ValueError(
                "Supervised's weight_decay must be 0 or more and finite; got"
                f" {self.weight_decay!r}"
            )
        fraction = self.validation_fraction
        if not (isinstance(fraction, numbers.Real) and 0 <= fraction < 1):
            raise ValueError(
                "Supervised's validation_fraction must be in [0, 1); got"
                f" {fraction!r}"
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


def _batches(items: list[Any], rows: Any, batch_size: int) -> list[list[int]]:
    """Rows in batches of one shape, in their given order within a shape.

    Args:
        items: The items, as read.
        rows: The rows to batch, in order.
        batch_size: The most rows in a batch.

    Returns:
        The batches, each a list of rows whose items share a shape (all
        texts share one).
    """
    groups: dict[tuple[int, ...], list[int]] = {}
    for row in rows:
        item = items[row]
        shape = () if isinstance(item, str) else np.shape(item)
        groups.setdefault(shape, []).append(int(row))
    batches = []
    for group in groups.values():
        for start in range(0, len(group), batch_size):
            batches.append(group[start : start + batch_size])
    return batches
