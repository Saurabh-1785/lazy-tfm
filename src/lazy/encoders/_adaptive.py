# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A reducer that is trained through the frozen model that follows it.

:class:`AdaptiveReducer` configures the reducer of a
:class:`~lazy.encoders.Tabularizer` that trains weights: a small network
that maps the standardized embeddings and table, at their full width, to
the columns the model reads, by the loss of the frozen model given the
mapped context. It keeps the network only if the network beats the
Tabularizer's default reduction on held-out queries. Unlike the rest of
lazy, it trains weights (the network's, never the model's), so it is
opt-in::

    tab = lazy.Tabularizer({"notes": "text"}, n_columns=8, reducer="mlp")
    model = lazy.make_pipeline(tab, lazy.LazyModel("tabpfn"))
    model.fit(table, y)
    model[0].history_  # The training and validation loss at each step.
    model[0].kept_  # "network", or "default" if it did not beat it.

A scikit-learn step never sees the model after it, so
:meth:`lazy.pipeline.LazyPipeline.fit` trains the reducer, through the
forward of each step between the two (:mod:`lazy._steps`) and the model's
differentiable forward pass. The "Adaptive reducer" page of the
documentation (``docs/guide/adapter.md``) defines the networks and the
loss.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import math
import numbers
from typing import Any

import array_api_compat
import numpy as np
from sklearn import base as sklearn_base
from sklearn.utils import validation

from lazy import _typing
from lazy import grid as grid_lib
from lazy import metrics
from lazy.models import _differentiable as differentiable

__all__ = ["AdaptiveReducer"]

# The spread below which a unit is constant on the context.
_SPREAD = math.sqrt(np.finfo(np.float64).eps)

LABEL = "an adaptive reducer"
"""What the errors of training call the reducer."""

OBJECTIVES = ("auto", "nll", "crps")
"""The values of :attr:`AdaptiveReducer.objective`."""

ARCHITECTURES = ("separate", "shared", "joint", "linear")
"""The values of :attr:`AdaptiveReducer.architecture`."""

WEIGHT_DECAY = 1e-2
"""The weight decay of the ``"mlp"`` network when ``weight_decay=None``."""

FORMER_SETTINGS: dict[str, Any] = {
    "validate_first": 0,
    "validate_every": 1,
    "patience": None,
    "objective": "nll",
    "support_size": None,
    "query_size": None,
}
"""The settings that lazy 0.7.0 lacked, at the values of its training."""

LATER_SETTINGS: dict[str, Any] = {
    "architecture": "separate",
    "weight_decay": None,
}
"""The settings added with the networks of full width, at their defaults."""

MEMBER_SETTINGS: dict[str, Any] = {"members_per_step": None}
"""The setting added with steps through some members, at the value of the
training before it, which ran every member."""


class AdaptiveReducer(sklearn_base.BaseEstimator):
    """The settings of a reducer that trains through the model.

    ``Tabularizer(reducer="mlp")`` is ``Tabularizer(reducer=
    AdaptiveReducer())``, and a torch module given as ``reducer`` is
    ``AdaptiveReducer(network=module)``.

    The context is split once into support rows, training queries and
    validation queries. Each step of Adam lowers the mean loss of the
    training queries under the model given the support rows, both mapped by
    the network: the negative log-likelihood (NLL), or the CRPS for a model
    that predicts quantiles (``objective``). The step with the lowest
    validation loss is the network's best, step 0 included.

    The ``"mlp"`` network competes with the Tabularizer's default
    reduction: each source cut by its own method, as ``reducer="pca"``
    cuts it with the same :class:`~lazy.encoders.Source` settings, but
    that the sources sharing the budget are reduced even where their
    columns fit in it, which ``"pca"`` passes unchanged. The network
    removes no information before it reads it: the default's methods and
    budgets set its width, not its input, which holds every column of every
    source but a table that passes unchanged by ``columns=None``. The
    Tabularizer keeps the network's best step only if its validation loss
    is lower than the default's by more than one standard error of their
    difference over the validation queries, the default fitted again
    without them; otherwise it keeps the default. A module starts as it
    is given, and its best step is kept, as step 0 is the module itself.

    The training is episodic, as a network is trained in mini-batches:
    each step draws its own training queries (``query_size``) and support
    rows (the others, at most ``support_size``) from the rows that are not
    validation queries. The support is held as a constant: the gradient
    reaches the network through the queries alone, so the autograd graph of
    a step holds its queries only, and a model that can encode the support
    once without autograd does. A step's memory is then about a
    prediction's on the same context. The model is
    fitted on, and the validation queries read, the support of the first
    episode.

    Each step runs some of the model's members, drawn at random
    (``members_per_step``), by default one. The step then lowers the loss
    of that member's density, or of those members' ensemble, rather than
    of the model's whole ensemble, which combines every member; a step's
    memory and time grow with its members, not with the ensemble's. The
    validation loss, and so the best step and the comparison with the
    default, read every member.

    A model that ranks each value among the support rows' values of its
    column, as TabPFN v3.5 does, trains through its exact ranks, whose
    gradient is zero: the network learns through the values alone.

    Attributes:
        network: ``"mlp"``, a network of the design ``architecture``
            that reads every source at its full width, or a
            ``torch.nn.Module``. The ``"mlp"`` network reads the
            standardized embeddings, side by side, then the standardized
            columns of the table, ``NaN`` as 0, each source multiplied by
            its factor of ``weights_`` and all by one number, so that a
            column has a variance of 1 on average over the context; and,
            but for ``"separate"``, the mask of the items a row has. It
            gives as many columns as the default reduction does within
            ``n_columns``. A module reads the standardized sources without
            the factors, then the mask, one column per source of items (an
            embedding or a block of statistics), shape (n_rows,
            n_embedding_columns + n_tabular_columns + n_item_sources), and
            gives every column the model reads, at most ``n_columns`` of
            the Tabularizer.
        architecture: The design of the ``"mlp"`` network: ``"separate"``,
            one network per source, each giving the columns that the
            default reduction gives of that source, so that each column
            reads one source; ``"shared"``, an encoder per source, whose
            codes and the mask feed one output layer; ``"joint"``, one
            network over the sources side by side and the mask; or
            ``"linear"``, one linear map of them. Each network has one
            hidden layer, which applies ``tanh``. A module ignores it.
        hidden: The units of each hidden layer of the ``"mlp"`` network:
            of ``"joint"``'s one, and of each source's for ``"separate"``
            and ``"shared"``.
        weight_decay: The decoupled weight decay of AdamW, a number of at
            least 0, which shrinks every weight by ``learning_rate *
            weight_decay`` of itself at each step; ``None`` for 0.01 for
            ``"mlp"`` and 0 for a module, which then trains by Adam as
            given.
        n_steps: The most steps of Adam; 0 keeps the network as it starts.
        learning_rate: Adam's learning rate.
        validate_first: The last of the first steps, which are each
            validated, a non-negative integer: steps 0 through
            ``validate_first`` are, so that a validation loss that is lowest
            at an early step, then rises, is seen. Training does not stop
            before this step.
        validate_every: The steps between two validations after
            ``validate_first``, a positive integer: each later step that is
            a multiple of it is validated. The last step is validated too,
            and only a validated step can be kept.
        patience: The validations in a row without a lower validation loss
            than the network's best after which training stops, at step
            ``validate_first`` at the earliest, a positive integer, or
            ``None`` to run every step. By default, a training whose
            validation loss never falls below step 0's stops at step 20.
        objective: The loss of the queries, a mean over them: ``"nll"``,
            the negative log-likelihood, in nats; ``"crps"``, the
            continuous ranked probability score of the density on the
            model's grid, in the target's units, as
            :func:`lazy.metrics.crps` gives it; or ``"auto"``, the CRPS for
            a model that predicts quantiles and the NLL otherwise. A
            quantile model's density is 0 beyond its tails, so a query
            there has an infinite NLL and would stop the step's update;
            its CRPS is finite everywhere.
        validation_fraction: The share of the context's rows held out as
            validation queries, in (0, 1).
        query_fraction: The share of them used as training queries, in
            (0, 1). The two fractions sum to less than 1; the other rows
            are the support rows.
        support_size: The most support rows of a step, a positive integer,
            or ``None`` for every row that the step's queries leave, as
            the model reads the whole context when it predicts. A backend
            that can encode the support once holds a step's memory near a
            prediction's; another holds the support's autograd graph too,
            which grows with it, the columns and the model's members, so
            set a cap for it on a large context.
        query_size: The training queries of each step, the batch, a
            positive integer, or ``None`` for the number that
            ``query_fraction`` gives, which also caps it. The autograd
            graph of a step grows with it.
        members_per_step: The members of the model's ensemble that each
            training step runs, a positive integer, or ``None`` for every
            member. They are drawn anew at each step, without replacement,
            from the generator of ``random_state``, and combined as the
            model combines its members; a number of at least the model's
            members runs every member. The autograd graph of a step, and
            its time, grow with them.
        block_dropout: The probability that a training step treats an
            item of a row as missing, its embedding and its block of
            statistics together, in [0, 1), so that the network learns to
            map a row that lacks an item; a row that would lose every item
            it has loses none, so a table with one column of items drops
            none. The
            network reads a mask of the items a row has.
        random_state: The seed of the split, of the dropout and of the
            ``"mlp"`` network's initial weights, a non-negative integer, or
            ``None`` for fresh entropy.
    """

    def __init__(
        self,
        network: Any = "mlp",
        *,
        architecture: str = "separate",
        hidden: int = 32,
        weight_decay: float | None = None,
        n_steps: int = 200,
        learning_rate: float = 1e-3,
        validate_first: int = 20,
        validate_every: int = 10,
        patience: int | None = 3,
        objective: str = "auto",
        validation_fraction: float = 0.2,
        query_fraction: float = 0.2,
        support_size: int | None = None,
        query_size: int | None = 256,
        members_per_step: int | None = 1,
        block_dropout: float = 0.1,
        random_state: int | None = 0,
    ) -> None:
        self.network = network
        self.architecture = architecture
        self.hidden = hidden
        self.weight_decay = weight_decay
        self.n_steps = n_steps
        self.learning_rate = learning_rate
        self.validate_first = validate_first
        self.validate_every = validate_every
        self.patience = patience
        self.objective = objective
        self.validation_fraction = validation_fraction
        self.query_fraction = query_fraction
        self.support_size = support_size
        self.query_size = query_size
        self.members_per_step = members_per_step
        self.block_dropout = block_dropout
        self.random_state = random_state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle, one from before some settings were added.

        A setting that the pickle lacks gets the value of its training
        (:data:`FORMER_SETTINGS`): lazy 0.7.0 validated every step, never
        stopped early, trained by the NLL, and made every row that is not
        a validation query a support row or a training query. A pickle
        that lacks ``validate_first`` alone validated step 0, then each
        multiple of ``validate_every``, as ``validate_first=0`` does. A
        pickle from before ``architecture`` gets the defaults of
        :data:`LATER_SETTINGS`: its ``"mlp"`` network, a residual on the
        principal components, no longer trains, so a refit trains the
        default design. A module trains as before, by Adam without decay.
        A pickle from before ``members_per_step`` runs every member at
        each step (:data:`MEMBER_SETTINGS`), as it trained.

        Args:
            state: The pickled ``__dict__``.
        """
        for name, value in {
            **FORMER_SETTINGS,
            **LATER_SETTINGS,
            **MEMBER_SETTINGS,
        }.items():
            state.setdefault(name, value)
        super().__setstate__(state)

    def check(self) -> None:
        """Refuses a setting that is not as the class documents it.

        Raises:
            ValueError: If a setting is out of its range, ``network`` is
                neither ``"mlp"`` nor a module, ``architecture`` is not one
                of ``"separate"``, ``"shared"``, ``"joint"`` or
                ``"linear"``, or ``objective`` is not ``"auto"``,
                ``"nll"`` or ``"crps"``.
            TypeError: If a count is not an integer or a rate not a number.
        """
        if self.objective not in OBJECTIVES:
            raise ValueError(
                f"objective must be one of {OBJECTIVES}:"
                f" objective={self.objective!r}"
            )
        if not (is_module(self.network) or self.network == "mlp"):
            raise ValueError(
                "network must be 'mlp' or a torch.nn.Module:"
                f" network={self.network!r}"
            )
        if self.architecture not in ARCHITECTURES:
            raise ValueError(
                f"architecture must be one of {ARCHITECTURES}:"
                f" architecture={self.architecture!r}"
            )
        for name, low in (
            ("hidden", 1),
            ("n_steps", 0),
            ("validate_first", 0),
            ("validate_every", 1),
        ):
            validation.check_scalar(
                getattr(self, name), name, numbers.Integral, min_val=low
            )
        validation.check_scalar(
            self.learning_rate,
            "learning_rate",
            numbers.Real,
            min_val=0.0,
            include_boundaries="neither",
        )
        if self.weight_decay is not None:
            validation.check_scalar(
                self.weight_decay, "weight_decay", numbers.Real, min_val=0.0
            )
        for name in ("validation_fraction", "query_fraction"):
            validation.check_scalar(
                getattr(self, name),
                name,
                numbers.Real,
                min_val=0.0,
                max_val=1.0,
                include_boundaries="neither",
            )
        for name in (
            "support_size",
            "query_size",
            "patience",
            "members_per_step",
        ):
            if getattr(self, name) is not None:
                validation.check_scalar(
                    getattr(self, name), name, numbers.Integral, min_val=1
                )
        validation.check_scalar(
            self.block_dropout,
            "block_dropout",
            numbers.Real,
            min_val=0.0,
            max_val=1.0,
            include_boundaries="left",
        )
        if self.random_state is not None:
            validation.check_scalar(
                self.random_state, "random_state", numbers.Integral, min_val=0
            )
        if self.validation_fraction + self.query_fraction >= 1:
            raise ValueError(
                "validation_fraction + query_fraction must be below 1, to"
                " leave support rows:"
                f" validation_fraction={self.validation_fraction},"
                f" query_fraction={self.query_fraction}"
            )

    def decay(self) -> float:
        """The weight decay that ``weight_decay`` gives the network."""
        if self.weight_decay is not None:
            return float(self.weight_decay)
        return 0.0 if is_module(self.network) else WEIGHT_DECAY

    def objective_for(self, backend: Any) -> str:
        """The objective that ``"auto"`` resolves to for a backend.

        Args:
            backend: The fitted backend, with ``native_output``.

        Returns:
            ``"nll"`` or ``"crps"``.
        """
        if self.objective != "auto":
            return str(self.objective)
        return "crps" if backend.native_output == "quantiles" else "nll"

    def split(
        self, n_rows: int, rng: np.random.Generator
    ) -> tuple[_typing.IntArray, _typing.IntArray, _typing.IntArray]:
        """The validation queries, and the first episode of training.

        Args:
            n_rows: The rows of the context.
            rng: The generator that draws the split.

        Returns:
            A tuple (support, queries, held_out) of sorted row positions,
            apart from each other: the first episode's support rows and
            training queries, as many as every later episode has, and the
            validation queries.

        Raises:
            ValueError: If a part would have no row.
        """
        n_held = round(self.validation_fraction * n_rows)
        n_queries = round(self.query_fraction * n_rows)
        n_support = n_rows - n_held - n_queries
        if min(n_held, n_queries, n_support) < 1:
            raise ValueError(
                f"X has {n_rows} rows, which validation_fraction and"
                f" query_fraction split into {n_support} support rows,"
                f" {n_queries} training queries and {n_held} validation"
                " queries; each part needs a row"
            )
        if self.query_size is not None:
            n_queries = min(n_queries, self.query_size)
        n_support = n_rows - n_held - n_queries
        if self.support_size is not None:
            n_support = min(n_support, self.support_size)
        order = rng.permutation(n_rows)
        support, queries = _episode(order[n_held:], n_support, n_queries, rng)
        return support, queries, np.sort(order[:n_held])


def is_module(network: object) -> bool:
    """Whether ``network`` is a ``torch.nn.Module``, without importing torch."""
    return any(
        cls.__module__.startswith("torch.") and cls.__name__ == "Module"
        for cls in type(network).__mro__
    )


def residual(
    network: Mapping[str, Any], base: Any, inputs: Any, xp: Any
) -> Any:
    """The former ``"mlp"`` network's columns, ``h + tanh(x A^T + a) B^T + b``.

    A Tabularizer fitted before the networks of full width holds this
    network, a residual on its principal components, and transforms by it.

    Args:
        network: The network's arrays, of the kind of ``base``.
        base: ``h``: the projection of some rows, 0 where an item is
            missing, a numpy array or a torch tensor of shape (n_rows,
            n_columns).
        inputs: ``x``: what the hidden layer reads, of that kind, shape
            (n_rows, n_inputs).
        xp: The array namespace of ``base``.

    Returns:
        The new columns, of the kind and shape of ``base``.
    """
    hidden = xp.tanh(
        inputs @ network["hidden_weight"].T + network["hidden_bias"]
    )
    return base + hidden @ network["output_weight"].T + network["output_bias"]


def _walk(
    architecture: str,
    inputs: Any,
    present: Any,
    starts: Sequence[int],
    shares: Sequence[int],
    layer: Callable[[str, Any, int | None, int | None], Any],
) -> Any:
    """Runs a design of the ``"mlp"`` network, layer by layer.

    Args:
        architecture: One of ``"separate"``, ``"shared"``, ``"joint"`` or
            ``"linear"``.
        inputs: The scaled sources side by side, shape (n_rows, n_inputs).
        present: Which items each row has, as numbers of the kind of
            ``inputs``, shape (n_rows, n_items).
        starts: The first column of each source in ``inputs``, then their
            width, length n_sources + 1.
        shares: For ``"separate"``, the columns that each source gives,
            length n_sources; else one entry, the number of columns.
        layer: Gives a dense layer's output: its arguments are the layer's
            name, its input, its number of outputs (``None`` for a hidden
            layer) and the source whose rows it reads (``None`` for
            every row).

    Returns:
        The columns, shape (n_rows, sum(shares)), each source's together
        for ``"separate"``, in the order of the sources.
    """
    xp = array_api_compat.array_namespace(inputs)
    sources = [
        inputs[:, starts[k] : starts[k + 1]] for k in range(len(starts) - 1)
    ]
    if architecture == "linear":
        both = xp.concat([inputs, present], axis=1)
        return layer("output", both, shares[0], None)
    if architecture == "joint":
        both = xp.concat([inputs, present], axis=1)
        codes = xp.tanh(layer("hidden", both, None, None))
        return layer("output", codes, shares[0], None)
    n_items = present.shape[1]
    if architecture == "shared":
        # Each source's codes, 0 where a row lacks the source.
        codes = [
            xp.tanh(layer(f"hidden{k}", source, None, k))
            * (present[:, k : k + 1] if k < n_items else 1.0)
            for k, source in enumerate(sources)
        ]
        both = xp.concat([*codes, present], axis=1)
        return layer("output", both, shares[0], None)
    return xp.concat(
        [
            layer(
                f"output{k}",
                xp.tanh(layer(f"hidden{k}", source, None, k)),
                share,
                k,
            )
            for k, (source, share) in enumerate(
                zip(sources, shares, strict=True)
            )
            if share
        ],
        axis=1,
    )


def initial(
    architecture: str,
    inputs: _typing.FloatArray,
    absent: _typing.BoolArray,
    starts: Sequence[int],
    shares: Sequence[int],
    hidden: int,
    rng: np.random.Generator,
) -> dict[str, _typing.FloatArray]:
    """The ``"mlp"`` network at step 0, drawn at random, scaled on the context.

    Each layer's weights are drawn from a normal distribution of variance
    ``1 / n_inputs``; then each unit is scaled and shifted so that its
    value before ``tanh`` (or the output) has mean 0 and variance 1 over
    the context's rows, those that have the source for a source's own
    layers. So no unit starts saturated, and every output column starts
    standardized.

    Args:
        architecture: One of ``"separate"``, ``"shared"``, ``"joint"`` or
            ``"linear"``.
        inputs: What the network reads of the context's rows, the scaled
            sources side by side, shape (n_rows, n_inputs).
        absent: Which items each row lacks, shape (n_rows, n_items); a
            source after the items, the table, is never absent.
        starts: As :func:`_walk` takes them.
        shares: Likewise.
        hidden: The units of each hidden layer.
        rng: The generator that draws the weights.

    Returns:
        The network as float64 arrays by name, as :func:`forward` reads
        them.
    """
    present = ~absent
    every = np.ones(len(inputs), dtype=bool)
    network: dict[str, _typing.FloatArray] = {}

    def layer(
        name: str, x: _typing.FloatArray, width: int | None, source: int | None
    ) -> _typing.FloatArray:
        """Draws a dense layer, scaled on a source's rows, and gives its output.

        The rows are those that have the source, or every row if fewer
        than 2 do, or the source is the table or ``None``.
        """
        rows = every
        if (
            source is not None
            and source < present.shape[1]
            and present[:, source].sum() >= 2
        ):
            rows = present[:, source]
        n_out = hidden if width is None else width
        weight = rng.standard_normal((n_out, x.shape[1])) / math.sqrt(
            max(x.shape[1], 1)
        )
        before = x[rows] @ weight.T
        spread = before.std(axis=0)
        # A unit that is constant on the rows keeps its draw.
        spread = np.where(spread > _SPREAD, spread, 1.0)
        network[f"{name}_weight"] = weight / spread[:, None]
        network[f"{name}_bias"] = -before.mean(axis=0) / spread
        return x @ network[f"{name}_weight"].T + network[f"{name}_bias"]

    _walk(
        architecture,
        inputs,
        present.astype(np.float64),
        starts,
        shares,
        layer,
    )
    return network


def forward(
    network: Mapping[str, Any],
    architecture: str,
    inputs: Any,
    absent: Any,
    starts: Sequence[int],
    shares: Sequence[int],
) -> Any:
    """The ``"mlp"`` network's columns, of the kind of ``inputs``.

    For ``"separate"``, a missing item's own columns are what its network
    gives of zeros; the Tabularizer sets them.

    Args:
        network: The network's arrays by name, of the kind of ``inputs``.
        architecture: One of ``"separate"``, ``"shared"``, ``"joint"`` or
            ``"linear"``.
        inputs: The scaled sources side by side, a numpy array or a torch
            tensor, which keeps its gradient, shape (n_rows, n_inputs).
        absent: Which items each row lacks, bool of that kind, shape
            (n_rows, n_items).
        starts: As :func:`_walk` takes them.
        shares: Likewise.

    Returns:
        The columns, as :func:`_walk` gives them.
    """
    xp = array_api_compat.array_namespace(inputs)

    def layer(name: str, x: Any, *_: Any) -> Any:
        """The network's dense layer of that name, applied to ``x``."""
        return x @ network[f"{name}_weight"].T + network[f"{name}_bias"]

    return _walk(
        architecture,
        inputs,
        xp.astype(~absent, inputs.dtype),
        starts,
        shares,
        layer,
    )


def improves(
    losses: _typing.FloatArray | None, floor: _typing.FloatArray
) -> bool:
    """Whether a network's validation losses beat the default's.

    They do if their mean is lower by more than one standard error of the
    mean of the differences, query by query. If a loss is not finite,
    the means are compared alone. With fewer than 2 queries there is no
    standard error, and the default is kept.

    Args:
        losses: The network's loss of each validation query, shape
            (n_queries,), or ``None`` if none was finite.
        floor: The default reduction's, of that shape.

    Returns:
        Whether to keep the network.
    """
    if losses is None or len(losses) < 2:
        return False
    difference = losses - floor
    if not np.isfinite(difference).all():
        return bool(np.mean(losses) < np.mean(floor))
    error = difference.std(ddof=1) / math.sqrt(len(difference))
    return bool(difference.mean() + error < 0)


# The rows of a distribution whose densities are read at once.
_CHUNK = 256


def scored(
    distribution: Any,
    y: _typing.FloatArray,
    objective: str,
    grid: grid_lib.Grid,
) -> _typing.FloatArray:
    """Each row's loss under a model's prediction, as :func:`train` scores it.

    Args:
        distribution: The predicted distribution of each row, as
            ``predict_distribution`` gives it.
        y: Each row's target, shape (n_rows,).
        objective: ``"nll"``, minus the log of the density at the row's
            own target; or ``"crps"``, as :func:`lazy.metrics.crps` gives
            it, of the densities on ``grid``.
        grid: The model's grid, on which the CRPS is computed.

    Returns:
        The losses, shape (n_rows,); an NLL is ``inf`` where the density
        is 0.
    """
    if objective == "crps":
        return metrics.per_object_crps(y, grid, distribution.on_grid(grid))
    density = np.concatenate(
        [
            # Each row's density at every row's target of the chunk.
            np.diagonal(
                distribution[start : start + _CHUNK].pdf(
                    y[start : start + _CHUNK]
                )
            )
            for start in range(0, len(y), _CHUNK)
        ]
    )
    with np.errstate(divide="ignore"):
        return -np.log(density)


def _episode(
    pool: _typing.IntArray,
    n_support: int,
    n_queries: int,
    rng: np.random.Generator,
    askable: _typing.BoolArray | None = None,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """Draws support rows and training queries, apart, from some rows.

    Args:
        pool: The rows to draw from, row positions.
        n_support: The support rows to draw.
        n_queries: The most training queries to draw.
        rng: The generator that draws them.
        askable: Whether each row is preferred as a query, shape
            (n_rows,); the other rows are queries only when too few are
            preferred. ``None`` prefers every row.

    Returns:
        A tuple (support, queries) of sorted row positions of ``pool``.
    """
    order = rng.permutation(pool)
    support, rest = order[:n_support], order[n_support:]
    if askable is not None:
        rest = rest[np.argsort(~askable[rest], kind="stable")]
    return np.sort(support), np.sort(rest[:n_queries])


def train(  # noqa: GS030 - scikit-learn's y.
    reducer: AdaptiveReducer,
    weights: list[Any],
    features: Callable[[bool, _typing.IntArray], Any],
    y: _typing.FloatArray,
    parts: tuple[_typing.IntArray, _typing.IntArray, _typing.IntArray],
    backend: Any,
    snapshot: Callable[[], Any],
    rng: np.random.Generator,
    askable: _typing.BoolArray | None,
    objective: str,
    grid: grid_lib.Grid,
    takes_nan: bool,
    floor: _typing.FloatArray | None = None,
) -> tuple[Any, list[tuple[float, float]], int]:
    """Trains a network's weights by Adam, through a frozen backend.

    Each step draws as many support rows and training queries as ``parts``
    has, from the rows that are not validation queries, and maps them
    alone; then, for the validation loss, the support rows of ``parts``
    and the validation queries, before the training pass holds its graph.
    The support's columns are constants of each pass, inside
    :func:`lazy.models._differentiable.constant_context`, so a backend
    that can encode them once without autograd does. Each step's training
    pass runs ``members_per_step`` of the backend's members, drawn from
    ``rng`` after the step's episode; each validation runs every member. A
    step whose training loss is not finite makes no update. Validation runs
    at every step through ``validate_first``, then at each multiple of
    ``validate_every``, and at the last. Training stops after
    ``patience`` validations in a row without a lower validation loss, at
    step ``validate_first`` at the earliest. The optimizer is AdamW with
    :meth:`AdaptiveReducer.decay`, or Adam if that is 0.

    Args:
        reducer: The settings.
        weights: The torch tensors to train, which require gradients.
        features: Gives some rows' features as the model reads them, a
            torch tensor of shape (n_rows, n_features) on the graph of
            ``weights`` at their current values; its arguments say
            whether to drop items at random, as a training step does, and
            which rows, an int array of positions.
        y: Every row's target, shape (n_rows,).
        parts: What :meth:`AdaptiveReducer.split` gives.
        backend: A backend fitted on the support rows, with a
            differentiable forward pass, whose hooks take ``members`` if
            some of its members run at each step
            (:func:`lazy.models._differentiable.check_member_choice`).
        snapshot: Gives a copy of the network at its current weights.
        rng: The generator that draws the episodes and the members of
            each step.
        askable: Whether each row is preferred as a training query, shape
            (n_rows,), or None for no preference: under the NLL, a row
            whose target is outside the model's buckets has no density
            there, and no gradient.
        objective: ``"nll"`` or ``"crps"``, as
            :meth:`AdaptiveReducer.objective_for` resolves it.
        grid: The model's grid, on which the CRPS is computed.
        takes_nan: Whether the features hold ``NaN`` for a missing item,
            which the model reads; if not, a ``NaN`` is a diverged network,
            as an infinite value is, and stops the training.
        floor: The default reduction's loss of each validation query,
            shape (n_validation,); the network is kept only if it
            :func:`improves` on them. ``None`` keeps the best step.

    Returns:
        A tuple (kept, history, step): the snapshot of the step with the
        lowest finite validation loss, or of step 0 if none is finite, or
        ``None`` if it does not improve on ``floor``; the (training,
        validation) loss of each step run, the training loss that of the
        step's members, the validation loss ``NaN`` where none ran; and
        that step.

    Raises:
        ValueError: If the backend refuses the pass, or torch's inference
            mode is on.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    label = LABEL
    differentiable.refuse_inference_mode(label)
    support, queries, held_out = parts
    pool = np.setdiff1d(np.arange(len(y)), held_out)
    sizes = (len(support), len(queries))
    # A backend fitted on a constant target has no members, and refuses the
    # pass with its own error.
    groups = getattr(backend, "member_groups_", None) or ()
    n_members = sum(group.n_members for group in groups)
    per_step = reducer.members_per_step
    if per_step is not None and per_step >= n_members:
        per_step = None

    def losses(
        columns: Any,
        context: _typing.IntArray,
        rows: _typing.IntArray,
        members: list[int] | None = None,
    ) -> Any:
        """The loss of each of some rows, whose columns follow the context's.

        ``members`` are the indices of the model's members to run, or None
        for every member.
        """
        # The network moves the context's columns at every step; the
        # gradient reaches it through the queries' columns alone.
        n_context = len(context)
        density = differentiable.density(
            backend,
            label,
            columns[n_context:],
            columns[:n_context].detach(),
            y[context],
            context_moves=True,
            members=members,
        )
        if objective == "crps":
            return density.crps(y[rows], grid)
        return -density.log_prob(y[rows])

    def diverged(columns: Any) -> bool:
        """Whether some features hold a value that the model cannot read."""
        bad = columns.isinf() if takes_nan else ~columns.isfinite()
        return bool(bad.any())

    decay = reducer.decay()
    optimizer = (
        torch.optim.AdamW(weights, lr=reducer.learning_rate, weight_decay=decay)
        if decay
        else torch.optim.Adam(weights, lr=reducer.learning_rate)
    )
    kept, best, best_step = snapshot(), math.inf, 0
    # The kept step's loss of each validation query.
    kept_losses = None
    # The validations since the kept step's.
    waited = 0
    history = []
    checking = np.concatenate([support, held_out])
    # Inside torch.no_grad() too, which would build no graph.
    with torch.enable_grad(), differentiable.constant_context():
        for step in range(reducer.n_steps + 1):
            episode = _episode(pool, *sizes, rng, askable)
            members = (
                None
                if per_step is None
                else sorted(
                    rng.choice(n_members, per_step, replace=False).tolist()
                )
            )
            columns = features(True, np.concatenate(episode))
            if diverged(columns):
                break
            held = math.nan
            validated = (
                step <= reducer.validate_first
                or step % reducer.validate_every == 0
                or step == reducer.n_steps
            )
            if validated:
                with torch.no_grad():
                    checked = features(False, checking)
                    if diverged(checked):
                        break
                    held_losses = losses(checked, support, held_out)
                    held = float(held_losses.mean())
            value = losses(columns, *episode, members).mean()
            history.append((float(value.detach()), held))
            if held < best:
                kept, best, best_step, waited = snapshot(), held, step, 0
                kept_losses = held_losses.numpy()
            elif validated and step:
                # Step 0 is kept whether or not its loss is finite.
                waited += 1
            if (
                reducer.patience is not None
                and waited >= reducer.patience
                and step >= reducer.validate_first
            ):
                break
            if step < reducer.n_steps and bool(value.isfinite()):
                optimizer.zero_grad()
                value.backward()
                optimizer.step()
    if floor is not None and not improves(kept_losses, floor):
        kept = None
    return kept, history, best_step
