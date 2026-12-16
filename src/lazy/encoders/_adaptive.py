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

from lazy import _inputs
from lazy import _typing
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics
from lazy.models import _differentiable as differentiable

__all__ = ["AdaptiveReducer"]

# The spread below which a unit is constant on the context.
_SPREAD = math.sqrt(np.finfo(np.float64).eps)

LABEL = "an adaptive reducer"
"""What the errors of training call the reducer."""

REGRESSION_OBJECTIVES = ("nll", "crps")
"""The objectives of a regressor (:attr:`AdaptiveReducer.objective`)."""

CLASS_OBJECTIVES = ("log_loss", "brier", "rps")
"""The objectives of a classifier (:attr:`AdaptiveReducer.objective`)."""

OBJECTIVES = ("auto", *REGRESSION_OBJECTIVES, *CLASS_OBJECTIVES)
"""The values of :attr:`AdaptiveReducer.objective`."""

_OBJECTIVE_LABELS = {
    "nll": "NLL",
    "crps": "CRPS",
    "log_loss": "log loss",
    "brier": "Brier score",
    "rps": "RPS",
}


def objective_label(objective: str) -> str:
    """The prose name of an adaptive reducer objective."""
    if objective not in _OBJECTIVE_LABELS:
        raise ValueError(f"unknown objective {objective!r}")
    return _OBJECTIVE_LABELS[objective]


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
    validation queries, apart. Each step of Adam lowers the mean loss of the
    training queries under the model given the support rows, both mapped by
    the network: the negative log-likelihood (NLL), or the CRPS for a model
    that predicts quantiles (``objective``). The step with the lowest
    validation loss, on half of the validation queries, is the network's
    best, step 0 included.

    The ``"mlp"`` network competes with the Tabularizer's default
    reduction: each source cut by its own method, as ``reducer="pca"``
    cuts it with the same :class:`~lazy.encoders.Source` settings, but
    that the sources sharing the budget are reduced even where their
    columns fit in it, which ``"pca"`` passes unchanged. The network
    removes no information before it reads it: the default's methods and
    budgets set its width, not its input, which holds every column of every
    source but a table that passes unchanged by ``columns=None``. The
    Tabularizer keeps the network's best step only if its loss is lower
    than the default's by more than one standard error of their difference
    over the other half of the validation queries, which did not choose the
    step; otherwise it keeps the default. The network's model reads the
    support rows, and the default's the support rows and a draw of the
    training queries, so that the default's context is as much larger
    than the network's as when they are deployed, where a kept default's
    model reads the training queries and a kept network's does not
    (:func:`lazy.encoders._adaptive.default_context`); the default is
    fitted again without the validation queries. A module starts
    as it is given, and its best step is kept, as step 0 is the module
    itself: every validation query chooses its step.

    The training is episodic, as a network is trained in mini-batches:
    each step draws its own training queries (``query_size``) from the
    training queries, and its support rows (at most ``support_size``) from
    the support rows. A training query is never a support row: the network
    fits a training query's columns to its target, and the model would
    trust such columns more than a new row's. The support is held as a
    constant: the gradient reaches the network through the queries alone,
    so the autograd graph of a step holds its queries only, and a model
    that can encode the support once without autograd does. A step's
    memory is then about a prediction's on the same context. The model is
    fitted on, and the validation queries read, one draw of support rows,
    the same at each validation. When the network of a step after 0 is
    kept, the pipeline's model reads the support rows and the validation
    queries as its context, not the training queries
    (:attr:`~lazy.encoders.tabularizer.Tabularizer.context_rows_`).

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
            validation queries, in (0, 1). For ``"mlp"``, half of them
            choose the best step and the other half decide whether it
            beats the default, so it needs 4 of them; every one chooses a
            module's step.
        query_fraction: The share of the context's rows that are training
            queries, in (0, 1), never support rows. The two fractions sum
            to less than 1; the other rows are the support rows.
        support_size: The most support rows of a step and of the
            validation, a positive integer, or ``None`` for every support
            row. A backend that can encode the support once holds a step's
            memory near a prediction's; another holds the support's
            autograd graph too, which grows with it, the columns and the
            model's members, so set a cap for it on a large context.
        query_size: The training queries of each step, the batch, drawn
            from the ``query_fraction`` of the rows, a positive integer, or
            ``None`` for every one of them. The autograd graph of a step
            grows with it.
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
            backend: The fitted model or backend, with ``task_``,
                ``ordered_``, and ``native_output``.

        Returns:
            Resolved regression or classification objective name.

        Raises:
            ValueError: If the configured objective is incompatible with the
                backend's task or class ordering.
        """
        estimator = getattr(backend, "estimator_", backend)
        classifies = getattr(backend, "task_", None) == "classification"
        if classifies:
            if self.objective == "auto":
                return "log_loss"
            if self.objective in REGRESSION_OBJECTIVES:
                raise ValueError(
                    f"objective={self.objective!r} is for regression, not"
                    f" classifiers; choose from {('auto', *CLASS_OBJECTIVES)}"
                )
            if self.objective == "rps" and not getattr(
                backend, "ordered_", False
            ):
                raise ValueError(
                    "objective='rps' needs ordered classes; choose 'log_loss'"
                    " or 'brier' for nominal classes"
                )
            return str(self.objective)
        if self.objective in CLASS_OBJECTIVES:
            raise ValueError(
                f"objective={self.objective!r} is for classifiers, not"
                f" regression; choose from {('auto', *REGRESSION_OBJECTIVES)}"
            )
        if self.objective != "auto":
            return str(self.objective)
        return "crps" if estimator.native_output == "quantiles" else "nll"

    def split(
        self,
        n_rows: int,
        rng: np.random.Generator,
        *,
        stratify: _typing.IntArray | None = None,
    ) -> tuple[
        _typing.IntArray, _typing.IntArray, _typing.IntArray, _typing.IntArray
    ]:
        """Splits the context's rows once, for the whole training.

        The training queries are ``query_fraction`` of the rows, the
        validation queries ``validation_fraction`` of them, and the support
        rows the rest. For ``"mlp"``, the validation queries are split in
        two halves, those that choose the best step and those that decide
        whether it beats the default; a module, which is compared with no
        default, has none that decide. No row is in two parts, so a row
        whose columns the training fits to its target is never a support
        row.

        Args:
            n_rows: The rows of the context.
            rng: The generator that draws the split.
            stratify: Optional integer class codes of length ``n_rows`` to
                stratify splits while placing at least one row of every
                class into ``support``.

        Returns:
            A tuple (support, queries, choosing, deciding) of sorted row
            positions, apart from each other: the support rows that the
            validation reads, at most ``support_size`` of them, which are
            as many as each step draws; every training query, of which
            each step draws ``query_size``; the validation queries that
            choose the network's best step, and those that decide whether
            it beats the default, the second half, smaller by one row if
            they are odd, or none for a module.

        Raises:
            ValueError: If a part would have no row, ``"mlp"`` would have
                fewer than 2 deciding queries, or ``support`` cannot cover
                every class in ``stratify``.
        """
        n_held = round(self.validation_fraction * n_rows)
        n_queries = round(self.query_fraction * n_rows)
        n_support = n_rows - n_held - n_queries
        module = is_module(self.network)
        n_deciding = 0 if module else n_held // 2
        if min(n_held, n_queries, n_support) < 1 or (
            not module and n_deciding < 2
        ):
            raise ValueError(
                f"X has {n_rows} rows, which validation_fraction and"
                f" query_fraction split into {n_support} support rows,"
                f" {n_queries} training queries and {n_held} validation"
                " queries; each part needs a row, and for network='mlp'"
                " the validation queries need 4, half of which decide"
                " whether the network beats the default by more than"
                " their standard error"
            )
        if self.support_size is not None:
            n_support = min(n_support, self.support_size)
        if stratify is None:
            order = rng.permutation(n_rows)
            choosing, deciding, queries, support = np.split(
                order, np.cumsum([n_held - n_deciding, n_deciding, n_queries])
            )
            return (
                np.sort(support[:n_support]),
                np.sort(queries),
                np.sort(choosing),
                np.sort(deciding),
            )
        codes = np.asarray(stratify)
        if codes.shape != (n_rows,):
            raise ValueError(
                f"stratify must have shape ({n_rows},), got {codes.shape}"
            )
        classes = np.unique(codes)
        n_classes = int(classes.size)
        if n_support < n_classes:
            raise ValueError(
                "classification training needs at least one support row per "
                f"class ({n_classes}), got {n_support} support rows"
            )
        buckets = [
            rng.permutation(np.flatnonzero(codes == code)).tolist()
            for code in classes
        ]
        guaranteed = [bucket.pop() for bucket in buckets]
        deciding = _stratified_take(buckets, n_deciding, rng)
        choosing = _stratified_take(buckets, n_held - n_deciding, rng)
        queries = _stratified_take(buckets, n_queries, rng)
        extra_support = _stratified_take(buckets, n_support - n_classes, rng)
        support = np.sort(
            np.concatenate(
                [np.asarray(guaranteed, dtype=np.intp), extra_support]
            )
        )
        return support, queries, choosing, deciding


def _stratified_take(
    buckets: list[list[int]],
    count: int,
    rng: np.random.Generator,
) -> _typing.IntArray:
    """Draws ``count`` indices proportionally from mutable class buckets."""
    if count <= 0:
        return np.empty(0, dtype=np.intp)
    sizes = np.array([len(bucket) for bucket in buckets], dtype=np.intp)
    total = int(sizes.sum())
    if count >= total:
        raw: list[int] = []
        for bucket in buckets:
            raw.extend(bucket)
            bucket.clear()
        return np.sort(np.asarray(raw, dtype=np.intp))
    exact = count * sizes / total
    takes = np.floor(exact).astype(np.intp)
    remainder = count - int(takes.sum())
    if remainder:
        frac = np.where(takes < sizes, exact - takes, -1.0)
        tie_break = rng.random(len(buckets))
        order = np.lexsort((tie_break, -frac))
        for idx in order[:remainder]:
            takes[idx] += 1
    chosen: list[int] = []
    for idx, take in enumerate(takes):
        k = int(take)
        if k > 0:
            chosen.extend(buckets[idx][:k])
            del buckets[idx][:k]
    return np.sort(np.asarray(chosen, dtype=np.intp))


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


def default_context(
    support: _typing.IntArray,
    queries: _typing.IntArray,
    n_rows: int,
    random_state: int | None,
) -> _typing.IntArray:
    """The rows that the default's model reads when it is scored.

    Deployed, a kept default's model reads every row, and a kept trained
    network's every row but the training queries, a ratio of
    ``n_rows / (n_rows - n_queries)``. Scored, the network's model reads
    the support rows alone, which ``support_size`` may cap well below the
    other rows; so the default's reads the support rows and a draw of the
    training queries that keeps that ratio:
    ``round(n_support * n_queries / (n_rows - n_queries))`` of them, at
    most every one.

    Args:
        support: The support rows, as :meth:`AdaptiveReducer.split` gives
            them.
        queries: The training queries, likewise.
        n_rows: The rows of the context.
        random_state: The reducer's seed. The draw is from a generator
            spawned from it, apart from the training's, whose draws it
            leaves as they are.

    Returns:
        The rows, sorted.
    """
    n_queries = len(queries)
    n_drawn = min(
        n_queries, round(len(support) * n_queries / (n_rows - n_queries))
    )
    seeds = np.random.SeedSequence(random_state).spawn(1)[0]
    drawn = np.random.default_rng(seeds).choice(queries, n_drawn, replace=False)
    return np.union1d(support, drawn)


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
    y: Any,
    objective: str,
    grid: grid_lib.Grid | None,
) -> _typing.FloatArray:
    """Each row's loss under a model's prediction, as :func:`train` scores it.

    Args:
        distribution: The predicted distribution of each row, as
            ``predict_distribution`` gives it.
        y: Each row's target, shape (n_rows,).
        objective: Regression ``"nll"``/``"crps"`` or classification
            ``"log_loss"``/``"brier"``/``"rps"``.
        grid: The model's grid, on which the CRPS is computed, or ``None``.

    Returns:
        The losses, shape (n_rows,); an NLL or log loss is ``inf`` where the
        density or class probability is 0.
    """
    if isinstance(distribution, distributions.CategoricalDistribution):
        codes = _inputs.label_codes(y, distribution.classes, n_rows=len(y))
        if objective == "log_loss":
            p_true = distribution.probabilities[np.arange(len(codes)), codes]
            with np.errstate(divide="ignore"):
                return -np.log(p_true)
        if objective in ("brier", "rps"):
            return metrics._class_terms(  # noqa: SLF001 - shared class terms.
                distribution.probabilities, codes, [objective]
            )[objective]
        raise ValueError(f"unknown classifier objective {objective!r}")
    assert grid is not None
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
    supports: _typing.IntArray,
    queries: _typing.IntArray,
    n_support: int,
    n_queries: int,
    rng: np.random.Generator,
    askable: _typing.BoolArray | None = None,
    *,
    stratify: _typing.IntArray | None = None,
) -> tuple[_typing.IntArray, _typing.IntArray]:
    """Draws a step's support rows and training queries, each from its own.

    Args:
        supports: The support rows to draw from, row positions.
        queries: The training queries to draw from, row positions, apart
            from ``supports``.
        n_support: The support rows to draw.
        n_queries: The most training queries to draw.
        rng: The generator that draws them.
        askable: Whether each row is preferred as a query, shape
            (n_rows,): if any of ``queries`` is, only those are drawn, at
            most as many as there are; else ``n_queries`` of the others.
            ``None`` prefers every row.
        stratify: Optional integer class codes over all context rows.

    Returns:
        A tuple (support, queries) of sorted row positions, of
        ``supports`` and ``queries``.
    """
    if stratify is None:
        support = rng.permutation(supports)[:n_support]
        order = rng.permutation(queries)
        if askable is not None and askable[order].any():
            # Under the NLL, a query outside the buckets has an infinite loss,
            # which would stop the step's update.
            order = order[askable[order]]
        return np.sort(support), np.sort(order[:n_queries])
    support_codes = stratify[supports]
    support_classes = np.unique(support_codes)
    if n_support >= len(supports):
        support = np.sort(supports)
    elif n_support >= len(support_classes):
        buckets = [
            supports[
                rng.permutation(np.flatnonzero(support_codes == code))
            ].tolist()
            for code in support_classes
        ]
        guaranteed = [bucket.pop() for bucket in buckets]
        extra = _stratified_take(buckets, n_support - len(support_classes), rng)
        support = np.sort(
            np.concatenate([np.asarray(guaranteed, dtype=np.intp), extra])
        )
    else:
        buckets = [
            supports[
                rng.permutation(np.flatnonzero(support_codes == code))
            ].tolist()
            for code in support_classes
        ]
        support = _stratified_take(buckets, n_support, rng)
    pool = (
        queries[askable[queries]]
        if askable is not None and askable[queries].any()
        else queries
    )
    if n_queries >= len(pool):
        return support, np.sort(pool)
    query_codes = stratify[pool]
    query_buckets = [
        pool[rng.permutation(np.flatnonzero(query_codes == code))].tolist()
        for code in np.unique(query_codes)
    ]
    return support, _stratified_take(query_buckets, n_queries, rng)


def train(  # noqa: GS030 - scikit-learn's y.
    reducer: AdaptiveReducer,
    weights: list[Any],
    features: Callable[[bool, _typing.IntArray], Any],
    y: Any,
    parts: tuple[
        _typing.IntArray, _typing.IntArray, _typing.IntArray, _typing.IntArray
    ],
    backend: Any,
    snapshot: Callable[[], Any],
    rng: np.random.Generator,
    askable: _typing.BoolArray | None,
    objective: str,
    grid: grid_lib.Grid | None,
    takes_nan: bool,
    floor: _typing.FloatArray | None = None,
) -> tuple[Any, list[tuple[float, float]], int]:
    """Trains a network's weights by Adam, through a frozen backend.

    Each step draws as many support rows as ``parts`` has from the rows
    that are neither training nor validation queries, and at most
    ``query_size`` training queries from those of ``parts``, and maps them
    alone; then, for the validation loss, the support rows of ``parts``
    and the validation queries, before the training pass holds its graph.
    The validation queries that choose give the validation loss, which
    picks the best step; the others, at that step, decide whether it
    beats ``floor``. With no ``floor``, every validation query chooses.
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
        floor: The default reduction's loss of each validation query that
            decides, shape (n_deciding,); the network is kept only if it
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
    support, queries, choosing, deciding = parts
    if floor is None:
        choosing, deciding = np.concatenate([choosing, deciding]), deciding[:0]
    held_out = np.concatenate([choosing, deciding])
    # The rows that are never queries, of which each step draws its support.
    supports = np.setdiff1d(np.arange(len(y)), np.concatenate(parts[1:]))
    sizes = (len(support), min(len(queries), reducer.query_size or len(y)))
    # A backend fitted on a constant target has no members, and refuses the
    # pass with its own error.
    inner = getattr(backend, "estimator_", backend)
    groups = getattr(inner, "member_groups_", None) or ()
    n_members = sum(group.n_members for group in groups)
    per_step = reducer.members_per_step
    if per_step is not None and per_step >= n_members:
        per_step = None

    classifies = getattr(backend, "task_", None) == "classification"
    codes = (
        _inputs.label_codes(y, backend.classes_, n_rows=len(y))
        if classifies
        else None
    )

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
        if isinstance(density, differentiable.TorchCategorical):
            assert codes is not None
            if objective == "log_loss":
                return -density.log_prob(codes[rows])
            if objective == "brier":
                return density.brier(codes[rows])
            return density.rps(codes[rows])
        if objective == "crps":
            assert grid is not None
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
    # The kept step's loss of each validation query that decides.
    kept_losses = None
    # The validations since the kept step's.
    waited = 0
    history = []
    checking = np.concatenate([support, held_out])
    # Inside torch.no_grad() too, which would build no graph.
    with torch.enable_grad(), differentiable.constant_context():
        for step in range(reducer.n_steps + 1):
            episode = _episode(
                supports, queries, *sizes, rng, askable, stratify=codes
            )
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
                    held = float(held_losses[: len(choosing)].mean())
            value = losses(columns, *episode, members).mean()
            history.append((float(value.detach()), held))
            if held < best:
                kept, best, best_step, waited = snapshot(), held, step, 0
                kept_losses = held_losses[len(choosing) :].numpy()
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
