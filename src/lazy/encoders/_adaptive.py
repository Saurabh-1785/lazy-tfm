# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A reducer that is trained through the frozen model that follows it.

:class:`AdaptiveReducer` configures the reducer of a
:class:`~lazy.encoders.Tabularizer` that trains weights: a small network
that maps the standardized embeddings and table to the columns the model
reads, by the negative log-likelihood of the frozen model given
the mapped context. Unlike the rest of lazy, it trains weights (the
network's, never the model's), so it is opt-in::

    tab = lazy.Tabularizer({"notes": "text"}, n_columns=8, reducer="mlp")
    model = lazy.make_pipeline(tab, lazy.LazyModel("tabpfn"))
    model.fit(table, y)
    model[0].history_  # The training and validation loss at each step.

A scikit-learn step never sees the model after it, so
:meth:`lazy.pipeline.LazyPipeline.fit` trains the reducer, through the
forward of each step between the two (:mod:`lazy._steps`) and the model's
differentiable forward pass. The "Adaptive reducer" page of the
documentation (``docs/guide/adapter.md``) defines the network and the
loss.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
import numbers
from typing import Any

import numpy as np
from sklearn import base as sklearn_base
from sklearn.utils import validation

from lazy import _typing
from lazy import grid as grid_lib
from lazy.models import _differentiable as differentiable

__all__ = ["AdaptiveReducer"]

LABEL = "an adaptive reducer"
"""What the errors of training call the reducer."""

OBJECTIVES = ("auto", "nll", "crps")
"""The values of :attr:`AdaptiveReducer.objective`."""

FORMER_SETTINGS: dict[str, Any] = {
    "validate_first": 0,
    "validate_every": 1,
    "patience": None,
    "objective": "nll",
    "support_size": None,
    "query_size": None,
}
"""The settings that lazy 0.7.0 lacked, at the values of its training."""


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
    validation loss is kept, step 0 included.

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

    A model that ranks each value among the support rows' values of its
    column, as TabPFN v3.5 does, trains through its exact ranks, whose
    gradient is zero: the network learns through the values alone.

    Attributes:
        network: ``"mlp"``, the principal components kept, of the
            embeddings and the table, plus a residual multilayer
            perceptron (MLP) whose output layer starts at zero, so that
            the untrained network is principal component analysis (PCA);
            or a ``torch.nn.Module``. Either reads the standardized
            embeddings, side by side, then the standardized columns of
            the table, ``NaN`` as 0, then the mask of the items a row has,
            shape (n_rows, n_embedding_columns + n_tabular_columns +
            n_item_columns), and gives every column the model reads, at
            most ``n_columns`` of the Tabularizer.
        hidden: For ``"mlp"``, the units of the one hidden layer, which
            applies ``tanh``.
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
            after which training stops, at step ``validate_first`` at the
            earliest, a positive integer, or ``None`` to run every step. By
            default, a training whose validation loss never falls below
            step 0's stops at step 20 and keeps step 0.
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
        block_dropout: The probability that a training step treats an
            item of a row as missing, in [0, 1), so that the network
            learns to map a row that lacks an item; a row that would lose
            every item it has loses none, so a table with one column of
            items drops none. The
            network reads a mask of the items a row has.
        random_state: The seed of the split, of the dropout and of the
            MLP's initial weights, a non-negative integer, or ``None`` for
            fresh entropy.
    """

    def __init__(
        self,
        network: Any = "mlp",
        *,
        hidden: int = 64,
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
        block_dropout: float = 0.1,
        random_state: int | None = 0,
    ) -> None:
        self.network = network
        self.hidden = hidden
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
        self.block_dropout = block_dropout
        self.random_state = random_state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restores a pickle, one from before some settings were added.

        A setting that the pickle lacks gets the value of its training
        (:data:`FORMER_SETTINGS`): lazy 0.7.0 validated every step, never
        stopped early, trained by the NLL, and made every row that is not
        a validation query a support row or a training query. A pickle
        that lacks ``validate_first`` alone validated step 0, then each
        multiple of ``validate_every``, as ``validate_first=0`` does.

        Args:
            state: The pickled ``__dict__``.
        """
        for name, value in FORMER_SETTINGS.items():
            state.setdefault(name, value)
        super().__setstate__(state)

    def check(self) -> None:
        """Refuses a setting that is not as the class documents it.

        Raises:
            ValueError: If a setting is out of its range, ``network`` is
                neither ``"mlp"`` nor a module, or ``objective`` is not
                ``"auto"``, ``"nll"`` or ``"crps"``.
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
        for name in ("validation_fraction", "query_fraction"):
            validation.check_scalar(
                getattr(self, name),
                name,
                numbers.Real,
                min_val=0.0,
                max_val=1.0,
                include_boundaries="neither",
            )
        for name in ("support_size", "query_size", "patience"):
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

    def initial(
        self,
        components: _typing.FloatArray,
        n_inputs: int,
        rng: np.random.Generator,
    ) -> dict[str, _typing.FloatArray]:
        """The ``"mlp"`` network at step 0: the components, and an MLP.

        The hidden layer reads the network's inputs. Its weights and
        biases are drawn uniformly within ``1 / sqrt(n_inputs)`` of zero,
        as ``torch.nn.Linear`` draws them; the output layer is zero, so
        that the network is PCA.

        Args:
            components: The principal components kept, shape (n_columns,
                n_embedding_columns + n_tabular).
            n_inputs: The width of the network's inputs, n_embedding_columns
                + n_tabular + n_item_columns.
            rng: The generator that draws the hidden layer.

        Returns:
            The network as float64 arrays by name, which are
            ``components``, the hidden layer and the output layer, of
            n_columns outputs.
        """
        n_outputs = len(components)
        bound = 1.0 / math.sqrt(n_inputs)
        return {
            "components": components.copy(),
            "hidden_weight": rng.uniform(
                -bound, bound, (self.hidden, n_inputs)
            ),
            "hidden_bias": rng.uniform(-bound, bound, self.hidden),
            "output_weight": np.zeros((n_outputs, self.hidden)),
            "output_bias": np.zeros(n_outputs),
        }


def is_module(network: object) -> bool:
    """Whether ``network`` is a ``torch.nn.Module``, without importing torch."""
    return any(
        cls.__module__.startswith("torch.") and cls.__name__ == "Module"
        for cls in type(network).__mro__
    )


def residual(
    network: Mapping[str, Any], base: Any, inputs: Any, xp: Any
) -> Any:
    """The ``"mlp"`` network's columns, ``h + tanh(x A^T + a) B^T + b``.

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
) -> tuple[Any, list[tuple[float, float]], int]:
    """Trains a network's weights by Adam, through a frozen backend.

    Each step draws as many support rows and training queries as ``parts``
    has, from the rows that are not validation queries, and maps them
    alone; then, for the validation loss, the support rows of ``parts``
    and the validation queries, before the training pass holds its graph.
    The support's columns are constants of each pass, inside
    :func:`lazy.models._differentiable.constant_context`, so a backend
    that can encode them once without autograd does. A step whose training
    loss is not finite makes no update. Validation runs at every step
    through ``validate_first``, then at each multiple of
    ``validate_every``, and at the last. Training stops after
    ``patience`` validations in a row without a lower validation loss, at
    step ``validate_first`` at the earliest.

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
            differentiable forward pass.
        snapshot: Gives a copy of the network at its current weights.
        rng: The generator that draws the episodes.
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

    Returns:
        A tuple (kept, history, step): the snapshot of the step with the
        lowest finite validation loss, or of step 0 if none is finite; the
        (training, validation) loss of each step run, the validation loss
        ``NaN`` where none ran; and the kept step.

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

    def loss(
        columns: Any, context: _typing.IntArray, rows: _typing.IntArray
    ) -> Any:
        """The mean loss of some rows, whose columns follow the context's."""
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
        )
        if objective == "crps":
            return density.crps(y[rows], grid).mean()
        return -density.log_prob(y[rows]).mean()

    def diverged(columns: Any) -> bool:
        """Whether some features hold a value that the model cannot read."""
        bad = columns.isinf() if takes_nan else ~columns.isfinite()
        return bool(bad.any())

    optimizer = torch.optim.Adam(weights, lr=reducer.learning_rate)
    kept, best, best_step = snapshot(), math.inf, 0
    # The validations since the kept step's.
    waited = 0
    history = []
    checking = np.concatenate([support, held_out])
    # Inside torch.no_grad() too, which would build no graph.
    with torch.enable_grad(), differentiable.constant_context():
        for step in range(reducer.n_steps + 1):
            episode = _episode(pool, *sizes, rng, askable)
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
                    held = float(loss(checked, support, held_out))
            value = loss(columns, *episode)
            history.append((float(value.detach()), held))
            if held < best:
                kept, best, best_step, waited = snapshot(), held, step, 0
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
    return kept, history, best_step
