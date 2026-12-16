# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Predicted densities that keep torch's autograd graph.

Their :meth:`log_prob`, :meth:`on_grid` and :meth:`mean` take gradients, for
a loss or an attribution, with respect to the features the densities came
from. ``on_grid`` and ``mean`` run the code of their numpy twins in
:mod:`lazy.distributions`, which is written for any array, so they give what
the twins give, to float rounding. As there, every search for an index (a
bucket, a piece of a quantile function) runs in numpy on detached values and
carries no gradient; the gradients pass through the masses and the values.

Typical usage example:

  density = model._differentiable_density(query, context, y_context)
  (-density.log_prob(y_query).mean()).backward()
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import contextlib
import contextvars
import dataclasses
import functools
import inspect
import math
import operator
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt

from lazy import _arrays
from lazy import _inputs
from lazy import _typing
from lazy import distributions
from lazy import grid as grid_lib
from lazy import metrics

_T = TypeVar("_T")


def backend(model: Any, label: str) -> Any:
    """The backend of a fitted lazy model, whose forward pass is differentiable.

    Args:
        model: A fitted backend, or a ``LazyModel`` that wraps one.
        label: What needs the pass, for the error, such as
            ``"method='gradient'"``.

    Returns:
        The backend.

    Raises:
        ValueError: If it has no differentiable forward pass.
    """
    from lazy.models import lazy_model  # noqa: PLC0415 - avoids a cycle.

    if isinstance(model, lazy_model.LazyModel):
        model = model.estimator_
    if not hasattr(model, "_differentiable_density"):
        raise ValueError(
            f"{label} needs a lazy backend, whose forward pass is"
            f" differentiable; {type(model).__name__} has none"
        )
    return model


def check_moving_context(model: Any, label: str) -> None:
    """Refuses a backend whose pass cannot be told that its context moves.

    Each of its hooks of the pass (``_forward_group``, ``_forward_members``
    and ``_differentiable_density``) must take ``context_moves``, as a
    backend written before that argument does not. The check reads the
    signatures only: a hook that takes ``**kwargs`` is accepted whether or
    not it reads ``context_moves``, and only :mod:`lazy.testing`'s
    ``the_gradient_pass_follows_a_context_that_moves`` finds one that
    ignores it; a wrapper that hides the signature without
    :func:`functools.wraps` is accepted too, and fails at the first step.

    Args:
        model: A fitted backend.
        label: What moves the context, for the error.

    Raises:
        ValueError: If a hook takes no ``context_moves``.
    """
    hook = _hook_without(model, "context_moves")
    if hook is not None:
        raise ValueError(
            f"{label} moves the context of the model's differentiable pass,"
            f" and {type(model).__name__}.{hook} takes no context_moves: give"
            " it a keyword context_moves=False, and when it is true fit"
            " again on the context passed every step fitted on the fit's"
            " context, as a fit on it would"
        )


def check_member_choice(
    model: Any, label: str, members_per_step: int | None
) -> None:
    """Refuses a backend whose pass cannot run some of its members alone.

    A pass of ``members_per_step`` members, fewer than the model's, hands
    a group of more than one member ``members`` when it runs some of them,
    so each hook of the pass must then take it, as a backend written before
    that argument does not. A model whose groups each hold one member, or
    that runs every member, is never handed it. The check reads the
    signatures only, as :func:`check_moving_context` does.

    Args:
        model: A fitted backend.
        label: What runs some of the members, for the error.
        members_per_step: The members each pass runs, or None for every
            member.

    Raises:
        ValueError: If a hook takes no ``members`` that some pass would
            hand it.
    """
    groups = getattr(model, "member_groups_", None) or ()
    if (
        members_per_step is None
        or members_per_step >= sum(group.n_members for group in groups)
        or all(group.n_members < 2 for group in groups)
    ):
        return
    hook = _hook_without(model, "members")
    if hook is not None:
        raise ValueError(
            f"{label} runs some of the model's members at each step, and"
            f" {type(model).__name__}.{hook} takes no members: give it a"
            " keyword members=None, and when it is given run only those"
            " members of the group; or set members_per_step=None"
        )


def _hook_without(model: Any, keyword: str) -> str | None:
    """The first hook of a backend's pass that cannot take a keyword.

    Args:
        model: A fitted backend.
        keyword: The keyword's name.

    Returns:
        The hook's name, of ``_forward_group``, ``_forward_members``,
        ``_forward_class_group`` and ``_differentiable_density``, or None
        if each that the backend has takes the keyword or ``**kwargs``.
    """
    for hook in (
        "_forward_group",
        "_forward_members",
        "_forward_class_group",
        "_differentiable_density",
    ):
        method = getattr(model, hook, None)
        if method is None:
            continue
        parameters = inspect.signature(method).parameters.values()
        if not any(
            parameter.name == keyword
            or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        ):
            return hook
    return None


def reads_missing(model: Any) -> bool:
    """Whether a model's differentiable pass reads ``NaN`` as ``predict`` does.

    Its backend's ``differentiable_missing``, read before any fit.

    Args:
        model: A backend, or a ``LazyModel`` that names one, fitted or not.

    Returns:
        Whether the pass takes a missing value.
    """
    from lazy.models import lazy_model  # noqa: PLC0415 - avoids a cycle.
    from lazy.models import registry  # noqa: PLC0415 - avoids a cycle.

    if isinstance(model, lazy_model.LazyModel):
        fitted = model.__dict__.get("estimator_")
        model = (
            fitted
            if fitted is not None
            else registry.ESTIMATORS.get(model.model)
        )
    return bool(getattr(model, "differentiable_missing", False))


def refuse_inference_mode(label: str) -> None:
    """Refuses to take gradients while torch's inference mode is on.

    Args:
        label: What takes the gradients, for the error.

    Raises:
        ValueError: If inference mode is on.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    if torch.is_inference_mode_enabled():
        raise ValueError(
            f"{label} takes gradients, which torch's inference mode forbids;"
            " call it outside inference mode"
        )


def density(
    model: Any,
    label: str,
    query: Any,
    context: Any,
    y_context: Any,
    *,
    context_moves: bool = False,
    members: Sequence[int] | None = None,
) -> Any:
    """A backend's differentiable densities, with its refusals labelled.

    Args:
        model: A backend fitted on a context of as many rows as ``context``.
        label: What needs the pass, for the errors.
        query: The query features, a torch tensor of shape (n, n_columns).
        context: The context features, a torch tensor of shape
            (n_context, n_columns).
        y_context: Their targets, shape (n_context,).
        context_moves: Whether ``context`` holds other values than the
            fit's, as when a network that makes its columns is trained.
        members: The indices in the ensemble of the members to run, or
            None for every member.

    Returns:
        What the backend's ``_differentiable_density`` returns.

    Raises:
        ValueError: If the backend refuses the pass: its fit is not
            differentiable, or it has no differentiable forward pass.
    """
    from lazy.models import lazy_model  # noqa: PLC0415 - avoids a cycle.

    outer = model if isinstance(model, lazy_model.LazyModel) else None
    target = outer.estimator_ if outer is not None else model
    # Each only when set, so that a backend written before the argument
    # still serves a pass without it.
    options: dict[str, Any] = {"context_moves": True} if context_moves else {}
    if members is not None:
        options["members"] = members
    try:
        if (
            outer is not None
            and getattr(outer, "task_", None) == "classification"
        ):
            y_context = _inputs.label_codes(
                y_context, outer.classes_, n_rows=len(context), warn=False
            )
        dist = target._differentiable_density(  # noqa: SLF001 - lazy's own backends.
            query, context, y_context, **options
        )
        if outer is not None and isinstance(dist, TorchCategorical):
            if outer.ordered_ != dist.ordered:
                dist = TorchCategorical(
                    dist.log_probabilities, ordered=outer.ordered_
                )
            prior_weights = getattr(outer, "class_prior_weights_", None)
            if (
                prior_weights is not None
                and getattr(target, "class_prior_weights_", None) is None
            ):
                dist = dist.reweighted(prior_weights)
        return dist
    except (ValueError, NotImplementedError) as error:
        raise ValueError(f"{label}: {error}") from error


def frozen(*networks: Any) -> None:
    """Stops the networks' weights from collecting gradients, for good.

    Outside of training (:func:`training`), lazy changes no weight, so a
    backward pass through a shared network computes no gradient for its
    weights, and leaves none on them.

    Args:
        *networks: ``torch.nn.Module`` instances.
    """
    for network in networks:
        network.requires_grad_(False)


def frozen_on_load(loaded: _T) -> _T:
    """What a loader of shared networks returned, each network frozen.

    The networks are frozen (:func:`frozen`) once, as they load, and not by
    the first differentiable pass. torch can multiply by a weight that
    collects no gradient with another kernel, which rounds differently in
    float32, so a network frozen later would predict a little differently
    after its first pass than before it.

    A network is what was returned, an item of the tuple or list returned,
    an item of a list in that tuple, or the ``model`` attribute of any of
    these, as a pipeline holds it. A dictionary's networks are not found.

    Args:
        loaded: What the loader returned.

    Returns:
        ``loaded`` itself.
    """
    parts = list(loaded) if isinstance(loaded, (tuple, list)) else [loaded]
    for part in parts:
        if isinstance(part, list):
            frozen_on_load(part)
            continue
        # Not ``or``: a torch container of no modules is falsy.
        if not hasattr(part, "requires_grad_"):
            part = getattr(part, "model", None)
        if hasattr(part, "requires_grad_"):
            frozen(part)
    return loaded


@contextlib.contextmanager
def training(
    network: Any, learnable: list[bool] | None = None
) -> Iterator[None]:
    """Trains a frozen network within the block, and freezes it after.

    Within the block, the network is in training mode, its learnable
    weights collect gradients, and torch records the graph. After it, even
    on an error, the network is in evaluation mode and :func:`frozen`.

    Args:
        network: A ``torch.nn.Module``.
        learnable: Whether each of its parameters, in the order of
            ``parameters()``, collects gradients; ``None`` for all.

    Yields:
        Nothing.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    parameters = list(network.parameters())
    flags = [True] * len(parameters) if learnable is None else learnable
    for parameter, flag in zip(parameters, flags, strict=True):
        parameter.requires_grad_(flag)
    network.train()
    try:
        with torch.enable_grad():
            yield
    finally:
        network.eval()
        frozen(network)


def mean_of_softmaxes(log_probabilities: list[Any]) -> Any:
    """The log of the members' average probabilities, on the graph.

    Args:
        log_probabilities: Each member's log-probabilities, torch tensors of
            the same shape, the buckets on the last axis.

    Returns:
        ``log(mean(exp(...)))`` over the members, of that shape.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    stacked = torch.stack(log_probabilities)
    return torch.logsumexp(stacked, dim=0) - math.log(len(log_probabilities))


def standardized(context: Any, query: Any, eps: float) -> tuple[Any, Any]:
    """Both tables z-scored by the context's columns, on the graph.

    The standard deviation is the population one, plus ``eps``, as the
    models' own scalers compute it; a column constant in the context is
    scaled by ``eps`` alone, with a finite gradient, since the square root
    of a zero variance has none. A missing value, ``NaN``, stays missing,
    and the mean and deviation are over each column's present values, as
    Kumo's ``Standardize`` computes them; no ``NaN`` reaches the
    arithmetic, so a missing value's gradient is 0 and no other is ``NaN``.

    Args:
        context: Context features, a torch tensor of shape (n_rows,
            n_features), ``NaN`` where a value is missing, and with no
            infinite value, which Kumo's ``Standardize`` would skip and
            the caller refuses.
        query: Query features, shape (n_queries, n_features), the same.
        eps: Added to each standard deviation.

    Returns:
        A tuple (context, query), standardized, ``NaN`` where a value is
        missing.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    present, count, mean = observed_mean(context)
    deviation = torch.where(present, context, mean) - mean
    var = deviation.square().sum(dim=0) / count.clamp(min=1)
    std = torch.where(var > 0, torch.where(var > 0, var, 1.0).sqrt(), 0.0)
    std = std + eps
    seen = ~query.isnan()
    shifted = torch.where(seen, query, mean.to(query.dtype)) - mean
    return (
        torch.where(present, deviation / std, torch.nan),
        torch.where(seen, shifted / std, torch.nan),
    )


def soft_clip_bounds(
    x: Any, n_sigma: float, std_floor: float = 0.0
) -> tuple[Any, Any]:
    """A two-pass soft clip's bounds, on the graph.

    Each column's bounds are its mean plus and minus ``n_sigma`` standard
    deviations (with the N-1 correction, floored at ``std_floor``), over its
    present values less those outside a first pass's bounds: TabPFN's
    ``TorchSoftClipOutliers.fit``, with ``std_floor`` 0. Unlike numpy's or
    upstream's statistics, it gives a missing value, and a constant column,
    a gradient of 0, not ``NaN``, so the bounds follow a context that moves.

    Args:
        x: The context, a torch tensor of shape (n_rows, n_columns), ``NaN``
            where a value is missing.
        n_sigma: The standard deviations from the mean to each bound.
        std_floor: The least standard deviation.

    Returns:
        A tuple (lower, upper), each of shape (n_columns,); infinite for a
        context of one row.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    if len(x) <= 1:
        inf = torch.full(x.shape[1:], torch.inf, dtype=x.dtype, device=x.device)
        return -inf, inf
    kept = ~x.isnan()
    for _ in range(2):
        count = kept.sum(dim=0)
        mean = torch.where(kept, x, 0.0).sum(dim=0) / count.clamp(min=1)
        deviation = torch.where(kept, x - mean, 0.0)
        var = deviation.square().sum(dim=0) / (count - 1).clamp(min=1)
        std = torch.where(var > 0, torch.where(var > 0, var, 1.0).sqrt(), 0.0)
        std = std.clamp(min=std_floor)
        lower, upper = mean - n_sigma * std, mean + n_sigma * std
        # The second pass drops the first's outliers.
        kept = kept & (x <= upper).detach() & (x >= lower).detach()
    return lower, upper


def yeo_johnson(x: Any, lmbda: Any) -> Any:
    """The Yeo-Johnson power transform, scipy's, on the graph.

    ``((x + 1)**lmbda - 1) / lmbda`` where ``x >= 0`` and
    ``-((1 - x)**(2 - lmbda) - 1) / (2 - lmbda)`` where ``x < 0``, each by
    ``expm1`` of a ``log1p`` as scipy computes them, and a ``log1p`` where
    the power is 0 to float64's machine precision. A missing value stays
    missing.

    Args:
        x: A torch tensor of shape (n_rows, n_columns).
        lmbda: Each column's power, a torch tensor of shape (n_columns,).

    Returns:
        The transformed values, of the shape of ``x``.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    positive = x >= 0
    log1p = torch.where(positive, x, -x).log1p()
    power = torch.where(positive, lmbda, 2 - lmbda)
    # sklearn's test for a power of 0 (np.spacing(1.0)), on any dtype.
    zero = power.abs() < np.spacing(1.0)
    safe = torch.where(zero, 1.0, power)
    out = torch.where(zero, log1p, torch.expm1(safe * log1p) / safe)
    return torch.where(positive, out, -out)


def yeo_johnson_lambda(x: Any, fitted: Any) -> Any:
    """Each column's Yeo-Johnson power, with the gradient of its fit.

    The power maximizes each column's log-likelihood,
    ``l(lmbda) = -n/2 log var(psi(x, lmbda)) + (lmbda - 1) sum(sign(x)
    log1p|x|)``, as scipy's ``yeojohnson_normmax`` finds it. Its value is
    ``fitted``, that maximum; its gradient in ``x`` is the implicit function
    theorem's, ``-(d2l/dlmbda dx) / (d2l/dlmbda2)``, where ``l`` is concave
    and its slope is 0 to the optimizer's tolerance. A power that the
    optimizer left on a bound of its search, and a constant column's,
    keep a gradient of 0. A missing value, ``NaN``, is left out of the
    log-likelihood, as a fit that skips missing values leaves it out,
    and gets a gradient of 0.

    Args:
        x: The context, a torch tensor of shape (n_rows, n_columns), ``NaN``
            where a value is missing.
        fitted: Each column's maximum, shape (n_columns,).

    Returns:
        The powers, a torch tensor of shape (n_columns,), on the graph of
        ``x`` if ``x`` requires a gradient.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    lmbda = torch.as_tensor(fitted, dtype=x.dtype, device=x.device)
    if not x.requires_grad or len(x) < 2:
        return lmbda
    lmbda = lmbda.clone().requires_grad_()
    present = ~x.isnan()
    values = x.detach()
    # A column of one present value, or of one repeated, has no variance
    # to take the log of: a stand-in column keeps its gradient finite, and
    # it takes none.
    constant = torch.where(present, values, -torch.inf).amax(
        dim=0
    ) <= torch.where(present, values, torch.inf).amin(dim=0)
    stand_in = torch.linspace(-1, 1, len(x), dtype=x.dtype, device=x.device)
    x = torch.where(constant, stand_in[:, None], torch.where(present, x, 0.0))
    # Not in place: the fill above holds the mask for its gradient.
    present = present | constant
    count = present.sum(dim=0)
    with torch.enable_grad():
        # sign(x) log1p|x|, with the derivative 1 at 0 that x.sign() loses.
        positive = x >= 0
        magnitude = torch.where(positive, x, -x).log1p()
        signed = torch.where(positive, magnitude, -magnitude)
        psi = yeo_johnson(x, lmbda)
        # Over a constant scale, which moves the log of the variance by a
        # constant: autograd of the variance's log divides by its square,
        # which overflows beyond about 1e155.
        psi = psi / torch.where(present, psi.detach().abs(), 0.0).amax(dim=0)
        mean = torch.where(present, psi, 0.0).sum(dim=0) / count
        variance = torch.where(present, psi - mean, 0.0).square().sum(dim=0)
        log_likelihood = -count / 2 * (variance / count).log() + (
            lmbda - 1
        ) * torch.where(present, signed, 0.0).sum(dim=0)
        (slope,) = torch.autograd.grad(
            log_likelihood.sum(), lmbda, create_graph=True
        )
        # The columns are apart, so this is the diagonal of the Hessian.
        (curvature,) = torch.autograd.grad(
            slope.sum(), lmbda, retain_graph=True
        )
    step = slope / curvature.detach()
    at_maximum = (curvature < 0) & (step.detach().abs() < 1e-5) & ~constant
    step = torch.where(at_maximum, step, 0.0)
    # The value of fitted, with the gradient of -step.
    return lmbda.detach() - (step - step.detach())


def pinned(value: Any, graph: Any) -> Any:
    """A model's own fitted ``value``, with the gradient of ``graph``.

    The pass's arithmetic of a statistic can round apart from the model
    package's, by the order of a sum; the package's value, with the
    gradient of the same statistic computed on the graph, keeps the pass's
    forward values the package's to the bit. Where ``graph`` is not finite,
    as the spread of a column too large to square, it has no gradient.

    Args:
        value: The package's statistic, a numpy array or torch tensor.
        graph: The same statistic on the graph, a torch tensor of its shape.

    Returns:
        A tensor equal to ``value``, of the dtype and device of ``graph``,
        whose gradient is that of ``graph`` where ``graph`` is finite, and
        0 elsewhere.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    finite = torch.where(graph.isfinite(), graph, 0.0)
    value = torch.as_tensor(value, dtype=graph.dtype, device=graph.device)
    return value + (finite - finite.detach())


def observed_mean(x: Any, keepdim: bool = False) -> tuple[Any, Any, Any]:
    """Each column's mean over its present values, on the graph.

    A missing value, ``NaN``, enters no arithmetic, so its gradient is 0.

    Args:
        x: A torch tensor of shape (n_rows, n_columns), ``NaN`` where a value
            is missing.
        keepdim: Whether the counts and means keep the row axis, of size 1.

    Returns:
        A tuple (present, count, mean): which values are present, of the
        shape of ``x``; each column's number of present values; and their
        mean, 0 for a column with none.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    present = ~x.isnan()
    count = present.sum(dim=0, keepdim=keepdim)
    total = torch.where(present, x, 0.0).sum(dim=0, keepdim=keepdim)
    return present, count, total / count.clamp(min=1)


def mean_filled(context: Any, query: Any) -> tuple[Any, Any]:
    """Both tables, each missing value filled by its context column's mean.

    The fill of scikit-learn's ``SimpleImputer(keep_empty_features=True)``
    fitted on the context: a column that no context row has is filled
    with 0. The fill is on the graph, and a missing cell gets a gradient of
    0: ``torch.where`` picks before any arithmetic reads a ``NaN``.

    Args:
        context: Context features, a torch tensor of shape (n_rows,
            n_features), ``NaN`` where a value is missing.
        query: Query features, shape (n_queries, n_features), the same.

    Returns:
        A tuple (context, query), with no ``NaN``.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    present, _, mean = observed_mean(context)
    return (
        torch.where(present, context, mean),
        torch.where(query.isnan(), mean.to(query.dtype), query),
    )


def standardized_view(context: Any, query: Any, keep: Any) -> tuple[Any, Any]:
    """The kept columns, filled and standardized, as TabICL's lineage does.

    In-context models of TabICL's lineage (TabICL, TabFM) fill a missing
    numeric value with its context column's mean (:func:`mean_filled`),
    then standardize the columns kept at fit on the context, with ``eps``
    1e-6, and clip them to [-100, 100] (upstream's
    ``CustomStandardScaler``).

    Args:
        context: Context features, a torch tensor of shape (n_rows,
            n_features).
        query: Query features, a torch tensor of shape (n_queries,
            n_features).
        keep: Which columns the model kept, bool, shape (n_features,).

    Returns:
        A tuple (context, query), float64 on the CPU, of shapes (n_rows,
        n_kept) and (n_queries, n_kept).
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    keep = torch.as_tensor(keep)
    # On the CPU for float64, which an Apple GPU lacks.
    context, query = standardized(
        *mean_filled(
            context.cpu()[:, keep].double(), query.cpu()[:, keep].double()
        ),
        1e-6,
    )
    return context.clamp(-100, 100), query.clamp(-100, 100)


def power_standardized(
    context: Any, query: Any, normalizer: Any
) -> tuple[Any, Any]:
    """A ``"power"`` member of TabICL's lineage, sklearn's, on the graph.

    A Yeo-Johnson power of each column (:func:`yeo_johnson`), then a
    standardization on the context, as sklearn's
    ``PowerTransformer(standardize=True)`` does. The powers are those of
    ``normalizer``, fitted on the context, with the gradient of their fit
    (:func:`yeo_johnson_lambda`).

    Args:
        context: The standardized context, a float64 torch tensor of shape
            (n_rows, n_kept), with no missing value.
        query: The standardized queries, shape (n_queries, n_kept).
        normalizer: The member's ``PowerTransformer``, fitted on the
            context.

    Returns:
        A tuple (context, query) of the transformed values.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    lmbda = yeo_johnson_lambda(context, normalizer.lambdas_)
    context, query = yeo_johnson(context, lmbda), yeo_johnson(query, lmbda)
    # sklearn's StandardScaler: the population variance, and a scale of 1
    # for a constant column.
    var = context.var(dim=0, correction=0)
    std = torch.where(var > 0, var, 1.0).sqrt()
    std = torch.where(std < 10 * np.finfo(np.float64).eps, 1.0, std)
    mean = context.mean(dim=0)
    return (context - mean) / std, (query - mean) / std


def outlier_removed(
    context: Any, query: Any, threshold: float
) -> tuple[Any, Any]:
    """The ``OutlierRemover`` of TabICL's lineage, on the graph.

    Each column's bounds are fitted on the context in two passes
    (:func:`soft_clip_bounds`, with upstream's floor of 1e-6 on the
    standard deviation), and a value beyond a bound is bent back towards
    it: ``max(-log1p|x| + lower, x)``, then ``min(log1p|x| + upper, x)``.

    Args:
        context: The context, a torch tensor of shape (n_rows, n_kept).
        query: The queries, shape (n_queries, n_kept).
        threshold: The bounds' standard deviations from the mean; infinite
            for no clip.

    Returns:
        A tuple (context, query) of the clipped values.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    if math.isinf(threshold):
        return context, query
    lower, upper = soft_clip_bounds(context, threshold, std_floor=1e-6)

    def clipped(x: Any) -> Any:
        x = torch.maximum(-x.abs().log1p() + lower, x)
        return torch.minimum(x.abs().log1p() + upper, x)

    return clipped(context), clipped(query)


def ensemble_views(
    generator: Any, context: Any, query: Any, keep: Any
) -> dict[str, Any]:
    """Each norm method's view of the features, as an ``EnsembleGenerator``.

    What the ``PreprocessingPipeline`` of each norm method of an upstream
    ``EnsembleGenerator`` gives, on the graph, after
    upstream's imputer, which fills a missing value with its context
    column's mean: the kept columns, standardized on the context
    (:func:`standardized_view`); for ``"power"``, then a Yeo-Johnson power,
    standardized (:func:`power_standardized`); then upstream's soft clip
    (:func:`outlier_removed`).

    Args:
        generator: The ``EnsembleGenerator`` fitted on the context, whose
            norm methods are ``"none"`` and ``"power"``.
        context: Context features, a torch tensor of shape (n_rows,
            n_features).
        query: Query features, a torch tensor of shape (n_queries,
            n_features).
        keep: Which columns the views hold, bool, shape (n_features,).

    Returns:
        Each norm method's view, by method in the generator's order: a
        float64 tensor on the CPU, of shape (n_rows + n_queries, n_kept), the
        context rows before the queries.

    Raises:
        ValueError: If the generator runs a norm method other than
            ``"none"`` and ``"power"``.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    standardized = standardized_view(context, query, keep)
    views = {}
    for method in generator.ensemble_configs_:
        if method not in ("none", "power"):
            raise ValueError(
                f"the pass has no norm method {method!r}; it has 'none' "
                "and 'power'"
            )
        view = standardized
        if method == "power":
            view = power_standardized(
                *standardized,
                generator.preprocessors_[method].normalizer_,
            )
        views[method] = torch.cat(
            outlier_removed(*view, generator.outlier_threshold)
        )
    return views


def ensemble_members(
    views: dict[str, Any],
    generator: Any,
    members: slice | Sequence[int] = slice(None),
) -> Any:
    """The members' features, each its method's view in its column order.

    Args:
        views: Each norm method's view (:func:`ensemble_views`).
        generator: The fitted ``EnsembleGenerator``.
        members: Which members, in upstream's order (each norm method's
            members in turn): a slice, or their positions in that order.

    Returns:
        The members' features, float32, of shape (n_members, n_rows +
        n_queries, n_columns), as upstream casts them for the network.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    flat = []
    for method, configs in generator.ensemble_configs_.items():
        flat += [(method, config[0]) for config in configs]
    chosen = (
        flat[members]
        if isinstance(members, slice)
        else [flat[member] for member in members]
    )
    return torch.stack(
        [views[method][:, shuffle] for method, shuffle in chosen]
    ).float()


def member_runs(
    members: Sequence[int] | None, n_runs: int, n_members: int
) -> list[int]:
    """The runs of a model's package that serve some members of a group.

    A package may run fewer members than the group serves, when the
    members would be alike: each run then stands for ``n_members /
    n_runs`` members in a row. A member is served by its run, so two
    members of one run give that run twice, and the group's combination
    counts each member once, as it does when every member runs.

    Where ``n_runs`` does not divide ``n_members``, some runs serve one
    member more than others, as Causilo 1.5's 8 runs do 10 members: a
    member drawn at random then falls on such a run more often than the
    pass of every member, which weights each run alike, reads it (2/10
    against 1/8). No weight undoes it, since a pass of one member is that
    member's run whatever its weight; only a draw of the runs themselves
    would. The validation that keeps a step reads every member.

    Args:
        members: The positions in the group of the members to run, in
            increasing order, as a hook of the pass (``_forward_group``)
            gets them, or None for every member.
        n_runs: The runs the package makes for the whole group.
        n_members: The members of the group.

    Returns:
        The run of each member, in the members' order; every run, in
        order, for None.
    """
    if members is None:
        return list(range(n_runs))
    return [member * n_runs // n_members for member in members]


# The n_points of the rank smoothing of the passes run in this context, or
# None for exact ranks: a context variable, so that a pass in another thread
# or task is never smoothed by this one.
_RANK_SMOOTHING: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "lazy_rank_smoothing", default=None
)

# The query cells times context values that one pass of the soft rank
# holds at once, about.
_SOFT_RANK_BUDGET = 1 << 24


@contextlib.contextmanager
def smoothed_ranks(n_points: int) -> Iterator[None]:
    """Smooths the ranks of query cells in the passes run inside.

    A backend whose network ranks the query cells (its
    ``ranking_versions``) reads :func:`rank_smoothing` in its forward pass
    and adds :func:`soft_rank_offsets` to its exact counts; the others
    ignore it.

    Args:
        n_points: The points of each path in every pass inside: the query
            rows of a pass are ``n_points`` blocks of the same rows, block
            ``k`` holding each row's ``k``-th point along its path. It is
            ``n_steps + 1`` for integrated gradients, whose paths start at
            the baseline, and 1 for a gradient at one point. It sets the
            bandwidth; see :func:`soft_rank_offsets`.

    Yields:
        Nothing; the smoothing ends when the block does.
    """
    token = _RANK_SMOOTHING.set(n_points)
    try:
        yield
    finally:
        _RANK_SMOOTHING.reset(token)


def rank_smoothing() -> int | None:
    """The ``n_points`` of the passes run now, or ``None`` for exact ranks."""
    return _RANK_SMOOTHING.get()


# Whether the passes in this context may encode a context that needs no
# gradient once; a context variable, so that each thread sets its own.
_CONSTANT_CONTEXT: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "lazy_constant_context", default=False
)


@contextlib.contextmanager
def constant_context() -> Iterator[None]:
    """Lets the passes inside hold a context that needs no gradient once.

    A backend whose network can encode the context rows apart from the
    query rows, through a cache of their attention keys and values, then
    runs them once without autograd, and the query rows against
    them, so that the graph of a pass holds the query rows alone. A pass
    whose context needs a gradient, or a backend without such a cache,
    runs as outside the block. The densities agree to float rounding.

    Yields:
        Nothing; the caching ends when the block does.
    """
    token = _CONSTANT_CONTEXT.set(True)
    try:
        yield
    finally:
        _CONSTANT_CONTEXT.reset(token)


def caches_constant_context() -> bool:
    """Whether the passes run now may hold a constant context once."""
    return _CONSTANT_CONTEXT.get()


def soft_rank_offsets(
    values: Any, edges: Any, below: Any, at_most: Any, n_points: int
) -> Any:
    """What smoothing adds to the exact midrank count of each query value.

    A network that ranks each query cell among the context's values of its
    column, as TabPFN v3.5 does, is a step function of the query. The exact
    count of a value ``v`` is the context rows strictly below it plus half
    of those equal to it, interpolated linearly inside a bucket that holds
    rows between two edges. Its steps are the ``m_k`` rows at each distinct
    edge ``e_k``, ``m_k H(v - e_k)`` with ``H(0) = 1/2``. The smoothed count
    replaces each step by ``m_k Phi((v - e_k) / h)``, so it is the exact
    count plus ``sum_k m_k (Phi(z_k) - H(z_k))``, which this returns. Its
    gradient is ``sum_k m_k phi(z_k) / h``, a kernel density of the
    context; it tends to the exact count as ``h`` goes to 0.

    The bandwidth of a cell is ``h = max(min(1/2, d / (2 m)) g, s / 2)``,
    where ``g`` is the median gap between consecutive distinct edges of the
    column, ``d`` their number, ``m = max(1, n_points - 1)`` the steps of
    the path, and ``s`` the largest step that the cell takes between
    consecutive points of its own path. So it depends on the cell's own
    path, is the same at each of its points, and depends on no other
    query. The interpretability guide (``docs/guide/interpretability.md``)
    gives the reason. A column of one distinct value has no gap to scale
    ``h`` by, and stays exact.

    The edges are constants, and so is the bandwidth: no gradient reaches
    them. The work is chunked so that about ``_SOFT_RANK_BUDGET`` pairs of
    a value and an edge are held at once, in the forward and in the
    backward pass.

    Args:
        values: The query values, a float torch tensor of shape
            (..., n_queries), the ``n_points`` points of each path
            ``n_queries / n_points`` apart, as :func:`smoothed_ranks`
            states.
        edges: Each column's edges, sorted, a torch tensor of shape
            (..., n_edges), with the leading shape of ``values``. An edge
            may repeat.
        below: The context rows strictly below each edge, of that shape.
        at_most: The context rows at most equal to each edge, of that
            shape.
        n_points: The points of each path among the queries.

    Returns:
        The offsets, in context rows, of the shape and dtype of
        ``values``.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    edges, below, at_most = (t.detach() for t in (edges, below, at_most))
    distinct = torch.ones_like(edges, dtype=torch.bool)
    distinct[..., 1:] = edges[..., 1:] != edges[..., :-1]
    n_distinct = distinct.sum(dim=-1, keepdim=True)
    # The gaps between consecutive distinct edges: a repeat's gap is 0.
    gaps = edges[..., 1:] - edges[..., :-1]
    median = torch.where(gaps > 0, gaps, torch.nan).nanmedian(
        dim=-1, keepdim=True
    )
    n_steps = max(1, n_points - 1)
    # Each path's largest step, of shape (..., n_queries / n_points).
    path = values.detach().unflatten(-1, (n_points, -1))
    if n_points > 1:
        step = path.diff(dim=-2).abs().amax(dim=-2)
    else:
        step = torch.zeros_like(path[..., 0, :])
    # Both halves are the h >= s / 2 of the Riemann bound in the guide.
    bandwidth = 0.5 * torch.maximum(
        (n_distinct / n_steps).clamp(max=1.0) * median.values, step
    )
    # A column of one value has no gap: its weights go to 0 and its
    # bandwidth to 1, so that its offset is 0 with a finite gradient.
    smooth = n_distinct > 1
    weights = torch.where(distinct & smooth, at_most - below, 0.0)
    bandwidth = torch.where(smooth, bandwidth, 1.0)
    return _soft_rank_function().apply(
        values,
        edges,
        weights,
        bandwidth.unsqueeze(-2).expand(path.shape).flatten(-2),
    )


def _soft_rank_chunks(values: Any, edges: Any) -> Iterator[slice]:
    """Slices of the last axis of ``values`` that fit the work budget."""
    size = max(1, _SOFT_RANK_BUDGET // max(1, math.prod(edges.shape)))
    for start in range(0, values.shape[-1], size):
        yield slice(start, start + size)


def _soft_rank_sums(
    values: Any,
    edges: Any,
    weights: Any,
    bandwidth: Any,
    derivative: bool,
) -> Any:
    """``sum_k w_k (Phi(z_k) - H(z_k))``, or ``sum_k w_k phi(z_k)``, chunked.

    Args:
        values: Query values, shape (..., n_queries).
        edges: Edges, shape (..., n_edges).
        weights: Each edge's weight, shape (..., n_edges).
        bandwidth: Each query value's bandwidth, shape (..., n_queries).
        derivative: Whether to sum ``phi(z)`` in place of the steps'
            offsets.

    Returns:
        The sums, of the shape of ``values``.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    out = torch.empty_like(values)
    for chunk in _soft_rank_chunks(values, edges):
        z = values[..., chunk, None] - edges[..., None, :]
        z /= bandwidth[..., chunk, None]
        if derivative:
            terms = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        else:
            terms = torch.special.ndtr(z) - 0.5 * (torch.sign(z) + 1.0)
        out[..., chunk] = (terms * weights[..., None, :]).sum(-1)
    return out


@functools.cache
def _soft_rank_function() -> Any:
    """The autograd function of :func:`soft_rank_offsets`, built once."""
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    class SoftRankOffsets(torch.autograd.Function):
        """The offsets, chunked, without holding the pairs for backward."""

        @staticmethod  # noqa: GS011 - torch's autograd API.
        def forward(
            ctx: Any, values: Any, edges: Any, weights: Any, bandwidth: Any
        ) -> Any:
            ctx.save_for_backward(values, edges, weights, bandwidth)
            return _soft_rank_sums(
                values, edges, weights, bandwidth, derivative=False
            )

        @staticmethod  # noqa: GS011 - torch's autograd API.
        def backward(ctx: Any, grad: Any) -> tuple[Any, None, None, None]:
            values, edges, weights, bandwidth = ctx.saved_tensors
            slope = _soft_rank_sums(
                values, edges, weights, bandwidth, derivative=True
            )
            return grad * slope / bandwidth, None, None, None

    return SoftRankOffsets


class _OnGrid:
    """Gives a torch density :meth:`on_grid` from its ``_bin_densities``."""

    def _bin_densities(self, grid: grid_lib.Grid) -> Any:
        """The mass in each bin of ``grid`` over its width, unnormalized."""
        raise NotImplementedError

    def on_grid(self, grid: grid_lib.Grid) -> Any:
        """Densities on ``grid``, as the numpy twin's ``on_grid`` gives them.

        Args:
            grid: The grid to put the densities on.

        Returns:
            Normalized densities, a float64 torch tensor on the CPU of
            shape (n_rows, grid.n_bins).
        """
        return metrics._normalized(  # noqa: SLF001 - Grid.normalize's code.
            grid.centers, grid.histogram_edges, self._bin_densities(grid)
        )

    def crps(self, y: Any, grid: grid_lib.Grid) -> Any:
        """Each row's CRPS on ``grid``, as :func:`lazy.metrics.crps` gives it.

        Args:
            y: One finite value per row, shape (n_rows,).
            grid: The grid the densities are put on.

        Returns:
            The CRPS of each row, in the target's units, a float64 torch
            tensor on the CPU of shape (n_rows,), on the autograd graph.
        """
        return metrics._row_terms(  # noqa: SLF001 - the metric registry, for torch too.
            np.asarray(y, dtype=np.float64), grid, self.on_grid(grid), ["crps"]
        )[1]["crps"]


@dataclasses.dataclass(frozen=True)
class TorchHistogram(_OnGrid):
    """Probability masses over fixed buckets, as a torch tensor.

    Attributes:
        edges: The bucket edges in the target's units, non-decreasing, shape
            (n_buckets + 1,), float64.
        log_masses: The log-probability of each bucket for each row, a
            torch tensor of shape (n_rows, n_buckets) that may carry
            gradients.
    """

    edges: _typing.FloatArray
    log_masses: Any

    def log_prob(self, y: Any) -> Any:
        """The log-density of each row at its own value.

        The density inside a bucket is its mass over its width, as in
        :meth:`lazy.distributions.HistogramDistribution.pdf`; the last edge
        belongs to the last bucket, and the log-density is ``-inf`` outside
        the buckets and in a zero-width bucket.

        Args:
            y: One value per row, shape (n_rows,), a torch tensor or array.

        Returns:
            The log-densities, a float64 torch tensor on the CPU, of shape
            (n_rows,).

        Raises:
            ValueError: If ``y`` does not have one value per row.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        values = torch.as_tensor(y).detach().cpu().double().numpy()
        if values.shape != (self.log_masses.shape[0],):
            raise ValueError(
                f"y must have one value per row, shape "
                f"({self.log_masses.shape[0]},); got {values.shape}"
            )
        index = distributions._closed_bucket(self.edges, values)  # noqa: SLF001 - HistogramDistribution.pdf's rule.
        widths = np.diff(self.edges)
        inside = (index >= 0) & (index < widths.size)
        index = np.clip(index, 0, widths.size - 1)
        index_t = torch.as_tensor(index, device=self.log_masses.device)
        # On the CPU from here, in float64, which an Apple GPU lacks.
        rows = self.log_masses.gather(1, index_t[:, None])[:, 0].cpu().double()
        log_widths = np.log(np.where(widths[index] > 0, widths[index], 1.0))
        # An empty bucket's log-mass is -inf, whose gradient would be NaN.
        valid = torch.as_tensor(inside & (widths[index] > 0)) & rows.isfinite()
        return torch.where(valid, rows - torch.as_tensor(log_widths), -math.inf)

    def _probabilities(self) -> Any:
        """The masses, each row renormalized, a float64 tensor on the CPU.

        As :attr:`lazy.distributions.HistogramDistribution.probabilities`
        gives them for ``exp(log_masses)``.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        masses = torch.exp(self.log_masses.cpu().double())
        return distributions._probabilities(masses, np.diff(self.edges))  # noqa: SLF001 - HistogramDistribution's code.

    def _bin_densities(self, grid: grid_lib.Grid) -> Any:
        """HistogramDistribution's unnormalized densities on ``grid``."""
        return distributions._histogram_bin_densities(  # noqa: SLF001 - HistogramDistribution's code.
            self.edges, self._probabilities(), grid.edges
        )

    def mean(self) -> Any:
        """The mean of each row, a float64 tensor on the CPU, (n_rows,)."""
        return distributions._histogram_mean(self.edges, self._probabilities())  # noqa: SLF001 - HistogramDistribution's code.


@dataclasses.dataclass(frozen=True)
class TorchMixture(_OnGrid):
    """A weighted mixture of densities, as a model pools its parts.

    Attributes:
        parts: The components, each with :meth:`log_prob`.
        weights: Their weights, summing to 1, shape (n_parts,).
    """

    parts: tuple[TorchDensity, ...]
    weights: _typing.FloatArray

    def log_prob(self, y: Any) -> Any:
        """The log-density of each row at its own value.

        Args:
            y: One value per row, shape (n_rows,), a torch tensor or array.

        Returns:
            The log-densities, a float64 torch tensor of shape (n_rows,).
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        terms = torch.stack([part.log_prob(y) for part in self.parts])
        log_weights = torch.log(torch.as_tensor(self.weights))
        return torch.logsumexp(terms + log_weights[:, None], dim=0)

    def _bin_densities(self, grid: grid_lib.Grid) -> Any:
        """The parts' unnormalized densities on ``grid``, weighted.

        :meth:`on_grid` normalizes their sum, as
        :meth:`lazy.distributions.MixtureDistribution.on_grid` does.
        """
        return _arrays.weighted_total(
            self.weights,
            (part._bin_densities(grid) for part in self.parts),  # noqa: SLF001 - one implementation.
        )

    def mean(self) -> Any:
        """The mean of each row, a float64 tensor on the CPU, (n_rows,)."""
        return _arrays.weighted_total(
            self.weights, (part.mean() for part in self.parts)
        )


@dataclasses.dataclass(frozen=True)
class TorchQuantiles(_OnGrid):
    """Values at fixed quantile levels, as a torch tensor.

    Its density is :meth:`lazy.distributions.QuantileDistribution.pdf`'s,
    on the graph.

    Attributes:
        levels: The cumulative probabilities, increasing inside [0, 1],
            shape (n_levels,).
        locs: The value at each level for each row, a float64 torch tensor
            of shape (n_rows, n_levels) that may carry gradients; made
            non-decreasing on construction, as the numpy class makes them.
    """

    levels: _typing.FloatArray
    locs: Any

    def __post_init__(self) -> None:
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        object.__setattr__(
            self, "locs", torch.cummax(self.locs.double(), dim=1).values
        )

    @classmethod
    def average(
        cls, parts: list[TorchQuantiles], weights: _typing.FloatArray
    ) -> TorchQuantiles:
        """The weighted average of quantile functions.

        Args:
            parts: Densities at the same levels, with the same rows.
            weights: Their weights, summing to 1, shape (n_parts,).

        Returns:
            The average, as
            :meth:`lazy.distributions.QuantileDistribution.average` gives.

        Raises:
            ValueError: If the parts' levels differ.
        """
        if any(not np.array_equal(p.levels, parts[0].levels) for p in parts):
            raise ValueError("every part must share the same levels")
        locs = sum(
            float(w) * part.locs for part, w in zip(parts, weights, strict=True)
        )
        return cls(parts[0].levels, locs)

    @classmethod
    def trimmed_average(
        cls, parts: list[TorchQuantiles], trim_fraction: float
    ) -> TorchQuantiles:
        """The trimmed mean of quantile functions.

        Args:
            parts: Densities at the same levels, with the same rows.
            trim_fraction: The fraction of parts dropped from each tail, in
                [0, 0.5).

        Returns:
            The trimmed mean, as
            :meth:`lazy.distributions.QuantileDistribution.trimmed_average`
            gives it, to the bit: the kept parts are summed one after
            another, as numpy sums them over the first axis, and the sum is
            divided by their number.

        Raises:
            ValueError: If the parts' levels differ.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        if any(not np.array_equal(p.levels, parts[0].levels) for p in parts):
            raise ValueError("every part must share the same levels")
        locs = torch.stack([part.locs for part in parts])
        cut = int(trim_fraction * len(parts))
        if cut > 0:
            locs = torch.sort(locs, dim=0).values[cut : len(parts) - cut]
        kept = locs.unbind(dim=0)
        return cls(
            parts[0].levels, functools.reduce(operator.add, kept) / len(kept)
        )

    def log_prob(self, y: Any) -> Any:
        """The log-density of each row at its own value.

        Args:
            y: One value per row, shape (n_rows,), a torch tensor or array.

        Returns:
            The log-densities, a float64 torch tensor on the CPU, of shape
            (n_rows,).

        Raises:
            ValueError: If ``y`` does not have one value per row.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        locs = self.locs.cpu()
        values = torch.as_tensor(y).detach().cpu().double().numpy()
        if values.shape != (locs.shape[0],):
            raise ValueError(
                f"y must have one value per row, shape ({locs.shape[0]},); "
                f"got {values.shape}"
            )
        mass, gap = distributions._quantile_pieces(  # noqa: SLF001 - QuantileDistribution.pdf's rule.
            np.asarray(self.levels, dtype=np.float64),
            locs.detach().numpy(),
            values[:, None],
        )
        mass, left = mass[:, 0], torch.as_tensor(gap[:, 0])
        rows = torch.arange(len(values))
        width = locs[rows, left + 1] - locs[rows, left]
        valid = torch.as_tensor(mass > 0) & (width > 0)
        log_mass = torch.log(torch.as_tensor(mass))
        return torch.where(
            valid,
            log_mass - torch.log(torch.where(valid, width, 1.0)),
            -math.inf,
        )

    def _bin_densities(self, grid: grid_lib.Grid) -> Any:
        """QuantileDistribution's unnormalized densities on ``grid``."""
        return distributions._quantile_bin_densities(  # noqa: SLF001 - QuantileDistribution's code.
            np.asarray(self.levels, dtype=np.float64),
            self.locs.cpu(),
            grid.edges,
        )

    def mean(self) -> Any:
        """The mean of each row, a float64 tensor on the CPU, (n_rows,)."""
        return distributions._quantile_mean(  # noqa: SLF001 - QuantileDistribution's code.
            np.asarray(self.levels, dtype=np.float64), self.locs.cpu()
        )


@dataclasses.dataclass(frozen=True)
class TorchCategorical:
    """Each row's class probabilities, held as torch log-probabilities.

    The torch twin of :class:`lazy.distributions.CategoricalDistribution`,
    for a loss or an attribution through a classifier. Labels are codes,
    the columns of :attr:`log_probabilities`.

    Attributes:
        log_probabilities: Each row's log-probability of each class, up to
            a constant per row (logits are accepted), a torch tensor of
            shape (n_rows, n_classes) that may carry gradients.
        ordered: Whether the classes carry a natural order, permitting
            :meth:`rps`.
    """

    log_probabilities: Any
    ordered: bool = False

    def _normalized(self) -> Any:
        """The log-probabilities, each row normalized, float64 on the CPU."""
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        raw = self.log_probabilities.cpu().double()
        finite = raw.isfinite()
        # Keep absent classes (-inf) out of arithmetic so gradients stay finite.
        safe = torch.where(finite, raw, 0.0)
        masked = torch.where(finite, safe, -math.inf)
        peak = masked.max(dim=1, keepdim=True).values
        peak = torch.where(peak.isfinite(), peak, 0.0)
        shifted = torch.where(finite, safe - peak, 0.0)
        summed = torch.where(finite, shifted.exp(), 0.0).sum(
            dim=1, keepdim=True
        )
        log_z = torch.log(
            torch.where(finite.any(dim=1, keepdim=True), summed, 1.0)
        )
        return torch.where(finite, shifted - log_z, -math.inf)

    @classmethod
    def mixture(
        cls,
        parts: Sequence[TorchCategorical],
        weights: _typing.FloatArray | None = None,
        *,
        ordered: bool = False,
    ) -> TorchCategorical:
        """Weighted mixture of categorical distributions on the K-simplex.

        Args:
            parts: Component :class:`TorchCategorical` objects of the same
                shape.
            weights: Component weights summing to 1, shape (n_parts,), or
                None for an equal mixture.
            ordered: Whether the pooled classes are ordered.

        Returns:
            The pooled :class:`TorchCategorical` in normalized log-space.

        Raises:
            ValueError: If ``parts`` is empty or ``weights`` does not match.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        if not parts:
            raise ValueError("parts must contain at least one distribution")
        if weights is not None:
            w = np.asarray(weights, dtype=np.float64)
            if w.shape != (len(parts),):
                raise ValueError(
                    f"weights must have shape ({len(parts)},), got {w.shape}"
                )
            if not np.isfinite(w).all() or (w < 0.0).any() or w.sum() <= 0.0:
                raise ValueError(
                    "weights must be finite, non-negative and sum to > 0"
                )
            keep = [
                (part, float(weight))
                for part, weight in zip(parts, w, strict=True)
                if weight > 0.0
            ]
        else:
            keep = [(part, 1.0 / len(parts)) for part in parts]
        normalized = [part._normalized() for part, _ in keep]  # noqa: SLF001
        if len(normalized) == 1:
            return cls(normalized[0], ordered=ordered)
        log_weights = torch.as_tensor(
            np.log(np.array([weight for _, weight in keep], dtype=np.float64))
        )[:, None, None]
        terms = torch.stack(normalized) + log_weights
        finite = terms.isfinite()
        any_finite = finite.any(dim=0)
        safe = torch.where(finite, terms, 0.0)
        peak = (
            torch.where(finite, safe, -math.inf).max(dim=0, keepdim=True).values
        )
        peak = torch.where(any_finite.unsqueeze(0), peak, 0.0)
        summed = torch.where(finite, (safe - peak).exp(), 0.0).sum(dim=0)
        safe_log = peak.squeeze(0) + torch.log(
            torch.where(any_finite, summed, 1.0)
        )
        return cls(
            torch.where(any_finite, safe_log, -math.inf), ordered=ordered
        )

    def _codes(self, codes: Any) -> _typing.IntArray:
        """``codes`` as a numpy array, checked to be one class per row."""
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        values = torch.as_tensor(codes).detach().cpu().numpy()
        n_rows, n_classes = self.log_probabilities.shape
        if (
            values.shape != (n_rows,)
            or not ((values >= 0) & (values < n_classes)).all()
        ):
            raise ValueError(
                f"codes must be one class in [0, {n_classes}) per row, shape "
                f"({n_rows},); got {values.shape}"
            )
        return values.astype(np.intp)

    def probabilities(self) -> Any:
        """Each row's probabilities, a float64 tensor on the CPU, (n, K)."""
        return self._normalized().exp()

    def log_prob(self, codes: Any) -> Any:
        """Each row's log-probability of its own class: minus the log loss.

        Args:
            codes: One class per row, in [0, n_classes), shape (n_rows,).

        Returns:
            The log-probabilities, a float64 torch tensor on the CPU, of
            shape (n_rows,).

        Raises:
            ValueError: If ``codes`` is not one class per row.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        index = torch.as_tensor(self._codes(codes))
        rows = self._normalized().gather(1, index[:, None])[:, 0]
        # Absent class log-probability is -inf; keep its gradient zero.
        return torch.where(rows.isfinite(), rows, -math.inf)

    def brier(self, codes: Any) -> Any:
        """Each row's Brier score, as :func:`lazy.metrics.brier_score`'s.

        Args:
            codes: One class per row, in [0, n_classes), shape (n_rows,).

        Returns:
            The scores, a float64 torch tensor on the CPU, of shape
            (n_rows,), on the autograd graph.

        Raises:
            ValueError: If ``codes`` is not one class per row.
        """
        return metrics._class_terms(  # noqa: SLF001 - the class scores, for torch too.
            self.probabilities(), self._codes(codes), ["brier"]
        )["brier"]

    def rps(self, codes: Any) -> Any:
        """Each row's ranked probability score, ordinal classes only.

        Args:
            codes: One class per row, in [0, n_classes), shape (n_rows,).

        Returns:
            The RPS values, a float64 torch tensor on the CPU, of shape
            (n_rows,), on the autograd graph.

        Raises:
            TypeError: If the classes are nominal rather than ordered.
            ValueError: If ``codes`` is not one class per row.
        """
        if not self.ordered:
            raise TypeError(
                "rps needs ordered classes, and these are nominal; "
                "brier or log_prob works for nominal classes"
            )
        return metrics._class_terms(  # noqa: SLF001 - the class scores, for torch too.
            self.probabilities(), self._codes(codes), ["rps"]
        )["rps"]

    def reweighted(self, weights: npt.ArrayLike) -> TorchCategorical:
        """Bayes prior reweighting matching ``_calibration.reweight_prior``.

        Args:
            weights: Finite non-negative per-class factors summing to > 0,
                shape (n_classes,).

        Returns:
            A normalized :class:`TorchCategorical` reweighted by ``weights``.

        Raises:
            ValueError: If ``weights`` has invalid shape, sign or sum.
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        normalized = self._normalized()
        n_classes = normalized.shape[1]
        w = np.asarray(weights, dtype=np.float64)
        if w.ndim != 1 or w.size != n_classes:
            raise ValueError(
                f"weights must have shape ({n_classes},), got {w.shape}"
            )
        if not np.isfinite(w).all() or (w < 0.0).any():
            raise ValueError("weights must be finite and non-negative")
        if float(w.sum()) <= 0.0:
            raise ValueError("weights must have a positive sum")
        if n_classes <= 1:
            return TorchCategorical(normalized, ordered=self.ordered)
        positive = w > 0.0
        with np.errstate(divide="ignore"):
            log_w = np.where(positive, np.log(np.where(positive, w, 1.0)), 0.0)
        log_w_t = torch.as_tensor(log_w)
        positive_t = torch.as_tensor(positive)
        valid = positive_t[None, :] & torch.isfinite(normalized)
        shifted = torch.where(valid, normalized + log_w_t[None, :], -math.inf)
        has_mass = torch.isfinite(shifted).any(dim=1, keepdim=True)
        if not bool(has_mass.all()):
            fallback = torch.log_softmax(
                torch.where(positive_t, log_w_t, -math.inf), dim=0
            ).expand_as(shifted)
            shifted = torch.where(has_mass, shifted, fallback)
        return TorchCategorical(
            TorchCategorical(shifted, ordered=self.ordered)._normalized(),  # noqa: SLF001
            ordered=self.ordered,
        )


TorchDensity = TorchHistogram | TorchMixture | TorchQuantiles
"""A density on torch's autograd graph, with ``log_prob``, ``on_grid`` and
``mean``."""

TorchDistribution = TorchDensity | TorchCategorical
"""Continuous density or categorical distribution on torch's autograd graph."""
