# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""LimiX's per-member feature preprocessing, fitted on the context alone.

Upstream's ``LimiXPredictor`` builds each ensemble member a pipeline --
drop constant columns, rebalance the feature distributions (a power or
quantile transform, optionally with the original columns and SVD components
appended), encode categoricals, shuffle the columns -- fits it on the
context rows, and applies it to the context and the queries. Here every step
is fitted on the context alone too and then applied to any rows, so a
query's features depend on no other query's, with one exception: when any
value of a batch overflows a power member's transform, upstream clips every
value of that batch to the context's range and transforms it again. The
distribution and shuffle steps are upstream's own classes, seeded exactly as
upstream seeds them; the column filter is upstream's rule with missing
values ignored; there is no categorical detection or encoding, as every
feature is numeric. :meth:`MemberPipeline.forward` gives a member's views on
torch's graph, for the differentiable pass: upstream's values, with the
gradient of the same steps written in torch.

Each member is described by a *token* naming its rebalancing step (see
:data:`PIPELINES`). :data:`RECIPE` pins LimiX-2's first regression recipe,
upstream's default until its commit 8f03878 made a recipe of 32 members the
default and kept this one as
``ldm_limix/config/reg_default_noretrieval_v2_lagacy.json``, and the
predictor settings around it, written out so that the installed LimiX cannot
change them.

Typical usage example:

  seeds = member_seeds(seed=0, n_members=8)
  pipeline = MemberPipeline("auto_power", seeds[0], shuffle=True).fit(context)
  prepared = pipeline.transform(queries)
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
import random
import types
from typing import Any

import numpy as np

from lazy import _typing
from lazy.models import _differentiable
from lazy.models import _limix_source

__all__ = [
    "NATIVE_TRANSFORMS",
    "PIPELINES",
    "RECIPE",
    "MemberPipeline",
    "Recipe",
    "auto_tokens",
    "member_seeds",
]


@dataclasses.dataclass(frozen=True)
class Recipe:
    """LimiX-2's own regression recipe, written out here rather than read.

    Every setting of upstream's ``LimiXPredictor`` that shapes a regression
    prediction under ``transforms="auto"``, copied from LimiX at
    :data:`lazy.models._limix_source.LIMIX_COMMIT`: the ensemble from
    ``ldm_limix/config/reg_default_noretrieval_v2_lagacy.json`` and the rest
    from ``ldm_limix/inference/v2_0/predictor.py``. A different upstream
    release changes nothing here.

    Attributes:
        pipelines: Each member pipeline's ``RebalanceFeatureDistribution``
            settings, by token. Every pipeline then shuffles its columns
            (``FeatureShuffler(mode="shuffle")``); its categorical encoder
            has nothing to encode, as every feature is numeric.
        block: The config's members in order, as tokens.
        seeds_per_member: Seeds upstream draws per member
            (``preprocess_num``), one per possible step.
        rebalance_step: The rebalancing step's position in a member's
            pipeline (after the column filter), which picks its seed.
        shuffle_step: The shuffler's position (after the categorical
            encoder), which picks its seed.
        softmax_temperature: The temperature on the bucket logits
            (``LimiXPredictor``'s default).
        target_ddof: The degrees of freedom of the target's standard
            deviation, by which the context targets are standardized (a zero
            one is replaced by 1).
    """

    pipelines: Mapping[str, Mapping[str, Any]]
    block: tuple[str, ...]
    seeds_per_member: int
    rebalance_step: int
    shuffle_step: int
    softmax_temperature: float
    target_ddof: int


RECIPE = Recipe(
    pipelines=types.MappingProxyType(
        {
            # Uniform quantiles (n // 5 of them), after the original columns,
            # then TruncatedSVD components of the two.
            "auto_quantile": {
                "worker_tags": ["quantile_uniform_all_data"],
                "discrete_flag": False,
                "original_flag": True,
                "svd_tag": "svd",
            },
            # Yeo-Johnson (upstream's RobustPowerTransformer), missing values
            # imputed to the mean, standardized again.
            "auto_power": {
                "worker_tags": ["power"],
                "discrete_flag": False,
                "original_flag": False,
                "svd_tag": None,
            },
        }
    ),
    block=("auto_quantile",) * 4 + ("auto_power",) * 4,
    seeds_per_member=10,
    rebalance_step=1,
    shuffle_step=3,
    softmax_temperature=0.9,
    target_ddof=1,
)
"""The pinned recipe; see :class:`Recipe`. Upstream's default before 8f03878."""

PIPELINES: dict[str, Mapping[str, Any]] = {
    "none": {"worker_tags": [None], "original_flag": False, "svd_tag": None},
    # Identical columns twice: their order does not matter.
    "none+original": {
        "worker_tags": [None],
        "original_flag": True,
        "svd_tag": None,
    },
    # n // 5 quantiles (at least two) of all context rows, as the
    # vocabulary's quantile_uniform.
    "quantile_uniform": {
        "worker_tags": ["quantile_uniform_all_data"],
        "original_flag": False,
        "svd_tag": None,
    },
    **RECIPE.pipelines,
}
"""Upstream ``RebalanceFeatureDistribution`` settings per token: the members of
upstream's recipe, and the vocabulary transforms LimiX implements exactly as
:mod:`lazy.models._transforms` defines them. Those are only three. LimiX's
``quantile`` keeps n // 5 quantiles (the vocabulary's, up to 1,000), its
``robust`` scales to unit variance, its ``power`` imputes missing values to the
mean and standardises twice, and its ``+original`` puts the original columns
first (the vocabulary's last), so every other transform is scaffolded, ahead of
the ``"none"`` pipeline.
"""

NATIVE_TRANSFORMS: dict[str, str] = {
    name: name for name in PIPELINES if name not in RECIPE.pipelines
}
"""Vocabulary transform name to token, for the transforms LimiX has."""


def auto_tokens(n_members: int) -> tuple[str, ...]:
    """The recipe's pipelines for an ensemble of any size, member by member.

    Whole blocks of upstream's eight members, in upstream's order, then any
    remainder split between the two pipelines, quantile members first and
    one more of them when the remainder is odd. So 8, 16, 32 members are
    upstream's recipe repeated, and fewer than eight keep its mix: three
    members are two quantile and one power.

    Args:
        n_members: The ensemble's size.

    Returns:
        One token per member, in member order.

    Examples:
        >>> auto_tokens(3)
        ('auto_quantile', 'auto_quantile', 'auto_power')
    """
    # The block is the quantile members, then the power ones.
    quantile, power = RECIPE.block[0], RECIPE.block[-1]
    blocks, rest = divmod(n_members, len(RECIPE.block))
    n_quantile = -(-rest // 2)
    return (
        RECIPE.block * blocks
        + (quantile,) * n_quantile
        + (power,) * (rest - n_quantile)
    )


def member_seeds(seed: int, n_members: int) -> list[tuple[int, int]]:
    """Each member's (rebalance, shuffle) seeds, as upstream derives them.

    Upstream seeds Python's ``random`` with the predictor's seed and draws
    ten integers per member; step ``j`` of member ``i`` takes draw
    ``10 * i + j``. A private ``random.Random`` gives the same draws without
    touching the global generator.

    Args:
        seed: The group's seed.
        n_members: How many members it serves.

    Returns:
        One ``(rebalance_seed, shuffle_seed)`` pair per member.

    Examples:
        >>> member_seeds(0, 2)
        [(6890, 4242), (3578, 2281)]
    """
    rng = random.Random(seed)
    per_member = RECIPE.seeds_per_member
    draws = [rng.randint(0, 10_000) for _ in range(n_members * per_member)]
    return [
        (
            draws[per_member * i + RECIPE.rebalance_step],
            draws[per_member * i + RECIPE.shuffle_step],
        )
        for i in range(n_members)
    ]


class MemberPipeline:
    """One member's preprocessing, fitted on the context and then reused.

    Args:
        token: The rebalancing step, a key of :data:`PIPELINES`.
        seeds: The member's ``(rebalance, shuffle)`` seeds.
        shuffle: Whether the member permutes its columns (upstream's
            ``FeatureShuffler`` in ``"shuffle"`` mode).

    Attributes:
        keep_: Which input columns carry information on the context.
        n_features_out_: How many columns the network sees.
    """

    def __init__(
        self, token: str, seeds: tuple[int, int], *, shuffle: bool
    ) -> None:
        if token not in PIPELINES:
            raise ValueError(
                f"unknown LimiX pipeline {token!r}; known: {sorted(PIPELINES)}"
            )
        self.token = token
        self.seeds = seeds
        self.shuffle = shuffle

    def fit(self, context: _typing.FloatArray) -> MemberPipeline:
        """Fits every step on the context rows.

        Args:
            context: Context features, shape (n_rows, n_features); NaN marks
                a missing value.

        Returns:
            This pipeline, fitted.

        Raises:
            ValueError: If every column is constant or missing on the
                context.
        """
        preprocess = _limix_source.load().preprocess
        # Upstream's rule -- drop a constant column, and an all-missing one
        # -- on the context, with missing values ignored: the network fills
        # them with the context mean, so a column constant apart from them is
        # constant on the context. A LimiX source before commit a917fa0
        # decides such a column's validity over the context and queries
        # together (rescaling every column of its group by how many are
        # valid), which would make a query's input depend on the other
        # queries in its chunk.
        missing = np.isnan(context)
        lowest = np.where(missing, np.inf, context).min(axis=0)
        highest = np.where(missing, -np.inf, context).max(axis=0)
        self.keep_ = lowest < highest
        if not self.keep_.any():
            raise ValueError(
                "every feature is constant or missing on the context"
            )
        kept = context[:, self.keep_]
        rebalance_seed, shuffle_seed = self.seeds
        self._rebalance = preprocess.RebalanceFeatureDistribution(
            **PIPELINES[self.token], enable_parallel=False
        )
        self._rebalance.fit(kept, [], rebalance_seed)
        rebalanced, _ = self._rebalance.transform(kept)
        self._shuffler = preprocess.FeatureShuffler(
            mode="shuffle" if self.shuffle else None
        )
        self._shuffler.fit(rebalanced, [], shuffle_seed)
        self.n_features_out_ = int(rebalanced.shape[1])
        return self

    def forward(self, context: Any, query: Any) -> tuple[Any, Any]:
        """The member's view of both tables, on torch's graph.

        Each view's values are :meth:`transform`'s, upstream's to the bit;
        their gradient is that of the same steps written in torch
        (:func:`_rebalanced`), whose statistics are fitted on ``context``
        on the graph, so that the gradient follows a context that moves. A
        missing value gets no gradient.

        Args:
            context: Context features, a float64 torch tensor on the CPU of
                shape (n_rows, n_features), ``NaN`` where a value is
                missing. The pipeline must be fitted on its values.
            query: Query features, the same, of shape (n_queries,
                n_features).

        Returns:
            A tuple (context, query) of the views, float64, of shapes
            (n_rows, ``n_features_out_``) and (n_queries,
            ``n_features_out_``).
        """
        import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

        keep = torch.as_tensor(self.keep_)
        values = [self.transform(context.detach().numpy())]
        before = _clip_count(self._rebalance)
        values.append(self.transform(query.detach().numpy()))
        clipped = _clip_count(self._rebalance) > before
        order = torch.as_tensor(self._shuffler.feature_indices)
        graphs = _rebalanced(
            self._rebalance, context[:, keep], query[:, keep], clipped
        )
        context, query = (
            _differentiable.pinned(
                value, torch.where(graph.isfinite(), graph, 0.0)[:, order]
            )
            for value, graph in zip(values, graphs, strict=True)
        )
        return context, query

    def transform(self, features: _typing.FloatArray) -> _typing.FloatArray:
        """Applies the fitted steps to any rows.

        Args:
            features: Features in the context's columns, shape
                (n_rows, n_features).

        Returns:
            The member's view, shape (n_rows, ``n_features_out_``).
        """
        rebalanced, _ = self._rebalance.transform(features[:, self.keep_])
        shuffled, _ = self._shuffler.transform(rebalanced)
        return np.asarray(shuffled, dtype=np.float64)


def _rebalanced(
    rebalance: Any, context: Any, query: Any, clipped: bool
) -> tuple[Any, Any]:
    """Upstream's fitted ``RebalanceFeatureDistribution``, on the graph.

    Its ``ColumnTransformer`` puts side by side, in its order, the original
    columns (``"original"``), and the columns as they are (a ``None`` tag),
    quantile-transformed (:func:`_quantiles`) or power-transformed
    (:func:`_powered`); its SVD components of those, if any, follow
    (:func:`_components`). Every statistic is fitted on ``context``.

    Args:
        rebalance: The step, fitted on ``context``'s values.
        context: The kept context columns, a float64 torch tensor of shape
            (n_rows, n_kept).
        query: The kept query columns, of shape (n_queries, n_kept).
        clipped: Whether upstream's power transform clipped the queries to
            the context's range, as it does when one overflows.

    Returns:
        A tuple (context, query) of the step's output, unshuffled, ``NaN``
        where it is missing.

    Raises:
        NotImplementedError: For a tag that no pipeline here uses.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    worker, components = rebalance.worker, None
    if rebalance.svd_n_comp > 0:
        components = worker.named_steps["svd_worker"].transformer_list[1][1]
        worker = worker.named_steps["worker"]
    parts = []
    for name, transformer, columns in worker.transformers_:
        if not len(columns):
            continue
        if name in ("original", "feat_transform_None"):
            parts.append((context, query))
        elif name == "feat_transform_quantile_uniform_all_data":
            parts.append(_quantiles(context, query, transformer))
        elif name == "feat_transform_power":
            parts.append(_powered(context, query, transformer, clipped))
        else:
            raise NotImplementedError(f"no pass for LimiX's {name!r}")
    context, query = (torch.cat(tables, dim=1) for tables in zip(*parts))
    if components is None:
        return context, query
    extra, extra_query = _components(context, query, components)
    return (
        torch.cat([context, extra], dim=1),
        torch.cat([query, extra_query], dim=1),
    )


def _quantiles(context: Any, query: Any, fitted: Any) -> tuple[Any, Any]:
    """Upstream's uniform ``QTx`` (sklearn's quantile transform), on the graph.

    Each column's knots are numpy's linear percentiles of its present
    context values at the fit's references, made non-decreasing; a value
    maps to the mean of the linear interpolation between them from below
    and from above, 0 at the lowest knot and 1 at the highest, and a
    missing value stays missing.

    Args:
        context: The context columns, a float64 torch tensor of shape
            (n_rows, n_columns).
        query: The query columns, of shape (n_queries, n_columns).
        fitted: Upstream's ``QTx``, fitted on ``context``'s values.

    Returns:
        A tuple (context, query) of the transformed columns.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    levels = torch.as_tensor(fitted.references_, dtype=context.dtype)
    knots = torch.nanquantile(context, levels, dim=0).cummax(dim=0).values
    knots = _differentiable.pinned(fitted.quantiles_, knots)

    def transformed(x: Any) -> Any:
        """One table's columns, transformed."""
        missing = x.isnan()
        x = torch.where(missing, knots[0].detach(), x)
        out = 0.5 * (
            _interpolated(x, knots, levels)
            - _interpolated(-x, -knots.flip(0), -levels.flip(0))
        )
        out = torch.where(x == knots[-1], 1.0, out)
        out = torch.where(x == knots[0], 0.0, out)
        return torch.where(missing, torch.nan, out)

    return transformed(context), transformed(query)


def _interpolated(x: Any, knots: Any, levels: Any) -> Any:
    """``np.interp`` of each column of ``x`` on its knots, on the graph.

    The knots that bracket each value are found in numpy, as ``np.interp``
    finds them; the gradient passes through the value and those knots.

    Args:
        x: Values, a float64 torch tensor of shape (n_rows, n_columns),
            with no missing value.
        knots: Each column's knots, non-decreasing, of shape (n_knots,
            n_columns).
        levels: The value at each knot, increasing, of shape (n_knots,).

    Returns:
        The interpolated values, of the shape of ``x``: the first or last
        level outside the knots.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    values, edges = x.detach().numpy(), knots.detach().numpy()
    found = [
        np.searchsorted(edges[:, j], values[:, j], side="right") - 1
        for j in range(values.shape[1])
    ]
    index = torch.as_tensor(np.stack(found, axis=1).clip(0, len(edges) - 2))
    inside = torch.as_tensor((values >= edges[0]) & (values < edges[-1]))
    low, high = knots.gather(0, index), knots.gather(0, index + 1)
    # Inside, a value's knots are apart; outside, a stand-in width keeps
    # the unused slope finite.
    slope = (levels[index + 1] - levels[index]) / torch.where(
        inside, high - low, 1.0
    )
    out = slope * (x - low) + levels[index]
    return torch.where(
        inside, out, torch.where(x < knots[0], levels[0], levels[-1])
    )


def _powered(
    context: Any, query: Any, fitted: Any, clipped: bool
) -> tuple[Any, Any]:
    """Upstream's ``"power"`` worker, on the graph.

    Its steps: upstream's ``RobustPowerTransformer``, sklearn's
    Yeo-Johnson power of each column then a standardization, except that
    a column the fit marked to revert keeps its values; the missing values
    filled by the means of the context's transformed columns; a
    standardization again. The fit's steps after the power are fitted on
    the transformed context before any column reverts, as upstream's
    pipeline fits them. The powers are the fit's, with the gradient of
    their fit (:func:`lazy.models._differentiable.yeo_johnson_lambda`).
    Upstream's last fill finds no missing value, so it is left out.

    Args:
        context: The context columns, a float64 torch tensor of shape
            (n_rows, n_columns).
        query: The query columns, of shape (n_queries, n_columns).
        fitted: Upstream's power pipeline, fitted on ``context``'s values.
        clipped: Whether upstream clipped the queries to the context's
            range before the power, as it does when one overflows.

    Returns:
        A tuple (context, query) of the transformed columns.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    power = fitted.named_steps["power_transformer"]
    inner = power._scaler  # noqa: SLF001 - upstream's fitted scaler.
    lmbda, dead, halved = _powers(context, power)
    reverts = torch.as_tensor(
        np.isin(np.arange(context.shape[1]), power.restore_indices_)
    )
    # No NaN enters the arithmetic, so that a missing value's gradient,
    # and every other, stays finite.
    missing = context.isnan() | dead | (halved & (context >= 0))
    powered = _differentiable.yeo_johnson(
        torch.where(missing, 0.0, context), lmbda
    )
    center, scale = _moments(torch.where(missing, torch.nan, powered), inner)
    standardized = (powered - center) / scale
    fill = _differentiable.observed_mean(
        torch.where(missing, torch.nan, standardized)
    )[2]
    center2, scale2 = _moments(
        torch.where(missing, fill, standardized), fitted.named_steps["scaler"]
    )
    if clipped:
        query = query.clamp(
            torch.as_tensor(power.finite_min_),
            torch.as_tensor(power.finite_max_),
        )

    def transformed(x: Any) -> Any:
        """A table's transformed columns."""
        # A column that reverts keeps its values whatever its power gave.
        missing = x.isnan() | dead | (halved & ~reverts & (x >= 0))
        x = torch.where(missing, 0.0, x)
        powered = _differentiable.yeo_johnson(x, lmbda)
        x = torch.where(reverts, x, (powered - center) / scale)
        return (torch.where(missing, fill, x) - center2) / scale2

    return transformed(context), transformed(query)


def _powers(context: Any, power: Any) -> tuple[Any, Any, Any]:
    """A fitted ``RobustPowerTransformer``'s powers, on the graph.

    A column whose standardization upstream could not fit, as when its
    powered values overflow, is dead: upstream makes it missing throughout,
    and so fills it with a constant. A column whose power scipy could not
    fit has the power ``NaN``, which upstream overrides with the identity;
    but sklearn 1.9 and later call scipy's ``yeojohnson`` directly, which
    with ``NaN`` makes each value of 0 or more missing and transforms each
    negative one as the power 2 does. A column whose powered values are
    constant to float64, as its scaler found, has no log-likelihood to
    differentiate. These powers take no gradient.

    Args:
        context: The context columns, a float64 torch tensor of shape
            (n_rows, n_columns), ``NaN`` where a value is missing.
        power: The fitted transformer.

    Returns:
        A tuple (powers, dead, halved), each of shape (n_columns,): the
        powers, which columns are dead, and which make their values of 0
        or more missing.
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    inner = power._scaler  # noqa: SLF001 - upstream's fitted scaler.
    dead = torch.as_tensor(
        ~np.isfinite(inner.mean_) | ~np.isfinite(inner.scale_)
    )
    failed = torch.as_tensor(np.isnan(power.lambdas_)) & ~dead
    identity = _overrides_a_failed_power()
    held = dead | failed | torch.as_tensor(inner.scale_ != np.sqrt(inner.var_))
    lmbda = _differentiable.yeo_johnson_lambda(
        torch.where(held, torch.nan, context), power.lambdas_
    )
    lmbda = torch.where(failed, 1.0 if identity else 2.0, lmbda)
    return torch.where(dead, 1.0, lmbda), dead, failed & (not identity)


def _overrides_a_failed_power() -> bool:
    """Whether sklearn's power goes through upstream's override.

    Upstream's ``RobustPowerTransformer._yeo_johnson_transform`` keeps a
    column whose power is ``NaN``. sklearn defines and calls that method
    up to 1.8; 1.9 calls scipy's ``yeojohnson`` instead.
    """
    from sklearn import preprocessing  # noqa: PLC0415 - as upstream.

    return hasattr(preprocessing.PowerTransformer, "_yeo_johnson_transform")


def _components(context: Any, query: Any, fitted: Any) -> tuple[Any, Any]:
    """Upstream's SVD components of the rebalanced columns, on the graph.

    Its pipeline fills a missing value with its context column's mean,
    scales each column by its standard deviation on the context, and
    projects on the leading right singular vectors of the scaled context,
    which ARPACK finds. On the graph they are torch's, with the signs of
    upstream's; their gradient is that of the singular value
    decomposition, defined while the leading singular values are distinct
    from the rest.

    Args:
        context: The rebalanced context, a float64 torch tensor of shape
            (n_rows, n_columns), ``NaN`` where a value is missing.
        query: The rebalanced queries, of shape (n_queries, n_columns).
        fitted: Upstream's SVD pipeline, fitted on ``context``'s values.

    Returns:
        A tuple (context, query) of the components, of shapes (n_rows,
        n_components) and (n_queries, n_components).
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    context, query = _differentiable.mean_filled(context, query)
    _, scale = _moments(
        context, fitted.named_steps["save_standard"].named_steps["standard"]
    )
    context, query = context / scale, query / scale
    # A copy: upstream reverses its rows, which torch cannot read.
    upstream = fitted.named_steps["svd"].components_.copy()
    vectors = torch.linalg.svd(context, full_matrices=False)[2][: len(upstream)]
    signs = torch.as_tensor(
        np.sign((vectors.detach().numpy() * upstream).sum(1))
    )
    components = _differentiable.pinned(upstream, vectors * signs[:, None])
    return context @ components.T, query @ components.T


def _moments(x: Any, scaler: Any) -> tuple[Any, Any]:
    """A fitted sklearn ``StandardScaler``'s mean and scale, on the graph.

    The mean and the population standard deviation of each column's
    present values in ``x``, the data the scaler was fitted on; a column
    the scaler found constant has a scale of 1, without gradient.

    Args:
        x: The scaler's training data, a float64 torch tensor of shape
            (n_rows, n_columns), ``NaN`` where a value is missing.
        scaler: The fitted scaler.

    Returns:
        A tuple (mean, scale), each of shape (n_columns,).
    """
    import torch  # noqa: PLC0415 - torch is an optional, heavy extra.

    present, count, mean = _differentiable.observed_mean(x)
    deviation = torch.where(present, x, mean) - mean
    var = deviation.square().sum(dim=0) / count.clamp(min=1)
    std = torch.where(var > 0, torch.where(var > 0, var, 1.0).sqrt(), 0.0)
    # sklearn sets the scale of a column it finds constant to 1.
    constant = torch.as_tensor(scaler.scale_ != np.sqrt(scaler.var_))
    return mean, torch.where(constant, 1.0, std)


def _clip_count(rebalance: Any) -> int:
    """How often upstream's power transform has clipped overflowing queries.

    Args:
        rebalance: A fitted ``RebalanceFeatureDistribution``.

    Returns:
        Its ``RobustPowerTransformer``'s ``range_clip_fallback_count_``, or 0
        without one.
    """
    worker = getattr(rebalance.worker, "named_transformers_", {})
    if "feat_transform_power" not in worker:
        return 0
    power = worker["feat_transform_power"].named_steps["power_transformer"]
    return int(power.range_clip_fallback_count_)
