# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""LimiX without its source, network or torch.

The backend's own code runs, its key/value caches and pickling included;
what is faked is LimiX's source (not on PyPI), its preprocessing pipelines
(which come from that source), and the network's forward pass, prefill and
decode. Needs nothing beyond the package, so it runs everywhere.

It replaces the private lazy names in ``LAZY_SEAMS``; it provides no upstream
names, since LimiX's source is faked whole.
"""

import types

import numpy as np

import fakes
from lazy.models import _limix_stream
from lazy.models import limix

LAZY_SEAMS = (
    "lazy.models._limix_preprocess.MemberPipeline",
    "lazy.models._limix_source.load",
    "lazy.models._limix_stream.Member",
    "lazy.models._limix_stream.load_network",
    "lazy.models._limix_stream.cache_supported",
    "lazy.models._limix_stream.cache_bytes",
    "lazy.models._limix_stream.prefill",
    "lazy.models._limix_stream.forward",
    "lazy.models._limix_stream.forward_graph",
    "lazy.models._limix_stream.forward_graph_cached",
    "lazy.models._limix_stream.decode",
    "lazy.models.limix._cache_dtype",
    "lazy.models.limix._free_device_memory",
    "lazy.models.limix._release_device_memory",
    "lazy.models.limix.LimiXBarDistribution._import_backend",
)
"""The private lazy names that :func:`install` replaces."""

SETTINGS = {"n_estimators": 2}
"""Small enough for the behavioral suite."""

BORDERS = np.linspace(-3.0, 3.0, 11)
"""The network's bucket borders, in standardized units of the target."""


MEMBER_PLACE = 0.2
"""How far the fake network weights a column by its place, at most.

The network reads column ``j`` of ``n`` times ``1 + MEMBER_PLACE (2 j /
(n - 1) - 1)``, so that members whose pipelines order the columns otherwise
differ; a single column keeps its weight of 1.
"""


class Pipeline:
    """Stands in for a LimiX preprocessing pipeline.

    It orders the columns by a permutation drawn from the member's seeds,
    as upstream's members shuffle their columns by their seeds, so that
    members differ; a value is never changed, so ``fakes.row_ids`` still
    names a row.
    """

    def __init__(self, token, seeds, *, shuffle):
        self.token, self.seeds, self.shuffle = token, seeds, shuffle

    def fit(self, context):
        self.n_features_out_ = context.shape[1]
        rng = np.random.default_rng(list(self.seeds))
        self.order_ = rng.permutation(context.shape[1])
        return self

    def transform(self, features):
        return np.asarray(features)[:, self.order_]

    def forward(self, context, query):
        return context[:, self.order_], query[:, self.order_]


def _place(n_features):
    """The fake network's weight of each column, by its place."""
    if n_features < 2:
        return np.ones(n_features)
    return 1.0 + MEMBER_PLACE * np.linspace(-1.0, 1.0, n_features)


class Member(_limix_stream.Member):
    """A member's context, recorded as it is made."""

    recorder = None
    """Set by :func:`install`."""

    def __init__(self, x, y, seed, task="regression"):
        super().__init__(x, y, seed, task=task)
        self.recorder.add(seed, rows=fakes.row_ids(x), y=np.array(y))


class _Tensor:
    """Just enough of a tensor for ``.detach().cpu().numpy()``."""

    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Network:
    """Stands in for LimiX-2's network: only its bucket borders."""

    def __init__(self):
        self._reg_borders = _Tensor(BORDERS.copy())
        self.requires_grad = True

    def requires_grad_(self, requires_grad):
        self.requires_grad = requires_grad


def _logits(network, member, queries, **kwargs):
    """A member's fake logits, the same with a cache or without."""
    del kwargs  # Unused: the cache and the precision change nothing.
    place = _place(np.shape(queries)[1])
    if member.task == "classification":
        ctx = np.asarray(member.x) * place
        q = np.asarray(queries) * place
        valid = np.isfinite(ctx)
        centre = ctx[valid].mean() if valid.any() else 0.0
        spread = ctx[valid].std() if valid.any() else 1.0
        spread = spread or 1.0
        ctx_sig = np.tanh(
            np.nan_to_num((np.nanmean(ctx, axis=1) - centre) / spread)
        )
        q_sig = np.tanh(
            np.nan_to_num((np.nanmean(q, axis=1) - centre) / spread)
        )
        codes = np.asarray(member.y, dtype=int)
        logits = np.full((len(q), 10), -30.0, dtype=np.float32)
        for code in np.unique(codes):
            mean = ctx_sig[codes == code].mean()
            logits[:, code] = (-4.0 * (q_sig - mean) ** 2).astype(np.float32)
        return logits
    signal = fakes.response(
        np.asarray(queries) * place, np.asarray(member.x) * place
    )
    return fakes.bucket_logits(signal, network._reg_borders.values.size - 1)


def _logits_graph(
    network,
    x_context,
    y,
    x_query,
    *,
    seed,
    mixed_precision,
    task="regression",
):
    """:func:`_logits` on torch's graph, for the same features.

    A missing value is skipped as :func:`fakes.response` skips it, and no
    ``NaN`` reaches the arithmetic, so its gradient is 0.
    """
    del seed, mixed_precision  # Unused, as in _logits.
    import torch  # noqa: PLC0415 - optional extra.

    place = torch.as_tensor(_place(x_query.shape[1]), dtype=x_query.dtype)
    x_context, x_query = x_context * place, x_query * place
    present = ~x_context.isnan()
    centre = torch.where(present, x_context, 0.0).sum() / present.sum()
    deviation = torch.where(present, x_context, centre) - centre
    spread = (deviation.square().sum() / present.sum()).sqrt()
    spread = torch.where(spread > 0, spread, 1.0)
    if task == "classification":
        ctx_obs = ~x_context.isnan()
        ctx_count = ctx_obs.sum(dim=1)
        ctx_mean = torch.where(ctx_obs, x_context, 0.0).sum(
            dim=1
        ) / ctx_count.clamp(min=1)
        ctx_sig = torch.tanh(
            torch.where(ctx_count > 0, (ctx_mean - centre) / spread, 0.0)
        )
        q_obs = ~x_query.isnan()
        q_count = q_obs.sum(dim=1)
        q_mean = torch.where(q_obs, x_query, 0.0).sum(dim=1) / q_count.clamp(
            min=1
        )
        q_sig = torch.tanh(
            torch.where(q_count > 0, (q_mean - centre) / spread, 0.0)
        )
        codes = np.asarray(y, dtype=int)
        logits = torch.full((len(x_query), 10), -30.0, dtype=torch.float32)
        for code in np.unique(codes):
            mean = ctx_sig[codes == code].mean()
            logits[:, int(code)] = (-4.0 * (q_sig - mean) ** 2).float()
        return logits
    observed = ~x_query.isnan()
    count = observed.sum(dim=1)
    mean = torch.where(observed, x_query, 0.0).sum(dim=1) / count.clamp(min=1)
    signal = torch.tanh(torch.where(count > 0, (mean - centre) / spread, 0.0))
    n_buckets = network._reg_borders.values.size - 1
    centres = torch.linspace(-1.0, 1.0, n_buckets, dtype=signal.dtype)
    return (-4.0 * (centres - signal[:, None]) ** 2).float()


def _logits_graph_cached(network, x_context, y, x_query, *, cache, **kwargs):
    """:func:`_logits_graph` against a context that keeps no gradient."""
    assert cache in ("cache", None), cache  # fit's prefill, or none
    return _logits_graph(network, x_context.detach(), y, x_query, **kwargs)


def _decode(network, member, cache, queries, **kwargs):
    assert cache == "cache", cache  # A decode always gets its prefill.
    return _logits(network, member, queries, **kwargs)


_SOURCE = types.SimpleNamespace(
    loading=types.ModuleType("limix_fake"),
    source=types.SimpleNamespace(
        commit="0" * 40, package="LimiX (fake)", origin="tests/lazy/fakes"
    ),
)


def install(monkeypatch, recorder):
    """Installs the fake; see the module docstring.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        recorder: Records each member's rows and standardized targets.

    Returns:
        :class:`lazy.models.limix.LimiXBarDistribution`.
    """
    monkeypatch.setattr(Member, "recorder", recorder)
    fakes.patch(
        monkeypatch,
        LAZY_SEAMS,
        {
            "lazy.models._limix_preprocess.MemberPipeline": Pipeline,
            "lazy.models._limix_source.load": lambda: _SOURCE,
            "lazy.models._limix_stream.Member": Member,
            "lazy.models._limix_stream.load_network": (
                lambda path, device: Network()
            ),
            "lazy.models._limix_stream.cache_supported": lambda net: True,
            "lazy.models._limix_stream.cache_bytes": lambda *args: 0,
            "lazy.models._limix_stream.prefill": (
                lambda net, member, **kw: "cache"
            ),
            "lazy.models._limix_stream.forward": _logits,
            "lazy.models._limix_stream.forward_graph": _logits_graph,
            "lazy.models._limix_stream.forward_graph_cached": (
                _logits_graph_cached
            ),
            "lazy.models._limix_stream.decode": _decode,
            "lazy.models.limix._cache_dtype": lambda net, **kw: None,
            "lazy.models.limix._free_device_memory": lambda net: None,
            "lazy.models.limix._release_device_memory": lambda net: None,
            "lazy.models.limix.LimiXBarDistribution._import_backend": (
                lambda est: _SOURCE.loading
            ),
        },
    )
    return limix.LimiXBarDistribution
