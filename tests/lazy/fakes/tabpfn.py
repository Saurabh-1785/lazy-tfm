# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabPFNRegressor without a network, validating sizes as upstream does.

It accepts only the arguments upstream's constructor accepts. Its bucket
borders are fixed in standardized units and stretched by the
targets it is given, as upstream's are. The network of a version in
``ranking_versions`` ranks each query value among the context's values of
its column, as upstream's ``tabpfn_v3_5`` does, through upstream's own
ranking functions; the mean rank moves the answer. It gets its "network"
through upstream's loader, as the real regressor does. The fake loader
builds one for a checkpoint path, counting them in ``recorder.loads``, and
hands a model spec to upstream's own loader, which answers with the spec's
network. Needs the tabpfn package.

It replaces no private lazy name; ``tabpfn.base.initialize_tabpfn_model`` and
``tabpfn.TabPFNRegressor`` are upstream's.
"""

import dataclasses
import functools
import inspect
import os
import types

import numpy as np
import pytest

import fakes
from lazy.models import _hub
from lazy.models import tabpfn

LAZY_SEAMS = ()
"""The private lazy names that :func:`install` replaces: none."""

SETTINGS = {"n_estimators": 2}
"""Small enough for the behavioral suite."""

N_BUCKETS = 10

RANK_WEIGHT = 0.5
"""How far the mean rank of a query's values moves a v3.5 network's answer."""

MEMBER_TILT = 0.2
"""How far apart the first and last member's probabilities tilt, below 1.

Member ``i`` of ``n`` multiplies the ensemble's probability of each bucket
by ``1 + t_i (c - mu)``, where ``c`` is the bucket's centre, ``mu`` the
mean centre, and ``t_i`` runs evenly from ``-MEMBER_TILT / 2`` to
``MEMBER_TILT / 2``: the members differ, their mean of probabilities is the
ensemble's, and each stays positive and sums to 1.
"""


def _ranks(network, queries, context):
    """The rank term of a network's answer for each query.

    A v3.5 network (one with upstream's ``ecdf_num_buckets``) ranks every
    cell among the context's values of its column through upstream's
    ``_build_ecdf_context`` and ``_in_context_ecdf``, the context rows
    first, as upstream's ``_preprocess_raw`` does, after filling the
    missing values; the term is the mean
    rank of the query's cells, centred. Other networks have none.

    Args:
        network: The fake network.
        queries: Query features, a torch tensor of shape (n, n_features).
        context: Context features, a torch tensor of shape
            (n_rows, n_features).

    Returns:
        The term, a torch tensor of shape (n,).
    """
    import tabpfn.architectures.tabpfn_v3_5  # noqa: PLC0415 - optional extra.
    import torch  # noqa: PLC0415 - optional extra.

    architecture = tabpfn.architectures.tabpfn_v3_5

    buckets = getattr(network, "ecdf_num_buckets", None)
    if buckets is None:
        return torch.zeros(len(queries), dtype=queries.dtype)

    # Upstream ranks after filling a missing value with the context's mean.
    fill = torch.nan_to_num(context.nanmean(dim=0))
    cells = torch.cat([context, queries])
    cells = torch.where(cells.isfinite(), cells, fill).to(torch.float32)[None]
    edges = architecture._build_ecdf_context(cells, len(context), buckets)
    ranks = architecture._in_context_ecdf(cells, edges)[0, len(context) :]
    return RANK_WEIGHT * (ranks.mean(dim=1).to(queries.dtype) - 0.5)


class Executor:
    """Stands in for upstream's inference engine, which holds the network.

    Its ``ensemble_members`` are the members that :meth:`Regressor.forward`
    runs, one per config, as upstream's engine holds them.
    """

    def __init__(self, models, members=()):
        self.models = models
        self.ensemble_members = list(members)

    def _set_models(self, models):
        """Hands the engine its networks, as upstream's unpickling does."""
        self.models = models


@dataclasses.dataclass
class Preprocessor:
    """Just enough of upstream's ``PreprocessorConfig``."""

    name: str
    differentiable: bool = False
    append_original: bool = False
    global_transformer_name: str | None = None


@dataclasses.dataclass
class Member:
    """Just enough of upstream's ``RegressorEnsembleConfig``."""

    preprocess_config: Preprocessor
    add_fingerprint_feature: bool
    outlier_removal_std: float | None
    polynomial_features: str = "no"
    target_transform: object = None


class Regressor:
    """Stands in for ``tabpfn.TabPFNRegressor``."""

    recorder = None
    """The recorder, set by :func:`install`."""
    limit = None
    """The context-size limit, set by :func:`install`."""
    upstream = None
    """Upstream's ``TabPFNRegressor``, set by :func:`install`."""

    def __init__(self, **kwargs):
        inspect.signature(self.upstream).bind(**kwargs)
        self.kwargs = kwargs
        self.model_path = kwargs["model_path"]  # upstream's attribute

    def fit(self, X, y):
        from tabpfn import base  # noqa: PLC0415 - optional extra.
        from tabpfn import validation  # noqa: PLC0415 - optional extra.
        import torch  # noqa: PLC0415 - optional extra.

        self.models_, self.configs_, *_ = base.initialize_tabpfn_model(
            model_path=self.model_path,
            which="regressor",
            softmax_temperature_override=None,
            n_estimators_override=self.kwargs["n_estimators"],
        )
        self.executor_ = Executor(list(self.models_))
        limit = self.limit or 10**9
        self.inference_config_ = types.SimpleNamespace(
            MAX_NUMBER_OF_SAMPLES=limit,
            MAX_CPU_SAMPLES=10**9,
            PREPROCESS_TRANSFORMS=self.kwargs["inference_config"][
                "PREPROCESS_TRANSFORMS"
            ],
        )
        validation.validate_dataset_size(
            X,
            y,
            max_num_samples=limit,
            max_num_features=500,
            devices=(torch.device("cpu"),),
            ignore_pretraining_limits=self.kwargs["ignore_pretraining_limits"],
            max_cpu_samples=10**9,
        )
        self.recorder.add(
            self.kwargs["random_state"],
            rows=fakes.row_ids(X),
            y=np.array(y),
            config=self.kwargs["inference_config"],
        )
        config = self.kwargs["inference_config"]
        self.ensemble_configs_ = [
            Member(
                Preprocessor(
                    config["PREPROCESS_TRANSFORMS"][0].name,
                    append_original=config["PREPROCESS_TRANSFORMS"][
                        0
                    ].append_original,
                ),
                config["FINGERPRINT_FEATURE"],
                config["OUTLIER_REMOVAL_STD"],
            )
            for _ in range(self.kwargs["n_estimators"])
        ]
        self.context_ = np.array(X, dtype=np.float64)
        self.znorm_space_bardist_ = types.SimpleNamespace(
            borders=torch.linspace(
                -3.0, 3.0, N_BUCKETS + 1, dtype=torch.float64
            )
        )
        self.y_train_mean_ = float(np.mean(y))
        self.y_train_std_ = float(np.std(y))
        return self

    def get_params(self):
        """The constructor's arguments, as scikit-learn's ``get_params``."""
        return dict(self.kwargs)

    def _initialize_for_differentiable_input(self, X, rng):
        """Upstream's set-up of the members, which lazy replaces."""
        del rng  # Unused: the fake's members are the plain fit's.
        return self.ensemble_configs_, X

    def fit_with_differentiable_input(self, X, y):
        """Fits on torch tensors, keeping them for :meth:`forward`."""
        assert self.kwargs["differentiable_input"]
        self.fit(X.detach().numpy(), y.detach().numpy())
        self.ensemble_configs_, _ = self._initialize_for_differentiable_input(
            X=X, rng=None
        )
        self.executor_ = Executor(self.models_, self.ensemble_configs_)
        self.context_ = X
        return self

    def forward(self, X, *, use_inference_mode=False):
        """:meth:`predict`'s logits on torch's graph, one per member.

        Returns:
            As upstream: the averaged logits (unused here), the members'
            logits, each of shape (n_queries, n_buckets), and borders.
        """
        import torch  # noqa: PLC0415 - optional extra.

        assert use_inference_mode and self.kwargs["differentiable_input"]
        # fakes.response on the graph: a missing value is skipped, and its
        # gradient is 0.
        context = self.context_
        present = ~context.isnan()
        centre = torch.where(present, context, 0.0).sum() / present.sum()
        deviation = torch.where(present, context - centre, 0.0)
        spread = (deviation.square().sum() / present.sum()).sqrt()
        spread = torch.where(spread > 0, spread, 1.0)
        seen = ~X.isnan()
        count = seen.sum(dim=1)
        mean = torch.where(seen, X, 0.0).sum(dim=1) / count.clamp(min=1)
        signal = torch.where(
            count > 0, torch.tanh((mean - centre) / spread), 0.0
        )
        signal = signal + _ranks(self.models_[0], X, context)
        centres = torch.linspace(-1.0, 1.0, N_BUCKETS, dtype=X.dtype)
        logits = -4.0 * (centres - signal[:, None]) ** 2
        # Upstream's members differ by their place among the fit's members,
        # which seeds each one's preprocessing; so do the fake's.
        probabilities = logits.softmax(dim=-1)
        tilt = centres - (probabilities * centres).sum(dim=-1, keepdim=True)
        n_members = len(self.ensemble_configs_)
        members = []
        for config in self.executor_.ensemble_members:
            place = next(
                i for i, c in enumerate(self.ensemble_configs_) if c is config
            )
            step = MEMBER_TILT * (place / max(n_members - 1, 1) - 0.5)
            if n_members == 1:
                step = 0.0
            members.append((probabilities * (1.0 + step * tilt)).log())
        borders = self.znorm_space_bardist_.borders.numpy()
        return None, members, [borders] * len(members)

    def to(self, device):
        """Records the device and, as upstream does, reads the precision.

        The fake's arithmetic runs on the CPU.
        """
        self.device = device
        self.use_autocast_ = self.inference_precision == "autocast"

    def predict(self, X, output_type):
        import torch  # noqa: PLC0415 - optional extra.

        del output_type  # Unused: always the full output.
        if None in (*self.models_, *self.executor_.models):
            raise RuntimeError("the regressor has no network")
        context, X = _raw_steps(
            self.kwargs["inference_config"], self.context_, X
        )
        signal = fakes.response(X, context)
        signal = (
            signal
            + _ranks(
                self.models_[0], torch.tensor(X), torch.tensor(context)
            ).numpy()
        )
        return {
            "criterion": self.znorm_space_bardist_,
            "logits": torch.from_numpy(fakes.bucket_logits(signal, N_BUCKETS)),
        }


def _raw_steps(config, context, X):
    """Upstream's fingerprint and soft clip, as its predict applies them.

    Args:
        config: The fit's ``inference_config``.
        context: The context features, shape (n_rows, n_features).
        X: The query features, shape (n_queries, n_features).

    Returns:
        The context and the queries, float32, each with the fingerprint as
        its last column if the config adds one, and softly clipped if it
        clips.
    """
    from tabpfn.preprocessing.steps import (  # noqa: PLC0415 - optional extra.
        add_fingerprint_features_step,
    )
    from tabpfn.preprocessing.torch import (  # noqa: PLC0415 - optional extra.
        torch_soft_clip_outliers,
    )
    import torch  # noqa: PLC0415 - optional extra.

    context = np.asarray(context, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    kept = ~np.all(context == context[:1], axis=0) & ~np.isnan(context).all(0)
    context, X = context.astype(np.float32), X.astype(np.float32)
    if config["FINGERPRINT_FEATURE"]:
        step = add_fingerprint_features_step.AddFingerprintFeaturesStep()
        step.n_cells_ = int(len(context) * kept.sum())
        context = np.column_stack(
            [context, step._transform(context[:, kept], is_test=False)[1]]
        )
        X = np.column_stack([X, step._transform(X[:, kept], is_test=True)[1]])
    if config["OUTLIER_REMOVAL_STD"] is not None:
        clip = torch_soft_clip_outliers.TorchSoftClipOutliers(
            config["OUTLIER_REMOVAL_STD"]
        )
        bounds = clip.fit(torch.from_numpy(context))
        context, X = (
            clip.transform(torch.from_numpy(x), bounds).numpy()
            for x in (context, X)
        )
    return context, X


def _version(path):
    """The TabPFN version of a checkpoint path, or None if unknown.

    The path is a pinned checkpoint's file, or, in some tests, a directory
    named after the version.
    """
    name = os.path.basename(path)
    for checkpoint in _hub.CHECKPOINTS.values():
        if checkpoint.backend == "tabpfn" and name in (
            checkpoint.filename,
            checkpoint.version,
        ):
            return checkpoint.version
    return None


def install(monkeypatch, recorder, *, limit=None):
    """Installs the fake; see the module docstring.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        recorder: Records each member's rows, targets and config.
        limit: The most context rows upstream accepts, or None for no
            limit.

    Returns:
        :class:`lazy.models.tabpfn.TabPFNBarDistribution`.
    """
    upstream = pytest.importorskip("tabpfn")
    from tabpfn import base  # noqa: PLC0415 - optional extra.
    from tabpfn import inference_config  # noqa: PLC0415 - optional extra.
    import torch  # noqa: PLC0415 - optional extra.

    real = base.initialize_tabpfn_model

    @functools.wraps(real)
    def load(**kwargs):
        inspect.signature(real).bind(**kwargs)
        if not isinstance(kwargs["model_path"], (str, os.PathLike)):
            return real(**kwargs)
        recorder.loads.append(kwargs)
        config = inference_config.InferenceConfig.get_default(
            task_type="regression", model_version="v2"
        )
        network = torch.nn.Module()
        if _version(kwargs["model_path"]) in (
            tabpfn.TabPFNBarDistribution.ranking_versions
        ):
            network.ecdf_num_buckets = 8192  # upstream's attribute
        return [network], [{}], torch.nn.Module(), config

    monkeypatch.setattr(base, "initialize_tabpfn_model", load)
    monkeypatch.setattr(Regressor, "recorder", recorder)
    monkeypatch.setattr(Regressor, "limit", limit)
    monkeypatch.setattr(Regressor, "upstream", upstream.TabPFNRegressor)
    monkeypatch.setattr(upstream, "TabPFNRegressor", Regressor)
    return tabpfn.TabPFNBarDistribution
