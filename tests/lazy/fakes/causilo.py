# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""CausiloRegressor without a network, with upstream's signatures.

The stand-in regressor takes upstream's constructor arguments, bound to its
signature, so this fake needs the causilo package. Like upstream's, it runs
on the engine that ``causilo.estimators.engine_for_fit`` gives it, whose
network the backend sets before the fit, and records its members in the
engine's fitted state; it returns its raw quantiles in the target's units,
answering from the context it was fitted on.

It replaces the private lazy names in ``LAZY_SEAMS``, and upstream's
``engine_for_fit``, whose engine would read the checkpoint's config.
:func:`install_random_network` instead keeps upstream's regressor and runs
it on a small random network of either release's architecture.
"""

import inspect
import types

import numpy as np
import pandas as pd
import pytest

import fakes
from lazy.models import causilo

LAZY_SEAMS = (
    "lazy.models.causilo._N_QUANTILES",
    "lazy.models.causilo._load_network",
)
"""The private lazy names that :func:`install` replaces."""

SETTINGS = {"version": "v1.0", "n_estimators": 2}
"""Small enough for the behavioral suite; v1.0, the CPU-friendly version."""

SPREAD = np.linspace(-1.5, 1.5, 9)
"""Where the fake's quantiles sit, in standardized units of the target."""


class Network:
    """Stands in for upstream's network, which keeps no context."""


class _BaseFakeEstimator:
    """Shared fake setup for ``CausiloRegressor`` and ``CausiloClassifier``."""

    upstream = None
    recorder = None

    def __init__(self, **kwargs):
        inspect.signature(self.upstream).bind(**kwargs)
        self.__dict__.update(kwargs)

    def _fit_state(self, X, y, *, codec=None, classes=None):
        assert isinstance(self._engine.model, Network), "no shared network"
        features = _numeric(X)
        self.recorder.add(
            self.random_state, rows=fakes.row_ids(features), y=np.array(y)
        )
        members = tuple(range(self.n_estimators))
        ensemble = (
            None
            if classes is None
            else types.SimpleNamespace(
                class_permutations=np.broadcast_to(
                    np.arange(min(len(classes), 10)),
                    (self.n_estimators, min(len(classes), 10)),
                ).copy()
            )
        )
        dataset = types.SimpleNamespace(
            members=members, ensemble=ensemble, codec=codec
        )
        self._engine.state = types.SimpleNamespace(dataset=dataset, codec=codec)
        self.context_ = features
        return features


class Regressor(_BaseFakeEstimator):
    """Stands in for ``causilo.CausiloRegressor``."""

    def fit(self, X, y, sample_count=None):
        assert sample_count is None
        self._fit_state(X, y)
        self.offset_ = float(np.mean(y))
        self.scale_ = float(np.std(y)) or 1.0
        return self

    def predict(self, X, *, output_type="mean", quantiles=None):
        assert output_type == "raw" and quantiles is None
        signal = fakes.response(_numeric(X), self.context_)
        return (signal[:, None] + SPREAD) * self.scale_ + self.offset_


class Classifier(_BaseFakeEstimator):
    """Stands in for ``causilo.CausiloClassifier``."""

    def fit(self, X, y, sample_count=None):
        assert sample_count is None
        y_arr = np.asarray(y)
        self.classes_, codes = np.unique(y_arr, return_inverse=True)
        codec = True if len(self.classes_) > 10 else None
        features = self._fit_state(X, y, codec=codec, classes=self.classes_)
        self.means_ = np.array(
            [
                fakes.response(features[codes == k], features).mean()
                for k in range(len(self.classes_))
            ]
        )
        return self

    def predict_logits(self, X):
        if len(self.classes_) > 10:
            raise NotImplementedError("ECOC logits are not supported")
        signal = fakes.response(_numeric(X), self.context_)
        return -4.0 * (signal[:, None] - self.means_) ** 2

    def predict_proba(self, X):
        signal = fakes.response(_numeric(X), self.context_)
        logits = -4.0 * (signal[:, None] - self.means_) ** 2
        logits -= logits.max(axis=-1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=-1, keepdims=True)


def _numeric(X):
    """Features as numbers, categorical columns read back as their codes."""
    return pd.DataFrame(X).astype(np.float64).to_numpy()


def install(monkeypatch, recorder):
    """Installs the fake; see the module docstring.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        recorder: Records each regressor's rows and targets, and each
            network load's device.

    Returns:
        :class:`lazy.models.causilo.CausiloQuantile`.
    """
    upstream = pytest.importorskip("causilo")
    real_engine_for_fit = upstream.estimators.engine_for_fit

    def load(path, model_version, device, bf16_output, *, task="regression"):
        del path, model_version, bf16_output, task  # Unused: nothing is read.
        recorder.loads.append(device)
        return Network()

    def engine_for_fit(estimator, task):
        inspect.signature(real_engine_for_fit).bind(estimator, task)
        estimator._engine = types.SimpleNamespace(
            model=None,
            device=estimator.device,
            state=None,
            _model_replicas={},
        )
        return estimator._engine

    fakes.patch(
        monkeypatch,
        LAZY_SEAMS,
        {
            "lazy.models.causilo._N_QUANTILES": SPREAD.size,
            "lazy.models.causilo._load_network": load,
        },
    )
    monkeypatch.setattr(upstream.estimators, "engine_for_fit", engine_for_fit)
    monkeypatch.setattr(Regressor, "upstream", upstream.CausiloRegressor)
    monkeypatch.setattr(Regressor, "recorder", recorder)
    monkeypatch.setattr(Classifier, "upstream", upstream.CausiloClassifier)
    monkeypatch.setattr(Classifier, "recorder", recorder)
    monkeypatch.setattr(upstream, "CausiloRegressor", Regressor)
    monkeypatch.setattr(upstream, "CausiloClassifier", Classifier)
    return causilo.CausiloQuantile


SMALL_CONFIG = {
    "task": "regression",
    "width": 8,
    "expansion": 2,
    "group_size": 3,
    "frequencies": 2,
    "column_latents": 4,
    "column_heads": 2,
    "column_depths": (1, 1),
    "row_heads": 2,
    "row_latents": 2,
    "row_depths": (1, 1),
    "prediction_heads": 2,
    "prediction_depth": 1,
    "outputs": 999,
}
"""A Causilo 1.0 regression network, small enough for a CPU test."""

SMALL_CONFIG_15 = {
    "max_classes": 0,
    "width": 16,
    "column_depth": 2,
    "prediction_depth": 1,
}
"""A Causilo 1.5 regression network, small enough for a CPU test: two
column and row stages, so that both kinds of row layer run, and a width
divisible by its eight row heads.
"""

_N_QUANTILES = 999
"""The quantiles both releases' regression heads return per row."""


def install_random_network(monkeypatch, folder, version="v1.0"):
    """Runs upstream's own regressor on a seeded random network.

    The checkpoint is ``folder``, holding the release's architecture tag and
    empty weights, which upstream reads only to choose its runtime; the
    network the backend loads is built, not read, every parameter drawn
    from a seeded normal scaled by its fan-in, since upstream leaves some
    empty for the checkpoint to fill. The head's bias puts the quantiles at
    a normal's, of standard deviation 3 in the standardized target, so they
    span the targets and every log-likelihood is finite.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        folder: An empty directory, a :class:`pathlib.Path`.
        version: The release whose architecture the network has,
            ``"v1.0"`` (:data:`SMALL_CONFIG`) or ``"v1.5"``
            (:data:`SMALL_CONFIG_15`).

    Returns:
        The networks the backend loaded, a list.
    """
    pytest.importorskip("causilo")
    torch = pytest.importorskip("torch")
    release = version.removeprefix("v")

    weights = folder / "regressor"
    weights.mkdir()
    (weights / "config.json").write_text(
        f'{{"architecture": "causilo-v{release}"}}'
    )
    (weights / "model.safetensors").write_bytes(b"")
    loaded = []

    def load(path, model_version, device, bf16_output, *, task="regression"):
        del path, bf16_output, task  # Unused: nothing is read.
        assert model_version == release
        network, head = _small_network(release)
        generator = torch.Generator().manual_seed(0)
        levels = torch.linspace(0.001, 0.999, _N_QUANTILES)
        with torch.no_grad():
            for parameter in network.parameters():
                fan_in = parameter.shape[-1] if parameter.ndim > 1 else 1
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator)
                    / fan_in**0.5
                )
            head.output.bias.copy_(3 * torch.special.ndtri(levels))
        loaded.append(network.eval().to(device))
        return loaded[-1]

    fakes.patch(
        monkeypatch,
        fakes.SHARED_SEAMS,
        {
            "lazy.models._weights._NETWORKS": {},
            "lazy.models._hub.Checkpoint.download": (
                lambda checkpoint, **kwargs: folder
            ),
        },
    )
    fakes.patch(
        monkeypatch,
        LAZY_SEAMS,
        {
            "lazy.models.causilo._N_QUANTILES": _N_QUANTILES,
            "lazy.models.causilo._load_network": load,
        },
    )
    return loaded


def _small_network(release):
    """A release's small regression network, unfilled, and its head.

    Args:
        release: ``"1.0"`` or ``"1.5"``.

    Returns:
        A tuple (network, head): the ``torch.nn.Module`` and its quantile
        head, whose ``output`` layer gives the quantiles.
    """
    if release == "1.0":
        from causilo.v1_0 import model  # noqa: PLC0415 - optional extra.

        network = model.Model(model.ModelConfig(**SMALL_CONFIG))
        return network, network.head
    from causilo.v1_5.nn import model as model15  # noqa: PLC0415
    from causilo.v1_5.nn import model_config  # noqa: PLC0415

    network = model15.Model(model_config.ModelConfig(**SMALL_CONFIG_15))
    return network, network.prediction.head
