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


class Regressor:
    """Stands in for ``causilo.CausiloRegressor``."""

    upstream = None
    """Upstream's ``CausiloRegressor``, set by :func:`install`."""

    recorder = None
    """Set by :func:`install`."""

    def __init__(self, **kwargs):
        inspect.signature(self.upstream).bind(**kwargs)
        # Upstream stores its arguments as attributes of the same names.
        self.__dict__.update(kwargs)

    def fit(self, X, y, sample_count=None):
        assert sample_count is None
        assert isinstance(self._engine.model, Network), "no shared network"
        features = _numeric(X)
        self.recorder.add(
            self.random_state, rows=fakes.row_ids(features), y=np.array(y)
        )
        members = tuple(range(self.n_estimators))
        self._engine.state = types.SimpleNamespace(
            dataset=types.SimpleNamespace(members=members)
        )
        self.context_ = features
        self.offset_ = float(np.mean(y))
        self.scale_ = float(np.std(y)) or 1.0
        return self

    def predict(self, X, *, output_type="mean", quantiles=None):
        assert output_type == "raw" and quantiles is None
        signal = fakes.response(_numeric(X), self.context_)
        return (signal[:, None] + SPREAD) * self.scale_ + self.offset_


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

    def load(path, model_version, device, bf16_output):
        del path, model_version, bf16_output  # Unused: nothing is read.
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
    monkeypatch.setattr(upstream, "CausiloRegressor", Regressor)
    return causilo.CausiloQuantile
