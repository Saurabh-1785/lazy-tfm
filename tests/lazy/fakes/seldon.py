# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""SeldonICL without a network, with upstream's signatures.

The stand-in estimator takes upstream's constructor arguments, bound to its
signature, so this fake needs the neuralk-oss package. Like upstream's, it
is fitted on sdm tables, with the recipe, members and generator the backend
hands it, and runs on the shared network it is built with; it returns the
trimmed mean of its members' quantiles in the standardized target's units,
answering from the context it was fitted on. It runs no recipe.

It replaces the private lazy names in ``LAZY_SEAMS``, and upstream's
``SeldonICL``.
"""

import inspect
import types

import numpy as np
import pytest

import fakes
from lazy.models import seldon

LAZY_SEAMS = (
    "lazy.models.seldon._N_QUANTILES",
    "lazy.models.seldon._load_network",
)
"""The private lazy names that :func:`install` replaces."""

SETTINGS = {"version": "seldon-mini", "n_estimators": 2}
"""Small enough for the behavioral suite; the CPU-friendly version."""

SPREAD = np.linspace(-0.5, 0.5, 9)
"""Where the fake's quantiles sit, in standardized units of the target."""


class Network:
    """Stands in for upstream's network, which keeps no context."""


class Estimator:
    """Stands in for ``neuralk_oss.SeldonICL``."""

    upstream = None
    """Upstream's ``SeldonICL``, set by :func:`install`."""

    recorder = None
    """Set by :func:`install`."""

    def __init__(self, *args, **kwargs):
        inspect.signature(self.upstream).bind(*args, **kwargs)
        self.model = args[0] if args else kwargs["model"]

    def fit(
        self,
        x,
        y,
        *,
        recipe,
        num_estimators,
        estimator_batch_size,
        generator,
    ):
        assert isinstance(self.model, Network), "no shared network"
        assert generator.device.type == "cpu", "draws off the CPU"
        assert recipe is not None and estimator_batch_size >= 1
        features = _numeric(x)
        target = _numeric(y)[:, 0]
        self.recorder.add(
            generator.initial_seed(),
            rows=fakes.row_ids(features),
            y=target,
            n_members=num_estimators,
        )
        self.context_ = features

    def predict(self, x):
        import torch  # noqa: PLC0415 - neuralk-oss's dependency.

        signal = fakes.response(_numeric(x), self.context_)
        quantiles = signal[:, None] + SPREAD
        return types.SimpleNamespace(numerical=torch.tensor(quantiles))


def _numeric(table):
    """An sdm table's values, categorical columns read back as their codes.

    Args:
        table: An ``sdm.TableTensor`` of shape (n_rows, n_columns).

    Returns:
        Its numerical columns, then its categorical ones, shape (n_rows,
        n_columns); NaN for a missing category.
    """
    columns = [table.numerical.double().cpu().numpy()]
    categorical = table.categorical
    for column, categories in enumerate(categorical.categories):
        codes = categorical.code[:, column].cpu().numpy()
        values = categories.double().cpu().numpy()
        columns.append(
            np.where(codes >= 0, values[codes.clip(0)], np.nan)[:, None]
        )
    return np.concatenate(columns, axis=1)


def install(monkeypatch, recorder):
    """Installs the fake; see the module docstring.

    Args:
        monkeypatch: The test's ``monkeypatch`` fixture.
        recorder: Records each group's rows, standardized targets and
            members, keyed by its seed, and each network load's device.

    Returns:
        :class:`lazy.models.seldon.SeldonQuantile`.
    """
    upstream = pytest.importorskip("neuralk_oss")

    def load(path, device):
        del path  # Unused: nothing is read.
        recorder.loads.append(device)
        return Network()

    fakes.patch(
        monkeypatch,
        LAZY_SEAMS,
        {
            "lazy.models.seldon._N_QUANTILES": SPREAD.size,
            "lazy.models.seldon._load_network": load,
        },
    )
    monkeypatch.setattr(Estimator, "upstream", upstream.SeldonICL)
    monkeypatch.setattr(Estimator, "recorder", recorder)
    monkeypatch.setattr(upstream, "SeldonICL", Estimator)
    return seldon.SeldonQuantile
