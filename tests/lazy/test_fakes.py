# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The test fakes against the upstream classes they stand in for.

Each check needs the upstream package, so it runs in the backends job. The
fakes of TabFM and Kumo patch or subclass upstream's own classes, which fails
as soon as a name they use goes away, and LimiX's source is not on PyPI; so
the stand-in classes of TabPFN, TabICL, Causilo and Seldon are the ones
checked here. The TabPFN, Causilo and Seldon fakes also bind their
constructors' arguments to upstream's signatures.
"""

import importlib
import inspect

import fakes
from fakes import causilo as fake_causilo
from fakes import encoders as fake_encoders
from fakes import seldon as fake_seldon
from fakes import tabicl as fake_tabicl
from fakes import tabpfn as fake_tabpfn
import pytest

import lazy

STAND_INS = {
    "causilo.CausiloRegressor": fake_causilo.Regressor,
    "neuralk_oss.SeldonICL": fake_seldon.Estimator,
    "tabpfn.TabPFNRegressor": fake_tabpfn.Regressor,
    "tabpfn.inference.InferenceEngine": fake_tabpfn.Executor,
    "tabicl.TabICLRegressor": fake_tabicl.Regressor,
    "tabicl._model.tabicl.TabICL": fake_tabicl.Network,
    "chronos.ChronosPipeline": fake_encoders.Chronos,
    "chronos.ChronosBoltPipeline": fake_encoders.Chronos,
    "chronos.Chronos2Pipeline": fake_encoders.Chronos2,
    "chronos.chronos_bolt.ChronosBoltModelForForecasting": (
        fake_encoders.ChronosModel
    ),
    "chronos.chronos2.model.Chronos2Model": fake_encoders.ChronosModel,
    "transformers.BertModel": fake_encoders.TextModel,
    "transformers.Qwen3Model": fake_encoders.TextModel,
    "transformers.PreTrainedTokenizerFast": fake_encoders.Tokenizer,
    "transformers.TimesFmModel": fake_encoders.TimesFM,
    "transformers.TimesFm2_5Model": fake_encoders.TimesFM,
    "timesfm3.torch.TimesFM3Torch": fake_encoders.TimesFM3,
    "tirex.TiRexZero": fake_encoders.TiRex,
}
"""Each fake class, by the dotted name of the upstream class it replaces."""

FAKE_ONLY = {"cached_context"}
"""Helpers a fake defines that upstream has no counterpart for."""


def _upstream(dotted):
    """The upstream class named ``dotted``, or a skip without its package."""
    module, _, name = dotted.rpartition(".")
    return getattr(pytest.importorskip(module), name)


def _parameters(function):
    """The named parameters of ``function``, and whether it takes any keyword.

    Returns:
        The names, without ``self``, and True if it has ``**kwargs``.
    """
    parameters = inspect.signature(function).parameters.values()
    names = {
        p.name
        for p in parameters
        if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    }
    return names, any(p.kind == p.VAR_KEYWORD for p in parameters)


@pytest.mark.parametrize("dotted", sorted(STAND_INS))
def test_every_method_of_a_fake_exists_upstream_with_its_parameters(dotted):
    upstream = _upstream(dotted)
    for name, member in vars(STAND_INS[dotted]).items():
        if name in FAKE_ONLY or name == "__init__" or not callable(member):
            continue
        real = getattr(upstream, name, None)
        assert real is not None, f"{dotted} has no {name}"
        accepted, any_keyword = _parameters(real)
        missing = set() if any_keyword else _parameters(member)[0] - accepted
        assert not missing, f"{dotted}.{name} takes no {sorted(missing)}"


def _seams():
    """Each private lazy name a fake lists, with the fake that lists it."""
    listed = [("fakes", fakes.SHARED_SEAMS)]
    for backend in [*lazy.list_estimators(), "encoders"]:
        module = importlib.import_module(f"fakes.{backend}")
        listed.append((backend, module.LAZY_SEAMS))
    pairs = []
    for who, seams in listed:
        pairs.extend((who, dotted) for dotted in seams)
    return pairs


@pytest.mark.parametrize(("who", "dotted"), _seams())
def test_every_private_seam_a_fake_patches_exists_in_lazy(who, dotted):
    assert dotted.startswith("lazy."), f"{who}: {dotted} is not in lazy"
    fakes.resolve(dotted)
