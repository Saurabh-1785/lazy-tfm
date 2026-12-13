# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The exported checks of lazy.testing, on a backend that meets the contract."""

import unittest

import fakes
import pytest

import lazy
from lazy import testing
from lazy.models import registry

# The fake LimiX needs no upstream package, and its densities, unlike the
# fake quantile backends', move with the features.
LABELS = list(testing.backend_checks("limix"))


@pytest.mark.parametrize("label", LABELS)
def test_every_check_passes_on_a_backend_that_meets_the_contract(
    label, monkeypatch
):
    pytest.importorskip("torch")
    fakes.install("limix", monkeypatch)
    testing.backend_checks("limix", **fakes.settings("limix"))[label]()


def test_the_gradient_checks_skip_a_backend_without_the_pass(monkeypatch):
    monkeypatch.delattr(lazy.LimiXBarDistribution, "_forward_group")
    for label in (
        "the_gradient_pass_matches_predict",
        "explain_gives_gradients",
    ):
        with pytest.raises(unittest.SkipTest, match="no differentiable"):
            testing.backend_checks("limix")[label]()


def test_an_unknown_backend_is_named(monkeypatch):
    with pytest.raises(lazy.UnknownNameError, match="mymodel"):
        testing.backend_checks("mymodel")
    assert "mymodel" not in registry.ESTIMATORS
