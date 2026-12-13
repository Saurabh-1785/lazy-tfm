# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The exported checks (lazy.testing) pass on each of lazy's backends (tier B).

Loads each backend's checkpoint, so it runs only with
LAZY_RUN_CHECKPOINT_TESTS=1. Parametrised over lazy's own backends: a new
one is tested here automatically, and fails at once if it has no entry in
backend_settings.BACKEND_SETTINGS.

Runs on CPU, where chunking and the cache agree to float rounding; a GPU's
kernel choice and mixed precision change more digits with the batch shape.
"""

import backend_settings
import pytest

from lazy import testing
from lazy.models import registry

NAMES = sorted(registry.BUILTIN)


@pytest.mark.parametrize("name", NAMES)
def test_every_backend_has_checkpoint_test_settings(name):
    assert name in backend_settings.BACKEND_SETTINGS


CASES = []
for _name in NAMES:
    CASES.extend(
        pytest.param(_name, label, id=f"{_name}-{label}")
        for label in testing.backend_checks(_name)
    )


@pytest.mark.checkpoint
@pytest.mark.parametrize(("name", "label"), CASES)
def test_the_exported_checks_pass(name, label):
    settings = backend_settings.BACKEND_SETTINGS[name]
    testing.backend_checks(name, **settings)[label]()
