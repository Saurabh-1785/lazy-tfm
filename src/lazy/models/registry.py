# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The backend registry: which estimators exist and what they are called.

Kept in its own module so that :class:`lazy.models.lazy_model.LazyModel` can
look a backend up without :mod:`lazy.models` having to import it first.

A backend is a :class:`lazy.models.ContextEnsembleEstimator` subclass with
pinned checkpoints and a recipe for every version (``recipes``).
:func:`register` adds it, once it meets the static contract
(:mod:`lazy.models._conformance`), to :class:`~lazy.models.LazyModel`,
:class:`~lazy.models.LazyEnsembleModel` and :func:`list_estimators`.
lazy's own backends pin their checkpoints in :mod:`lazy.models._hub`, and
tests/lazy/test_backend_completeness.py lists what else each one needs (a
pip extra, a docs page, golden densities, test fakes).

A backend from another package declares its checkpoints on the class
(``checkpoints`` and ``default_version``), and names the class in the entry
point group :data:`ENTRY_POINT_GROUP` of its package. Importing lazy
registers it. :mod:`lazy.testing` holds the checks that its authors run on
it.
"""

from __future__ import annotations

import dataclasses
from importlib import metadata
from typing import Any

from lazy import _warnings
from lazy import base
from lazy.models import _conformance
from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import causilo
from lazy.models import kumo
from lazy.models import limix
from lazy.models import seldon
from lazy.models import tabfm
from lazy.models import tabicl
from lazy.models import tabpfn

__all__ = [
    "BUILTIN",
    "ENTRY_POINT_GROUP",
    "ESTIMATORS",
    "get_estimator",
    "list_estimators",
    "register",
]

ENTRY_POINT_GROUP = "lazy_tfm.backends"
"""The entry point group in which a package names its backend classes, each
under its backend name, such as ``mymodel = "lazy_mymodel:MyModelQuantile"``.
"""

ESTIMATORS: dict[str, type[base.BaseDensityRegressor]] = {}
"""Short name -> estimator class.

These names are what :class:`~lazy.models.LazyModel` and :func:`get_estimator`
accept, and what the benchmark tables record. Filled only through
:func:`register`.
"""


def register(name: str, cls: type[_ensemble.ContextEnsembleEstimator]) -> None:
    """Adds a backend from another package to the registry.

    The class declares its pinned weights (``checkpoints``) and the version
    it loads by default (``default_version``), which join
    :func:`lazy.get_checkpoint` and :func:`lazy.list_versions`. A package
    that names the class in the entry point group :data:`ENTRY_POINT_GROUP`
    is registered when lazy is imported; this function is for a backend in
    a script or a notebook. Registering a name again from the same module
    replaces it.

    Args:
        name: The short name :class:`~lazy.models.LazyModel` will know it by,
            the class's ``backend``.
        cls: The backend class.

    Raises:
        TypeError: If the class declares no checkpoints, or does not meet
            the backend contract; the message lists every problem.
        ValueError: If another package, another module or lazy itself has
            registered ``name``, or it is a modality of the encoders.
    """
    _register(name, cls, plugin=cls.__module__)


def _register(
    name: str,
    cls: type[_ensemble.ContextEnsembleEstimator],
    *,
    plugin: str | None,
) -> None:
    """Adds a backend once it meets the contract, with its checkpoints.

    Args:
        name: The backend name.
        cls: The backend class.
        plugin: What registered it, for its provenance; None for lazy's own.

    Raises:
        TypeError: If the class does not meet the backend contract.
        ValueError: If ``name`` is taken by the encoders, or by another
            source than ``plugin``.
    """
    if name in _hub.DEFAULT_ENCODER_MODELS:
        raise ValueError(
            f"{name!r} is a modality of the encoders, whose checkpoints it"
            " names: register the backend under another name"
        )
    if plugin is not None and name in ESTIMATORS:
        holder = _hub.get_checkpoint(name).plugin
        if holder != plugin:
            raise ValueError(
                f"{name!r} is already registered by {holder or 'lazy'}:"
                " register the backend under another name"
            )
    _conformance.check_static(cls, name)
    # The contract reads the pins a name already has when a class declares
    # none, so a class registered again must declare its own.
    if plugin is not None and not cls.checkpoints:
        raise TypeError(
            f"{cls.__name__} declares no checkpoints: set checkpoints and"
            " default_version"
        )
    for key, spec in list(_hub.CHECKPOINTS.items()):
        if spec.backend == name and spec.plugin is not None:
            del _hub.CHECKPOINTS[key]
    for spec in cls.checkpoints:
        pinned = dataclasses.replace(spec, plugin=plugin)
        _hub.CHECKPOINTS[pinned.key] = pinned
    if plugin is not None:
        _hub.DEFAULT_VERSIONS[name] = cls.default_version
    ESTIMATORS[name] = cls


for _cls in (
    causilo.CausiloQuantile,
    kumo.KumoQuantile,
    limix.LimiXBarDistribution,
    seldon.SeldonQuantile,
    tabfm.TabFMHistogram,
    tabicl.TabICLQuantile,
    tabpfn.TabPFNBarDistribution,
):
    _register(_cls.backend or "", _cls, plugin=None)

BUILTIN: frozenset[str] = frozenset(ESTIMATORS)
"""The names of lazy's own backends, which no other package can take."""


def _load_plugins() -> None:
    """Registers the backends that installed packages name.

    A backend that fails to import or to register, or takes a name already
    registered, is left out with a :class:`~lazy.LazyWarning`, so that one
    broken package cannot stop ``import lazy``.
    """
    for entry in metadata.entry_points(group=ENTRY_POINT_GROUP):
        dist = entry.dist
        source = f"{dist.name} {dist.version}" if dist else entry.value
        try:
            _register(entry.name, entry.load(), plugin=source)
        except Exception as error:  # noqa: BLE001 - see the docstring.
            _warnings.warn(
                f"The backend {entry.name!r} of {source} is not registered:"
                f" {error}",
                _warnings.LazyWarning,
            )


_load_plugins()


def list_estimators() -> list[str]:
    """Returns the backend names, sorted.

    Examples:
        >>> list_estimators()
        ['causilo', 'kumo', 'limix', 'seldon', 'tabfm', 'tabicl', 'tabpfn']
    """
    return sorted(ESTIMATORS)


def get_estimator(name: str, **params: Any) -> base.BaseDensityRegressor:
    """Constructs the *concrete* backend class registered under ``name``.

    Prefer :class:`lazy.models.lazy_model.LazyModel`, which is the same lookup
    with the common API wrapped around it. This is the lower-level door, for
    when you want the backend object itself.

    Args:
        name: A backend name; one of :func:`list_estimators`.
        **params: Passed to the backend's constructor.

    Returns:
        The unfitted backend estimator.

    Raises:
        UnknownNameError: If no backend is registered under ``name``.

    Examples:
        >>> get_estimator("tabicl", n_estimators=16)
        TabICLQuantile(n_estimators=16)
    """
    try:
        cls = ESTIMATORS[name]
    except KeyError:
        raise _hub.unknown_name("backend", name, list_estimators()) from None
    return cls(**params)
