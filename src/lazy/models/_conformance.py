# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The static contract a backend must meet before it can be registered.

:func:`lazy.models.registry.register` runs :func:`check_static` on every
backend, so none can join the registry without the uniform features: the
parameters (keyword-only, with the shared defaults), a coherent declaration of
what its model does natively, and a pinned checkpoint. The behavioral half of
the contract -- that the features also *work* -- is the conformance test
suite, which runs over everything registered.

Typical usage example:

  problems = _conformance.problems(MyBackend, "mine")
  _conformance.check_static(MyBackend, "mine")  # raises TypeError
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import inspect
import re
from typing import Any

from lazy.models import _ensemble
from lazy.models import _hub
from lazy.models import _transforms

__all__ = [
    "check_static",
    "overrides",
    "parameter_problems",
    "pins",
    "problems",
    "refuse",
]


def problems(cls: type, name: str) -> list[str]:
    """Lists every way ``cls`` falls short of the backend contract.

    Args:
        cls: The candidate backend class.
        name: The name it would be registered under.

    Returns:
        One message per problem; empty when the class conforms.
    """
    if not (
        isinstance(cls, type)
        and issubclass(cls, _ensemble.ContextEnsembleEstimator)
    ):
        return [f"{cls!r} is not a ContextEnsembleEstimator subclass"]
    found = []
    if cls.backend != name:
        found.append(f"backend = {cls.backend!r}, registered as {name!r}")
    found.extend(_version_problems(cls, name))
    found.extend(
        parameter_problems(
            cls, _ensemble.UNIFORM_PARAMS, _ensemble.UNIFORM_DEFAULTS
        )
    )
    found.extend(_declaration_problems(cls, name))
    return found


def overrides(cls: type, method: str) -> bool:
    """Whether a backend replaces a method of the shared base class.

    Args:
        cls: A :class:`~lazy.models.ContextEnsembleEstimator` subclass.
        method: The name of a method the base class defines.

    Returns:
        True if ``cls`` resolves ``method`` to another function.
    """
    return getattr(cls, method) is not getattr(
        _ensemble.ContextEnsembleEstimator, method
    )


def pins(
    cls: type[_ensemble.ContextEnsembleEstimator], name: str
) -> tuple[dict[str, _hub.Checkpoint], str | None]:
    """A backend's pinned checkpoints by version, and its default version.

    Args:
        cls: The backend class.
        name: The name it is, or would be, registered under.

    Returns:
        Those the class declares (``checkpoints`` and ``default_version``),
        or else those :mod:`lazy.models._hub` pins for ``name``, the
        default being None when it pins none.
    """
    if cls.checkpoints:
        declared = {spec.version: spec for spec in cls.checkpoints}
        return declared, cls.default_version
    pinned = {v: _hub.get_checkpoint(name, v) for v in _hub.list_versions(name)}
    return pinned, _hub.DEFAULT_VERSIONS.get(name)


def check_static(cls: type, name: str) -> None:
    """Raises unless ``cls`` meets the backend contract.

    Args:
        cls: The candidate backend class.
        name: The name it would be registered under.

    Raises:
        TypeError: If it falls short, listing every problem.
    """
    refuse(cls, problems(cls, name))


def refuse(cls: type, found: Sequence[str]) -> None:
    """Raises if a class has problems that keep it out of a registry.

    Args:
        cls: The candidate class.
        found: Its problems, one message each.

    Raises:
        TypeError: If there are any, listing every one.
    """
    if found:
        details = "\n  - ".join(found)
        name = getattr(cls, "__name__", repr(cls))
        raise TypeError(f"{name} cannot be registered:\n  - {details}")


def parameter_problems(
    cls: type, names: Sequence[str], defaults: Mapping[str, Any]
) -> list[str]:
    """The ways a constructor falls short of a set of shared parameters.

    Args:
        cls: The candidate class.
        names: The parameters its constructor must take, keyword-only.
        defaults: The default each of some of them must have.

    Returns:
        One message per problem: ``**kwargs``, a parameter that is missing,
        positional or without a default (so that ``cls()`` cannot build
        it), or another default than the shared one.
    """
    parameters = inspect.signature(cls.__init__).parameters  # type: ignore[misc]  # a class's own __init__
    found = []
    if any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
        found.append("__init__ takes **kwargs, which hides parameters")
    for name in names:
        parameter = parameters.get(name)
        if parameter is None:
            found.append(f"__init__ lacks the uniform parameter {name!r}")
        elif parameter.kind is not inspect.Parameter.KEYWORD_ONLY:
            found.append(f"{name!r} must be keyword-only")
    for parameter in list(parameters.values())[1:]:
        if parameter.default is inspect.Parameter.empty and (
            parameter.kind
            not in (parameter.VAR_KEYWORD, parameter.VAR_POSITIONAL)
        ):
            found.append(f"{parameter.name!r} has no default")
    for name, default in defaults.items():
        parameter = parameters.get(name)
        if parameter is not None and parameter.default != default:
            found.append(
                f"{name!r} defaults to {parameter.default!r}, not {default!r}"
            )
    return found


def _version_problems(
    cls: type[_ensemble.ContextEnsembleEstimator], name: str
) -> list[str]:
    """Checkpoints of this backend, each pinned to a commit with a recipe."""
    pinned, default = pins(cls, name)
    if default is None:
        return ["no pinned checkpoint: declare checkpoints and default_version"]
    found = [
        f"checkpoint {spec.key} is not of the backend {name!r}"
        for spec in cls.checkpoints
        if spec.backend != name
    ]
    if len(pinned) < len(cls.checkpoints):
        found.append("checkpoints declare a version twice")
    if default not in pinned:
        found.append(
            f"default_version {default!r} is not a version of checkpoints,"
            f" {sorted(pinned)}"
        )
    for version, spec in pinned.items():
        if not re.fullmatch("[0-9a-f]{40}", spec.revision or ""):
            found.append(
                f"checkpoint {name}:{version} pins no full commit hash "
                f"(revision={spec.revision!r})"
            )
        try:
            recipe = cls._pinned_recipe(version)
        except KeyError:
            recipe = {}
        if not recipe:
            found.append(f"no recipe for version {version!r} in recipes")
            continue
        for attribute in ("softmax_temperature_key", "outlier_threshold_key"):
            key = getattr(cls, attribute)
            if key is not None and key not in recipe:
                found.append(
                    f"{attribute} = {key!r} is not a key of the recipe of"
                    f" {version!r}"
                )
    return found


def _declaration_problems(
    cls: type[_ensemble.ContextEnsembleEstimator], name: str
) -> list[str]:
    """A coherent declaration of the model's native capabilities."""
    found = []
    if not cls.display_name:
        found.append("display_name must be set")
    if not (cls.upstream_package or overrides(cls, "_import_backend")):
        found.append("set upstream_package or override _import_backend")
    if cls.has_softmax and cls.softmax_temperature_key is None:
        found.append("has_softmax needs a softmax_temperature_key")
    if cls.native_output not in ("histogram", "quantiles"):
        found.append(f"native_output {cls.native_output!r} is not known")
    found.extend(_combination_problems(cls))
    found.extend(_class_problems(cls, name))
    # Removed from the contract: a backend that still sets one would be
    # ignored without a word.
    for removed, instead in (
        ("exact_chunking", "every backend's chunking is checked to rounding"),
        ("member_trim_fraction", "override _member_trim_fraction instead"),
    ):
        if hasattr(cls, removed):
            found.append(f"{removed} was removed; {instead}")
    for flag in (
        "supports_native_bagging",
        "chunks_queries",
        "has_softmax",
        "native_outlier_clipping",
        "native_feature_shuffle",
        "native_categorical",
        "cpu_friendly",
    ):
        if not isinstance(getattr(cls, flag), bool):
            found.append(f"{flag} must be a bool")
    for listed in (
        "cpu_friendly_versions",
        "ranking_versions",
        "differentiable_versions",
    ):
        unknown_versions = sorted(
            set(getattr(cls, listed) or ()) - set(pins(cls, name)[0])
        )
        if unknown_versions:
            found.append(f"{listed} names unknown {unknown_versions}")
    if True not in cls.kv_cache_modes or False not in cls.kv_cache_modes:
        found.append("kv_cache_modes must include True and False")
    vocabulary = set(_transforms.BASE_TRANSFORMS)
    vocabulary |= {name + "+original" for name in _transforms.BASE_TRANSFORMS}
    unknown = sorted(set(cls.native_transforms) - vocabulary)
    if unknown:
        found.append(f"native_transforms has unknown names {unknown}")
    if cls.native_transforms and "none" not in cls.native_transforms:
        found.append("native_transforms must include 'none' (for scaffolds)")
    return found


def _class_problems(
    cls: type[_ensemble.ContextEnsembleEstimator], name: str
) -> list[str]:
    """Valid class limits, and both class hooks or neither.

    A limit of a version the backend does not pin is ignored rather than
    refused, as a subclass that pins other versions inherits its parent's.
    """
    found = []
    versions = set(pins(cls, name)[0])
    for version, limit in cls.max_classes.items():
        if not _ensemble.is_integer(limit) or limit < 2:
            found.append(f"max_classes[{version!r}] must be an int >= 2")
    for version, way in cls.many_classes.items():
        if way not in _ensemble.MANY_CLASSES:
            found.append(
                f"many_classes[{version!r}] = {way!r} is not one of "
                f"{_ensemble.MANY_CLASSES}"
            )
        if version not in cls.max_classes:
            found.append(f"many_classes[{version!r}] needs a max_classes")
    if not (
        isinstance(cls.unconfirmed_classes, frozenset)
        and cls.unconfirmed_classes <= set(cls.max_classes)
    ):
        found.append("unconfirmed_classes must be a frozenset of max_classes")
    hooks = [
        overrides(cls, hook)
        for hook in ("_fit_class_group", "_predict_class_group")
    ]
    if any(hooks) and not all(hooks):
        found.append(
            "a classifier implements both _fit_class_group and "
            "_predict_class_group"
        )
    if all(hooks) and not versions <= set(cls.max_classes):
        found.append(
            "a classifier declares max_classes for every version: "
            f"{sorted(versions - set(cls.max_classes))} lack one"
        )
    return found


def _combination_problems(
    cls: type[_ensemble.ContextEnsembleEstimator],
) -> list[str]:
    """A member combination the model's outputs and hooks support."""
    found = []
    if cls.member_combination not in (
        "mixture",
        "quantile_average",
        "quantile_trimmed_average",
    ):
        found.append(
            f"member_combination {cls.member_combination!r} is not known"
        )
    if cls.member_combination.startswith("quantile") and (
        cls.native_output != "quantiles"
    ):
        found.append(
            f"{cls.member_combination} needs native_output='quantiles'"
        )
    # The default _predict_members only raises.
    inherited = vars(_ensemble.ContextEnsembleEstimator)["_predict_members"]
    if (
        cls.member_combination == "quantile_trimmed_average"
        and cls._predict_members is inherited
    ):
        found.append("quantile_trimmed_average needs _predict_members")
    trim = vars(_ensemble.ContextEnsembleEstimator)["_member_trim_fraction"]
    if (
        cls.member_combination != "quantile_trimmed_average"
        and cls._member_trim_fraction is not trim
    ):
        found.append("_member_trim_fraction needs quantile_trimmed_average")
    return found
