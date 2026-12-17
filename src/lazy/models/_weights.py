# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Loaded networks, shared by every fit in the process.

A fit reads its checkpoint from disk and builds the network on the device,
which on a GPU is most of what a small fit costs. Nothing a fit learns is
stored in the network -- the in-context state, key/value caches included,
lives in the fitted model -- so a second fit with the same weights, on the
same device and in the same precision, can run on the network the first one
loaded. A grid search, a cross-validation or a sweep over ``n_estimators``
then loads each network once.

A network is filed under everything that changes what is loaded: the
backend, the version, the checkpoint file and its pinned revision, the
device, the precision of the weights, and the loader itself (a stand-in
loader in a test is a different network). Each is held once, and
:func:`clear_model_cache` lets go of them all. A fitted model keeps a
reference to the network it ran on, so the memory comes back only once those
models are gone too.

The cache is on by default. ``$LAZY_MODEL_CACHE=0`` turns it off for a
process, and :func:`set_model_cache` at run time; off, every fit loads its
own network, as it did before the cache existed.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
import gc
import os
import sys
import threading
from typing import Any, TypeVar

from lazy.models import _hub

__all__ = [
    "ENV_VAR",
    "clear_model_cache",
    "key",
    "model_cache_enabled",
    "network",
    "set_model_cache",
]

ENV_VAR = "LAZY_MODEL_CACHE"
"""The environment variable that turns the cache off, with ``0``, ``false``,
``no`` or ``off``.
"""

_OFF = frozenset({"0", "false", "no", "off"})

_T = TypeVar("_T")

# The process-wide store. It is mutable global state by design: sharing
# across estimators is its purpose. Every access holds _LOCK, which is never
# held while a network loads: a load holds only its own key's lock in
# _LOADING, so different networks load at once, and clearing the cache
# never waits for one. _generation counts the clears, so that a load
# a clear overtook is handed back but not filed.
_NETWORKS: dict[tuple[Hashable, ...], Any] = {}
_LOADING: dict[tuple[Hashable, ...], threading.RLock] = {}
_generation = 0
_LOCK = threading.Lock()
# The switch: None defers to $LAZY_MODEL_CACHE, and set_model_cache
# overrides it.
_switch: bool | None = None


def model_cache_enabled() -> bool:
    """Returns whether fits share loaded networks.

    Returns:
        The value :func:`set_model_cache` last set, or else whether
        ``$LAZY_MODEL_CACHE`` leaves the cache on.
    """
    if _switch is not None:
        return _switch
    return os.environ.get(ENV_VAR, "1").strip().lower() not in _OFF


def set_model_cache(enabled: bool) -> None:
    """Turns sharing loaded networks across fits on or off.

    Turning it off also lets go of every network held, as
    :func:`clear_model_cache` does.

    Args:
        enabled: Whether later fits reuse a network an earlier fit loaded.
    """
    global _switch
    _switch = bool(enabled)
    if not enabled:
        clear_model_cache()


def clear_model_cache() -> int:
    """Lets go of every loaded network the package holds.

    A fitted model keeps the network it ran on, so the memory is returned
    only once no fitted model refers to it either. The caches an upstream
    package keeps of its own go too (each backend's
    ``clear_upstream_caches``), and freed GPU memory is handed back to the
    driver.

    Returns:
        How many networks were dropped.
    """
    global _generation
    with _LOCK:
        dropped = len(_NETWORKS)
        _NETWORKS.clear()
        _generation += 1
    _clear_upstream_caches()
    if dropped:
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        if torch is not None and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return dropped


def _clear_upstream_caches() -> None:
    """Runs every registered backend's ``clear_upstream_caches`` hook."""
    # Imported here: the registry imports every backend, and they import
    # this module.
    from lazy.models import _ensemble  # noqa: PLC0415
    from lazy.models import registry  # noqa: PLC0415

    for cls in registry.ESTIMATORS.values():
        if issubclass(cls, _ensemble.ContextEnsembleEstimator):
            cls.clear_upstream_caches()


def key(
    backend: str,
    version: str,
    checkpoint: os.PathLike[str] | str,
    device: Any,
    precision: Any,
    *extra: Hashable,
    checkpoint_key: str | None = None,
) -> tuple[Hashable, ...]:
    """The key a loaded network is filed under.

    Args:
        backend: The backend's name, as in :data:`lazy.ESTIMATORS`, or an
            encoder's modality.
        version: The model version, or an encoder's model.
        checkpoint: The checkpoint file or snapshot directory loaded.
        device: The device the network ends up on.
        precision: The dtype the weights end up in, or whatever setting
            decides it.
        *extra: Anything else that changes what the loader returns, the
            loader itself included.
        checkpoint_key: Optional checkpoint table key overriding
            ``f"{backend}:{version}"`` (for split classifier specs).

    Returns:
        A hashable key; its revision is the one pinned for that version.
    """
    spec = _hub.tables(backend)[0].get(checkpoint_key or f"{backend}:{version}")
    revision = None if spec is None else spec.revision
    return (
        backend,
        version,
        os.fspath(checkpoint),
        revision,
        str(device),
        str(precision),
        *extra,
    )


def network(cache_key: tuple[Hashable, ...], load: Callable[[], _T]) -> _T:
    """Returns the network filed under ``cache_key``, loading it if need be.

    Two threads asking for the same network load it once: the second waits
    for the first. Only that key waits, so other networks load meanwhile,
    and :func:`clear_model_cache` never waits for a load. A load still
    running when the cache is cleared is returned to its caller but not
    kept.

    Args:
        cache_key: What :func:`key` returned for the network.
        load: Loads the network; called only on a miss, or every time when
            the cache is off.

    Returns:
        The network, or what ``load`` returns with it.
    """
    if not model_cache_enabled():
        return load()
    with _LOCK:
        if cache_key in _NETWORKS:
            return _NETWORKS[cache_key]
        loading = _LOADING.setdefault(cache_key, threading.RLock())
    with loading:
        with _LOCK:
            if cache_key in _NETWORKS:
                return _NETWORKS[cache_key]
            generation = _generation
        try:
            loaded = load()
        except BaseException:
            _done_loading(cache_key, loading)
            raise
        _done_loading(cache_key, loading, loaded, generation)
        return loaded


def _done_loading(
    cache_key: tuple[Hashable, ...],
    loading: threading.RLock,
    loaded: Any = None,
    generation: int | None = None,
) -> None:
    """Files a loaded network and retires the lock its load held.

    Both happen at once, so a caller arriving in between neither misses the
    network nor starts a second load.

    Args:
        cache_key: The network's key.
        loading: The key's lock in ``_LOADING``.
        loaded: The network, when the load succeeded.
        generation: ``_generation`` when the load began, or ``None`` when it
            failed; a clear since then leaves the network unfiled.
    """
    with _LOCK:
        if _LOADING.get(cache_key) is loading:
            del _LOADING[cache_key]
        if generation is not None and generation == _generation:
            _NETWORKS[cache_key] = loaded
