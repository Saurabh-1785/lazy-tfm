# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Finding LimiX's source and loading the parts of it the backend runs.

LimiX's code is a research repository. From commit 6ca65de on, it installs as
the package ``ldm_limix`` (``ldm-limix`` on PyPI), whose ``__init__`` imports
the whole predictor; before it, it installed as the top-level packages
``model``, ``inference``, ``utils`` and ``config`` -- names that collide with
anything else so generic. So nothing here imports it by name. Two
self-contained subtrees are loaded from wherever the source lives, under
private aliases:

* ``ldm_limix/model/v2_0`` (the network) as ``lazy.models._limix_ext.model``;
* ``ldm_limix/inference/v2_0`` (its preprocessing steps) as
  ``lazy.models._limix_ext.inference``.

A source from before commit 6ca65de holds them at the top level, as
``model/v2_0`` and ``inference/v2_0``.

No ``sys.path`` edits, no copies of LimiX's code in this package. The source
is found, in order, from ``$LAZY_LIMIX_SRC``, ``$LIMIX_SRC``, an installed
``ldm-limix`` or ``LimiX`` distribution
(``pip install "ldm-limix @ git+<REPOSITORY>@<commit>"``), or
:func:`cache_dir`. When none of them has it, the archive of
:data:`LIMIX_COMMIT` is downloaded from GitHub into :func:`cache_dir`, once,
like a checkpoint: nothing is installed, so the generic names never reach the
environment. That cached copy may be shared, so its files are checked against
:data:`LIMIX_MANIFEST` before any of them runs, and the code runs from a
private copy. Any other source's commit is checked against
:data:`LIMIX_COMMIT`, the one the backend was validated on, and a
:class:`LimiXSourceWarning` says so when they differ.

Typical usage example:

  limix = _limix_source.load()
  network, config = limix.loading.load_from_checkpoint(state)
"""

from __future__ import annotations

import atexit
from collections.abc import Iterator
import contextlib
import dataclasses
import functools
import hashlib
import importlib
from importlib import metadata
from importlib import util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import types
from typing import NoReturn
import urllib.request

from lazy import _compat
from lazy import _home
from lazy import _warnings

__all__ = [
    "ENV_VARS",
    "LIMIX_COMMIT",
    "REPOSITORY",
    "LimiXSourceWarning",
    "Source",
    "cache_dir",
    "fetch",
    "load",
    "locate",
    "missing_dependency",
]

LIMIX_COMMIT = "2fb28fb727859f3f3e558e6632c068491e9097b8"
"""The LimiX commit the backend was validated against."""
REPOSITORY = "https://github.com/limix-ldm-ai/LimiX"
"""Where LimiX's source is published."""
ENV_VARS = ("LAZY_LIMIX_SRC", "LIMIX_SRC")
"""Environment variables naming a LimiX checkout, in the order they are read."""
ARCHIVE = f"{REPOSITORY}/archive/{LIMIX_COMMIT}.tar.gz"
"""GitHub's archive of :data:`LIMIX_COMMIT`, which :func:`fetch` downloads."""
LIMIX_MANIFEST = (
    "0c480c41f70d6d39a7670d7f533e0e89e9bd35a3911b6edaa887ae0a76da7b24"
)
"""The hash of the two subtrees the backend runs, at :data:`LIMIX_COMMIT`: the
SHA-256 of one ``<path>\\t<file SHA-256>`` line per file, sorted by path,
bytecode caches left out (:func:`_manifest`).
"""
CACHE_ORIGIN = "lazy's cache"
"""The :attr:`Source.origin` of the source in :func:`cache_dir`."""

_ALIAS = "lazy.models._limix_ext"
_SUBTREES = {"model": ("model", "v2_0"), "inference": ("inference", "v2_0")}
# Where a source holds the subtrees: under ldm_limix/ from commit 6ca65de on,
# at its top level before it.
_PREFIXES = (("ldm_limix",), ())
# The names LimiX's distribution has had: ldm-limix from commit 6ca65de on.
_DISTRIBUTIONS = ("ldm-limix", "LimiX")
_LAYOUT = "model/v2_0 and inference/v2_0, under ldm_limix/ or at the top level"
# Loaded subtrees, keyed by source root: loading twice would give two copies
# of every class, which breaks isinstance checks inside LimiX's own code. The
# first source loaded is the one the process keeps.
_loaded: dict[pathlib.Path, types.SimpleNamespace] = {}
# Roots an environment variable named after the first load, already warned of.
_ignored: set[pathlib.Path] = set()
# Held through load(): two threads loading at once would load LimiX twice, and
# one could meet the other's triton stand-in.
_load_lock = threading.Lock()

_INSTALL_HINT = (
    "LimiXBarDistribution needs LimiX's source. lazy downloads it from "
    f"{ARCHIVE} on first use; on a machine without a "
    'network, run lazy.download_checkpoint("limix") on one with a network '
    "first, or point $LAZY_LIMIX_SRC at a checkout. Its dependencies come "
    "with pip install 'lazy-tfm[limix]'."
)

# The top-level modules LimiX's two subtrees import that are not in the
# standard library or lazy's own requirements: the limix extra's. triton, which
# they import too, has a stand-in (_triton).
_DEPENDENCIES = frozenset({"torch", "einops", "kditransform", "nvtx"})


class LimiXSourceWarning(_warnings.LazyWarning):
    """The LimiX source is not the commit the backend was validated on."""


@dataclasses.dataclass(frozen=True)
class Source:
    """Where LimiX's source was found.

    Attributes:
        root: The directory holding ``ldm_limix/``, or ``model/`` and
            ``inference/`` before LimiX's commit 6ca65de.
        commit: Its git commit, or None when it cannot be told.
        origin: How it was found: an environment variable's name,
            ``"installed <distribution> <version>"``, or
            :data:`CACHE_ORIGIN`.
    """

    root: pathlib.Path
    commit: str | None
    origin: str

    @property
    def package(self) -> str:
        """The ``"package"`` label of a provenance: where LimiX came from.

        ``"<distribution> <version>"`` for an installed LimiX, such as
        ``"ldm-limix 2.0.0"``, ``"LimiX (source checkout at <commit>)"`` for
        a checkout an environment variable names, and ``"LimiX (source
        archive at <commit>)"`` for the cache.
        """
        if self.origin.startswith("installed "):
            return self.origin.removeprefix("installed ")
        kind = "archive" if self.origin == CACHE_ORIGIN else "checkout"
        return f"LimiX (source {kind} at {self.commit or 'unknown commit'})"


def locate(*, download: bool = True) -> Source:
    """Finds LimiX's source, without importing any of it.

    Args:
        download: Download the source into :func:`cache_dir` when nothing
            else has it. Off, or with ``$HF_HUB_OFFLINE`` set, a source that
            is not already there is an error.

    Returns:
        Where it is, and at which commit.

    Raises:
        ImportError: If no source is found or can be downloaded, or an
            environment variable names a directory without LimiX's v2 code.
    """
    for name in ENV_VARS:
        value = os.environ.get(name)
        if value:
            root = pathlib.Path(value).expanduser().resolve()
            if not _subtrees(root):
                raise ImportError(
                    f"${name}={value} does not hold LimiX's {_LAYOUT}. "
                    f"{_INSTALL_HINT}"
                )
            return Source(root, _git_commit(root), f"${name}")
    distribution = _installed()
    if distribution is None:
        root = cache_dir()
        if not _subtrees(root):
            if not download or _offline():
                raise ImportError(
                    f"LimiX's source is not in {root}, and downloading it is "
                    f"off. {_INSTALL_HINT}"
                ) from None
            fetch()
        return Source(root, LIMIX_COMMIT, CACHE_ORIGIN)
    root = pathlib.Path(str(distribution.locate_file("")))
    if not _subtrees(root):
        raise ImportError(
            f"the installed LimiX at {root} lacks its {_LAYOUT}. "
            f"{_INSTALL_HINT}"
        )
    return Source(
        root,
        _installed_commit(distribution),
        f"installed {distribution.metadata['Name']} {distribution.version}",
    )


def _installed() -> metadata.Distribution | None:
    """The installed LimiX distribution, under either of its names."""
    for name in _DISTRIBUTIONS:
        try:
            return metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
    return None


def cache_dir() -> pathlib.Path:
    """Where :func:`fetch` unpacks LimiX's source.

    ``limix/<commit>`` under :func:`lazy.datasets.data_home`, so
    ``$LAZY_DATA_HOME`` moves it with the catalogs.

    Returns:
        The directory, which holds the source once :func:`fetch` has run.
    """
    return _home.data_home() / "limix" / LIMIX_COMMIT


def fetch() -> pathlib.Path:
    """Downloads LimiX's source at :data:`LIMIX_COMMIT` into the cache.

    A no-op when it is already there. The archive is unpacked next to
    :func:`cache_dir` and moved into place whole, so an interrupted download
    never leaves a half-written source behind.

    Returns:
        :func:`cache_dir`.

    Raises:
        ImportError: If the download fails, or the archive does not hold
            LimiX's v2 code.
    """
    root = cache_dir()
    if _subtrees(root):
        return root
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        archive = pathlib.Path(scratch) / "LimiX.tar.gz"
        try:
            with (
                urllib.request.urlopen(ARCHIVE, timeout=60) as response,
                archive.open("wb") as f,
            ):
                shutil.copyfileobj(response, f)
        except OSError as error:  # urllib's URLError is an OSError.
            raise ImportError(
                f"could not download LimiX's source from {ARCHIVE}: {error}. "
                f"{_INSTALL_HINT}"
            ) from error
        unpacked = pathlib.Path(scratch) / "unpacked"
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        # GitHub's archive holds one directory, LimiX-<commit>.
        tops = list(unpacked.iterdir())
        if len(tops) != 1 or not _subtrees(tops[0]):
            raise ImportError(
                f"the archive {ARCHIVE} does not hold LimiX's {_LAYOUT}."
            )
        if _manifest(_files(tops[0])) != LIMIX_MANIFEST:
            raise ImportError(
                f"the archive {ARCHIVE} does not hold the LimiX code lazy was "
                f"validated on: its files differ from commit {LIMIX_COMMIT}."
            )
        try:
            tops[0].rename(root)
        except OSError:
            if not _subtrees(root):  # Not another process's download.
                raise
    return root


def _offline() -> bool:
    """Whether ``$HF_HUB_OFFLINE`` asks for no downloads, as for weights."""
    value = os.environ.get("HF_HUB_OFFLINE", "")
    return value.strip().lower() in {"1", "true", "yes", "on"}


def load() -> types.SimpleNamespace:
    """Loads LimiX's network and preprocessing code under private aliases.

    The first successful load is kept for the rest of the process: later
    calls return it without looking for the source again, and a
    :class:`LimiXSourceWarning` says so if ``$LAZY_LIMIX_SRC`` or
    ``$LIMIX_SRC`` has since come to name another checkout.

    Returns:
        A namespace with ``loading`` (``model.v2_0.loading``), ``preprocess``
        (``inference.v2_0.preprocess``) and ``source`` (a :class:`Source`).

    Raises:
        ImportError: If the source cannot be found, or one of its own
            dependencies (``torch``, ``einops``, ``kditransform``, ``nvtx``)
            is missing.
    """
    with _load_lock:
        if _loaded:
            loaded = next(iter(_loaded.values()))
            _warn_if_redirected(loaded.source)
            return loaded
        source = locate()
        if source.commit != LIMIX_COMMIT:
            _warnings.warn(
                f"LimiX source at {source.root} ({source.origin}) is at commit "
                f"{source.commit or 'unknown'}; lazy was validated on "
                f"{LIMIX_COMMIT}. Results may differ.",
                LimiXSourceWarning,
            )
        if _ALIAS not in sys.modules:
            parent = types.ModuleType(_ALIAS)
            parent.__path__ = []
            sys.modules[_ALIAS] = parent
        # lazy's own cache may be shared, so its code runs only once checked,
        # and from a private copy: Python would also run a bytecode file
        # planted beside the sources.
        root = (
            _checked_copy(source.root)
            if source.origin == CACHE_ORIGIN
            else source.root
        )
        try:
            with _triton():
                for name, directory in _subtrees(root).items():
                    _load_package(f"{_ALIAS}.{name}", directory)
                namespace = types.SimpleNamespace(
                    loading=importlib.import_module(f"{_ALIAS}.model.loading"),
                    preprocess=importlib.import_module(
                        f"{_ALIAS}.inference.preprocess"
                    ),
                    source=source,
                )
            _compat.patch_quantile_transformers(namespace.preprocess)
        except ModuleNotFoundError as error:
            if (error.name or "").partition(".")[0] not in _DEPENDENCIES:
                raise
            raise missing_dependency(error.name or "") from error
        _loaded[source.root] = namespace
        return namespace


def _warn_if_redirected(source: Source) -> None:
    """Warns, once per root, when the environment names another source."""
    for name in ENV_VARS:
        value = os.environ.get(name)
        if not value:
            continue
        root = pathlib.Path(value).expanduser().resolve()
        if root != source.root and root not in _ignored:
            _ignored.add(root)
            _warnings.warn(
                f"${name}={value} names another LimiX source than the one "
                f"this process loaded, {source.root} ({source.origin}); "
                "LimiX's code cannot be loaded twice, so it keeps using that "
                "one. Restart Python to switch.",
                LimiXSourceWarning,
            )
        return


def missing_dependency(name: str) -> ImportError:
    """The error for one of LimiX's dependencies missing, with the fix.

    Args:
        name: The module that failed to import, such as ``"einops"``.

    Returns:
        An :class:`ImportError` naming it and how to install LimiX's
        dependencies and source.
    """
    top = name.partition(".")[0]
    return ImportError(
        f"LimiXBarDistribution needs {top!r}, one of LimiX's dependencies, "
        "which is not installed. Install them with pip install "
        "'lazy-tfm[limix]'.",
        name=name,
    )


@functools.cache
def has_triton() -> bool:
    """Whether triton is installed.

    Without it, LimiX's network runs on any device but CUDA, as
    :func:`_triton` explains. The answer is kept for the process, as LimiX's
    code is imported once, with triton or with the stand-in: a triton
    installed later would not reach it.

    Returns:
        Whether Python can find the ``triton`` package.
    """
    return util.find_spec("triton") is not None


@contextlib.contextmanager
def _triton() -> Iterator[None]:
    """Lets LimiX's network import triton, which PyTorch installs on Linux only.

    LimiX's triton modules use only ``triton.jit``, as a decorator, and
    ``triton.language.constexpr``, in signatures, when they are imported.
    They launch their kernels only on CUDA tensors, and call PyTorch's
    ``rms_norm`` on any other device. So when triton is not installed, a
    stand-in takes its place in ``sys.modules`` while LimiX's modules
    import, after torch, and only then. Its ``jit`` returns the function
    unchanged; any other name raises :class:`AttributeError`.

    Yields:
        Nothing; while it runs, triton or its stand-in can be imported.
    """
    if has_triton():
        yield
        return
    # torch probes for triton, so it must not import under the stand-in.
    # Without torch, LimiX's own import of it says what is missing.
    if util.find_spec("torch") is not None:
        importlib.import_module("torch")
    stand_in = types.ModuleType("triton")
    vars(stand_in).update(
        jit=lambda kernel: kernel,
        constexpr=object,
        language=stand_in,  # One module serves as both.
        __getattr__=_missing_triton,
    )
    names = ("triton", "triton.language")
    saved = {name: sys.modules[name] for name in names if name in sys.modules}
    sys.modules.update(dict.fromkeys(names, stand_in))
    try:
        yield
    finally:
        for name in names:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                del sys.modules[name]


def _missing_triton(attribute: str) -> NoReturn:
    """The triton stand-in's ``__getattr__`` (PEP 562), for names it lacks."""
    raise AttributeError(
        f"triton.{attribute} is needed, but triton is not installed. LimiX "
        "runs its triton kernels on a CUDA device only; on another device it "
        "needs none."
    )


def _files(root: pathlib.Path) -> list[tuple[str, bytes]]:
    """The subtrees' files under ``root``, without bytecode caches.

    Returns:
        ``(path, contents)`` pairs, the path relative to ``root`` with
        ``/`` separators, sorted by path.
    """
    found = []
    for directory in _subtrees(root).values():
        for path in directory.rglob("*"):
            name = path.relative_to(root)
            if path.is_file() and "__pycache__" not in name.parts:
                found.append((name.as_posix(), path.read_bytes()))
    return sorted(found)


def _manifest(files: list[tuple[str, bytes]]) -> str:
    """The hash :data:`LIMIX_MANIFEST` pins, of :func:`_files`' result."""
    lines = "".join(
        f"{name}\t{hashlib.sha256(data).hexdigest()}\n" for name, data in files
    )
    return hashlib.sha256(lines.encode()).hexdigest()


def _checked_copy(root: pathlib.Path) -> pathlib.Path:
    """Copies the cached subtrees into a private directory, once checked.

    The copy is written from the bytes that were hashed, and removed when
    the process exits; tracebacks into LimiX's code point into it.

    Args:
        root: lazy's cached LimiX source.

    Returns:
        The private copy, which holds the two subtrees.

    Raises:
        ImportError: If the cached files are not those of
            :data:`LIMIX_COMMIT`.
    """
    try:
        files = _files(root)
    except OSError as error:
        raise ImportError(
            f"cannot read LimiX's source in {root}: {error}. Delete {root} "
            'and run lazy.download_checkpoint("limix") again.'
        ) from error
    if _manifest(files) != LIMIX_MANIFEST:
        raise ImportError(
            f"LimiX's source in {root} is not the code of commit "
            f"{LIMIX_COMMIT}: its files were changed after download. Delete "
            f'{root} and run lazy.download_checkpoint("limix") again.'
        )
    copy = pathlib.Path(tempfile.mkdtemp(prefix="lazy-limix-"))
    owner = os.getpid()

    def remove() -> None:
        """Removes the copy, but not from a forked child exiting first."""
        if os.getpid() == owner:
            shutil.rmtree(copy, ignore_errors=True)

    atexit.register(remove)
    for name, data in files:
        path = copy / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return copy


def _subtrees(root: pathlib.Path) -> dict[str, pathlib.Path]:
    """The two subtrees the backend loads, by alias, under ``root``.

    Returns:
        Each subtree's directory, keyed by its alias in :data:`_SUBTREES`,
        under the first of :data:`_PREFIXES` that holds both; empty when
        none does.
    """
    for prefix in _PREFIXES:
        found = {
            name: root.joinpath(*prefix, *parts)
            for name, parts in _SUBTREES.items()
        }
        if all((path / "__init__.py").is_file() for path in found.values()):
            return found
    return {}


def _load_package(alias: str, directory: pathlib.Path) -> None:
    """Imports ``directory`` as the package ``alias``."""
    if alias in sys.modules:
        return
    spec = util.spec_from_file_location(
        alias,
        directory / "__init__.py",
        submodule_search_locations=[str(directory)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {directory} as {alias}")
    module = util.module_from_spec(spec)
    sys.modules[alias] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[alias]
        raise


def _git_commit(root: pathlib.Path) -> str | None:
    """The checkout's HEAD commit, or None outside a git repository."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _installed_commit(distribution: metadata.Distribution) -> str | None:
    """The commit a ``pip install git+...`` recorded, or None."""
    text = distribution.read_text("direct_url.json")
    if not text:
        return None
    try:
        record = json.loads(text)
    except json.JSONDecodeError:
        return None
    commit = record.get("vcs_info", {}).get("commit_id")
    return commit if isinstance(commit, str) else None
