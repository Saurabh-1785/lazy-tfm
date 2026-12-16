# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey

import dataclasses
import json
import pathlib
import re
import types
import warnings

import huggingface_hub
import numpy as np
import pytest
import standins

import lazy
from lazy import _cli
from lazy.models import _hub
from lazy.models import registry


def _explode(*args, **kwargs):
    raise AssertionError("constructing an estimator must not touch the hub")


def test_registered_names():
    assert lazy.list_estimators() == sorted(lazy.ESTIMATORS)
    # The shipped backends stay registered, whatever joins them.
    assert {"limix", "tabfm", "tabicl", "tabpfn"} <= set(lazy.ESTIMATORS)


@pytest.mark.parametrize("name", sorted(lazy.ESTIMATORS))
def test_the_package_docstrings_name_every_backend(name):
    cls = lazy.ESTIMATORS[name]
    package = " ".join(lazy.__doc__.split())
    entry = " ".join(lazy.models.lazy_model.__doc__.split())
    model = " ".join(lazy.LazyModel.__doc__.split())
    assert f"``{name}``" in package
    assert f'LazyModel("{name}"' in entry
    assert f"{cls.__module__}.{cls.__name__}" in entry
    assert f"{cls.__module__}.{cls.__name__}" in model
    for version in cls.cpu_friendly_versions:
        assert f'``"{name}"`` at ``version="{version}"``' in model
    if cls.cpu_friendly:
        assert f'CPU-friendly (``"{name}"``)' in model


@pytest.mark.parametrize("name", sorted(lazy.ESTIMATORS))
def test_get_estimator_builds_a_photoz_estimator(name):
    est = lazy.get_estimator(name)
    assert isinstance(est, lazy.BaseDensityRegressor)
    assert isinstance(est, lazy.ESTIMATORS[name])


def test_get_estimator_forwards_parameters():
    assert lazy.get_estimator("tabfm", n_dither=3).n_dither == 3


def test_unknown_parameter_is_rejected_by_the_constructor():
    with pytest.raises(TypeError):
        lazy.get_estimator("tabicl", not_a_parameter=1)


def test_every_estimator_has_a_default_version():
    """`LazyModel(name)` has to resolve to weights with no version given."""
    for name in lazy.list_estimators():
        assert name in lazy.DEFAULT_VERSIONS
        assert lazy.get_checkpoint(name).version == lazy.DEFAULT_VERSIONS[name]


def test_every_checkpoint_is_pinned():
    """An unpinned checkpoint would silently change published numbers."""
    for key, spec in lazy.CHECKPOINTS.items():
        assert key == spec.key, (
            "a key that disagrees with its record points at the wrong weights"
        )
        assert spec.backend in lazy.ESTIMATORS
        assert spec.repo_id and spec.package and spec.version
        assert re.fullmatch("[0-9a-f]{40}", spec.revision or ""), (
            f"{key} must pin a full commit hash, not {spec.revision!r}"
        )
        assert spec.license_note


def test_a_version_is_reachable_by_name_or_key():
    assert (
        lazy.get_checkpoint("tabpfn", "v2.5") is lazy.CHECKPOINTS["tabpfn:v2.5"]
    )
    assert lazy.get_checkpoint("tabpfn:v2.5") is lazy.CHECKPOINTS["tabpfn:v2.5"]
    assert (
        lazy.get_checkpoint("tabpfn").version == lazy.DEFAULT_VERSIONS["tabpfn"]
    )


def test_list_versions_is_sorted_and_scoped_to_one_backend():
    assert lazy.list_versions("tabpfn") == [
        "v2",
        "v2.5",
        "v2.6",
        "v3",
        "v3.5",
        "v3.5-fast",
    ]
    assert lazy.list_versions("tabicl") == ["v2"]
    assert not lazy.list_versions("tabdpt")


def test_provenance_identifies_the_weights_and_the_code():
    """What a results table needs pasted beside it, nothing machine-specific."""
    record = lazy.get_checkpoint("tabpfn", "v3").provenance(device="cuda")
    assert record["backend"] == "tabpfn"
    assert record["version"] == "v3"
    assert record["repo_id"] == "Prior-Labs/tabpfn_3"
    assert record["revision"] == "24a16a89d245878b846555110985634aa2e656d7"
    assert record["package"].startswith("tabpfn ")
    assert record["lazy"].startswith("lazy-tfm ")
    assert record["device"] == "cuda"
    home = str(pathlib.Path.home())
    assert not any(isinstance(v, str) and home in v for v in record.values()), (
        "a provenance record travels between machines, so it carries no local"
        " paths"
    )


def test_provenance_has_the_documented_keys():
    for spec in lazy.CHECKPOINTS.values():
        assert tuple(spec.provenance()) == _hub.PROVENANCE_KEYS


def test_provenance_is_json_serialisable():
    """It is meant to be written out beside a results table."""
    for spec in lazy.CHECKPOINTS.values():
        assert (
            json.loads(json.dumps(spec.provenance(device="cpu")))["version"]
            == spec.version
        )


def test_constructing_an_estimator_downloads_nothing(monkeypatch):
    monkeypatch.setattr("lazy.models._hub.Checkpoint.download", _explode)
    for name in lazy.list_estimators():
        lazy.get_estimator(name)


def _recording_hub(monkeypatch, cached):
    """Replaces both Hub download calls; returns the local_files_only log."""
    calls = []

    def fetch(**kwargs):
        calls.append(kwargs["local_files_only"])
        if kwargs["local_files_only"] and not cached:
            raise huggingface_hub.utils.LocalEntryNotFoundError("not cached")
        return "/cache/weights"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetch)
    # A fetched snapshot is confirmed against the repository's file list.
    monkeypatch.setattr(
        huggingface_hub.HfApi, "list_repo_files", lambda *a, **k: []
    )
    return calls


# A single file is cached only once whole. A snapshot (TabFM's) must also be
# confirmed complete before the network is skipped; tests/lazy/test_hub.py
# covers that.
@pytest.mark.parametrize("key", ["tabicl:v2"])
def test_a_cached_pinned_checkpoint_never_touches_the_network(monkeypatch, key):
    calls = _recording_hub(monkeypatch, cached=True)
    assert lazy.CHECKPOINTS[key].download() == pathlib.Path("/cache/weights")
    assert calls == [True]


@pytest.mark.parametrize("key", ["tabicl:v2", "tabfm:v1.0"])
def test_an_uncached_pinned_checkpoint_is_downloaded(monkeypatch, key):
    calls = _recording_hub(monkeypatch, cached=False)
    assert lazy.CHECKPOINTS[key].download() == pathlib.Path("/cache/weights")
    assert calls == [True, False]


def test_offline_lookup_stays_offline(monkeypatch):
    calls = _recording_hub(monkeypatch, cached=False)
    assert not lazy.is_cached("tabicl")
    assert calls == [True]


def test_shared_code_reaches_a_backend_through_its_hooks(monkeypatch):
    calls = []

    class Hooked(standins.HistogramStandIn):
        @classmethod
        def prefetch(cls, version, *, download=True):
            calls.append(("prefetch", version, download))

        @classmethod
        def clear_upstream_caches(cls):
            calls.append(("clear_upstream_caches",))

        @classmethod
        def setup(cls, *, dry_run):
            calls.append(("setup", dry_run))
            return False

    monkeypatch.setattr(registry, "ESTIMATORS", {"tabicl": Hooked})
    _recording_hub(monkeypatch, cached=True)
    lazy.download_checkpoint("tabicl")
    assert lazy.is_cached("tabicl")
    lazy.clear_model_cache()
    assert _cli.main(["setup", "--dry-run"]) == 1
    assert calls == [
        ("prefetch", "v2", True),
        ("prefetch", "v2", False),
        ("clear_upstream_caches",),
        ("setup", True),
    ]


def _fit_data():
    generator = np.random.default_rng(0)
    return generator.normal(size=(20, 2)), generator.uniform(size=20)


_UNKNOWN_BACKEND = {
    "get_estimator": lambda: lazy.get_estimator("tabpf"),
    "get_checkpoint": lambda: lazy.get_checkpoint("tabpf"),
    "download_checkpoint": lambda: lazy.download_checkpoint("tabpf"),
    "LazyModel": lambda: lazy.LazyModel("tabpf").fit(*_fit_data()),
    "LazyEnsembleModel": lambda: lazy.LazyEnsembleModel(["tabpf"]).fit(
        *_fit_data()
    ),
}
_UNKNOWN_VERSION = {
    "get_checkpoint": lambda: lazy.get_checkpoint("tabpfn", "v9"),
    "download_checkpoint": lambda: lazy.download_checkpoint("tabpfn:v9"),
    "LazyModel": lambda: lazy.LazyModel("tabpfn", version="v9").fit(
        *_fit_data()
    ),
    "LazyEnsembleModel": lambda: lazy.LazyEnsembleModel(
        [lazy.get_estimator("tabpfn", version="v9")]
    ).fit(*_fit_data()),
    "backend fit": lambda: lazy.TabPFNBarDistribution(version="v9").fit(
        *_fit_data()
    ),
}


@pytest.mark.parametrize(
    ("call", "word", "choices"),
    [
        pytest.param(call, "backend", lazy.list_estimators(), id=f"backend-{k}")
        for k, call in _UNKNOWN_BACKEND.items()
    ]
    + [
        pytest.param(
            call, "version", lazy.list_versions("tabpfn"), id=f"version-{k}"
        )
        for k, call in _UNKNOWN_VERSION.items()
    ],
)
def test_every_entry_point_rejects_an_unknown_name_with_the_same_error(
    call, word, choices
):
    with pytest.raises(lazy.UnknownNameError) as caught:
        call()
    message = str(caught.value)
    assert message.startswith(f"unknown {word} '")
    assert all(repr(choice) in message for choice in choices)


def test_unknown_name_error_is_both_a_key_error_and_a_value_error():
    error = lazy.UnknownNameError("unknown backend 'x'; known: ['a']")
    assert isinstance(error, KeyError)
    assert isinstance(error, ValueError)
    assert str(error) == "unknown backend 'x'; known: ['a']"
    assert str(lazy.UnknownNameError()) == ""


@pytest.mark.parametrize(
    ("name", "version"), [("tabpf", None), ("tabpfn", "v9")]
)
def test_is_cached_refuses_an_unknown_name(name, version):
    with pytest.raises(lazy.UnknownNameError, match="known: \\["):
        lazy.is_cached(name, version)


def test_is_cached_is_false_for_a_known_checkpoint_that_is_not_cached(
    monkeypatch,
):
    def offline(self, *, local_files_only=False):
        raise OSError("not in the cache")

    monkeypatch.setattr(_hub.Checkpoint, "_fetch", offline)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not lazy.is_cached("tabpfn")


def test_a_backend_cannot_take_the_name_of_a_modality():
    with pytest.raises(ValueError, match="'text' is a modality"):
        lazy.models.registry.register("text", lazy.models.TabICLQuantile)
    assert "text" not in lazy.ESTIMATORS


# -- backends from other packages --------------------------------------------


@pytest.fixture
def tables():
    """Restores everything registering a backend writes."""
    saved = [
        (table, dict(table))
        for table in (lazy.ESTIMATORS, lazy.CHECKPOINTS, lazy.DEFAULT_VERSIONS)
    ]
    yield
    for table, before in saved:
        table.clear()
        table.update(before)


def _plugin(name="mymodel", versions=("v2",), default="v2"):
    """A backend from another package: TabICL's model under another name."""
    spec = lazy.get_checkpoint("tabicl", "v2")
    return type(
        "MyModel",
        (lazy.TabICLQuantile,),
        {
            "backend": name,
            "checkpoints": tuple(
                dataclasses.replace(spec, backend=name, version=v)
                for v in versions
            ),
            "default_version": default,
            "recipes": {v: lazy.TabICLQuantile.recipes["v2"] for v in versions},
            # TabICL classifies, so a class of it declares its limits.
            "max_classes": dict.fromkeys(versions, 10),
            "many_classes": dict.fromkeys(versions, "hierarchical"),
        },
    )


def test_a_registered_backend_is_found_by_its_name(tables):
    cls = _plugin(versions=("v1", "v2"))
    lazy.models.register("mymodel", cls)
    assert lazy.list_estimators()[-1] == "tabpfn"
    assert "mymodel" in lazy.list_estimators()
    assert lazy.list_versions("mymodel") == ["v1", "v2"]
    assert lazy.get_checkpoint("mymodel").version == "v2"
    assert type(lazy.LazyModel("mymodel")._build()) is cls
    record = lazy.get_checkpoint("mymodel").provenance()
    assert record["plugin"] == cls.__module__
    assert lazy.get_checkpoint("tabicl").provenance()["plugin"] is None


def test_registering_again_replaces_the_versions(tables):
    lazy.models.register("mymodel", _plugin(versions=("v1", "v2")))
    lazy.models.register("mymodel", _plugin(versions=("v3",), default="v3"))
    assert lazy.list_versions("mymodel") == ["v3"]


def test_a_refused_backend_leaves_the_registry_as_it_was(tables):
    written = (lazy.ESTIMATORS, lazy.CHECKPOINTS, lazy.DEFAULT_VERSIONS)
    before = [dict(table) for table in written]
    broken = _plugin(versions=("v1",), default="v1")
    broken.recipes = {}
    with pytest.raises(TypeError, match="no recipe for version 'v1'"):
        lazy.models.register("mymodel", broken)
    assert [dict(table) for table in written] == before


@pytest.mark.parametrize(
    ("attributes", "problem"),
    [
        ({"default_version": "v9"}, "default_version 'v9' is not a version"),
        ({"backend": "other"}, "is not of the backend 'mymodel'"),
    ],
)
def test_declared_checkpoints_that_cannot_be_pinned_are_refused(
    tables, attributes, problem
):
    cls = _plugin(name=attributes.get("backend", "mymodel"))
    cls.default_version = attributes.get("default_version", "v2")
    with pytest.raises(TypeError, match=problem):
        lazy.models.register("mymodel", cls)
    assert "mymodel" not in lazy.ESTIMATORS


def test_a_version_declared_twice_is_refused(tables):
    with pytest.raises(TypeError, match="declare a version twice"):
        lazy.models.register("mymodel", _plugin(versions=("v2", "v2")))


def test_another_package_cannot_take_a_name_of_lazys(tables):
    with pytest.raises(ValueError, match="already registered by lazy"):
        lazy.models.register("tabicl", _plugin(name="tabicl"))
    assert lazy.ESTIMATORS["tabicl"] is lazy.TabICLQuantile


class _EntryPoint:
    """An installed package's entry point, as importlib.metadata gives it."""

    def __init__(self, name, target, dist="lazy-mymodel"):
        self.name = name
        self.value = f"lazy_mymodel:{name}"
        self.dist = dist and types.SimpleNamespace(name=dist, version="1.0")
        self._target = target

    def load(self):
        if isinstance(self._target, Exception):
            raise self._target
        return self._target


def _install(monkeypatch, *entries):
    """Makes the entry point group hold ``entries``, and loads it."""
    monkeypatch.setattr(
        registry.metadata,
        "entry_points",
        lambda group: (
            list(entries) if group == registry.ENTRY_POINT_GROUP else []
        ),
    )
    registry._load_plugins()


def test_an_installed_package_registers_its_backend(tables, monkeypatch):
    _install(monkeypatch, _EntryPoint("mymodel", _plugin()))
    assert "mymodel" in lazy.ESTIMATORS
    record = lazy.get_checkpoint("mymodel").provenance()
    assert record["plugin"] == "lazy-mymodel 1.0"


@pytest.mark.parametrize(
    ("entry", "reason"),
    [
        (_EntryPoint("mymodel", ImportError("no torch")), "no torch"),
        (_EntryPoint("tabicl", _plugin(name="tabicl")), "already registered"),
        (_EntryPoint("mymodel", _plugin(name="other")), "not of the backend"),
    ],
    ids=["fails to import", "takes a name", "names another backend"],
)
def test_a_broken_package_is_left_out_with_a_warning(
    tables, monkeypatch, entry, reason
):
    with pytest.warns(lazy.LazyWarning, match=reason):
        _install(monkeypatch, entry, _EntryPoint("good", _plugin(name="good")))
    assert "mymodel" not in lazy.ESTIMATORS and "good" in lazy.ESTIMATORS
    assert lazy.ESTIMATORS["tabicl"] is lazy.TabICLQuantile


def test_the_first_package_to_name_a_backend_keeps_it(tables, monkeypatch):
    first = _EntryPoint("mymodel", _plugin())
    second = _EntryPoint("mymodel", _plugin(), dist="lazy-other")
    with pytest.warns(lazy.LazyWarning, match="registered by lazy-mymodel"):
        _install(monkeypatch, first, second)
    assert lazy.get_checkpoint("mymodel").plugin == "lazy-mymodel 1.0"


def test_a_backend_from_outside_must_declare_its_checkpoints(tables):
    declared = _plugin()
    lazy.models.register("mymodel", declared)
    bare = type("Bare", (declared,), {"checkpoints": ()})
    with pytest.raises(TypeError, match="declares no checkpoints"):
        lazy.models.register("mymodel", bare)
    assert lazy.get_checkpoint("mymodel").plugin is not None


def test_an_entry_point_without_a_distribution_is_named_by_its_target(
    tables, monkeypatch
):
    _install(monkeypatch, _EntryPoint("mymodel", _plugin(), dist=None))
    assert lazy.get_checkpoint("mymodel").plugin == "lazy_mymodel:mymodel"
