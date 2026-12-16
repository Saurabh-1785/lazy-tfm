# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""A filtered snapshot counts as cached only once it is known to be whole.

The Hugging Face Hub is replaced by a stand-in over a cache directory in
``tmp_path``, so nothing here reaches the network.
"""

import dataclasses

import huggingface_hub
from huggingface_hub import utils
import pytest

import lazy
from lazy.models import _hub

REPO = {
    "classification/model.safetensors": b"w" * 40,
    "classification/config.json": b"{}",
    "config.json": b'{"a": 1}',
    "LICENSE": b"license",
    "README.md": b"readme",
    "regression/model.safetensors": b"r" * 30,
}
"""The stand-in repository: path -> contents. ``regression/`` is outside the
TabFM checkpoint's patterns.
"""

SELECTED_BYTES = sum(
    len(data) for name, data in REPO.items() if not name.startswith("regr")
)
"""The bytes the TabFM patterns select from REPO."""


class _Hub:
    """The Hub's download calls and file listing, over ``root``.

    ``online`` False makes the network calls fail as they do offline: the
    listing raises, and an online snapshot download falls back to what is
    cached, as ``huggingface_hub`` does.
    """

    def __init__(self, root, revision):
        self.snapshot = root / "models--google--tabfm" / "snapshots" / revision
        self.online = True
        self.calls = []
        self.listings = 0

    def write(self, *names):
        for name in names:
            path = self.snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(REPO[name])

    def snapshot_download(self, **kwargs):
        self.calls.append(kwargs["local_files_only"])
        if not kwargs["local_files_only"] and self.online:
            self.write(
                *huggingface_hub.utils.filter_repo_objects(
                    REPO, allow_patterns=kwargs["allow_patterns"]
                )
            )
        if not self.snapshot.is_dir():
            raise huggingface_hub.utils.LocalEntryNotFoundError("absent")
        return str(self.snapshot)

    def list_repo_files(self, repo_id, revision=None):
        del repo_id, revision  # Unused: one stand-in repository.
        self.listings += 1
        if not self.online:
            raise huggingface_hub.errors.OfflineModeIsEnabled("offline")
        return list(REPO)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    spec = _hub.get_checkpoint("tabfm")
    fake = _Hub(tmp_path, spec.revision)
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", fake.snapshot_download
    )
    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "list_repo_files",
        lambda api, *args, **kwargs: fake.list_repo_files(*args, **kwargs),
    )
    return fake


def test_an_interrupted_snapshot_is_completed(hub):
    """What a download cut short leaves is neither cached nor kept."""
    hub.write("config.json")
    assert not lazy.is_cached("tabfm")
    path = _hub.get_checkpoint("tabfm").download()
    assert hub.calls == [True, True, False]
    assert (path / "classification" / "model.safetensors").is_file()
    assert lazy.is_cached("tabfm")
    hub.calls.clear()
    assert _hub.get_checkpoint("tabfm").download() == path
    assert hub.calls == [True]  # confirmed once, then cached


def test_a_whole_snapshot_cached_before_the_marker_stays_offline(
    hub, monkeypatch
):
    """Its files add up to the checkpoint's size: no network needed."""
    hub.write(*(name for name in REPO if not name.startswith("regression")))
    spec = dataclasses.replace(
        _hub.get_checkpoint("tabfm"), size_bytes=SELECTED_BYTES
    )
    monkeypatch.setitem(_hub.CHECKPOINTS, spec.key, spec)
    assert lazy.is_cached("tabfm")
    assert spec.download() == hub.snapshot
    assert hub.calls == [True, True]
    assert hub.listings == 0


def test_offline_an_unconfirmed_snapshot_is_used_with_a_warning(hub):
    hub.write("config.json")
    hub.online = False
    spec = _hub.get_checkpoint("tabfm")
    with pytest.warns(RuntimeWarning, match="interrupted download"):
        assert spec.download() == hub.snapshot
    with pytest.warns(RuntimeWarning, match="interrupted download"):
        assert spec.download(local_files_only=True) == hub.snapshot
    assert not lazy.is_cached("tabfm")


def test_the_unconfirmed_snapshot_warning_names_the_callers_line(hub):
    hub.write("config.json")
    hub.online = False
    with pytest.warns(RuntimeWarning, match="interrupted download") as record:
        lazy.download_checkpoint("tabfm")
    assert record[0].filename == __file__


def test_an_unreachable_hub_leaves_the_cached_snapshot_in_use(hub, monkeypatch):
    """Some failures reach the caller instead of falling back to the cache."""
    hub.write("config.json")

    def refused(**kwargs):
        if kwargs["local_files_only"]:
            return str(hub.snapshot)
        raise ConnectionError("refused")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", refused)
    with pytest.warns(RuntimeWarning, match="interrupted download"):
        assert _hub.get_checkpoint("tabfm").download() == hub.snapshot


def test_an_uncached_snapshot_still_fails_without_the_hub(hub, monkeypatch):
    def refused(**kwargs):
        if kwargs["local_files_only"]:
            raise huggingface_hub.utils.LocalEntryNotFoundError("absent")
        raise ConnectionError("refused")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", refused)
    # The license shows before the attempt, so again on the next one.
    with pytest.raises(ConnectionError), pytest.warns(lazy.LicenseWarning):
        _hub.get_checkpoint("tabfm").download()


class _Gated(utils.GatedRepoError):
    """The Hub's refusal of gated weights, without an HTTP response."""

    def __init__(self):
        Exception.__init__(self, "gated")


@pytest.mark.filterwarnings("ignore::lazy.LicenseWarning")
@pytest.mark.parametrize("cached", [(), ("config.json",)])
def test_gated_weights_say_how_to_get_access(hub, monkeypatch, cached):
    """Even with part of the snapshot cached, which would not load."""
    hub.write(*cached)

    def gated(**kwargs):
        if kwargs["local_files_only"]:
            return hub.snapshot_download(**kwargs)
        raise _Gated()

    monkeypatch.setattr(huggingface_hub, "snapshot_download", gated)
    with pytest.raises(
        PermissionError,
        match=r"TabFM v1.\d weights are gated.*co/google/tabfm.*HF_TOKEN",
    ):
        _hub.get_checkpoint("tabfm").download()


def test_a_snapshot_short_of_files_is_not_marked(hub, monkeypatch):
    """The Hub answered, but the download left a file out."""
    hub.write("config.json")
    monkeypatch.setattr(hub, "write", lambda *names: None)
    with pytest.warns(RuntimeWarning, match="interrupted download"):
        _hub.get_checkpoint("tabfm").download()
    assert not lazy.is_cached("tabfm")


def _single_file_hub(monkeypatch, tmp_path, cached):
    """hf_hub_download over one file; returns it and the calls' modes."""
    calls = []
    weights = tmp_path / "weights.ckpt"
    if cached:
        weights.write_bytes(b"w")

    def fetch(**kwargs):
        calls.append(kwargs["local_files_only"])
        if not weights.exists():
            if kwargs["local_files_only"]:
                raise huggingface_hub.utils.LocalEntryNotFoundError("absent")
            weights.write_bytes(b"w")
        return str(weights)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    return weights, calls


@pytest.mark.filterwarnings("error::lazy.LicenseWarning")
def test_a_single_file_is_trusted_as_it_is(monkeypatch, tmp_path):
    """hf_hub_download only puts a whole file in place."""
    weights, calls = _single_file_hub(monkeypatch, tmp_path, cached=True)
    # A cached checkpoint that shows its licence does not show it again.
    assert _hub.get_checkpoint("tabpfn:v3.5").download() == weights
    assert calls == [True]


PINNED = {**_hub.CHECKPOINTS, **_hub.ENCODER_CHECKPOINTS}
"""Every pinned checkpoint, the models' and the encoders'."""


@pytest.mark.parametrize("key", list(PINNED))
def test_the_first_download_shows_the_license_and_what_to_cite(
    hub, monkeypatch, tmp_path, key
):
    """``hub`` serves the snapshots (TabFM, encoders); the rest are files."""
    _single_file_hub(monkeypatch, tmp_path, cached=False)
    spec = _hub.get_checkpoint(key)
    with pytest.warns(lazy.LicenseWarning) as record:
        spec.download()
    [warning] = [w for w in record if w.category is lazy.LicenseWarning]
    message = str(warning.message)
    assert spec.license_note in message
    assert f"cite {spec.display_name} as well as LAZY" in message
    assert f"/{spec.page or f'models/{spec.backend}.html'}" in message
    assert warning.filename == __file__  # the caller's line, not lazy's


@pytest.mark.parametrize("key", list(PINNED))
def test_commercial_use_agrees_with_the_license_name(key):
    """A license name mentions commercial use only to restrict it."""
    spec = PINNED[key]
    assert spec.commercial_use == ("commercial" not in spec.license_name)


@pytest.mark.parametrize("modality", list(_hub.DEFAULT_ENCODER_MODELS))
def test_the_default_network_of_each_modality_allows_commercial_use(modality):
    assert _hub.get_checkpoint(modality).commercial_use


def test_an_encoders_weights_are_found_and_fetched_by_modality(hub):
    assert (
        lazy.get_checkpoint("text")
        is _hub.ENCODER_CHECKPOINTS["text:e5-small-v2"]
    )
    assert lazy.get_checkpoint("image:dinov2-large").version == "dinov2-large"
    with pytest.raises(lazy.UnknownNameError, match="'large' for 'text'"):
        lazy.get_checkpoint("text", "large")
    with pytest.warns(lazy.LicenseWarning):
        assert lazy.download_checkpoint("time") == hub.snapshot


def test_named_files_come_from_the_cache_else_the_hub_at_the_pin(
    monkeypatch, tmp_path
):
    spec = _hub.get_checkpoint("text", "e5-small-v2")
    snapshot = tmp_path / "snapshots" / spec.revision
    cached, calls = {"config.json"}, []

    def hf_hub_download(repo_id, filename, *, revision, local_files_only=False):
        calls.append((repo_id, filename, revision, local_files_only))
        if not local_files_only:
            cached.add(filename)
        if filename not in cached:
            raise utils.LocalEntryNotFoundError("absent")
        return str(snapshot / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    assert spec.download_files(["config.json", "vocab.txt"]) == snapshot
    # Each file is looked up in the cache first, and only the one missing
    # there is fetched, both at the pinned revision.
    repo, revision = spec.repo_id, spec.revision
    assert calls == [
        (repo, "config.json", revision, True),
        (repo, "vocab.txt", revision, True),
        (repo, "vocab.txt", revision, False),
    ]
    with pytest.raises(ValueError, match="no file of intfloat/e5-small-v2"):
        spec.download_files([])


@pytest.mark.filterwarnings("ignore::lazy.LicenseWarning")
def test_sibling_snapshots_of_one_repo_keep_separate_markers(
    tmp_path, monkeypatch
):
    """Regressor and classifier snapshots of one Causilo repo do not clash."""
    spec_reg = _hub.get_checkpoint("causilo", "v1.0")
    spec_clf = _hub.get_checkpoint("causilo", "v1.0:classifier")
    snapshot = (
        tmp_path / "models--nums-ai--causilo" / "snapshots" / spec_reg.revision
    )
    files = {
        "LICENSE": b"lic",
        "regressor/config.json": b"{}",
        "regressor/model.safetensors": b"reg",
        "classifier/config.json": b"{}",
        "classifier/model.safetensors": b"clf",
    }

    def snapshot_download(**kwargs):
        for name in huggingface_hub.utils.filter_repo_objects(
            files, allow_patterns=kwargs["allow_patterns"]
        ):
            dest = snapshot / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(files[name])
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "list_repo_files",
        lambda api, repo_id, revision=None: list(files),
    )
    spec_reg.download()
    spec_clf.download()
    assert lazy.is_cached("causilo", "v1.0")
    assert lazy.is_cached("causilo", "v1.0:classifier")
