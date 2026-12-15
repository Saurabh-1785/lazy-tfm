# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Kumo Tabular: the recipe pinned here is upstream's, and so is the answer.

The behavioral contract runs on the fake upstream (tests/lazy/fakes/kumo.py)
in the conformance and bagging suites. Here the pinned recipe is compared
with the one upstream ships, and, with the checkpoint, the backend's answer
with upstream's own default path.
"""

import pathlib
import pickle
import re
import sys
import threading
import time
import types

import fakes
from fakes import kumo as fake_kumo
import numpy as np
import pytest
import threads

import lazy
from lazy.models import _device
from lazy.models import _hub
from lazy.models import kumo

# The categorical branch of upstream's target recipe, which classifies: a
# regression target is numerical.
_CATEGORICAL = re.compile(r"\n( +)categorical=.*?\n\1\),", flags=re.DOTALL)


def _upstream_recipe():
    sdm = fake_kumo.import_sdm()
    return sdm.models.KumoTabular.default_recipe()


def _auto_recipe():
    sp = fake_kumo.import_sdm().processing
    return kumo._recipe(
        sp,
        kumo.AUTO_TRANSFORMS,
        feature_shuffle=True,
        outlier_threshold=kumo.AUTO_OUTLIER_THRESHOLD,
    )


def _find(module, kind):
    return [m for m in module.modules() if type(m).__name__ == kind]


def test_the_pinned_features_and_target_are_upstreams_regression_recipe():
    upstream, pinned = _upstream_recipe(), _auto_recipe()
    assert repr(pinned.features) == repr(upstream.features)
    expected = _CATEGORICAL.sub("", repr(upstream.target))
    assert repr(pinned.target) == expected
    ((upstream_select,), (pinned_select,)) = (
        _find(upstream.features, "SelectColumns"),
        _find(pinned.features, "SelectColumns"),
    )
    assert vars(pinned_select) == vars(upstream_select)


def test_the_pinned_output_keeps_the_members_upstream_trims():
    upstream, pinned = _upstream_recipe(), _auto_recipe()
    trims = {
        m.trim_fraction for m in _find(upstream.output, "AverageEstimators")
    }
    assert kumo.AUTO_TRIM_FRACTION in trims
    assert _find(pinned.output, "SortQuantiles")
    assert not _find(pinned.output, "AverageEstimators")


def test_an_explicit_recipe_drops_the_clip_and_the_shuffle():
    sp = fake_kumo.import_sdm().processing
    recipe = kumo._recipe(
        sp, ("identity",), feature_shuffle=False, outlier_threshold=None
    )
    assert not _find(recipe.features, "ClipSigma")
    assert not _find(recipe.features, "ShuffleColumns")
    assert _find(recipe.features, "FlipSign")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("step", "argument"), [("FlipSign", 0.5), ("ShuffleColumns", "latin")]
)
def test_the_random_steps_draw_upstreams_cpu_draws_on_any_device(
    step, argument, device
):
    sdm = fake_kumo.import_sdm()
    torch = pytest.importorskip("torch")
    draws = pytest.importorskip("lazy.models._kumo_draws")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    rng = np.random.default_rng(5)
    # Members of unequal widths, one of a single column.
    tables = [
        sdm.TableTensor(
            columns={sdm.Stype.numerical: [f"c{j}" for j in range(width)]},
            numerical=torch.tensor(rng.normal(size=(4, width))),
        )
        for width in (6, 4, 1)
    ]
    ensemble = sdm.EnsembleTable.from_tables(tables, (0, 1, 0, 2, 1, 0))
    theirs = getattr(sdm.processing, step)(argument).fit_transform_ensemble(
        ensemble, generator=torch.Generator().manual_seed(7)
    )
    ours = getattr(draws, step)(argument).fit_transform_ensemble(
        ensemble.to(device), generator=torch.Generator().manual_seed(7)
    )
    for member in range(len(ensemble)):
        assert ours[member].columns == theirs[member].columns
        assert ours[member].numerical.device.type == device
        assert torch.equal(
            ours[member].numerical.cpu(), theirs[member].numerical
        )


def test_fitted_groups_draw_on_a_cpu_and_older_pickles_on_the_device(
    monkeypatch, data
):
    X, y, _ = data
    model = fakes.Backend("kumo", monkeypatch)(n_estimators=2).fit(X, y)
    model.device_ = "cuda"  # Never reached: the groups draw on a CPU.
    for handle in model.handles_:
        assert model._generator(handle).device.type == "cpu"
    # A group pickled before the field existed lacks it.
    older = pickle.loads(pickle.dumps(model.handles_[0]))
    del older.__dict__["cpu_draws"]
    assert not older.cpu_draws


def test_members_cycle_through_their_transforms():
    group = types.SimpleNamespace(
        native_transforms=("identity", "power", "identity")
    )
    assert kumo._group_tokens(group) == ("identity", "power")
    group.native_transforms = ("power", "power", "identity")
    with pytest.raises(ValueError, match="cycles its transforms"):
        kumo._group_tokens(group)
    with pytest.raises(ValueError, match="no transform 'yeo'"):
        kumo._transform(None, "yeo")


def test_every_version_is_a_size_with_a_pinned_checkpoint():
    assert sorted(kumo.SIZES) == lazy.list_versions("kumo")
    for version, size in kumo.SIZES.items():
        checkpoint = lazy.get_checkpoint("kumo", version)
        assert checkpoint.filename == f"{size}/regressor.pt"
        assert kumo.KumoQuantile._pinned_recipe(version)["size"] == size


def test_the_docstring_gives_each_sizes_parameters():
    doc = " ".join(kumo.KumoQuantile.__doc__.split())
    for version in kumo.SIZES:
        millions = round(lazy.get_checkpoint("kumo", version).parameters / 1e6)
        assert re.search(rf'"{version}"`` \({millions} million', doc), version


@pytest.fixture
def data():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(80, 3))
    return X[:60], X[:60, 0] + 0.1 * rng.normal(size=60), X[60:]


@pytest.mark.parametrize(
    ("device", "dtype"), [("cpu", "float64"), ("mps", "float32")]
)
def test_features_reach_mps_in_float32(monkeypatch, device, dtype):
    """MPS has no float64; elsewhere the features stay float64."""
    torch = pytest.importorskip("torch")
    seen = []
    real = torch.tensor

    def tensor(data, *, dtype=None, device=None):
        del device  # Unused: no MPS device in CI.
        seen.append(real(data, dtype=dtype).dtype)
        return seen[-1]

    monkeypatch.setattr(torch, "tensor", tensor)
    model = kumo.KumoQuantile()
    model.device_ = device
    model._tensors(np.zeros((3, 2)))
    assert seen == [getattr(torch, dtype)]


def _on_macos(monkeypatch, release):
    monkeypatch.setattr(
        kumo.platform, "mac_ver", lambda: (release, ("", "", ""), "arm64")
    )


@pytest.mark.parametrize(
    ("release", "works"),
    [
        ("26.6.1", False),
        ("16.0", False),  # What a Python built for an older SDK reads.
        ("", False),
        ("26.6.2", True),
        ("26.10", True),  # Compared as numbers, not as text.
    ],
)
def test_mps_is_ruled_out_only_before_the_macos_that_runs_it_right(
    monkeypatch, release, works
):
    _on_macos(monkeypatch, release)
    model = kumo.KumoQuantile()
    assert (model._device_problem("mps") is None) == works
    assert model._device_problem("cuda") is None


def test_before_that_macos_auto_runs_on_the_cpu(monkeypatch, data):
    """Upstream's network on such an MPS ignores the features, silently."""
    X, y, _ = data
    backend = fakes.Backend("kumo", monkeypatch)
    monkeypatch.setattr(_device, "resolve_device", lambda device: "mps")
    _on_macos(monkeypatch, "26.0.1")
    with pytest.warns(lazy.PerformanceWarning, match="strided views"):
        assert backend(device="auto").fit(X, y).device_ == "cpu"
    monkeypatch.setattr(_hub.Checkpoint, "download", fakes.no_download)
    with pytest.raises(ValueError, match="strided views"):
        backend(device="mps").fit(X, y)


def test_the_shared_network_serves_one_context_at_a_time(monkeypatch, data):
    """Two models on one network, predicting from two threads."""
    X, y, X_test = data
    backend = fakes.Backend("kumo", monkeypatch)
    models = [backend().fit(X, y), backend().fit(X, -y)]
    expected = [m.predict_distribution(X_test).locs for m in models]
    network = models[0]._network()
    assert models[1]._network() is network
    predict = type(network).predict
    active = []

    def slow_predict(self, x, **kwargs):
        active.append(1)
        assert len(active) == 1, "two contexts on the network at once"
        time.sleep(0.01)
        try:
            return predict(self, x, **kwargs)
        finally:
            active.pop()

    monkeypatch.setattr(type(network), "predict", slow_predict)
    answers = [None, None]

    def run(i):
        answers[i] = models[i].predict_distribution(X_test).locs

    assert threads.run(lambda: run(0), lambda: run(1)), "deadlock"
    for answer, reference in zip(answers, expected, strict=True):
        np.testing.assert_array_equal(answer, reference)


def test_the_context_warning_says_kumo_was_pretrained_to_the_limit(
    monkeypatch, data
):
    """60,000 rows is NVIDIA's pretraining table size, not a measured limit."""
    X, y, _ = data
    backend = fakes.Backend("kumo", monkeypatch)
    monkeypatch.setattr(backend.cls, "recommended_max_context", 50)
    with pytest.warns(lazy.ContextSizeWarning, match="bag_size=50") as record:
        backend().fit(X, y)
    message = str(record[0].message)
    assert "Kumo Tabular was pretrained on tables of up to 50 rows" in message
    assert "degrades" not in message


@pytest.mark.parametrize("kv_cache", [True, False])
def test_threads_fitting_and_predicting_on_one_network_agree(
    monkeypatch, data, kv_cache
):
    """Each thread's answers are those its model gives on its own."""
    X, y, X_test = data
    backend = fakes.Backend("kumo", monkeypatch)
    targets = [y, -y, 2 * y, y**2]
    expected = [
        backend(kv_cache=kv_cache).fit(X, t).predict_distribution(X_test).locs
        for t in targets
    ]
    answers = [None] * len(targets)
    start = threading.Barrier(len(targets), timeout=threads.TIMEOUT)

    def run(i):
        model = backend(kv_cache=kv_cache)
        start.wait()
        model.fit(X, targets[i])
        answers[i] = model.predict_distribution(X_test).locs

    assert threads.run(*(lambda i=i: run(i) for i in range(len(targets)))), (
        "deadlock"
    )
    for answer, reference in zip(answers, expected, strict=True):
        np.testing.assert_array_equal(answer, reference)


@pytest.mark.parametrize("kv_cache", [True, False])
def test_the_shared_network_holds_no_context_after_use(
    monkeypatch, data, kv_cache
):
    X, y, X_test = data
    model = fakes.Backend("kumo", monkeypatch)(kv_cache=kv_cache).fit(X, y)
    network = model._network()
    assert network._cache is None
    model.predict_distribution(X_test)
    assert network._cache is None


def test_a_pickle_finds_the_checkpoint_where_it_is_now(monkeypatch, data):
    X, y, X_test = data
    recorder = fakes.Recorder()
    cls = fakes.install("kumo", monkeypatch, recorder)
    settings = {
        **fakes.settings("kumo"),
        "n_estimators": 4,
        "bag_size": 40,
        "device": "cpu",
        "progress": False,
    }
    model = cls(**settings).fit(X, y)
    expected = model.predict_distribution(X_test).locs
    blob = pickle.dumps(model)
    elsewhere = pathlib.Path("/nonexistent/elsewhere")

    def moved(checkpoint, *, local_files_only=False):
        del local_files_only  # Unused: nothing is fetched.
        return elsewhere / checkpoint.filename

    monkeypatch.setattr(_hub.Checkpoint, "download", moved)
    loads = len(recorder.loads)
    restored = pickle.loads(blob)
    np.testing.assert_array_equal(
        restored.predict_distribution(X_test).locs, expected
    )
    assert restored.checkpoint_.parent.parent == elsewhere
    # One network for every group of the bagged model.
    assert len(recorder.loads) == loads + 1


def test_switching_the_cache_on_after_a_fit_records_it(monkeypatch, data):
    X, y, X_test = data
    backend = fakes.Backend("kumo", monkeypatch)
    model = backend(n_estimators=3, kv_cache=False).fit(X, y)
    expected = model.predict_distribution(X_test).locs
    model.set_params(kv_cache=True)
    answer = model.predict_distribution(X_test).locs
    assert all(handle.cache is not None for handle in model.handles_)
    np.testing.assert_allclose(answer, expected, rtol=1e-6)


def test_threads_predicting_on_an_unpickled_model_record_its_cache_once(
    monkeypatch, data
):
    X, y, X_test = data
    cls = fakes.install("kumo", monkeypatch, fakes.Recorder())
    settings = {**fakes.settings("kumo"), "device": "cpu", "progress": False}
    model = cls(**settings).fit(X, y)
    expected = model.predict_distribution(X_test).locs
    restored = pickle.loads(pickle.dumps(model))
    contended = threads.watch_contention(
        monkeypatch, lambda obj: obj is restored
    )
    recorded = []
    record = restored._record

    def counted_record(handle):
        recorded.append(handle)
        return record(handle)

    # The first recording waits until the other thread finds the model's
    # lock held: without that lock, both threads record.
    monkeypatch.setattr(
        restored, "_record", threads.held_until(contended, counted_record)
    )
    answers = []

    def predict():
        answers.append(restored.predict_distribution(X_test).locs)

    assert threads.run(predict, predict)
    for answer in answers:
        np.testing.assert_array_equal(answer, expected)
    assert len(recorded) == len(restored.handles_)


def test_the_trim_spans_every_bagged_member(monkeypatch, data):
    """Bagged members run one group each; the trim is over all of them."""
    X, y, X_test = data
    model = fakes.Backend("kumo", monkeypatch)(n_estimators=6, bag_size=30)
    model.fit(X, y)
    assert len(model.handles_) == 6
    members = []
    for group, handle, transformer, clipper in zip(
        model.member_groups_,
        model.handles_,
        model.transformers_,
        model.clippers_,
        strict=True,
    ):
        queries = model._prepare(X_test, group, transformer, clipper)
        members.extend(model._predict_members(handle, queries))
    np.testing.assert_array_equal(
        model.predict_distribution(X_test).locs,
        lazy.distributions.QuantileDistribution.trimmed_average(
            members, kumo.AUTO_TRIM_FRACTION
        ).locs,
    )
    # Six members trimmed by a fifth drop one from each tail; a trim per
    # group would drop none.
    mean = lazy.distributions.QuantileDistribution.trimmed_average(members, 0)
    assert not np.allclose(model.predict_distribution(X_test).locs, mean.locs)


# The recorder names a context row by its smallest value, which is NaN here.
@pytest.mark.filterwarnings("ignore:invalid value encountered in cast")
def test_missing_values_reach_the_network_and_give_finite_quantiles(
    monkeypatch, data
):
    X, y, X_test = data
    X, X_test = X.copy(), X_test.copy()
    X[::4, 1] = np.nan
    X_test[::3, 2] = np.nan
    model = fakes.Backend("kumo", monkeypatch)(n_estimators=4).fit(X, y)
    assert np.isfinite(model.predict_distribution(X_test).locs).all()


@pytest.mark.parametrize("kv_cache", [True, False])
def test_a_categorical_column_reaches_the_network_as_one(
    monkeypatch, data, kv_cache
):
    pd = pytest.importorskip("pandas")
    X, y, X_test = data
    rng = np.random.default_rng(1)
    kind = pd.Categorical(rng.choice(list("abc"), len(X) + len(X_test)))
    frame = pd.DataFrame(np.vstack([X, X_test])).assign(kind=kind)
    frame.loc[::7, "kind"] = None
    frame.columns = frame.columns.astype(str)
    model = fakes.Backend("kumo", monkeypatch)(
        n_estimators=4, kv_cache=kv_cache
    )
    model.fit(frame[: len(X)], y)
    network = model._network()
    fitted = len(network.categorical)
    model.predict_distribution(frame[len(X) :])
    # The view's fourth column, which upstream moves after the numerical
    # ones, at prediction and at a fit that records the cache.
    assert bool(fitted) == kv_cache
    assert len(network.categorical) > fitted
    assert all(names == {"3"} for names in network.categorical)


def test_a_numeric_fit_hands_upstream_plain_tensors(monkeypatch, data):
    torch = pytest.importorskip("torch")
    X, y, X_test = data
    model = fakes.Backend("kumo", monkeypatch)(n_estimators=2).fit(X, y)
    model.predict_distribution(X_test)
    (handle,) = model.handles_
    assert handle.categorical is None
    x, _ = model._context(handle)
    assert type(x) is torch.Tensor
    assert not any(model._network().categorical)


def test_another_package_called_sdm_is_refused(monkeypatch):
    monkeypatch.setitem(sys.modules, "sdm", types.ModuleType("sdm"))
    with pytest.raises(ImportError, match="has no models.KumoTabular"):
        kumo.KumoQuantile()._import_backend()


@pytest.mark.parametrize(
    ("release", "refused"), [("0.2.1", True), ("0+unknown", False)]
)
def test_an_sdm_older_than_kumos_api_is_refused(monkeypatch, release, refused):
    """Release 0.2.1's recipe steps differ from those Kumo's recipe uses."""
    sdm = types.ModuleType("sdm")
    sdm.models = types.SimpleNamespace(KumoTabular=object)
    sdm.__version__ = release
    monkeypatch.setitem(sys.modules, "sdm", sdm)
    if refused:
        with pytest.raises(ImportError, match="0.3.0 or later"):
            kumo.KumoQuantile()._import_backend()
    else:
        assert kumo.KumoQuantile()._import_backend() is sdm


def test_the_trim_follows_the_versions_recipe(monkeypatch, data):
    X, y, X_test = data
    cls = fakes.install("kumo", monkeypatch)
    pinned = cls._pinned_recipe

    def recipe(version):
        return {**pinned(version), "trim_fraction": 0.4}

    monkeypatch.setattr(cls, "_pinned_recipe", staticmethod(recipe))
    settings = {**fakes.settings("kumo"), "n_estimators": 5}
    model = cls(**settings, device="cpu", progress=False).fit(X, y)
    (handle,) = model.handles_
    members = model._predict_members(handle, X_test)
    np.testing.assert_array_equal(
        model.predict_distribution(X_test).locs,
        lazy.distributions.QuantileDistribution.trimmed_average(
            members, 0.4
        ).locs,
    )
    assert model.provenance_["kumo"]["trim_fraction"] == 0.4


@pytest.mark.parametrize(
    ("transforms", "trim"), [("auto", kumo.AUTO_TRIM_FRACTION), ("none", 0.0)]
)
def test_an_explicit_recipe_drops_the_trim(monkeypatch, data, transforms, trim):
    """The trim is the recipe's, so an explicit one takes a plain mean."""
    X, y, X_test = data
    model = fakes.Backend("kumo", monkeypatch)(
        n_estimators=5, transforms=transforms
    ).fit(X, y)
    (handle,) = model.handles_
    members = model._predict_members(handle, X_test)
    expected = lazy.distributions.QuantileDistribution.trimmed_average(
        members, trim
    ).locs
    np.testing.assert_array_equal(
        model.predict_distribution(X_test).locs, expected
    )
    assert model.trim_fraction_ == trim
    assert model.provenance_["kumo"]["trim_fraction"] == trim


@pytest.mark.parametrize(
    ("params", "transforms", "shuffle"),
    [
        (
            {},
            ["identity", "power", "robust", "rank_gaussian", "identity"],
            "latin",
        ),
        ({"feature_shuffle": False}, None, "none"),
        ({"transforms": "none"}, ["identity"] * 5, "latin"),
        ({"transforms": ("none", "power")}, ["identity"] * 3, "latin"),
    ],
)
def test_each_group_records_its_transforms_and_shuffle(
    monkeypatch, data, params, transforms, shuffle
):
    X, y, _ = data
    model = fakes.Backend("kumo", monkeypatch)(n_estimators=5, **params)
    model.fit(X, y)
    first = model.provenance_["kumo"]["groups"][0]
    assert first["feat_shuffle_method"] == shuffle
    if transforms is not None:
        assert first["transforms"] == transforms
    groups = model.provenance_["kumo"]["groups"]
    assert sum(len(group["transforms"]) for group in groups) == 5
    assert [group["members"] for group in groups] == [
        handle.n_members for handle in model.handles_
    ]


@pytest.mark.checkpoint
def test_the_default_path_is_upstreams_on_a_cpu():
    """The trim is lazy's, in float64; upstream's runs in float32."""
    sdm = fake_kumo.import_sdm()
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    X = rng.normal(size=(260, 4))
    y = 2.0 + np.sin(2.0 * X[:, 0]) + 0.1 * rng.normal(size=260)
    model = lazy.KumoQuantile(
        version="v1-small", n_estimators=5, device="cpu", progress=False
    ).fit(X[:200], y[:200])
    ours = model.predict_distribution(X[200:]).locs
    network = sdm.models.KumoTabular(
        task="regression", size="small", device="cpu"
    )
    offset, scale = y[:200].mean(), y[:200].std()
    (group,) = model.member_groups_
    theirs = (
        network(
            x_context=torch.tensor(X[:200]),
            y_context=torch.tensor(
                ((y[:200] - offset) / scale)[:, None]
            ).float(),
            x_query=torch.tensor(X[200:]),
            num_estimators=5,
            generator=torch.Generator().manual_seed(group.seed),
        )
        .numerical.double()
        .numpy()
    )
    np.testing.assert_allclose(ours, theirs * scale + offset, atol=1e-5)


@pytest.mark.checkpoint
@pytest.mark.parametrize("kv_cache", [True, False])
def test_one_row_chunks_change_the_answer_by_rounding_alone(kv_cache):
    """A one-row chunk takes another matrix-multiply path: not bit for bit."""
    fake_kumo.import_sdm()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(112, 3))
    y = 2.0 + X[:, 0] + 0.1 * rng.normal(size=112)
    model = lazy.KumoQuantile(
        version="v1-small",
        n_estimators=4,
        device="cpu",
        progress=False,
        chunk_size=0,
        kv_cache=kv_cache,
    ).fit(X[:100], y[:100])
    whole = model.predict_distribution(X[100:]).locs
    model.chunk_size = 1
    single = model.predict_distribution(X[100:]).locs
    spread = (whole[:, -1] - whole[:, 0]).min()
    np.testing.assert_allclose(single, whole, rtol=0, atol=1e-4 * spread)


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    ("params", "rtol", "atol"),
    [
        ({}, 1e-5, 2e-5),
        ({"chunk_size": 1}, None, 2e-5),
        # Each bag's columns permuted by lazy, with missing values.
        ({"n_estimators": 5, "bag_size": 80}, None, 5e-5),
        (
            {"n_estimators": 5, "bag_size": 80, "feature_shuffle": False},
            1e-5,
            2e-5,
        ),
    ],
)
def test_the_cache_agrees_as_the_docstring_says_on_a_cpu(params, rtol, atol):
    """Within ``atol`` of the quantiles' spread, closer where marked.

    On a 4-core Intel Xeon at 2.1 GHz the cases differ by 2.44e-6, 1.06e-6,
    2.14e-5 and 1.07e-6 of the spread, the bagged case with missing values
    as on GitHub's Xeon Platinum 8573C runners; on GitHub's AMD EPYC 7763
    runners every case stays under 2e-5. Its bound, 5e-5, leaves twice
    the Intel figure for other CPUs. The marked cases agree bit for bit on
    some CPUs, and within 1.5e-6 relatively on a 4-core x86 one.
    """
    fake_kumo.import_sdm()
    rng = np.random.default_rng(3)
    X = rng.normal(size=(150, 4))
    X[::13, 1] = np.nan
    y = 2.0 + np.sin(2.0 * X[:, 0]) + 0.1 * rng.normal(size=150)
    cached, uncached = (
        lazy.KumoQuantile(
            version="v1-small",
            device="cpu",
            progress=False,
            kv_cache=kv_cache,
            **params,
        )
        .fit(X[:120], y[:120])
        .predict_distribution(X[120:])
        .locs
        for kv_cache in (True, False)
    )
    if rtol is not None:
        np.testing.assert_allclose(cached, uncached, rtol=rtol)
    spread = (uncached[:, -1] - uncached[:, 0]).min()
    np.testing.assert_allclose(cached, uncached, rtol=0, atol=atol * spread)


# -- the differentiable forward pass -----------------------------------------


def _plain_data():
    """Context features with a constant column, targets and queries."""
    rng = np.random.default_rng(4)
    X = rng.normal(size=(50, 4))
    X[:, 2] = 2.0
    return X, 3.0 + X[:, 0] + 0.1 * rng.normal(size=50), X[:6] + 0.05


_NONE = {"transforms": ("none",), "outlier_threshold": None}
"""The recipe of no transform of Kumo's own and no clip."""


@pytest.mark.parametrize(
    "params",
    [
        _NONE,
        {**_NONE, "bag_size": 30, "n_estimators": 4},
        {**_NONE, "kv_cache": True},
        # Kumo's own recipe: two members of each of its four transforms.
        {"n_estimators": 8},
        {"n_estimators": 8, "kv_cache": True},
        {"n_estimators": 4, "bag_size": 30},
    ],
)
def test_the_differentiable_pass_matches_predict_and_has_gradients(
    monkeypatch, params
):
    torch = pytest.importorskip("torch")
    X, y, X_test = _plain_data()
    model = fakes.Backend("kumo", monkeypatch)(
        **{"n_estimators": 3, "kv_cache": False, **params}
    ).fit(X, y)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    np.testing.assert_array_equal(
        density.locs.detach().numpy(), model.predict_distribution(X_test).locs
    )
    density.locs.sum().backward()
    assert query.grad.abs().sum() > 0 and context.grad.abs().sum() > 0


@pytest.mark.parametrize("params", [_NONE, {}])
def test_a_bagged_pass_matches_predict_whatever_the_bags_layout(
    monkeypatch, params
):
    """A bag's columns are a view of the context, laid out otherwise."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4))  # No constant column to drop.
    y = 3.0 + X[:, 0] + 0.1 * rng.normal(size=50)
    model = fakes.Backend("kumo", monkeypatch)(
        n_estimators=4, bag_size=30, kv_cache=False, **params
    ).fit(X, y)
    density = model._differentiable_density(
        torch.tensor(X[:6] + 0.05), torch.tensor(X), y
    )
    np.testing.assert_array_equal(
        density.locs.detach().numpy(),
        model.predict_distribution(X[:6] + 0.05).locs,
    )


def test_the_pass_leaves_predict_unchanged(monkeypatch):
    torch = pytest.importorskip("torch")
    X, y, X_test = _plain_data()
    model = fakes.Backend("kumo", monkeypatch)(n_estimators=8).fit(X, y)
    before = model.predict_distribution(X_test).locs
    density = model._differentiable_density(
        torch.tensor(X_test, requires_grad=True), torch.tensor(X), y
    )
    density.locs.sum().backward()
    np.testing.assert_array_equal(
        model.predict_distribution(X_test).locs, before
    )


def test_missing_values_take_no_gradient_in_kumos_own_recipe(monkeypatch):
    torch = pytest.importorskip("torch")
    X, y, X_test = _plain_data()
    X[::5, 1] = np.nan
    X_test[1, 3] = np.nan
    model = fakes.Backend("kumo", monkeypatch)(
        n_estimators=8, kv_cache=False
    ).fit(X, y)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    np.testing.assert_array_equal(
        density.locs.detach().numpy(), model.predict_distribution(X_test).locs
    )
    density.locs.sum().backward()
    fakes.assert_no_gradient_in_gaps(context.grad, X)
    fakes.assert_no_gradient_in_gaps(query.grad, X_test)


def test_the_pass_runs_each_member_again_in_the_backward_pass(monkeypatch):
    torch = pytest.importorskip("torch")
    X, y, X_test = _plain_data()
    model = fakes.Backend("kumo", monkeypatch)(n_estimators=8).fit(X, y)
    runs = []
    run_member = kumo._run_member

    def counted(*args):
        runs.append(torch.is_grad_enabled())
        return run_member(*args)

    monkeypatch.setattr("lazy.models.kumo._run_member", counted)
    density = model._differentiable_density(
        torch.tensor(X_test, requires_grad=True), torch.tensor(X), y
    )
    # Checkpointed: one run per member, whose activations are dropped.
    assert len(runs) == 8
    density.locs.sum().backward()
    assert len(runs) == 16


def _edge_tables():
    """Context and query tables for the edge cases of Kumo's recipe."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 5))
    X[:, 1] = np.exp(X[:, 1])
    X[:, 2] = np.round(X[:, 2])  # Ties.
    X[5, 3] = 40.0  # An outlier.
    X[:, 4] = 7.0  # Two values, one of them once.
    X[3, 4] = 7.5
    Q = 2.0 * rng.normal(size=(9, 5))
    Q[0, 0] = 100.0
    gaps, query_gaps = X.copy(), Q.copy()
    gaps[::6, 0] = np.nan
    query_gaps[1, 0] = query_gaps[2, 3] = np.nan
    wide = rng.normal(size=(9000, 2))
    wide[:, 1] = np.round(wide[:, 1] * 2000)
    return {
        "plain": (X, Q, 8),
        "missing": (gaps, query_gaps, 8),
        "two rows": (X[:2], Q, 8),
        "one row": (X[:1], Q, 8),
        "constant": (np.column_stack([X, np.full(60, 3.0)]), Q[:, [0] * 6], 8),
        # More distinct values than the rank transform keeps knots.
        "8,192 knots": (wide, rng.normal(size=(5, 2)), 4),
        "one member": (X, Q, 1),
    }


@pytest.mark.parametrize("case", list(_edge_tables()))
def test_each_members_features_on_the_graph_are_upstreams_to_the_bit(case):
    torch = pytest.importorskip("torch")
    sp = fake_kumo.import_sdm().processing
    X, Q, members = _edge_tables()[case]
    recipe = sp.execution.RecipeExecution(_auto_recipe())
    with torch.no_grad():
        contexts = recipe.fit_transform(
            x=torch.tensor(X),
            y=torch.arange(len(X), dtype=torch.float32)[:, None],
            related_tables=None,
            num_members=members,
            generator=torch.Generator().manual_seed(3),
        )
        queries = recipe.transform(x=torch.tensor(Q), related_tables=None)
    assert sp.ClipSigma in {type(m) for m in recipe.recipe._features.modules()}
    for k in range(members):
        context = torch.tensor(X, requires_grad=True)
        query = torch.tensor(Q, requires_grad=True)
        ours = kumo._member_features(recipe, k, context, query)
        for got, upstream in zip(
            ours, (contexts[k].x.numerical, queries[k].x.numerical)
        ):
            np.testing.assert_array_equal(got.detach(), upstream)
        total = ours[0].nansum() + ours[1].nansum()
        if total.requires_grad:  # A rank member of one row is constant.
            total.backward()
            for values, tensor in ((X, context), (Q, query)):
                assert tensor.grad.isfinite().all()
                assert (tensor.grad[np.isnan(values)] == 0).all()


def test_the_features_read_every_fitted_statistic_from_upstreams_fit():
    """A fit on another device rounds its sums otherwise; the pass follows."""
    torch = pytest.importorskip("torch")
    sp = fake_kumo.import_sdm().processing
    X, Q, members = _edge_tables()["missing"]
    # No rank member: its knots are the context's values, which a moved
    # statistic upstream of them would no longer give.
    recipe = sp.execution.RecipeExecution(
        kumo._recipe(
            sp,
            ("identity", "power", "robust"),
            feature_shuffle=True,
            outlier_threshold=kumo.AUTO_OUTLIER_THRESHOLD,
        )
    )
    with torch.no_grad():
        recipe.fit_transform(
            x=torch.tensor(X),
            y=torch.zeros(len(X), 1),
            related_tables=None,
            num_members=6,
            generator=torch.Generator().manual_seed(3),
        )
        # Each fitted statistic one float64 step up, as another device's
        # sums may round it.
        for module in recipe.recipe._features.modules():
            for name, buffer in module.named_buffers(recurse=False):
                if buffer.dtype == torch.float64 and name != "max":
                    buffer.copy_(buffer.nextafter(torch.tensor(np.inf)))
        contexts = recipe.transform(x=torch.tensor(X), related_tables=None)
        queries = recipe.transform(x=torch.tensor(Q), related_tables=None)
    for k in range(6):
        ours = kumo._member_features(
            recipe, k, torch.tensor(X), torch.tensor(Q)
        )
        for got, upstream in zip(
            ours, (contexts[k].x.numerical, queries[k].x.numerical)
        ):
            np.testing.assert_array_equal(got, upstream)


def test_kumos_own_recipe_has_no_pass_on_mps(monkeypatch):
    X, y, _ = _plain_data()
    model = fakes.Backend("kumo", monkeypatch)(n_estimators=4).fit(X, y)
    model.device_ = "mps"
    with pytest.raises(ValueError, match="own"):
        model._check_differentiable()


def _fitted(step, context):
    """Upstream's step fitted on a context laid out as the recipe lays it."""
    sdm = fake_kumo.import_sdm()
    names = [str(i) for i in range(context.shape[1])]
    return step.fit(
        sdm.TableTensor(
            columns={sdm.Stype.numerical: names},
            numerical=context.detach()[None],
        )
    )


def _exact_power(context):
    """Upstream's fitted power transform, its powers made exact maxima.

    Upstream's golden-section search stops up to 6e-8 from each maximum
    (measured on 50 random tables), too coarse for a finite difference of
    step 1e-6; Newton steps on the same
    log-likelihood take it to float64's precision, and the standardization
    is fitted again with upstream's arithmetic.
    """
    torch = pytest.importorskip("torch")
    power = fake_kumo.import_sdm().processing.numerical.power
    fitted = _fitted(power.PowerTransform(), context)
    x = context.detach()
    lmbda = fitted.lambdas[0, 0]
    for _ in range(4):
        lmbda = lmbda.detach().requires_grad_()
        psi = kumo._differentiable.yeo_johnson(x, lmbda)
        log_likelihood = -len(x) / 2 * psi.var(dim=0, correction=0).log() + (
            lmbda - 1
        ) * (x.sign() * x.abs().log1p()).sum(dim=0)
        (slope,) = torch.autograd.grad(
            log_likelihood.sum(), lmbda, create_graph=True
        )
        (curvature,) = torch.autograd.grad(slope.sum(), lmbda)
        lmbda = lmbda - slope.detach() / curvature
    transformed = power._yeojohnson_transform(x, lmbda.detach())
    mean = transformed.mean(dim=0)
    fitted.lambdas = lmbda.detach()[None, None]
    fitted.mean = mean[None, None]
    fitted.scale = (transformed - mean).square().mean(dim=0).sqrt()[None, None]
    return fitted


def _steps():
    """Each step of the recipe with fitted statistics, refitted per call."""
    sp = fake_kumo.import_sdm().processing
    return {
        "power": lambda c, q: kumo._power(c, q, _exact_power(c), 0),
        "robust": lambda c, q: kumo._robust(
            c, q, _fitted(sp.RobustScale(), c), 0
        ),
        "saturate": lambda c, q: kumo._saturated(c, q, 3.0),
        "rank": lambda c, q: kumo._rank_gaussian(
            c, q, _fitted(sp.RankGaussian(max_knots=8192), c), 0
        ),
        "few knots": lambda c, q: kumo._rank_gaussian(
            c, q, _fitted(sp.RankGaussian(max_knots=5), c), 0
        ),
        "sigma clip": lambda c, q: kumo._sigma_clipped(
            c, q, _fitted(sp.ClipSigma(threshold=2.0, method="log"), c), 0
        ),
    }


@pytest.mark.parametrize(
    "step", ["power", "robust", "saturate", "rank", "few knots", "sigma clip"]
)
def test_each_fitted_step_has_the_gradient_of_its_refit(step):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(2)
    context = rng.normal(size=(12, 3))
    context[:, 1] = np.exp(context[:, 1])
    context[0, 2] = 6.0  # Beyond the clip's bounds.
    query = np.array([[0.3, 0.0, -0.4], [-5.0, 9.0, 4.0], [0.0, 1.1, 0.2]])
    assert torch.autograd.gradcheck(
        _steps()[step],
        (
            torch.tensor(context, requires_grad=True),
            torch.tensor(query, requires_grad=True),
        ),
    )


def test_tied_context_rows_share_their_knots_gradient_equally():
    """A tie is a step of the rank: no tied row is favoured."""
    torch = pytest.importorskip("torch")
    sp = fake_kumo.import_sdm().processing
    # Column 0's knot 1.0 is held by rows 1 to 3; column 1 has no tie.
    context = torch.tensor(
        [[0.0, 0.1], [1.0, 0.7], [1.0, 0.2], [1.0, 0.9], [2.0, 0.4]],
        dtype=torch.float64,
        requires_grad=True,
    )
    query = torch.tensor([[1.5, 0.5]], dtype=torch.float64)
    fitted = _fitted(sp.RankGaussian(max_knots=8192), context)
    features, ranked = kumo._rank_gaussian(context, query, fitted, 0)
    # Each context value is a knot, which moves with it: no gradient.
    (own,) = torch.autograd.grad(features.sum(), context, retain_graph=True)
    assert torch.equal(own, torch.zeros_like(own))
    # The query's rank, between the knots 1.0 and 2.0 (upstream's
    # probabilities (3 - 0.5) / 5 and (5 - 0.5) / 5), takes the derivative
    # of the interpolation in the knot 1.0, split equally among the rows
    # that hold it.
    (shared,) = torch.autograd.grad(ranked[0, 0], context)
    rank = torch.tensor(0.5 + 0.4 * 0.5, dtype=torch.float64)
    density = torch.exp(-(torch.special.ndtri(rank) ** 2) / 2) / np.sqrt(
        2 * np.pi
    )
    derivative = (0.4 * (1.5 - 2.0) / (2.0 - 1.0) ** 2 / density).item()
    np.testing.assert_allclose(
        shared[1:4, 0].numpy(), derivative / 3, rtol=1e-12
    )
    assert shared[1, 0] == shared[2, 0] == shared[3, 0]


def test_past_its_knots_a_context_value_is_ranked_as_a_query_is():
    """More distinct values than knots: the context's others interpolate."""
    torch = pytest.importorskip("torch")
    sp = fake_kumo.import_sdm().processing
    rng = np.random.default_rng(0)
    context = torch.tensor(rng.normal(size=(9000, 1)), requires_grad=True)
    fitted = _fitted(sp.RankGaussian(max_knots=8192), context)
    knot = torch.isin(context.detach()[:, 0], fitted._values[0, 0])
    assert 0 < knot.sum() < len(context)
    features, _ = kumo._rank_gaussian(context, context[:1], fitted, 0)
    # A knot's own rank is constant; the others' are linear between knots.
    (on_knots,) = torch.autograd.grad(
        features[knot].sum(), context, retain_graph=True
    )
    assert torch.equal(on_knots, torch.zeros_like(on_knots))
    (others,) = torch.autograd.grad(features[~knot].sum(), context)
    query = context.detach()[~knot].clone().requires_grad_()
    _, as_queries = kumo._rank_gaussian(context.detach(), query, fitted, 0)
    (expected,) = torch.autograd.grad(as_queries.sum(), query)
    np.testing.assert_array_equal(others[~knot], expected)


def test_a_column_whose_sum_overflows_has_no_differentiable_pass(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    X, y, X_test = _plain_data()
    X[:, 0] = 1e300
    X[:5, 0] = 1.7e308  # The column's sum, and mean, overflow.
    model = fakes.Backend("kumo", monkeypatch)(n_estimators=4).fit(X, y)
    with pytest.raises(ValueError, match="overflows"):
        model._differentiable_density(
            torch.tensor(X_test, requires_grad=True),
            torch.tensor(X, requires_grad=True),
            y,
        )


def test_a_recipe_step_the_pass_does_not_know_is_refused(monkeypatch):
    torch = pytest.importorskip("torch")
    sp = fake_kumo.import_sdm().processing
    X, y, X_test = _plain_data()
    model = fakes.Backend("kumo", monkeypatch)(n_estimators=2).fit(X, y)
    for step in model.handles_[0].recipe._features.modules():
        if type(step) is sp.ClipSigma:
            step.method = "hard"
    with pytest.raises(ValueError, match="the recipe runs ClipSigma"):
        model._differentiable_density(torch.tensor(X_test), torch.tensor(X), y)


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    "params",
    [
        {**_NONE, "n_estimators": 3},
        {**_NONE, "bag_size": 60, "n_estimators": 3},
        {"n_estimators": 8},
    ],
)
def test_the_differentiable_pass_matches_predict_on_the_checkpoint(params):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = 2.0 + X[:, 0] + 0.1 * rng.normal(size=120)
    # Without the cache, predict runs the same arithmetic, exactly.
    model = lazy.KumoQuantile(
        **{"device": "cpu", "progress": False, **params},
        version="v1-small",
        kv_cache=False,
    ).fit(X[:100], y[:100])
    query = torch.tensor(X[100:], requires_grad=True)
    context = torch.tensor(X[:100], requires_grad=True)
    density = model._differentiable_density(query, context, y[:100])
    np.testing.assert_allclose(
        density.locs.detach().numpy(),
        model.predict_distribution(X[100:]).locs,
        rtol=0,
        atol=1e-12 * y.std(),
    )
    density.log_prob(y[100:]).sum().backward()
    assert query.grad.isfinite().all() and context.grad.isfinite().all()
    # The shared network collects no gradient for its weights.
    assert all(p.grad is None for p in model._network().parameters())


@pytest.mark.parametrize("params", [{}, {"bag_size": 30, "n_estimators": 4}])
def test_a_constant_context_is_read_from_upstreams_cache_with_the_queries_graph(
    monkeypatch, params
):
    torch = pytest.importorskip("torch")
    X, y, X_test = _plain_data()
    model = fakes.Backend("kumo", monkeypatch)(
        **{"n_estimators": 3, "kv_cache": True, **params},
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X, y)
    whole = fakes.query_pass(
        model, X, y, X_test, lambda density: density.locs, constant=False
    )
    cached = fakes.query_pass(
        model, X, y, X_test, lambda density: density.locs, constant=True
    )
    torch.testing.assert_close(cached, whole)
    assert whole[1].abs().sum() > 0
    assert model._network()._cache is None


def test_kv_cache_false_keeps_the_whole_pass_in_a_constant_context(
    monkeypatch,
):
    pytest.importorskip("torch")
    X, y, X_test = _plain_data()
    model = fakes.Backend("kumo", monkeypatch)(
        n_estimators=3,
        kv_cache=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X, y)
    monkeypatch.setattr(model, "_fit_context", _refuse)
    value, gradient = fakes.query_pass(
        model, X, y, X_test, lambda density: density.locs, constant=True
    )
    assert gradient.abs().sum() > 0


def _refuse(*args, **kwargs):
    raise AssertionError("the cached pass ran with kv_cache=False")


@pytest.mark.checkpoint
@pytest.mark.parametrize("params", [{**_NONE, "n_estimators": 3}, {}])
def test_kumo_with_a_constant_context_gives_the_quantiles_of_a_whole_pass(
    params,
):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = 2.0 + X[:, 0] + 0.1 * rng.normal(size=120)
    # Gaps, which the network fills itself, in the context and the queries.
    X[::7, 1] = np.nan
    model = lazy.KumoQuantile(
        **params,
        device="cpu",
        progress=False,
        version="v1-small",
        kv_cache=True,
    ).fit(X[:100], y[:100])
    args = (model, X[:100], y[:100], X[100:])
    whole = fakes.query_pass(
        *args, lambda density: density.locs, constant=False
    )
    cached = fakes.query_pass(
        *args, lambda density: density.locs, constant=True
    )
    torch.testing.assert_close(cached[0], whole[0], rtol=0, atol=1e-5 * y.std())
    torch.testing.assert_close(cached[1], whole[1], rtol=1e-4, atol=1e-5)
    fakes.assert_no_gradient_in_gaps(cached[1], X[100:])
