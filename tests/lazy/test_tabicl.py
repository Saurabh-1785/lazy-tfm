# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabICL: the network fits share, and pickles that leave it out.

The behavioral contract runs on the fake upstream (tests/lazy/fakes/tabicl.py)
in the conformance and bagging suites. Here are the consequences of sharing
one network between models, which upstream does not expect: it keeps a
model's cache on the network itself, and its pickles reload a network of
their own, from the pickled path, as soon as they are unpickled.
"""

import io
import pathlib
import pickle
import time
import types

import fakes
from fakes import tabicl as fake_tabicl
import numpy as np
import pytest
import threads

import lazy
from lazy.models import _device
from lazy.models import _hub
from lazy.models import tabicl


@pytest.fixture
def data():
    rng = np.random.default_rng(8)
    X = rng.normal(size=(80, 3))
    return X[:60], X[:60, 0] + 0.1 * rng.normal(size=60), X[60:]


def _in_threads(function, n):
    """Runs ``function(i)`` for each i in range(n), each in its own thread."""
    answers = [None] * n

    def run(i):
        answers[i] = function(i)

    assert threads.run(*(lambda i=i: run(i) for i in range(n))), "deadlock"
    return answers


@pytest.mark.parametrize("kv_cache", [True, "repr"])
def test_the_shared_network_serves_one_context_at_a_time(
    monkeypatch, data, kv_cache
):
    """Two models on one network, predicting from two threads."""
    X, y, X_test = data
    backend = fakes.Backend("tabicl", monkeypatch)
    models = [
        backend(kv_cache=kv_cache).fit(X, y),
        backend(kv_cache=kv_cache).fit(X + 1.0, -y),
    ]
    expected = [m.predict_distribution(X_test).locs for m in models]
    network = models[0].regressor_.model_
    assert models[1].regressor_.model_ is network
    cached_context = type(network).cached_context
    active = []

    def slow_cached_context(self):
        active.append(1)
        assert len(active) == 1, "two contexts on the network at once"
        time.sleep(0.01)
        try:
            return cached_context(self)
        finally:
            active.pop()

    monkeypatch.setattr(type(network), "cached_context", slow_cached_context)
    answers = _in_threads(
        lambda i: models[i].predict_distribution(X_test).locs, 2
    )
    for answer, reference in zip(answers, expected, strict=True):
        np.testing.assert_array_equal(answer, reference)
    assert network._cache is None


def test_fits_in_threads_record_their_own_caches(monkeypatch, data):
    X, y, X_test = data
    backend = fakes.Backend("tabicl", monkeypatch)
    contexts = [(X, y), (X + 1.0, -y)]
    expected = [
        backend().fit(*context).predict_distribution(X_test).locs
        for context in contexts
    ]
    network = backend().fit(X, y).regressor_.model_
    cached_context = type(network).cached_context

    def slow_cached_context(self):
        time.sleep(0.01)
        return cached_context(self)

    monkeypatch.setattr(type(network), "cached_context", slow_cached_context)
    models = _in_threads(lambda i: backend().fit(*contexts[i]), 2)
    for model, reference in zip(models, expected, strict=True):
        assert model.regressor_.model_ is network
        np.testing.assert_array_equal(
            model.predict_distribution(X_test).locs, reference
        )


class _Classes(pickle.Unpickler):
    """Unpickles, recording every class the pickle refers to."""

    def __init__(self, blob):
        super().__init__(io.BytesIO(blob))
        self.found = set()

    def find_class(self, module, name):
        found = super().find_class(module, name)
        self.found.add(found)
        return found


def _regressors(model):
    regressors = []
    for handle in model.handles_:
        regressors.extend(handle.regressors)
    return regressors


@pytest.mark.parametrize("kv_cache", [True, False])
def test_a_pickle_holds_no_network_and_shares_one_again(
    monkeypatch, data, kv_cache
):
    X, y, X_test = data
    backend = fakes.Backend("tabicl", monkeypatch)
    model = backend(n_estimators=4, bag_size=40, kv_cache=kv_cache).fit(X, y)
    expected = model.predict_distribution(X_test).locs
    loads = len(fake_tabicl.Regressor.recorder.loads)
    blob = pickle.dumps(model)
    assert len(blob) < fake_tabicl.N_WEIGHTS  # bytes: an eighth of one
    unpickler = _Classes(blob)
    restored = unpickler.load()
    assert fake_tabicl.Network not in unpickler.found
    assert not any(hasattr(r, "model_") for r in _regressors(restored))
    np.testing.assert_array_equal(
        restored.predict_distribution(X_test).locs, expected
    )
    networks = {id(r.model_) for r in _regressors(restored)}
    assert networks == {id(model.handles_[0].regressors[0].model_)}
    assert len(fake_tabicl.Regressor.recorder.loads) == loads


def test_a_pickle_whose_regressors_hold_their_caches_still_loads(
    monkeypatch, data
):
    X, y, X_test = data
    backend = fakes.Backend("tabicl", monkeypatch)
    model = backend(n_estimators=4, bag_size=40).fit(X, y)
    expected = model.predict_distribution(X_test).locs
    with monkeypatch.context() as patch:
        # The older format: each regressor as upstream's pickle holds it.
        patch.setattr(
            tabicl._PickledRegressor,
            "of",
            classmethod(lambda cls, r: cls(type(r), r.__getstate__())),
        )
        blob = pickle.dumps(model)
    restored = pickle.loads(blob)
    assert all(r.model_kv_cache_ is not None for r in _regressors(restored))
    # Their caches are used as they are, not recorded again.
    monkeypatch.setattr(fake_tabicl.Regressor, "_build_kv_cache", None)
    np.testing.assert_array_equal(
        restored.predict_distribution(X_test).locs, expected
    )


def test_a_pickle_finds_the_checkpoint_where_it_is_now(monkeypatch, data):
    X, y, X_test = data
    backend = fakes.Backend("tabicl", monkeypatch)
    model = backend(n_estimators=4, bag_size=40).fit(X, y)
    expected = model.predict_distribution(X_test).locs
    blob = pickle.dumps(model)
    elsewhere = pathlib.Path("/nonexistent/elsewhere")

    def moved(checkpoint, *, local_files_only=False):
        del local_files_only  # Unused: nothing is fetched.
        return elsewhere / checkpoint.filename

    monkeypatch.setattr(_hub.Checkpoint, "download", moved)
    loads = len(fake_tabicl.Regressor.recorder.loads)
    restored = pickle.loads(blob)
    np.testing.assert_array_equal(
        restored.predict_distribution(X_test).locs, expected
    )
    assert restored.checkpoint_.parent == elsewhere
    assert {r.model_path for r in _regressors(restored)} == {
        str(restored.checkpoint_)
    }
    # One network for every regressor of the bagged model.
    assert len(fake_tabicl.Regressor.recorder.loads) == loads + 1


@pytest.mark.parametrize("kv_cache", [True, False])
def test_threads_predicting_on_an_unpickled_model_attach_one_network(
    monkeypatch, data, kv_cache
):
    X, y, X_test = data
    backend = fakes.Backend("tabicl", monkeypatch)
    model = backend(n_estimators=2, kv_cache=kv_cache).fit(X, y)
    expected = model.predict_distribution(X_test).locs
    restored = pickle.loads(pickle.dumps(model))
    # The model's lock guards the cache rebuild, which attaches the network;
    # each regressor's guards the attach without a cache.
    contended = threads.watch_contention(
        monkeypatch,
        lambda obj: obj is restored or isinstance(obj, fake_tabicl.Regressor),
    )
    built = []
    build = fake_tabicl.Regressor._build_kv_cache

    def counted_build(regressor):
        built.append(regressor)
        build(regressor)

    monkeypatch.setattr(fake_tabicl.Regressor, "_build_kv_cache", counted_build)
    relocate = restored._checkpoint
    relocated = []

    def counted_checkpoint():
        relocated.append(True)
        return relocate()

    # The first attach waits until the other thread finds the regressor's
    # lock held: without that lock, both attach at once.
    monkeypatch.setattr(
        restored,
        "_checkpoint",
        threads.held_until(contended, counted_checkpoint),
    )
    answers = _in_threads(
        lambda i: restored.predict_distribution(X_test).locs, 2
    )
    for answer in answers:
        np.testing.assert_array_equal(answer, expected)
    # Each regressor attached, and recorded its cache, once: a thread that
    # waited found it done.
    assert len(relocated) == len(_regressors(restored))
    assert len(built) == (len(relocated) if kv_cache else 0)


def test_an_unpickled_models_regressors_run_on_its_device(monkeypatch, data):
    X, y, _ = data
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cpu")
    model = fakes.Backend("tabicl", monkeypatch)(device="auto").fit(X, y)
    # As if fitted on a GPU, under mixed precision.
    model.device_, model.mixed_precision_ = "cuda:7", True
    for regressor in _regressors(model):
        regressor.device = regressor.device_ = "cuda:7"
        regressor.use_amp = True
    restored = pickle.loads(pickle.dumps(model))
    for regressor in _regressors(restored):
        assert regressor.device_ == "cpu"
        assert regressor.use_amp is False


def test_upstream_is_handed_the_cuda_device_with_its_index(monkeypatch, data):
    # Upstream's allocator cap on an integrated GPU refuses a bare "cuda".
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    # A GPU with room for every member, measured without one.
    monkeypatch.setattr(_device, "free_memory", lambda device: 10**12)
    X, y, _ = data
    model = fakes.Backend("tabicl", monkeypatch)(device="cuda").fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    for regressor in [*_regressors(model), *_regressors(restored)]:
        assert regressor.device == "cuda:3"


def _on_a_fake_gpu(monkeypatch, free):
    """Runs the fake on "cuda:0", with ``free`` bytes left to allocate.

    Each member's column embeddings take 100 bytes and its key/value cache
    10.

    Returns:
        The arguments each sizing was given, as a list of dicts.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(_device, "free_memory", lambda device: free)
    sized = []

    def member_bytes(config, n_rows, n_columns, *, mixed_precision):
        sized.append(
            {
                "n_rows": n_rows,
                "n_columns": n_columns,
                "mixed_precision": mixed_precision,
            }
        )
        return 100, 10

    monkeypatch.setattr(tabicl, "_member_bytes", member_bytes)
    return sized


# Six members on three columns are one regressor, three to a norm method:
# a pass of up to three members' embeddings (300 bytes) beside six caches
# (60 bytes), within 0.6 of what is free.
@pytest.mark.parametrize(
    ("free", "batch_size"),
    [(10**6, 8), (600, 8), (500, 2), (300, 1)],
)
def test_a_gpu_runs_the_most_members_per_pass_that_fit_on_it(
    monkeypatch, data, free, batch_size
):
    sized = _on_a_fake_gpu(monkeypatch, free)
    X, y, _ = data
    model = fakes.Backend("tabicl", monkeypatch)(
        device="cuda", n_estimators=6
    ).fit(X, y)
    assert sized == [
        {
            "n_rows": 60,
            "n_columns": 3,
            "mixed_precision": model.mixed_precision_,
        }
    ]
    (regressor,) = _regressors(model)
    assert regressor.batch_size == batch_size
    assert regressor.offload_mode == "gpu"
    assert regressor.inference_config == {
        "COL_CONFIG": {"max_pinned_memory_mb": 0, "use_async": False}
    }
    (group,) = model.provenance_["tabicl"]["groups"]
    assert group["regressors"][0]["batch_size"] == batch_size
    assert group["regressors"][0]["offload"] == "device"


def test_a_member_too_wide_for_the_gpu_waits_in_host_memory_with_a_warning(
    monkeypatch, data
):
    _on_a_fake_gpu(monkeypatch, 200)
    X, y, X_test = data
    with pytest.warns(lazy.PerformanceWarning, match="host memory") as caught:
        model = fakes.Backend("tabicl", monkeypatch)(
            device="cuda", n_estimators=6
        ).fit(X, y)
    message = str(caught[0].message)
    assert "0.0 GB" in message
    assert "max_features" in message
    (regressor,) = _regressors(model)
    assert regressor.batch_size == 1
    assert regressor.offload_mode == "cpu"
    assert regressor.inference_config["COL_CONFIG"]["max_pinned_memory_mb"] == 0
    (group,) = model.provenance_["tabicl"]["groups"]
    assert group["regressors"][0]["offload"] == "host"
    model.predict_distribution(X_test)


def test_a_model_fitted_on_a_gpu_and_restored_on_a_cpu_plans_again(
    monkeypatch, data
):
    _on_a_fake_gpu(monkeypatch, 500)
    X, y, X_test = data
    model = fakes.Backend("tabicl", monkeypatch)(
        device="auto", n_estimators=6
    ).fit(X, y)
    assert _regressors(model)[0].offload_mode == "gpu"
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cpu")
    monkeypatch.setattr(_device, "free_memory", lambda device: None)
    restored = pickle.loads(pickle.dumps(model))
    restored.predict_distribution(X_test)
    (regressor,) = _regressors(restored)
    assert regressor.batch_size == 8
    assert regressor.offload_mode == "auto"
    assert regressor.inference_config is None


def test_a_model_fitted_on_a_cpu_and_restored_on_a_gpu_plans_for_it(
    monkeypatch, data
):
    X, y, X_test = data
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cpu")
    model = fakes.Backend("tabicl", monkeypatch)(
        device="auto", n_estimators=6
    ).fit(X, y)
    _on_a_fake_gpu(monkeypatch, 200)
    restored = pickle.loads(pickle.dumps(model))
    with pytest.warns(lazy.PerformanceWarning, match="host memory"):
        restored.predict_distribution(X_test)
    (regressor,) = _regressors(restored)
    assert regressor.batch_size == 1
    assert regressor.offload_mode == "cpu"


def test_a_cpu_run_keeps_the_pinned_arguments_and_records_no_offload(
    monkeypatch, data
):
    X, y, _ = data
    model = fakes.Backend("tabicl", monkeypatch)(device="cpu").fit(X, y)
    for regressor in _regressors(model):
        assert regressor.batch_size == 8
        assert regressor.offload_mode == "auto"
        assert regressor.inference_config is None
    for group in model.provenance_["tabicl"]["groups"]:
        for entry in group["regressors"]:
            assert entry["batch_size"] == 8
            assert entry["offload"] is None


def test_fit_predict_and_a_rebuilt_cache_return_pinned_host_memory(
    monkeypatch, data
):
    released = []
    monkeypatch.setattr(_device, "release_host_memory", released.append)
    X, y, X_test = data
    model = fakes.Backend("tabicl", monkeypatch)(device="cpu").fit(X, y)
    network = model.regressor_.model_
    pools = [module.inference_mgr._buffer_pool for module in network.modules()]
    assert released
    assert all(pool.clears for pool in pools)
    after_fit = (len(released), [pool.clears for pool in pools])
    model.predict_distribution(X_test)
    assert len(released) > after_fit[0]
    assert all(
        pool.clears > clears
        for pool, clears in zip(pools, after_fit[1], strict=True)
    )
    restored = pickle.loads(pickle.dumps(model))
    after_predict = len(released)
    restored._restore_caches()
    assert all(r.model_kv_cache_ is not None for r in _regressors(restored))
    assert len(released) > after_predict
    assert set(released) == {"cpu"}


def test_the_shared_networks_chunks_are_sized_for_the_process_allowance(
    monkeypatch, data
):
    X, y, _ = data
    model = fakes.Backend("tabicl", monkeypatch)(device="cpu").fit(X, y)
    for module in model.regressor_.model_.modules():
        sizing = module.inference_mgr.estimate_safe_batch_size
        assert sizing.func is tabicl._capped_batch_size
        assert sizing.args == (module.inference_mgr,)


@pytest.mark.parametrize("available", [2_000.0, 12_000.0])
def test_capped_chunks_do_not_depend_on_free_memory_above_the_cap(
    monkeypatch, available
):
    inference = pytest.importorskip("tabicl._model.inference")

    targets = []

    def estimate(seq_len, target_mem, enc_name, include_inputs, in_dim):
        targets.append(target_mem)
        return 7

    monkeypatch.setattr(
        inference.MemoryEstimator, "estimate_batch_size", estimate
    )
    # Four GiB allowed in all, a quarter of which is 1,024 MB.
    monkeypatch.setattr(_device, "memory_allowance", lambda device: 4 * 2**30)
    manager = types.SimpleNamespace(
        get_available_gpu_memory=lambda: available,
        exe_device="cuda:0",
        safety_factor=0.5,
        enc_name="tf_col",
        min_batch_size=1,
    )
    assert tabicl._capped_batch_size(manager, 100) == (available, 7)
    assert targets == [512.0]


def test_capped_chunks_fall_back_to_free_memory_below_the_cap(monkeypatch):
    inference = pytest.importorskip("tabicl._model.inference")

    monkeypatch.setattr(
        inference.MemoryEstimator,
        "estimate_batch_size",
        lambda seq_len, target_mem, *args: int(target_mem),
    )
    monkeypatch.setattr(_device, "memory_allowance", lambda device: 4 * 2**30)
    manager = types.SimpleNamespace(
        get_available_gpu_memory=lambda: 600.0,
        exe_device="cuda:0",
        safety_factor=0.5,
        enc_name="tf_col",
        min_batch_size=1,
    )
    assert tabicl._capped_batch_size(manager, 100, max_bs=250) == (600.0, 250)
    assert tabicl._capped_batch_size(manager, 100) == (600.0, 300)


def test_member_bytes_match_upstreams_cache_on_a_cpu():
    # Upstream's v2 network, 300 context rows by 20 columns, in float32:
    # its eight members' caches measured 193,462,272 bytes with tabicl 2.2.1.
    config = {
        "embed_dim": 128,
        "row_num_cls": 4,
        "col_num_blocks": 3,
        "col_num_inds": 128,
        "icl_num_blocks": 12,
    }
    embeddings, cache = tabicl._member_bytes(
        config, 300, 20, mixed_precision=False
    )
    assert 8 * cache == 193_462_272
    assert embeddings == 24 * 300 * 128 * 4
    _, half = tabicl._member_bytes(config, 300, 20, mixed_precision=True)
    assert 2 * half == cache


@pytest.mark.checkpoint
def test_a_pickle_predicts_bit_for_bit_on_a_cpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("tabicl")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(140, 3))
    y = 2.0 + X[:, 0] + 0.1 * rng.normal(size=140)
    model = lazy.TabICLQuantile(
        n_estimators=4, bag_size=60, device="cpu", progress=False
    ).fit(X[:100], y[:100])
    expected = model.predict_distribution(X[100:]).locs
    blob = pickle.dumps(model)
    unpickler = _Classes(blob)
    restored = unpickler.load()
    # Neither the weights nor the key/value caches.
    assert not any(
        issubclass(found, torch.nn.Module)
        for found in unpickler.found
        if isinstance(found, type)
    )
    assert all(r.model_kv_cache_ is None for r in _regressors(restored))
    np.testing.assert_array_equal(
        restored.predict_distribution(X[100:]).locs, expected
    )
    networks = {id(r.model_) for r in _regressors(restored)}
    assert networks == {id(model.handles_[0].regressors[0].model_)}


@pytest.mark.checkpoint
def test_one_row_chunks_change_the_answer_by_rounding_alone():
    """A one-row chunk takes another matrix-multiply path: not bit for bit."""
    pytest.importorskip("tabicl")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(112, 3))
    y = 2.0 + X[:, 0] + 0.1 * rng.normal(size=112)
    model = lazy.TabICLQuantile(
        n_estimators=4, device="cpu", progress=False, chunk_size=0
    ).fit(X[:100], y[:100])
    whole = model.predict_distribution(X[100:]).locs
    model.chunk_size = 1
    single = model.predict_distribution(X[100:]).locs
    spread = (whole[:, -1] - whole[:, 0]).min()
    np.testing.assert_allclose(single, whole, rtol=0, atol=1e-4 * spread)


def test_missing_values_reach_the_fake_as_they_reach_upstream(
    monkeypatch, data
):
    """Upstream's encoder fills them, so the fake fits and predicts too."""
    X, y, X_test = data
    X, X_test = X.copy(), X_test.copy()
    X[::5, 1] = np.nan
    X_test[::3, 0] = np.nan
    model = fakes.Backend("tabicl", monkeypatch)().fit(X, y)
    assert np.isfinite(model.predict_distribution(X_test).locs).all()


# -- the differentiable forward pass -----------------------------------------


@pytest.mark.parametrize(
    "recipe", [{}, {"transforms": ("none",), "outlier_threshold": 3.0}]
)
def test_tabicls_own_recipe_and_clip_follow_a_context_that_moves(
    monkeypatch, data, recipe
):
    torch = pytest.importorskip("torch")
    X, y, X_test = data
    model = fakes.install("tabicl", monkeypatch)(
        n_estimators=4, device="cpu", progress=False, **recipe
    ).fit(X, y)
    model._check_differentiable(context_moves=True)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    density.locs.sum().backward()
    assert query.grad.isfinite().all()
    assert context.grad.isfinite().all()
    assert context.grad.abs().sum() > 0


@pytest.mark.parametrize("auto", [False, True])
def test_a_column_constant_in_the_context_has_finite_gradients(
    monkeypatch, data, auto
):
    torch = pytest.importorskip("torch")
    X, y, X_test = data
    if auto:
        # The default recipe's power members fit their powers again on the
        # context, which moves.
        model = fakes.install("tabicl", monkeypatch)(
            n_estimators=4, device="cpu", progress=False
        ).fit(X, y)
    else:
        model = _fit_plain(monkeypatch, X, y)
    context = torch.tensor(X)
    context[:, 0] = 1.0
    context.requires_grad_()
    density = model._differentiable_density(torch.tensor(X_test), context, y)
    density.locs.sum().backward()
    assert context.grad.isfinite().all()


def _fit_plain(monkeypatch, X, y, **params):
    """The fake TabICL, fitted without a transform or a clip."""
    return fakes.install("tabicl", monkeypatch)(
        **{"n_estimators": 2, "device": "cpu", "progress": False, **params},
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X, y)


def _skewed_with_outlier(X):
    """``X`` with a skewed column and an outlier that the clip bends."""
    X = X.copy()
    X[:, 1] = np.exp(X[:, 1])
    X[3, 2] = 25.0
    return X


@pytest.mark.parametrize("gaps", [False, True])
@pytest.mark.parametrize("auto", [False, True])
def test_the_members_features_are_upstreams_ensemble_view(
    monkeypatch, data, gaps, auto
):
    torch = pytest.importorskip("torch")
    X, y, X_test = data
    if gaps:
        rng = np.random.default_rng(8)
        X, X_test = fakes.with_gaps(rng, X), fakes.with_gaps(rng, X_test)
    if auto:
        # TabICL's own recipe: "none" and "power" members, and its clip at
        # 4 standard deviations.
        X, X_test = _skewed_with_outlier(X), _skewed_with_outlier(X_test)
        model = fakes.install("tabicl", monkeypatch)(
            n_estimators=4, device="cpu", progress=False
        ).fit(X, y)
    else:
        model = _fit_plain(monkeypatch, X, y, n_estimators=3)
    regressor = model.handles_[0].regressors[0]
    views = regressor.ensemble_generator_.transform(
        regressor.X_encoder_.transform(X_test), mode="both"
    )
    assert list(views) == (["none", "power"] if auto else ["none"])
    expected = np.concatenate([view[0] for view in views.values()])
    features = tabicl._members_features(
        regressor, torch.tensor(X), torch.tensor(X_test)
    )
    # A filled value standardizes to 0, which upstream reaches through a
    # mean that counts the filled values too: they differ by 3e-17.
    np.testing.assert_allclose(
        features.numpy(),
        expected.astype(np.float32),
        rtol=0,
        atol=1e-12 if gaps else 0,
    )


@pytest.mark.parametrize("params", [{}, {"bag_size": 40, "n_estimators": 3}])
def test_the_differentiable_pass_has_gradients(monkeypatch, data, params):
    torch = pytest.importorskip("torch")
    X, y, X_test = data
    model = _fit_plain(monkeypatch, X, y, **params)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    assert density.locs.shape == (len(X_test), fake_tabicl.SPREAD.size)
    # The fake's quantiles shift as a whole, so its log-density at a fixed
    # value is flat: the quantiles carry the gradient.
    density.locs.sum().backward()
    assert query.grad.abs().sum() > 0 and context.grad.abs().sum() > 0
    assert not model.handles_[0].regressors[0].model_.training


def test_a_constant_context_is_read_from_upstreams_cache_with_the_queries_graph(
    monkeypatch, data
):
    torch = pytest.importorskip("torch")
    X, y, X_test = data
    model = _fit_plain(monkeypatch, X, y)
    whole = fakes.query_pass(
        model, X, y, X_test, lambda density: density.locs, constant=False
    )
    cached = fakes.query_pass(
        model, X, y, X_test, lambda density: density.locs, constant=True
    )
    # Upstream's managers turn autograd off; the queries keep their graph.
    torch.testing.assert_close(cached, whole)
    assert whole[1].abs().sum() > 0
    network = model.handles_[0].regressors[0].model_
    assert network._cache is None
    assert isinstance(network.icl_predictor.inference_mgr, fake_tabicl._Manager)


def test_kv_cache_false_keeps_the_whole_pass_in_a_constant_context(
    monkeypatch, data
):
    pytest.importorskip("torch")
    X, y, X_test = data
    model = _fit_plain(monkeypatch, X, y, kv_cache=False)
    monkeypatch.setattr("lazy.models.tabicl._cached_forward", _refuse)
    value, gradient = fakes.query_pass(
        model, X, y, X_test, lambda density: density.locs, constant=True
    )
    assert gradient.abs().sum() > 0


def _refuse(*args, **kwargs):
    raise AssertionError("the cached pass ran with kv_cache=False")


def test_a_missing_value_gets_no_gradient(monkeypatch, data):
    torch = pytest.importorskip("torch")
    X, y, X_test = data
    rng = np.random.default_rng(9)
    X, X_test = fakes.with_gaps(rng, X), fakes.with_gaps(rng, X_test)
    model = _fit_plain(monkeypatch, X, y)
    query = torch.tensor(X_test, requires_grad=True)
    context = torch.tensor(X, requires_grad=True)
    density = model._differentiable_density(query, context, y)
    assert density.locs.isfinite().all()
    density.locs.sum().backward()
    fakes.assert_no_gradient_in_gaps(query.grad, X_test)
    fakes.assert_no_gradient_in_gaps(context.grad, X)


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    ("params", "gaps"),
    [
        ({}, False),
        ({"bag_size": 60, "n_estimators": 3}, False),
        ({}, True),
        ({"transforms": "auto", "outlier_threshold": "auto"}, True),
    ],
)
def test_the_differentiable_pass_matches_predict_on_the_checkpoint(
    params, gaps
):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    if params.get("transforms") == "auto":
        X = _skewed_with_outlier(X)
    if gaps:
        X = fakes.with_gaps(np.random.default_rng(10), X)
    y = 2.0 + np.nan_to_num(X[:, 0]) + 0.1 * rng.normal(size=120)
    model = lazy.TabICLQuantile(
        **{
            "n_estimators": 4,
            "device": "cpu",
            "progress": False,
            "transforms": ("none",),
            "outlier_threshold": None,
            **params,
        }
    ).fit(X[:100], y[:100])
    expected = model.predict_distribution(X[100:])
    query = torch.tensor(X[100:], requires_grad=True)
    density = model._differentiable_density(
        query, torch.tensor(X[:100]), y[:100]
    )
    locs = density.locs.detach().numpy()
    # Upstream's cache and its shared column embeddings round in float32,
    # to about 2e-6 of the spread.
    np.testing.assert_allclose(locs, expected.locs, atol=2e-5 * y.std())
    log_density = density.log_prob(y[100:])
    log_density.sum().backward()
    assert query.grad.isfinite().all()


@pytest.mark.checkpoint
def test_tabicl_with_a_constant_context_gives_the_quantiles_of_a_whole_pass():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = fakes.with_gaps(np.random.default_rng(10), rng.normal(size=(240, 5)))
    y = X[:, 0] - 0.5 * np.nan_to_num(X[:, 1]) ** 2 + 0.1 * rng.normal(size=240)
    y = np.nan_to_num(y)
    model = lazy.TabICLQuantile(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:200], y[:200])
    whole = fakes.query_pass(
        model,
        X[:200],
        y[:200],
        X[200:],
        lambda density: density.locs,
        constant=False,
    )
    cached = fakes.query_pass(
        model,
        X[:200],
        y[:200],
        X[200:],
        lambda density: density.locs,
        constant=True,
    )
    # Float32 attention in another order: measured 7e-7 of the quantiles'
    # scale and 5e-7 of the gradients'.
    torch.testing.assert_close(cached[0], whole[0], rtol=0, atol=1e-5)
    torch.testing.assert_close(cached[1], whole[1], rtol=1e-4, atol=1e-5)
