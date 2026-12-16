# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabICL: the network fits share, and pickles that leave it out.

The behavioral contract runs on the fake upstream (tests/lazy/fakes/tabicl.py)
in the conformance and bagging suites. Here are the consequences of sharing
one network between models, which upstream does not expect: it keeps a
model's cache on the network itself, and its pickles reload a network of
their own, from the pickled path, as soon as they are unpickled.
"""

import collections
import io
import pathlib
import pickle
import time
import types
import warnings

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
    # Measured without a GPU: one that shares the system's memory, which
    # upstream plans for itself.
    monkeypatch.setattr(_device, "has_dedicated_memory", lambda device: False)
    X, y, _ = data
    model = fakes.Backend("tabicl", monkeypatch)(device="cuda").fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    for regressor in [*_regressors(model), *_regressors(restored)]:
        assert regressor.device == "cuda:3"


def _on_a_fake_gpu(monkeypatch, left):
    """Runs the fake on "cuda:0", with ``left`` bytes for the process.

    Each member's column embeddings take 100 bytes and its key/value cache
    10.

    Returns:
        The arguments each sizing was given, as a list of dicts.
    """
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(_device, "has_dedicated_memory", lambda device: True)
    monkeypatch.setattr(_device, "dedicated_memory_left", lambda device: left)
    return _sized_bytes(monkeypatch, 100, 10)


def _sized_bytes(monkeypatch, embeddings, cache):
    """Makes every member's embeddings and cache take the bytes given.

    Returns:
        The arguments each sizing was given, as a list of dicts.
    """
    sized = []

    def member_bytes(config, n_rows, n_columns, **kwargs):
        sized.append({"n_rows": n_rows, "n_columns": n_columns, **kwargs})
        return embeddings, cache

    monkeypatch.setattr(tabicl, "_member_bytes", member_bytes)
    return sized


def _plan_entry(model):
    """The provenance of a model's one regressor."""
    (group,) = model.provenance_["tabicl"]["groups"]
    (entry,) = group["regressors"]
    return entry


# Six members on three columns are one regressor, three to a norm method.
# A pass of three takes 300 bytes beside the 30 of the three cached before
# it; passes of two and one, 240 and 150. The plan keeps within 0.6 of what
# the process has left.
@pytest.mark.parametrize(
    ("left", "batch_size"),
    [(10**6, 8), (600, 8), (500, 2), (300, 1)],
)
def test_a_gpu_runs_the_most_members_per_pass_that_fit_on_it(
    monkeypatch, data, left, batch_size
):
    sized = _on_a_fake_gpu(monkeypatch, left)
    X, y, _ = data
    model = fakes.Backend("tabicl", monkeypatch)(
        device="cuda", n_estimators=6
    ).fit(X, y)
    assert sized == [
        {
            "n_rows": 60,
            "n_columns": 3,
            "mixed_precision": model.mixed_precision_,
            "cache_mode": True,
        }
    ]
    (regressor,) = _regressors(model)
    assert regressor.batch_size == batch_size
    assert regressor.offload_mode == "gpu"
    assert regressor.inference_config == {
        "COL_CONFIG": {"max_pinned_memory_mb": 0, "use_async": False}
    }
    assert _plan_entry(model) == {
        "random_state": regressor.random_state,
        "members": {"none": 3, "power": 3},
        "batch_size": batch_size,
        "planned_offload": "device",
    }


def test_a_member_too_wide_for_the_gpu_waits_in_host_memory_with_a_warning(
    monkeypatch, data
):
    _on_a_fake_gpu(monkeypatch, 200)
    X, y, X_test = data
    with pytest.warns(lazy.PerformanceWarning, match="host memory") as caught:
        model = fakes.Backend("tabicl", monkeypatch)(
            device="cuda", n_estimators=6
        ).fit(X, y)
    (message,) = [str(w.message) for w in caught]
    assert "max_features" in message
    assert "kv_cache" not in message
    (regressor,) = _regressors(model)
    assert regressor.batch_size == 1
    assert regressor.offload_mode == "cpu"
    assert regressor.inference_config["COL_CONFIG"]["max_pinned_memory_mb"] == 0
    assert _plan_entry(model)["planned_offload"] == "host"
    model.predict_distribution(X_test)


def test_caches_too_large_for_the_gpu_warn_but_keep_the_embeddings_on_it(
    monkeypatch, data
):
    # Six caches of 100 bytes exceed 0.6 of 500 on their own; embeddings of
    # 10 bytes a member fit in it, in passes of three.
    _on_a_fake_gpu(monkeypatch, 500)
    _sized_bytes(monkeypatch, 10, 100)
    X, y, _ = data
    with pytest.warns(lazy.PerformanceWarning) as caught:
        model = fakes.Backend("tabicl", monkeypatch)(
            device="cuda", n_estimators=6
        ).fit(X, y)
    (message,) = [str(w.message) for w in caught]
    assert 'kv_cache="repr"' in message
    assert "host memory" not in message
    (regressor,) = _regressors(model)
    assert regressor.batch_size == 8
    assert regressor.offload_mode == "gpu"


def _v2_plan(monkeypatch, left, shape, *, kv_cache=True, caches=True):
    """The plan of TabICLv2's eight members on a CUDA GPU, from arithmetic."""
    monkeypatch.setattr(_device, "dedicated_memory_left", lambda device: left)
    model = lazy.TabICLQuantile(kv_cache=kv_cache)
    model.device_, model.mixed_precision_ = "cuda:0", True
    return model._memory_plan(
        _V2_CONFIG,
        collections.Counter({"none": 4, "power": 4}),
        shape,
        caches=caches,
    )


_V2_CONFIG = {
    "embed_dim": 128,
    "row_num_cls": 4,
    "col_num_blocks": 3,
    "col_num_inds": 128,
    "icl_num_blocks": 12,
}
"""TabICLv2's network, as far as the plan reads it."""

_13_GIB = 13 * 2**30


def _v2_bytes(shape, kv_cache=True):
    """One TabICLv2 member's embeddings and cache, under mixed precision."""
    return tabicl._member_bytes(
        _V2_CONFIG, *shape, mixed_precision=True, cache_mode=kv_cache
    )


def test_many_context_rows_by_few_columns_keep_four_members_per_pass():
    # 40,000 rows by 20 columns: eight caches of 0.99 GB fit in 0.6 of
    # 13 GiB (8.4 GB), and passes of four (2.0 GB) fit beside four caches.
    monkeypatch = pytest.MonkeyPatch()
    with monkeypatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("error")
        plan = _v2_plan(patch, _13_GIB, (40_000, 20))
    embeddings, cache = _v2_bytes((40_000, 20))
    assert plan == tabicl._MemoryPlan(
        8, "gpu", "device", 4 * embeddings + 8 * cache
    )


def test_caches_beyond_the_share_warn_and_keep_four_members_per_pass(
    monkeypatch,
):
    # 50,000 rows by 20 columns: eight caches take 9.9 GB, more than 8.4 GB;
    # passes of four (2.5 GB) still fit beside the four cached before them.
    with pytest.warns(lazy.PerformanceWarning, match="kv_cache"):
        plan = _v2_plan(monkeypatch, _13_GIB, (50_000, 20))
    embeddings, cache = _v2_bytes((50_000, 20))
    # The chunks count the pass's embeddings and every cache.
    assert plan == tabicl._MemoryPlan(
        8, "gpu", "device", 4 * embeddings + 8 * cache
    )


@pytest.mark.parametrize(
    ("kv_cache", "n_rows", "batch_size"),
    [
        # Cached: 8,192 query rows by 1,000 columns, 4.2 GB a member.
        (True, 8_192, 1),
        (True, 2_000, 8),
        # Uncached: the 5,000 context rows and 8,192 queries, 6.8 GB.
        (False, 5_000 + 8_192, 1),
        (False, 5_000 + 500, 2),
    ],
)
def test_a_prediction_plans_for_the_rows_it_embeds(
    monkeypatch, kv_cache, n_rows, batch_size
):
    plan = _v2_plan(
        monkeypatch, _13_GIB, (n_rows, 1_000), kv_cache=kv_cache, caches=False
    )
    embeddings, _ = _v2_bytes((n_rows, 1_000), kv_cache)
    assert plan == tabicl._MemoryPlan(
        batch_size, "gpu", "device", min(batch_size, 4) * embeddings
    )


def test_a_gpu_sharing_the_systems_memory_keeps_upstreams_own_choice(
    monkeypatch,
):
    monkeypatch.setattr(_device, "has_dedicated_memory", lambda device: False)
    model = lazy.TabICLQuantile()
    model.device_, model.mixed_precision_ = "mps", False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plan = model._memory_plan(
            _V2_CONFIG,
            collections.Counter({"none": 4, "power": 4}),
            (100_000, 5_000),
        )
    assert plan == tabicl._UNPLANNED
    assert plan.regressor_args() == {
        "batch_size": 8,
        "offload_mode": "auto",
        "inference_config": None,
    }


@pytest.mark.parametrize("kv_cache", [True, False])
def test_each_prediction_plans_its_rows_and_restores_the_fits_plan(
    monkeypatch, data, kv_cache
):
    sized = _on_a_fake_gpu(monkeypatch, 500)
    X, y, X_test = data
    model = fakes.Backend("tabicl", monkeypatch)(
        device="cuda", n_estimators=6, kv_cache=kv_cache
    ).fit(X, y)
    (regressor,) = _regressors(model)
    fitted = (regressor.batch_size, regressor.offload_mode)
    seen = []
    predict = type(regressor).predict

    def spy(self, X, **kwargs):
        seen.append((self.batch_size, self.offload_mode))
        return predict(self, X, **kwargs)

    monkeypatch.setattr(type(regressor), "predict", spy)
    sized.clear()
    model.predict_distribution(X_test)
    rows = len(X_test) if kv_cache else len(X) + len(X_test)
    # The cache the regressor holds, then the rows it embeds.
    assert [s["n_rows"] for s in sized] == [len(X)] * kv_cache + [rows]
    # Without caches, a pass of three takes 300 bytes, which 0.6 of 500
    # allows.
    assert seen == [(8, "gpu")]
    assert (regressor.batch_size, regressor.offload_mode) == fitted
    if kv_cache:
        assert _plan_entry(model)["batch_size"] == 2
    else:
        assert _plan_entry(model)["batch_size"] is None
        assert _plan_entry(model)["planned_offload"] is None


def test_a_model_fitted_on_a_gpu_and_restored_on_a_cpu_records_the_cpus_plan(
    monkeypatch, data
):
    _on_a_fake_gpu(monkeypatch, 500)
    X, y, X_test = data
    model = fakes.Backend("tabicl", monkeypatch)(
        device="auto", n_estimators=6
    ).fit(X, y)
    assert _plan_entry(model)["planned_offload"] == "device"
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cpu")
    monkeypatch.setattr(_device, "has_dedicated_memory", lambda device: False)
    restored = pickle.loads(pickle.dumps(model))
    assert _plan_entry(restored)["batch_size"] == 8
    assert _plan_entry(restored)["planned_offload"] is None
    restored.predict_distribution(X_test)
    (regressor,) = _regressors(restored)
    assert regressor.batch_size == 8
    assert regressor.offload_mode == "auto"
    assert regressor.inference_config is None


@pytest.mark.parametrize("pinned", [{}, {"batch_size": 8}])
def test_a_model_fitted_on_a_cpu_and_restored_on_a_gpu_plans_for_it(
    monkeypatch, data, pinned
):
    # Also a model pickled before plans existed, which holds upstream's
    # "auto" on a GPU too.
    X, y, X_test = data
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cpu")
    model = fakes.Backend("tabicl", monkeypatch)(
        device="auto", n_estimators=6
    ).fit(X, y)
    for regressor in _regressors(model):
        regressor.__dict__.update(pinned)
    _on_a_fake_gpu(monkeypatch, 200)
    restored = pickle.loads(pickle.dumps(model))
    with pytest.warns(lazy.PerformanceWarning, match="host memory"):
        restored.predict_distribution(X_test)
    (regressor,) = _regressors(restored)
    assert regressor.batch_size == 1
    assert regressor.offload_mode == "cpu"
    assert _plan_entry(restored)["planned_offload"] == "host"


def test_a_cpu_run_keeps_the_pinned_arguments_and_records_no_offload(
    monkeypatch, data
):
    X, y, X_test = data
    model = fakes.Backend("tabicl", monkeypatch)(device="cpu").fit(X, y)
    model.predict_distribution(X_test)
    for regressor in _regressors(model):
        assert regressor.batch_size == 8
        assert regressor.offload_mode == "auto"
        assert regressor.inference_config is None
    for group in model.provenance_["tabicl"]["groups"]:
        for entry in group["regressors"]:
            assert entry["batch_size"] == 8
            assert entry["planned_offload"] is None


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
        # The fake network's weights are not torch's: 0 bytes.
        assert sizing.args == (module.inference_mgr, 0)


def _residents_seen(monkeypatch, method):
    """Records what the plan counts whenever the fake regressor ``method``s.

    Returns:
        The residents seen, None outside a plan, as a list.
    """
    seen = []
    original = getattr(fake_tabicl.Regressor, method)

    def spy(self, *args, **kwargs):
        chunking = tabicl._CHUNKING.get()
        seen.append(None if chunking is None else chunking.residents)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(fake_tabicl.Regressor, method, spy)
    return seen


def test_a_fit_and_a_prediction_size_their_chunks_beside_what_the_plan_counts(
    monkeypatch, data
):
    # Six members, three to a norm method, in one pass each: a pass's three
    # embeddings of 100 bytes beside all six caches of 10, which upstream
    # allocates in full. A prediction embeds three members' rows beside the
    # six caches.
    _on_a_fake_gpu(monkeypatch, 10**6)
    fits = _residents_seen(monkeypatch, "fit")
    predictions = _residents_seen(monkeypatch, "predict")
    X, y, X_test = data
    model = fakes.Backend("tabicl", monkeypatch)(
        device="cuda", n_estimators=6
    ).fit(X, y)
    model.predict_distribution(X_test)
    assert fits == [360]
    assert predictions == [360]
    assert tabicl._CHUNKING.get() is None


def test_each_bag_counts_the_caches_of_the_bags_before_it(monkeypatch, data):
    # Four bags of one member each: a fit counts its member's embeddings and
    # cache (110 bytes) and the caches of the bags fitted before it; a
    # prediction and a rebuilt cache count those recorded by then.
    _on_a_fake_gpu(monkeypatch, 10**6)
    fits = _residents_seen(monkeypatch, "fit")
    predictions = _residents_seen(monkeypatch, "predict")
    X, y, X_test = data
    model = fakes.Backend("tabicl", monkeypatch)(
        device="cuda", n_estimators=4, bag_size=30
    ).fit(X, y)
    assert [len(handle.regressors) for handle in model.handles_] == [1] * 4
    assert fits == [110, 120, 130, 140]
    model.predict_distribution(X_test)
    assert predictions == [140] * 4
    restored = pickle.loads(pickle.dumps(model))
    rebuilds = _residents_seen(monkeypatch, "_build_kv_cache")
    restored._restore_caches()
    assert rebuilds == [110, 120, 130, 140]


def test_a_groups_later_regressors_count_the_caches_of_its_first(
    monkeypatch, data
):
    # Without a feature shuffle, upstream runs one member per norm method,
    # so the group's other members are further regressors.
    _on_a_fake_gpu(monkeypatch, 10**6)
    fits = _residents_seen(monkeypatch, "fit")
    X, y, _ = data
    model = fakes.Backend("tabicl", monkeypatch)(
        device="cuda", n_estimators=4, feature_shuffle=False
    ).fit(X, y)
    sizes = [_members_run_total(regressor) for regressor in _regressors(model)]
    assert len(sizes) > 1
    recorded = 0
    expected = []
    for n in sizes:
        expected.append(recorded + 100 + n * 10)
        recorded += n * 10
    assert fits == expected


def _members_run_total(regressor):
    """The members a fitted regressor runs."""
    return tabicl._members_run(regressor).total()


def test_a_rebuilt_cache_keeps_its_plan_and_counts_it_for_the_chunks(
    monkeypatch, data
):
    # 500 bytes left: passes of at most two members, 200 bytes beside the
    # six caches.
    _on_a_fake_gpu(monkeypatch, 500)
    X, y, _ = data
    model = fakes.Backend("tabicl", monkeypatch)(
        device="cuda", n_estimators=6
    ).fit(X, y)
    restored = pickle.loads(pickle.dumps(model))
    # With more left now, the regressor keeps the fit's plan all the same.
    monkeypatch.setattr(_device, "dedicated_memory_left", lambda device: 10**6)
    rebuilds = _residents_seen(monkeypatch, "_build_kv_cache")
    restored._restore_caches()
    (regressor,) = _regressors(restored)
    assert regressor.batch_size == 2
    assert rebuilds == [2 * 100 + 6 * 10]


def test_a_cpu_leaves_the_chunks_to_upstream(monkeypatch, data):
    fits = _residents_seen(monkeypatch, "fit")
    X, y, _ = data
    fakes.Backend("tabicl", monkeypatch)(device="cpu").fit(X, y)
    assert fits == [None]


_SMALLEST_CHUNK_MB = 100.0
"""What the fake estimator says upstream's smallest chunk needs."""


def _chunk_targets(monkeypatch, allowance, available, residents, weights=0):
    """The memory, in MB, the capped estimate sizes upstream's chunks for.

    The headroom for the CUDA context is 512 MiB, the safety factor 0.5.

    Args:
        monkeypatch: The test's monkeypatch.
        allowance: Bytes the process may hold.
        available: MB upstream finds free.
        residents: Bytes the plan counts, or None without a plan.
        weights: Bytes of the network's weights.

    Returns:
        The targets upstream's estimator was given, what the capped
        estimate returned, and the pass's record (None without a plan).
    """
    inference = pytest.importorskip("tabicl._model.inference")
    targets = []

    def estimate(seq_len, target_mem, enc_name, include_inputs, in_dim):
        targets.append(target_mem)
        return 7

    monkeypatch.setattr(
        inference.MemoryEstimator, "estimate_batch_size", estimate
    )
    monkeypatch.setattr(
        inference.MemoryEstimator,
        "estimate_peak_mem",
        lambda *args: _SMALLEST_CHUNK_MB,
    )
    monkeypatch.setattr(_device, "memory_allowance", lambda device: allowance)
    manager = types.SimpleNamespace(
        get_available_gpu_memory=lambda: available,
        exe_device="cuda:0",
        safety_factor=0.5,
        enc_name="tf_col",
        min_batch_size=1,
    )
    plan = tabicl._MemoryPlan(8, "gpu", "device", residents)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.PerformanceWarning)
        with tabicl._chunks_beside(plan):
            chunking = tabicl._CHUNKING.get()
            returned = tabicl._capped_batch_size(manager, weights, 100, True, 3)
    return targets, returned, chunking


_GIB = 2**30


@pytest.mark.parametrize("available", [600.0, 5_000.0, 12_000.0])
def test_planned_chunks_do_not_depend_on_free_memory(monkeypatch, available):
    # Sixteen GiB allowed in all, a quarter of which is 4,096 MB; upstream
    # still reads the free memory for where to keep the stage's output.
    targets, returned, _ = _chunk_targets(
        monkeypatch, 16 * _GIB, available, _GIB
    )
    assert returned == (available, 7)
    assert targets == [2_048.0]


def test_planned_chunks_take_what_the_weights_and_plan_leave_below_a_quarter(
    monkeypatch,
):
    # 16 GiB less 0.5 GiB of headroom, 1.5 GiB of weights and 11 GiB the
    # plan counts: 3,072 MB, below the quarter's 4,096.
    targets, _, chunking = _chunk_targets(
        monkeypatch, 16 * _GIB, 50_000.0, 11 * _GIB, weights=3 * _GIB // 2
    )
    assert targets == [1_536.0]
    assert chunking.short is None


@pytest.mark.parametrize(
    ("allowance_gib", "residents_gib", "target"),
    [
        # A quarter of 4 GiB is 1 GiB, raised to 2 GiB, which the room of
        # 3.5 GiB allows.
        (4, 0, 1_024.0),
        # The room is 1 GiB: the floor raises the quarter to no more.
        (4, 2.5, 512.0),
        # 1 GiB less the headroom leaves 0.5 GiB.
        (1, 0, 256.0),
    ],
)
def test_the_chunk_floor_never_exceeds_the_room_the_plan_leaves(
    monkeypatch, allowance_gib, residents_gib, target
):
    targets, _, chunking = _chunk_targets(
        monkeypatch,
        allowance_gib * _GIB,
        50_000.0,
        int(residents_gib * _GIB),
    )
    assert targets == [target]
    assert chunking.short is None


def test_a_room_below_the_smallest_chunk_sizes_for_it_and_warns_once(
    monkeypatch,
):
    # 16 GiB less 0.5 GiB of headroom and the caches leaves 50 MB, less than
    # the 100 MB the smallest chunk needs.
    inference = pytest.importorskip("tabicl._model.inference")
    monkeypatch.setattr(
        inference.MemoryEstimator,
        "estimate_peak_mem",
        lambda *args: _SMALLEST_CHUNK_MB,
    )
    monkeypatch.setattr(
        inference.MemoryEstimator,
        "estimate_batch_size",
        lambda seq_len, target_mem, *args: int(target_mem),
    )
    monkeypatch.setattr(_device, "memory_allowance", lambda device: 16 * _GIB)
    manager = types.SimpleNamespace(
        get_available_gpu_memory=lambda: 50_000.0,
        exe_device="cuda:0",
        safety_factor=0.5,
        enc_name="tf_icl",
        min_batch_size=1,
    )
    residents = 16 * _GIB - _GIB // 2 - 50 * 2**20
    plan = tabicl._MemoryPlan(8, "gpu", "device", residents)
    with pytest.warns(lazy.PerformanceWarning) as caught:
        with tabicl._chunks_beside(plan):
            sizes = [
                tabicl._capped_batch_size(manager, 0, 100, True, 3)[1]
                for _ in range(3)
            ]
    assert sizes == [100] * 3
    (message,) = [str(w.message) for w in caught]
    assert "17.18 GB" in message
    assert f"{residents / 1e9:.2f} GB" in message
    assert 'kv_cache="repr"' in message


def test_chunks_without_a_plan_are_upstreams_for_the_free_memory(monkeypatch):
    targets, returned, chunking = _chunk_targets(
        monkeypatch, 16 * _GIB, 600.0, None
    )
    assert returned == (600.0, 7)
    assert targets == [300.0]
    assert chunking is None


class _OutOfMemoryManager:
    """Upstream's manager, in small, whose larger chunks run out of memory.

    A chunk of more than ``fits`` rows raises.
    """

    enc_name = "tf_row"

    def __init__(self, fits):
        self.fits = fits

    def _run_forward(self, forward_fn, inputs):
        torch = pytest.importorskip("torch")
        if inputs["n"] > self.fits:
            raise torch.OutOfMemoryError("CUDA out of memory.")
        return forward_fn(**inputs)


class _ManagedNetwork:
    """A network of one module that runs through ``manager``."""

    def __init__(self, manager):
        self.module = types.SimpleNamespace(inference_mgr=manager)

    def modules(self):
        return [self.module]

    def parameters(self):
        return []

    def buffers(self):
        return []


def _upstreams_retry(manager, n):
    """Upstream's loop: a chunk that runs out of memory is halved."""
    torch = pytest.importorskip("torch")
    while True:
        try:
            return manager._run_forward(lambda n: n, {"n": n})
        except torch.OutOfMemoryError:
            n //= 2


def _managed(fits):
    """A manager whose forward the shared network's loader wrapped."""
    pytest.importorskip("torch")
    manager = _OutOfMemoryManager(fits)
    tabicl._chunked_for_allowance((_ManagedNetwork(manager), {}, None))
    return manager


_PLANNED = tabicl._MemoryPlan(8, "gpu", "device", 0)


def test_chunks_that_run_out_of_gpu_memory_warn_once_after_upstream_retries():
    manager = _managed(fits=1)
    with pytest.warns(lazy.PerformanceWarning) as caught:
        with tabicl._chunks_beside(_PLANNED):
            # Two halvings, from 4 rows to 1.
            assert _upstreams_retry(manager, 4) == 1
            assert not caught
    (message,) = [str(w.message) for w in caught]
    assert "ran out of GPU memory" in message
    assert "tf_row" in message


def test_an_error_filter_lets_upstream_recover_before_the_warning_raises():
    manager = _managed(fits=1)
    recovered = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", lazy.PerformanceWarning)
        with (
            pytest.raises(lazy.PerformanceWarning, match="ran out"),
            tabicl._chunks_beside(_PLANNED),
        ):
            recovered.append(_upstreams_retry(manager, 4))
    assert recovered == [1]


def test_a_chunk_that_runs_out_of_memory_without_a_plan_does_not_warn():
    manager = _managed(fits=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tabicl._chunks_beside(tabicl._UNPLANNED):
            assert _upstreams_retry(manager, 4) == 1


def test_a_chunk_that_fits_runs_as_upstreams_without_a_warning():
    manager = _managed(fits=4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tabicl._chunks_beside(_PLANNED):
            assert _upstreams_retry(manager, 4) == 4


def test_member_bytes_match_upstreams_cache_on_a_cpu():
    # Upstream's v2 network, 300 context rows by 20 columns, in float32:
    # its eight members' caches measured 193,462,272 bytes with tabicl 2.2.1
    # (80,412,672 with kv_cache="repr").
    embeddings, cache = tabicl._member_bytes(
        _V2_CONFIG, 300, 20, mixed_precision=False
    )
    assert 8 * cache == 193_462_272
    assert embeddings == 24 * 300 * 128 * 4
    _, half = tabicl._member_bytes(_V2_CONFIG, 300, 20, mixed_precision=True)
    assert 2 * half == cache
    _, rows = tabicl._member_bytes(
        _V2_CONFIG, 300, 20, mixed_precision=False, cache_mode="repr"
    )
    assert 8 * rows == 80_412_672
    _, none = tabicl._member_bytes(
        _V2_CONFIG, 300, 20, mixed_precision=False, cache_mode=False
    )
    assert none == 0


def _tensor_bytes(found):
    """The bytes of every tensor in nested containers and objects."""
    torch = pytest.importorskip("torch")
    if isinstance(found, torch.Tensor):
        return found.numel() * found.element_size()
    if isinstance(found, dict):
        return sum(_tensor_bytes(value) for value in found.values())
    if isinstance(found, (list, tuple)):
        return sum(_tensor_bytes(value) for value in found)
    if hasattr(found, "__dict__"):
        return sum(_tensor_bytes(value) for value in vars(found).values())
    return 0


@pytest.mark.checkpoint
@pytest.mark.parametrize("kv_cache", [True, "repr"])
def test_member_bytes_match_the_cache_upstream_records(kv_cache):
    pytest.importorskip("tabicl")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 20))
    model = lazy.TabICLQuantile(
        n_estimators=8, kv_cache=kv_cache, device="cpu", progress=False
    ).fit(X, X.sum(axis=1))
    (regressor,) = _regressors(model)
    _, cache = tabicl._member_bytes(
        regressor.model_config_,
        300,
        20,
        mixed_precision=False,
        cache_mode=kv_cache,
    )
    measured = _tensor_bytes(list(regressor.model_kv_cache_.values()))
    assert measured == _members_count(regressor) * cache


def _members_count(regressor):
    return tabicl._members_run(regressor).total()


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
        regressor, torch.tensor(X), torch.tensor(X_test), moves=False
    )
    # A filled value standardizes to 0, which upstream reaches through a
    # mean that counts the filled values too: they differ by 3e-17.
    np.testing.assert_allclose(
        features.numpy(),
        expected.astype(np.float32),
        rtol=0,
        atol=1e-12 if gaps else 0,
    )


def _group_upstream_in(monkeypatch, order):
    """Makes upstream group its members by norm method in ``order``.

    Upstream groups them in the order of a Python ``set`` of the method
    names, which follows the interpreter's string hashing; this fixes it,
    so that a test sees each order in any process.
    """
    preprocessing = pytest.importorskip("tabicl._sklearn.preprocessing")
    generate = preprocessing.EnsembleGenerator._generate_ensemble

    def grouped(self):
        out = generate(self)
        return tuple(
            collections.OrderedDict(
                (method, part[method]) for method in order if method in part
            )
            for part in out
        )

    monkeypatch.setattr(
        preprocessing.EnsembleGenerator, "_generate_ensemble", grouped
    )


@pytest.mark.parametrize("upstream", [("none", "power"), ("power", "none")])
@pytest.mark.parametrize("move", ["skews", "constant"])
def test_a_moved_contexts_features_are_those_of_a_fit_on_it(
    monkeypatch, data, move, upstream
):
    torch = pytest.importorskip("torch")
    X, y, X_test = data
    X, X_test = _skewed_with_outlier(X), _skewed_with_outlier(X_test)
    backend = fakes.install("tabicl", monkeypatch)
    # In either order of upstream's grouping, the refit's members are in
    # the fit's order, as lazy's fit puts them.
    _group_upstream_in(monkeypatch, upstream)
    params = {"n_estimators": 4, "device": "cpu", "progress": False}
    model = backend(**params).fit(X, y)
    moved = X.copy()
    if move == "skews":
        # Columns of other skews, whose "power" members need other powers.
        moved[:, 0], moved[:, 1] = np.exp(X[:, 0]), np.log(X[:, 1])
    else:
        # A column constant in the context, which upstream drops, so that
        # the members' column orders are drawn over two columns.
        moved[:, 2] = 1.0
    refitted = backend(**params).fit(moved, y).handles_[0].regressors[0]
    views = refitted.ensemble_generator_.transform(
        refitted.X_encoder_.transform(X_test), mode="both"
    )
    assert list(views) == ["none", "power"]
    expected = np.concatenate([view[0] for view in views.values()])
    regressor = model.handles_[0].regressors[0]
    context, query = torch.tensor(moved), torch.tensor(X_test)
    features = tabicl._members_features(regressor, context, query, moves=True)
    # Upstream's encoder and generator, fitted again on the moved context:
    # its columns, orders and powers.
    np.testing.assert_allclose(
        features.numpy(), expected.astype(np.float32), rtol=0, atol=0
    )
    stale = tabicl._members_features(regressor, context, query, moves=False)
    assert stale.shape != expected.shape or (
        np.abs(stale.numpy() - expected).max() > 1.0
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
def test_a_pass_of_one_member_is_that_member_of_the_whole_on_the_checkpoint():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    y = 2.0 + X[:, 0] + 0.1 * rng.normal(size=120)
    model = lazy.TabICLQuantile(
        n_estimators=4,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:100], y[:100])
    args = (torch.tensor(X[100:]), torch.tensor(X[:100]), y[:100])
    singles = np.array(
        [
            model._differentiable_density(*args, members=[m]).locs.numpy()
            for m in range(4)
        ]
    )
    assert not np.allclose(singles[0], singles[1])
    # The network runs the members of a pass together, and upstream averages
    # their quantiles, in float32: to about 2e-6 of the spread.
    np.testing.assert_allclose(
        singles.mean(axis=0),
        model._differentiable_density(*args).locs.numpy(),
        rtol=0,
        atol=2e-5 * y.std(),
    )


@pytest.mark.checkpoint
def test_a_pass_on_a_moved_context_predicts_as_a_fit_on_it_on_the_checkpoint():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = _skewed_with_outlier(rng.normal(size=(120, 3)))
    y = 2.0 + X[:, 0] + 0.1 * rng.normal(size=120)
    # Columns of other skews, whose "power" members need other powers.
    moved = X.copy()
    moved[:, 0], moved[:, 1] = np.exp(X[:, 0]), np.log(X[:, 1])
    params = {"n_estimators": 4, "device": "cpu", "progress": False}
    model = lazy.TabICLQuantile(**params).fit(X[:100], y[:100])
    expected = (
        lazy.TabICLQuantile(**params)
        .fit(moved[:100], y[:100])
        .predict_distribution(X[100:])
    )
    density = model._differentiable_density(
        torch.tensor(X[100:]),
        torch.tensor(moved[:100]),
        y[:100],
        context_moves=True,
    )
    # As the pass at the fit's context: upstream's cache and its shared
    # column embeddings round in float32, to about 2e-6 of the spread.
    np.testing.assert_allclose(
        density.locs.detach().numpy(), expected.locs, atol=2e-5 * y.std()
    )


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
