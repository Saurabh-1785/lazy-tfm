# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""What TabPFN is handed: lazy's own pins, not upstream's defaults.

Most tests here read the settings lazy builds and need no checkpoint. Those
marked ``checkpoint`` load one, on the CPU, and run only with
``LAZY_RUN_CHECKPOINT_TESTS=1``.
"""

import contextlib
import dataclasses
import inspect
import json
import pickle
import threading
import types
import warnings

import fakes
from fakes import tabpfn as fake_tabpfn
import numpy as np
import pandas as pd
import pytest
import threads

import lazy
from lazy.models import _device
from lazy.models import _differentiable
from lazy.models import _hub
from lazy.models import _members
from lazy.models import _transforms
from lazy.models import tabpfn

VERSIONS = lazy.list_versions("tabpfn")


@pytest.fixture(autouse=True)
def _needs_tabpfn():
    pytest.importorskip("tabpfn")


def _group(transforms=None, *, feature_shuffle=True, bag_rows=10, n=10):
    """The first member group lazy plans for these settings."""
    return _members.plan(
        n_estimators=4,
        transforms=_transforms.parse(transforms or "auto"),
        native_transforms=tabpfn.TabPFNBarDistribution.native_transforms,
        feature_shuffle=feature_shuffle,
        bag_rows=bag_rows,
        n_rows=n,
        n_features=2,
        random_state=0,
        supports_native_bagging=(
            tabpfn.TabPFNBarDistribution.supports_native_bagging
        ),
    )[0]


def _settings(version, group, outlier_threshold):
    """What a group of the four-member ensemble of _group hands TabPFN."""
    return tabpfn._upstream_settings(version, group, outlier_threshold, 4)


def _without_softmax(recipe):
    return {k: v for k, v in recipe.items() if k != "SOFTMAX_TEMPERATURE"}


def test_every_version_has_a_pinned_recipe():
    assert set(tabpfn._RECIPES) == set(VERSIONS)
    assert set(tabpfn._CLASS_RECIPES) == set(VERSIONS)


@pytest.mark.parametrize("version", VERSIONS)
def test_auto_hands_over_the_pinned_recipe(version):
    """Every field is lazy's, none left to the checkpoint or the package."""
    recipe = tabpfn._RECIPES[version]
    settings = _settings(version, _group(), recipe["OUTLIER_REMOVAL_STD"])
    pinned = {k: v for k, v in settings.items() if k in recipe}
    assert pinned == _without_softmax(recipe)
    assert settings["SUBSAMPLE_SAMPLES"] is None


def test_the_temperature_is_an_argument_not_a_config_field():
    """Upstream rejects a temperature named both ways."""
    settings = _settings("v3", _group(), None)
    assert "SOFTMAX_TEMPERATURE" not in settings
    assert "N_ESTIMATORS" not in settings


@pytest.mark.parametrize(
    ("version", "temperature", "threshold"),
    [
        ("v2", 0.9, None),
        ("v2.5", 0.9, None),
        ("v2.6", 0.9, None),
        ("v3", 0.9, None),
        ("v3.5", 1.0, 12.0),
        ("v3.5-fast", 1.0, 12.0),
    ],
)
def test_auto_temperature_and_clip_are_each_versions_own(
    version, temperature, threshold
):
    est = tabpfn.TabPFNBarDistribution(version=version)
    assert est._auto_softmax_temperature() == temperature
    assert est._auto_outlier_threshold() == threshold


@pytest.mark.parametrize(
    ("version", "temperature", "threshold"),
    [
        ("v2", 0.9, 12.0),
        ("v2.5", 0.9, 12.0),
        ("v2.6", 0.9, None),
        ("v3", 0.9, 12.0),
        ("v3.5", 1.0, 12.0),
        ("v3.5-fast", 1.0, 12.0),
    ],
)
def test_classifier_auto_temperature_and_clip_are_each_versions_own(
    version, temperature, threshold
):
    est = tabpfn.TabPFNBarDistribution(version=version)
    est.task_ = "classification"
    assert est._auto_softmax_temperature() == temperature
    assert est._auto_outlier_threshold() == threshold


@pytest.mark.parametrize(
    ("version", "separate", "expected_which"),
    [
        ("v2", True, "classifier"),
        ("v2.5", True, "classifier"),
        ("v2.6", True, "classifier"),
        ("v3", True, "classifier"),
        ("v3.5", False, "regressor"),
        ("v3.5-fast", False, "regressor"),
    ],
)
def test_classifier_routing_separates_pre_v35_checkpoints_and_cache_keys(
    version, separate, expected_which, tmp_path
):
    torch = pytest.importorskip("torch")
    reg = tabpfn.TabPFNBarDistribution(version=version, device="cpu")
    reg.device_ = "cpu"
    reg.mixed_precision_ = False
    reg.task_ = "regression"
    clf = tabpfn.TabPFNBarDistribution(version=version, device="cpu")
    clf.device_ = "cpu"
    clf.mixed_precision_ = False
    clf.task_ = "classification"

    reg_spec = reg._checkpoint_spec()
    clf_spec = clf._checkpoint_spec()
    if separate:
        assert clf_spec is _hub.get_checkpoint(
            "tabpfn", f"{version}:classifier"
        )
        assert clf_spec != reg_spec
        assert clf._network_loader()[0] == f"{torch.float32}:classifier"
    else:
        assert clf_spec is reg_spec
        assert clf._network_loader()[0] == torch.float32

    seen = []

    def fake_load(**kwargs):
        seen.append(kwargs["which"])
        return [torch.nn.Module()], [{}], None, None

    ckpt = tmp_path / "weights.ckpt"
    ckpt.write_bytes(b"")
    clf._read_network(fake_load, ckpt)
    assert seen == [expected_which]


@pytest.mark.parametrize("threshold", [None, 3.0])
def test_the_clip_is_the_resolved_outlier_threshold(threshold):
    settings = _settings("v3.5", _group(), threshold)
    assert settings["OUTLIER_REMOVAL_STD"] == threshold


def test_no_feature_shuffle_turns_upstreams_shift_off():
    settings = _settings("v3.5", _group(feature_shuffle=False), None)
    assert settings["FEATURE_SHIFT_METHOD"] is None
    shuffled = _settings("v3.5", _group(), None)
    assert shuffled["FEATURE_SHIFT_METHOD"] == "shuffle"


def test_a_bagged_member_is_a_regressor_of_its_own_on_its_bag():
    """Upstream's own subsampling would standardise y on the whole context."""
    group = _group(bag_rows=6, n=10)
    assert group.n_members == 1 and len(group.rows) == 6
    settings = _settings("v3", group, None)
    assert settings["SUBSAMPLE_SAMPLES"] is None
    assert not tabpfn.TabPFNBarDistribution.supports_native_bagging


@pytest.mark.parametrize("version", VERSIONS)
def test_bagged_members_keep_the_recipes_mix(version):
    """Member i runs the preprocessor and target transform upstream gives i."""
    recipe = tabpfn._RECIPES[version]
    groups = _members.plan(
        n_estimators=4,
        transforms=None,
        native_transforms=tabpfn.TabPFNBarDistribution.native_transforms,
        feature_shuffle=True,
        bag_rows=6,
        n_rows=10,
        n_features=2,
        random_state=0,
        supports_native_bagging=False,
    )
    slots = [
        (
            _settings(version, group, None)["PREPROCESS_TRANSFORMS"],
            _settings(version, group, None)[
                "REGRESSION_Y_PREPROCESS_TRANSFORMS"
            ],
        )
        for group in groups
    ]
    # Upstream's own assignment, on placeholders for its configs.
    ensemble = pytest.importorskip("tabpfn.preprocessing.ensemble")
    n_preprocessors = len(recipe["PREPROCESS_TRANSFORMS"])
    upstream = ensemble.generate_regression_ensemble_configs(
        num_estimators=4,
        add_fingerprint_feature=False,
        polynomial_features="no",
        feature_shift_decoder=None,
        preprocessor_configs=list(range(n_preprocessors)),
        target_transforms=list(recipe["REGRESSION_Y_PREPROCESS_TRANSFORMS"]),
        random_state=0,
        num_models=1,
        outlier_removal_std=None,
    )
    expected = [
        (
            recipe["PREPROCESS_TRANSFORMS"][config.preprocess_config],
            config.target_transform,
        )
        for config in upstream
    ]
    assert slots == [((p,), (t,)) for p, t in expected]


def _upstream_fields(config):
    """An upstream ``InferenceConfig`` in the table's terms."""
    fields = dataclasses.asdict(config)
    fields["PREPROCESS_TRANSFORMS"] = tuple(fields["PREPROCESS_TRANSFORMS"])
    fields["REGRESSION_Y_PREPROCESS_TRANSFORMS"] = tuple(
        fields["REGRESSION_Y_PREPROCESS_TRANSFORMS"]
    )
    fields["OUTLIER_REMOVAL_STD"] = config.get_resolved_outlier_removal_std(
        "regressor"
    )
    return fields


@pytest.mark.parametrize("version", ["v2", "v2.5"])
def test_the_oldest_recipes_are_what_upstream_ships_for_them(version):
    """v2 and v2.5 store no config: their recipe lives in tabpfn's code.

    A failure here means an upgraded tabpfn changed it; lazy keeps the old
    one, so predictions do not move, but the table's provenance is stale.
    """
    constants = pytest.importorskip("tabpfn.constants")
    inference_config = pytest.importorskip("tabpfn.inference_config")
    shipped = _upstream_fields(
        inference_config.InferenceConfig.get_default(
            "regression", constants.ModelVersion(version)
        )
    )
    recipe = tabpfn._RECIPES[version]
    assert {k: shipped[k] for k in recipe} == recipe


_NOT_PINNED = {
    "APPEND_GROUP_AGGREGATES": "acts only with group_col, which lazy sets None",
    "AVERAGE_BEFORE_SOFTMAX": "lazy passes average_before_softmax=False",
    "MAX_CPU_SAMPLES": "a size limit that raises; changes no prediction",
    "MAX_NUMBER_OF_FEATURES": "a size limit that warns; changes no prediction",
    "MAX_NUMBER_OF_SAMPLES": "a size limit that warns; changes no prediction",
    "MIN_CARDINALITY_FOR_TEXT": "lazy gives numeric columns, no text",
    "MIN_NUMBER_SAMPLES_FOR_CATEGORICAL_INFERENCE": (
        "only guesses categories, which MIN_UNIQUE_FOR_NUMERICAL_FEATURES=1"
        " turns off"
    ),
    "N_ESTIMATORS": "lazy hands n_estimators to upstream itself",
    "POOL_GROUP_PREDICTIONS": "acts only with group_col, which lazy sets None",
    "TEXT_N_COMPONENTS": "acts only with TRANSFORM_TEXT",
    "TRANSFORM_DATES": "lazy gives numeric columns, no dates",
    "TRANSFORM_TEXT": "lazy gives numeric columns, no text",
    "_CLASSIFICATION_DEFAULT_OUTLIER_REMOVAL_STD": (
        "OUTLIER_REMOVAL_STD is resolved and pinned in _CLASS_RECIPES"
    ),
    "_REGRESSION_DEFAULT_OUTLIER_REMOVAL_STD": (
        "OUTLIER_REMOVAL_STD is pinned, so no default resolves"
    ),
}
"""``InferenceConfig`` fields lazy leaves to upstream, each with its reason.

A field of the installed tabpfn that is neither pinned nor here fails the
test below: decide whether it changes a prediction, then pin it in
``_RECIPES`` (or a classifier's in ``_CLASS_RECIPES``) or add it here with
the reason.
"""


def test_every_upstream_setting_is_pinned_or_named_as_left_to_upstream():
    inference_config = pytest.importorskip("tabpfn.inference_config")
    handed = set().union(
        *tabpfn._RECIPES.values(), *tabpfn._CLASS_RECIPES.values()
    )
    for version in VERSIONS:
        for group in (_group(), _group("none")):
            handed |= set(_settings(version, group, None))
    upstream = {
        f.name for f in dataclasses.fields(inference_config.InferenceConfig)
    }
    assert upstream - handed == set(_NOT_PINNED), "a new field of tabpfn"
    assert not handed - upstream, "a field lazy sets that tabpfn dropped"


def test_each_preprocessor_names_every_upstream_field():
    configs = pytest.importorskip("tabpfn.preprocessing.configs")
    upstream = {f.name for f in dataclasses.fields(configs.PreprocessorConfig)}
    assert set(tabpfn._preprocessor("", "", False, 1, None)) == upstream


@pytest.mark.checkpoint
@pytest.mark.parametrize("version", VERSIONS)
def test_the_pinned_recipes_are_what_the_checkpoints_store(version):
    upstream = pytest.importorskip("tabpfn")
    path = tabpfn.path_for_tabpfn(
        _hub.get_checkpoint("tabpfn", version).download()
    )
    regressor = upstream.TabPFNRegressor(model_path=path, device="cpu")
    stored = _upstream_fields(regressor.get_inference_config())
    recipe = tabpfn._RECIPES[version]
    assert {k: stored[k] for k in recipe} == recipe


def test_concurrent_fits_share_one_network(monkeypatch):
    """Four fits in four threads, all inside upstream's fit at once."""
    recorder = fakes.Recorder()
    cls = fakes.install("tabpfn", monkeypatch, recorder)
    together = threading.Barrier(4, timeout=threads.TIMEOUT)
    fit = fake_tabpfn.Regressor.fit

    def fit_together(self, X, y):
        together.wait()
        return fit(self, X, y)

    monkeypatch.setattr(fake_tabpfn.Regressor, "fit", fit_together)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = X[:, 0]
    fitted = []

    def run():
        fitted.append(
            cls(n_estimators=1, device="cpu", progress=False).fit(X, y)
        )

    assert threads.run(*[run] * 4), "deadlock"
    assert len(fitted) == 4
    assert len(recorder.loads) == 1
    (network,) = fitted[0].regressor_.models_
    assert all(est.regressor_.models_[0] is network for est in fitted)


def test_a_fitted_regressor_names_the_checkpoint_not_the_spec(monkeypatch):
    """A pickle holds a path, as before; a spec class is not stable."""
    recorder = fakes.Recorder()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    est = fakes.install("tabpfn", monkeypatch, recorder)(
        n_estimators=1, device="cpu", progress=False
    ).fit(X, X[:, 0])
    assert len(recorder.loads) == 1  # the fit ran on the shared network
    assert est.regressor_.model_path == tabpfn.path_for_tabpfn(est.checkpoint_)


@pytest.mark.parametrize("kv_cache", [True, False])
def test_no_regressor_argument_is_left_to_upstream(monkeypatch, kv_cache):
    """A default the installed tabpfn picks could change an answer."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    est = fakes.install("tabpfn", monkeypatch)(
        n_estimators=1, kv_cache=kv_cache, device="cpu", progress=False
    ).fit(X, X[:, 0])
    accepted = inspect.signature(fake_tabpfn.Regressor.upstream).parameters
    assert set(est.regressor_.kwargs) == set(accepted)


@pytest.mark.checkpoint
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_bfloat16_autocast_leaves_fit_and_prediction_as_they_are(
    small, device
):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    X, y, X_test = small
    params = {"n_estimators": 2, "random_state": 0, "device": device}
    plain = lazy.LazyModel("tabpfn", **params).fit(X, y)
    with torch.autocast(device, dtype=torch.bfloat16):
        cast = lazy.LazyModel("tabpfn", **params).fit(X, y)
        densities = [m.predict_proba(X_test).mean() for m in (plain, cast)]
    expected = plain.predict_proba(X_test).mean()
    for mean in densities:
        assert mean.dtype == np.float64
        np.testing.assert_array_equal(mean, expected)


def test_an_unpickled_models_regressors_run_on_its_device(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(_device, "resolve_device", lambda device: "cpu")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    est = fakes.install("tabpfn", monkeypatch)(
        n_estimators=2, bag_size=20, device="auto", progress=False
    ).fit(X, X[:, 0])
    # As if fitted on a GPU, under mixed precision.
    est.device_, est.mixed_precision_ = "cuda:7", True
    for regressor in est.handles_:
        regressor.inference_precision = "autocast"
        regressor.to("cuda:7")
    restored = pickle.loads(pickle.dumps(est))
    for regressor in restored.handles_:
        assert regressor.device == "cpu"
        assert regressor.inference_precision is torch.float32
        # Read by to(), so set before it.
        assert regressor.use_autocast_ is False


def test_a_model_fitted_on_a_gpu_unpickles_without_one(monkeypatch):
    """Torch loads a CUDA tensor without CUDA only when mapped elsewhere."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    est = fakes.install("tabpfn", monkeypatch)(
        n_estimators=2, bag_size=20, device="cpu", progress=False
    ).fit(X, X[:, 0])
    expected = est.predict_proba(X)
    # torch tags every tensor as on a GPU, as on the machine that fitted it,
    # and this machine has none.
    gpu = (0, lambda storage: "cuda:0", lambda storage, location: None)
    registry = [gpu, *torch.serialization._package_registry]
    monkeypatch.setattr(torch.serialization, "_package_registry", registry)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    restored = pickle.loads(pickle.dumps(est))
    np.testing.assert_array_equal(restored.predict_proba(X), expected)


def test_a_pickle_leaves_the_network_and_the_live_model_alone(monkeypatch):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    recorder = fakes.Recorder()
    est = fakes.install("tabpfn", monkeypatch, recorder)(
        n_estimators=2, bag_size=20, device="cpu", progress=False
    ).fit(X, X[:, 0])
    expected = est.predict_proba(X)
    network = est.handles_[0].models_[0]
    for regressor in est.handles_:
        regressor.device = "cuda:7"  # As the fake's to() records a GPU.
    restored = pickle.loads(pickle.dumps(est))
    for regressor in est.handles_:
        assert regressor.device == "cuda:7"
        assert regressor.models_ == [network]
        assert regressor.executor_.models == [network]
    np.testing.assert_array_equal(est.predict_proba(X), expected)
    # Not a copy from the pickle: the network the fit shared.
    for regressor in restored.handles_:
        assert regressor.models_ == [network]
        assert regressor.executor_.models == [network]
    assert len(recorder.loads) == 1


def test_a_pickle_of_whole_regressors_loads_with_their_networks(monkeypatch):
    """The format of earlier versions: handles_ a list of regressors."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    est = fakes.install("tabpfn", monkeypatch)(
        n_estimators=1, device="cpu", progress=False
    ).fit(X, X[:, 0])
    expected = est.predict_proba(X)
    state = {**est.__getstate__(), "handles_": est.handles_}
    state["regressor_"] = est.handles_[0]
    restored = object.__new__(type(est))
    restored.__setstate__(pickle.loads(pickle.dumps(state)))
    (regressor,) = restored.handles_
    assert restored.regressor_ is regressor
    # The pickled copy, not the network this process shares.
    assert regressor.models_[0] is not est.handles_[0].models_[0]
    np.testing.assert_array_equal(restored.predict_proba(X), expected)


def test_bucket_masses_returns_float64_borders():
    """float32 borders cannot resolve 0.01 of spread about 1e4."""
    torch = pytest.importorskip("torch")

    znorm = torch.linspace(-3.0, 3.0, 5001)
    regressor = types.SimpleNamespace(
        znorm_space_bardist_=types.SimpleNamespace(borders=znorm),
        y_train_mean_=1e4,
        y_train_std_=0.01,
    )
    output = {
        # What upstream's raw_space_bardist_ holds: the same, in float32.
        "criterion": types.SimpleNamespace(
            borders=(znorm.double() * 0.01 + 1e4).float()
        ),
        "logits": torch.zeros((2, 5000)),
    }
    borders, masses = tabpfn.bucket_masses(output, regressor)
    np.testing.assert_array_equal(borders, tabpfn._bucket_borders(regressor))
    assert np.all(np.diff(borders) > 0)
    assert masses.shape == (2, 5000)
    with pytest.warns(RuntimeWarning, match="zero width"):
        tabpfn.bucket_masses(output)


class _MPSLogits:
    """Logits on an MPS device, which refuses float64 as MPS does."""

    def __init__(self, logits):
        self.logits = logits
        self.device = types.SimpleNamespace(type="mps")

    def detach(self):
        return self

    def double(self):
        raise TypeError("Cannot convert a MPS Tensor to float64 dtype")

    def cpu(self):
        return self.logits


def test_bucket_masses_reads_logits_on_mps():
    """MPS has no float64, so the softmax runs on the CPU."""
    torch = pytest.importorskip("torch")
    logits = torch.randn(2, 4)
    output = {
        "criterion": types.SimpleNamespace(borders=torch.linspace(0.0, 1.0, 5)),
        "logits": _MPSLogits(logits),
    }
    _, masses = tabpfn.bucket_masses(output)
    np.testing.assert_allclose(
        masses, torch.softmax(logits.double(), dim=-1).numpy()
    )


def test_an_fp8_cache_is_refused_on_mps_before_the_checkpoint_loads(
    monkeypatch,
):
    """PyTorch has no float8 on MPS."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    est = fakes.install("tabpfn", monkeypatch)(device="mps", kv_cache="fp8")
    monkeypatch.setattr(_device, "resolve_device", lambda device: "mps")
    monkeypatch.setattr(_hub.Checkpoint, "download", fakes.no_download)
    with pytest.raises(ValueError, match="kv_cache='fp8' needs float8"):
        est.fit(X, X[:, 0])


def _fit(X, y, **params):
    return tabpfn.TabPFNBarDistribution(
        n_estimators=2, device="cpu", progress=False, **params
    ).fit(X, y)


@pytest.fixture
def small():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=150)
    return X[:120], y[:120], X[120:]


@pytest.mark.checkpoint
def test_the_fitted_regressor_ran_the_pinned_recipe(small):
    X, y, _ = small
    est = _fit(X, y, version="v3")
    config = est.regressor_.inference_config_
    recipe = tabpfn._RECIPES["v3"]
    assert {k: _upstream_fields(config)[k] for k in recipe} == recipe
    assert est.regressor_.softmax_temperature_ == 0.9
    assert est.provenance_["softmax_temperature"] == 0.9
    (recorded,) = est.provenance_["inference_config"]
    assert recorded["PREPROCESS_TRANSFORMS"] == recipe["PREPROCESS_TRANSFORMS"]
    json.dumps(est.provenance_)


@pytest.mark.checkpoint
def test_the_fast_checkpoint_runs_on_a_cpu_without_the_warning(
    small, monkeypatch
):
    """TabPFN-3.5-fast is the TabPFN to use without a GPU."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    X, y, X_test = small
    with warnings.catch_warnings():
        warnings.simplefilter("error", lazy.PerformanceWarning)
        model = lazy.LazyModel(
            "tabpfn", version="v3.5-fast", progress=False
        ).fit(X, y)
    est = model.estimator_
    assert est.device_ == "cpu"
    assert (
        est.provenance_["filename"] == "tabpfn-v3.5-fast-20260909.safetensors"
    )
    # The shared defaults, not the checkpoint's own four members.
    assert est.regressor_.n_estimators_ == 8
    assert est.provenance_["softmax_temperature"] == 1.0
    assert est.provenance_["outlier_threshold"] == 12.0
    pdfs = model.predict_proba(X_test, lazy.datasets.DC1_GRID)
    assert pdfs.shape == (len(X_test), lazy.datasets.DC1_GRID.n_bins)
    assert np.all(np.isfinite(pdfs))


@pytest.mark.checkpoint
def test_an_explicit_temperature_reaches_upstream(small):
    X, y, _ = small
    est = _fit(X, y, version="v3.5", softmax_temperature=0.5)
    assert est.regressor_.softmax_temperature_ == 0.5
    assert est.provenance_["softmax_temperature"] == 0.5


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    ("outlier_threshold", "expected"),
    [("auto", 12.0), (None, None), (3.0, 3.0)],
)
def test_the_clip_reaches_upstream(small, outlier_threshold, expected):
    X, y, _ = small
    est = _fit(X, y, version="v3.5", outlier_threshold=outlier_threshold)
    config = est.regressor_.inference_config_
    assert config.get_resolved_outlier_removal_std("regressor") == expected
    assert est.clippers_ == [None], "native, so lazy does not clip as well"
    assert est.provenance_["outlier_threshold"] == expected


def test_no_column_is_taken_for_a_category():
    settings = _settings("v3.5", _group(), None)
    assert settings["MIN_UNIQUE_FOR_NUMERICAL_FEATURES"] == 1


def _with_a_category(n_rows=40, n_categories=3):
    """Two numeric columns around a categorical one, and a target."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=n_rows),
            "kind": pd.Categorical(np.arange(n_rows) % n_categories),
            "b": rng.normal(size=n_rows),
        }
    )
    return frame, frame["a"].to_numpy() + (frame["kind"].cat.codes == 0)


@pytest.mark.parametrize(
    ("transforms", "expected"),
    [
        ("auto", [1]),
        ("none", [1]),
        # Scaffolded with its original: the codes are in both halves.
        ("quantile+original", [1, 4]),
    ],
)
def test_a_categorical_columns_position_reaches_upstream(
    monkeypatch, transforms, expected
):
    X, y = _with_a_category()
    est = fakes.install("tabpfn", monkeypatch)(
        n_estimators=2, transforms=transforms, device="cpu", progress=False
    ).fit(X, y)
    for regressor in est.handles_:
        assert regressor.kwargs["categorical_features_indices"] == expected


def test_a_bagged_member_is_told_where_its_view_holds_the_codes(monkeypatch):
    """A bagged member's columns are permuted by lazy, not by upstream."""
    X, y = _with_a_category()
    est = fakes.install("tabpfn", monkeypatch)(
        n_estimators=2, bag_size=30, device="cpu", progress=False
    ).fit(X, y)
    for group, regressor in zip(est.member_groups_, est.handles_, strict=True):
        (position,) = np.flatnonzero(group.permutation == 1)
        codes = X["kind"].cat.codes.to_numpy(dtype=float)[group.rows]
        np.testing.assert_array_equal(regressor.context_[:, position], codes)
        assert regressor.kwargs["categorical_features_indices"] == [position]


def test_a_numeric_fit_declares_no_column_to_upstream(monkeypatch):
    """None, as before categorical columns, so its outputs do not move."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    est = fakes.install("tabpfn", monkeypatch)(
        n_estimators=1, device="cpu", progress=False
    ).fit(X, X[:, 0])
    assert est.regressor_.kwargs["categorical_features_indices"] is None


@pytest.mark.checkpoint
def test_a_marked_column_reaches_tabpfn_as_a_category():
    """v3.5 takes 40 categories as one, where upstream's default caps 30."""
    modalities = pytest.importorskip("tabpfn.preprocessing.datamodel")
    X, y = _with_a_category(n_rows=120, n_categories=40)
    est = _fit(X, y, version="v3.5")
    config = est.regressor_.inference_config_
    assert config.MAX_UNIQUE_FOR_CATEGORICAL_FEATURES == 1_000_000
    schema = est.regressor_.inferred_feature_schema_
    categorical = modalities.FeatureModality.CATEGORICAL
    assert schema.indices_for(categorical) == [1]


@pytest.mark.checkpoint
@pytest.mark.parametrize("version", ["v2", "v3.5"])
def test_a_three_valued_column_stays_numeric(small, version):
    """Upstream's own rule would encode it: < 4 values in > 100 rows."""
    modalities = pytest.importorskip("tabpfn.preprocessing.datamodel")
    X, y, _ = small
    X = X.copy()
    X[:, 1] = np.arange(len(X)) % 3
    est = _fit(X, y, version=version)
    schema = est.regressor_.inferred_feature_schema_
    categorical = modalities.FeatureModality.CATEGORICAL
    assert schema.indices_for(categorical) == []
    numerical = schema.indices_for(modalities.FeatureModality.NUMERICAL)
    assert len(numerical) == X.shape[1]


@pytest.mark.parametrize(
    ("mixed_precision", "expected"), [(True, "autocast"), (False, "float32")]
)
def test_only_mixed_precision_autocasts(mixed_precision, expected):
    torch = pytest.importorskip("torch")
    est = tabpfn.TabPFNBarDistribution()
    est.mixed_precision_ = mixed_precision
    precision = est._inference_precision()
    assert precision == (
        "autocast" if expected == "autocast" else torch.float32
    )


@pytest.mark.checkpoint
@pytest.mark.parametrize("mixed_precision", [True, False])
def test_the_cpu_runs_in_float32(small, mixed_precision):
    """Upstream would autocast to bfloat16 on a CPU that has it fast."""
    torch = pytest.importorskip("torch")
    X, y, _ = small
    est = _fit(X, y, version="v3", mixed_precision=mixed_precision)
    assert est.regressor_.use_autocast_ is False
    assert est.regressor_.forced_inference_dtype_ is torch.float32
    assert est.provenance_["mixed_precision"] is False
    assert est.provenance_["inference_precision"] == "float32"


@pytest.mark.parametrize(
    ("version", "limit", "encoding"),
    [
        ("v2", 500, "ordinal_very_common_categories_shuffled"),
        ("v2.5", 500, "ordinal_very_common_categories_shuffled"),
        ("v2.6", 680, "ordinal_very_common_categories_shuffled"),
        ("v3", 500, "ordinal_very_common_categories_shuffled"),
        ("v3.5", 768, "ordinal_shuffled"),
        ("v3.5-fast", 768, "ordinal_shuffled"),
    ],
)
def test_an_explicit_recipe_runs_without_the_extras(version, limit, encoding):
    """The named transform, the version's limit and encoding, no extras."""
    settings = _settings(version, _group("none"), None)
    (config,) = settings["PREPROCESS_TRANSFORMS"]
    assert config["name"] == "none"
    assert config["categorical_name"] == encoding
    assert config["global_transformer_name"] is None
    assert config["append_original"] is False
    assert config["max_features_per_estimator"] == limit
    assert settings["FINGERPRINT_FEATURE"] is False
    assert settings["POLYNOMIAL_FEATURES"] == "no"
    assert settings["REGRESSION_Y_PREPROCESS_TRANSFORMS"] == (None,)
    assert settings["OUTLIER_REMOVAL_STD"] is None


@pytest.mark.checkpoint
@pytest.mark.parametrize("outlier_threshold", ["auto", None, 3.0])
def test_an_explicit_recipe_reaches_upstream_bare(small, outlier_threshold):
    X, y, _ = small
    est = _fit(
        X,
        y,
        version="v3.5",
        transforms="none",
        outlier_threshold=outlier_threshold,
    )
    expected = 3.0 if outlier_threshold == 3.0 else None
    for member in est.regressor_.ensemble_configs_:
        assert member.preprocess_config.name == "none"
        assert member.preprocess_config.global_transformer_name is None
        assert member.add_fingerprint_feature is False
        assert member.polynomial_features == "no"
        # The identity: upstream's own standardization of the target alone.
        steps = [name for name, _ in member.target_transform.steps]
        assert steps == ["standardize_target"]
        assert member.outlier_removal_std == expected


@pytest.mark.parametrize(
    ("version", "limit", "encoding"),
    [
        ("v2", 1_000_000, "ordinal_very_common_categories_shuffled"),
        ("v2.5", 500, "ordinal_very_common_categories_shuffled"),
        ("v2.6", 680, "ordinal_very_common_categories_shuffled"),
        ("v3", 200, "ordinal_very_common_categories_shuffled"),
        ("v3.5", 768, "ordinal_shuffled"),
        ("v3.5-fast", 768, "ordinal_shuffled"),
    ],
)
def test_an_explicit_classifier_recipe_uses_classifier_limits_and_encoding(
    version, limit, encoding
):
    """_CLASS_RECIPES merges before explicit transforms override the list."""
    settings = tabpfn._upstream_settings(version, _group("none"), None, 4, True)
    (config,) = settings["PREPROCESS_TRANSFORMS"]
    assert config["name"] == "none"
    assert config["categorical_name"] == encoding
    assert config["global_transformer_name"] is None
    assert config["append_original"] is False
    assert config["max_features_per_estimator"] == limit
    assert settings["FINGERPRINT_FEATURE"] is False
    assert settings["POLYNOMIAL_FEATURES"] == "no"
    assert settings["CLASS_SHIFT_METHOD"] == "shuffle"
    assert settings["MAX_NUMBER_OF_CLASSES"] == (
        160 if version in ("v3", "v3.5", "v3.5-fast") else 10
    )


def test_every_tabpfn_version_confirms_its_native_class_limit():
    assert tabpfn.TabPFNBarDistribution.max_classes == {
        "v2": 10,
        "v2.5": 10,
        "v2.6": 10,
        "v3": 160,
        "v3.5": 160,
        "v3.5-fast": 160,
    }
    assert tabpfn.TabPFNBarDistribution.unconfirmed_classes == frozenset()


def _fake_classifier(version, transforms, subsample_feature_indices=None):
    settings = tabpfn._upstream_settings(
        version, _group(transforms), None, 4, True
    )
    poly = settings.get("POLYNOMIAL_FEATURES", "no")
    configs = [
        types.SimpleNamespace(
            preprocess_config=types.SimpleNamespace(
                name=pre["name"],
                append_original=pre["append_original"],
                global_transformer_name=pre["global_transformer_name"],
            ),
            polynomial_features=poly,
        )
        for pre in settings["PREPROCESS_TRANSFORMS"]
    ]
    handle = types.SimpleNamespace(
        ensemble_configs_=configs,
        ensemble_preprocessor_=types.SimpleNamespace(
            subsample_feature_indices=subsample_feature_indices
        ),
    )
    model = tabpfn.TabPFNBarDistribution(version=version)
    model.task_ = "classification"
    model.handles_ = [handle]
    return model


@pytest.mark.parametrize("version", VERSIONS)
def test_classifier_differentiates_own_recipe_when_unsubsampled_none(version):
    """Differentiable shortcut accepts unsubsampled ``none``."""
    if version in ("v3.5", "v3.5-fast"):
        assert (
            _fake_classifier(version, None)._differentiates_own_recipe() is True
        )
    else:
        assert (
            _fake_classifier(version, None)._differentiates_own_recipe()
            is False
        )
    assert (
        _fake_classifier(version, "none")._differentiates_own_recipe() is True
    )
    assert (
        _fake_classifier(
            version, "none", subsample_feature_indices=[[0, 1]]
        )._differentiates_own_recipe()
        is False
    )


def test_constant_class_group_predicts_pickles_and_allows_diff():
    """A one-class bag bypasses upstream fit/network and round-trips."""
    pytest.importorskip("torch")
    est = tabpfn.TabPFNBarDistribution(version="v2", device="cpu")
    est.task_ = "classification"
    est.n_classes_ = 2
    est.device_ = "cpu"
    est.mixed_precision_ = False
    handle = est._fit_class_group(np.zeros((1, 2)), np.array([1]), None)
    assert handle == tabpfn._ConstantClassGroup(1)
    est.handles_ = [handle]
    logits = est._predict_class_group(handle, np.zeros((3, 2)))
    np.testing.assert_array_equal(
        logits, np.tile(np.array([[-np.inf, 0.0]]), (3, 1))
    )
    assert est._differentiates_own_recipe() is True
    restored = pickle.loads(pickle.dumps(est))
    np.testing.assert_array_equal(
        restored._predict_class_group(restored.handles_[0], np.zeros((3, 2))),
        logits,
    )


def test_only_the_identity_is_left_to_tabpfn():
    """Its other transforms differ from lazy's, so lazy applies its own."""
    assert tabpfn.TabPFNBarDistribution.native_transforms == {
        "none": ("none", False),
        "none+original": ("none", True),
    }


def _preprocessors(n_rows):
    steps = pytest.importorskip(
        "tabpfn.preprocessing.steps.reshape_feature_distribution_step"
    )
    return steps.get_all_reshape_feature_distribution_preprocessors(
        n_rows, random_state=0
    )


def _features(n_rows, *, missing=False):
    rng = np.random.default_rng(0)
    X = np.column_stack(
        [rng.normal(size=n_rows), np.exp(rng.normal(size=n_rows))]
    )
    if missing:
        X[rng.random(n_rows) < 0.1, 0] = np.nan
    return X


def _lazy(name, X):
    spec = _transforms.TransformSpec(name)
    return _transforms.ScaffoldTransform(spec, seed=0).fit(X).transform(X)


def test_tabpfns_identity_is_lazys():
    X = _features(300, missing=True)
    upstream = _preprocessors(300)["none"].fit(X)
    np.testing.assert_array_equal(upstream.transform(X), _lazy("none", X))


@pytest.mark.parametrize(
    ("name", "upstream_name", "missing"),
    [
        ("power", "power", True),
        ("quantile", "quantile_norm", False),
        ("robust", "robust", False),
    ],
)
def test_tabpfns_other_transforms_are_not_lazys(name, upstream_name, missing):
    """Why they are scaffolded: each differs on a small problem already.

    TabPFN's power transform is lazy's (to 1e-15) on complete data, but
    fills a missing value with the column mean, where lazy leaves it to
    the model. Its quantile_uni is lazy's quantile_uniform below 100,000
    rows; above, it caps the quantiles at 20,000.
    """
    X = _features(300, missing=missing)
    theirs = _preprocessors(300)[upstream_name].fit(X).transform(X)
    ours = _lazy(name, X)
    assert not np.allclose(theirs, ours, equal_nan=True)


# -- the differentiable forward pass -----------------------------------------


def _density_and_reference(model, X, y, X_test, y_test):
    """The differentiable log-density at ``y_test``, and predict's density."""
    torch = pytest.importorskip("torch")
    query = torch.tensor(X_test, dtype=torch.float32, requires_grad=True)
    context = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    log_density = model._differentiable_density(query, context, y).log_prob(
        y_test
    )
    reference = np.diag(model.predict_distribution(X_test).pdf(y_test))
    return log_density, reference, query, context


@pytest.mark.checkpoint
def test_a_pass_of_one_member_is_that_member_of_the_whole_on_the_checkpoint():
    # Upstream seeds each member's preprocessing by its place among the
    # members, so a pass that handed upstream one member would run the
    # first member's preprocessing whichever member it named.
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 4))
    y = X[:, 0] + np.sin(X[:, 1]) + 0.1 * rng.normal(size=150)
    model = lazy.TabPFNBarDistribution(
        n_estimators=4,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:120], y[:120])
    args = (torch.tensor(X[120:]), torch.tensor(X[:120]), y[:120])
    singles = np.array(
        [
            model._differentiable_density(*args, members=[m])
            .log_prob(y[120:])
            .detach()
            .numpy()
            for m in range(4)
        ]
    )
    whole = model._differentiable_density(*args).log_prob(y[120:])
    assert not np.allclose(singles[0], singles[1])
    # Upstream runs the members of a pass together, so the network rounds
    # them in float32 otherwise than one at a time.
    np.testing.assert_allclose(
        np.logaddexp.reduce(singles, axis=0) - np.log(4),
        whole.detach().numpy(),
        rtol=0,
        atol=1e-4,
    )


@pytest.mark.parametrize(
    "params",
    [{}, {"bag_size": 30, "n_estimators": 3}, {"max_features": 2}],
)
def test_the_differentiable_pass_matches_predict_and_has_gradients(
    monkeypatch, params
):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3))
    y = X[:, 0] + 0.1 * rng.normal(size=40)
    model = fakes.install("tabpfn", monkeypatch)(
        **{"n_estimators": 2, "device": "cpu", "progress": False, **params},
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X, y)
    X_test, y_test = X[:5] + 0.1, y[:5]
    log_density, reference, query, context = _density_and_reference(
        model, X, y, X_test, y_test
    )
    # The fake's logits are float32 on both paths.
    np.testing.assert_allclose(
        log_density.exp().detach().numpy(), reference, rtol=1e-5
    )
    log_density.sum().backward()
    assert query.grad.abs().sum() > 0 and context.grad.abs().sum() > 0


def test_an_older_recipe_has_no_differentiable_pass(monkeypatch):
    torch = pytest.importorskip("torch")
    X = np.random.default_rng(2).normal(size=(30, 2))
    model = fakes.install("tabpfn", monkeypatch)(
        version="v3", n_estimators=2, device="cpu", progress=False
    ).fit(X, X[:, 0])
    tensor = torch.tensor(X, dtype=torch.float32)
    with pytest.raises(ValueError, match=r"transforms=\('none',\)"):
        model._differentiable_density(tensor, tensor, X[:, 0])


def test_a_constant_bag_or_an_infinite_value_is_refused(monkeypatch):
    torch = pytest.importorskip("torch")
    X = np.random.default_rng(3).normal(size=(30, 2))
    y = np.where(np.arange(30) < 15, 1.0, X[:, 0])
    model = fakes.install("tabpfn", monkeypatch)(
        n_estimators=8,
        bag_size=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X, y)
    tensor = torch.tensor(X, dtype=torch.float32)
    with pytest.raises(ValueError, match="constant in any bag"):
        model._differentiable_density(tensor, tensor, y)
    tensor[0, 0] = float("inf")
    with pytest.raises(ValueError, match="X must have no inf"):
        model._differentiable_density(tensor[1:], tensor, y)


def test_the_differentiable_pass_reads_missing_values_as_predict(
    monkeypatch,
):
    rng = np.random.default_rng(5)
    X = fakes.with_gaps(rng, rng.normal(size=(50, 3)))
    y = np.nan_to_num(X[:, 0]) + 0.1 * rng.normal(size=50)
    model = fakes.install("tabpfn", monkeypatch)(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    ).fit(X[:40], y[:40])
    log_density, reference, query, context = _density_and_reference(
        model, X[:40], y[:40], X[40:], y[40:]
    )
    np.testing.assert_allclose(
        log_density.exp().detach().numpy(), reference, rtol=1e-5
    )
    log_density.sum().backward()
    fakes.assert_no_gradient_in_gaps(query.grad, X[40:])
    assert context.grad.isfinite().all()


@pytest.mark.parametrize("gaps", [False, True])
def test_the_z_normalization_skips_missing_values_with_no_nan_gradient(gaps):
    torch = pytest.importorskip("torch")
    steps = pytest.importorskip(
        "tabpfn.preprocessing.steps.differentiable_z_norm_step"
    )
    tabpfn._install_observed_znorm()
    rng = np.random.default_rng(6)
    X = rng.normal(size=(30, 3))
    if gaps:
        X = fakes.with_gaps(rng, X)
    step = steps.DifferentiableZNormStep()
    context = torch.tensor(X, requires_grad=True)
    step._fit(context, None)
    out, *_ = step._transform(context)
    np.testing.assert_allclose(
        step.means.detach().numpy()[0], np.nanmean(X, axis=0), rtol=1e-12
    )
    np.testing.assert_allclose(
        step.stds.detach().numpy()[0],
        np.nanstd(X, axis=0, ddof=1),
        rtol=1e-12,
    )
    expected = (X - np.nanmean(X, axis=0)) / np.nanstd(X, axis=0, ddof=1)
    np.testing.assert_allclose(out.detach().numpy(), expected, rtol=1e-12)
    torch.nansum(out).backward()
    assert context.grad.isfinite().all()
    assert (context.grad.numpy()[np.isnan(X)] == 0).all()


def test_a_column_with_one_present_value_has_a_spread_of_one():
    torch = pytest.importorskip("torch")
    steps = pytest.importorskip(
        "tabpfn.preprocessing.steps.differentiable_z_norm_step"
    )
    tabpfn._install_observed_znorm()
    X = np.random.default_rng(6).normal(size=(30, 2))
    X[1:, 1] = np.nan
    step = steps.DifferentiableZNormStep()
    context = torch.tensor(X, requires_grad=True)
    step._fit(context, None)
    out, *_ = step._transform(context)
    assert step.stds[0, 1] == 1 and out[0, 1] == 0
    torch.nansum(out[:, 1] + X[0, 1] * out[:, 0]).backward()
    assert context.grad.isfinite().all()


@pytest.mark.checkpoint
@pytest.mark.parametrize("version", ["v2.5", "v3", "v3.5"])
def test_the_differentiable_pass_reads_missing_values_on_the_checkpoint(
    small, version
):
    X, y, X_test = small
    rng = np.random.default_rng(7)
    X, X_test = fakes.with_gaps(rng, X), fakes.with_gaps(rng, X_test)
    model = _fit(
        X, y, transforms=("none",), outlier_threshold=None, version=version
    )
    y_test = np.nan_to_num(X_test[:, 0])
    log_density, reference, query, _ = _density_and_reference(
        model, X, y, X_test, y_test
    )
    # Upstream's two paths differ by float32 rounding of the network.
    np.testing.assert_allclose(
        log_density.exp().detach().numpy(), reference, rtol=1e-4
    )
    log_density.sum().backward()
    fakes.assert_no_gradient_in_gaps(query.grad, X_test)


@pytest.mark.checkpoint
@pytest.mark.parametrize("offset", [0.0, 1e4])
def test_the_differentiable_pass_matches_predict_on_the_checkpoint(
    small, offset
):
    """A small spread about a large offset, which float32 cannot resolve."""
    X, y, X_test = small
    scale = 0.01 if offset else 1.0
    y = offset + scale * y
    model = _fit(X, y, transforms=("none",), outlier_threshold=None)
    y_test = offset + scale * X_test[:, 0]
    log_density, reference, query, _ = _density_and_reference(
        model, X, y, X_test, y_test
    )
    # Upstream's two paths differ by float32 rounding of the network.
    np.testing.assert_allclose(
        log_density.exp().detach().numpy(), reference, rtol=1e-4
    )
    log_density.sum().backward()
    assert query.grad.isfinite().all()


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    ("version", "params"),
    [
        ("v3.5", {}),
        ("v3.5-fast", {}),
        ("v3", {"transforms": ("none",), "outlier_threshold": 3.0}),
        ("v2.5", {"transforms": ("none",), "outlier_threshold": 3.0}),
    ],
)
def test_the_default_recipe_runs_on_the_graph_as_predict_runs_it(
    small, version, params
):
    """Its fingerprint, its soft clip and its members' target transforms."""
    X, y, X_test = small
    rng = np.random.default_rng(8)
    X, X_test = fakes.with_gaps(rng, X), fakes.with_gaps(rng, X_test)
    X[3, 0] = 1e3 * np.nanstd(X[:, 0])  # Bent by the soft clip.
    model = _fit(X, y, version=version, **params)
    y_test = np.nan_to_num(X_test[:, 0])
    log_density, reference, query, _ = _density_and_reference(
        model, X, y, X_test, y_test
    )
    # Upstream's two paths differ by float32 rounding of the network.
    np.testing.assert_allclose(
        log_density.exp().detach().numpy(), reference, rtol=1e-4
    )
    log_density.sum().backward()
    fakes.assert_no_gradient_in_gaps(query.grad, X_test)


def test_a_bucket_left_empty_by_the_translation_has_no_nan_gradient():
    torch = pytest.importorskip("torch")
    regressor = pytest.importorskip("tabpfn.regressor")
    shared = torch.linspace(-3.0, 3.0, 61)
    # A narrower grid leaves the shared buckets beyond it nearly empty, and
    # float32 rounds some of them to exactly 0.
    own = torch.linspace(-0.5, 0.5, 61).numpy()
    logits = torch.randn(4, 60, generator=torch.Generator().manual_seed(0))
    logits.requires_grad_()
    masses = regressor.translate_probs_across_borders(
        logits, frm=torch.as_tensor(own), to=shared
    )
    assert (masses == 0).any()
    log_masses = tabpfn._shared_log_masses(
        types.SimpleNamespace(regressor=regressor), logits, own, shared
    )
    # Equal but for float32's rounding of exp(log(m)), and the smallest
    # normal float in place of 0.
    np.testing.assert_allclose(
        log_masses.exp().detach().numpy(),
        masses.detach().numpy(),
        rtol=1e-5,
        atol=2e-38,
    )
    log_masses.logsumexp(-1).sum().backward()
    assert logits.grad.isfinite().all()


def test_the_soft_clip_bounds_are_upstreams_with_a_gradient():
    torch = pytest.importorskip("torch")
    clip = pytest.importorskip(
        "tabpfn.preprocessing.torch.torch_soft_clip_outliers"
    )
    rng = np.random.default_rng(9)
    X = rng.normal(size=(200, 4)) * [1.0, 10.0, 100.0, 0.1]
    X[3, 2] = 4e3  # Out of the first pass's bounds, so out of the second's.
    X[::9, 1] = np.nan
    X[:, 3] = 2.5  # Constant: upstream's own fit gives it a NaN gradient.
    context = torch.tensor(X, requires_grad=True)
    bounds = dict(
        zip(
            ("lower", "upper"),
            _differentiable.soft_clip_bounds(context, 3.0),
            strict=True,
        )
    )
    expected = clip.TorchSoftClipOutliers(3.0).fit(context.detach())
    for key in ("lower", "upper"):
        np.testing.assert_allclose(
            bounds[key].detach().numpy(), expected[key].numpy(), rtol=1e-14
        )
    weights = torch.tensor(rng.normal(size=(2, 4)))

    def total(x):
        found = _differentiable.soft_clip_bounds(x, 3.0)
        return (torch.stack(found) * weights).sum()

    total(context).backward()
    assert (context.grad[::9, 1] == 0).all()
    assert context.grad.isfinite().all()
    # Not the constant column: a step makes its cell an outlier of the
    # first pass, which the second drops, so the bounds jump there.
    for row, column in [(0, 0), (5, 1), (3, 2), (11, 2)]:
        step = torch.zeros_like(context)
        step[row, column] = 1e-6
        with torch.no_grad():
            difference = total(context + step) - total(context - step)
        assert context.grad[row, column].item() == pytest.approx(
            difference.item() / 2e-6, abs=1e-7
        )


def _upstream_ranks(values, context, n_points):
    """Upstream's ranks of query values in one column, exact and smoothed.

    Both run upstream's own ``_in_context_ecdf`` on the context rows then
    the queries, as its network does; the smoothed one inside lazy's
    smoothing, with the ``n_points`` given.
    """
    torch = pytest.importorskip("torch")
    architecture = pytest.importorskip("tabpfn.architectures.tabpfn_v3_5")
    cells = torch.tensor(np.concatenate([context, values]), dtype=torch.float32)
    cells = cells[None, :, None]
    ecdf = architecture._build_ecdf_context(cells, len(context), 8192)
    rows = slice(len(context), None)
    exact = architecture._in_context_ecdf(cells, ecdf)[0, rows, 0]
    with tabpfn._soft_query_ranks((len(context), len(values), n_points)):
        soft = architecture._in_context_ecdf(cells, ecdf)[0, rows, 0]
    return exact.numpy(), soft.numpy()


def test_soft_ranks_are_continuous_across_the_contexts_tied_extremes():
    # Three rows tie at the minimum and four at the maximum.
    context = np.array([0.0, 0, 0, 1, 2, 3, 4, 4, 4, 4])
    values = np.arange(-2.0, 6.0, 0.001) + 0.0005
    # 5 distinct values a gap of 1 apart: h = 1/2 at one step.
    exact, soft = _upstream_ranks(values, context, 1)
    # The steepest slope is (3 phi(0) / h) / 10 rows, below 0.25 a unit.
    assert np.abs(np.diff(soft)).max() < 0.001
    # Far beyond both extremes the smoothed rank is upstream's own.
    far = (values < -1.5) | (values > 5.5)
    np.testing.assert_allclose(soft[far], exact[far], atol=1e-6)
    # As h goes to 0, it is upstream's everywhere, the extremes included:
    # paths that stay put over 10**6 points have h = 5 / (2 (10**6 - 1)).
    values = np.array([-1.0, 0.0, 0.5, 2.5, 4.0, 5.0])
    exact, soft = _upstream_ranks(np.tile(values, 10**6), context, 10**6)
    np.testing.assert_allclose(soft, exact, atol=1e-5)


def test_queries_ranked_against_a_cache_get_the_whole_passs_soft_ranks():
    torch = pytest.importorskip("torch")
    architecture = pytest.importorskip("tabpfn.architectures.tabpfn_v3_5")
    rng = np.random.default_rng(0)
    context = np.round(rng.normal(size=50), 1)
    # Three paths of 4 points, point by point, as explain lays them out.
    values = np.linspace(-2, 2, 4)[:, None] * rng.normal(size=3) + 0.3
    values = values.ravel()
    whole = torch.tensor(np.concatenate([context, values]), dtype=torch.float32)
    whole = whole[None, :, None]
    ecdf = architecture._build_ecdf_context(whole, len(context), 8192)
    queries = slice(len(context), None)
    exact = architecture._in_context_ecdf(whole, ecdf)[0, queries]
    with tabpfn._soft_query_ranks((len(context), len(values), 4)):
        expected = architecture._in_context_ecdf(whole, ecdf)[0, queries]
        # Against a cache, upstream ranks the query rows alone.
        alone = architecture._in_context_ecdf(whole[:, queries], ecdf)[0]
    torch.testing.assert_close(alone, expected, rtol=0, atol=0)
    assert not torch.equal(expected, exact)


class _CachingNetwork:
    """Upstream's cache, in small: a query row reads the context's mean."""

    builds = 0

    def forward(
        self,
        x,
        y,
        *,
        kv_cache=None,
        return_kv_cache=False,
        x_is_test_only=False,
    ):
        if kv_cache is not None:
            assert x_is_test_only
            return x * kv_cache
        type(self).builds += 1
        mean = x[: y.shape[0]].mean(0)
        out = x[y.shape[0] :] * mean
        return (out, mean) if return_kv_cache else out


class _PlainNetwork:
    """A network without upstream's cache."""

    def forward(self, x, y):
        return x[y.shape[0] :]


def test_a_cached_context_gives_the_queries_and_gradients_of_a_whole_pass():
    torch = pytest.importorskip("torch")
    network, plain, y = _CachingNetwork(), _PlainNetwork(), torch.zeros(4)
    x = torch.cat([torch.randn(4, 2, 3), torch.randn(7, 2, 3)])
    x.requires_grad_()
    whole = network.forward(x, y)
    (expected,) = torch.autograd.grad(whole.sum(), x)
    # Chunks of 3 queries, each read against the one cache.
    with tabpfn._cached_context([network, plain], 3):
        builds = _CachingNetwork.builds
        cached = network.forward(x, y)
        assert _CachingNetwork.builds == builds + 1
        (gradient,) = torch.autograd.grad(cached.sum(), x)
        torch.testing.assert_close(plain.forward(x, y), x[4:])
    torch.testing.assert_close(cached, whole)
    # The context is a constant of the cached pass: no gradient reaches it.
    torch.testing.assert_close(gradient[4:], expected[4:])
    assert not gradient[:4].any()
    # Outside the block, or without a chunk, the network runs whole.
    for block in (contextlib.nullcontext(), tabpfn._cached_context([], None)):
        with block:
            builds = _CachingNetwork.builds
            network.forward(x, y)
            assert _CachingNetwork.builds == builds + 1


@pytest.mark.checkpoint
# Smoothed: the 40 queries are 5 paths of 8 points.
@pytest.mark.parametrize("n_points", [None, 8], ids=["exact", "smoothed"])
def test_tabpfn_with_a_constant_context_gives_the_densities_of_a_whole_pass(
    n_points,
):
    torch = pytest.importorskip("torch")
    from lazy.models import _differentiable  # noqa: PLC0415 - one test.

    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 5))
    y = X[:, 0] - 0.5 * X[:, 1] ** 2 + 0.1 * rng.normal(size=240)
    model = lazy.LazyModel(
        "tabpfn",
        version="v3.5-fast",
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
        # Three chunks of the 40 queries against one cache when exact; one
        # when smoothed, since a bandwidth reads its whole path.
        chunk_size=16,
    ).fit(X[:200], y[:200])
    backend = _differentiable.backend(model, "test")
    context = torch.tensor(X[:200], dtype=torch.float32)
    results = []
    for constant in (False, True):
        query = torch.tensor(X[200:], dtype=torch.float32, requires_grad=True)
        block = (
            _differentiable.constant_context()
            if constant
            else contextlib.nullcontext()
        )
        # Smoothed ranks read the context through the cache's edges.
        with (
            torch.enable_grad(),
            _differentiable.smoothed_ranks(n_points),
            block,
        ):
            density = backend._differentiable_density(
                query, context, y[:200], context_moves=True
            )
            log_prob = density.log_prob(y[200:])
            (gradient,) = torch.autograd.grad(log_prob.sum(), query)
        results.append((log_prob.detach(), gradient))
    # Float32 attention in another order: about 1e-5 apart.
    torch.testing.assert_close(*(r[0] for r in results), rtol=0, atol=1e-4)
    torch.testing.assert_close(*(r[1] for r in results), rtol=1e-3, atol=1e-4)
