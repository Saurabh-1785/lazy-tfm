# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Upstream classifier parity tests: lazy answers as upstream's own.

lazy runs each upstream classifier at its own recipe; here its
``predict_proba`` is checked against upstream's classifiers (TabPFN, TabICL,
TabFM, Causilo, Kumo Tabular, and LimiX-2) with the same members, seed and
rows. Most tests run upstream's code on a small seeded random network of the
release's architecture, which needs the package and torch (plus LimiX's source
tree for LimiX) but no download; those marked ``checkpoint`` load the pinned
weights, on the CPU, and run only with ``LAZY_RUN_CHECKPOINT_TESTS=1``.
"""

import collections
import dataclasses
import functools
import importlib
import inspect
import json
import pickle
import sys

import limix_skip
import numpy as np
import pytest
import tiny_classifiers

import lazy
from lazy import _warnings
from lazy import testing
from lazy.models import _differentiable
from lazy.models import _hub
from lazy.models import _limix_source
from lazy.models import _limix_stream
from lazy.models import _members
from lazy.models import _transforms
from lazy.models import _weights
from lazy.models import causilo
from lazy.models import kumo
from lazy.models import limix
from lazy.models import tabfm
from lazy.models import tabicl
from lazy.models import tabpfn

# Upstream averages and normalizes in float32, lazy in float64.
FLOAT32_ATOL = 1e-6


def _classes(n_rows, n_classes, seed=0):
    """Features, and classes set by them, all present; shape (n_rows, 4)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_rows, 4))
    score = X[:, 0] + 0.5 * X[:, 1]
    edges = np.quantile(score, np.linspace(0, 1, n_classes + 1)[1:-1])
    labels = np.array([f"k{c:02d}" for c in np.digitize(score, edges)])
    return X, labels


# -- TabICL ----------------------------------------------------------------


@pytest.fixture
def tabicl_network(monkeypatch, tmp_path):
    """A seeded random TabICL classifier, saved as the pinned checkpoint."""
    return tiny_classifiers.install_tabicl(monkeypatch, tmp_path)


def _upstream_tabicl(model, path):
    """Upstream's classifier at lazy's settings, on its own copy of ``path``.

    Args:
        model: A fitted ``TabICLQuantile`` of one regressor.
        path: The checkpoint.

    Returns:
        An unfitted ``tabicl.TabICLClassifier``.
    """
    upstream = pytest.importorskip("tabicl")
    return upstream.TabICLClassifier(
        **{
            **model.regressor_.get_params(),
            "model_path": str(path),
            # Upstream's uncached path, against lazy's cache or not.
            "kv_cache": False,
        }
    )


@pytest.mark.parametrize(
    ("n_classes", "kv_cache", "feature_shuffle", "class_shuffle"),
    [
        (3, True, True, True),
        (3, False, True, True),
        (4, "repr", False, True),
        (3, False, True, False),
        (13, True, True, True),
    ],
    ids=["cached", "uncached", "repr-no-feature-shuffle", "no-shift", "13"],
)
def test_tabicl_classifies_as_upstreams_classifier_with_its_members(
    tabicl_network, n_classes, kv_cache, feature_shuffle, class_shuffle
):
    X, labels = _classes(160, n_classes)
    model = lazy.TabICLQuantile(
        n_estimators=4,
        kv_cache=kv_cache,
        feature_shuffle=feature_shuffle,
        class_shuffle=class_shuffle,
        device="cpu",
        progress=False,
        random_state=5,
    ).fit(X[:120], labels[:120])
    upstream = _upstream_tabicl(model, tabicl_network)
    upstream.fit(X[:120], np.searchsorted(model.classes_, labels[:120]))
    np.testing.assert_allclose(
        model.predict_proba(X[120:]),
        upstream.predict_proba(X[120:]),
        rtol=0,
        atol=FLOAT32_ATOL,
    )
    assert model.task_ == "classification"
    assert model.regressor_.class_shuffle_method == (
        "shift" if class_shuffle else "none"
    )
    recorded = model.provenance_["tabicl"]
    assert recorded["softmax_temperature"] == 0.9
    assert recorded["hierarchical"] is (n_classes > 10)
    # Upstream's hierarchy refuses a key/value cache.
    assert model.provenance_["kv_cache"] == (
        kv_cache if n_classes <= 10 else False
    )


def test_a_tabicl_temperature_divides_the_classifiers_logits(tabicl_network):
    X, labels = _classes(120, 3)
    model = lazy.TabICLQuantile(
        n_estimators=2, softmax_temperature=0.5, device="cpu", progress=False
    ).fit(X[:90], labels[:90])
    upstream = _upstream_tabicl(model, tabicl_network)
    assert upstream.softmax_temperature == 0.5
    upstream.fit(X[:90], np.searchsorted(model.classes_, labels[:90]))
    np.testing.assert_allclose(
        model.predict_proba(X[90:]),
        upstream.predict_proba(X[90:]),
        rtol=0,
        atol=FLOAT32_ATOL,
    )


def test_a_tabicl_regression_still_refuses_a_temperature(tabicl_network):
    X, _ = _classes(60, 3)
    with pytest.raises(ValueError, match="softmax_temperature must be 'auto'"):
        lazy.TabICLQuantile(softmax_temperature=0.5, device="cpu").fit(
            X, X[:, 0]
        )


def test_a_tabicl_classifier_without_column_shuffles_keeps_its_class_shifts(
    tabicl_network,
):
    """One column order, three shifts: four distinct members, one classifier.

    Without class shifts, members of one norm method would be one member,
    which lazy runs once and weights.
    """
    X, labels = _classes(90, 3)
    model = lazy.TabICLQuantile(
        n_estimators=4, feature_shuffle=False, device="cpu", progress=False
    ).fit(X, labels)
    (group,) = model.provenance_["tabicl"]["groups"]
    (regressor,) = group["regressors"]
    assert regressor["members"] == {"none": 2, "power": 2}


def test_tabicls_class_shifts_follow_its_members_in_lazys_order():
    """Upstream undoes the shifts in their own dict's order, not the members'.

    lazy reorders the members by norm method, so the shifts must follow.
    """
    preprocessing = pytest.importorskip("tabicl._sklearn.preprocessing")
    X, labels = _classes(60, 3)
    generator = preprocessing.EnsembleGenerator(
        classification=True,
        n_estimators=6,
        norm_methods=["none", "power"],
        feat_shuffle_method="latin",
        class_shuffle_method="shift",
        outlier_threshold=4.0,
        random_state=0,
    ).fit(X, np.searchsorted(np.unique(labels), labels))
    for name in ("ensemble_configs_", "class_shuffles_"):
        found = getattr(generator, name)
        setattr(
            generator, name, collections.OrderedDict(reversed(found.items()))
        )
    tabicl._order_generator(generator, ["none", "power"])
    assert list(generator.class_shuffles_) == ["none", "power"]
    for method, members in generator.ensemble_configs_.items():
        assert [shift for _, shift in members] == generator.class_shuffles_[
            method
        ]


def test_no_tabicl_classifier_argument_is_left_to_upstream(
    tabicl_network, monkeypatch
):
    upstream = pytest.importorskip("tabicl")
    init = upstream.TabICLClassifier.__init__
    handed = []

    # Wrapped, so that scikit-learn still reads upstream's parameters.
    @functools.wraps(init)
    def record(self, **kwargs):
        handed.append(set(kwargs))
        init(self, **kwargs)

    monkeypatch.setattr(upstream.TabICLClassifier, "__init__", record)
    X, labels = _classes(60, 3)
    model = lazy.TabICLQuantile(
        n_estimators=2, device="cpu", progress=False
    ).fit(X, labels)
    assert isinstance(model.regressor_, upstream.TabICLClassifier)
    accepted = set(inspect.signature(init).parameters) - {"self"}
    assert handed == [accepted]


def test_a_pickled_tabicl_classifier_answers_bit_for_bit(tabicl_network):
    import pickle  # noqa: PLC0415 - only here.

    X, labels = _classes(120, 3)
    model = lazy.TabICLQuantile(
        n_estimators=4, bag_size=60, device="cpu", progress=False
    ).fit(X[:90], labels[:90])
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        restored.predict_proba(X[90:]), model.predict_proba(X[90:])
    )


# -- TabPFN ----------------------------------------------------------------


@pytest.fixture
def tabpfn_network(monkeypatch, tmp_path):
    """A seeded random TabPFN v3.5 network, served as the pinned one."""
    return tiny_classifiers.install_tabpfn(monkeypatch, tmp_path)


def _upstream_tabpfn(model):
    """Upstream's classifier at lazy's settings, on lazy's network.

    Args:
        model: A fitted ``TabPFNBarDistribution`` of one group.

    Returns:
        An unfitted ``tabpfn.TabPFNClassifier``.
    """
    upstream = pytest.importorskip("tabpfn")
    return upstream.TabPFNClassifier(
        **{
            **model.regressor_.get_params(),
            "model_path": model._model_specs(upstream),
        }
    )


@pytest.mark.parametrize(
    ("kv_cache", "class_shuffle", "n_classes"),
    [(True, True, 3), (False, True, 4), (True, False, 3), (True, True, 12)],
    ids=["cached", "uncached", "no-permutation", "12"],
)
def test_tabpfn_classifies_as_upstreams_classifier_with_its_members(
    tabpfn_network, kv_cache, class_shuffle, n_classes
):
    X, labels = _classes(160, n_classes)
    model = lazy.TabPFNBarDistribution(
        n_estimators=4,
        kv_cache=kv_cache,
        class_shuffle=class_shuffle,
        device="cpu",
        progress=False,
        random_state=5,
    ).fit(X[:120], labels[:120])
    upstream = _upstream_tabpfn(model)
    assert upstream.average_before_softmax is False
    assert upstream.balance_probabilities is False
    upstream.fit(X[:120], np.searchsorted(model.classes_, labels[:120]))
    np.testing.assert_allclose(
        model.predict_proba(X[120:]),
        upstream.predict_proba(X[120:]),
        rtol=0,
        atol=FLOAT32_ATOL,
    )
    config = model.regressor_.inference_config_
    assert config.CLASS_SHIFT_METHOD == ("shuffle" if class_shuffle else None)
    (recorded,) = model.provenance_["inference_config"]
    assert recorded["CLASS_SHIFT_METHOD"] == config.CLASS_SHIFT_METHOD
    assert recorded["MAX_NUMBER_OF_CLASSES"] == 160


def test_a_pickled_tabpfn_classifier_answers_bit_for_bit(tabpfn_network):
    import pickle  # noqa: PLC0415 - only here.

    X, labels = _classes(120, 3)
    model = lazy.TabPFNBarDistribution(
        n_estimators=2, bag_size=60, device="cpu", progress=False
    ).fit(X[:90], labels[:90])
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        restored.predict_proba(X[90:]), model.predict_proba(X[90:])
    )


def test_no_tabpfn_classifier_argument_is_left_to_upstream(tabpfn_network):
    upstream = pytest.importorskip("tabpfn")
    X, labels = _classes(60, 3)
    model = lazy.TabPFNBarDistribution(
        n_estimators=1, device="cpu", progress=False
    ).fit(X, labels)
    assert isinstance(model.regressor_, upstream.TabPFNClassifier)
    accepted = set(
        inspect.signature(upstream.TabPFNClassifier.__init__).parameters
    ) - {"self"}
    handed = set(model._upstream_arguments(upstream, model.member_groups_[0]))
    assert handed | {"balance_probabilities"} == accepted


def _bagged_groups(n_estimators):
    """One group per member, each bagged, as lazy plans a bagged ensemble."""
    return _members.plan(
        n_estimators=n_estimators,
        transforms=_transforms.parse("auto"),
        native_transforms=tabpfn.TabPFNBarDistribution.native_transforms,
        feature_shuffle=True,
        bag_rows=10,
        n_rows=40,
        n_features=2,
        random_state=0,
        supports_native_bagging=False,
    )


def test_a_bagged_classifier_member_gets_upstreams_preprocessor():
    """A classifier shares its preprocessors in blocks, with no target ones.

    Checked on every version with two classifier preprocessors against
    upstream's own assignment.
    """
    ensemble = pytest.importorskip("tabpfn.preprocessing.ensemble")
    configs = pytest.importorskip("tabpfn.preprocessing.configs")
    for version in ("v2", "v2.5", "v2.6", "v3"):
        preprocessors = tabpfn._CLASS_RECIPES[version]["PREPROCESS_TRANSFORMS"]
        upstream = ensemble.generate_classification_ensemble_configs(
            num_estimators=6,
            add_fingerprint_feature=True,
            polynomial_features="no",
            feature_shift_decoder="shuffle",
            preprocessor_configs=[
                configs.PreprocessorConfig(**fields) for fields in preprocessors
            ],
            class_shift_method="shuffle",
            n_classes=3,
            random_state=0,
            num_models=1,
            outlier_removal_std=None,
        )
        expected = [dataclasses.asdict(c.preprocess_config) for c in upstream]
        found = [
            tabpfn._upstream_settings(version, group, None, 6, True)[
                "PREPROCESS_TRANSFORMS"
            ][0]
            for group in _bagged_groups(6)
        ]
        assert found == expected
    # A regressor pairs them with its target transforms instead.
    reg_preprocessors = tabpfn._RECIPES["v3"]["PREPROCESS_TRANSFORMS"]
    reg_slots = [
        tabpfn._upstream_settings("v3", group, None, 6)[
            "PREPROCESS_TRANSFORMS"
        ][0]
        for group in _bagged_groups(6)
    ]
    assert reg_slots != [
        tabpfn._upstream_settings("v3", group, None, 6, True)[
            "PREPROCESS_TRANSFORMS"
        ][0]
        for group in _bagged_groups(6)
    ]
    assert set(map(json.dumps, reg_slots)) == {
        json.dumps(p) for p in reg_preprocessors
    }


def test_a_classifiers_settings_are_the_recipe_and_its_class_fields():
    unbagged = _members.plan(
        n_estimators=1,
        transforms=_transforms.parse("auto"),
        native_transforms=tabpfn.TabPFNBarDistribution.native_transforms,
        feature_shuffle=True,
        bag_rows=40,
        n_rows=40,
        n_features=2,
        random_state=0,
        supports_native_bagging=False,
    )[0]
    regression = tabpfn._upstream_settings("v3.5", unbagged, 12.0, 1)
    on = tabpfn._upstream_settings("v3.5", unbagged, 12.0, 1, True)
    off = tabpfn._upstream_settings("v3.5", unbagged, 12.0, 1, False)
    assert on == {**regression, **tabpfn._CLASS_RECIPES["v3.5"]}
    assert off == {**on, "CLASS_SHIFT_METHOD": None}
    (bagged, *_) = _bagged_groups(1)
    for version in ("v2", "v2.5", "v2.6", "v3"):
        clf_on = tabpfn._upstream_settings(version, unbagged, None, 1, True)
        clf_off = tabpfn._upstream_settings(version, unbagged, None, 1, False)
        assert clf_on["CLASS_SHIFT_METHOD"] == "shuffle"
        assert clf_off == {**clf_on, "CLASS_SHIFT_METHOD": None}
        for key, value in tabpfn._CLASS_RECIPES[version].items():
            if key != "OUTLIER_REMOVAL_STD":
                assert clf_on[key] == value
        bag_on = tabpfn._upstream_settings(version, bagged, None, 1, True)
        assert bag_on["PREPROCESS_TRANSFORMS"] == (
            tabpfn._CLASS_RECIPES[version]["PREPROCESS_TRANSFORMS"][0],
        )


# -- the pinned weights ----------------------------------------------------


@pytest.mark.checkpoint
@pytest.mark.parametrize("n_classes", [4, 13])
def test_tabicl_classifies_as_upstream_on_the_pinned_weights(n_classes):
    pytest.importorskip("tabicl")
    X, labels = _classes(300, n_classes)
    model = lazy.TabICLQuantile(
        n_estimators=4, device="cpu", progress=False
    ).fit(X[:260], labels[:260])
    path = _hub.get_checkpoint("tabicl", "v2:classifier").download()
    upstream = _upstream_tabicl(model, path)
    upstream.fit(X[:260], np.searchsorted(model.classes_, labels[:260]))
    np.testing.assert_allclose(
        model.predict_proba(X[260:]),
        upstream.predict_proba(X[260:]),
        rtol=0,
        atol=FLOAT32_ATOL,
    )
    assert model.checkpoint_.name == "tabicl-classifier-v2-20260212.ckpt"


@pytest.mark.checkpoint
def test_tabicls_class_limit_is_its_classifiers_own():
    torch = pytest.importorskip("torch")
    path = _hub.get_checkpoint("tabicl", "v2:classifier").download()
    stored = torch.load(path, map_location="cpu", weights_only=True)
    assert (
        stored["config"]["max_classes"]
        == (lazy.TabICLQuantile.max_classes["v2"])
    )


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    "version", ["v2", "v2.5", "v2.6", "v3", "v3.5", "v3.5-fast"]
)
def test_tabpfn_classifies_as_upstream_on_the_pinned_weights(version):
    upstream = pytest.importorskip("tabpfn")
    X, labels = _classes(160, 4)
    model = lazy.TabPFNBarDistribution(
        version=version, n_estimators=2, device="cpu", progress=False
    ).fit(X[:120], labels[:120])
    reference = upstream.TabPFNClassifier(**model.regressor_.get_params())
    reference.fit(X[:120], np.searchsorted(model.classes_, labels[:120]))
    _differentiable.frozen(*reference.models_)
    # Freeze reference to match lazy's frozen_on_load float32 kernels; on v2.6
    # large logits (~200) also diverge ~2.4e-6 in float32 vs float64 softmax.
    atol = 1e-5 if version == "v2.6" else FLOAT32_ATOL
    np.testing.assert_allclose(
        model.predict_proba(X[120:]),
        reference.predict_proba(X[120:]),
        rtol=0,
        atol=atol,
    )
    if version in ("v3", "v3.5", "v3.5-fast"):
        assert model.max_classes[version] == 160
    else:
        assert model.max_classes[version] == 10


@pytest.mark.checkpoint
@pytest.mark.parametrize("version", ["v2", "v2.5", "v2.6", "v3"])
def test_tabpfn_pre_v35_classifies_options_ecoc_and_pickle(version):
    upstream = pytest.importorskip("tabpfn")
    pandas = pytest.importorskip("pandas")
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(90, 4))
    X = pandas.DataFrame(
        {
            "x0": raw[:, 0],
            "x1": raw[:, 1],
            "cat": pandas.Categorical(
                np.where(
                    raw[:, 2] > 0, "a", np.where(raw[:, 2] > -0.7, "b", "c")
                )
            ),
            "x3": raw[:, 3],
        }
    )
    X.iloc[1, 0] = np.nan
    X.iloc[4, 2] = np.nan
    labels = np.array(["k0", "k1", "k2"] * 30)

    for kv_cache, class_shuffle in ((False, False), (True, True)):
        model = lazy.TabPFNBarDistribution(
            version=version,
            n_estimators=2,
            kv_cache=kv_cache,
            class_shuffle=class_shuffle,
            device="cpu",
            progress=False,
            random_state=2,
        ).fit(X.iloc[:60], labels[:60])
        from lazy import _inputs  # noqa: PLC0415 - only here.

        f_tr, _ = _inputs.to_frame(X.iloc[:60])
        X_tr = _inputs.numeric_frame(f_tr, True, model.categories_).to_numpy()
        f_te, _ = _inputs.to_frame(X.iloc[60:])
        X_te = _inputs.numeric_frame(f_te, True, model.categories_).to_numpy()
        reference = upstream.TabPFNClassifier(**model.regressor_.get_params())
        reference.fit(X_tr, np.searchsorted(model.classes_, labels[:60]))
        _differentiable.frozen(*reference.models_)
        probs = model.predict_proba(X.iloc[60:])
        # Freeze reference to match lazy's frozen_on_load float32 kernels; under
        # kv_cache=True, reference.fit populates KV caches before freezing.
        np.testing.assert_allclose(
            model.regressor_.predict_raw_logits(X_te),
            reference.predict_raw_logits(X_te),
            rtol=0,
            atol=1e-5 if kv_cache else FLOAT32_ATOL,
        )
        # Upstream applies temperature and softmax in float32 (vs float64 in
        # lazy), which differs by ~2e-6 on v2.6 logits of magnitude ~200.
        np.testing.assert_allclose(
            probs, reference.predict_proba(X_te), rtol=0, atol=1e-5
        )
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_array_equal(
            restored.predict_proba(X.iloc[60:]), probs
        )

    # Bagged fit across multi-preprocessor versions.
    bagged = lazy.TabPFNBarDistribution(
        version=version,
        n_estimators=2,
        bag_size=30,
        device="cpu",
        progress=False,
        random_state=0,
    ).fit(X.iloc[:60], labels[:60])
    assert bagged.predict_proba(X.iloc[60:]).shape == (30, 3)

    # Past 10 classes: v3 runs natively, v2..v2.6 need class_extension="ecoc".
    X13, y13 = _classes(90, 13, seed=3)
    if version == "v3":
        native13 = lazy.TabPFNBarDistribution(
            version="v3", n_estimators=2, device="cpu", progress=False
        ).fit(X13[:65], y13[:65])
        assert native13.predict_proba(X13[65:]).shape == (25, 13)
        assert "lazy_ecoc" not in native13.provenance_
    else:
        with pytest.raises(ValueError, match="at most 10 classes"):
            lazy.TabPFNBarDistribution(
                version=version, n_estimators=2, device="cpu", progress=False
            ).fit(X13[:65], y13[:65])
        ext = lazy.TabPFNBarDistribution(
            version=version,
            n_estimators=2,
            class_extension="ecoc",
            device="cpu",
            progress=False,
        ).fit(X13[:65], y13[:65])
        assert ext.predict_proba(X13[65:]).shape == (25, 13)
        assert "lazy_ecoc" in ext.provenance_


@pytest.mark.checkpoint
@pytest.mark.parametrize("version", ["v2", "v2.5", "v2.6", "v3"])
def test_tabpfn_regression_is_bitwise_unchanged_around_classification(version):
    _assert_regression_bitwise(lazy.TabPFNBarDistribution, version=version)


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    "version", ["v2", "v2.5", "v2.6", "v3", "v3.5", "v3.5-fast"]
)
def test_the_class_recipes_are_what_the_checkpoints_store(version):
    upstream = pytest.importorskip("tabpfn")
    ckpt_version = (
        version if version.startswith("v3.5") else f"{version}:classifier"
    )
    path = tabpfn.path_for_tabpfn(
        _hub.get_checkpoint("tabpfn", ckpt_version).download()
    )
    stored = upstream.TabPFNClassifier(
        model_path=path, device="cpu"
    ).get_inference_config()
    recipe = {**tabpfn._RECIPES[version], **tabpfn._CLASS_RECIPES[version]}
    fields = dataclasses.asdict(stored)
    fields["PREPROCESS_TRANSFORMS"] = tuple(fields["PREPROCESS_TRANSFORMS"])
    fields["OUTLIER_REMOVAL_STD"] = stored.get_resolved_outlier_removal_std(
        "classifier"
    )
    expected_temp = recipe.pop("SOFTMAX_TEMPERATURE")
    recipe.pop("REGRESSION_Y_PREPROCESS_TRANSFORMS", None)
    assert {k: fields[k] for k in recipe} == recipe
    assert stored.SOFTMAX_TEMPERATURE == expected_temp
    assert stored.AVERAGE_BEFORE_SOFTMAX is False
    assert (
        tabpfn.TabPFNBarDistribution.max_classes[version]
        == stored.MAX_NUMBER_OF_CLASSES
    )


@pytest.mark.checkpoint
def test_tabpfn_constant_bag_and_pickle():
    _assert_constant_bag_and_pickle(lazy.TabPFNBarDistribution, version="v2")


def _refuse(*args, **kwargs):
    """Stands in for loading, which a refusal must not reach."""
    raise AssertionError("loaded")


def test_a_tabpfn_version_without_a_classifier_names_those_with_one(
    monkeypatch,
):
    monkeypatch.delitem(tabpfn._CLASS_RECIPES, "v3")
    monkeypatch.setattr(
        tabpfn.TabPFNBarDistribution, "_import_backend", _refuse
    )
    X = np.random.default_rng(0).normal(size=(30, 2))
    with pytest.raises(
        NotImplementedError,
        match=(
            r"TabPFN v3 does not .*TabPFN v2, v2\.5, v2\.6, v3\.5 and "
            r"v3\.5-fast classify\."
        ),
    ):
        lazy.TabPFNBarDistribution(version="v3").fit(
            X, np.array(["a", "b", "c"] * 10)
        )


def test_the_class_limit_error_splits_a_backends_versions_by_classifier(
    monkeypatch,
):
    """A version without a classifier is listed with those still to come."""
    from lazy.models import _ensemble  # noqa: PLC0415 - only here.

    monkeypatch.delitem(tabpfn._CLASS_RECIPES, "v2.5")
    monkeypatch.setitem(tabpfn.TabPFNBarDistribution.max_classes, "v2.5", 20)
    monkeypatch.setattr(
        tabpfn.TabPFNBarDistribution,
        "unconfirmed_classes",
        frozenset({"v2.5"}),
    )
    found = _ensemble._class_alternatives(15, "limix", "v2")
    ready, _, planned = found.partition("These will too")
    assert "tabpfn at v3 or v3.5 or v3.5-fast (up to 160)" in ready
    assert "tabpfn at v2.5 (up to 20, unconfirmed)" in planned
    assert "v2.5" not in ready


def test_tabicls_class_api_check_passes_on_upstreams_code(tabicl_network):
    testing.backend_checks("tabicl", n_estimators=2)["class_api"]()


def test_tabpfns_class_api_check_passes_on_upstreams_code(tabpfn_network):
    testing.backend_checks("tabpfn", n_estimators=2)["class_api"]()


def test_the_class_api_check_takes_a_version_without_a_classifier_refusing(
    monkeypatch,
):
    pytest.importorskip("tabpfn")
    monkeypatch.delitem(tabpfn._CLASS_RECIPES, "v3")
    testing.backend_checks("tabpfn", version="v3")["class_api"]()


def test_tabicls_hierarchy_leaves_no_tree_on_the_shared_network(
    tabicl_network,
):
    """The tree holds the context's row representations; it must not stay."""
    X, labels = _classes(120, 13)
    model = lazy.TabICLQuantile(
        n_estimators=2, device="cpu", progress=False
    ).fit(X[:90], labels[:90])
    assert model.provenance_["tabicl"]["hierarchical"] is True
    model.predict_proba(X[90:])
    network = model.regressor_.model_
    assert not any("root" in vars(module) for module in network.modules())


# -- shared helpers for PR 3 backends --------------------------------------


def _assert_constant_bag_and_pickle(cls, **params):
    """Fits one-row bags (constant classes) and verifies pickle round-trip."""
    X, labels = _classes(28, 2)
    with pytest.warns(_warnings.LazyWarning, match="bag_size=1"):
        model = cls(
            n_estimators=4,
            bag_size=1,
            device="cpu",
            progress=False,
            random_state=0,
            **params,
        ).fit(X[:20], labels[:20])
    assert model.bag_rows_ == 1
    for group in model.member_groups_:
        if group.rows is not None:
            assert np.unique(labels[:20][group.rows]).size == 1
    restored = pickle.loads(pickle.dumps(model))
    probs = model.predict_proba(X[20:])
    again = restored.predict_proba(X[20:])
    assert probs.shape == (8, 2)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(again, probs, rtol=0, atol=FLOAT32_ATOL)
    return model


def _assert_regression_bitwise(cls, *, kv_cache=True, **params):
    """Fits regression before and after classification and checks invariance."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 4))
    y = X[:, 0] + 0.3 * X[:, 1]
    X_cls, labels = _classes(80, 3)
    levels = np.linspace(0.05, 0.95, 19)

    _weights._NETWORKS.clear()
    before = (
        cls(
            n_estimators=2,
            kv_cache=kv_cache,
            device="cpu",
            progress=False,
            random_state=2,
            **params,
        )
        .fit(X[:60], y[:60])
        .predict_distribution(X[60:])
        .quantiles(levels)
    )
    cls(
        n_estimators=2,
        kv_cache=kv_cache,
        device="cpu",
        progress=False,
        random_state=2,
        **params,
    ).fit(X_cls[:60], labels[:60]).predict_proba(X_cls[60:])
    after = (
        cls(
            n_estimators=2,
            kv_cache=kv_cache,
            device="cpu",
            progress=False,
            random_state=2,
            **params,
        )
        .fit(X[:60], y[:60])
        .predict_distribution(X[60:])
        .quantiles(levels)
    )
    np.testing.assert_array_equal(before, after)


# -- TabFM -----------------------------------------------------------------


@pytest.fixture
def tabfm_network(monkeypatch, tmp_path):
    """A seeded random TabFM network served as every pinned checkpoint."""
    return tiny_classifiers.install_tabfm(monkeypatch, tmp_path)


def _upstream_tabfm(model):
    """Upstream's ``TabFMClassifier`` matching group 0's settings."""
    upstream = pytest.importorskip("tabfm")
    group = model.member_groups_[0]
    params = model._classifier(model._network(), group, group.seed).get_params()
    return upstream.TabFMClassifier(**params)


def _tabfm_features(model, X):
    """Group 0's prepared features wrapped as a DataFrame for upstream."""
    group = model.member_groups_[0]
    prepared = model._prepare(
        X, group, model.transformers_[0], model.clippers_[0]
    )
    return tabfm._frame(prepared)


@pytest.mark.parametrize(
    ("kv_cache", "feature_shuffle", "class_shuffle"),
    [
        (True, True, True),
        (False, True, True),
        (True, False, True),
        (True, True, False),
    ],
    ids=["cached", "uncached", "no-feature-shuffle", "no-class-shuffle"],
)
def test_tabfm_classifies_as_upstreams_classifier_with_its_members(
    tabfm_network, kv_cache, feature_shuffle, class_shuffle
):
    del tabfm_network
    X, labels = _classes(160, 3)
    model = lazy.TabFMHistogram(
        n_estimators=4,
        kv_cache=kv_cache,
        feature_shuffle=feature_shuffle,
        class_shuffle=class_shuffle,
        device="cpu",
        progress=False,
        random_state=5,
    ).fit(X[:120], labels[:120])
    upstream = _upstream_tabfm(model)
    assert upstream.class_shift is class_shuffle
    upstream.fit(
        _tabfm_features(model, X[:120]),
        np.searchsorted(model.classes_, labels[:120]),
    )
    np.testing.assert_allclose(
        model.predict_proba(X[120:]),
        upstream.predict_proba(_tabfm_features(model, X[120:])),
        rtol=0,
        atol=FLOAT32_ATOL,
    )
    assert model.task_ == "classification"
    assert model.provenance_["softmax_temperature"] == 0.9
    assert model.provenance_["kv_cache"] is kv_cache
    assert model.provenance_["class_shuffle"] is class_shuffle


def test_a_tabfm_temperature_divides_the_classifiers_logits(tabfm_network):
    del tabfm_network
    X, labels = _classes(120, 3)
    model = lazy.TabFMHistogram(
        n_estimators=2,
        softmax_temperature=0.5,
        device="cpu",
        progress=False,
        random_state=3,
    ).fit(X[:90], labels[:90])
    upstream = _upstream_tabfm(model)
    assert upstream.softmax_temperature == 0.5
    upstream.fit(
        _tabfm_features(model, X[:90]),
        np.searchsorted(model.classes_, labels[:90]),
    )
    np.testing.assert_allclose(
        model.predict_proba(X[90:]),
        upstream.predict_proba(_tabfm_features(model, X[90:])),
        rtol=0,
        atol=FLOAT32_ATOL,
    )


def test_tabfm_regression_keeps_temperature_and_is_unchanged(tabfm_network):
    del tabfm_network
    _assert_regression_bitwise(lazy.TabFMHistogram, softmax_temperature=0.5)


def test_tabfm_refuses_more_than_ten_classes_before_loading(monkeypatch):
    monkeypatch.setattr(tabfm.TabFMHistogram, "_import_backend", _refuse)
    X, labels = _classes(80, 11)
    with pytest.raises(ValueError, match="takes at most 10 classes"):
        lazy.TabFMHistogram(device="cpu").fit(X, labels)


def test_tabfms_class_api_check_passes_on_upstreams_code(tabfm_network):
    del tabfm_network
    testing.backend_checks("tabfm", n_estimators=2)["class_api"]()


def test_tabfm_pickle_and_constant_bag_succeed(tabfm_network):
    del tabfm_network
    native = _assert_constant_bag_and_pickle(lazy.TabFMHistogram, kv_cache=True)
    assert len(native.member_groups_[0].member_rows) == 4
    scaffolded = _assert_constant_bag_and_pickle(
        lazy.TabFMHistogram, transforms=("quantile",), kv_cache=True
    )
    assert all(np.unique(h["y"]).size == 1 for h in scaffolded.handles_)


def test_tabfm_classification_respects_bag_size(tabfm_network):
    del tabfm_network
    X, labels = _classes(60, 3)
    full = lazy.TabFMHistogram(
        n_estimators=4, device="cpu", progress=False, random_state=0
    ).fit(X[:45], labels[:45])
    bagged = lazy.TabFMHistogram(
        n_estimators=4,
        bag_size=10,
        device="cpu",
        progress=False,
        random_state=0,
    ).fit(X[:45], labels[:45])
    group = bagged.member_groups_[0]
    assert group.rows is None
    assert [len(rows) for rows in group.member_rows] == [10, 10, 10, 10]
    diff = np.max(
        np.abs(bagged.predict_proba(X[45:]) - full.predict_proba(X[45:]))
    )
    assert diff > 1e-4


def test_tabfm_regression_is_unchanged(tabfm_network):
    del tabfm_network
    X, _ = _classes(80, 3)
    y = X[:, 0] + 0.5 * X[:, 1]
    _weights._NETWORKS.clear()
    before = (
        lazy.TabFMHistogram(
            n_estimators=2, device="cpu", progress=False, random_state=2
        )
        .fit(X[:60], y[:60])
        .predict_distribution(X[60:])
    )
    X_c, labels = _classes(80, 3)
    lazy.TabFMHistogram(
        n_estimators=2, device="cpu", progress=False, random_state=2
    ).fit(X_c[:60], labels[:60]).predict_proba(X_c[60:])
    after = (
        lazy.TabFMHistogram(
            n_estimators=2, device="cpu", progress=False, random_state=2
        )
        .fit(X[:60], y[:60])
        .predict_distribution(X[60:])
    )
    np.testing.assert_array_equal(before.masses, after.masses)


# -- Causilo ---------------------------------------------------------------


@pytest.fixture
def causilo_network(monkeypatch, tmp_path):
    """Factory installing a seeded random Causilo network per version."""

    def install(version="v1.0"):
        return tiny_classifiers.install_causilo(
            monkeypatch, tmp_path / version, version=version
        )

    return install


def _upstream_causilo(model, snapshot, version, *, use_kv_cache=False):
    """Upstream's ``CausiloClassifier`` wired to ``model._network()``."""
    upstream = pytest.importorskip("causilo")
    handle = model.handles_[0]
    clf = upstream.CausiloClassifier(
        n_estimators=handle.n_estimators,
        random_state=handle.seed,
        device="cpu",
        use_kv_cache=use_kv_cache,
        checkpoint_path=str(snapshot / "classifier"),
        **causilo._RECIPES[version]["regressor"],
    )
    engine = upstream.estimators.engine_for_fit(clf, "classification")
    network = model._network()
    engine.model = network
    if version == "v1.5":
        engine._model_replicas[engine.device] = network
    return clf


def _causilo_table(model, X):
    """Group 0's prepared table with categorical types preserved."""
    group = model.member_groups_[0]
    handle = model.handles_[0]
    prepared = model._prepare(
        X, group, model.transformers_[0], model.clippers_[0]
    )
    return causilo._table(prepared, handle.categorical)


@pytest.mark.parametrize(
    ("version", "n_classes", "kv_cache"),
    [
        ("v1.0", 3, True),
        ("v1.0", 3, False),
        ("v1.0", 13, True),
        ("v1.0", 13, False),
        ("v1.5", 3, True),
        ("v1.5", 3, False),
        ("v1.5", 13, True),
        ("v1.5", 13, False),
    ],
)
def test_causilo_classifies_as_upstreams_classifier(
    causilo_network, version, n_classes, kv_cache
):
    snapshot = causilo_network(version)
    X, labels = _classes(160, n_classes)
    model = lazy.CausiloQuantile(
        version=version,
        n_estimators=3,
        kv_cache=kv_cache,
        device="cpu",
        progress=False,
        random_state=5,
    ).fit(X[:120], labels[:120])
    upstream = _upstream_causilo(model, snapshot, version)
    upstream.fit(
        _causilo_table(model, X[:120]),
        np.searchsorted(model.classes_, labels[:120]),
    )
    np.testing.assert_allclose(
        model.predict_proba(X[120:]),
        upstream.predict_proba(_causilo_table(model, X[120:])),
        rtol=0,
        atol=FLOAT32_ATOL,
    )
    assert model.provenance_["causilo"]["ecoc"] is (n_classes > 10)


@pytest.mark.parametrize(
    ("version", "n_classes", "kv_cache"),
    [
        ("v1.0", 3, True),
        ("v1.0", 3, False),
        ("v1.5", 3, True),
        ("v1.5", 13, True),
    ],
)
def test_causilo_class_shuffle_false_keeps_identity_order_and_cache(
    causilo_network, version, n_classes, kv_cache
):
    causilo_network(version)
    X, labels = _classes(140, n_classes)
    cached = lazy.CausiloQuantile(
        version=version,
        n_estimators=3,
        kv_cache=kv_cache,
        class_shuffle=False,
        device="cpu",
        progress=False,
        random_state=4,
    ).fit(X[:100], labels[:100])
    state = cached.handles_[0].regressor._engine.state
    if version == "v1.5":
        perms = state.dataset.ensemble.class_permutations
        expected = np.arange(perms.shape[1], dtype=perms.dtype)
        for row in perms:
            np.testing.assert_array_equal(row, expected)
        assert (state.caches is not None) is kv_cache
    else:
        for member in state.dataset.members:
            if member.class_order is not None:
                assert member.class_order == tuple(
                    range(len(member.class_order))
                )
        if kv_cache:
            assert (state.code_caches is not None) or (state.caches is not None)
    uncached = lazy.CausiloQuantile(
        version=version,
        n_estimators=3,
        kv_cache=False,
        class_shuffle=False,
        device="cpu",
        progress=False,
        random_state=4,
    ).fit(X[:100], labels[:100])
    np.testing.assert_allclose(
        cached.predict_proba(X[100:]),
        uncached.predict_proba(X[100:]),
        rtol=0,
        atol=FLOAT32_ATOL,
    )


@pytest.mark.parametrize("version", ["v1.0", "v1.5"])
def test_causilo_pickle_and_constant_bag_succeed(causilo_network, version):
    causilo_network(version)
    model = _assert_constant_bag_and_pickle(
        lazy.CausiloQuantile, version=version, kv_cache=True
    )
    assert all(h.constant_class is not None for h in model.handles_)


@pytest.mark.parametrize("version", ["v1.0", "v1.5"])
def test_causilos_class_api_check_passes_on_upstreams_code(
    causilo_network, version
):
    causilo_network(version)
    testing.backend_checks("causilo", version=version, n_estimators=2)[
        "class_api"
    ]()


def test_causilo_caches_regressor_and_classifier_separately(causilo_network):
    causilo_network("v1.0")
    _assert_regression_bitwise(lazy.CausiloQuantile, version="v1.0")
    precisions = {key[5] for key in _weights._NETWORKS}
    assert precisions == {"float32", "float32:classification"}


# -- Kumo ------------------------------------------------------------------


@pytest.fixture
def kumo_network(monkeypatch, tmp_path):
    """A seeded random Kumo network served for both tasks."""
    return tiny_classifiers.install_kumo(monkeypatch, tmp_path)


def _upstream_kumo_probs(model, X_query):
    """Upstream ``KumoTabular`` classification probabilities for group 0."""
    torch = pytest.importorskip("torch")
    handle = model.handles_[0]
    group = model.member_groups_[0]
    network = model._network()
    prepared = model._prepare(
        X_query, group, model.transformers_[0], model.clippers_[0]
    )
    x_ctx, y_ctx = model._context(handle)
    out = network(
        x_context=x_ctx,
        y_context=y_ctx,
        x_query=model._features(prepared, handle.categorical),
        recipe=None if model.class_shuffle else handle.recipe,
        num_estimators=handle.n_members,
        estimator_batch_size=kumo._PINNED_RECIPE["estimator_batch_size"],
        generator=model._generator(handle),
    )
    scores = out.numerical.cpu().double()
    if not model.class_shuffle:
        scores = torch.softmax(scores, dim=-1)
    probs = scores.numpy()
    order = np.array([int(col) for col in out.numerical_columns])
    full = np.zeros_like(probs)
    full[:, order] = probs
    return full


@pytest.mark.parametrize(
    ("n_classes", "kv_cache", "class_shuffle"),
    [
        (3, True, True),
        (3, False, True),
        (3, True, False),
        (13, True, True),
        (13, False, True),
        (13, True, False),
    ],
)
def test_kumo_classifies_as_upstreams_network(
    kumo_network, n_classes, kv_cache, class_shuffle
):
    del kumo_network
    X, labels = _classes(160, n_classes)
    model = lazy.KumoQuantile(
        version="v1-small",
        n_estimators=2,
        kv_cache=kv_cache,
        class_shuffle=class_shuffle,
        device="cpu",
        progress=False,
        random_state=5,
    ).fit(X[:120], labels[:120])
    np.testing.assert_allclose(
        model.predict_proba(X[120:]),
        _upstream_kumo_probs(model, X[120:]),
        rtol=0,
        atol=FLOAT32_ATOL,
    )
    assert model.provenance_["kumo"]["ecoc"] is (n_classes > 10)
    assert model.provenance_["kumo"]["trim_fraction"] == 0.0
    assert model.provenance_["class_shuffle"] is class_shuffle


def test_kumo_pickle_and_constant_bag_succeed(kumo_network):
    del kumo_network
    model = _assert_constant_bag_and_pickle(
        lazy.KumoQuantile, version="v1-small", kv_cache=True
    )
    assert all(h.constant_class is not None for h in model.handles_)


def test_kumos_class_api_check_passes_on_upstreams_code(kumo_network):
    del kumo_network
    testing.backend_checks("kumo", version="v1-small", n_estimators=2)[
        "class_api"
    ]()


def test_kumo_caches_regressor_and_classifier_separately(kumo_network):
    del kumo_network
    _assert_regression_bitwise(lazy.KumoQuantile, version="v1-small")
    precisions = {key[5] for key in _weights._NETWORKS}
    assert precisions == {"float32", "float32:classification"}


# -- LimiX-2 ---------------------------------------------------------------


@pytest.fixture
def limix_network(monkeypatch, tmp_path):
    """A seeded random LimiX-2 network with classification head."""
    return tiny_classifiers.install_limix(monkeypatch, tmp_path)


def _upstream_limix_probs(model, X_query):
    """Direct ``FeaturesTransformer`` + ``LimiXPredictor`` logit averaging."""
    torch = pytest.importorskip("torch")
    handle = model.handles_[0]
    group = model.member_groups_[0]
    network = model._network()
    prepared = model._prepare(
        X_query, group, model.transformers_[0], model.clippers_[0]
    )
    scaled_X = limix._apply_cls_scaler(handle["scaler"], prepared)
    present = handle["present"]
    temperature = model._temperature()
    probs = []
    with torch.inference_mode():
        for entry in handle["members"]:
            member = entry["member"]
            q_trans = entry["pipeline"].transform(scaled_X)
            x_all = np.concatenate([member.x, q_trans]).astype(np.float32)
            out = network(
                x=torch.from_numpy(x_all)[None],
                y=torch.from_numpy(member.y.astype(np.float32))[None],
                eval_pos=len(member.y),
                task_type="Classification",
                feature_positional_embedding_generator=_limix_stream._generator(
                    member.seed
                ),
            )
            logits = out["cls_output"][0, :, : len(present)].float()
            logits = logits / temperature
            logits = logits[..., entry["permutation"]]
            probs.append(torch.softmax(logits, dim=-1).numpy())
    averaged = np.mean(probs, axis=0)
    full = np.zeros((len(X_query), model.n_classes_))
    full[:, present] = averaged
    return full


@pytest.mark.parametrize(
    ("kv_cache", "class_shuffle", "temperature"),
    [
        (True, True, 0.9),
        (False, True, 0.9),
        (True, False, 0.9),
        (True, True, 0.5),
    ],
    ids=["cached", "uncached", "no-class-shuffle", "temp-0.5"],
)
def test_limix_classifies_as_upstreams_forward_pass(
    limix_network, kv_cache, class_shuffle, temperature
):
    del limix_network
    X, labels = _classes(120, 3)
    model = lazy.LimiXBarDistribution(
        n_estimators=2,
        kv_cache=kv_cache,
        class_shuffle=class_shuffle,
        softmax_temperature=temperature,
        device="cpu",
        progress=False,
        random_state=5,
    ).fit(X[:90], labels[:90])
    atol = 2e-5 if kv_cache else FLOAT32_ATOL
    np.testing.assert_allclose(
        model.predict_proba(X[90:]),
        _upstream_limix_probs(model, X[90:]),
        rtol=0,
        atol=atol,
    )
    if not class_shuffle:
        expected = np.arange(3, dtype=np.intp)
        for entry in model.handles_[0]["members"]:
            np.testing.assert_array_equal(entry["permutation"], expected)


def test_limix_refuses_more_than_ten_classes_before_loading(monkeypatch):
    monkeypatch.setattr(limix.LimiXBarDistribution, "_import_backend", _refuse)
    X, labels = _classes(80, 11)
    with pytest.raises(ValueError, match="takes at most 10 classes"):
        lazy.LimiXBarDistribution(device="cpu").fit(X, labels)


def test_limixs_class_api_check_passes_on_upstreams_code(limix_network):
    del limix_network
    testing.backend_checks("limix", n_estimators=2)["class_api"]()


def test_limix_matches_upstream_limix_predictor_on_shifted_features(
    limix_network, monkeypatch, tmp_path
):
    """Confirms upstream's context MinMaxScaler runs on unscaled features."""
    torch = pytest.importorskip("torch")
    if not limix_skip.source_present():
        pytest.skip("needs LimiX's source")
    limix_root = _limix_source.locate(download=False).root
    config_path = (
        limix_root
        / "ldm_limix"
        / "config"
        / "reg_default_noretrieval_v2_lagacy.json"
    )
    if not config_path.is_file():
        pytest.skip("needs LimiX v2 config layout")
    monkeypatch.syspath_prepend(str(limix_root))
    saved_modules = dict(sys.modules)
    try:
        predictor_mod = importlib.import_module(
            "ldm_limix.inference.v2_0.predictor"
        )
        loaded = _limix_stream.load_network(limix_network, "cpu")
        monkeypatch.setattr(
            loaded, "add_embeddings", lambda x, *, generator=None: x
        )
        ckpt_path = tmp_path / "limix-tiny-full.ckpt"
        torch.save(
            {
                "config": tiny_classifiers.LIMIX_TINY,
                "state_dict": loaded.state_dict(),
            },
            ckpt_path,
        )
        monkeypatch.setattr(
            predictor_mod,
            "load_model",
            lambda model_path, **kwargs: (loaded, tiny_classifiers.LIMIX_TINY),
        )
        rng = np.random.default_rng(7)
        X = rng.normal(loc=100.0, scale=50.0, size=(120, 4))
        score = X[:, 0] + 0.5 * X[:, 1]
        edges = np.quantile(score, [1 / 3, 2 / 3])
        labels = np.array([f"k{c:02d}" for c in np.digitize(score, edges)])
        lazy_model = lazy.LimiXBarDistribution(
            n_estimators=8,
            kv_cache=False,
            device="cpu",
            progress=False,
            random_state=0,
        ).fit(X[:90], labels[:90])
        upstream = predictor_mod.LimiXPredictor(
            device=torch.device("cpu"),
            model_path=str(ckpt_path),
            inference_config=str(config_path),
            mix_precision=False,
            softmax_temperature=0.9,
            seed=lazy_model.member_groups_[0].seed,
        )
        expected = upstream.predict(
            X[:90],
            np.searchsorted(lazy_model.classes_, labels[:90]),
            X[90:],
            task_type="Classification",
        )
        np.testing.assert_allclose(
            lazy_model.predict_proba(X[90:]),
            expected,
            rtol=0,
            atol=FLOAT32_ATOL,
        )
    finally:
        for name in set(sys.modules) - set(saved_modules):
            if name == "ldm_limix" or name.startswith("ldm_limix."):
                sys.modules.pop(name, None)


def test_limix_pickle_and_constant_bag_succeed(limix_network):
    del limix_network
    model = _assert_constant_bag_and_pickle(
        lazy.LimiXBarDistribution, kv_cache=True
    )
    assert all("constant_class" in h for h in model.handles_)


def test_limix_regression_is_unchanged(limix_network):
    del limix_network
    _assert_regression_bitwise(lazy.LimiXBarDistribution, kv_cache=True)


# -- Real-weight CPU parity checks -----------------------------------------


@pytest.mark.checkpoint
def test_tabfm_checkpoint_predicts_as_upstreams_classifier():
    pytest.importorskip("tabfm")
    X, labels = _classes(40, 3)
    for cache in (True, False):
        model = lazy.TabFMHistogram(
            version="v1.1",
            n_estimators=2,
            kv_cache=cache,
            device="cpu",
            progress=False,
            random_state=5,
        ).fit(X[:30], labels[:30])
        upstream = _upstream_tabfm(model)
        upstream.fit(
            _tabfm_features(model, X[:30]),
            np.searchsorted(model.classes_, labels[:30]),
        )
        # Streamed KV-cache attention accumulation in float32 rounds by ~2.4e-6
        # on v1.1 relative to upstream's full uncached pass (1.3e-7 uncached).
        atol = 5e-6 if cache else FLOAT32_ATOL
        np.testing.assert_allclose(
            model.predict_proba(X[30:]),
            upstream.predict_proba(_tabfm_features(model, X[30:])),
            rtol=0,
            atol=atol,
        )


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    ("version", "n_classes"),
    [("v1.0", 3), ("v1.0", 13), ("v1.5", 3)],
)
def test_causilo_checkpoint_predicts_as_upstreams_classifier(
    version, n_classes
):
    pytest.importorskip("causilo")
    X, labels = _classes(80, n_classes)
    model = lazy.CausiloQuantile(
        version=version,
        n_estimators=2,
        kv_cache=True,
        device="cpu",
        progress=False,
        random_state=5,
    ).fit(X[:60], labels[:60])
    snapshot = model.checkpoint_
    upstream = _upstream_causilo(model, snapshot, version, use_kv_cache=True)
    upstream.fit(
        _causilo_table(model, X[:60]),
        np.searchsorted(model.classes_, labels[:60]),
    )
    np.testing.assert_allclose(
        model.predict_proba(X[60:]),
        upstream.predict_proba(_causilo_table(model, X[60:])),
        rtol=0,
        atol=FLOAT32_ATOL,
    )


@pytest.mark.checkpoint
@pytest.mark.parametrize("n_classes", [3, 13])
def test_kumo_checkpoint_predicts_as_upstreams_network(n_classes):
    pytest.importorskip("sdm")
    X, labels = _classes(80, n_classes)
    model = lazy.KumoQuantile(
        version="v1-small",
        n_estimators=2,
        kv_cache=True,
        device="cpu",
        progress=False,
        random_state=5,
    ).fit(X[:60], labels[:60])
    np.testing.assert_allclose(
        model.predict_proba(X[60:]),
        _upstream_kumo_probs(model, X[60:]),
        rtol=0,
        atol=FLOAT32_ATOL,
    )


@pytest.mark.checkpoint
def test_limix_checkpoint_cached_matches_uncached_and_upstream_forward():
    if not limix_skip.source_present():
        pytest.skip("needs LimiX's source")
    X, labels = _classes(40, 3)
    uncached = lazy.LimiXBarDistribution(
        n_estimators=2,
        kv_cache=False,
        device="cpu",
        progress=False,
        random_state=5,
    ).fit(X[:30], labels[:30])
    cached = lazy.LimiXBarDistribution(
        n_estimators=2,
        kv_cache=True,
        device="cpu",
        progress=False,
        random_state=5,
    ).fit(X[:30], labels[:30])
    np.testing.assert_allclose(
        uncached.predict_proba(X[30:]),
        _upstream_limix_probs(uncached, X[30:]),
        rtol=0,
        atol=FLOAT32_ATOL,
    )
    np.testing.assert_allclose(
        cached.predict_proba(X[30:]),
        uncached.predict_proba(X[30:]),
        rtol=0,
        atol=3e-5,
    )
