# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""TabICL's and TabPFN's classifiers: lazy answers as upstream's own.

lazy runs each upstream classifier at its own recipe; here its
``predict_proba`` is checked against upstream's ``TabICLClassifier`` and
``TabPFNClassifier`` with the same members, seed and rows. Most tests run
upstream's code on a small seeded random network of the release's
architecture, which needs the package and torch but no download; those
marked ``checkpoint`` load the pinned weights, on the CPU, and run only with
``LAZY_RUN_CHECKPOINT_TESTS=1``.
"""

import collections
import dataclasses
import functools
import inspect

import numpy as np
import pytest
import tiny_classifiers

import lazy
from lazy import testing
from lazy.models import _hub
from lazy.models import _members
from lazy.models import _transforms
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
    torch = pytest.importorskip("torch")
    architecture = pytest.importorskip("tabpfn.architectures.tabpfn_v3_5")
    inference_config = pytest.importorskip("tabpfn.inference_config")
    configs = pytest.importorskip("tabpfn.preprocessing.configs")
    config = architecture.TabPFNV3p5Config(
        max_num_classes=160,
        num_buckets=100,
        embed_dim=16,
        dist_embed_num_blocks=1,
        dist_embed_num_heads=2,
        dist_embed_num_inducing_points=4,
        feature_group_size=3,
        feat_agg_num_blocks=1,
        feat_agg_num_heads=2,
        feat_agg_num_cls_tokens=2,
        nlayers=1,
        icl_num_heads=2,
        decoder_head_dim=8,
        decoder_num_heads=2,
        ff_factor=2,
        softmax_scaling_mlp_hidden_dim=8,
        fourier_encoding_num_frequencies=4,
        cell_ecdf_num_frequencies=2,
        cell_ecdf_num_buckets=64,
    )
    torch.manual_seed(0)
    network = architecture.get_architecture(config).eval()
    recipe = {
        **tabpfn._RECIPES["v3.5"],
        **tabpfn._CLASS_RECIPES["v3.5"],
    }
    recipe["PREPROCESS_TRANSFORMS"] = [
        configs.PreprocessorConfig(**fields)
        for fields in recipe["PREPROCESS_TRANSFORMS"]
    ]
    stored = inference_config.InferenceConfig(**recipe)
    path = tmp_path / "tabpfn-v3.5-20260909.safetensors"
    path.write_bytes(b"")
    tiny_classifiers.no_download_but(monkeypatch, path)
    monkeypatch.setattr(
        tabpfn.TabPFNBarDistribution,
        "_read_network",
        lambda self, load, checkpoint: ([network], [config], None, stored),
    )
    return network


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


def test_a_bagged_classifier_member_gets_upstreams_preprocessor(monkeypatch):
    """A classifier shares its preprocessors in blocks, with no target ones.

    Checked on v3's two preprocessors, standing in for a classifying
    version with more than one, against upstream's own assignment.
    """
    ensemble = pytest.importorskip("tabpfn.preprocessing.ensemble")
    configs = pytest.importorskip("tabpfn.preprocessing.configs")
    monkeypatch.setitem(
        tabpfn._CLASS_RECIPES, "v3", tabpfn._CLASS_RECIPES["v3.5"]
    )
    preprocessors = tabpfn._RECIPES["v3"]["PREPROCESS_TRANSFORMS"]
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
        tabpfn._upstream_settings("v3", group, None, 6, True)[
            "PREPROCESS_TRANSFORMS"
        ][0]
        for group in _bagged_groups(6)
    ]
    assert found == expected
    # A regressor pairs them with its target transforms instead.
    assert [
        tabpfn._upstream_settings("v3", group, None, 6)[
            "PREPROCESS_TRANSFORMS"
        ][0]
        for group in _bagged_groups(6)
    ] != expected


def test_a_classifiers_settings_are_the_recipe_and_its_class_fields():
    (group, *_) = _bagged_groups(1)
    regression = tabpfn._upstream_settings("v3.5", group, 12.0, 1)
    on = tabpfn._upstream_settings("v3.5", group, 12.0, 1, True)
    off = tabpfn._upstream_settings("v3.5", group, 12.0, 1, False)
    assert on == {**regression, **tabpfn._CLASS_RECIPES["v3.5"]}
    assert off == {**on, "CLASS_SHIFT_METHOD": None}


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
@pytest.mark.parametrize("version", ["v3.5", "v3.5-fast"])
def test_tabpfn_classifies_as_upstream_on_the_pinned_weights(version):
    upstream = pytest.importorskip("tabpfn")
    X, labels = _classes(160, 4)
    model = lazy.TabPFNBarDistribution(
        version=version, n_estimators=2, device="cpu", progress=False
    ).fit(X[:120], labels[:120])
    reference = upstream.TabPFNClassifier(**model.regressor_.get_params())
    reference.fit(X[:120], np.searchsorted(model.classes_, labels[:120]))
    np.testing.assert_allclose(
        model.predict_proba(X[120:]),
        reference.predict_proba(X[120:]),
        rtol=0,
        atol=FLOAT32_ATOL,
    )


@pytest.mark.checkpoint
@pytest.mark.parametrize("version", ["v3.5", "v3.5-fast"])
def test_the_class_recipes_are_what_the_checkpoints_store(version):
    upstream = pytest.importorskip("tabpfn")
    path = tabpfn.path_for_tabpfn(
        _hub.get_checkpoint("tabpfn", version).download()
    )
    stored = upstream.TabPFNClassifier(
        model_path=path, device="cpu"
    ).get_inference_config()
    recipe = {**tabpfn._RECIPES[version], **tabpfn._CLASS_RECIPES[version]}
    fields = dataclasses.asdict(stored)
    fields["PREPROCESS_TRANSFORMS"] = tuple(fields["PREPROCESS_TRANSFORMS"])
    del recipe["SOFTMAX_TEMPERATURE"], recipe["OUTLIER_REMOVAL_STD"]
    assert {k: fields[k] for k in recipe} == recipe
    assert stored.SOFTMAX_TEMPERATURE == 1.0
    assert stored.AVERAGE_BEFORE_SOFTMAX is False
    assert tabpfn.TabPFNBarDistribution.max_classes[version] == 160


def _refuse(*args, **kwargs):
    """Stands in for loading, which a refusal must not reach."""
    raise AssertionError("loaded")


def test_a_tabpfn_version_without_a_classifier_names_those_with_one(
    monkeypatch,
):
    monkeypatch.setattr(
        tabpfn.TabPFNBarDistribution, "_import_backend", _refuse
    )
    X = np.random.default_rng(0).normal(size=(30, 2))
    with pytest.raises(
        NotImplementedError,
        match=r"TabPFN v3 does not .*TabPFN v3\.5 and v3\.5-fast classify\.",
    ):
        lazy.TabPFNBarDistribution(version="v3").fit(
            X, np.array(["a", "b", "c"] * 10)
        )


def test_the_class_limit_error_splits_a_backends_versions_by_classifier(
    monkeypatch,
):
    """A version without a classifier is listed with those still to come."""
    from lazy.models import _ensemble  # noqa: PLC0415 - only here.

    monkeypatch.setitem(tabpfn.TabPFNBarDistribution.max_classes, "v3", 20)
    found = _ensemble._class_alternatives(15, "limix", "v2")
    ready, _, planned = found.partition("These will too")
    assert "tabpfn at v3.5 or v3.5-fast (up to 160)" in ready
    assert "tabpfn at v3 (up to 20, unconfirmed)" in planned
    assert "v3 " not in ready.replace("v3.5", "")


def test_tabicls_class_api_check_passes_on_upstreams_code(tabicl_network):
    testing.backend_checks("tabicl", n_estimators=2)["class_api"]()


def test_tabpfns_class_api_check_passes_on_upstreams_code(tabpfn_network):
    testing.backend_checks("tabpfn", n_estimators=2)["class_api"]()


def test_the_class_api_check_takes_a_version_without_a_classifier_refusing():
    pytest.importorskip("tabpfn")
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
