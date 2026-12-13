# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""Seldon: the settings pinned here are upstream's, and so is the answer.

The behavioral contract runs on the fake upstream (tests/lazy/fakes/seldon.py)
in the conformance and bagging suites. Here the pinned settings are compared
with the configurations upstream ships, and, with the checkpoint, the
backend's answer with upstream's ``SeldonRegressor``.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

import lazy
from lazy.models import _hub
from lazy.models import _kumo_draws
from lazy.models import seldon

_CLASSIFIER_ONLY = {"class_shift", "average_logits", "softmax_temperature"}
"""The arguments of ``neuralk_oss.SeldonRecipe`` that a regressor ignores."""


@pytest.mark.parametrize("version", sorted(seldon._RECIPES))
def test_the_pinned_settings_are_the_packaged_regressors(version):
    neuralk = pytest.importorskip("neuralk_oss")
    from neuralk_oss.inference import _inference  # noqa: PLC0415

    config = _inference._read_config(
        _inference._CONFIGS / f"{version}-regressor.yaml"
    )
    pinned = seldon._RECIPES[version]
    assert config["checkpoint"] == version
    recipe = type(config["recipe"])
    arguments = {
        name
        for name in dir(recipe)
        if not name.startswith("_") and not callable(getattr(recipe, name))
    }
    assert arguments - _CLASSIFIER_ONLY == set(pinned["recipe"])
    assert {
        name: getattr(config["recipe"], name) for name in pinned["recipe"]
    } == pinned["recipe"]
    assert config["clip_margin"] == pinned["clip_margin"]
    assert config["amp"] is (pinned["autocast"] == "float16")
    defaults = inspect.signature(neuralk.SeldonRegressor).parameters
    for name in (
        "cudnn_attention",
        "query_chunk_size",
        "max_cache_gb",
    ):
        assert defaults[name].default == pinned[name], name


def test_the_private_upstream_names_lazy_calls_exist():
    """Lazy drives upstream's model behind its regressor, at neuralk-oss 0.4."""
    pytest.importorskip("neuralk_oss")
    from neuralk_oss.inference import _inference  # noqa: PLC0415

    assert callable(_inference.member_batch_size)
    assert callable(_inference._inference)


def test_upstream_trims_a_fifth_of_the_members_from_each_tail():
    """The module docstring's combination, which lazy leaves to upstream.

    lazy does not set the trim, so this pins upstream's value.
    """
    neuralk = pytest.importorskip("neuralk_oss")
    recipe = seldon._seldon_recipe(
        neuralk, seldon._SELDON_RECIPE, ("identity",), "latin"
    )
    steps = [
        step
        for step in recipe.output.processors["regression"].modules()
        if type(step).__name__ in ("SortQuantiles", "AverageEstimators")
    ]
    assert [type(step).__name__ for step in steps] == [
        "SortQuantiles",
        "AverageEstimators",
    ]
    assert steps[1].trim_fraction == 0.2


def test_every_random_step_of_the_recipe_draws_on_the_generator():
    neuralk = pytest.importorskip("neuralk_oss")
    recipe = seldon._seldon_recipe(
        neuralk,
        seldon._SELDON_RECIPE,
        seldon.SeldonQuantile.auto_tokens,
        "latin",
    )
    drawn = []
    for pipeline in (recipe.features, recipe.target, recipe.output):
        for step in pipeline.modules():
            if type(step).__name__ in _kumo_draws._STEPS:
                drawn.append(step)
    assert {type(step).__name__ for step in drawn} == set(_kumo_draws._STEPS)
    for step in drawn:
        assert type(step).__module__ == "lazy.models._kumo_draws"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_category_orders_are_upstreams_cpu_draws_on_any_device(device):
    pytest.importorskip("neuralk_oss")
    import sdm  # noqa: PLC0415 - neuralk-oss's dependency.
    import torch  # noqa: PLC0415 - neuralk-oss's dependency.

    from lazy.models import _kumo_draws  # noqa: PLC0415 - needs sdm.

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {
            f"c{j}": pd.Categorical(rng.integers(0, 3 + j, 12).astype(float))
            for j in range(3)
        }
    )
    table = sdm.TableTensor.from_pandas(
        df=frame, stypes=dict.fromkeys(frame, "categorical"), device="cpu"
    )
    ensemble = sdm.EnsembleTable.from_tables([table], (0,) * 6)
    theirs = sdm.processing.ShuffleCategories().fit_transform_ensemble(
        ensemble, generator=torch.Generator().manual_seed(7)
    )
    ours = _kumo_draws.ShuffleCategories().fit_transform_ensemble(
        ensemble.to(device), generator=torch.Generator().manual_seed(7)
    )
    for member in range(len(ensemble)):
        mine = ours[member].categorical
        assert mine.code.device.type == device
        assert torch.equal(mine.code.cpu(), theirs[member].categorical.code)


def _problem(categorical):
    """500 context rows and 100 queries, with missing values."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 4)) * [1, 2, 0.5, 3] + [0, 10, -3, 100]
    X[rng.random(X.shape) < 0.05] = np.nan
    y = np.nansum(X[:, :3], axis=1) + 0.3 * rng.normal(size=600) + 50.0
    frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    if categorical:
        frame["x4"] = pd.Categorical(rng.integers(0, 7, 600).astype(float))
    return frame[:500], y[:500], frame[500:]


@pytest.mark.checkpoint
@pytest.mark.parametrize("categorical", [False, True])
def test_the_default_path_is_upstreams_on_a_cpu(categorical):
    """The target is standardized in float64 here, in float32 upstream.

    On a 20-core Arm CPU, 4 members differed by up to 4.1e-6 of a row's
    0.001 to 0.999 spread, and 8 with a categorical column by 4.8e-6.
    """
    neuralk = pytest.importorskip("neuralk_oss")
    context, y, queries = _problem(categorical)
    n_members = 8 if categorical else 4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.PerformanceWarning)
        model = seldon.SeldonQuantile(
            n_estimators=n_members, device="cpu", random_state=3, progress=False
        ).fit(context, y)
    ours = np.asarray(model.predict_distribution(queries).locs)
    network = neuralk.Seldon.from_pretrained(
        _hub.get_checkpoint("seldon", "seldon").download(),
        task="regression",
        device="cpu",
    )
    upstream = neuralk.SeldonRegressor(
        network,
        n_estimators=n_members,
        device="cpu",
        random_state=model.handles_[0].seed,
        clip_margin=seldon._RECIPES["seldon"]["clip_margin"],
        recipe=neuralk.SeldonRecipe(half_shuffle=True),
    )
    stypes = {
        name: "categorical" if name == "x4" else "numerical" for name in context
    }
    upstream.fit(context, y, stypes=stypes)
    theirs = upstream.predict_quantiles(queries).astype(np.float64)
    spread = theirs[:, -1] - theirs[:, 0]
    assert np.max(np.abs(ours - theirs) / spread[:, None]) < 2e-5


@pytest.mark.checkpoint
def test_one_row_chunks_change_the_answer_by_rounding_alone():
    """On the CPU above, by 1.6e-6 of the spread; 7-row chunks not at all."""
    pytest.importorskip("neuralk_oss")
    context, y, queries = _problem(categorical=True)
    answers = []
    for size in (1, 8_192):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lazy.PerformanceWarning)
            model = seldon.SeldonQuantile(
                n_estimators=4, device="cpu", chunk_size=size, progress=False
            ).fit(context, y)
        answers.append(
            np.asarray(model.predict_distribution(queries[:30]).locs)
        )
    spread = answers[1][:, -1] - answers[1][:, 0]
    assert np.max(np.abs(answers[0] - answers[1]) / spread[:, None]) < 2e-5
