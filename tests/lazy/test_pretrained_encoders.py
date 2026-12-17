# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The pretrained encoders: their own code on fakes, and golden embeddings.

The fakes (``fakes/encoders.py``) stand in for what each encoder loads
from ``transformers`` and ``chronos``, so these tests need those packages
and run in the backends job. The golden test runs the real weights, on
request.
"""

import builtins
import dataclasses
from importlib import metadata
import itertools
import json
import sys
import types
import warnings

import fakes as backend_fakes
from fakes import encoders as fake_encoders
import golden_data
import numpy as np
import pandas as pd
from PIL import Image
import pytest
from sklearn import base as sklearn_base
from sklearn import exceptions

import lazy
from lazy import _steps as steps
from lazy import encoders
from lazy.encoders import _pretrained


def _needing_its_package(key):
    """``key`` as a test parameter, skipped without the package it needs.

    TiRex's package comes only with its own extra, which ``all`` leaves
    out.
    """
    modality, _, model = key.partition(":")
    encoder = encoders.get_encoder(modality).set_params(model=model)
    module = encoder._package().partition(".")[0]
    reason = f"{module}, which loads {key}, is not installed"
    skip = pytest.mark.skipif(
        not fake_encoders.installed(module), reason=reason
    )
    return pytest.param(key, marks=skip)


MODELS = [_needing_its_package(key) for key in sorted(encoders.CHECKPOINTS)]
"""Every pinned model, as ``"<modality>:<model>"``."""

GOLDEN_ATOL = {"image:dinov2-large": 5e-5}
"""Absolute tolerance of a model's golden embeddings, where not 1e-5.

``dinov2-large``, recorded on an AMD runner, moves by up to 2.1e-5 on an
Intel one (#564).
"""

PRETRAINED = {
    name: cls
    for name, cls in encoders.ENCODERS.items()
    if issubclass(cls, _pretrained.PretrainedEncoder)
}


def _encoder(key, **params):
    """The encoder of one pinned model, on the CPU, without the cache."""
    modality, _, model = key.partition(":")
    params = {"device": "cpu", "cache": False, **params}
    return encoders.get_encoder(modality, model=model, **params)


@pytest.fixture(name="fakes")
def _install_fakes(monkeypatch, tmp_path):
    """The fakes in place of the downloads and the upstream loaders.

    Returns:
        How many times each model's network loaded, by its key.
    """
    loads = fake_encoders.install(monkeypatch, tmp_path / "weights")
    lazy.clear_model_cache()
    yield loads
    lazy.clear_model_cache()


@pytest.mark.parametrize("key", MODELS)
def test_a_row_depends_on_its_item_alone_whatever_its_batch(fakes, key):
    items = golden_data.encoder_items()[key.partition(":")[0]]
    encoder = _encoder(key, batch_size=2)
    together = encoder.fit_transform(items)
    alone = [encoder.transform(items[i : i + 1]) for i in range(len(items))]
    reversed_ = encoder.transform(items[::-1])[::-1]
    np.testing.assert_allclose(np.vstack(alone), together, rtol=1e-6)
    np.testing.assert_allclose(reversed_, together, rtol=1e-6)
    assert np.abs(together).max() < fake_encoders.PAD / 10
    assert together.shape == (len(items), len(encoder.get_feature_names_out()))


@pytest.mark.parametrize("key", MODELS)
def test_the_network_loads_once_per_process_and_device(fakes, key):
    items = golden_data.encoder_items()[key.partition(":")[0]]
    for _ in range(3):
        _encoder(key).fit_transform(items)
    assert fakes[key] == 1


def test_the_cache_serves_an_embedding_without_the_network(fakes, tmp_path):
    items = golden_data.encoder_items()["text"]
    cache = tmp_path / "embeddings"
    rows = lazy.text.Pretrained(device="cpu", cache=cache).fit_transform(items)
    lazy.clear_model_cache()
    again = lazy.text.Pretrained(device="cpu", cache=cache).fit_transform(items)
    np.testing.assert_array_equal(again, rows)
    assert fakes["text:e5-small-v2"] == 1


def test_the_cache_is_keyed_by_version_and_weights_not_device():
    pytest.importorskip("transformers")
    identity = json.loads(lazy.text.Pretrained()._cache_identity())
    checkpoint = lazy.get_checkpoint("text")
    assert identity[:5] == [
        lazy.__version__,
        metadata.version("transformers"),
        metadata.version("torch"),
        checkpoint.repo_id,
        checkpoint.revision,
    ]
    cpu = lazy.text.Pretrained(device="cpu")
    assert cpu._cache_identity() == lazy.text.Pretrained()._cache_identity()
    other = lazy.text.Pretrained(model="bge-small-en-v1.5")
    assert other._cache_identity() != cpu._cache_identity()


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("e5-small-v2", "mean"),
        ("bge-small-en-v1.5", "first"),
        ("all-MiniLM-L6-v2", "mean"),
        ("Qwen3-Embedding-0.6B", "last"),
    ],
)
def test_text_is_pooled_as_its_model_says_and_scaled_to_unit_length(
    fakes, model, expected
):
    texts = ["a lazy model", "x " * 300]
    encoder = _encoder(f"text:{model}")
    rows = encoder.fit_transform(texts)
    np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1, rtol=1e-6)
    prefix = [6] if model == "e5-small-v2" else []  # "query:" is a word.
    codes = np.array([101, *prefix, 1, 4, 5, 102])
    inputs = np.cos(codes[:, None] * np.arange(1, encoder._width() + 1))
    states = np.tanh(inputs + inputs.mean(axis=0))
    # The first text is padded: its last token is not the batch's last.
    pooled = {
        "mean": states.mean(axis=0),
        "first": states[0],
        "last": states[-1],
    }[expected]
    np.testing.assert_allclose(
        rows[0], pooled / np.linalg.norm(pooled), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize(
    ("model", "patch"),
    [("chronos-t5-tiny", 1), ("chronos-bolt-small", 16), ("chronos-2", 16)],
)
def test_chronos_pools_the_observed_tokens_of_the_last_values(
    fakes, model, patch
):
    encoder = _encoder(f"time:{model}")
    context = encoder._recipe().context
    long = np.arange(10_000.0)
    gappy = [1.0, np.nan, 3.0, np.inf, 5.0]
    rows = encoder.fit_transform([long, long[-context:], gappy])
    np.testing.assert_allclose(rows[0], rows[1], rtol=1e-6)
    np.testing.assert_allclose(rows[2, -2:], [3, np.sqrt(8 / 3)])
    # The fake's token state is its mean value times a ramp to 1.
    tokens = [1.0, 3.0, 5.0] if patch == 1 else [3.0]
    expected = np.mean([*tokens, 3.0])
    assert rows[2, -3] == pytest.approx(expected)
    names = encoder.get_feature_names_out()
    assert list(names[-2:]) == ["time_pretrained_mean", "time_pretrained_scale"]


@pytest.mark.parametrize(
    "key", [key for key in MODELS if key.values[0].startswith("time:")]
)
def test_a_series_with_no_finite_value_is_a_missing_item(fakes, key):
    series = [np.arange(5.0), [np.nan, np.inf], np.arange(3.0)]
    encoder = _encoder(key)
    rows = encoder.fit_transform(series)
    assert np.isnan(rows[1]).all()
    np.testing.assert_array_equal(
        rows, encoder.transform([series[0], None, series[2]])
    )


@pytest.mark.parametrize(
    "key",
    [
        _needing_its_package(f"time:{model}")
        for model in ("timesfm-2.0-500m", "timesfm-2.5-200m", "timesfm-3.0")
    ],
)
def test_timesfm_pools_the_observed_patches_of_the_filled_series(fakes, key):
    encoder = _encoder(key)
    context = encoder._recipe().context
    long = np.arange(20_000.0)
    # Three patches of 32 values, the first padded on the left. The second
    # is all missing: filled in, read, and left out of the pooling.
    gappy = np.arange(70.0) ** 2
    gappy[6:38] = np.nan
    gappy[50] = np.inf
    rows = encoder.fit_transform([long, long[-context:], gappy])
    np.testing.assert_allclose(rows[0], rows[1], rtol=1e-6)
    known = np.isfinite(gappy)
    np.testing.assert_allclose(
        rows[2, -2:], [gappy[known].mean(), gappy[known].std()]
    )
    filled = np.interp(np.arange(70), np.flatnonzero(known), gappy[known])
    read = (filled - filled.mean()) / filled.std()
    # The fake's token state is the mean value it read times a ramp to 1,
    # plus the frequency indicator: 0, high frequency, for TimesFM 2.0.
    expected = np.mean([read[:6].mean(), read[38:].mean()])
    assert rows[2, -3] == pytest.approx(expected, rel=1e-5)


def test_tirex_normalizes_each_layers_mean_over_the_observed_patches(fakes):
    pytest.importorskip("tirex")
    encoder = _encoder("time:tirex")
    context = encoder._recipe().context
    long = np.arange(5_000.0)
    # Three patches of 32 values, the first padded on the left. The second
    # is all missing, and left out of the pooling.
    gappy = np.arange(70.0) ** 2
    gappy[6:38] = np.nan
    gappy[50] = np.inf
    rows = encoder.fit_transform([long, long[-context:], gappy])
    np.testing.assert_allclose(rows[0], rows[1], rtol=1e-6)
    known = np.isfinite(gappy)
    np.testing.assert_allclose(
        rows[2, -2:], [gappy[known].mean(), gappy[known].std()]
    )
    # The tokenizer scales the window by its own mean and deviation.
    observed = np.where(known, gappy, np.nan)
    read = (observed - gappy[known].mean()) / gappy[known].std()
    means = np.mean([np.nanmean(read[:6]), np.nanmean(read[38:])])
    # The fake's state of a patch in layer l is a ramp plus (l + 1) times
    # the mean value it read.
    layers = np.linspace(0, 1, 512) + means * np.arange(1, 13)[:, None]
    layers /= np.linalg.norm(layers, axis=1, keepdims=True)
    # A layer norm, whose epsilon is 1e-5.
    expected = (layers - layers.mean()) / np.sqrt(layers.var() + 1e-5)
    np.testing.assert_allclose(rows[2, :-2], expected.ravel(), atol=1e-6)


def test_timesfm_runs_on_transformers_without_chronos(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.setitem(sys.modules, "chronos", None)
    timesfm = lazy.time.Pretrained(model="timesfm-2.5-200m", device="cpu")
    timesfm.fit(golden_data.encoder_items()["time"])
    identity = json.loads(timesfm._cache_identity())
    assert identity[1:3] == [
        metadata.version("transformers"),
        metadata.version("torch"),
    ]


def test_trailing_padding_of_a_series_is_dropped_before_its_window(fakes):
    encoder = _encoder("time:chronos-t5-tiny")
    series = np.arange(300.0)
    padded = np.concatenate([[np.nan] * 5, series, [np.nan] * 2000])
    rows = encoder.fit_transform([series, padded])
    np.testing.assert_allclose(rows[1], rows[0])


def _cut_warnings(method, items):
    """The LazyWarnings that ``method(items)`` issues, as caught."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        method(items)
    return [w for w in caught if w.category is lazy.LazyWarning]


def test_a_series_longer_than_the_context_warns_once_per_call_cached_or_not(
    fakes, tmp_path
):
    # Chronos-T5 reads the last 512 values: the long series loses 75% of
    # its 2,048, and the padded one has 500 values between its NaNs.
    long = np.sin(np.arange(2048.0))
    padded = np.concatenate([[np.nan] * 100, np.arange(500.0), [np.nan] * 9])
    encoder = lazy.time.Pretrained(device="cpu", cache=tmp_path)
    for method in (encoder.fit_transform, encoder.transform):
        (caught,) = _cut_warnings(method, [padded, long, None])
        message = str(caught.message)
        assert "series, so it cuts 1 of the 2 items that are not" in message
        assert "drops up to 75% of one." in message
        assert "resample or bin the series" in message
        # The caller's line, past scikit-learn's wrapper of transform.
        assert caught.filename == __file__
    assert not _cut_warnings(encoder.transform, [padded, long[:512]])


@pytest.mark.parametrize("reducer", ["pca", "mlp"])
def test_a_pipelines_fit_points_its_cut_warning_at_the_callers_line(
    monkeypatch, tmp_path, reducer
):
    pytest.importorskip("torch")
    backend = backend_fakes.install("tabpfn", monkeypatch)(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    )
    fake_encoders.install(monkeypatch, tmp_path)
    generator = np.random.default_rng(4)
    curves = [generator.normal(size=600).cumsum() for _ in range(24)]
    X = pd.DataFrame({"curve": curves})
    y = np.array([curve[-1] for curve in curves])
    tab = lazy.Tabularizer(
        {"curve": _encoder("time:chronos-t5-tiny")},
        n_columns=3,
        remainder="drop",
        reducer=reducer,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # scikit-learn's Pipeline fits the steps through joblib's Memory.
        lazy.make_pipeline(tab, backend).fit(X, y)
    (cut,) = [w for w in caught if "so it cuts 24 of the 24" in str(w.message)]
    assert cut.filename == __file__


def test_a_share_just_below_all_is_floored_not_rounded_to_100_percent(
    fakes,
):
    encoder = lazy.time.Pretrained(device="cpu")
    with pytest.warns(lazy.LazyWarning, match=r"drops up to 99\.9% of one"):
        _pretrained.warn_of_cuts(encoder, np.array([0.0, 0.99996]), "", "")


def test_a_text_longer_than_its_model_reads_warns_once_per_call_cached_or_not(
    fakes, tmp_path
):
    # The fake reads a word as a token; E5 reads 512 tokens, of which the
    # prefix and the first and last take 3, so 509 of 1,018 words.
    long = " ".join(["word"] * 1018)
    short = " ".join(["word"] * 509)
    encoder = lazy.text.Pretrained(device="cpu", cache=tmp_path, batch_size=2)
    for method in (encoder.fit_transform, encoder.transform):
        (caught,) = _cut_warnings(method, [short, long, long[:9]])
        message = str(caught.message)
        assert "text, so it cuts 1 of the 3 items that are not" in message
        assert "drops up to 50% of one." in message
    lazy.clear_model_cache()
    # The cache serves the text; only the tokenizer loads to count it.
    assert len(_cut_warnings(encoder.transform, [long])) == 1
    assert fakes["text:e5-small-v2"] == 1
    assert not _cut_warnings(encoder.transform, [short, ""])


def test_texts_the_cache_serves_are_returned_when_the_tokenizer_cannot_load(
    fakes, tmp_path, monkeypatch
):
    texts = ["a short text", " ".join(["word"] * 1018)]
    encoder = lazy.text.Pretrained(device="cpu", cache=tmp_path)
    rows = encoder.fit_transform(texts)
    lazy.clear_model_cache()

    def offline(checkpoint, names):
        del checkpoint, names  # Unused: nothing can be fetched.
        raise OSError("offline")

    monkeypatch.setattr("lazy.models._hub.Checkpoint.download_files", offline)
    (caught,) = _cut_warnings(encoder.transform, texts)
    np.testing.assert_array_equal(encoder.transform(texts), rows)
    assert "could not load its tokenizer to count the tokens" in str(
        caught.message
    )
    assert "(offline)" in str(caught.message)


def test_a_subclass_loads_its_own_network(fakes):
    class _Again(lazy.text.Pretrained):
        """Loads the same weights, which must not come from the base's."""

    items = golden_data.encoder_items()["text"]
    lazy.text.Pretrained(device="cpu", cache=False).fit_transform(items)
    _Again(device="cpu", cache=False).fit_transform(items)
    assert fakes["text:e5-small-v2"] == 2


def test_an_rgba_array_is_read_as_its_rgb(fakes):
    rgba = np.random.default_rng(1).integers(0, 256, (6, 5, 4), dtype=np.uint8)
    encoder = lazy.image.Pretrained(device="cpu", cache=False)
    rows = encoder.fit_transform([rgba, rgba[:, :, :3]])
    np.testing.assert_array_equal(rows[0], rows[1])


def test_an_image_file_pillow_image_and_array_give_the_same_row(
    fakes, tmp_path
):
    rgb = np.random.default_rng(0).integers(0, 256, (6, 5, 3), dtype=np.uint8)
    path = tmp_path / "image.png"
    Image.fromarray(rgb).save(path)
    encoder = lazy.image.Pretrained(device="cpu", cache=False)
    with Image.open(path) as image:
        rows = encoder.fit_transform([rgb, path, str(path), image])
    np.testing.assert_allclose(rows, rows[:1].repeat(4, axis=0))


def test_images_stacked_together_embed_as_one_at_a_time(fakes, monkeypatch):
    rng = np.random.default_rng(3)
    # Two flux images of one shape, an 8-bit one, a grey one, a flux one.
    images = [
        rng.gamma(2.0, size=(9, 7, 3)),
        rng.gamma(2.0, size=(9, 7, 3)),
        rng.integers(0, 256, (9, 7, 3), dtype=np.uint8),
        rng.gamma(2.0, size=(6, 8)),
        rng.gamma(2.0, size=(9, 7, 3)),
    ]
    stacks = []
    stacked = lazy.image._stacks

    def spy(items):
        """The stacks, recording the rows of each."""
        for rows, *rest in stacked(items):
            stacks.append(rows)
            yield rows, *rest

    monkeypatch.setattr(lazy.image, "_stacks", spy)
    encoder = lazy.image.Pretrained(device="cpu", cache=False)
    together = encoder.fit_transform(images)
    assert stacks == [[0, 1], [2], [3], [4]]
    monkeypatch.setattr(lazy.image, "_STACK_BYTES", 1)
    alone = encoder.fit_transform(images)
    assert stacks[4:] == [[0], [1], [2], [3], [4]]
    # The matrix products batch differently: float rounding at most.
    np.testing.assert_allclose(together, alone, rtol=1e-6)


def test_an_8_bit_stack_moves_as_bytes_and_embeds_as_in_float64(
    fakes, monkeypatch
):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    images = [rng.integers(0, 256, (9, 7, 3), dtype=np.uint8) for _ in range(3)]
    images += [rng.integers(0, 256, (6, 8), dtype=np.uint8)]
    images += [rng.gamma(2.0, size=(9, 7, 3))]
    kinds = [
        (images.dtype, deep) for _, images, deep in lazy.image._stacks(images)
    ]
    assert kinds == [
        (torch.uint8, False),
        (torch.uint8, False),
        (torch.float64, True),
    ]
    encoder = lazy.image.Pretrained(device="cpu", cache=False)
    as_bytes = encoder.fit_transform(images)
    # The stacks as they were before: every image in float64 on the host.
    native = lazy.image._native

    def in_float64(item):
        """The image as before: float64 whatever its kind."""
        pixels, deep = native(item)
        return pixels.astype(float), deep

    monkeypatch.setattr(lazy.image, "_native", in_float64)
    np.testing.assert_array_equal(as_bytes, encoder.fit_transform(images))


def test_an_8_bit_image_without_pixels_is_refused():
    with pytest.raises(ValueError, match="must have pixels"):
        lazy.image._native(np.zeros((0, 4, 3), dtype=np.uint8))


def test_an_augmentation_shows_the_network_another_view(fakes):
    rng = np.random.default_rng(2)
    images = [rng.integers(0, 256, (5, 4, 3), dtype=np.uint8) for _ in range(3)]
    table = pd.DataFrame({"cutout": images})
    encoder = lazy.image.Pretrained(device="cpu", cache=False)
    turned = lazy.Tabularizer(
        {"cutout": [lazy.augment.Dihedral("rotate_90"), encoder]},
        n_columns=None,
        table="reduce",
        statistics=False,
    ).fit_transform(table)
    plain = encoder.fit_transform([np.rot90(image) for image in images])
    np.testing.assert_allclose(turned.to_numpy(), plain)
    assert not np.allclose(plain, encoder.transform(images))


def test_zoobot_reads_the_magnified_centre_in_the_unit_interval():
    torch = pytest.importorskip("torch")
    # A grey square of 1/1.2 of the side, inside a red frame.
    image = np.zeros((96, 120, 3))
    image[:, :, 0] = 255
    image[8:88, 20:100] = 51
    recipe = lazy.image.Pretrained.recipes["zoobot-encoder-convnext_nano"]
    pixels = recipe.pixels(torch.from_numpy(image)[None])[0].numpy()
    assert pixels.shape == (3, 224, 224)
    np.testing.assert_allclose(pixels[..., 2:-2, 2:-2], 0.2, rtol=1e-12)
    # The square ends at the frame: only its outermost pixels, which the
    # bilinear filter reads across the edge, show the red.
    red = pixels[0]
    for edge in (red[0], red[-1], red[:, 0], red[:, -1]):
        assert (edge > 0.25).all()


def _dense_resampling(n_in, span, n_out, resample):
    """The weights of :func:`lazy.image._resampling`, shape (n_out, n_in)."""
    weights = np.zeros((n_out, n_in))
    indices, values = lazy.image._resampling(n_in, *span, n_out, resample)
    weights[tuple(indices)] = values
    return weights


@pytest.mark.parametrize("model", sorted(lazy.image.Pretrained.recipes))
@pytest.mark.parametrize("shape", [(37, 90, 3), (300, 41)])
def test_the_pixels_are_the_resampled_image_clipped_and_normalized(
    model, shape
):
    torch = pytest.importorskip("torch")
    recipe = lazy.image.Pretrained.recipes[model]
    images = np.random.default_rng(8).uniform(0, 255, (2, *shape))
    rgb = images if images.ndim == 4 else np.stack([images] * 3, axis=-1)
    height, width = shape[:2]
    rows, columns = (
        _dense_resampling(
            n, recipe.span(n, min(height, width)), 224, recipe.resample
        )
        for n in (height, width)
    )
    across = np.clip(rgb.transpose(0, 3, 1, 2) @ columns.T, 0, 255)
    square = np.clip(rows @ across, 0, 255) / 255
    mean, std = (np.array(v)[:, None, None] for v in (recipe.mean, recipe.std))
    np.testing.assert_allclose(
        recipe.pixels(torch.from_numpy(images)).numpy(),
        (square - mean) / std,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("resample", ["bilinear", "bicubic"])
@pytest.mark.parametrize(
    "box", [(0, 0, 40, 48), (6.5, 9.625, 33.25, 41.5), (0, 12.5, 40, 30)]
)
def test_the_resampling_weights_are_pillows(resample, box):
    """Pillow's float images keep its weights unrounded.

    The spans are exact in float32, in which Pillow takes them; the rest
    differs by Pillow's float32 storage between its two passes.
    """
    filters = {"bilinear": Image.Resampling.BILINEAR}
    filters["bicubic"] = Image.Resampling.BICUBIC
    image = np.random.default_rng(5).uniform(0, 255, (48, 40))
    expected = Image.fromarray(image.astype(np.float32), "F").resize(
        (224, 200), filters[resample], box=box
    )
    rows = _dense_resampling(48, box[1::2], 200, resample)
    columns = _dense_resampling(40, box[::2], 224, resample)
    np.testing.assert_allclose(
        rows @ image @ columns.T, np.asarray(expected), rtol=0, atol=1e-4
    )


def test_an_image_that_is_not_8_bit_is_stretched_band_by_band():
    torch = pytest.importorskip("torch")
    ramp = np.linspace(-1.0, 3.0, 101)
    image = np.stack([ramp, 10 * ramp, np.full(101, 5.0)], axis=-1)[None]
    pixels, deep = lazy.image._raw(image)
    stretched, bounds = lazy.image.Pretrained()._stretched(
        torch.from_numpy(pixels)[None], deep
    )
    low, high = np.percentile(ramp, [1, 99])
    x = (ramp - low) / (high - low)
    expected = np.clip(np.arcsinh(20 * x) / np.arcsinh(20), 0, 1) * 255
    np.testing.assert_allclose(stretched[0, 0, :, 0], expected, rtol=1e-12)
    np.testing.assert_allclose(stretched[0, 0, :, 1], expected, rtol=1e-12)
    np.testing.assert_array_equal(stretched[0, 0, :, 2], 0)  # no contrast
    np.testing.assert_allclose(
        bounds[0], [[low, 10 * low, 5], [high, 10 * high, 5]], rtol=1e-12
    )
    grey, deep = lazy.image._raw(np.full((2, 2), 7, dtype=np.uint8))
    np.testing.assert_array_equal(grey, 7)
    assert not deep


@pytest.mark.parametrize(
    ("array", "message"),
    [
        (np.zeros((4, 4, 5, 1)), r"or \(height, width, bands\)"),
        (np.full((4, 4), np.nan), "all of them finite"),
    ],
)
def test_what_a_network_cannot_read_as_rgb_is_refused(array, message):
    with pytest.raises(ValueError, match=message):
        lazy.image._raw(array)


@pytest.mark.parametrize("stretch", ["item", "context"])
def test_brightness_and_colour_reach_the_embedding_under_each_stretch(
    fakes, stretch
):
    image = np.random.default_rng(3).lognormal(size=(16, 16, 3))
    items = [image, image * [2.0, 1.0, 1.0], 3 * image]
    encoder = _encoder("image:dinov2-with-registers-small", stretch=stretch)
    plain, redder, brighter = encoder.fit(items).transform(items)
    width = encoder._recipe().width
    if stretch == "context":
        assert not np.allclose(redder[:width], plain[:width])
        assert not np.allclose(brighter[:width], plain[:width])
        # Each band's mean and std scale with it; the fraction clipped grows.
        np.testing.assert_allclose(
            redder[width : width + 6],
            plain[width : width + 6] * np.tile([2, 1, 1], 2),
        )
        np.testing.assert_allclose(
            brighter[width : width + 6], 3 * plain[width : width + 6]
        )
        assert np.all(brighter[width + 6 :] > plain[width + 6 :])
        statistics = ("mean", "std", "clipped")
        names = []
        for name in statistics:
            names.extend(f"image_pretrained_{name}{band}" for band in range(3))
        assert list(encoder.get_feature_names_out()[width:]) == names
        return
    # The network reads one stretched image; the bounds tell them apart.
    np.testing.assert_allclose(redder[:width], plain[:width], atol=1e-6)
    np.testing.assert_allclose(brighter[:width], plain[:width], atol=1e-6)
    np.testing.assert_allclose(
        redder[width:], plain[width:] * [2, 1, 1, 2, 1, 1]
    )
    np.testing.assert_allclose(brighter[width:], 3 * plain[width:])
    bounds = ("low0", "low1", "low2", "high0", "high1", "high2")
    assert list(encoder.get_feature_names_out()[width:]) == [
        f"image_pretrained_{bound}" for bound in bounds
    ]


def test_the_context_stretch_takes_the_percentiles_of_the_contexts_pixels(
    fakes,
):
    generator = np.random.default_rng(8)
    fluxes = [
        generator.lognormal(size=shape) for shape in ((8, 8, 3), (6, 10, 3))
    ]
    # An image of NaN is missing, as None is, and sets no bound.
    nan = np.full((4, 4, 3), np.nan)
    items = [*fluxes, np.zeros((4, 4, 3), dtype=np.uint8), None, nan]
    encoder = _encoder("image:dinov2-with-registers-small", stretch="context")
    encoder.fit(items)
    pooled = np.concatenate([flux.reshape(-1, 3) for flux in fluxes])
    np.testing.assert_allclose(
        encoder.bounds_, np.percentile(pooled, [1, 99], axis=0)
    )
    # Another context gives other bounds, so other embeddings.
    other = sklearn_base.clone(encoder).fit(items[1:])
    assert other._cache_identity() != encoder._cache_identity()


@pytest.mark.parametrize(
    ("options", "cropped"),
    [
        ({"stretch": "item", "append": ()}, False),
        ({"stretch": "context"}, False),
        ({"stretch": "context", "append": ("low", "high")}, True),
        ({"stretch": "context", "append": ("mean",)}, False),
    ],
)
def test_a_crop_records_no_window_when_every_pixel_sets_the_stretch(
    fakes, options, cropped
):
    """Which statistics come from every pixel.

    At "item", a stretched image's bounds do; the mean, the std and the
    fraction clipped always do.
    """
    flux = np.random.default_rng(2).lognormal(size=(24, 16, 3))
    encoder = _encoder("image:dinov2-with-registers-small", **options)
    assert (encoder.fit([flux])._crop(flux.shape) is not None) == cropped


def _clipped(pixels, low, high):
    """The fraction of the flux above low that lies above high, by numpy."""
    return np.maximum(pixels - high, 0).sum(0) / np.maximum(
        pixels - low, 0
    ).sum(0)


@pytest.mark.parametrize("shape", [(12, 9, 3), (12, 9)])
def test_the_appended_statistics_are_numpys_on_the_raw_image(fakes, shape):
    generator = np.random.default_rng(11)
    images = [generator.lognormal(size=shape) for _ in range(3)]
    statistics = ("low", "high", "mean", "std", "clipped")
    encoder = _encoder(
        "image:dinov2-with-registers-small",
        stretch="context",
        append=statistics,
        stretch_percentiles=(5, 90),
    )
    columns = encoder.fit(images).transform(images)[:, -15:]
    pooled = np.concatenate([image.reshape(-1, *shape[2:]) for image in images])
    low, high = np.percentile(pooled, [5, 90], axis=0)
    np.testing.assert_allclose(
        encoder.bounds_, np.reshape([low, high], (2, -1)), rtol=1e-12
    )
    np.testing.assert_allclose(
        encoder.clipped_, np.atleast_1d(_clipped(pooled, low, high)), rtol=1e-12
    )
    for image, row in zip(images, columns, strict=True):
        pixels = image.reshape(-1, *shape[2:])
        expected = [
            low,
            high,
            pixels.mean(0),
            pixels.std(0),
            _clipped(pixels, low, high),
        ]
        # A grey image's band is repeated across RGB.
        np.testing.assert_allclose(
            row,
            np.concatenate([np.broadcast_to(one, 3) for one in expected]),
            rtol=1e-12,
        )


def test_an_8_bit_image_appends_its_statistics_and_nothing_clipped(fakes):
    image = np.random.default_rng(12).integers(0, 256, (10, 10, 3), np.uint8)
    encoder = _encoder(
        "image:dinov2-with-registers-small",
        append=("low", "high", "mean", "std", "clipped"),
    )
    row = encoder.fit([image]).transform([image])[0, -15:]
    pixels = image.reshape(-1, 3).astype(float)
    np.testing.assert_allclose(
        row,
        [*[0] * 3, *[255] * 3, *pixels.mean(0), *pixels.std(0), *[0] * 3],
        rtol=1e-12,
    )


def test_the_std_of_a_band_of_huge_values_does_not_overflow(fakes):
    base = np.random.default_rng(16).lognormal(size=(12, 9))
    huge = base * 2.0**660  # About 1e199: its squares overflow float64.
    key = "image:dinov2-with-registers-small"
    assert np.isfinite(_encoder(key).fit_transform([huge])).all()
    row = _encoder(key, append=("std",)).fit_transform([huge])[0, -3:]
    np.testing.assert_allclose(row, base.std() * 2.0**660, rtol=1e-12)


def test_a_band_of_one_value_gets_a_finite_gradient_through_its_std():
    torch = pytest.importorskip("torch")
    images = torch.ones((2, 6, 5, 3), dtype=torch.float64, requires_grad=True)
    bounds = torch.zeros((2, 2, 3), dtype=torch.float64)
    columns = lazy.image._band_statistics(images, bounds, ("std", "clipped"), 3)
    columns.sum().backward()
    np.testing.assert_array_equal(columns[:, :3].detach(), 0)
    assert torch.isfinite(images.grad).all()


def test_the_percentiles_and_the_softening_set_the_stretch():
    torch = pytest.importorskip("torch")
    ramp = np.linspace(-1.0, 3.0, 101)
    encoder = lazy.image.Pretrained(
        stretch_percentiles=(10, 80), stretch_softening=3.0
    )
    stretched, bounds = encoder._stretched(
        torch.from_numpy(ramp)[None, None], True
    )
    low, high = np.percentile(ramp, [10, 80])
    x = (ramp - low) / (high - low)
    expected = np.clip(np.arcsinh(3 * x) / np.arcsinh(3), 0, 1) * 255
    np.testing.assert_allclose(stretched[0, 0], expected, rtol=1e-12)
    np.testing.assert_allclose(bounds[0, :, 0], [low, high], rtol=1e-12)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"append": "mean"}, "a tuple of statistics"),
        ({"append": ("mean", "median")}, "at most once"),
        ({"append": ("mean", "mean")}, "at most once"),
        ({"stretch_percentiles": (99, 1)}, "in increasing order"),
        ({"stretch_percentiles": (1, 101)}, "in increasing order"),
        ({"stretch_percentiles": (1, 50, 99)}, "in increasing order"),
        ({"stretch_softening": 0.0}, "positive and finite"),
        ({"stretch_softening": "soft"}, "stretch_softening one"),
        ({"stretch_percentiles": ("low", 99)}, "two numbers"),
    ],
)
def test_a_stretch_it_cannot_apply_is_refused(fakes, options, message):
    encoder = _encoder("image:dinov2-with-registers-small", **options)
    with pytest.raises(ValueError, match=message):
        encoder.fit([np.ones((4, 4))])


def test_the_stretchs_defaults_keep_the_caches_filed_before_them(fakes):
    image = np.random.default_rng(13).lognormal(size=(8, 8))
    default = _encoder("image:dinov2-with-registers-small").fit([image])
    explicit = _encoder(
        "image:dinov2-with-registers-small",
        append=None,
        stretch_percentiles=(1, 99),
        stretch_softening=20.0,
    ).fit([image])
    assert explicit._cache_identity() == default._cache_identity()
    assert "append" not in default._cache_identity()
    other = sklearn_base.clone(default).set_params(stretch_percentiles=(2, 98))
    assert other.fit([image])._cache_identity() != default._cache_identity()


def test_a_change_of_append_reads_the_networks_embeddings_from_the_cache(
    fakes, tmp_path
):
    images = [*np.random.default_rng(14).lognormal(size=(3, 8, 8, 3)), None]
    encoder = _encoder("image:dinov2-with-registers-small", cache=tmp_path)
    first = encoder.fit(images).transform(images)
    calls = encoder._network().calls
    passes = len(calls)
    other = sklearn_base.clone(encoder).set_params(append=("mean", "clipped"))
    rows = other.fit(images).transform(images)
    assert len(calls) == passes
    width = encoder._recipe().width
    np.testing.assert_array_equal(rows[:, :width], first[:, :width])
    assert np.isnan(rows[3]).all()
    uncached = sklearn_base.clone(other).set_params(cache=False)
    np.testing.assert_array_equal(rows, uncached.fit(images).transform(images))


def test_the_cache_files_every_statistic_so_a_cached_call_stretches_nothing(
    fakes, tmp_path, monkeypatch
):
    images = list(np.random.default_rng(15).lognormal(size=(3, 8, 8)))
    encoder = _encoder("image:dinov2-with-registers-small", cache=tmp_path)
    rows = encoder.fit(images).transform(images)
    width = encoder._recipe().width
    files = sorted(tmp_path.rglob("*.npy"))
    assert {np.load(file).shape for file in files} == {(width + 15,)}
    every = sklearn_base.clone(encoder).set_params(
        append=("high", "low", "mean", "std", "clipped")
    )
    # Every image is filed: neither call reads one again.
    monkeypatch.setattr(lazy.image, "_stacks", None)
    np.testing.assert_array_equal(encoder.transform(images), rows)
    cached = every.fit(images).transform(images)
    np.testing.assert_array_equal(cached[:, width : width + 3], rows[:, -3:])
    np.testing.assert_array_equal(
        cached[:, width + 3 : width + 6], rows[:, -6:-3]
    )


def test_a_failed_context_fit_leaves_the_encoder_unfitted(fakes):
    encoder = _encoder("image:dinov2-with-registers-small", stretch="context")
    with pytest.raises(ValueError, match="one number of bands"):
        encoder.fit([np.ones((4, 4)), np.ones((4, 4, 3))])
    with pytest.raises(exceptions.NotFittedError):
        encoder.transform([np.ones((4, 4))])


@pytest.mark.parametrize(
    ("fitted", "given", "message"),
    [
        ([np.ones((4, 4)), np.ones((4, 4, 3))], None, "one number of bands"),
        ([np.ones((4, 4), np.uint8)], [np.ones((4, 4))], "for 0 bands"),
        ([np.ones((4, 4))], [np.ones((4, 4, 3))], "8-bit has 3$"),
    ],
)
def test_the_context_stretch_refuses_images_its_bounds_do_not_cover(
    fakes, fitted, given, message
):
    encoder = _encoder("image:dinov2-with-registers-small", stretch="context")
    with pytest.raises(ValueError, match=message):
        encoder.fit(fitted).transform(given)


def _bands_warnings(encoder, *calls):
    """The LazyWarnings that each call of ``encoder`` gives, as texts.

    Args:
        encoder: A fitted encoder.
        *calls: Columns of images, each one call of ``transform``.

    Returns:
        A list of the texts of each call's LazyWarnings.
    """
    texts = []
    for items in calls:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            encoder.transform(items)
        texts.append(
            [
                str(warning.message)
                for warning in caught
                if issubclass(warning.category, lazy.LazyWarning)
            ]
        )
    return texts


def _alone(encoder, images):
    """Each band of ``images`` embedded as a grey image of its own.

    Returns:
        A list, one per band, of the rows of the grey images.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        return [
            sklearn_base.clone(encoder)
            .fit([image[..., band] for image in images])
            .transform([image[..., band] for image in images])
            for band in range(images[0].shape[-1])
        ]


@pytest.mark.parametrize("stretch", ["item", "context"])
@pytest.mark.parametrize(
    ("bands", "n_bands"), [("auto", 4), ("auto", 5), ("each", 4), ("each", 3)]
)
def test_an_image_not_read_as_rgb_is_its_bands_embedded_alone_and_joined(
    fakes, stretch, bands, n_bands
):
    generator = np.random.default_rng(21)
    images = list(generator.lognormal(size=(3, 12, 10, n_bands)))
    encoder = _encoder(
        "image:dinov2-with-registers-small",
        bands=bands,
        stretch=stretch,
        append=("low", "high", "mean", "std", "clipped"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        rows = encoder.fit(images).transform(images)
    width = encoder._recipe().width
    alone = _alone(encoder, images)
    # The network's embedding of each band as a grey image, in band order.
    network = width * n_bands
    np.testing.assert_array_equal(
        rows[:, :network], np.hstack([one[:, :width] for one in alone])
    )
    # Each statistic of each band: the grey image's, whose band is
    # repeated, to the rounding of torch's sums, whose order the layout of
    # the bands sets.
    statistics = rows[:, network:].reshape(len(images), 5, n_bands)
    for band, one in enumerate(alone):
        np.testing.assert_allclose(
            statistics[:, :, band], one[:, width::3], rtol=1e-13, atol=0
        )
    names = list(encoder.get_feature_names_out())
    assert names[width - 1 : width + 1] == [
        f"image_pretrained_band0_{width - 1}",
        "image_pretrained_band1_0",
    ]
    assert names[network : network + n_bands + 1] == [
        *(f"image_pretrained_low{band}" for band in range(n_bands)),
        "image_pretrained_high0",
    ]
    assert rows.shape == (len(images), network + 5 * n_bands)


@pytest.mark.parametrize("stretch", ["item", "context"])
def test_a_grey_image_under_auto_is_rgb_of_its_band_without_warning(
    fakes, stretch
):
    """As before ``bands``, without triggering the multi-band warning."""
    generator = np.random.default_rng(22)
    grey = [generator.lognormal(size=(12, 10)) for _ in range(3)]
    grey.append(generator.integers(0, 256, (12, 10), dtype=np.uint8))
    rgb = [np.repeat(image[..., None], 3, axis=-1) for image in grey]
    key = "image:dinov2-with-registers-small"
    appended = ("low", "high", "mean", "std", "clipped")
    options = {"stretch": stretch, "append": appended}
    items = grey if stretch == "item" else grey[:3]
    auto = _encoder(key, **options).fit(items)
    as_rgb = _encoder(key, bands="rgb", **options).fit(rgb[: len(items)])
    assert _bands_warnings(auto, items) == [[]]
    rows = auto.transform(items)
    expected = as_rgb.transform(rgb[: len(items)])
    width = auto._recipe().width
    np.testing.assert_array_equal(rows[:, :width], expected[:, :width])
    # The statistics to the rounding of torch's sums, whose order the
    # layout of the bands sets.
    np.testing.assert_allclose(rows, expected, rtol=1e-13, atol=0)
    assert list(auto.get_feature_names_out()) == list(
        as_rgb.get_feature_names_out()
    )


def test_the_bands_warning_comes_once_per_call_and_only_at_auto(
    fakes, tmp_path
):
    generator = np.random.default_rng(23)
    four = list(generator.lognormal(size=(5, 8, 8, 4)))
    rgb = list(generator.lognormal(size=(2, 8, 8, 3)))
    grey = list(generator.lognormal(size=(3, 8, 8)))
    two = list(generator.lognormal(size=(2, 8, 8, 2)))
    key = "image:dinov2-with-registers-small"
    auto = _encoder(key, cache=tmp_path).fit(four)
    # The second call is served by the cache, and warns all the same.
    first, cached = _bands_warnings(auto, [*four, None], four)
    assert len(first) == len(cached) == 1
    assert "5 of the 5 images that are not missing" in first[0]
    each = _encoder(key, bands="each").fit(four)
    assert _bands_warnings(each, four) == [[]]
    assert _bands_warnings(_encoder(key).fit(rgb), rgb) == [[]]
    assert _bands_warnings(_encoder(key).fit(grey), grey) == [[]]
    two_warns = _bands_warnings(_encoder(key).fit(two), two)
    assert len(two_warns[0]) == 1 and "2 of the 2" in two_warns[0][0]


@pytest.mark.parametrize(
    ("options", "items", "message"),
    [
        ({"bands": "rgb"}, [np.ones((4, 4, 4))], "bands='rgb' reads an image"),
        ({"bands": "rgb"}, [np.ones((4, 4))], "of 3 bands as RGB; got an"),
        ({"bands": "grey"}, [np.ones((4, 4, 3))], "bands must be one of"),
        ({}, [np.ones((3, 32, 32))], r"looks like \(channels, height"),
        ({"bands": "each"}, [np.ones((4, 32, 32))], "move its channels last"),
    ],
)
def test_bands_it_cannot_read_are_refused_at_fit(
    fakes, options, items, message
):
    encoder = _encoder("image:dinov2-with-registers-small", **options)
    with pytest.raises(ValueError, match=message):
        encoder.fit(items)


def _of_bands(n_bands):
    """An image of ones of ``n_bands`` bands, of two axes for one."""
    return np.ones((6, 6)) if n_bands == 1 else np.ones((6, 6, n_bands))


@pytest.mark.parametrize(
    ("bands", "fitted", "given"),
    [("auto", 4, 3), ("auto", 3, 4), ("each", 3, 1), ("rgb", 3, 4)],
)
def test_an_image_that_gives_other_columns_than_fits_is_refused(
    fakes, bands, fitted, given
):
    encoder = _encoder("image:dinov2-with-registers-small", bands=bands)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        encoder.fit([_of_bands(fitted)])
        with pytest.raises(ValueError, match="bands"):
            encoder.transform([_of_bands(given)])


def test_bands_enter_the_cache_key_but_at_auto(fakes, tmp_path):
    """A cache filed before ``bands`` existed stays valid at "auto"."""
    images = list(np.random.default_rng(24).lognormal(size=(3, 8, 8, 4)))
    key = "image:dinov2-with-registers-small"
    auto = _encoder(key, cache=tmp_path).fit(images)
    identity = json.loads(auto._cache_identity())
    assert "bands" not in identity[-1]
    each = _encoder(key, bands="each", cache=tmp_path).fit(images)
    assert json.loads(each._cache_identity())[-1] == {
        **identity[-1],
        "bands": "each",
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        rows = auto.transform(images)
        calls = auto._network().calls
        passes = len(calls)
        np.testing.assert_array_equal(auto.transform(images), rows)
    assert len(calls) == passes
    # Each band is a pass of its own image: 4 of them per image.
    assert calls[-1][0][0] == 4 * len(images)


def test_a_channels_first_image_after_fit_is_refused(fakes):
    encoder = _encoder("image:dinov2-with-registers-small")
    encoder.fit([np.ones((32, 32, 3))])
    with pytest.raises(ValueError, match="move its channels last"):
        encoder.transform([np.ones((3, 32, 32))])


def test_an_8_bit_rgba_image_loses_its_alpha_before_an_augmentation(fakes):
    rng = np.random.default_rng(27)
    rgba = [rng.integers(0, 256, (6, 5, 4), dtype=np.uint8) for _ in range(3)]
    rgb = [image[:, :, :3] for image in rgba]
    rows = []
    for images in (rgba, rgb):
        encoder = lazy.image.Pretrained(device="cpu", cache=False)
        tabularizer = lazy.Tabularizer(
            {"cutout": [lazy.augment.Rescale(), encoder]},
            n_columns=None,
            table="reduce",
            statistics=False,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            table = pd.DataFrame({"cutout": images})
            rows.append(tabularizer.fit_transform(table).to_numpy())
        assert not [w for w in caught if "bands" in str(w.message)]
    np.testing.assert_array_equal(rows[0], rows[1])


def test_a_pickle_from_before_bands_reads_its_images_as_before(fakes):
    images = list(np.random.default_rng(25).lognormal(size=(3, 8, 8)))
    encoder = _encoder("image:dinov2-with-registers-small").fit(images)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        rows = encoder.transform(images)
        state = encoder.__getstate__()
        del state["bands"], state["n_bands_"]  # Neither existed before.
        old = lazy.image.Pretrained.__new__(lazy.image.Pretrained)
        old.__setstate__(state)
        assert old.bands == "auto"
        np.testing.assert_array_equal(old.transform(images), rows)


def test_a_band_embedded_alone_gets_its_own_gradient(fakes):
    torch = pytest.importorskip("torch")
    images = list(np.random.default_rng(26).lognormal(size=(2, 16, 12, 4)))
    encoder = _encoder("image:dinov2-with-registers-small", bands="each")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        forward, transform, gradient = _forward_and_transform(encoder, images)
    np.testing.assert_allclose(forward, transform, rtol=1e-6, atol=1e-6)
    _check_gradient(gradient)
    stacked = torch.tensor(encoder._stacked(images), requires_grad=True)
    embedding = encoder.forward(stacked)
    width = encoder._recipe().width
    for band in range(4):
        # Band b's embedding, and its bounds low<b> and high<b>.
        own = [*range(band * width, (band + 1) * width)]
        own += [4 * width + band, 4 * width + 4 + band]
        (grad,) = torch.autograd.grad(
            embedding[:, own].sum(), stacked, retain_graph=True
        )
        others = [b for b in range(4) if b != band]
        assert (grad[..., others] == 0).all()
        assert (grad[..., band].abs().sum(dim=(1, 2)) > 0).all()


_UNIMPORTABLE = "Could not import module 'CLIPVisionModelWithProjection'"


def _network_that_cannot_import(monkeypatch, torchvision_error):
    """``image.Pretrained._load`` failing as transformers fails.

    transformers stands in as a module of the network's class, whose
    loading raises transformers' own message; ``import torchvision``
    raises ``torchvision_error``, or loads as it does, if ``None``.
    Installed versions of torch and torchvision are pinned.
    """
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(CLIPVisionModelWithProjection=object),
    )

    def load(network, path):
        del network, path  # Unused: the load fails.
        raise ModuleNotFoundError(_UNIMPORTABLE)

    monkeypatch.setattr(_pretrained, "load_quietly", load)
    pytest.importorskip("torch")  # Loaded before its metadata is pinned.
    versions = {"torch": "2.15.0", "torchvision": "0.29.2"}
    installed = metadata.version

    def version(name):
        return versions[name] if name in versions else installed(name)

    monkeypatch.setattr(metadata, "version", version)
    if torchvision_error is not None:
        real_import = builtins.__import__

        def failing_import(name, *args, **kwargs):
            if name == "torchvision":
                raise torchvision_error
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", failing_import)
    return lazy.image.Pretrained(device="cpu", cache=False)


def test_a_torchvision_built_for_another_torch_is_named_with_its_fix(
    monkeypatch, tmp_path
):
    error = RuntimeError("operator torchvision::nms does not exist")
    encoder = _network_that_cannot_import(monkeypatch, error)
    with pytest.raises(ImportError) as caught:
        encoder._load(tmp_path, "cpu")
    message = str(caught.value)
    assert "torchvision 0.29.2 was built for another torch" in message
    assert "torch 2.15.0" in message
    assert "torchvision::nms does not exist" in message
    assert "Install the torchvision built for torch 2.15.0" in message
    assert "installation.html" in message
    assert str(caught.value.__cause__) == _UNIMPORTABLE


def test_a_network_that_cannot_import_without_torchvision_keeps_its_error(
    monkeypatch, tmp_path
):
    encoder = _network_that_cannot_import(monkeypatch, None)

    installed = metadata.version

    def version(name):
        if name == "torchvision":
            raise metadata.PackageNotFoundError(name)
        return installed(name)

    monkeypatch.setattr(metadata, "version", version)
    with pytest.raises(ModuleNotFoundError, match=_UNIMPORTABLE):
        encoder._load(tmp_path, "cpu")


def test_a_network_that_cannot_import_beside_a_sound_torchvision_keeps_it(
    monkeypatch, tmp_path
):
    pytest.importorskip("torchvision")
    encoder = _network_that_cannot_import(monkeypatch, None)
    with pytest.raises(ModuleNotFoundError, match=_UNIMPORTABLE):
        encoder._load(tmp_path, "cpu")


@pytest.mark.parametrize("name", sorted(PRETRAINED))
def test_each_modality_defaults_to_its_pretrained_encoder(name):
    cls = PRETRAINED[name]
    default = encoders.get_encoder(cls.modality)
    assert type(default) is cls
    assert default.cache is True


@pytest.mark.parametrize("name", sorted(PRETRAINED))
def test_an_unknown_model_is_refused_by_name(name):
    cls = PRETRAINED[name]
    with pytest.raises(lazy.UnknownNameError, match="unknown model 'large'"):
        cls(model="large").fit(golden_data.encoder_items()[cls.modality])


@pytest.mark.parametrize("name", sorted(PRETRAINED))
def test_a_missing_extra_is_named(monkeypatch, name):
    cls = PRETRAINED[name]
    monkeypatch.setitem(sys.modules, cls.package, None)
    with pytest.raises(ImportError, match=r"lazy-tfm\[encoders\]"):
        cls().fit(golden_data.encoder_items()[cls.modality])
    with pytest.raises(ImportError, match=rf"lazy\.{cls.modality}\.Pretrained"):
        cls().fit(golden_data.encoder_items()[cls.modality])


def test_a_missing_package_of_one_network_is_named_at_fit(monkeypatch):
    """Zoobot runs on timm as well as transformers."""
    monkeypatch.setitem(sys.modules, "timm", None)
    zoobot = lazy.image.Pretrained(model="zoobot-encoder-convnext_nano")
    with pytest.raises(ImportError, match=r"lazy-tfm\[encoders\]"):
        zoobot.fit(golden_data.encoder_items()["image"])


def test_zoobot_is_cached_by_the_versions_of_transformers_and_timm():
    pytest.importorskip("timm")
    zoobot = lazy.image.Pretrained(model="zoobot-encoder-convnext_nano")
    identity = json.loads(zoobot._cache_identity())
    assert identity[1:4] == [
        metadata.version("transformers"),
        metadata.version("timm"),
        metadata.version("torch"),
    ]


def test_an_image_is_cached_by_the_version_of_its_preprocessing():
    pytest.importorskip("transformers")
    identity = json.loads(lazy.image.Pretrained()._cache_identity())
    assert f"preprocessing {lazy.image._PREPROCESSING}" in identity


def test_only_a_framing_other_than_crop_enters_the_cache_key():
    """A cache filed before ``framing`` existed stays valid for "crop"."""
    pytest.importorskip("transformers")
    crop = json.loads(lazy.image.Pretrained()._cache_identity())
    pad = json.loads(lazy.image.Pretrained(framing="pad")._cache_identity())
    assert "framing" not in crop[-1]
    assert pad[-1] == {**crop[-1], "framing": "pad"}
    assert pad[:-1] == crop[:-1]
    # Framings give other embeddings, so attributions tell them apart.
    from lazy import _granularity  # noqa: PLC0415 - used here alone.

    assert _granularity.structure(
        lazy.image.Pretrained()
    ) != _granularity.structure(lazy.image.Pretrained(framing="pad"))


def test_the_default_image_encoder_is_clip_with_crop():
    encoder = encoders.get_encoder("image")
    assert isinstance(encoder, lazy.image.Pretrained)
    assert (encoder.model, encoder.framing) == ("clip-vit-base-patch16", "crop")


def test_native_framing_keeps_a_long_image_within_four_squares():
    recipe = lazy.image.Pretrained()._recipe()
    short, long = 4, 2000
    *_, n_short = recipe.axis(short, short, long, "native")
    *_, n_long = recipe.axis(long, short, long, "native")
    assert n_long <= 4 * recipe.side
    assert n_short >= recipe.patch


@pytest.mark.parametrize(
    "model", ["dinov2-with-registers-small", "zoobot-encoder-convnext_nano"]
)
def test_padding_keeps_the_columns_that_cropping_cuts(fakes, model):
    """A wide image: "crop" cuts its edges, "pad" reads every pixel."""
    items = _items(f"image:{model}")  # 40 by 52 pixels.
    edges = []
    for framing in ("crop", "pad"):
        encoder = _encoder(f"image:{model}", framing=framing)
        forward, transform, gradient = _forward_and_transform(encoder, items)
        np.testing.assert_allclose(forward, transform, rtol=1e-6, atol=1e-6)
        edges.append(gradient[:, :, [0, -1]].abs().sum(dim=(1, 2, 3)))
    assert (edges[0] == 0).all()
    assert (edges[1] > 0).all()


def test_padding_fills_the_square_with_the_colour_that_normalizes_to_0():
    torch = pytest.importorskip("torch")
    recipe = lazy.image.Pretrained.recipes["dinov2-with-registers-small"]
    image = torch.full((1, 40, 52, 3), 255.0)
    pixels = recipe.pixels(image, "pad")
    # 40 rows become round(224 * 40 / 52) = 172; 52 pad the rest, 26 a side.
    assert pixels.shape == (1, 3, 224, 224)
    assert (pixels[:, :, :26] == 0).all() and (pixels[:, :, -26:] == 0).all()
    assert (pixels[:, :, 26:-26] > 0).all()


@pytest.mark.parametrize(
    ("model", "columns", "settings"),
    [
        # 224 * 52 / 40 = 291.2: 21 patches of 14, or 18 of 16.
        ("dinov2-with-registers-small", 294, {}),
        ("clip-vit-base-patch16", 288, {"interpolate_pos_encoding": True}),
    ],
)
def test_native_framing_runs_the_network_at_the_images_aspect_ratio(
    fakes, model, columns, settings
):
    encoder = _encoder(f"image:{model}", framing="native")
    wide = _items(f"image:{model}")  # 40 by 52 pixels.
    tall = [np.swapaxes(image, 0, 1) for image in wide]
    rows = encoder.fit(wide).transform([wide[0], tall[0], wide[1]])
    calls = encoder._network().calls
    assert calls == [
        ((2, 3, 224, columns), settings),
        ((1, 3, columns, 224), settings),
    ]
    # Each image keeps its own size whatever else is in its batch.
    np.testing.assert_allclose(rows[1], encoder.transform([tall[0]])[0])
    forward, transform, gradient = _forward_and_transform(encoder, wide)
    np.testing.assert_allclose(forward, transform, rtol=1e-6, atol=1e-6)
    _check_gradient(gradient)


def test_an_unknown_framing_is_refused_at_fit(fakes):
    encoder = _encoder("image:dinov2-with-registers-small", framing="fill")
    with pytest.raises(ValueError, match="framing must be one of"):
        encoder.fit(_items("image:dinov2-with-registers-small"))


def test_native_framing_is_refused_for_a_network_of_one_input_size(
    fakes, monkeypatch
):
    key = "image:clip-vit-base-patch16"
    recipes = lazy.image.Pretrained.recipes
    square = dataclasses.replace(recipes["clip-vit-base-patch16"], patch=None)
    monkeypatch.setitem(recipes, "clip-vit-base-patch16", square)
    with pytest.raises(ValueError, match="framing='native' needs"):
        _encoder(key, framing="native").fit(_items(key))


def test_tirex_without_its_package_names_its_own_extra(monkeypatch):
    """tirex-ts is not open source, so the encoders extra leaves it out."""
    monkeypatch.setitem(sys.modules, "tirex", None)
    tirex = lazy.time.Pretrained(model="tirex")
    with pytest.raises(ImportError, match=r"lazy-tfm\[tirex\]"):
        tirex.fit(golden_data.encoder_items()["time"])


class _Unpinned(lazy.text.Pretrained):
    """Breaks the contract: a model with no pinned weights, and no device."""

    package = ""
    recipes = {**lazy.text.Pretrained.recipes, "tiny": None}

    def __init__(self, *, model="tiny", batch_size=64, cache=True):
        super().__init__(model=model, batch_size=batch_size, cache=cache)


def test_a_pretrained_encoder_needs_a_package_device_and_pinned_models(
    monkeypatch,
):
    monkeypatch.setattr(encoders.registry, "ENCODERS", {})
    with pytest.raises(TypeError, match="cannot be registered") as caught:
        encoders.register("unpinned", _Unpinned)
    for problem in (
        "package, which loads the weights, is not declared",
        "are not the models pinned for 'text'",
        "lacks the uniform parameter 'device'",
        "'model' defaults to 'tiny', not 'e5-small-v2'",
    ):
        assert problem in str(caught.value)


@pytest.mark.checkpoint
@pytest.mark.parametrize("key", MODELS)
def test_the_real_weights_give_the_golden_embeddings(key):
    with (
        np.load(golden_data.ENCODERS_PATH) as golden,
        golden_data.pinned_threads(),
    ):
        np.testing.assert_allclose(
            golden_data.embed(key),
            golden[key.replace(":", "__")],
            rtol=1e-4,
            atol=GOLDEN_ATOL.get(key, 1e-5),
        )


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    "key",
    [
        _needing_its_package(f"time:{model}")
        for model in (
            "timesfm-2.0-500m",
            "timesfm-2.5-200m",
            "timesfm-3.0",
            "tirex",
        )
    ],
)
def test_a_row_does_not_depend_on_a_longer_series_in_its_batch(key):
    """A batch pads each series to its longest, or to the context."""
    model = key.partition(":")[2]
    generator = np.random.default_rng(0)
    short = generator.normal(size=70).cumsum()
    long = generator.normal(size=1500).cumsum()
    encoder = lazy.time.Pretrained(model=model, device="cpu", cache=False)
    with golden_data.pinned_threads():
        alone = encoder.fit_transform([short])
        together = encoder.transform([short, long])[:1]
    # Measured: the rows differ by float32 rounding, at most 4.1e-5.
    np.testing.assert_allclose(together, alone, rtol=1e-4, atol=1e-4)


@pytest.mark.checkpoint
def test_tirex_pools_as_its_authors_embed_a_series():
    """TiRexEmbedding, in float32, is tirex-ts's own embedding."""
    torch = pytest.importorskip("torch")
    embedding = pytest.importorskip("tirex.models.embedding")
    encoder = lazy.time.Pretrained(model="tirex", device="cpu", cache=False)
    path = encoder._checkpoint().download()
    network = encoder._recipe().load(path, "cpu").float()
    reference = embedding.TiRexEmbedding.__new__(embedding.TiRexEmbedding)
    torch.nn.Module.__init__(reference)
    reference.model = network
    reference.batch_size = 512
    reference.data_augmentation = False
    series = golden_data.encoder_items()["time"][0]
    with torch.inference_mode():
        ours = encoder._recipe().pooled(network, [torch.tensor(series)])
        theirs = reference(
            torch.tensor(series, dtype=torch.float32)[None, None]
        )
    # Measured: identical in float32.
    np.testing.assert_allclose(
        ours.numpy(), theirs.numpy(), rtol=1e-6, atol=1e-6
    )


def _record_text_batch_shapes(monkeypatch, padding_side):
    """Records `(batch_size, seq_len)` of each `TextModel.__call__` forward."""
    monkeypatch.setattr(fake_encoders.Tokenizer, "padding_side", padding_side)
    shapes = []
    call = fake_encoders.TextModel.__call__

    def recording(self, inputs_embeds, attention_mask):
        shapes.append(tuple(inputs_embeds.shape[:2]))
        return call(
            self, inputs_embeds=inputs_embeds, attention_mask=attention_mask
        )

    monkeypatch.setattr(fake_encoders.TextModel, "__call__", recording)
    return shapes


@pytest.mark.parametrize(
    ("model", "side"),
    [("e5-small-v2", "right"), ("Qwen3-Embedding-0.6B", "left")],
)
def test_long_texts_are_split_into_passes_under_the_token_budget(
    fakes, monkeypatch, model, side
):
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    sizes = [1, 40, 3, 2, 38, 5, 4, 1]
    texts = [" ".join(rng.choice(["ab", "abc", "a"], n)) for n in sizes]
    shapes = _record_text_batch_shapes(monkeypatch, side)
    settings = {"model": model, "device": "cpu", "cache": False}
    default_enc = lazy.text.Pretrained(**settings)
    assert default_enc.get_params()["max_batch_tokens"] is None
    expected_cap = 4_096 if model == "Qwen3-Embedding-0.6B" else 32_768
    assert default_enc._max_batch_tokens() == expected_cap
    whole = default_enc.fit_transform(texts)
    # A first and a last token beside 40 words, and one for e5's prefix.
    assert shapes == [(8, 43 if model == "e5-small-v2" else 42)]
    shapes.clear()
    overridden = lazy.text.Pretrained(max_batch_tokens=8_192, **settings)
    assert overridden._max_batch_tokens() == 8_192
    split = lazy.text.Pretrained(max_batch_tokens=50, **settings).fit_transform(
        texts
    )
    # Each pass fits the budget, padded; the six short texts share one.
    assert all(n * length <= 50 for n, length in shapes) and len(shapes) == 3
    assert sorted(n for n, _ in shapes) == [1, 1, 6]
    # A padded state is 1e6, so pooling that read other padding would show;
    # the fake's mean over a text's tokens moves by float32 rounding.
    np.testing.assert_allclose(split, whole, rtol=1e-6, atol=1e-7)
    # A text longer than the budget is a pass of its own.
    shapes.clear()
    alone = lazy.text.Pretrained(max_batch_tokens=10, **settings).fit_transform(
        texts
    )
    assert all(n == 1 or n * length <= 10 for n, length in shapes)
    assert whole.dtype == alone.dtype == np.float64
    np.testing.assert_allclose(alone, whole, rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError, match="max_batch_tokens must be a posit"):
        lazy.text.Pretrained(max_batch_tokens=0, device="cpu").fit(texts)


def test_qwen3_default_token_budget_splits_batches_over_4096_tokens(
    fakes, monkeypatch
):
    pytest.importorskip("torch")
    shapes = _record_text_batch_shapes(monkeypatch, "left")
    long_texts = [" ".join(["word"] * 2_500), " ".join(["word"] * 2_500)]
    default_enc = lazy.text.Pretrained(
        model="Qwen3-Embedding-0.6B", device="cpu", cache=False
    )
    default_out = default_enc.fit_transform(long_texts)
    assert len(shapes) == 2 and all(n == 1 for n, _ in shapes)
    shapes.clear()
    overridden = lazy.text.Pretrained(
        model="Qwen3-Embedding-0.6B",
        device="cpu",
        cache=False,
        max_batch_tokens=8_192,
    )
    overridden_out = overridden.fit_transform(long_texts)
    assert len(shapes) == 1 and shapes[0][0] == 2
    np.testing.assert_allclose(
        default_out, overridden_out, rtol=1e-6, atol=1e-7
    )


# -- the forwards, on torch's autograd graph ----------------------------------

DIFFERENTIABLE = [
    _needing_its_package(key)
    for key in sorted(encoders.CHECKPOINTS)
    if key.startswith(("image:", "spectrum:"))
    or (
        key.startswith("time:")
        and not lazy.time.Pretrained.recipes[key.partition(":")[2]].quantized
    )
]
"""Each network whose embedding has a forward, as ``"<modality>:<model>"``."""

DIFFERENTIABLE_SERIES = [
    key for key in DIFFERENTIABLE if key.values[0].startswith("time:")
]
"""The networks of :data:`DIFFERENTIABLE` that read series."""


def _forward_and_transform(encoder, items):
    """An encoder's forward and transform of the same items.

    Returns:
        A tuple (forward, transform, gradient): the forward, a numpy array;
        the transform; and the gradient of a weighted sum of the forward
        in the items, shape (n_items, ...).
    """
    torch = pytest.importorskip("torch")
    stacked = encoder.fit(items)._stacked(items)
    tensor = torch.tensor(stacked, requires_grad=True)
    embedding = encoder.forward(tensor)
    weights = torch.tensor(
        np.random.default_rng(1).normal(size=embedding.shape[1])
    )
    (embedding * weights).sum().backward()
    return embedding.detach().numpy(), encoder.transform(items), tensor.grad


def _items(key):
    """Items of one shape for the modality of ``key``.

    Series: four of one length, one constant and one constant at first; the
    fourth opens with 40 equal values, more than a patch of TimesFM or
    TiRex, which normalize by the values up to each patch. Images: three
    8-bit RGB, the last of them with each channel constant.
    """
    generator = np.random.default_rng(2)
    if key.startswith("image:"):
        images = generator.integers(0, 256, (3, 40, 52, 3), dtype=np.uint8)
        images[2] = [[[10, 200, 90]]]
        return list(images)
    t = np.arange(70)
    return [
        np.sin(2 * np.pi * t / 25) + 0.1 * generator.normal(size=70),
        generator.normal(size=70).cumsum(),
        np.full(70, 2.5),
        np.append(np.full(40, -1.0), generator.normal(size=30).cumsum()),
    ]


def _check_gradient(gradient):
    """Asserts that each item's gradient is finite and not all zero."""
    assert gradient.isfinite().all()
    assert (gradient.reshape(len(gradient), -1).abs().sum(dim=1) > 0).all()


@pytest.mark.parametrize("key", DIFFERENTIABLE)
def test_a_forward_gives_what_transform_gives_and_has_gradients(fakes, key):
    forward, transform, gradient = _forward_and_transform(
        _encoder(key), _items(key)
    )
    np.testing.assert_allclose(forward, transform, rtol=1e-6, atol=1e-6)
    _check_gradient(gradient)


@pytest.mark.parametrize("stretch", ["item", "context"])
@pytest.mark.parametrize("shape", [(40, 52, 3), (40, 52)])
def test_a_forward_stretches_images_as_transform_does(fakes, stretch, shape):
    images = np.random.default_rng(4).lognormal(size=(3, *shape))
    encoder = _encoder("image:dinov2-with-registers-small", stretch=stretch)
    forward, transform, gradient = _forward_and_transform(encoder, list(images))
    np.testing.assert_allclose(forward, transform, rtol=1e-6, atol=1e-6)
    _check_gradient(gradient)


def test_an_image_forward_refuses_a_tensor_of_other_bands_than_fits(fakes):
    torch = pytest.importorskip("torch")
    encoder = _encoder("image:dinov2-with-registers-small")
    encoder.fit([np.ones((8, 8, 3))])
    with pytest.raises(steps.BarrierError, match="of 3 bands as fit's"):
        encoder.forward(torch.zeros((2, 8, 8, 4), dtype=torch.float64))


def _ragged():
    """Four series of other lengths, with gaps and trailing padding.

    The last is constant but for a gap.
    """
    generator = np.random.default_rng(6)
    gappy = generator.normal(size=70).cumsum()
    gappy[[10, 11, 40]] = np.nan
    trailing = np.append(generator.normal(size=50).cumsum(), [np.nan] * 2)
    steady = np.full(30, 1.0)
    steady[5] = np.inf
    return [gappy, generator.normal(size=45).cumsum(), trailing, steady]


@pytest.mark.parametrize("key", DIFFERENTIABLE_SERIES)
def test_a_forward_reads_padding_and_gaps_as_missing_values(fakes, key):
    encoder = _encoder(key)
    stacked = encoder.fit(_ragged())._stacked(_ragged())
    # Padded on the left to the longest, NaN where a value is missing.
    assert stacked.shape == (4, 70)
    assert np.isnan(stacked[1, :25]).all() and np.isnan(stacked[0, 10])
    forward, transform, gradient = _forward_and_transform(encoder, _ragged())
    np.testing.assert_allclose(forward, transform, rtol=1e-6, atol=1e-6)
    assert gradient.isfinite().all()
    missing = _tensor(np.isnan(stacked))
    assert (gradient[missing] == 0).all()
    assert (gradient.abs().sum(dim=1) > 0).all()


def _tensor(array):
    """``array`` as a torch tensor."""
    return pytest.importorskip("torch").from_numpy(array)


@pytest.mark.parametrize(
    "key", ["time:chronos-bolt-small", "image:dinov2-with-registers-small"]
)
def test_a_forward_runs_in_passes_of_at_most_batch_size_items(
    fakes, monkeypatch, key
):
    torch = pytest.importorskip("torch")
    encoder = _encoder(key, batch_size=3)
    passes = []
    embedded = type(encoder)._embedded

    def recorded(self, network, batch):
        passes.append(len(batch))
        return embedded(self, network, batch)

    monkeypatch.setattr(type(encoder), "_embedded", recorded)
    some = _items(key)
    items = [*some, *some, *some][:7]
    forward = encoder.fit(items).forward(torch.tensor(encoder._stacked(items)))
    assert passes == [3, 3, 1]
    np.testing.assert_allclose(forward.numpy(), encoder.transform(items))


def test_chronos_t5_is_a_barrier_to_gradients(fakes):
    torch = pytest.importorskip("torch")
    series = _items("time:chronos-t5-tiny")
    encoder = _encoder("time:chronos-t5-tiny").fit(series)
    barrier = steps.barrier("chronos", encoder)
    assert "Chronos-T5 reads each value as one of a set of tokens" in (
        barrier.reason
    )
    with pytest.raises(steps.BarrierError, match="Chronos-T5"):
        encoder.forward(torch.tensor(encoder._stacked(series)))


def test_tirex_scales_its_windows_as_its_tokenizer_does():
    torch = pytest.importorskip("torch")
    tirex = pytest.importorskip("tirex")
    context = torch.tensor(np.random.default_rng(3).normal(size=(3, 64)))
    context[:, :20] = np.nan
    context[1, 40] = np.nan
    context[2, 20:] = 2.5
    recipe = lazy.time.Pretrained.recipes["tirex"]
    tokenizer = tirex.models.patcher.PatchedTokenizer(recipe.patch)
    expected, _ = tokenizer.input_transform(context)
    torch.testing.assert_close(
        recipe._scaled(context), expected, equal_nan=True, rtol=0, atol=0
    )


@pytest.mark.parametrize("stretch", ["item", "context"])
def test_patches_of_8_bit_images_put_back_the_images_as_they_were(
    monkeypatch, tmp_path, stretch
):
    pytest.importorskip("torch")
    backend = backend_fakes.install("tabpfn", monkeypatch)(
        n_estimators=2, device="cpu", progress=False
    )
    fake_encoders.install(monkeypatch, tmp_path)
    generator = np.random.default_rng(5)
    images = generator.integers(0, 256, size=(30, 8, 8, 3), dtype=np.uint8)
    X = pd.DataFrame({"cutout": list(images)})
    y = images.mean(axis=(1, 2, 3))
    encoder = _encoder("image:dinov2-with-registers-small", stretch=stretch)
    tab = lazy.Tabularizer({"cutout": encoder}, n_columns=4)
    model = lazy.make_pipeline(tab, backend).fit(X[:24], y[:24])
    whole, patches = (
        lazy.interp.explain(
            model,
            X[24:],
            y[24:],
            method="permutation",
            n_repeats=1,
            **options,
        )
        for options in ({}, {"expand": {"cutout": ("elements", 4)}})
    )
    assert len(patches.feature_names) == 4
    np.testing.assert_allclose(patches.full_values, whole.full_values)


def test_a_gradient_reaches_each_value_of_a_series_through_its_network(
    monkeypatch, tmp_path
):
    generator = np.random.default_rng(4)
    curves = [generator.normal(size=40).cumsum() for _ in range(30)]
    X = pd.DataFrame({"curve": curves})
    y = np.array([curve[-1] for curve in curves])
    model = _series_pipeline(monkeypatch, tmp_path).fit(X[:24], y[:24])
    explanation = lazy.interp.explain(
        model, X[24:], y[24:], X[:24], y[:24], method="gradient"
    )
    assert explanation.feature_names == ("curve",)
    assert explanation.barriers == ()
    values = explanation.item_values["curve"]
    assert values.shape == (1, 6, 40)
    np.testing.assert_allclose(values.sum(axis=-1), explanation.values[..., 0])


def test_integrated_gradients_reach_series_of_other_lengths_with_gaps(
    monkeypatch, tmp_path
):
    generator = np.random.default_rng(7)
    curves = [
        generator.normal(size=generator.integers(20, 40)).cumsum()
        for _ in range(30)
    ]
    for curve in curves[::4]:
        curve[3] = np.nan
    # An explained series longer than every series of the context.
    curves[-1] = generator.normal(size=50).cumsum()
    X = pd.DataFrame({"curve": curves})
    y = np.array([np.nanmean(curve) for curve in curves])
    model = _series_pipeline(monkeypatch, tmp_path).fit(X[:24], y[:24])
    explanation = lazy.interp.explain(
        model,
        X[24:],
        y[24:],
        X[:24],
        y[:24],
        method="integrated_gradients",
        n_steps=128,
    )
    assert explanation.barriers == ()
    values = explanation.item_values["curve"]
    # Padded on the left to the longest series; padding and gaps get 0.
    assert values.shape == (1, 6, 50)
    for row, curve in enumerate(curves[24:]):
        own = values[:, row, 50 - len(curve) :]
        assert (values[:, row, : 50 - len(curve)] == 0).all()
        assert (own[:, np.isnan(curve)] == 0).all()
    np.testing.assert_allclose(values.sum(axis=-1), explanation.values[..., 0])
    # Completeness: a right Riemann sum of 128 steps is within 5% of the
    # largest gain.
    gained = explanation.full_values - explanation.base_values
    np.testing.assert_allclose(
        explanation.values.sum(axis=-1),
        gained,
        atol=0.05 * np.abs(gained).max(),
    )
    # The context's series too, with their padding and gaps.
    # TabPFN v3.5's ranks of the context rows stay exact.
    with pytest.warns(lazy.LazyWarning, match="exact ranks"):
        context = lazy.interp.explain_context(
            model, X[24:], y[24:], X[:24], y[:24], through_encoders=True
        )
    assert np.isfinite(context.values).all()


def test_padded_series_behind_an_augmentation_are_a_barrier(fakes):
    tab = lazy.Tabularizer(
        {
            "curve": [
                lazy.augment.Rescale(),
                _encoder("time:chronos-bolt-small"),
            ]
        },
        remainder="drop",
    )
    X = pd.DataFrame({"curve": _ragged()})
    tab.fit(X)
    _, through, barriers = tab._leaves(X, X, True, "tabularizer")
    assert through == [False]
    assert "its items are padded, or lack some elements" in barriers[0].reason


def _leaves_behind(augmentation, images):
    """Whether a column of images behind an augmentation passes a gradient.

    Returns:
        What the Tabularizer's leaves give: whether each column passes,
        and the barriers.
    """
    X = pd.DataFrame({"cutout": list(images)})
    tab = lazy.Tabularizer(
        {
            "cutout": [
                augmentation,
                _encoder("image:dinov2-with-registers-small"),
            ]
        },
        n_columns=None,
        remainder="drop",
    ).fit(X)
    _, through, barriers = tab._leaves(X, X, True, "tabularizer")
    return through, barriers


@pytest.mark.parametrize("augmentation", ["Crop", "Mask"])
@pytest.mark.parametrize("flux", [False, True])
def test_images_behind_a_crop_or_a_mask_pass_the_gradient(
    fakes, augmentation, flux
):
    """The forward stretches what the augmentation's forward gives."""
    generator = np.random.default_rng(9)
    images = generator.integers(0, 256, (4, 12, 10, 3), dtype=np.uint8)
    found = _leaves_behind(
        getattr(lazy.augment, augmentation)(), images / 7.0 if flux else images
    )
    assert found == ([True], [])


def test_8_bit_images_that_an_augmentation_makes_float_are_a_barrier(fakes):
    """The column's own images are 8-bit, but the encoder stretches."""
    generator = np.random.default_rng(9)
    images = generator.integers(0, 256, (4, 12, 10, 3), dtype=np.uint8)
    through, _ = _leaves_behind(lazy.augment.Rescale(), images)
    assert through == [False]


def test_chronos_normalizes_as_its_instance_norm_without_nan_gradients():
    torch = pytest.importorskip("torch")
    chronos_bolt = pytest.importorskip("chronos.chronos_bolt")
    context = torch.tensor(
        np.random.default_rng(8).normal(size=(4, 48)), dtype=torch.float32
    )
    context[:, :10] = np.nan
    context[1, 30] = np.nan
    context[2, 10:] = 2.5
    context[3] = np.nan
    for use_arcsinh in (False, True):
        upstream = chronos_bolt.InstanceNorm(use_arcsinh=use_arcsinh)
        masked = lazy.time._masked_norm(upstream)
        expected, (loc, scale) = upstream(context)
        leaf = context.clone().requires_grad_()
        found, (found_loc, found_scale) = masked(leaf)
        torch.testing.assert_close(
            found, expected, equal_nan=True, rtol=0, atol=0
        )
        torch.testing.assert_close(found_loc, loc, rtol=0, atol=0)
        torch.testing.assert_close(found_scale, scale, rtol=0, atol=0)
        torch.nan_to_num(found).sum().backward()
        assert leaf.grad.isfinite().all()
        assert (leaf.grad[context.isnan()] == 0).all()


def _series_pipeline(monkeypatch, tmp_path, **params):
    """A Tabularizer of Chronos-Bolt's fake before TabPFN's fake, unfitted.

    The Tabularizer keeps 3 columns, all the directions that the fake's
    embeddings span. ``params`` are more parameters of the backend's fake.
    """
    pytest.importorskip("torch")
    backend = backend_fakes.install("tabpfn", monkeypatch)(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
        **params,
    )
    # After the backend's, whose download the encoders' replaces.
    fake_encoders.install(monkeypatch, tmp_path)
    tab = lazy.Tabularizer(
        {"curve": _encoder("time:chronos-bolt-small")},
        n_columns=3,
        remainder="drop",
    )
    return lazy.make_pipeline(tab, backend)


def test_a_gradient_reaches_each_pixel_of_an_image_through_its_network(
    monkeypatch, tmp_path
):
    pytest.importorskip("torch")
    generator = np.random.default_rng(6)
    images = generator.integers(0, 256, (30, 12, 10, 3), dtype=np.uint8)
    X = pd.DataFrame({"cutout": list(images)})
    y = images.mean(axis=(1, 2, 3)) / 255
    backend = backend_fakes.install("tabpfn", monkeypatch)(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    )
    # After the backend's, whose download the encoders' replaces.
    fake_encoders.install(monkeypatch, tmp_path)
    tab = lazy.Tabularizer(
        {"cutout": _encoder("image:dinov2-with-registers-small")},
        n_columns=8,
        remainder="drop",
    )
    model = lazy.make_pipeline(tab, backend).fit(X[:24], y[:24])
    explanation = lazy.interp.explain(
        model, X[24:], y[24:], X[:24], y[:24], method="gradient"
    )
    assert explanation.feature_names == ("cutout",)
    assert explanation.barriers == ()
    values = explanation.item_values["cutout"]
    assert values.shape == (1, 6, 12, 10, 3)
    np.testing.assert_allclose(
        values.sum(axis=(-3, -2, -1)), explanation.values[..., 0]
    )


def test_an_explanation_records_the_pixels_a_networks_crop_reads(
    monkeypatch, tmp_path
):
    pytest.importorskip("torch")
    generator = np.random.default_rng(7)
    images = generator.integers(0, 256, (20, 24, 16, 3), dtype=np.uint8)
    X = pd.DataFrame({"cutout": list(images)})
    y = images.mean(axis=(1, 2, 3)) / 255
    backend = backend_fakes.install("tabpfn", monkeypatch)(
        n_estimators=2,
        device="cpu",
        progress=False,
        transforms=("none",),
        outlier_threshold=None,
    )
    # After the backend's, whose download the encoders' replaces.
    fake_encoders.install(monkeypatch, tmp_path)
    tab = lazy.Tabularizer(
        {"cutout": _encoder("image:dinov2-with-registers-small")},
        n_columns=4,
        remainder="drop",
        table="reduce",
        statistics=False,
    )
    model = lazy.make_pipeline(tab, backend).fit(X[:16], y[:16])
    explanation = lazy.interp.explain(
        model, X[16:], y[16:], X[:16], y[:16], method="gradient"
    )
    # The central square of a tall image: rows 3 to 20 reach the network.
    assert explanation.crops == {"cutout": ((3, 21), (0, 16))}
    rows = np.abs(explanation.item_values["cutout"]).sum(axis=(0, 1, 3, 4))
    assert (rows[:3] == 0).all() and (rows[21:] == 0).all()
    assert (rows[3:21] > 0).all()
    # A mask leaves each pixel at its place, and the window with it; a
    # turn moves the pixels, and no window is recorded.
    encoder = tab.columns["cutout"]
    for augmentation, crops in (
        (lazy.augment.Mask(), explanation.crops),
        (lazy.augment.Dihedral(), None),
    ):
        tab.set_params(columns={"cutout": [augmentation, encoder]})
        model.fit(X[:16], y[:16])
        behind = lazy.interp.explain(
            model, X[16:], y[16:], X[:16], y[:16], method="gradient"
        )
        assert behind.crops == crops
    # A block of statistics reads every pixel, so no window is recorded.
    tab.set_params(columns={"cutout": encoder}, statistics=True)
    model.fit(X[:16], y[:16])
    beside = lazy.interp.explain(
        model, X[16:], y[16:], X[:16], y[:16], method="gradient"
    )
    assert beside.crops is None
    # So it is with the defaults, which give each column of images a block.
    default = lazy.make_pipeline(
        lazy.Tabularizer({"cutout": encoder}, n_columns=4, remainder="drop"),
        backend,
    ).fit(X[:16], y[:16])
    assert list(default[0].statistics_) == ["cutout"]
    by_default = lazy.interp.explain(
        default, X[16:], y[16:], X[:16], y[:16], method="gradient"
    )
    assert by_default.crops is None


@pytest.mark.parametrize("bands", [1, 3, 4])
@pytest.mark.parametrize(
    ("stretch", "moved"),
    [("item", ("low", "high")), ("context", ("clipped",))],
)
def test_beside_a_block_what_the_stretch_removes_joins_the_block(
    fakes, bands, stretch, moved
):
    # What Statistics lacks of what the stretch removes, the bounds at
    # "item" and the fraction clipped at "context", joins the block: one
    # column per band, a grey image's band repeated as RGB's three.
    shape = (12, 8, 8) if bands == 1 else (12, 8, 8, bands)
    images = list(np.random.default_rng(16).lognormal(size=shape))
    X = pd.DataFrame({"cutout": images})
    encoder = _encoder("image:dinov2-with-registers-small", stretch=stretch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        tab = lazy.Tabularizer(
            {"cutout": encoder}, statistics=True, n_columns=None
        ).fit(X)
    width = encoder._recipe().width * (4 if bands == 4 else 1)
    assert tab.encoders_["cutout"].append == moved
    assert tab.statistics_["cutout"].n_channels == bands
    stretched = [
        f"stretch_{name}{band}"
        for name, band in itertools.product(moved, range(max(bands, 3)))
    ]
    statistics = lazy.image.Statistics(n_channels=bands).fit(images)
    block = [
        f"cutout__statistics__{name.removeprefix('image_statistics_')}"
        for name in [*stretched, *statistics.get_feature_names_out()]
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lazy.LazyWarning)
        out = tab.transform(X)
        # The network's columns and the stretch's are the encoder's alone.
        alone = sklearn_base.clone(encoder).set_params(append=moved)
        rows = alone.fit(images).transform(images)
    assert list(out.columns[width:]) == block
    np.testing.assert_array_equal(out.iloc[:, :width], rows[:, :width])
    np.testing.assert_array_equal(out[block[: len(stretched)]], rows[:, width:])
    np.testing.assert_array_equal(
        out[block[len(stretched) :]], statistics.transform(images)
    )


def test_beside_a_block_an_append_given_stays_and_alone_none_changes(fakes):
    images = list(np.random.default_rng(16).lognormal(size=(12, 8, 8)))
    X = pd.DataFrame({"cutout": images})
    encoder = _encoder("image:dinov2-with-registers-small")
    width = encoder._recipe().width
    given = sklearn_base.clone(encoder).set_params(append=("mean",))
    kept = lazy.Tabularizer(
        {"cutout": given}, statistics=True, n_columns=None
    ).fit(X)
    assert kept.encoders_["cutout"].append == ("mean",)
    names = kept.get_feature_names_out()
    assert names[width] == "cutout__image_pretrained_mean0"
    assert names[width + 3] == "cutout__statistics__mean0"
    # The encoder given is not changed, and alone appends as before.
    lazy.Tabularizer({"cutout": encoder}, statistics=True, n_columns=None).fit(
        X
    )
    assert encoder.append is None
    assert encoder.fit(images).transform(images).shape[1] == width + 6


def _forward_cases():
    """The networks with a forward, each with the items to check it on."""
    cases = []
    for keys, items in (
        (DIFFERENTIABLE, "one shape"),
        (DIFFERENTIABLE_SERIES, "ragged"),
    ):
        for key in keys:
            name = key.values[0]
            cases.append(
                pytest.param(name, items, marks=key.marks, id=f"{name}-{items}")
            )
    return cases


@pytest.mark.checkpoint
@pytest.mark.parametrize(("key", "items"), _forward_cases())
def test_the_real_weights_give_a_forward_equal_to_transform(key, items):
    encoder = _encoder(key)
    items = _items(key) if items == "one shape" else _ragged()
    stacked = encoder.fit(items)._stacked(items)
    with golden_data.pinned_threads():
        forward, transform, gradient = _forward_and_transform(encoder, items)
    np.testing.assert_allclose(forward, transform, rtol=1e-5, atol=1e-5)
    assert (gradient[_tensor(np.isnan(stacked))] == 0).all()
    _check_gradient(gradient)


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    "key",
    [
        key
        for key in DIFFERENTIABLE_SERIES
        if lazy.time.Pretrained.recipes[key.values[0][5:]].context <= 8192
    ],
)
def test_a_constant_window_of_a_varying_series_has_a_finite_gradient(key):
    """The network normalizes the window it reads, not the whole series."""
    context = lazy.time.Pretrained.recipes[key.partition(":")[2]].context
    walk = np.random.default_rng(5).normal(size=context + 30).cumsum()
    steady = np.append(walk[:30], np.full(context, 2.0))
    with golden_data.pinned_threads():
        forward, transform, gradient = _forward_and_transform(
            _encoder(key), [steady, walk]
        )
    np.testing.assert_allclose(forward, transform, rtol=1e-5, atol=1e-5)
    assert gradient.isfinite().all()


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    "model",
    [
        model
        for model, recipe in lazy.image.Pretrained.recipes.items()
        if recipe.zoom is None
    ],
)
def test_images_are_preprocessed_as_the_pinned_processor_does(model):
    """It differs only by the processor's rounding to 8 bits.

    Pillow rounds each of its two passes to 8 bits, by at most half a
    level, and the bicubic kernel's weights of the second pass add up to
    at most 1.25 in absolute value: at most 1.125 levels in all, and
    float32 rounding.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    path = encoders.CHECKPOINTS[f"image:{model}"].download()
    processor = transformers.AutoImageProcessor.from_pretrained(
        path, backend="pil"
    )
    recipe = lazy.image.Pretrained.recipes[model]
    generator = np.random.default_rng(7)
    for shape in [(48, 40, 3), (31, 97, 3), (300, 457, 3), (224, 224, 3)]:
        image = generator.integers(0, 256, shape, dtype=np.uint8)
        expected = processor(images=[image], return_tensors="pt")
        pixels = recipe.pixels(torch.from_numpy(image[None] / 1.0))[0]
        std = torch.tensor(recipe.std)[:, None, None]
        levels = (pixels - expected["pixel_values"][0]) * std * 255
        assert levels.abs().max() <= 1.13


# -- the forward of text, through the tokens' input embeddings ---------------

TEXT = [f"text:{model}" for model in lazy.text.Pretrained.recipes]
"""Each network of text, as ``"<modality>:<model>"``."""

TEXTS = ["a lazy model", "frozen tabular foundation models of rows", "", "x"]
"""Texts of other lengths, one of no word."""


def _own(encoder, texts, length):
    """Which positions of each stacked text are the text's own tokens."""
    own = np.zeros((len(texts), length), dtype=bool)
    for row, text in enumerate(texts):
        spans = encoder.token_spans(text)
        own[row, : len(spans)] = spans[:, 0] >= 0
    return own


@pytest.mark.parametrize("key", TEXT)
def test_a_text_forward_gives_what_transform_gives_for_other_lengths(
    fakes, key
):
    encoder = _encoder(key, batch_size=3)
    stacked = encoder.fit(TEXTS)._stacked(TEXTS)
    prefix = 1 if key == "text:e5-small-v2" else 0  # "query:" is a word.
    # Padded on the right with NaN to the longest, its first and last token.
    assert stacked.shape == (4, 8 + prefix, encoder._width())
    assert np.isnan(stacked[0, 5 + prefix :]).all()
    assert np.isfinite(stacked[1]).all()
    forward, transform, gradient = _forward_and_transform(encoder, TEXTS)
    np.testing.assert_allclose(forward, transform, rtol=1e-6, atol=1e-6)
    assert gradient.isfinite().all()
    assert (gradient[_tensor(np.isnan(stacked))] == 0).all()
    own = _tensor(_own(encoder, TEXTS, stacked.shape[1]))
    assert (gradient.abs().sum(dim=2)[own] > 0).all()


def test_a_text_forward_refuses_what_its_stack_would_not_give(fakes):
    torch = pytest.importorskip("torch")
    encoder = _encoder("text:bge-small-en-v1.5").fit(TEXTS)
    stacked = torch.tensor(encoder._stacked(TEXTS))
    gap = stacked.clone()
    gap[1, 2] = np.nan  # A token after padding.
    partial = stacked.clone()
    partial[1, 2, 0] = np.nan
    for items in (stacked[..., :5], stacked[:, :, 0], gap, partial):
        with pytest.raises(steps.BarrierError, match="input embeddings"):
            encoder.forward(items)


def test_a_texts_baseline_pads_its_own_tokens_and_keeps_the_rest(fakes):
    encoder = _encoder("text:e5-small-v2")
    text = "lazy  models, frozen"
    spans = encoder.token_spans(text)
    # The first token, the prefix "query:" and the last are not the text's.
    np.testing.assert_array_equal(
        spans, [[-1, -1], [-1, -1], [0, 4], [6, 13], [14, 20], [-1, -1]]
    )
    stacked = encoder._stacked([text, "a"])
    baseline = encoder._baseline([text, "a"], stacked)
    assert baseline.dtype == stacked.dtype == np.float32
    own = np.zeros(stacked.shape[:2], dtype=bool)
    own[0, 2:5] = own[1, 2] = True
    np.testing.assert_array_equal(baseline[~own], stacked[~own])
    padding = encoder._looked_up(np.array([0]))
    np.testing.assert_array_equal(baseline[own], np.repeat(padding, 4, 0))


def test_word_values_sum_each_words_tokens(fakes):
    encoder = _encoder("text:bge-small-en-v1.5")
    words, sums = encoder.word_values("lazy  models", [9.0, 1.0, 2.0, 9.0, 0])
    assert words == ["lazy", "models"]
    np.testing.assert_array_equal(sums, [1.0, 2.0])
    with pytest.raises(ValueError, match="one per token of the text, at"):
        encoder.word_values("lazy models", [1.0, 2.0])


def test_word_values_give_a_token_to_the_word_of_its_first_visible_character(
    monkeypatch,
):
    # As a SentencePiece tokenizer gives them: a token may start with the
    # space before its word, or be whitespace alone.
    spans = np.array(
        [[-1, -1], [0, 2], [2, 4], [4, 6], [6, 13], [13, 15], [-1, -1]]
    )
    monkeypatch.setattr(
        lazy.text.Pretrained, "token_spans", lambda self, text: spans
    )
    encoder = lazy.text.Pretrained()
    values = [100.0, 1.0, 2.0, 4.0, 8.0, 16.0, 100.0, 1000.0]
    words, sums = encoder.word_values("  lazy models  ", values)
    assert words == ["lazy", "models"]
    np.testing.assert_array_equal(sums, [7.0, 24.0])
    words, sums = encoder.word_values("   ", values)
    assert words == [] and sums.shape == (0,)
    with pytest.raises(ValueError, match="must be 1-D"):
        encoder.word_values("lazy", [values])


def test_a_leafs_own_baselines_replace_the_context_mean():
    queries, context = np.ones((2, 3)), np.zeros((4, 3))
    leaf = steps.Leaf(("a",), queries, context, baselines=-queries)
    plain = steps.Leaf(("a",), queries, context + 1)
    origins = lazy.interp._origins([leaf, plain], None)
    np.testing.assert_array_equal(origins[0], -queries)
    np.testing.assert_array_equal(origins[1], np.ones((2, 3)))
    origins = lazy.interp._origins([plain], None, context=True)
    np.testing.assert_array_equal(origins[0], np.ones((4, 3)))


@pytest.mark.parametrize("context_rows", [False, True])
def test_a_leaf_of_texts_has_the_baselines_of_the_side_it_differentiates(
    fakes, context_rows
):
    X = pd.DataFrame({"note": ["a lazy model", "x"]})
    context = pd.DataFrame({"note": ["frozen tabular foundation models", "y"]})
    tab = lazy.Tabularizer(
        {"note": _encoder("text:bge-small-en-v1.5")}, remainder="drop"
    ).fit(context)
    (leaf,), through, _ = tab._leaves(X, context, True, "t", context_rows)
    assert through == [True]
    side = context if context_rows else X
    expected = tab.encoders_["note"]._stacked(side["note"])
    if context_rows:
        # Stacked together with the rows to explain, to one length.
        assert leaf.context.shape == (2, 6, 384)
    else:
        assert leaf.context is None and leaf.queries.shape == (2, 5, 384)
    assert (
        leaf.baselines.shape
        == (leaf.context if context_rows else leaf.queries).shape
    )
    np.testing.assert_array_equal(
        leaf.baselines[:, : expected.shape[1]],
        tab.encoders_["note"]._baseline(side["note"], expected),
    )


def _text_pipeline(monkeypatch, tmp_path, models=("e5-small-v2",), **params):
    """A Tabularizer of a text fake before TabPFN's fake, unfitted.

    With several models, an ensemble of one such pipeline per model, each
    seeded on its own. ``params`` are more parameters of the backend's fake.
    """
    pytest.importorskip("torch")
    backend = backend_fakes.install("tabpfn", monkeypatch)
    # After the backend's, whose download the encoders' replaces.
    fake_encoders.install(monkeypatch, tmp_path)
    pipes = [
        lazy.make_pipeline(
            lazy.Tabularizer(
                {"note": _encoder(f"text:{model}")},
                n_columns=8,
                remainder="drop",
            ),
            backend(
                n_estimators=2,
                device="cpu",
                progress=False,
                transforms=("none",),
                outlier_threshold=None,
                random_state=seed,
                **params,
            ),
        )
        for seed, model in enumerate(models)
    ]
    if len(pipes) == 1:
        return pipes[0]
    return lazy.LazyEnsembleModel(pipes, pooling="geometric")


def _notes(n=30, seed=9):
    """Texts of one to five words, and a target, their length."""
    generator = np.random.default_rng(seed)
    vocabulary = np.array(["a", "lazy", "frozen", "tabular", "model", "of"])
    notes = [
        " ".join(generator.choice(vocabulary, generator.integers(1, 6)))
        for _ in range(n)
    ]
    return notes, vocabulary


@pytest.mark.parametrize(
    ("models", "names"),
    [
        (("e5-small-v2", "e5-small-v2"), None),
        (("e5-small-v2", "bge-small-en-v1.5"), 2),
    ],
)
def test_an_ensemble_adds_up_the_tokens_of_encoders_that_read_alike(
    monkeypatch, tmp_path, models, names
):
    notes, _ = _notes(20)
    X = pd.DataFrame({"note": notes})
    y = np.array([len(note) for note in notes], dtype=float)
    # TabPFN v3, whose network does not rank: smoothed ranks, and their
    # warning of ties, are not under test here.
    model = _text_pipeline(monkeypatch, tmp_path, models, version="v3")
    model.fit(X[:16], y[:16])
    explanation = lazy.interp.explain(
        model, X[16:], y[16:], X[:16], y[:16], method="gradient"
    )
    # The source column is one feature, whatever its members' encoders.
    assert explanation.feature_names == ("note",)
    if names is None:
        # Seeded copies of one pipeline: one entry, its tokens summed.
        assert list(explanation.item_values) == ["note"]
    else:
        # E5 reads a prefix that BGE does not: an entry per member.
        assert len(explanation.item_values) == names
        assert all(name.endswith("__note") for name in explanation.item_values)
    tokens = sum(
        values.sum(axis=-1) for values in explanation.item_values.values()
    )
    np.testing.assert_allclose(tokens, explanation.values[..., 0])


def test_integrated_gradients_reach_each_token_of_texts_of_other_lengths(
    monkeypatch, tmp_path
):
    notes, vocabulary = _notes()
    # An explained text longer than every text of the context.
    notes[-1] = " ".join(vocabulary)
    X = pd.DataFrame({"note": notes})
    y = np.array([len(note) for note in notes], dtype=float)
    model = _text_pipeline(monkeypatch, tmp_path).fit(X[:24], y[:24])
    explanation = lazy.interp.explain(
        model,
        X[24:],
        y[24:],
        X[:24],
        y[:24],
        method="integrated_gradients",
        n_steps=128,
    )
    assert explanation.barriers == ()
    values = explanation.item_values["note"]
    # A token each: the first, the prefix, six words and the last.
    assert values.shape == (1, 6, 9)
    encoder = model[0].encoders_["note"]
    own = _own(encoder, notes[24:], 9)
    # The padding, the first and last tokens and the prefix get 0.
    assert (values[:, ~own] == 0).all()
    assert (values[:, own] != 0).any(axis=0).all()
    np.testing.assert_allclose(values.sum(axis=-1), explanation.values[..., 0])
    # Completeness: a right Riemann sum of 128 steps is within 5% of the
    # largest gain, from a baseline of padding tokens.
    gained = explanation.full_values - explanation.base_values
    np.testing.assert_allclose(
        explanation.values.sum(axis=-1),
        gained,
        atol=0.05 * np.abs(gained).max(),
    )
    words, sums = encoder.word_values(notes[-1], values[0, -1])
    assert words == list(vocabulary)
    np.testing.assert_allclose(sums.sum(), explanation.values[0, -1, 0])
    # TabPFN v3.5's ranks of the context rows stay exact.
    with pytest.warns(lazy.LazyWarning, match="exact ranks"):
        context = lazy.interp.explain_context(
            model, X[24:], y[24:], X[:24], y[:24], through_encoders=True
        )
    assert np.isfinite(context.values).all()


@pytest.mark.checkpoint
@pytest.mark.parametrize("key", TEXT)
def test_the_real_weights_give_a_text_forward_equal_to_transform(key):
    encoder = _encoder(key)
    texts = [*TEXTS, "Hello  world, naïve tokenisation!"]
    stacked = encoder.fit(texts)._stacked(texts)
    with golden_data.pinned_threads():
        forward, transform, gradient = _forward_and_transform(encoder, texts)
    np.testing.assert_allclose(forward, transform, rtol=1e-5, atol=1e-5)
    assert gradient.isfinite().all()
    assert (gradient[_tensor(np.isnan(stacked))] == 0).all()
    own = _tensor(_own(encoder, texts, stacked.shape[1]))
    assert (gradient.abs().sum(dim=2)[own] > 0).all()


@pytest.mark.parametrize("kind", ["text", "series"])
def test_a_context_without_gradients_is_read_as_its_forward_reads_it(
    monkeypatch, tmp_path, kind
):
    torch = pytest.importorskip("torch")
    if kind == "text":
        items, _ = _notes()
        model = _text_pipeline(monkeypatch, tmp_path)
    else:
        generator = np.random.default_rng(11)
        items = [
            generator.normal(size=generator.integers(20, 40)).cumsum()
            for _ in range(30)
        ]
        model = _series_pipeline(monkeypatch, tmp_path)
    X = pd.DataFrame({"note" if kind == "text" else "curve": items})
    y = np.arange(30, dtype=float)
    model.fit(X[:24], y[:24])
    args = (model, X[24:], X[:24], y[:24])
    encoded = lazy._paths.build(*args, label="x", context_rows=False)
    leaves = lazy._paths.build(*args, label="x")
    assert all(
        leaf.context is None for leaf in encoded.leaves if not leaf.per_column
    )
    with torch.no_grad():
        forward = leaves.table(
            [lazy._paths.tensor(leaf.context) for leaf in leaves.leaves]
        )
    np.testing.assert_allclose(encoded.context, forward, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("model", ["moment-1-small", "mantis-v2"])
@pytest.mark.parametrize("pooling", ["spatial", "mean"])
def test_spectrum_pretrained_pooling_gaps_and_gradients(
    fakes, tmp_path, model, pooling
):
    pytest.importorskip("torch")
    rng = np.random.default_rng(19)
    spectra = [
        rng.normal(loc=1.2, scale=0.3, size=80),
        np.full(80, 2.5),
        np.zeros(80),
        np.array([np.nan, 4.0, np.inf, *([np.nan] * 77)]),
        np.concatenate(
            [
                [np.nan, np.inf],
                rng.normal(size=36),
                [np.nan, np.nan],
                rng.normal(size=38),
                [np.nan, np.inf],
            ]
        ),
    ]
    kwargs = {"n_bins": 8, "n_groups": 10} if pooling == "spatial" else {}
    encoder = lazy.spectrum.Pretrained(
        model=model,
        pooling=pooling,
        device="cpu",
        cache=tmp_path / "cache",
        **kwargs,
    )
    transformed = encoder.fit_transform(spectra)
    expected_pooled = (
        8 * 10
        if pooling == "spatial"
        else lazy.spectrum.Pretrained.recipes[model].states
    )
    assert transformed.shape == (len(spectra), expected_pooled + 2)
    assert list(encoder.get_feature_names_out()[-2:]) == [
        "spectrum_pretrained_mean",
        "spectrum_pretrained_scale",
    ]
    # Cache hits without reloading the network again.
    again = sklearn_base.clone(encoder).fit_transform(spectra)
    np.testing.assert_array_equal(again, transformed)
    assert fakes[f"spectrum:{model}"] == 1

    # Forward matches transform cleanly with zero gradient on NaN/inf gaps.
    forward, tf, gradient = _forward_and_transform(encoder, spectra)
    np.testing.assert_allclose(forward, tf, rtol=1e-6, atol=1e-6)
    stacked = encoder._stacked(spectra)
    assert (gradient[_tensor(np.isnan(stacked))] == 0).all()
    _check_gradient(gradient)

    # Uneven lengths encode identically row-by-row via transform().
    ragged = [spectra[0], spectra[0][:48]]
    np.testing.assert_allclose(
        encoder.transform(ragged)[0], transformed[0], rtol=1e-6
    )


def test_spectrum_pretrained_validation_and_cache_identity(fakes, tmp_path):
    torch = pytest.importorskip("torch")
    items = golden_data.encoder_items()["spectrum"]
    for bad, match in (
        ({"pooling": "cls"}, "pooling must be"),
        ({"n_bins": 0}, "n_bins must be a positive"),
        ({"n_groups": True}, "n_groups must be a positive"),
    ):
        with pytest.raises(ValueError, match=match):
            lazy.spectrum.Pretrained(device="cpu", cache=False, **bad).fit(
                items
            )

    default = lazy.spectrum.Pretrained(device="cpu", cache=False).fit(items)
    mean_enc = lazy.spectrum.Pretrained(
        pooling="mean", device="cpu", cache=False
    ).fit(items)
    default_id = json.loads(default._cache_identity())
    mean_id = json.loads(mean_enc._cache_identity())
    assert "pooling" not in default_id[-1]
    assert "n_bins" not in default_id[-1]
    assert "n_groups" not in default_id[-1]
    assert mean_id[-1]["pooling"] == "mean"
    for bad_tensor in (
        torch.ones(16),
        torch.ones(2, 4, 4),
        torch.ones(2, 0),
        torch.full((2, 16), float("nan")),
    ):
        with pytest.raises(steps.BarrierError, match="spectra of one length"):
            default.forward(bad_tensor)

    import pickle  # noqa: PLC0415

    unpickled = pickle.loads(pickle.dumps(default))
    assert (unpickled.pooling, unpickled.n_bins, unpickled.n_groups) == (
        "spatial",
        16,
        64,
    )
    legacy_state = default.__getstate__()
    for key in ("pooling", "n_bins", "n_groups"):
        legacy_state.pop(key, None)
    restored = lazy.spectrum.Pretrained()
    restored.__setstate__(legacy_state)
    assert (restored.pooling, restored.n_bins, restored.n_groups) == (
        "spatial",
        16,
        64,
    )


def test_spectrum_pretrained_tabularizer_explanations(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    backend = backend_fakes.install("tabpfn", monkeypatch)(
        n_estimators=2, device="cpu", progress=False
    )
    fake_encoders.install(monkeypatch, tmp_path / "weights")
    lazy.clear_model_cache()
    try:
        rng = np.random.default_rng(14)
        spectra = [rng.normal(size=32) + i * 0.1 for i in range(28)]
        X = pd.DataFrame({"flux": spectra})
        y = np.array([float(spec[:8].mean()) for spec in spectra])
        enc = lazy.spectrum.Pretrained(
            model="mantis-v2",
            pooling="spatial",
            n_bins=4,
            n_groups=8,
            device="cpu",
            cache=False,
        )
        model = lazy.make_pipeline(
            lazy.Tabularizer(
                {"flux": enc},
                n_columns=None,
                statistics=False,
                remainder="drop",
            ),
            backend,
        ).fit(X[:22], y[:22])
        exp = lazy.interp.explain(
            model,
            X[22:],
            y[22:],
            X[:22],
            y[:22],
            method="integrated_gradients",
            n_steps=16,
        )
        assert exp.barriers == ()
        assert exp.item_values["flux"].shape == (1, 6, 32)
        np.testing.assert_allclose(
            exp.item_values["flux"].sum(axis=-1), exp.values[..., 0]
        )
        elements = lazy.interp.explain(
            model,
            X[22:],
            y[22:],
            X[:22],
            y[:22],
            method="permutation",
            n_repeats=1,
            expand={"flux": ("elements", 4)},
        )
        assert len(elements.feature_names) == 8
        assert elements.modalities == {"flux": "spectrum"}
    finally:
        lazy.clear_model_cache()


def _fake_safetensors(monkeypatch, state):
    """Installs a fake ``safetensors`` namespace returning ``state``."""
    import types  # noqa: PLC0415

    fake_torch = types.SimpleNamespace(
        load_file=lambda path, device="cpu": state
    )
    fake_pkg = types.SimpleNamespace(torch=fake_torch)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_torch)
    monkeypatch.setitem(sys.modules, "safetensors", fake_pkg)


def test_mantis_torch_only_load_fit_transform_and_strict_error(
    monkeypatch, tmp_path
):
    torch = pytest.importorskip("torch")
    from lazy import _spectrum_mantis  # noqa: PLC0415
    from lazy.encoders import _pretrained  # noqa: PLC0415

    weights_dir = tmp_path / "weights" / "spectrum" / "mantis-v2"
    fake_encoders._write_spectrum_config(weights_dir, "mantis-v2")
    config = json.loads((weights_dir / "config.json").read_text("utf-8"))
    net = _spectrum_mantis.mantis_backbone_cls()(config)
    full_state = fake_encoders._seeded_state(torch, net, 1)

    orig_version = _pretrained.metadata.version

    def _safe_version(pkg):
        if pkg == "safetensors":
            try:
                return orig_version(pkg)
            except _pretrained.metadata.PackageNotFoundError:
                return "0.0.0"
        return orig_version(pkg)

    monkeypatch.setattr(_pretrained.metadata, "version", _safe_version)
    _fake_safetensors(monkeypatch, full_state)
    monkeypatch.setattr(
        lazy.models._hub.Checkpoint,
        "download",
        lambda self: weights_dir,
    )
    lazy.clear_model_cache()
    try:
        items = [np.linspace(-1.0, 1.0, 24), np.linspace(0.5, 2.0, 24)]
        enc = lazy.spectrum.Pretrained(
            model="mantis-v2",
            n_bins=4,
            n_groups=512,
            device="cpu",
            cache=tmp_path / "cache",
        )
        out = enc.fit_transform(items)
        # n_groups > states (256) clamps to 256 per spatial bin.
        assert out.shape == (2, 4 * 256 + 2)
        tensor = torch.tensor(enc._stacked(items), requires_grad=True)
        fwd = enc.forward(tensor)
        np.testing.assert_allclose(fwd.detach().numpy(), out, rtol=1e-5)
        fwd.sum().backward()
        assert tensor.grad.isfinite().all()
        assert json.loads(enc._cache_identity())[0] == lazy.__version__
        assert json.loads(enc._cache_identity())[-1]["model"] == "mantis-v2"
    finally:
        lazy.clear_model_cache()


def test_mantis_load_raises_when_weight_missing(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from lazy import _spectrum_mantis  # noqa: PLC0415

    weights_dir = tmp_path / "bad_mantis"
    fake_encoders._write_spectrum_config(weights_dir, "mantis-v2")
    config = json.loads((weights_dir / "config.json").read_text("utf-8"))
    net = _spectrum_mantis.mantis_backbone_cls()(config)
    bad_state = fake_encoders._seeded_state(torch, net, 1)
    bad_state.pop(next(iter(bad_state)))
    _fake_safetensors(monkeypatch, bad_state)
    with pytest.raises(RuntimeError):
        _spectrum_mantis.load_mantis(weights_dir, "cpu")


def test_moment_loader_error_and_checkpoint_provenance(monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    from lazy import _spectrum_moment  # noqa: PLC0415

    moment_ckpt = lazy.get_checkpoint("spectrum", "moment-1-small")
    mantis_ckpt = lazy.get_checkpoint("spectrum", "mantis-v2")
    assert moment_ckpt.provenance()["package"].startswith("transformers ")
    assert mantis_ckpt.provenance()["package"].startswith("safetensors ")

    weights_dir = tmp_path / "moment_bad"
    fake_encoders._write_spectrum_config(weights_dir, "moment-1-small")
    monkeypatch.setattr(
        "safetensors.torch.load_file", lambda path, device="cpu": {}
    )
    with pytest.raises(RuntimeError, match="missing MOMENT weights"):
        _spectrum_moment.load_moment(weights_dir, "cpu")


def test_spectrum_pretrained_endpoint_hold_and_extreme_scales(fakes):
    torch = pytest.importorskip("torch")
    gapped = np.array([np.nan, np.nan, 1.0, 2.0, 4.0, 3.0, 5.0, 6.0])
    held = np.array([1.0, 1.0, 1.0, 2.0, 4.0, 3.0, 5.0, 6.0])
    for model in ("moment-1-small", "mantis-v2"):
        enc = _encoder(f"spectrum:{model}").fit([gapped, held])
        t_gap = torch.tensor(
            gapped[None], dtype=torch.float64, requires_grad=True
        )
        t_held = torch.tensor(
            held[None], dtype=torch.float64, requires_grad=True
        )
        out_gap = enc.forward(t_gap)
        out_held = enc.forward(t_held)
        np.testing.assert_allclose(
            out_gap[:, :-2].detach().numpy(),
            out_held[:, :-2].detach().numpy(),
            rtol=1e-6,
        )
        finite = gapped[np.isfinite(gapped)]
        np.testing.assert_allclose(
            out_gap[0, -2:].detach().numpy(),
            [finite.mean(), finite.std()],
            rtol=1e-6,
        )
        # Sensitivity to gap-derived scale uses pooled columns (not mean/scale).
        weights = torch.arange(1, out_gap.shape[1] - 1, dtype=torch.float64)
        (out_gap[:, :-2] @ weights).sum().backward()
        (out_held[:, :-2] @ weights).sum().backward()
        assert (t_gap.grad[0, :2] == 0).all()
        np.testing.assert_allclose(
            t_gap.grad[0, 2].item(), t_held.grad[0, :3].sum().item(), rtol=1e-5
        )
        np.testing.assert_allclose(
            t_gap.grad[0, 3:].numpy(), t_held.grad[0, 3:].numpy(), rtol=1e-5
        )

        # Extreme 1e20 scale stays finite in forward and backward passes.
        for dtype in (torch.float32, torch.float64):
            big = torch.tensor(
                held[None] * 1e20, dtype=dtype, requires_grad=True
            )
            res = enc.forward(big)
            assert res.isfinite().all()
            (res[:, :-2] @ weights.to(res)).sum().backward()
            assert big.grad.isfinite().all()


def test_moment_forward_central_fd_gradient_parity(fakes):
    torch = pytest.importorskip("torch")
    x0 = np.linspace(0.5, 2.5, 32)
    enc = _encoder("spectrum:moment-1-small", pooling="mean").fit([x0])
    weights = torch.linspace(-1.0, 1.0, enc._width(), dtype=torch.float64)
    tensor = torch.tensor(x0[None], dtype=torch.float64, requires_grad=True)
    loss = (enc.forward(tensor) * weights).sum()
    loss.backward()
    analytical = tensor.grad[0].numpy()

    eps = 1e-3
    fd = np.empty_like(analytical)
    with torch.no_grad():
        for idx in (0, 7, 15, 24, 31):
            plus = x0.copy()
            minus = x0.copy()
            plus[idx] += eps
            minus[idx] -= eps
            lp = (enc.forward(torch.tensor(plus[None])) * weights).sum().item()
            lm = (enc.forward(torch.tensor(minus[None])) * weights).sum().item()
            fd[idx] = (lp - lm) / (2 * eps)
            np.testing.assert_allclose(
                analytical[idx], fd[idx], rtol=3e-2, atol=2e-3
            )


@pytest.mark.checkpoint
@pytest.mark.parametrize("model", ["moment-1-small", "mantis-v2"])
def test_real_spectrum_weights_forward_match_transform_and_ig(
    monkeypatch, model
):
    pytest.importorskip("torch")
    encoder = lazy.spectrum.Pretrained(model=model, device="cpu", cache=False)
    items = [
        np.sin(np.linspace(0, 6, 48)) + 2.0,
        np.concatenate(
            [[np.nan, np.inf], np.cos(np.linspace(0, 4, 44)), [np.nan, np.nan]]
        ),
    ]
    stacked = encoder.fit(items)._stacked(items)
    with golden_data.pinned_threads():
        forward, transform, gradient = _forward_and_transform(encoder, items)
    np.testing.assert_allclose(forward, transform, rtol=1e-5, atol=1e-5)
    assert gradient.isfinite().all()
    assert (gradient[_tensor(np.isnan(stacked))] == 0).all()
    _check_gradient(gradient)
    if model == "moment-1-small":
        orig_download = lazy.models._hub.Checkpoint.download
        backend = backend_fakes.install("tabpfn", monkeypatch)(
            n_estimators=2, device="cpu", progress=False
        )
        patched_download = lazy.models._hub.Checkpoint.download
        monkeypatch.setattr(
            lazy.models._hub.Checkpoint,
            "download",
            lambda self: (
                orig_download(self)
                if self.backend == "spectrum"
                else patched_download(self)
            ),
        )
        rng = np.random.default_rng(21)
        spectra = [rng.normal(size=48) + i * 0.2 for i in range(28)]
        X = pd.DataFrame({"flux": spectra})
        y = np.array([float(spec[:12].mean()) for spec in spectra])
        pipe = lazy.make_pipeline(
            lazy.Tabularizer(
                {
                    "flux": lazy.spectrum.Pretrained(
                        model=model, device="cpu", cache=False
                    )
                },
                n_columns=16,
                statistics=False,
                remainder="drop",
            ),
            backend,
        ).fit(X[:22], y[:22])
        exp = lazy.interp.explain(
            pipe,
            X[22:],
            y[22:],
            X[:22],
            y[:22],
            method="integrated_gradients",
            n_steps=256,
        )
        gained = exp.full_values - exp.base_values
        np.testing.assert_allclose(
            exp.values.sum(axis=-1),
            gained,
            atol=0.05 * np.abs(gained).max(),
        )
        assert exp.item_values["flux"].shape == (1, 6, 48)


_IMAGE_LAYER_WIDTHS = {
    "clip-vit-base-patch16": {"mid": 512, "concat_mid_last": 1024},
    "dinov2-large": {"mid": 1024, "concat_mid_last": 2048},
    "dinov2-with-registers-small": {"mid": 384, "concat_mid_last": 768},
    "siglip2-base-patch16-224": {"mid": 768, "concat_mid_last": 1536},
    "zoobot-encoder-convnext_nano": {"mid": 320, "concat_mid_last": 960},
}


def test_image_pretrained_layer_validation_and_framing(fakes):
    rng = np.random.default_rng(13)
    images = [
        rng.integers(0, 256, (28, 28, 3), dtype=np.uint8) for _ in range(6)
    ]
    rgb = images[:3]
    for bad in ("first", 0):
        with pytest.raises(ValueError, match="layer must be one of"):
            lazy.image.Pretrained(layer=bad, cache=False).fit(rgb)

    default = lazy.image.Pretrained(cache=False).fit(rgb)
    default.transform(rgb)
    assert "layer" not in json.loads(default._cache_identity())[-1]
    assert default._network().hidden_states_requested == [False]
    state = default.__getstate__()
    state.pop("layer", None)
    restored = lazy.image.Pretrained.__new__(lazy.image.Pretrained)
    restored.__setstate__(state)
    assert restored.layer == "last"

    for framing in ("pad", "native"):
        enc = lazy.image.Pretrained(
            model="dinov2-with-registers-small",
            framing=framing,
            layer="concat_mid_last",
            cache=False,
        )
        fwd, out, grad = _forward_and_transform(enc, rgb)
        np.testing.assert_allclose(fwd, out, rtol=1e-5)
        _check_gradient(grad)
        assert enc._network().hidden_states_requested[-1] is True

    frame = pd.DataFrame({"x": np.arange(6, dtype=float), "poster": images})
    tab = lazy.Tabularizer(
        {"poster": lazy.image.Pretrained(layer="mid", cache=False)},
        n_columns=4,
    )
    assert tab.fit_transform(frame).shape == (6, 4)


@pytest.mark.parametrize(
    ("model", "widths"),
    [
        (
            "clip-vit-base-patch16",
            {"last": 512, "mid": 512, "concat_mid_last": 1024},
        ),
        (
            "dinov2-with-registers-small",
            {"last": 384, "mid": 384, "concat_mid_last": 768},
        ),
        (
            "siglip2-base-patch16-224",
            {"last": 768, "mid": 768, "concat_mid_last": 1536},
        ),
        (
            "zoobot-encoder-convnext_nano",
            {"last": 640, "mid": 320, "concat_mid_last": 960},
        ),
    ],
)
def test_image_pretrained_layers_forward_bands_and_cache(
    fakes, monkeypatch, model, widths
):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(13)
    rgb = [rng.integers(0, 256, (28, 28, 3), dtype=np.uint8) for _ in range(3)]
    out_last = lazy.image.Pretrained(model=model, cache=False).fit_transform(
        rgb
    )
    assert out_last.shape == (3, widths["last"] + 6)
    outputs = {}
    for layer in ("mid", "concat_mid_last"):
        enc = lazy.image.Pretrained(model=model, layer=layer, cache=False)
        fwd, out, grad = _forward_and_transform(enc, rgb)
        assert json.loads(enc._cache_identity())[-1]["layer"] == layer
        assert out.shape == (3, widths[layer] + 6)
        np.testing.assert_allclose(fwd, out, rtol=1e-5)
        _check_gradient(grad)
        assert enc._network().hidden_states_requested[-1] is True
        outputs[layer] = out
    np.testing.assert_allclose(
        outputs["concat_mid_last"],
        np.hstack([outputs["mid"][:, :-6], out_last]),
        rtol=1e-5,
    )
    if model == "dinov2-with-registers-small":
        mid_enc = lazy.image.Pretrained(model=model, layer="mid", cache=False)
        mid_enc.fit(rgb)
        monkeypatch.setattr(mid_enc._network(), "layernorm", torch.zeros_like)
        np.testing.assert_allclose(mid_enc.transform(rgb)[:, :-6], 0.0)
    deep_two_band = [rng.normal(loc=1.0, size=(24, 24, 2)) for _ in range(3)]
    each = lazy.image.Pretrained(
        model=model, bands="each", layer="concat_mid_last", cache=False
    ).fit(deep_two_band)
    assert each.transform(deep_two_band).shape == (
        3,
        2 * widths["concat_mid_last"] + 4,
    )


@pytest.mark.parametrize(
    "key",
    [
        _needing_its_package(f"time:{model}")
        for model in (
            "chronos-t5-tiny",
            "chronos-bolt-small",
            "chronos-2",
            "timesfm-2.0-500m",
            "timesfm-2.5-200m",
            "timesfm-3.0",
            "tirex",
        )
    ],
)
def test_time_pretrained_spatial_pooling_across_families(fakes, key):
    torch = pytest.importorskip("torch")
    model = key.partition(":")[2]
    rng = np.random.default_rng(17)
    series = [
        rng.normal(size=80),
        np.concatenate([[np.nan, np.inf], rng.normal(size=60), [np.nan]]),
    ]
    enc = lazy.time.Pretrained(
        model=model,
        pooling="spatial",
        n_bins=4,
        n_groups=8,
        device="cpu",
        cache=False,
    ).fit(series)
    out = enc.transform(series)
    assert out.shape == (2, 4 * 8 + 2)
    assert list(enc.get_feature_names_out()[-2:]) == [
        "time_pretrained_mean",
        "time_pretrained_scale",
    ]
    if model == "chronos-t5-tiny":
        with pytest.raises(steps.BarrierError, match="Chronos-T5"):
            enc.forward(torch.tensor(enc._stacked(series)))
    else:
        fwd, tf, grad = _forward_and_transform(enc, series)
        np.testing.assert_allclose(fwd, tf, rtol=1e-5, atol=1e-5)
        _check_gradient(grad)


def test_time_pretrained_pooling_validation_and_cache_identity(fakes):
    series = golden_data.encoder_items()["time"]
    for bad, match in (
        ({"pooling": "cls"}, "pooling must be"),
        ({"n_bins": 0}, "n_bins must be a positive"),
        ({"n_groups": True}, "n_groups must be a positive"),
    ):
        with pytest.raises(ValueError, match=match):
            lazy.time.Pretrained(device="cpu", cache=False, **bad).fit(series)

    default = lazy.time.Pretrained(device="cpu", cache=False).fit(series)
    default_id = json.loads(default._cache_identity())
    for key in ("pooling", "n_bins", "n_groups"):
        assert key not in default_id[-1]
    state = default.__getstate__()
    for key in ("pooling", "n_bins", "n_groups"):
        state.pop(key, None)
    restored = lazy.time.Pretrained.__new__(lazy.time.Pretrained)
    restored.__setstate__(state)
    assert (restored.pooling, restored.n_bins, restored.n_groups) == (
        "mean",
        16,
        64,
    )
    clamped = lazy.time.Pretrained(
        model="chronos-bolt-small",
        pooling="spatial",
        n_bins=4,
        n_groups=1024,
        cache=False,
    ).fit(series)
    assert clamped.transform(series).shape == (len(series), 4 * 512 + 2)


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    "key",
    [
        _needing_its_package(f"image:{model}")
        for model in sorted(lazy.image.Pretrained.recipes)
    ],
)
def test_real_image_layer_mid_and_concat_match_transform(key):
    pytest.importorskip("torch")
    model = key.partition(":")[2]
    widths = _IMAGE_LAYER_WIDTHS[model]
    items = _items(key)
    atol = GOLDEN_ATOL.get(key, 1e-5)
    for layer in ("mid", "concat_mid_last"):
        encoder = lazy.image.Pretrained(
            model=model, layer=layer, device="cpu", cache=False
        )
        with golden_data.pinned_threads():
            forward, transform, gradient = _forward_and_transform(
                encoder, items
            )
        assert transform.shape == (len(items), widths[layer] + 6)
        np.testing.assert_allclose(forward, transform, rtol=1e-4, atol=atol)
        _check_gradient(gradient)
    if lazy.image.Pretrained.recipes[model].patch is not None:
        native = lazy.image.Pretrained(
            model=model,
            framing="native",
            layer="concat_mid_last",
            device="cpu",
            cache=False,
        )
        with golden_data.pinned_threads():
            forward, transform, gradient = _forward_and_transform(native, items)
        assert transform.shape == (len(items), widths["concat_mid_last"] + 6)
        np.testing.assert_allclose(forward, transform, rtol=1e-4, atol=atol)
        _check_gradient(gradient)


@pytest.mark.checkpoint
@pytest.mark.parametrize(
    "key",
    [
        _needing_its_package(f"time:{model}")
        for model in (
            "chronos-t5-tiny",
            "chronos-bolt-small",
            "chronos-2",
            "timesfm-2.0-500m",
            "timesfm-2.5-200m",
            "timesfm-3.0",
            "tirex",
        )
    ],
)
def test_real_time_spatial_pooling_matches_transform(key):
    torch = pytest.importorskip("torch")
    model = key.partition(":")[2]
    items = golden_data.encoder_items()["time"]
    encoder = lazy.time.Pretrained(
        model=model,
        pooling="spatial",
        n_bins=4,
        n_groups=16,
        device="cpu",
        cache=False,
    )
    if model == "chronos-t5-tiny":
        with golden_data.pinned_threads():
            transform = encoder.fit_transform(items)
        assert transform.shape == (len(items), 4 * 16 + 2)
        with pytest.raises(steps.BarrierError, match="Chronos-T5"):
            encoder.forward(torch.tensor(encoder._stacked(items)))
        return
    with golden_data.pinned_threads():
        forward, transform, gradient = _forward_and_transform(encoder, items)
    assert transform.shape == (len(items), 4 * 16 + 2)
    np.testing.assert_allclose(forward, transform, rtol=1e-5, atol=1e-5)
    _check_gradient(gradient)
