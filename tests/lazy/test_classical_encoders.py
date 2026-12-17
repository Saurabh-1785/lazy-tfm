# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Biprateep Dey
"""The classical encoders of time series, spectra, images and text."""

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from scipy import stats
from sklearn import base as sklearn_base

import lazy
from lazy import _steps
from lazy import encoders
from lazy.encoders import _pretrained

RNG = np.random.default_rng(0)
ITEMS = {
    "time": [RNG.normal(size=n).cumsum() for n in (40, 7, 128, 1, 33)],
    "spectrum": [
        1.0 + 0.3 * np.sin(np.linspace(0, 6, n)) + 0.05 * RNG.normal(size=n)
        for n in (40, 7, 128, 1, 33)
    ],
    "image": [
        RNG.uniform(size=(h, w, 3)) for h, w in ((9, 12), (1, 1), (20, 5))
    ],
    "text": ["A lazy model, frozen.", "", "42 rows of context", "CONTEXT"],
}


CLASSICAL = [
    name
    for name, cls in encoders.ENCODERS.items()
    if not issubclass(cls, _pretrained.PretrainedEncoder)
]


@pytest.mark.parametrize("name", CLASSICAL)
def test_every_registered_encoder_meets_the_contract(name, tmp_path):
    encoder = encoders.get_encoder(name)
    items = ITEMS[encoder.modality]
    embeddings = encoder.fit_transform(items)
    names = encoder.get_feature_names_out()
    assert embeddings.shape == (len(items), len(names))
    assert len(set(names)) == len(names)
    # A row depends on its own item alone, and the cache gives it back.
    alone = sklearn_base.clone(encoder).set_params(batch_size=1, cache=tmp_path)
    for _ in range(2):
        np.testing.assert_array_equal(
            alone.fit(items[:1]).transform(items), embeddings
        )


def test_the_time_statistics_agree_with_direct_computations():
    series = ITEMS["time"][0]
    row = dict(
        zip(
            lazy.time.STATISTICS,
            lazy.time.Statistics().fit_transform([series])[0],
            strict=True,
        )
    )
    time = np.arange(series.size)
    centred = series - series.mean()
    expected = {
        "mean": series.mean(),
        "std": series.std(),
        "min": series.min(),
        "q25": np.quantile(series, 0.25),
        "median": np.median(series),
        "q75": np.quantile(series, 0.75),
        "max": series.max(),
        "skewness": stats.skew(series),
        "kurtosis": stats.kurtosis(series),
        "slope": np.polyfit(time, series, 1)[0],
        "autocorrelation": centred[:-1] @ centred[1:] / (centred @ centred),
        "roughness": np.abs(series[1:] - series[:-1]).mean(),
        "length": series.size,
    }
    assert row == pytest.approx(expected, rel=1e-10)


def test_a_series_too_short_or_constant_for_a_statistic_gives_zero():
    series = [[3.0], [2.0, 2.0, 2.0]]
    encoder = lazy.time.Statistics().fit(series)
    rows = dict(
        zip(encoder.get_feature_names_out(), encoder.transform(series).T)
    )
    np.testing.assert_array_equal(rows["time_statistics_mean"], [3, 2])
    for name in ("std", "skewness", "kurtosis", "slope", "autocorrelation"):
        np.testing.assert_array_equal(rows[f"time_statistics_{name}"], 0)
    np.testing.assert_array_equal(rows["time_statistics_roughness"], 0)
    spectrum = lazy.time.PowerSpectrum().fit_transform(series)
    np.testing.assert_array_equal(spectrum[:, :-2], 0)
    np.testing.assert_array_equal(spectrum[:, -2:], [[3, 0], [2, 0]])


def test_a_constant_series_with_rounding_residue_is_still_constant():
    series = [[0.1] * 7]  # 0.1 - mean(0.1, ...) is not exactly 0.
    rows = lazy.time.Statistics().fit_transform(series)
    np.testing.assert_array_equal(rows[0, 7:12], 0)
    spectrum = lazy.time.PowerSpectrum().fit_transform(series)[0]
    np.testing.assert_array_equal(np.delete(spectrum, -2), 0)


def test_values_that_are_not_finite_are_dropped_from_a_series():
    gappy = [1.0, np.nan, 4.0, np.inf, 2.0, 8.0]
    for encoder in (lazy.time.Statistics(), lazy.time.PowerSpectrum()):
        np.testing.assert_array_equal(
            encoder.fit_transform([gappy]),
            encoder.transform([[1.0, 4.0, 2.0, 8.0]]),
        )


def test_a_masked_series_is_read_without_its_mask_so_is_not_missing():
    masked = np.ma.array([1.0, 2.0], mask=[True, True])
    encoder = lazy.time.Statistics()
    np.testing.assert_array_equal(
        encoder.fit_transform([masked]), encoder.transform([[1.0, 2.0]])
    )


def test_a_series_of_two_dimensions_is_refused():
    for encoder in (
        lazy.time.Statistics(),
        lazy.time.PowerSpectrum(),
        lazy.spectrum.Statistics(),
    ):
        with pytest.raises(ValueError, match="one-dimensional"):
            encoder.fit_transform([[[1.0, 2.0]], [1.0]])


@pytest.mark.parametrize(
    "gone",
    [
        [np.nan, np.inf],
        np.full(4, np.nan),
        np.array([]),
        [None, None],
        pd.Series([np.nan] * 3),
        np.array([np.nan, np.nan], dtype=object),
        pd.array([pd.NA, pd.NA], dtype="Float64"),
        [pd.NA, pd.NA],
    ],
)
def test_a_series_with_no_finite_value_is_a_missing_item(gone):
    series = [np.arange(5.0), gone, [3.0, 1.0, 2.0]]
    for encoder in (
        lazy.time.Statistics(),
        lazy.time.PowerSpectrum(),
        lazy.spectrum.Statistics(),
    ):
        rows = encoder.fit_transform(series)
        assert np.isnan(rows[1]).all()
        np.testing.assert_array_equal(
            rows, encoder.transform([series[0], None, series[2]])
        )


@pytest.mark.parametrize("length", [64, 100, 1000])
def test_a_sine_has_its_power_in_its_octave_whatever_the_length(length):
    # 0.1 cycles per sample is in octave 2: (1/16, 1/8].
    cycles = round(0.1 * length)
    series = np.sin(2 * np.pi * cycles * np.arange(length) / length)
    row = lazy.time.PowerSpectrum(n_octaves=4).fit_transform([series])[0]
    expected = [0, 0, 1, 0, cycles / length, 0, np.sqrt(0.5)]
    np.testing.assert_allclose(row, expected, atol=1e-12)


def test_the_shares_are_shares_of_the_variance_up_to_the_nyquist_frequency():
    # Two parts of variance 1 each: at 1/2 and at 1/8 cycles per sample.
    t = np.arange(64)
    series = (-1.0) ** t + np.sqrt(2) * np.sin(2 * np.pi * t / 8)
    row = lazy.time.PowerSpectrum(n_octaves=3).fit_transform([series])[0]
    np.testing.assert_allclose(row[:3], [0.5, 0, 0.5], atol=1e-12)


def test_the_shares_of_the_octaves_sum_to_one_and_the_last_takes_the_rest():
    series = ITEMS["time"][2]
    fine = lazy.time.PowerSpectrum(n_octaves=6).fit_transform([series])[0]
    coarse = lazy.time.PowerSpectrum(n_octaves=2).fit_transform([series])[0]
    assert fine[:6].sum() == pytest.approx(1)
    np.testing.assert_allclose(coarse[:2], [fine[0], fine[1:6].sum()])
    np.testing.assert_array_equal(coarse[2:], fine[6:])


def test_the_spectrum_keeps_the_mean_and_the_scale_its_shares_remove():
    series = ITEMS["time"][0]
    spectrum = lazy.time.PowerSpectrum().fit(ITEMS["time"])
    names = list(spectrum.get_feature_names_out())
    row, moved = spectrum.transform([series, 3 * series + 5])
    np.testing.assert_allclose(moved[:-2], row[:-2], atol=1e-12)
    np.testing.assert_allclose(row[-2:], [series.mean(), series.std()])
    np.testing.assert_allclose(moved[-2:], 3 * row[-2:] + [5, 0])
    assert names[-2:] == [
        "time_powerspectrum_mean",
        "time_powerspectrum_scale",
    ]


def test_deprecated_time_spectrum_aliases_warn_and_clone():
    with pytest.warns(FutureWarning, match=r"lazy 0\.9\.0") as warnings_seen:
        legacy = lazy.time.Spectrum(n_octaves=4)
    assert "PowerSpectrum" in str(warnings_seen[0].message)
    with pytest.warns(FutureWarning, match=r"lazy 0\.9\.0"):
        cloned = sklearn_base.clone(legacy)
    assert isinstance(legacy, lazy.time.PowerSpectrum)
    assert cloned.get_params() == legacy.get_params()
    np.testing.assert_allclose(
        legacy.fit_transform(ITEMS["time"]),
        lazy.time.PowerSpectrum(n_octaves=4).fit_transform(ITEMS["time"]),
    )
    with pytest.warns(FutureWarning, match=r"lazy 0\.9\.0") as by_name_warns:
        by_name = encoders.get_encoder("time_spectrum", n_octaves=3)
    assert "time_power_spectrum" in str(by_name_warns[0].message)
    assert type(by_name) is lazy.time.PowerSpectrum
    assert by_name.n_octaves == 3


def test_the_image_statistics_agree_with_direct_computations():
    image = ITEMS["image"][0]
    encoder = lazy.image.Statistics().fit([image])
    row = dict(
        zip(encoder.get_feature_names_out(), encoder.transform([image])[0])
    )
    green = image[:, :, 1]
    steps = np.concatenate(
        [np.diff(green, axis=0).ravel(), np.diff(green, axis=1).ravel()]
    )
    assert row["image_statistics_mean1"] == pytest.approx(green.mean())
    assert row["image_statistics_std1"] == pytest.approx(green.std())
    assert row["image_statistics_q751"] == pytest.approx(
        np.quantile(green, 0.75)
    )
    assert row["image_statistics_max2"] == image[:, :, 2].max()
    assert row["image_statistics_gradient1"] == pytest.approx(
        np.abs(steps).mean()
    )


def test_pixels_average_whole_blocks_and_keep_the_mean_of_any_image():
    image = RNG.uniform(size=(6, 8, 2))
    small = lazy.image.Pixels(size=2, n_channels=2).fit_transform([image])
    blocks = image.reshape(2, 3, 2, 4, 2).mean(axis=(1, 3))
    np.testing.assert_allclose(small[0], blocks.ravel())
    for odd in (*ITEMS["image"], np.ones((1, 1, 3))):
        thumbnail = lazy.image.Pixels(size=4).fit_transform([odd])[0]
        np.testing.assert_allclose(
            thumbnail.reshape(16, 3).mean(axis=0), odd.mean(axis=(0, 1))
        )


@pytest.mark.parametrize("name", ["image_statistics", "image_pixels"])
def test_a_file_a_pillow_image_and_their_array_give_the_same_row(
    name, tmp_path
):
    array = RNG.integers(0, 256, size=(6, 5, 3), dtype=np.uint8)
    path = tmp_path / "image.png"
    Image.fromarray(array).save(path)
    encoder = encoders.get_encoder(name).fit([array])
    grey = encoders.get_encoder(name, n_channels=1)
    with Image.open(path) as image:
        rows = encoder.transform([array, str(path), path, image])
        # A grey image is the same file read with one channel.
        np.testing.assert_array_equal(
            grey.fit_transform([path]),
            grey.transform([np.asarray(image.convert("L"))]),
        )
    np.testing.assert_array_equal(rows[1:], rows[:1].repeat(3, axis=0))


def _palette():
    """A Pillow image of a palette of one colour, red."""
    image = Image.new("P", (4, 4))
    image.putpalette([255, 0, 0] * 256)
    return image


@pytest.mark.parametrize("encoder", [lazy.image.Statistics, lazy.image.Pixels])
@pytest.mark.parametrize(
    ("first", "channels"),
    [
        (np.ones((5, 4)), 1),
        (np.ones((5, 4, 1)), 1),
        (np.ones((5, 4, 4)), 4),
        (np.ones((5, 4, 5)), 5),
        (Image.new("L", (4, 5)), 3),
        (Image.new("I;16", (4, 5)), 1),
        (Image.new("RGBA", (4, 5)), 3),
        (_palette(), 3),
        (None, 3),
    ],
)
def test_without_n_channels_the_first_image_sets_them(encoder, first, channels):
    items = [None, first]
    inferred = encoder().fit(items)
    given = encoder(n_channels=channels).fit(items)
    assert inferred.n_channels is None
    assert inferred.n_channels_ == channels
    np.testing.assert_array_equal(
        inferred.transform(items), given.transform(items)
    )
    assert list(inferred.get_feature_names_out()) == list(
        given.get_feature_names_out()
    )


def _image_files(tmp_path):
    """A grey and an RGB file, of the same grey, in a column of three."""
    grey, rgb = tmp_path / "grey.png", tmp_path / "rgb.png"
    values = np.arange(48, dtype=np.uint8).reshape(6, 8) * 5
    Image.fromarray(values, "L").save(grey)
    Image.fromarray(np.repeat(values[:, :, None], 3, axis=2)).save(rgb)
    return [grey, rgb, rgb]


@pytest.mark.parametrize("augmented", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_without_n_channels_8_bit_files_read_as_rgb_in_any_order(
    tmp_path, augmented, reverse
):
    files = _image_files(tmp_path)
    files = files[::-1] if reverse else files
    frame = pd.DataFrame({"x": files})
    rows = {}
    for channels in (None, 3):
        steps = [lazy.augment.Dihedral()] if augmented else []
        encoder = lazy.image.Statistics(n_channels=channels)
        tabularizer = lazy.Tabularizer({"x": [*steps, encoder]}, n_columns=None)
        rows[channels] = tabularizer.fit_transform(frame)
    # As main's default, n_channels=3, read them.
    assert rows[None].shape == (3, 24)
    np.testing.assert_array_equal(rows[None], rows[3])


@pytest.mark.parametrize("encoder", [lazy.image.Statistics, lazy.image.Pixels])
def test_without_n_channels_a_channels_first_array_is_refused(encoder):
    with pytest.raises(ValueError, match="looks like"):
        encoder().fit([np.ones((3, 32, 32))])


def test_an_image_unlike_the_first_says_how_to_set_n_channels():
    encoder = lazy.image.Statistics().fit([np.ones((5, 4, 4))])
    with pytest.raises(ValueError, match="set n_channels to the images'"):
        encoder.transform([np.ones((5, 4, 3))])


@pytest.mark.parametrize("dtype", [np.uint16, np.int32, np.float32])
def test_an_image_of_more_than_8_bits_keeps_its_values(dtype, tmp_path):
    array = (np.arange(48).reshape(6, 8) * 1000.5).astype(dtype)
    path = tmp_path / "image.tif"
    Image.fromarray(array).save(path)
    encoder = lazy.image.Pixels(size=2, n_channels=1)
    rows = encoder.fit_transform([path, array])
    np.testing.assert_array_equal(rows[0], rows[1])
    with pytest.raises(ValueError, match="set n_channels=1"):
        lazy.image.Pixels(n_channels=3).fit_transform([path])


def test_palette_images_are_cached_by_their_colours(tmp_path):
    images = []
    for colour in ([255, 0, 0], [0, 0, 255]):
        image = Image.new("P", (4, 4))
        image.putpalette(colour * 256)
        images.append(image)
    encoder = lazy.image.Statistics(cache=tmp_path)
    np.testing.assert_array_equal(
        encoder.fit_transform(images)[:, :3], [[255, 0, 0], [0, 0, 255]]
    )
    np.testing.assert_array_equal(
        encoder.transform(images[::-1])[:, :3], [[0, 0, 255], [255, 0, 0]]
    )


def test_a_numpy_integer_parameter_is_cached_as_its_python_value(tmp_path):
    numpy = lazy.image.Pixels(size=np.int64(2), cache=tmp_path)
    python = lazy.image.Pixels(size=2, cache=tmp_path)
    assert numpy._cache_identity() == python._cache_identity()
    np.testing.assert_array_equal(
        numpy.fit_transform(ITEMS["image"]),
        python.fit_transform(ITEMS["image"]),
    )


def test_a_file_is_cached_by_its_content_not_by_its_path(tmp_path):
    path = tmp_path / "image.png"
    encoder = lazy.image.Statistics(cache=tmp_path / "cache")
    rows = []
    for value in (10, 200):
        Image.fromarray(np.full((4, 4, 3), value, dtype=np.uint8)).save(path)
        rows.append(encoder.fit_transform([path])[0, 0])
    assert rows == [10, 200]


@pytest.mark.parametrize(
    ("image", "params", "message"),
    [
        (np.ones((4, 4)), {"n_channels": 3}, "as n_channels says"),
        (np.ones((4, 4, 3, 1)), {}, "as n_channels says"),
        (
            np.where(np.eye(4)[..., None], np.nan, np.ones((4, 4, 3))),
            {},
            "all of them finite",
        ),
        (Image.new("RGB", (4, 4)), {"n_channels": 2}, "1, 3 or 4 channels"),
    ],
)
def test_what_is_no_image_of_n_channels_is_refused(image, params, message):
    with pytest.raises(ValueError, match=message):
        lazy.image.Pixels(**params).fit_transform([image])


@pytest.mark.parametrize("encoder", [lazy.image.Statistics, lazy.image.Pixels])
@pytest.mark.parametrize(
    "gone", [np.full((4, 4, 3), np.nan), np.ones((0, 4, 3)), np.array([])]
)
def test_an_image_with_no_finite_value_is_a_missing_item(encoder, gone):
    image = np.random.default_rng(0).random((4, 4, 3))
    rows = encoder().fit_transform([image, gone])
    assert np.isnan(rows[1]).all()
    np.testing.assert_array_equal(rows, encoder().fit_transform([image, None]))


def test_an_image_of_the_wrong_shape_is_refused_though_it_has_no_value():
    with pytest.raises(ValueError, match="as n_channels says"):
        lazy.image.Pixels().fit_transform([np.ones(5)])


@pytest.mark.parametrize("encoder", [lazy.text.Statistics, lazy.text.Hashing])
def test_an_empty_list_is_a_missing_text_and_an_empty_string_a_text(encoder):
    rows = encoder().fit_transform(["abc", [], ""])
    np.testing.assert_array_equal(np.isnan(rows).all(axis=1), [0, 1, 0])
    with pytest.raises(TypeError, match="must be a str"):
        encoder().fit_transform(["abc", [1.0]])


def test_the_text_statistics_count_characters_and_words():
    rows = lazy.text.Statistics().fit_transform(["Ab ab 1,2 X", "", " \n"])
    expected = [11, 4, 2, 3 / 4, 2 / 11, 2 / 11, 1 / 11, 3 / 11]
    np.testing.assert_allclose(rows[0], expected)
    np.testing.assert_array_equal(rows[1], 0)
    np.testing.assert_array_equal(rows[2], [2, 0, 0, 0, 0, 0, 0, 1])


def test_hashing_keeps_no_vocabulary_and_gives_rows_of_unit_length():
    texts = ITEMS["text"]
    rows = (
        lazy.text.Hashing(n_features=32).fit(["other words"]).transform(texts)
    )
    np.testing.assert_array_equal(
        rows, lazy.text.Hashing(n_features=32).fit_transform(texts)
    )
    np.testing.assert_allclose(
        np.linalg.norm(rows[:, :-1], axis=1), [1, 0, 1, 1]
    )
    unit = rows[:, :-1]
    assert unit[3] @ unit[2] > unit[3] @ unit[0]  # "CONTEXT" is in "context".


def test_hashing_keeps_the_length_that_scaling_removes():
    """A text written twice has twice the n-grams, so twice the norm."""
    once, twice = lazy.text.Hashing().fit_transform(["galaxy", "galaxy galaxy"])
    np.testing.assert_allclose(twice[:-1], once[:-1])
    assert once[-1] > 0
    assert twice[-1] == pytest.approx(2 * once[-1])


def test_an_item_that_is_no_text_is_refused():
    for encoder in (lazy.text.Statistics(), lazy.text.Hashing()):
        with pytest.raises(TypeError, match="a text must be a str.*bytes"):
            encoder.fit_transform(["text", b"bytes"])


@pytest.mark.parametrize(
    ("encoder", "message"),
    [
        (lazy.time.PowerSpectrum(n_octaves=0), "n_octaves must be a positive"),
        (lazy.spectrum.Statistics(n_bins=-1), "n_bins must be a non-negative"),
        (
            lazy.spectrum.Statistics(n_bins=True),
            "n_bins must be a non-negative",
        ),
        (
            lazy.spectrum.Statistics(n_peaks=-1),
            "n_peaks must be a non-negative",
        ),
        (
            lazy.spectrum.Statistics(n_troughs=1.5),
            "n_troughs must be a non-negative",
        ),
        (lazy.image.Pixels(size=2.5), "size must be a positive"),
        (lazy.image.Statistics(n_channels=True), "n_channels must be a"),
        (lazy.text.Hashing(n_features=0), "n_features"),
        (lazy.text.Hashing(n_features=True), "n_features must be a"),
        (lazy.text.Hashing(analyzer="words"), "analyzer"),
        (lazy.text.Hashing(ngram_range=(3, 2)), "ngram_range"),
    ],
)
def test_a_bad_parameter_of_an_encoder_is_refused_at_fit(encoder, message):
    with pytest.raises(ValueError, match=message):
        encoder.fit(ITEMS[encoder.modality])


# -- the forwards, on torch's autograd graph ----------------------------------


@pytest.mark.parametrize(
    "encoder",
    [
        lazy.image.Pixels(size=3, n_channels=2),
        lazy.image.Statistics(n_channels=2),
        lazy.time.Statistics(),
        lazy.time.PowerSpectrum(n_octaves=3),
    ],
    ids=lambda encoder: f"{encoder.modality}_{type(encoder).__name__}",
)
def test_a_forward_gives_what_transform_gives_and_has_gradients(encoder):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    shape = (7, 5, 2) if encoder.modality == "image" else (12,)
    # The second item is constant, which has no spread to scale by.
    items = [rng.normal(size=shape), np.full(shape, 2.5)]
    items += [rng.normal(size=shape).cumsum(axis=0) for _ in range(3)]
    stacked = encoder.fit(items)._stacked(items)
    assert stacked.shape == (5, *shape)
    tensor = torch.tensor(stacked, requires_grad=True)
    embedding = encoder.forward(tensor)
    np.testing.assert_allclose(
        embedding.detach().numpy(), encoder.transform(items), atol=1e-12
    )
    # Weighted: a spectrum's shares sum to 1, so their plain sum has no
    # gradient at all.
    weights = torch.tensor(rng.normal(size=embedding.shape[1]))
    (embedding * weights).sum().backward()
    assert tensor.grad.isfinite().all()
    assert tensor.grad[0].abs().sum() > 1e-6


@pytest.mark.parametrize(
    "encoder", [lazy.image.Pixels(n_channels=1), lazy.time.Statistics()]
)
def test_items_that_do_not_stack_have_no_tensor(encoder):
    sizes = [(4, 4), (4, 5)] if encoder.modality == "image" else [(6,), (7,)]
    items = [np.ones(size) for size in sizes]
    assert encoder.fit(items)._stacked(items) is None
    assert encoder._stacked([np.ones(sizes[0]), None]) is None


@pytest.mark.parametrize("length", [1, 2])
@pytest.mark.parametrize(
    "encoder", [lazy.time.Statistics(), lazy.time.PowerSpectrum()]
)
def test_a_very_short_series_has_a_forward_on_the_graph(encoder, length):
    torch = pytest.importorskip("torch")
    items = [np.array([1.0, -1.0])[:length], np.array([0.5, 2.0])[:length]]
    tensor = torch.tensor(
        encoder.fit(items)._stacked(items), requires_grad=True
    )
    embedding = encoder.forward(tensor)
    np.testing.assert_allclose(
        embedding.detach().numpy(), encoder.transform(items), atol=1e-12
    )
    embedding.sum().backward()
    assert tensor.grad.isfinite().all()


def test_a_series_with_a_gap_has_no_tensor():
    items = [np.array([1.0, np.nan, 3.0]), np.array([1.0, 2.0, 3.0])]
    assert lazy.time.Statistics().fit(items)._stacked(items) is None


def test_an_encoder_of_text_is_a_barrier_and_says_why():
    found = _steps.barrier("notes", lazy.text.Hashing().fit(["a b"]))
    assert "characters" in found.reason
    assert _steps.barrier("curve", lazy.time.Statistics()) is None


def test_stacking_stops_at_the_first_item_that_does_not_fit():
    class Counting(lazy.image.Pixels):
        """Pixels that count the images they read."""

        def _pixels(self, item):
            self.n_read_ = getattr(self, "n_read_", 0) + 1
            return super()._pixels(item)

    encoder = Counting(n_channels=1)
    images = [
        np.ones((4, 4)),
        np.ones((4, 5)),
        np.ones((4, 4)),
        np.ones((4, 4)),
    ]
    assert encoder._stacked(images) is None
    assert encoder.n_read_ == 2


def test_an_encoder_that_declares_a_kind_without_a_forward_is_a_barrier():
    class Declared(lazy.text.Statistics):
        gradient_kind = "differentiable"

    assert _steps.gradient_kind(Declared()) == "barrier"


def test_the_spectrums_peak_is_transforms_when_two_frequencies_tie():
    torch = pytest.importorskip("torch")
    series = np.zeros((1, 16))
    series[0, 3] = 2.0  # An impulse: every frequency holds the same power.
    encoder = lazy.time.PowerSpectrum().fit(series)
    forward = encoder.forward(torch.tensor(series))
    np.testing.assert_allclose(forward.numpy(), encoder.transform(series))


def test_a_forward_refuses_a_tensor_that_stacking_would_not_give():
    torch = pytest.importorskip("torch")
    gappy = torch.tensor([[1.0, float("nan"), 3.0]])
    for encoder in (lazy.time.Statistics(), lazy.time.PowerSpectrum()):
        with pytest.raises(_steps.BarrierError, match="all finite"):
            encoder.forward(gappy)
    assert lazy.time.Statistics()._stacked([np.array([]), np.array([])]) is None
    pixels = lazy.image.Pixels(size=2, n_channels=1).fit([np.ones((4, 4))])
    grey = torch.ones(3, 4, 4, dtype=torch.float64)
    # Images of one channel may come without their axis of channels.
    assert pixels.forward(grey).shape == (3, 4)
    with pytest.raises(_steps.BarrierError, match="with 1 channels"):
        pixels.forward(torch.ones(3, 4, 4, 3, dtype=torch.float64))


def test_spectrum_statistics_features_coverage_and_peaks():
    x = np.linspace(0.0, 1.0, 200)
    emission_peak = 3.0 * np.exp(-0.5 * ((x - 0.3) / 0.015) ** 2)
    absorption_trough = -2.2 * np.exp(-0.5 * ((x - 0.72) / 0.015) ** 2)
    spectrum = 1.0 + 0.4 * x + emission_peak + absorption_trough
    constant = np.full(20, 2.5)
    two_points = np.array([1.0, 3.0])
    one_valid = np.array([np.nan, 4.0, np.inf, np.nan])
    gappy = spectrum.copy()
    gappy[:13] = np.nan
    gappy[50:55] = np.inf
    gappy[-13:] = np.nan
    encoder = lazy.spectrum.Statistics().fit([spectrum])
    rows = encoder.transform([spectrum, constant, two_points, one_valid, gappy])
    assert rows.shape == (5, 60)
    assert np.isfinite(rows).all()
    by_name = dict(zip(encoder.get_feature_names_out(), rows[0], strict=True))
    assert by_name["spectrum_statistics_valid_frac"] == pytest.approx(1.0)
    assert by_name["spectrum_statistics_peak0_position"] == pytest.approx(
        0.3, abs=0.02
    )
    assert by_name["spectrum_statistics_trough0_position"] == pytest.approx(
        0.72, abs=0.02
    )
    gappy_by_name = dict(
        zip(encoder.get_feature_names_out(), rows[4], strict=True)
    )
    assert gappy_by_name["spectrum_statistics_valid_frac"] == pytest.approx(
        169 / 200
    )
    assert gappy_by_name["spectrum_statistics_valid_span"] == pytest.approx(
        174 / 200
    )
    assert gappy_by_name["spectrum_statistics_bin0_mean"] == 0.0
    assert gappy_by_name["spectrum_statistics_bin15_mean"] == 0.0
    assert _steps.gradient_kind(encoder) == "barrier"
    assert (
        "spectral statistics" in _steps.barrier("spec", encoder).reason.lower()
    )
    zero_opts = lazy.spectrum.Statistics(n_bins=0, n_peaks=0, n_troughs=0)
    out = zero_opts.fit_transform([spectrum])
    assert out.shape == (1, len(lazy.spectrum.STATISTICS))


def test_spectrum_statistics_scale_invariance_and_extreme_scales():
    import warnings  # noqa: PLC0415

    x = np.linspace(0.0, 1.0, 200)
    base = (
        1.0
        + 0.4 * x
        + 3.0 * np.exp(-0.5 * ((x - 0.3) / 0.015) ** 2)
        - 2.2 * np.exp(-0.5 * ((x - 0.72) / 0.015) ** 2)
    )
    encoder = lazy.spectrum.Statistics().fit([base])
    names = list(encoder.get_feature_names_out())
    amplitude_cols = {
        f"spectrum_statistics_{col}"
        for col in ("mean", "std", "median", "iqr", "dynamic_range")
    }
    log_col = names.index("spectrum_statistics_log_rms")
    amp_idx = [idx for idx, name in enumerate(names) if name in amplitude_cols]
    inv_idx = [
        idx
        for idx, name in enumerate(names)
        if name not in amplitude_cols and idx != log_col
    ]
    ref = encoder.transform([base])[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for factor in (1e-17, 1e20, 1e80, 1e150, 1e200):
            row = encoder.transform([base * factor])[0]
            assert np.isfinite(row).all()
            np.testing.assert_allclose(row[inv_idx], ref[inv_idx], rtol=1e-9)
            np.testing.assert_allclose(
                row[amp_idx], ref[amp_idx] * factor, rtol=1e-9
            )
            assert row[log_col] == pytest.approx(
                ref[log_col] + np.log10(factor), abs=1e-9
            )


def test_spectrum_statistics_edge_cases_and_fast_smoothing():
    import time  # noqa: PLC0415

    from lazy import spectrum as spec_mod  # noqa: PLC0415

    zeros = lazy.spectrum.Statistics().fit_transform([np.zeros(32)])[0]
    assert np.isfinite(zeros).all()
    names = list(
        lazy.spectrum.Statistics().fit([np.zeros(32)]).get_feature_names_out()
    )
    assert zeros[names.index("spectrum_statistics_log_rms")] == -300.0

    peaks_only = lazy.spectrum.Statistics(n_bins=0, n_peaks=2, n_troughs=0).fit(
        [np.linspace(0.0, 1.0, 64)]
    )
    assert (
        len(peaks_only.get_feature_names_out())
        == len(lazy.spectrum.STATISTICS) + 6
    )
    troughs_only = lazy.spectrum.Statistics(
        n_bins=0, n_peaks=0, n_troughs=2
    ).fit([np.linspace(0.0, 1.0, 64)])
    assert (
        len(troughs_only.get_feature_names_out())
        == len(lazy.spectrum.STATISTICS) + 6
    )
    assert peaks_only._stacked([np.ones((2, 4))]) is None

    # Uniform filter smoothing agrees with an exact reflected/edge boxcar mean.
    rng = np.random.default_rng(7)
    short = rng.normal(size=128)
    window = 5
    pad = window // 2
    exact = np.convolve(
        np.pad(short, pad, mode="edge"), np.ones(window) / window, mode="valid"
    )
    fast = spec_mod.ndimage.uniform_filter1d(short, size=window, mode="nearest")
    np.testing.assert_allclose(fast, exact, rtol=1e-12, atol=1e-12)

    long_spec = rng.normal(size=100_000)
    t0 = time.perf_counter()
    long_row = lazy.spectrum.Statistics().fit_transform([long_spec])
    assert time.perf_counter() - t0 < 0.5
    assert np.isfinite(long_row).all()
